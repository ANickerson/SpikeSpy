"""Shared spike-tracking logic for live tracking and offline gap filling.

This module deliberately has no Qt dependencies so the same code paths can run
on the GUI thread (ad-hoc tracking) and on the live orchestrator workers.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import quantities as pq

from .dsp.detectors import SpikeDetectorRegistry
from .dsp.pipeline import (
    DetectionAlgorithm,
    algorithm_tracking_settings,
    detect_sweep_with_algorithm,
)


class AdaptiveTrackerState:
    """Velocity-predicted, drift-adaptive search window for ADS/recovery tracking."""

    def __init__(
        self,
        base_half_win: int,
        *,
        enabled: bool = True,
        alpha: float = 0.45,
        max_scale: float = 2.5,
    ) -> None:
        self.base_half_win = max(1, int(base_half_win))
        self.enabled = bool(enabled)
        self.alpha = float(alpha)
        self.max_scale = max(1.0, float(max_scale))
        self.velocity: float = 0.0
        self._updates: int = 0

    def reset(self) -> None:
        self.velocity = 0.0
        self._updates = 0

    def predict(
        self,
        prev_sample: int,
        misses: int,
        n_samples: int,
        min_sample: int = 0,
        max_sample: Optional[int] = None,
    ) -> Tuple[int, int]:
        # Require at least 2 observed steps before projecting velocity or
        # widening the window so isolated noise peaks cannot chain together.
        if not self.enabled or self._updates < 2:
            return int(prev_sample), self.base_half_win

        max_radius = max(
            self.base_half_win, int(round(self.base_half_win * self.max_scale))
        )
        miss_n = max(0, int(misses))
        # Predict next latency along smoothed drift velocity
        step = self.velocity * (1.0 + 0.5 * miss_n)
        max_step = float(max_radius)
        if step > max_step:
            step = max_step
        elif step < -max_step:
            step = -max_step

        hi_bound = (
            min(n_samples, int(max_sample)) - 1
            if max_sample is not None
            else n_samples - 1
        )
        hi_bound = max(int(min_sample), hi_bound)
        expected = int(round(float(prev_sample) + step))
        expected = max(int(min_sample), min(hi_bound, expected))

        # Widen search radius proportionally to observed drift velocity
        # (stationary tracks stay at base_half_win so they don't grab noise).
        drift_margin = 0.75 * abs(self.velocity) * (1.0 + 0.5 * miss_n)
        radius = max(
            self.base_half_win,
            min(max_radius, int(round(float(self.base_half_win) + drift_margin))),
        )
        return expected, radius

    def update(
        self, prev_sample: int, new_sample: int, sweeps_elapsed: int = 1
    ) -> None:
        if not self.enabled:
            return
        delta = float(new_sample - prev_sample) / float(max(1, int(sweeps_elapsed)))
        limit = float(self.base_half_win) * self.max_scale
        if delta > limit:
            delta = limit
        elif delta < -limit:
            delta = -limit
        if self._updates == 0:
            self.velocity = delta
        else:
            self.velocity = self.alpha * delta + (1.0 - self.alpha) * self.velocity
        self._updates += 1

    def on_miss(self) -> None:
        if self.enabled:
            self.velocity *= 0.8


def tracking_params(
    sg: Any,
    overrides: Optional[Dict[str, Any]] = None,
    waveform_units: Any = None,
) -> Tuple[str, Dict[str, Any]]:
    """Return ``(algorithm, merged_params)`` for a unit.

    ``threshold`` is stored on units in mV.  When the waveform is a bare numpy
    array whose physical units are known, convert it so threshold detection is
    correct for live data in uV as well as offline data in mV.
    """
    algorithm = str(getattr(sg, "tracking_algorithm", "basic") or "basic")
    detector = SpikeDetectorRegistry.get(algorithm)
    params: Dict[str, Any] = dict(detector.default_params())
    params.update(
        {
            "window_ms": float(getattr(sg, "tracking_window_ms", 5.0)),
            "threshold": float(getattr(sg, "tracking_threshold_mv", 0.01)),
            "max_skip": int(getattr(sg, "tracking_max_skips", 1)),
            "track_limit": int(
                getattr(sg, "track_limit", getattr(sg, "tracking_track_limit", 0))
            ),
        }
    )
    params.update(dict(getattr(sg, "tracking_params", {}) or {}))
    if overrides:
        params.update(overrides)

    if waveform_units is not None:
        try:
            params["threshold"] = float(
                (float(params["threshold"]) * pq.mV).rescale(waveform_units).magnitude
            )
        except Exception:
            pass
    return algorithm, params


def _resolve_unit_algorithm(
    sg: Any, detection_algorithm: Optional[DetectionAlgorithm] = None
) -> Optional[DetectionAlgorithm]:
    if isinstance(detection_algorithm, DetectionAlgorithm):
        return detection_algorithm
    resolved = getattr(sg, "_resolved_detection_algorithm", None)
    if isinstance(resolved, DetectionAlgorithm):
        return resolved
    return None


def detect_sample(
    sg: Any,
    waveform: Any,
    sampling_rate: float,
    expected_sample: Optional[int],
    params: Optional[Dict[str, Any]] = None,
    algorithm: Optional[str] = None,
    template_matcher: Any = None,
    multi_channel_getter=None,
    detection_algorithm: Optional[DetectionAlgorithm] = None,
    waveform_units: Any = None,
) -> Optional[int]:
    """Detect one spike sample around ``expected_sample`` for a unit."""
    if waveform is None:
        return None
    pipeline_algo = _resolve_unit_algorithm(sg, detection_algorithm)
    if pipeline_algo is not None:
        sr = float(
            sampling_rate.rescale(pq.Hz).magnitude
            if hasattr(sampling_rate, "rescale")
            else sampling_rate
        )
        tpl_wf = getattr(sg, "_mean_waveform", None)
        try:
            hit = detect_sweep_with_algorithm(
                pipeline_algo,
                waveform,
                sr,
                expected_idx=expected_sample,
                template_waveform=tpl_wf,
                template_matcher=template_matcher,
                multi_channel_getter=multi_channel_getter,
                param_overrides=params,
                waveform_units=waveform_units,
            )
        except Exception:
            return None
        return None if hit is None else int(hit)

    algo = str(algorithm or getattr(sg, "tracking_algorithm", "basic") or "basic")
    merged = params if params is not None else tracking_params(sg)[1]
    detector = SpikeDetectorRegistry.get(algo)
    try:
        hit = detector.detect_sweep(
            sweep_wf=waveform,
            sampling_rate=sampling_rate,
            expected_idx=expected_sample,
            params=merged,
            template_matcher=template_matcher,
            multi_channel_getter=multi_channel_getter,
        )
    except Exception:
        return None
    return None if hit is None else int(hit)


def sample_map_from_sg(
    sg: Any,
    n_stims: int,
) -> Dict[int, int]:
    """Return ``{stim_index: sample}`` for all currently annotated spikes."""
    out: Dict[int, int] = {}
    idx_arr = getattr(sg, "idx_arr", None)
    if idx_arr is not None:
        for i, item in enumerate(idx_arr[:n_stims]):
            if item is None:
                continue
            sample = item[0] if isinstance(item, (tuple, list)) else item
            try:
                out[int(i)] = int(sample)
            except (TypeError, ValueError):
                continue
    return out


def nearest_previous_sample(
    stimno: int,
    samples: Dict[int, int],
    max_skips: int,
) -> Optional[int]:
    """Most recent annotated sample within ``max_skips`` sweeps, else None."""
    first = max(0, int(stimno) - 1 - int(max_skips))
    for prev in range(int(stimno) - 1, first - 1, -1):
        sample = samples.get(prev)
        if sample is not None:
            return int(sample)
    return None


def track_range(
    erp: Any,
    sampling_rate: float,
    sg: Any,
    *,
    start_stim: int = 0,
    end_stim: Optional[int] = None,
    existing: Optional[Dict[int, int]] = None,
    only_missing: bool = True,
    seed_stim: Optional[int] = None,
    seed_sample: Optional[int] = None,
    params: Optional[Dict[str, Any]] = None,
    algorithm: Optional[str] = None,
    template_matcher: Any = None,
    multi_channel_getter=None,
    waveform_units: Any = None,
    detection_algorithm: Optional[DetectionAlgorithm] = None,
) -> Dict[int, int]:
    """Fill missing spike samples between sweeps using the unit's algorithm.

    Existing annotated spikes act as anchors.  Tracking advances causally from
    each anchor and stops when more than ``max_skip`` consecutive sweeps miss or
    when ``track_limit`` detections have been added in this run.  The next
    existing anchor then starts a fresh segment, which is what makes this fill
    gaps rather than simply track forward from the current sweep.

    Returns only the newly detected ``{stim_index: sample}`` entries.
    """
    arr = getattr(erp, "magnitude", erp)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_stims = int(arr.shape[0])
    if n_stims == 0:
        return {}

    sr = float(
        sampling_rate.rescale(pq.Hz).magnitude
        if hasattr(sampling_rate, "rescale")
        else sampling_rate
    )
    if sr <= 0:
        return {}

    start = max(0, int(start_stim))
    end = n_stims - 1 if end_stim is None else min(n_stims - 1, int(end_stim))
    if end < start:
        return {}

    pipeline_algo = _resolve_unit_algorithm(sg, detection_algorithm)
    if pipeline_algo is not None:
        algo = pipeline_algo.id
        merged = algorithm_tracking_settings(pipeline_algo, param_overrides=params)
        if params:
            merged.update(params)
    else:
        algo, merged = tracking_params(
            sg, overrides=params, waveform_units=waveform_units
        )
        if algorithm:
            algo = str(algorithm)
    max_skip = max(0, int(merged.get("max_skip", 1)))
    track_limit = max(0, int(merged.get("track_limit", 0)))
    adaptive = bool(merged.get("adaptive_window", False))
    base_win_ms = float(merged.get("window_ms", merged.get("window_size", 5.0)) or 5.0)
    base_half_win = max(1, int(round((base_win_ms / 1000.0) * sr / 2.0)))
    n_samples = int(arr.shape[1])

    anchors: Dict[int, int] = {}
    if existing:
        for stim, sample in existing.items():
            if sample is not None and start <= int(stim) <= end:
                anchors[int(stim)] = int(sample)
    if seed_stim is not None and seed_sample is not None:
        anchors[int(seed_stim)] = int(seed_sample)

    if only_missing is False and seed_stim is None and anchors:
        seed_stim = min(anchors)
        seed_sample = anchors[seed_stim]
        anchors = {int(seed_stim): int(seed_sample)}

    if not anchors:
        return {}

    detected: Dict[int, int] = {}
    tracked_total = 0
    sorted_anchors = sorted(anchors)

    for ai, anchor_stim in enumerate(sorted_anchors):
        if anchor_stim > end:
            break
        next_anchor = sorted_anchors[ai + 1] if ai + 1 < len(sorted_anchors) else end + 1
        lo = max(anchor_stim + 1, start)
        hi = min(next_anchor, end + 1)
        prev_sample = anchors[anchor_stim]
        misses = 0
        adapt_state = AdaptiveTrackerState(base_half_win, enabled=adaptive)

        for stim in range(lo, hi):
            if stim in anchors:
                adapt_state.update(prev_sample, anchors[stim], sweeps_elapsed=misses + 1)
                prev_sample = anchors[stim]
                misses = 0
                continue
            if track_limit > 0 and tracked_total >= track_limit:
                return detected
            if prev_sample is None:
                break

            expected, radius = adapt_state.predict(prev_sample, misses, n_samples)
            step_params = merged
            if adaptive and radius != base_half_win:
                step_params = dict(merged)
                step_params["window_ms"] = (2.0 * float(radius) / sr) * 1000.0

            hit = detect_sample(
                sg,
                arr[stim],
                sr,
                expected,
                params=step_params,
                algorithm=algo,
                template_matcher=template_matcher,
                multi_channel_getter=multi_channel_getter,
                detection_algorithm=pipeline_algo,
                waveform_units=waveform_units,
            )
            if hit is not None:
                detected[stim] = hit
                adapt_state.update(prev_sample, hit, sweeps_elapsed=misses + 1)
                prev_sample = hit
                misses = 0
                tracked_total += 1
            else:
                adapt_state.on_miss()
                misses += 1
                if misses > max_skip:
                    break

    return detected


def trace_bidirectional(
    erp: Any,
    sampling_rate: float,
    seed_stim: int,
    seed_sample: int,
    *,
    algorithm: str = "basic",
    params: Optional[Dict[str, Any]] = None,
    max_skip: int = 1,
    min_sample: int = 0,
    template_matcher: Any = None,
    multi_channel_getter=None,
) -> Dict[int, int]:
    """Trace a spike forward and backward from ``(seed_stim, seed_sample)``.

    Uses the same ``SpikeDetectorRegistry`` per-sweep tracker as
    :func:`track_range`, advancing ``prev_sample`` on each detected sweep so
    units undergoing activity-dependent slowing (ADS) or recovery are followed
    smoothly across sweeps.
    """
    arr = getattr(erp, "magnitude", erp)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_stims = int(arr.shape[0])
    if n_stims == 0:
        return {}

    sr = float(
        sampling_rate.rescale(pq.Hz).magnitude
        if hasattr(sampling_rate, "rescale")
        else sampling_rate
    )
    if sr <= 0:
        return {}

    seed_s = int(seed_stim)
    seed_idx = int(seed_sample)
    if seed_s < 0 or seed_s >= n_stims or seed_idx < int(min_sample):
        return {}

    algo = str(algorithm or "basic")
    detector = SpikeDetectorRegistry.get(algo)
    merged = detector.merge_params(params)
    allowed_skips = max(0, int(max_skip))
    blank = max(0, int(min_sample))
    adaptive = bool(merged.get("adaptive_window", False))
    base_win_ms = float(merged.get("window_ms", merged.get("window_size", 5.0)) or 5.0)
    base_half_win = max(1, int(round((base_win_ms / 1000.0) * sr / 2.0)))
    n_samples = int(arr.shape[1])

    detected: Dict[int, int] = {seed_s: seed_idx}

    for direction in (1, -1):
        prev_sample = seed_idx
        misses = 0
        adapt_state = AdaptiveTrackerState(base_half_win, enabled=adaptive)
        stim = seed_s + direction
        while 0 <= stim < n_stims:
            expected, radius = adapt_state.predict(
                prev_sample, misses, n_samples, min_sample=blank
            )
            step_params = merged
            if adaptive and radius != base_half_win:
                step_params = dict(merged)
                step_params["window_ms"] = (2.0 * float(radius) / sr) * 1000.0
            try:
                hit = detector.detect_sweep(
                    sweep_wf=arr[stim],
                    sampling_rate=sr,
                    expected_idx=expected,
                    params=step_params,
                    template_matcher=template_matcher,
                    multi_channel_getter=multi_channel_getter,
                )
            except Exception:
                hit = None
            if hit is not None and int(hit) >= blank:
                hit_i = int(hit)
                detected[stim] = hit_i
                adapt_state.update(prev_sample, hit_i, sweeps_elapsed=misses + 1)
                prev_sample = hit_i
                misses = 0
            else:
                adapt_state.on_miss()
                misses += 1
                if misses > allowed_skips:
                    break
            stim += direction

    return detected

