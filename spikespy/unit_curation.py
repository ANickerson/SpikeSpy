"""Pure-Python/NumPy unit curation analysis: inconsistent spikes & likely missed gaps.

Operates on a single tracked unit's ERP matrix and detections so it can run
synchronously (fast, <20 ms for typical recordings) or off the GUI thread, and
is cleanly unit-testable without Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


@dataclass
class CurationItem:
    """Single flagged sweep in a unit curation review queue."""

    kind: str  # "inconsistent" or "missed"
    stim_idx: int
    score: float  # 0..1 (inconsistent: severity; missed: confidence)
    current_sample: Optional[int] = None
    suggested_sample: Optional[int] = None
    current_latency_ms: Optional[float] = None
    suggested_latency_ms: Optional[float] = None
    waveform_corr: Optional[float] = None
    latency_jump_ms: Optional[float] = None
    amplitude_z: Optional[float] = None
    algorithm_match: bool = False
    reason: str = ""

    @property
    def key(self) -> Tuple[str, int]:
        return (self.kind, int(self.stim_idx))


@dataclass
class UnitCurationReport:
    """Summary and prioritized review queues for a single unit."""

    unit_name: str
    total_stims: int
    total_spikes: int
    median_latency_ms: float = 0.0
    mean_template_corr: float = 0.0
    inconsistent_spikes: List[CurationItem] = field(default_factory=list)
    missed_spikes: List[CurationItem] = field(default_factory=list)


def _sample_to_latency_ms(
    sample: Optional[int], sampling_rate_hz: float, pre_offset_s: float
) -> Optional[float]:
    if sample is None or sampling_rate_hz <= 0:
        return None
    return (float(sample) / float(sampling_rate_hz) - float(pre_offset_s)) * 1000.0


def _pearson_corr(a: np.ndarray, b_centered: np.ndarray, b_norm: float) -> float:
    if a.shape != b_centered.shape or b_norm <= 1e-12:
        return 0.0
    a_c = a - float(np.mean(a))
    a_norm = float(np.linalg.norm(a_c))
    if a_norm <= 1e-12:
        return 0.0
    return float(np.dot(a_c, b_centered) / (a_norm * b_norm))


def _best_template_match_in_window(
    trace: np.ndarray,
    center_sample: int,
    search_half: int,
    template_centered: np.ndarray,
    template_norm: float,
    template_amp: float,
    half_w: int,
) -> Tuple[Optional[int], float, float]:
    """Find the sample in [center - search_half, center + search_half] with best
    template correlation and amplitude consistency.

    Returns ``(best_sample, best_corr, amp_ratio)``.
    """
    n_samples = int(trace.shape[0])
    lo = max(half_w, int(center_sample) - int(search_half))
    hi = min(n_samples - half_w - 1, int(center_sample) + int(search_half))
    if lo > hi:
        return None, 0.0, 0.0

    win_len = 2 * half_w + 1
    # Vectorized sliding window view over [lo - half_w : hi + half_w + 1]
    seg = np.asarray(trace[lo - half_w : hi + half_w + 1], dtype=np.float64)
    if seg.size < win_len:
        return None, 0.0, 0.0

    n_pos = hi - lo + 1
    strides = (seg.strides[0], seg.strides[0])
    windows = np.lib.stride_tricks.as_strided(
        seg, shape=(n_pos, win_len), strides=strides
    )
    means = np.mean(windows, axis=1, keepdims=True)
    centered = windows - means
    norms = np.linalg.norm(centered, axis=1)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    corrs = (centered @ template_centered) / (safe_norms * max(template_norm, 1e-12))
    corrs = np.where(norms > 1e-12, corrs, 0.0)

    # Projection amplitude relative to median template amplitude
    proj_amps = (centered @ template_centered) / max(template_norm * template_norm, 1e-12)
    amp_ratios = np.clip(proj_amps, 0.0, 10.0)

    # Combined score: correlation weighted by reasonable amplitude proximity to 1.0
    amp_weight = np.exp(-0.5 * ((amp_ratios - 1.0) / 0.65) ** 2)
    # Require positive correlation; lightly prefer closer to expected latency on ties
    offsets = np.abs(np.arange(lo, hi + 1, dtype=np.float64) - float(center_sample))
    prox_bonus = 0.04 * np.exp(-0.5 * (offsets / max(1.0, float(search_half) * 0.5)) ** 2)
    combined = np.where(corrs > 0.0, corrs * (0.65 + 0.35 * amp_weight) + prox_bonus, -1.0)

    best_idx = int(np.argmax(combined))
    best_sample = int(lo + best_idx)
    best_corr = float(corrs[best_idx])
    best_amp_ratio = float(amp_ratios[best_idx])
    return best_sample, best_corr, best_amp_ratio


def _expected_sample_for_detected(
    sorted_stims: List[int],
    sorted_samples: List[int],
    pos: int,
    max_neighbor_gap: int = 8,
) -> float:
    """Estimate smooth local expected sample at detected index ``pos`` using neighbors."""
    n = len(sorted_stims)
    if n <= 1:
        return float(sorted_samples[pos])
    cur_stim = sorted_stims[pos]

    left_idx = pos - 1 if pos > 0 else None
    right_idx = pos + 1 if pos < n - 1 else None

    if left_idx is not None and (cur_stim - sorted_stims[left_idx]) > max_neighbor_gap:
        left_idx = None
    if right_idx is not None and (sorted_stims[right_idx] - cur_stim) > max_neighbor_gap:
        right_idx = None

    if left_idx is not None and right_idx is not None:
        s_l, x_l = sorted_stims[left_idx], sorted_samples[left_idx]
        s_r, x_r = sorted_stims[right_idx], sorted_samples[right_idx]
        t = float(cur_stim - s_l) / float(max(1, s_r - s_l))
        return float(x_l + t * (x_r - x_l))
    if left_idx is not None:
        return float(sorted_samples[left_idx])
    if right_idx is not None:
        return float(sorted_samples[right_idx])
    return float(np.median(sorted_samples))


def _expected_sample_for_gap(
    sorted_stims: List[int],
    sorted_samples: List[int],
    gap_stim: int,
    max_edge_extrapolation: int = 3,
) -> Optional[float]:
    """Interpolate expected sample for a sweep with no detection."""
    if not sorted_stims:
        return None
    if gap_stim < sorted_stims[0]:
        if sorted_stims[0] - gap_stim <= max_edge_extrapolation:
            return float(sorted_samples[0])
        return None
    if gap_stim > sorted_stims[-1]:
        if gap_stim - sorted_stims[-1] <= max_edge_extrapolation:
            return float(sorted_samples[-1])
        return None

    # Binary search for surrounding detected sweeps
    idx = int(np.searchsorted(sorted_stims, gap_stim))
    s_l, x_l = sorted_stims[idx - 1], sorted_samples[idx - 1]
    s_r, x_r = sorted_stims[idx], sorted_samples[idx]
    t = float(gap_stim - s_l) / float(max(1, s_r - s_l))
    return float(x_l + t * (x_r - x_l))


def analyze_unit_curation(
    erp_2d: np.ndarray,
    detections: Dict[int, int],
    sampling_rate_hz: float,
    *,
    unit_name: str = "Unit",
    algorithm: Optional[Any] = None,
    pre_offset_s: float = 0.0,
    inconsistency_threshold: float = 0.35,
    gap_min_confidence: float = 0.50,
    window_ms: float = 3.0,
    waveform_half_ms: float = 1.5,
    dismissed_keys: Optional[Set[Tuple[str, int]]] = None,
) -> UnitCurationReport:
    """Analyze a single unit's spikes for outliers and likely missed sweeps.

    Parameters
    ----------
    erp_2d:
        2D array of shape ``(n_stims, n_samples)`` for the unit's primary channel.
    detections:
        Mapping ``stim_idx -> sample_idx`` of current spikes for this unit.
    sampling_rate_hz:
        Sampling rate in Hz.
    unit_name:
        Display name of the unit.
    algorithm:
        Optional :class:`~spikespy.dsp.pipeline.DetectionAlgorithm` attached to
        the unit. Used to cross-check candidate peaks on gaps and re-snaps.
    pre_offset_s:
        Pre-stimulus offset in seconds (for converting sample index to ms).
    inconsistency_threshold:
        Minimum anomaly score ``[0, 1]`` for a spike to be flagged as inconsistent.
    gap_min_confidence:
        Minimum confidence ``[0, 1]`` for a gap sweep to be flagged as likely missed.
    window_ms:
        Half-width of the local search window (in ms) around expected latency.
    waveform_half_ms:
        Half-width of the waveform template snippet (in ms).
    dismissed_keys:
        Optional set of ``(kind, stim_idx)`` keys already marked OK / dismissed.
    """
    arr = np.asarray(erp_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return UnitCurationReport(
            unit_name=unit_name, total_stims=0, total_spikes=0
        )

    n_stims, n_samples = int(arr.shape[0]), int(arr.shape[1])
    sr = float(sampling_rate_hz) if sampling_rate_hz and sampling_rate_hz > 0 else 30000.0
    dismissed = set(dismissed_keys or ())

    # Filter to valid in-bounds detections
    clean_det: Dict[int, int] = {}
    for s, x in (detections or {}).items():
        try:
            si, xi = int(s), int(x)
        except (TypeError, ValueError):
            continue
        if 0 <= si < n_stims and 0 <= xi < n_samples:
            clean_det[si] = xi

    if len(clean_det) < 2:
        med_lat = (
            _sample_to_latency_ms(next(iter(clean_det.values())), sr, pre_offset_s)
            if clean_det
            else 0.0
        )
        return UnitCurationReport(
            unit_name=unit_name,
            total_stims=n_stims,
            total_spikes=len(clean_det),
            median_latency_ms=float(med_lat or 0.0),
        )

    half_w = max(3, int(round(float(waveform_half_ms) * sr / 1000.0)))
    half_w = min(half_w, max(3, (n_samples - 1) // 4))
    search_half = max(half_w, int(round(float(window_ms) * sr / 1000.0)))

    sorted_stims = sorted(clean_det.keys())
    sorted_samples = [clean_det[s] for s in sorted_stims]
    med_sample = float(np.median(sorted_samples))
    med_lat_ms = float(_sample_to_latency_ms(int(round(med_sample)), sr, pre_offset_s) or 0.0)

    # Extract snippets and compute robust median template
    snippets: List[np.ndarray] = []
    snippet_stims: List[int] = []
    for s, x in zip(sorted_stims, sorted_samples):
        if x - half_w >= 0 and x + half_w < n_samples:
            snippets.append(arr[s, x - half_w : x + half_w + 1])
            snippet_stims.append(s)

    if len(snippets) < 2:
        return UnitCurationReport(
            unit_name=unit_name,
            total_stims=n_stims,
            total_spikes=len(clean_det),
            median_latency_ms=med_lat_ms,
        )

    snip_mat = np.vstack(snippets)
    template = np.median(snip_mat, axis=0)
    template_c = template - float(np.mean(template))
    template_norm = float(np.linalg.norm(template_c))
    template_amp = float(np.max(np.abs(template_c))) if template_c.size else 1.0

    # Compute per-spike correlation and projection amplitude
    corrs_by_stim: Dict[int, float] = {}
    amps_by_stim: Dict[int, float] = {}
    for s, snip in zip(snippet_stims, snippets):
        corr = _pearson_corr(snip, template_c, template_norm)
        snip_c = snip - float(np.mean(snip))
        proj = (
            float(np.dot(snip_c, template_c) / (template_norm * template_norm))
            if template_norm > 1e-12
            else 1.0
        )
        corrs_by_stim[s] = corr
        amps_by_stim[s] = proj

    all_amps = np.array(list(amps_by_stim.values()), dtype=np.float64)
    med_amp = float(np.median(all_amps))
    mad_amp = float(np.median(np.abs(all_amps - med_amp)))
    amp_scale = max(1.4826 * mad_amp, 0.12)
    mean_corr = float(np.mean(list(corrs_by_stim.values())))

    # Optional helper to check if the unit's algorithm also detects near a sample
    alg_tol_samples = max(2, int(round(0.6 * sr / 1000.0)))

    def _check_algorithm_near(stim_idx: int, target_sample: int) -> Optional[int]:
        if algorithm is None or not hasattr(algorithm, "run_on_sweep"):
            return None
        try:
            lo = max(0, int(target_sample) - search_half)
            hi = min(n_samples - 1, int(target_sample) + search_half)
            cand_samples = algorithm.run_on_sweep(
                arr[stim_idx],
                sr,
                search_window=(lo, hi),
                template=template,
                prev_sample=int(round(target_sample)),
            )
            if not cand_samples:
                return None
            best = min(cand_samples, key=lambda c: abs(int(c) - int(target_sample)))
            if abs(int(best) - int(target_sample)) <= alg_tol_samples:
                return int(best)
            return None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 1. Flag least consistent existing spikes
    # ------------------------------------------------------------------
    inconsistent: List[CurationItem] = []
    for pos, (s, x) in enumerate(zip(sorted_stims, sorted_samples)):
        if ("inconsistent", s) in dismissed:
            continue
        expected_x = _expected_sample_for_detected(sorted_stims, sorted_samples, pos)
        lat_jump_ms = abs(float(x) - expected_x) * 1000.0 / sr
        corr = corrs_by_stim.get(s, 1.0)
        amp_proj = amps_by_stim.get(s, 1.0)
        amp_z = abs(amp_proj - med_amp) / amp_scale

        # Individual normalized penalties [0..1]
        corr_pen = float(np.clip((0.78 - corr) / 0.78, 0.0, 1.0))
        lat_pen = float(np.clip((lat_jump_ms - 0.5) / 2.5, 0.0, 1.0))
        amp_pen = float(np.clip((amp_z - 2.5) / 4.0, 0.0, 1.0)) * 0.8

        penalties = sorted([corr_pen, lat_pen, amp_pen], reverse=True)
        score = float(min(1.0, penalties[0] + 0.2 * penalties[1]))

        if score < float(inconsistency_threshold):
            continue

        # Find best re-snap suggestion near expected_x
        sug_sample, sug_corr, _ = _best_template_match_in_window(
            arr[s],
            int(round(expected_x)),
            search_half,
            template_c,
            template_norm,
            template_amp,
            half_w,
        )
        alg_match = False
        if sug_sample is not None:
            alg_hit = _check_algorithm_near(s, sug_sample)
            if alg_hit is not None:
                alg_match = True
        # Only suggest re-snap if it meaningfully differs from current sample and improves fit
        if sug_sample is not None and (
            abs(sug_sample - x) <= 1 or sug_corr < corr + 0.05
        ):
            sug_sample = None

        reasons: List[str] = []
        if corr_pen >= 0.20:
            reasons.append(f"Low waveform match (r={corr:.2f})")
        if lat_pen >= 0.20:
            signed_dt = (float(x) - expected_x) * 1000.0 / sr
            reasons.append(f"Latency jump ({signed_dt:+.2f} ms)")
        if amp_pen >= 0.20:
            reasons.append(f"Amplitude outlier ({amp_z:.1f}σ)")
        if not reasons:
            reasons.append(f"Inconsistent (r={corr:.2f})")

        inconsistent.append(
            CurationItem(
                kind="inconsistent",
                stim_idx=int(s),
                score=round(score, 4),
                current_sample=int(x),
                suggested_sample=int(sug_sample) if sug_sample is not None else None,
                current_latency_ms=_sample_to_latency_ms(x, sr, pre_offset_s),
                suggested_latency_ms=_sample_to_latency_ms(sug_sample, sr, pre_offset_s),
                waveform_corr=round(corr, 3),
                latency_jump_ms=round(lat_jump_ms, 3),
                amplitude_z=round(amp_z, 2),
                algorithm_match=alg_match,
                reason=", ".join(reasons),
            )
        )

    inconsistent.sort(key=lambda item: (-item.score, item.stim_idx))

    # ------------------------------------------------------------------
    # 2. Flag likely missed spikes (gaps)
    # ------------------------------------------------------------------
    missed: List[CurationItem] = []
    for s in range(n_stims):
        if s in clean_det or ("missed", s) in dismissed:
            continue
        expected_x = _expected_sample_for_gap(sorted_stims, sorted_samples, s)
        if expected_x is None:
            continue

        cand_sample, cand_corr, cand_amp_ratio = _best_template_match_in_window(
            arr[s],
            int(round(expected_x)),
            search_half,
            template_c,
            template_norm,
            template_amp,
            half_w,
        )
        if cand_sample is None or cand_corr <= 0.25:
            continue

        # Amplitude plausibility: reject tiny noise bumps (<0.35x) or huge artifacts (>3.0x)
        if cand_amp_ratio < 0.30 or cand_amp_ratio > 3.2:
            continue

        amp_score = float(np.exp(-0.5 * ((cand_amp_ratio - 1.0) / 0.65) ** 2))
        dt_ms = abs(float(cand_sample) - expected_x) * 1000.0 / sr
        prox_score = float(np.exp(-0.5 * (dt_ms / max(0.8, float(window_ms) * 0.6)) ** 2))
        conf = float(0.60 * cand_corr + 0.25 * amp_score + 0.15 * prox_score)

        alg_match = False
        if conf >= max(0.35, float(gap_min_confidence) - 0.12):
            alg_hit = _check_algorithm_near(s, cand_sample)
            if alg_hit is not None:
                alg_match = True
                conf = min(1.0, conf + 0.12)

        if conf < float(gap_min_confidence):
            continue

        signed_dt = (float(cand_sample) - expected_x) * 1000.0 / sr
        alg_tag = " · alg match" if alg_match else ""
        reason = (
            f"Likely missed (r={cand_corr:.2f}, amp={cand_amp_ratio:.2f}×, "
            f"Δt={signed_dt:+.2f} ms{alg_tag})"
        )
        missed.append(
            CurationItem(
                kind="missed",
                stim_idx=int(s),
                score=round(conf, 4),
                current_sample=None,
                suggested_sample=int(cand_sample),
                current_latency_ms=None,
                suggested_latency_ms=_sample_to_latency_ms(cand_sample, sr, pre_offset_s),
                waveform_corr=round(cand_corr, 3),
                latency_jump_ms=round(dt_ms, 3),
                amplitude_z=None,
                algorithm_match=alg_match,
                reason=reason,
            )
        )

    missed.sort(key=lambda item: (-item.score, item.stim_idx))

    return UnitCurationReport(
        unit_name=unit_name,
        total_stims=n_stims,
        total_spikes=len(clean_det),
        median_latency_ms=round(med_lat_ms, 3),
        mean_template_corr=round(mean_corr, 3),
        inconsistent_spikes=inconsistent,
        missed_spikes=missed,
    )
