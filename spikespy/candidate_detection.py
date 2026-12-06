"""Pure candidate-unit detection for the microneurography search phase.

This module deliberately has no Qt dependencies and never imports
``ViewerState``.  It consumes stimulus-locked ERP arrays that are already on
the caller's side (a snapshot), finds latency bands that recur across sweeps,
scores the evidence, and returns ``CandidateProposal`` objects.  Identity
matching, persistence, and the UI live in the caller.

Peak extraction is delegated to :class:`spikespy.dsp.detectors.SpikeDetectorRegistry`
so candidate search sits on the same DSP stack as the rest of the application.
Optional multi-channel template refinement uses the Qt-free parts of
:class:`spikespy.processing.MultiChannelTemplateMatcher`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
from scipy.signal import fftconvolve, find_peaks

from . import unit_tracking
from .dsp.detectors import SpikeDetectorRegistry
from .dsp.pipeline import (
    DetectionAlgorithm,
    ProposalAssignment,
    _apply_step_overrides,
    _snippet_corr,
    _synthetic_template,
    default_algorithm_library,
)

logger = logging.getLogger(__name__)

TEMPLATE_SHAPES: Tuple[str, ...] = (
    "biphasic_neg_pos",
    "biphasic_pos_neg",
    "monophasic_neg",
    "monophasic_pos",
    "triphasic",
)

TEMPLATE_SHAPE_LABELS: Dict[str, str] = {
    "biphasic_neg_pos": "Biphasic (-/+)",
    "biphasic_pos_neg": "Biphasic (+/-)",
    "monophasic_neg": "Monophasic (-)",
    "monophasic_pos": "Monophasic (+)",
    "triphasic": "Triphasic (+/-/+) ",
}


def _registry_peak_finder(
    algorithm: str, trace: np.ndarray, fs_hz: float, params: Dict[str, Any]
):
    return SpikeDetectorRegistry.find_candidates(
        algorithm, trace, fs_hz=fs_hz, params=params
    )


@dataclass
class ProposalDetectorItem:
    """One configurable spike-proposal detector rule (e.g. peak crossing or template match)."""

    algorithm: str = "peak_crossing"  # "peak_crossing", "zscore", "basic", "template", "wavelet", or registry key
    channels: List[str] = field(default_factory=list)  # empty => all scanned channels
    threshold: float = 3.0
    threshold_unit: str = "std"  # "std", "mV", "uV", "corr"
    template_shape: str = "biphasic_neg_pos"  # built-in shape, "unit:<name>", or "custom"
    template_width_ms: float = 2.0
    polarity: str = "both"  # "both", "positive", "negative", "auto"
    enabled: bool = True
    name: str = ""
    weight: float = 1.0
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.algorithm = str(self.algorithm or "peak_crossing").strip()
        self.channels = [
            str(c).strip() for c in (self.channels or []) if str(c).strip()
        ]
        self.threshold = float(self.threshold)
        if not self.threshold_unit:
            if self.algorithm == "template":
                self.threshold_unit = "corr"
            elif self.algorithm == "basic":
                self.threshold_unit = "mV"
            else:
                self.threshold_unit = "std"
        else:
            self.threshold_unit = str(self.threshold_unit).strip()
        self.template_shape = str(self.template_shape or "biphasic_neg_pos").strip()
        self.template_width_ms = max(0.2, float(self.template_width_ms or 2.0))
        self.polarity = str(self.polarity or "both").strip()
        self.enabled = bool(self.enabled)
        self.name = str(self.name or "").strip()
        self.weight = max(0.05, float(self.weight if self.weight is not None else 1.0))
        self.params = dict(self.params or {})

    def tracking_algorithm(self) -> str:
        """Return the SpikeDetectorRegistry key best matching this rule for tracking."""
        algo = self.algorithm
        if algo == "peak_crossing":
            return "basic" if self.threshold_unit.lower() in ("mv", "uv") else "zscore"
        return algo

    def format_threshold(self) -> str:
        unit = self.threshold_unit
        if self.algorithm == "template" or unit == "corr":
            return f"corr>={self.threshold:.2f}"
        if unit.lower() == "mv":
            return f">={self.threshold:.3g} mV"
        if unit.lower() == "uv":
            return f">={self.threshold:.3g} uV"
        return f">={self.threshold:.2g} std"

    def display_label(self) -> str:
        if self.name:
            return self.name
        ch_text = ", ".join(self.channels) if self.channels else "All Ch"
        if self.algorithm == "template":
            shape_label = TEMPLATE_SHAPE_LABELS.get(
                self.template_shape, self.template_shape
            ).strip()
            return f"Template ({ch_text}, {self.format_threshold()}, {shape_label})"
        if self.algorithm in ("peak_crossing", "zscore", "basic"):
            pol = f", {self.polarity}" if self.polarity and self.polarity != "both" else ""
            return f"Peak Crossing ({ch_text}, {self.format_threshold()}{pol})"
        if self.algorithm == "wavelet":
            wav = str(self.params.get("wavelet", "sym7"))
            return f"Wavelet ({ch_text}, {self.format_threshold()}, {wav})"
        return f"{self.algorithm} ({ch_text}, {self.format_threshold()})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "channels": list(self.channels),
            "threshold": float(self.threshold),
            "threshold_unit": self.threshold_unit,
            "template_shape": self.template_shape,
            "template_width_ms": float(self.template_width_ms),
            "polarity": self.polarity,
            "enabled": bool(self.enabled),
            "name": self.name,
            "weight": float(self.weight),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ProposalDetectorItem":
        if isinstance(data, cls):
            return cls(
                algorithm=data.algorithm,
                channels=list(data.channels),
                threshold=data.threshold,
                threshold_unit=data.threshold_unit,
                template_shape=data.template_shape,
                template_width_ms=data.template_width_ms,
                polarity=data.polarity,
                enabled=data.enabled,
                name=data.name,
                weight=data.weight,
                params=dict(data.params),
            )
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            algorithm=data.get("algorithm", "peak_crossing"),
            channels=list(data.get("channels") or []),
            threshold=float(data.get("threshold", 3.0)),
            threshold_unit=str(data.get("threshold_unit", "") or ""),
            template_shape=str(data.get("template_shape", "biphasic_neg_pos") or "biphasic_neg_pos"),
            template_width_ms=float(data.get("template_width_ms", 2.0) or 2.0),
            polarity=str(data.get("polarity", "both") or "both"),
            enabled=bool(data.get("enabled", True)),
            name=str(data.get("name", "") or ""),
            weight=float(data.get("weight", 1.0) if data.get("weight") is not None else 1.0),
            params=dict(data.get("params") or {}),
        )


@dataclass
class CandidateScanConfig:
    """Tunable values for candidate search.  All times are milliseconds."""

    blank_ms: float = 10.0
    end_blank_ms: float = 5.0
    max_latency_ms: float = 0.0
    min_peak_distance_ms: float = 0.5
    min_peak_snr: float = 3.0
    tolerance_ms: float = 1.0
    merge_tolerance_ms: float = 1.0
    min_hits: int = 3
    max_jitter_ms: float = 2.0
    max_candidates: int = 8
    max_per_channel: int = 3
    live_scan_window_sweeps: int = 40
    recency_window_sweeps: int = 10
    scan_interval_ms: int = 2000
    review_quiet_ms: int = 2000
    reactivation_score_margin: float = 0.15
    accepted_overlap_suppress: float = 0.6
    show_existing_overlaps: bool = False
    max_scan_sweeps: int = 20000
    algorithm: str = "zscore"
    detector_params: Dict[str, Any] = field(default_factory=dict)
    enabled_algorithms: List[str] = field(default_factory=list)
    scan_channels: List[str] = field(default_factory=list)
    proposal_items: List[ProposalDetectorItem] = field(default_factory=list)
    proposal_assignments: List[ProposalAssignment] = field(default_factory=list)
    min_rule_agreement: int = 1
    harmonize_across_channels: bool = False
    template_refine: bool = True
    template_corr_threshold: float = 0.35
    max_template_refine_sweeps: int = 2000
    use_tracking: bool = True
    tracking_window_ms: float = 4.0
    tracking_max_skips: int = 2
    adaptive_tracking: bool = True
    use_ads_discovery: bool = False
    ads_match_window_ms: float = 4.0
    ads_library_path: str = ""


@dataclass
class CandidateEvidence:
    """Quantified support behind one proposal."""

    hit_count: int = 0
    recent_hit_count: int = 0
    jitter_ms: float = 0.0
    hit_rate: float = 0.0
    median_snr: float = 0.0
    waveform_score: float = 0.5
    footprint_score: float = 0.5
    recency_score: float = 0.0
    distinctiveness: float = 0.0


@dataclass
class CandidateProposal:
    """A latency band proposed by :func:`detect_candidates`."""

    channel: str
    latency_center_samples: float
    latency_center_s: float
    latency_tolerance_samples: float
    score: float
    samples_by_sweep: Dict[int, int] = field(default_factory=dict)
    hits: int = 0
    last_seen_stim: int = -1
    first_seen_stim: int = -1
    polarity_fraction: float = 0.5
    waveform_correlation: float = 0.0
    snr: float = 0.0
    neighbor_support: float = 0.0
    algorithm: str = "zscore"
    algorithm_id: str = ""
    detector_params: Dict[str, Any] = field(default_factory=dict)
    template_refined: bool = False
    evidence: CandidateEvidence = field(default_factory=CandidateEvidence)
    threshold_signal: float = 0.0
    signal_units: str = ""
    neighbor_channels: List[str] = field(default_factory=list)
    reason: str = ""
    matched_rules: List[Dict[str, Any]] = field(default_factory=list)
    fibre_type: str = ""
    overlap_unit_name: str = ""
    overlap_fraction: float = 0.0
    overlap_count: int = 0
    _mean_waveform: Optional[np.ndarray] = field(
        default=None, repr=False, compare=False
    )

    @property
    def center_samples(self) -> float:
        return float(self.latency_center_samples)

    @property
    def tolerance_samples(self) -> float:
        return float(self.latency_tolerance_samples)


@dataclass
class _PeakRow:
    indices: np.ndarray
    scores: np.ndarray
    amplitudes: np.ndarray
    sigma: float
    median: float = 0.0


def _as_float_array(value: Any) -> np.ndarray:
    arr = getattr(value, "magnitude", value)
    return np.asarray(arr, dtype=np.float64)


def _robust_median_sigma(arr: np.ndarray) -> Tuple[float, float]:
    if arr.size == 0:
        return 0.0, 1e-12
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad > 0:
        return med, max(mad / 0.6745, 1e-12)
    return med, max(float(np.std(arr)), 1e-12)


def _robust_sigma(arr: np.ndarray) -> float:
    return _robust_median_sigma(arr)[1]


def _samples_for_ms(ms: float, fs_hz: float) -> int:
    return max(1, int(round(float(ms) * float(fs_hz) / 1000.0)))


def _max_sample_index(
    n_samples: int,
    fs_hz: float,
    blank_samples: int,
    config: CandidateScanConfig,
) -> int:
    """Return exclusive upper sample bound respecting ``end_blank_ms`` and ``max_latency_ms``."""
    end_blank_ms = float(getattr(config, "end_blank_ms", 0.0) or 0.0)
    end_blank_samples = _samples_for_ms(end_blank_ms, fs_hz) if end_blank_ms > 0.0 else 0
    max_idx = n_samples - end_blank_samples
    max_lat_ms = float(getattr(config, "max_latency_ms", 0.0) or 0.0)
    if max_lat_ms > 0.0:
        max_idx = min(max_idx, _samples_for_ms(max_lat_ms, fs_hz))
    return max(min(blank_samples + 1, n_samples), min(max_idx, n_samples))


def _window_px(ms: float, fs_hz: float) -> int:
    return max(1, int(np.ceil(float(ms) * float(fs_hz) / 1000.0)))


def _detector_params(
    config: CandidateScanConfig,
    sigma: float,
    algorithm_override: Optional[str] = None,
) -> Dict[str, Any]:
    algorithm = str(algorithm_override or config.algorithm or "zscore")
    if algorithm == "zscore":
        params: Dict[str, Any] = {
            "polarity": "both",
            "z_thresh": float(config.min_peak_snr),
            "use_mad": True,
            "min_distance_ms": float(config.min_peak_distance_ms),
        }
    elif algorithm == "wavelet":
        params = {
            "threshold_sigma": float(config.min_peak_snr),
        }
    else:
        threshold = float(config.min_peak_snr) * float(sigma)
        params = {
            "threshold": threshold,
            "window_ms": max(1.0, float(config.tolerance_ms) * 2.0),
        }

    overrides = getattr(config, "detector_params", None)
    if isinstance(overrides, Mapping) and overrides:
        for key, value in overrides.items():
            if value is not None:
                params[key] = value
        if algorithm == "zscore":
            if "z_thresh" not in overrides and config.min_peak_snr is not None:
                params["z_thresh"] = float(config.min_peak_snr)
            if (
                "min_distance_ms" not in overrides
                and config.min_peak_distance_ms is not None
            ):
                params["min_distance_ms"] = float(config.min_peak_distance_ms)
    return params


def _dedupe_peaks(
    indices: np.ndarray,
    scores: np.ndarray,
    amplitudes: np.ndarray,
    min_distance: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if indices.size == 0:
        return indices, scores, amplitudes
    order = np.argsort(indices)
    indices = indices[order]
    scores = scores[order]
    amplitudes = amplitudes[order]
    keep: List[int] = []
    for i in range(indices.size):
        if not keep or (indices[i] - indices[keep[-1]]) >= max(1, min_distance):
            keep.append(i)
        elif abs(scores[i]) > abs(scores[keep[-1]]):
            keep[-1] = i
    keep_arr = np.asarray(keep, dtype=np.int64)
    return indices[keep_arr], scores[keep_arr], amplitudes[keep_arr]


def _extract_peak_row_for_algorithm(
    sweep: np.ndarray,
    fs_hz: float,
    config: CandidateScanConfig,
    peak_finder: Callable[..., Any],
    min_idx: int,
    algorithm_name: str,
    sigma: float,
    median: float = 0.0,
    max_idx: Optional[int] = None,
) -> _PeakRow:
    empty = np.empty(0, dtype=np.float64)
    algorithm = str(algorithm_name or "zscore")
    if algorithm == "template":
        # A template algorithm has no template at proposal time.
        algorithm = "zscore"

    params = _detector_params(config, sigma, algorithm_override=algorithm)
    min_distance = _samples_for_ms(config.min_peak_distance_ms, fs_hz)
    s0 = max(0, int(min_idx))
    hi_idx = sweep.size if max_idx is None else min(int(max_idx), sweep.size)
    if hi_idx <= s0:
        return _PeakRow(empty.astype(np.int64), empty, empty, sigma, median)
    sub = np.asarray(sweep[s0:hi_idx], dtype=np.float64)

    try:
        if algorithm == "zscore":
            cand = peak_finder(algorithm, sub, fs_hz, params)
            raw_idx = np.asarray(cand.sample_indices, dtype=np.int64) + s0
            raw_scores = np.asarray(cand.scores, dtype=np.float64)
            mask = (raw_idx >= s0) & (raw_idx < hi_idx)
            idx = raw_idx[mask]
            scores = (
                raw_scores[mask]
                if raw_scores.shape == raw_idx.shape
                else np.abs(_as_float_array(sweep)[np.clip(idx, 0, sweep.size - 1)])
            )
            amp = _as_float_array(sweep)[np.clip(idx, 0, sweep.size - 1)] - median
            return _PeakRow(*_dedupe_peaks(idx, scores, amp, min_distance), sigma, median)
    except Exception:  # noqa: BLE001 - detector failures must not kill a scan
        logger.debug("Candidate peak finder failed", exc_info=True)
        return _PeakRow(empty.astype(np.int64), empty, empty, sigma, median)

    # basic / wavelet / custom detectors do not consistently expose polarity in
    # find_candidates, so run one pass on the trace and one on the inverted
    # trace, then merge.
    try:
        forwards = peak_finder(algorithm, sub, fs_hz, params)
        backwards = peak_finder(algorithm, -sub, fs_hz, params)
    except Exception:  # noqa: BLE001
        logger.debug("Candidate peak finder failed", exc_info=True)
        return _PeakRow(empty.astype(np.int64), empty, empty, sigma, median)

    idx_parts: List[np.ndarray] = []
    score_parts: List[np.ndarray] = []
    amp_parts: List[np.ndarray] = []
    for cand, _flip in ((forwards, 1.0), (backwards, -1.0)):
        raw_idx = np.asarray(cand.sample_indices, dtype=np.int64) + s0
        mask = (raw_idx >= s0) & (raw_idx < hi_idx)
        idx = raw_idx[mask]
        if idx.size == 0:
            continue
        signed = _as_float_array(sweep)[idx] - median
        raw_scores = np.asarray(cand.scores, dtype=np.float64)
        if raw_scores.shape == raw_idx.shape:
            raw_scores = raw_scores[mask]
        else:
            raw_scores = np.abs(signed)
        if algorithm == "basic":
            snr = np.abs(signed) / max(sigma, 1e-12)
        else:
            snr = np.abs(raw_scores) / max(sigma, 1e-12)
        idx_parts.append(idx)
        score_parts.append(snr)
        amp_parts.append(signed)

    if not idx_parts:
        return _PeakRow(empty.astype(np.int64), empty, empty, sigma, median)
    return _PeakRow(
        *_dedupe_peaks(
            np.concatenate(idx_parts),
            np.concatenate(score_parts),
            np.concatenate(amp_parts),
            min_distance,
        ),
        sigma,
        median,
    )


def _extract_peak_row(
    sweep: np.ndarray,
    fs_hz: float,
    config: CandidateScanConfig,
    peak_finder: Callable[..., Any],
    min_idx: int,
    max_idx: Optional[int] = None,
) -> _PeakRow:
    """Find peaks on one sweep using the configured detector(s)."""
    empty = np.empty(0, dtype=np.float64)
    s0 = max(0, int(min_idx))
    hi_idx = sweep.size if max_idx is None else min(int(max_idx), sweep.size)
    active_slice = sweep[s0:hi_idx] if hi_idx > s0 else sweep
    median, sigma = _robust_median_sigma(active_slice)
    if sweep.size == 0 or fs_hz <= 0 or hi_idx <= s0:
        return _PeakRow(empty.astype(np.int64), empty, empty, sigma, median)

    enabled = [
        str(a).strip()
        for a in (getattr(config, "enabled_algorithms", None) or [])
        if str(a).strip()
    ]
    if len(enabled) > 1:
        rows = [
            _extract_peak_row_for_algorithm(
                sweep, fs_hz, config, peak_finder, min_idx, algo, sigma, median, max_idx
            )
            for algo in enabled
        ]
        idx_parts = [r.indices for r in rows if r.indices.size > 0]
        if not idx_parts:
            return _PeakRow(empty.astype(np.int64), empty, empty, sigma, median)
        score_parts = [r.scores for r in rows if r.indices.size > 0]
        amp_parts = [r.amplitudes for r in rows if r.indices.size > 0]
        min_distance = _samples_for_ms(config.min_peak_distance_ms, fs_hz)
        return _PeakRow(
            *_dedupe_peaks(
                np.concatenate(idx_parts),
                np.concatenate(score_parts),
                np.concatenate(amp_parts),
                min_distance,
            ),
            sigma,
            median,
        )

    return _extract_peak_row_for_algorithm(
        sweep,
        fs_hz,
        config,
        peak_finder,
        min_idx,
        str(config.algorithm or "zscore"),
        sigma,
        median,
        max_idx,
    )


def _nearest_peak(
    row: _PeakRow, center: float, tolerance: int
) -> Optional[Tuple[int, float, float]]:
    if row.indices.size == 0:
        return None
    diffs = np.abs(row.indices.astype(np.float64) - float(center))
    best = int(np.argmin(diffs))
    if diffs[best] > tolerance:
        return None
    return int(row.indices[best]), float(row.scores[best]), float(row.amplitudes[best])


def _snippet(arr: np.ndarray, sample: int, pre: int, post: int) -> np.ndarray:
    n = arr.size
    out = np.zeros(pre + post, dtype=np.float64)
    start = int(sample) - pre
    end = int(sample) + post
    src_start = max(0, start)
    src_end = min(n, end)
    if src_start < src_end:
        dst_start = src_start - start
        out[dst_start : dst_start + (src_end - src_start)] = arr[src_start:src_end]
    return out


def _normalize(snippet: np.ndarray) -> np.ndarray:
    snippet = np.asarray(snippet, dtype=np.float64)
    std = float(np.std(snippet))
    if std <= 1e-12:
        return snippet - float(np.mean(snippet))
    return (snippet - float(np.mean(snippet))) / std


def _mean_snippet_2d(
    arr2d: np.ndarray,
    locals: Sequence[int],
    samples: Sequence[int],
    fs_hz: float,
) -> Optional[np.ndarray]:
    if len(samples) == 0:
        return None
    pre = _window_px(1.5, fs_hz)
    post = _window_px(2.5, fs_hz)
    snippets = []
    for local, sample in zip(locals, samples):
        if 0 <= int(local) < arr2d.shape[0]:
            snippets.append(_normalize(_snippet(arr2d[int(local)], sample, pre, post)))
    if not snippets:
        return None
    return _normalize(np.median(np.vstack(snippets), axis=0))


def _corr_snippets(snippets: Sequence[np.ndarray]) -> float:
    if not snippets:
        return 0.0
    template = _normalize(np.median(np.vstack(snippets), axis=0))
    denom = float(np.linalg.norm(template))
    if denom <= 1e-12:
        return 0.0
    corrs = []
    for snip in snippets:
        d = float(np.linalg.norm(snip))
        if d <= 1e-12:
            continue
        corrs.append(float(np.dot(snip, template)) / (d * denom))
    return float(np.clip(np.median(corrs), 0.0, 1.0)) if corrs else 0.0


def _snippet_correlation(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    n = min(a.size, b.size)
    if n == 0:
        return 0.0
    a = a[:n]
    b = b[:n]
    da = float(np.linalg.norm(a))
    db = float(np.linalg.norm(b))
    if da <= 1e-12 or db <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (da * db))


def _waveform_score(
    arr2d: np.ndarray,
    locals: Sequence[int],
    samples: Sequence[int],
    fs_hz: float,
) -> float:
    if len(samples) < 3:
        return 0.5
    pre = _window_px(1.5, fs_hz)
    post = _window_px(2.5, fs_hz)
    snippets = []
    for local, sample in zip(locals, samples):
        if 0 <= int(local) < arr2d.shape[0]:
            snippets.append(_normalize(_snippet(arr2d[int(local)], sample, pre, post)))
    return _corr_snippets(snippets)


def _support_maps(
    rows: Sequence[_PeakRow],
    n_samples: int,
    tolerance: int,
    recent_rows: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (support, recent_support) counting distinct sweeps with a nearby peak."""
    n_rows = len(rows)
    if n_rows == 0 or n_samples <= 0:
        return np.zeros(max(n_samples, 0)), np.zeros(max(n_samples, 0))
    mask = np.zeros((n_rows, n_samples), dtype=np.float32)
    for i, row in enumerate(rows):
        idx = row.indices
        idx = idx[(idx >= 0) & (idx < n_samples)]
        mask[i, idx] = 1.0
    width = max(1, 2 * int(tolerance) + 1)
    box = np.ones(width, dtype=np.float32)
    counts = np.apply_along_axis(lambda r: np.convolve(r, box, mode="same"), 1, mask)
    present = counts > 0.5
    support = present.sum(axis=0).astype(np.float64)
    recent = present[max(0, n_rows - int(recent_rows)) :].sum(axis=0).astype(np.float64)
    return support, recent


def _normalize_existing_units(existing_units: Any) -> Dict[str, List[Dict[int, int]]]:
    """Accept several convenient shapes for accepted-unit sample maps."""
    out: Dict[str, List[Dict[int, int]]] = {}
    if not existing_units:
        return out
    if not isinstance(existing_units, Mapping):
        return out
    for channel, value in existing_units.items():
        maps: List[Dict[int, int]] = []
        if isinstance(value, Mapping):
            if (
                value
                and all(isinstance(k, int) for k in value.keys())
                and all(not isinstance(v, Mapping) for v in value.values())
            ):
                maps.append({int(k): int(v) for k, v in value.items() if v is not None})
            else:
                for item in value.values():
                    if isinstance(item, Mapping):
                        maps.append(
                            {int(k): int(v) for k, v in item.items() if v is not None}
                        )
        else:
            for item in value:
                if (
                    isinstance(item, (tuple, list))
                    and len(item) == 2
                    and isinstance(item[1], Mapping)
                ):
                    maps.append(
                        {int(k): int(v) for k, v in item[1].items() if v is not None}
                    )
                elif isinstance(item, Mapping):
                    maps.append(
                        {int(k): int(v) for k, v in item.items() if v is not None}
                    )
        if maps:
            out[str(channel)] = maps
    return out


def _normalize_existing_units_named(
    existing_units: Optional[Dict[str, Any]],
) -> Dict[str, List[Tuple[str, Dict[int, int]]]]:
    """Normalize ``existing_units`` to ``{channel: [(unit_name, {stim: sample}), ...]}``."""
    out: Dict[str, List[Tuple[str, Dict[int, int]]]] = {}
    if not existing_units:
        return out
    for channel, value in existing_units.items():
        entries: List[Tuple[str, Dict[int, int]]] = []
        if value is None:
            continue
        if isinstance(value, Mapping):
            if (
                value
                and all(isinstance(k, (int, np.integer)) for k in value.keys())
                and all(not isinstance(v, Mapping) for v in value.values())
            ):
                entries.append(
                    (
                        "existing_unit",
                        {int(k): int(v) for k, v in value.items() if v is not None},
                    )
                )
            else:
                for u_name, item in value.items():
                    if isinstance(item, Mapping):
                        entries.append(
                            (
                                str(u_name),
                                {int(k): int(v) for k, v in item.items() if v is not None},
                            )
                        )
        else:
            for idx, item in enumerate(value):
                if (
                    isinstance(item, (tuple, list))
                    and len(item) == 2
                    and isinstance(item[1], Mapping)
                ):
                    entries.append(
                        (
                            str(item[0] or f"unit_{idx}"),
                            {int(k): int(v) for k, v in item[1].items() if v is not None},
                        )
                    )
                elif isinstance(item, Mapping):
                    entries.append(
                        (
                            f"unit_{idx}",
                            {int(k): int(v) for k, v in item.items() if v is not None},
                        )
                    )
        if entries:
            out[str(channel)] = entries
    return out


def _best_existing_overlap(
    channel: str,
    samples_by_sweep: Mapping[int, int],
    accepted_named: Dict[str, List[Tuple[str, Dict[int, int]]]],
    tolerance: int,
) -> Tuple[str, float, int]:
    """Return ``(unit_name, overlap_fraction, overlap_count)`` for best matching existing unit."""
    entries = accepted_named.get(channel, [])
    if not entries or not samples_by_sweep:
        return "", 0.0, 0
    hits = list(samples_by_sweep.items())
    n_hits = float(len(hits))
    best_name = ""
    best_frac = 0.0
    best_count = 0
    for u_name, unit_map in entries:
        overlap = 0
        for stim, sample in hits:
            unit_sample = unit_map.get(int(stim))
            if (
                unit_sample is not None
                and abs(int(unit_sample) - int(sample)) <= tolerance
            ):
                overlap += 1
        frac = overlap / n_hits
        if frac > best_frac:
            best_frac = frac
            best_name = u_name
            best_count = overlap
    return best_name, float(best_frac), int(best_count)


def _suppressed_by_accepted(
    channel: str,
    samples_by_sweep: Mapping[int, int],
    accepted: Dict[str, List[Dict[int, int]]],
    tolerance: int,
    config: CandidateScanConfig,
) -> bool:
    if bool(getattr(config, "show_existing_overlaps", False)):
        return False
    maps = accepted.get(channel, [])
    if not maps or not samples_by_sweep:
        return False
    hits = list(samples_by_sweep.items())
    for unit_map in maps:
        overlap = 0
        for stim, sample in hits:
            unit_sample = unit_map.get(int(stim))
            if (
                unit_sample is not None
                and abs(int(unit_sample) - int(sample)) <= tolerance
            ):
                overlap += 1
        if overlap / float(len(hits)) > float(config.accepted_overlap_suppress):
            return True
    return False


def _build_template(
    proposal: CandidateProposal,
    arrays: Dict[str, np.ndarray],
    scan_start: int,
    fs_hz: float,
) -> Optional[Tuple[Any, List[str]]]:
    """Build a normalized multi-channel template from the proposal's hits."""
    if not proposal.samples_by_sweep:
        return None
    try:
        from .processing import MultiChannelTemplateMatcher
    except Exception:  # noqa: BLE001 - processing must remain optional-safe
        return None

    pre = _window_px(2.0, fs_hz)
    post = _window_px(4.0, fs_hz)
    channels = [proposal.channel] + [
        ch for ch in sorted(arrays.keys()) if ch != proposal.channel
    ][:2]

    templates: Dict[str, np.ndarray] = {}
    weights: Dict[str, float] = {}
    ptps: Dict[str, float] = {}
    for ch in channels:
        arr = arrays.get(ch)
        if arr is None or arr.size == 0:
            continue
        snippets = []
        for global_sweep, sample in proposal.samples_by_sweep.items():
            local = int(global_sweep) - int(scan_start)
            if 0 <= local < arr.shape[0]:
                snippets.append(_snippet(arr[local], sample, pre, post))
        if not snippets:
            continue
        mean_snip = np.mean(np.vstack(snippets), axis=0)
        if float(np.std(mean_snip)) <= 1e-12:
            continue
        templates[ch] = _normalize(mean_snip).astype(np.float32)
        ptps[ch] = max(float(np.ptp(mean_snip)), 1e-9)
    if not templates:
        return None
    total_ptp = sum(ptps.values())
    for ch in templates:
        weights[ch] = ptps[ch] / total_ptp if total_ptp > 0 else 1.0 / len(templates)

    matcher = MultiChannelTemplateMatcher()
    matcher.templates = templates
    matcher.weights = weights
    matcher.threshold = 0.0
    matcher._initialized = True
    return matcher, list(templates.keys())


def _drift_aware_jitter_ms(
    ordered_latencies_ms: np.ndarray, *, allow_drift: bool = False
) -> float:
    """Compute latency jitter in ms.

    When ``allow_drift`` is True (tracing / ADS mode), measures the local
    linear-trend residual so smooth latency drift (activity-dependent slowing
    or recovery) is not penalized as random jitter.
    """
    if ordered_latencies_ms.size < 2:
        return 0.0
    med = float(np.median(ordered_latencies_ms))
    global_jitter = 1.4826 * float(np.median(np.abs(ordered_latencies_ms - med)))
    if not allow_drift:
        return global_jitter
    if ordered_latencies_ms.size < 3:
        return 0.0
    residuals = ordered_latencies_ms[1:-1] - 0.5 * (
        ordered_latencies_ms[:-2] + ordered_latencies_ms[2:]
    )
    # Linear-trend residual of i.i.d. noise has std = sqrt(1.5) * sigma
    step_jitter = 1.4826 * float(np.median(np.abs(residuals))) / float(np.sqrt(1.5))
    return min(global_jitter, step_jitter)


def _proposals_spatially_close(
    a: CandidateProposal, b: CandidateProposal, lat_tol: float
) -> bool:
    """Return True if two proposals occupy the same latency band or ADS track."""
    a_map = a.samples_by_sweep
    b_map = b.samples_by_sweep
    if a_map and b_map:
        shared = set(a_map.keys()) & set(b_map.keys())
        if shared:
            diffs = [abs(int(a_map[s]) - int(b_map[s])) for s in shared]
            return float(np.median(diffs)) <= float(lat_tol)
    return abs(float(a.latency_center_samples) - float(b.latency_center_samples)) <= float(
        lat_tol
    )


def _refine_proposal(
    proposal: CandidateProposal,
    arrays: Dict[str, np.ndarray],
    local_sweeps: range,
    scan_start: int,
    fs_hz: float,
    config: CandidateScanConfig,
) -> CandidateProposal:
    built = _build_template(proposal, arrays, scan_start, fs_hz)
    if built is None:
        return proposal
    matcher, channels = built
    threshold = float(config.template_corr_threshold)
    matcher.threshold = threshold
    tolerance = max(1, int(round(proposal.latency_tolerance_samples)))
    center = int(round(proposal.latency_center_samples))
    pre = _window_px(2.0, fs_hz)
    post = _window_px(4.0, fs_hz)
    # scipy's ``fftconvolve(..., mode="same")`` shifts a template whose peak is
    # at ``pre`` by ``(L - 1) // 2 - pre`` samples relative to the waveform.
    conv_shift = (pre + post - 1) // 2 - pre

    use_traj = bool(getattr(config, "use_tracking", False)) and bool(
        proposal.samples_by_sweep
    )
    if use_traj:
        known_stims = np.asarray(sorted(proposal.samples_by_sweep.keys()), dtype=np.float64)
        known_samples = np.asarray(
            [proposal.samples_by_sweep[int(s)] for s in known_stims], dtype=np.float64
        )
        max_skip_margin = max(2, int(getattr(config, "tracking_max_skips", 2)) + 1)
    else:
        known_stims = np.empty(0, dtype=np.float64)
        known_samples = np.empty(0, dtype=np.float64)
        max_skip_margin = 0

    refine_start = max(0, len(local_sweeps) - int(config.max_template_refine_sweeps))
    refined: Dict[int, int] = {}
    refined_scores: Dict[int, float] = {}
    for local in local_sweeps[refine_start:]:
        global_stim = int(scan_start) + int(local)

        if use_traj and known_stims.size > 0:
            if global_stim in proposal.samples_by_sweep:
                expected = int(proposal.samples_by_sweep[global_stim])
            else:
                # Only refine sweeps within tracking_max_skips+1 of the traced span
                if (
                    global_stim < known_stims[0] - max_skip_margin
                    or global_stim > known_stims[-1] + max_skip_margin
                ):
                    continue
                expected = int(
                    round(float(np.interp(float(global_stim), known_stims, known_samples)))
                )
        else:
            expected = center

        def getter(ch, _local=local):
            arr = arrays.get(ch)
            if arr is None or _local < 0 or _local >= arr.shape[0]:
                return None
            return arr[_local]

        result = matcher.match_single_stimulus(
            getter, expected_idx=expected, search_radius_samples=tolerance
        )
        blank_samples = _samples_for_ms(config.blank_ms, fs_hz)
        ch_n_samples = int(arrays[proposal.channel].shape[1])
        max_sample_idx = _max_sample_index(ch_n_samples, fs_hz, blank_samples, config)
        if result is not None and float(result[1]) >= threshold:
            sample = int(result[0]) + int(conv_shift)
            if blank_samples <= sample < max_sample_idx:
                refined[global_stim] = int(sample)
                refined_scores[global_stim] = float(result[1])
            elif global_stim in proposal.samples_by_sweep:
                refined[global_stim] = proposal.samples_by_sweep[global_stim]
        elif global_stim in proposal.samples_by_sweep:
            refined[global_stim] = proposal.samples_by_sweep[global_stim]

    if not refined:
        return proposal
    proposal.samples_by_sweep = refined
    proposal.template_refined = True
    proposal.neighbor_channels = [ch for ch in channels if ch != proposal.channel]
    if refined_scores:
        proposal.evidence.waveform_score = max(
            proposal.evidence.waveform_score,
            float(np.clip(np.median(list(refined_scores.values())), 0.0, 1.0)),
        )
    return proposal


def _score_proposal(
    hits: int,
    jitter_ms: float,
    median_snr: float,
    waveform_score: float,
    recency_score: float,
    footprint_score: float,
    distinctiveness: float,
    config: CandidateScanConfig,
    n_sweeps: int = 0,
) -> float:
    jitter_score = 1.0 / (
        1.0 + float(jitter_ms) / max(float(config.tolerance_ms), 1e-6)
    )
    snr_score = min(1.0, float(median_snr) / 8.0)
    if int(n_sweeps) > 8:
        hit_score = float(
            np.clip(
                np.log1p(max(0, int(hits))) / np.log1p(float(max(8, int(n_sweeps)))),
                0.0,
                1.0,
            )
        )
    else:
        hit_score = min(1.0, float(hits) / 8.0)

    is_full_scan = int(n_sweeps) > int(
        getattr(config, "live_scan_window_sweeps", 40) or 40
    )
    if is_full_scan:
        hit_weight = 0.40
        recency_weight = 0.0
    else:
        hit_weight = 0.30
        recency_weight = 0.10

    return float(
        hit_weight * hit_score
        + 0.20 * jitter_score
        + 0.15 * float(waveform_score)
        + 0.10 * snr_score
        + recency_weight * float(recency_score)
        + 0.10 * float(footprint_score)
        + 0.05 * float(distinctiveness)
    )


def generate_template_shape(
    shape: str,
    fs_hz: float,
    width_ms: float = 2.0,
    custom_waveform: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Build a zero-mean, unit-L2-norm 1D template centered on its primary peak."""
    if custom_waveform is not None:
        arr = np.asarray(custom_waveform, dtype=np.float64).ravel()
        if arr.size >= 3:
            if arr.size % 2 == 0:
                arr = np.append(arr, arr[-1])
            arr = arr - float(np.mean(arr))
            norm = float(np.linalg.norm(arr))
            if norm > 1e-12:
                return arr / norm

    length = max(5, _window_px(max(0.2, float(width_ms)), max(1.0, float(fs_hz))))
    if length % 2 == 0:
        length += 1
    t = np.linspace(-1.0, 1.0, length, dtype=np.float64)
    key = str(shape or "biphasic_neg_pos").strip().lower()
    if key == "monophasic_pos":
        tpl = np.exp(-0.5 * (t / 0.25) ** 2)
    elif key == "monophasic_neg":
        tpl = -np.exp(-0.5 * (t / 0.25) ** 2)
    elif key == "biphasic_pos_neg":
        tpl = np.exp(-0.5 * (t / 0.20) ** 2) - 0.55 * np.exp(
            -0.5 * ((t - 0.40) / 0.25) ** 2
        )
    elif key == "triphasic":
        tpl = (
            0.35 * np.exp(-0.5 * ((t + 0.40) / 0.20) ** 2)
            - np.exp(-0.5 * (t / 0.18) ** 2)
            + 0.45 * np.exp(-0.5 * ((t - 0.40) / 0.22) ** 2)
        )
    else:
        # Default: biphasic_neg_pos (extracellular negative spike + positive rebound)
        tpl = -np.exp(-0.5 * (t / 0.20) ** 2) + 0.55 * np.exp(
            -0.5 * ((t - 0.40) / 0.25) ** 2
        )

    tpl = tpl - float(np.mean(tpl))
    norm = float(np.linalg.norm(tpl))
    if norm <= 1e-12:
        return np.zeros(length, dtype=np.float64)
    return tpl / norm


def _threshold_to_signal_units(
    threshold: float, threshold_unit: str, waveform_units: Any
) -> float:
    """Convert an absolute mV/uV threshold to match the ERP signal's physical units."""
    val = float(threshold)
    t_unit = str(threshold_unit or "").strip().lower()
    wf_u = str(waveform_units or "").strip().lower()
    if t_unit == "mv":
        if "uv" in wf_u or "µv" in wf_u or "μv" in wf_u:
            return val * 1000.0
        if "v" in wf_u and "mv" not in wf_u:
            return val * 0.001
        return val
    if t_unit in ("uv", "µv", "μv"):
        if "mv" in wf_u:
            return val * 0.001
        if "v" in wf_u and "uv" not in wf_u and "µv" not in wf_u and "μv" not in wf_u:
            return val * 1e-6
        return val
    return val


def _extract_template_peaks(
    sweep: np.ndarray,
    template: np.ndarray,
    corr_threshold: float,
    min_distance: int,
    min_idx: int,
    max_idx: Optional[int] = None,
) -> _PeakRow:
    """Extract normalized cross-correlation peaks matching ``template`` on one sweep."""
    empty = np.empty(0, dtype=np.float64)
    n = sweep.size
    L = template.size
    s0 = max(0, int(min_idx))
    hi_idx = n if max_idx is None else min(int(max_idx), n)
    med, sigma = _robust_median_sigma(sweep[s0:hi_idx] if hi_idx > s0 else sweep)
    if n < L or L < 3 or hi_idx <= s0:
        return _PeakRow(empty.astype(np.int64), empty, empty, sigma, med)

    work = np.asarray(sweep, dtype=np.float64).copy()
    if min_idx > 0:
        work[: min(int(min_idx), n)] = med
    if hi_idx < n:
        work[max(0, hi_idx) :] = med

    # Zero-mean unit-norm template => dot product with local window is invariant to local mean
    num = fftconvolve(work, template[::-1], mode="same")
    box = np.ones(L, dtype=np.float64)
    sum_x = fftconvolve(work, box, mode="same")
    sum_x2 = fftconvolve(work * work, box, mode="same")
    local_var_sum = np.maximum(sum_x2 - (sum_x * sum_x) / float(L), 0.0)
    local_norm = np.sqrt(local_var_sum)

    # Guard against flat / low-variance noise producing spurious correlation ~ 1.0
    min_norm = max(sigma * np.sqrt(float(L)) * 1.5, 1e-9)
    ncc = np.clip(num / np.maximum(local_norm, min_norm), -1.0, 1.0)
    if min_idx > 0:
        ncc[: min(int(min_idx), n)] = 0.0
    if hi_idx < n:
        ncc[max(0, hi_idx) :] = 0.0

    peaks, _ = find_peaks(
        ncc,
        height=float(corr_threshold),
        distance=max(1, int(min_distance)),
    )
    if peaks.size == 0:
        return _PeakRow(empty.astype(np.int64), empty, empty, sigma, med)
    idx = peaks.astype(np.int64)
    scores = ncc[idx].astype(np.float64)
    amps = (work[idx] - med).astype(np.float64)
    return _PeakRow(*_dedupe_peaks(idx, scores, amps, min_distance), sigma, med)


def _extract_peak_row_for_item(
    sweep: np.ndarray,
    fs_hz: float,
    item: ProposalDetectorItem,
    config: CandidateScanConfig,
    peak_finder: Callable[..., Any],
    min_idx: int,
    waveform_units: Any,
    template_waveform: Optional[np.ndarray] = None,
    max_idx: Optional[int] = None,
) -> _PeakRow:
    """Extract peaks on one sweep according to a single ``ProposalDetectorItem``."""
    empty = np.empty(0, dtype=np.float64)
    s0 = max(0, int(min_idx))
    hi_idx = sweep.size if max_idx is None else min(int(max_idx), sweep.size)
    med, sigma = _robust_median_sigma(sweep[s0:hi_idx] if hi_idx > s0 else sweep)
    if sweep.size == 0 or fs_hz <= 0 or hi_idx <= s0:
        return _PeakRow(empty.astype(np.int64), empty, empty, sigma, med)

    min_dist_ms = float(
        item.params.get("min_distance_ms", config.min_peak_distance_ms)
    )
    min_distance = _samples_for_ms(min_dist_ms, fs_hz)
    algo = str(item.algorithm or "peak_crossing").strip().lower()
    unit = str(item.threshold_unit or "std").strip().lower()

    if algo == "template":
        tpl = (
            template_waveform
            if template_waveform is not None
            else generate_template_shape(
                item.template_shape,
                fs_hz,
                width_ms=item.template_width_ms,
                custom_waveform=item.params.get("template_waveform"),
            )
        )
        return _extract_template_peaks(
            sweep,
            tpl,
            corr_threshold=float(item.threshold),
            min_distance=min_distance,
            min_idx=min_idx,
            max_idx=hi_idx,
        )

    work = np.asarray(sweep, dtype=np.float64).copy()
    if min_idx > 0:
        work[: min(int(min_idx), work.size)] = med
    if hi_idx < work.size:
        work[max(0, hi_idx) :] = med

    if algo in ("peak_crossing", "basic") and unit in ("mv", "uv", "µv", "μv"):
        thresh_sig = abs(
            _threshold_to_signal_units(item.threshold, unit, waveform_units)
        )
        centered = work - med
        pol = str(item.polarity or "both").lower()
        idx_parts: List[np.ndarray] = []
        score_parts: List[np.ndarray] = []
        amp_parts: List[np.ndarray] = []
        passes: List[Tuple[np.ndarray, float]] = []
        if pol == "positive":
            passes.append((centered, 1.0))
        elif pol == "negative":
            passes.append((-centered, -1.0))
        else:
            passes.append((centered, 1.0))
            passes.append((-centered, -1.0))
        for sig, _sign in passes:
            peaks, _ = find_peaks(sig, height=thresh_sig, distance=max(1, min_distance))
            mask = (peaks >= min_idx) & (peaks < hi_idx)
            idx = peaks[mask].astype(np.int64)
            if idx.size == 0:
                continue
            amps = centered[idx]
            snrs = np.abs(amps) / max(sigma, 1e-12)
            idx_parts.append(idx)
            score_parts.append(snrs)
            amp_parts.append(amps)
        if not idx_parts:
            return _PeakRow(empty.astype(np.int64), empty, empty, sigma, med)
        return _PeakRow(
            *_dedupe_peaks(
                np.concatenate(idx_parts),
                np.concatenate(score_parts),
                np.concatenate(amp_parts),
                min_distance,
            ),
            sigma,
            med,
        )

    if algo in ("peak_crossing", "zscore"):
        params = {
            "polarity": str(item.polarity or "both"),
            "z_thresh": float(item.threshold),
            "use_mad": bool(item.params.get("use_mad", True)),
            "min_distance_ms": min_dist_ms,
        }
        try:
            sub = np.asarray(sweep[s0:hi_idx], dtype=np.float64)
            cand = peak_finder("zscore", sub, fs_hz, params)
            raw_idx = np.asarray(cand.sample_indices, dtype=np.int64) + s0
            raw_scores = np.asarray(cand.scores, dtype=np.float64)
            mask = (raw_idx >= s0) & (raw_idx < hi_idx)
            idx = raw_idx[mask]
            scores = (
                raw_scores[mask]
                if raw_scores.shape == raw_idx.shape
                else np.abs(work[np.clip(idx, 0, sweep.size - 1)] - med)
                / max(sigma, 1e-12)
            )
            amps = work[np.clip(idx, 0, sweep.size - 1)] - med
            return _PeakRow(*_dedupe_peaks(idx, scores, amps, min_distance), sigma, med)
        except Exception:  # noqa: BLE001
            logger.debug("Item zscore peak finder failed", exc_info=True)
            return _PeakRow(empty.astype(np.int64), empty, empty, sigma, med)

    # Wavelet or custom registry detector
    item_cfg = CandidateScanConfig(
        blank_ms=config.blank_ms,
        end_blank_ms=config.end_blank_ms,
        max_latency_ms=config.max_latency_ms,
        min_peak_distance_ms=min_dist_ms,
        min_peak_snr=float(item.threshold),
        tolerance_ms=config.tolerance_ms,
        algorithm=algo,
        detector_params=dict(item.params or {}),
    )
    if algo == "wavelet":
        item_cfg.detector_params["threshold_sigma"] = float(item.threshold)
    return _extract_peak_row_for_algorithm(
        sweep, fs_hz, item_cfg, peak_finder, min_idx, algo, sigma, med, hi_idx
    )


def _format_rule_summary(
    item: ProposalDetectorItem,
    channel: str,
    hits: int,
    metric_label: str,
    metric_value: float,
) -> str:
    label = item.name or (
        "Template Match"
        if item.algorithm == "template"
        else "Wavelet"
        if item.algorithm == "wavelet"
        else "Peak Crossing"
        if item.algorithm in ("peak_crossing", "zscore", "basic")
        else item.algorithm
    )
    detail_parts = [channel, item.format_threshold()]
    if item.algorithm == "template":
        shape_label = TEMPLATE_SHAPE_LABELS.get(
            item.template_shape, item.template_shape
        ).strip()
        detail_parts.append(shape_label)
    elif item.algorithm in ("peak_crossing", "zscore", "basic") and item.polarity != "both":
        detail_parts.append(item.polarity)
    elif item.algorithm == "wavelet":
        detail_parts.append(str(item.params.get("wavelet", "sym7")))

    if metric_label == "corr":
        metric_str = f"corr {metric_value:.2f}"
    elif metric_label == "amp":
        metric_str = f"amp {metric_value:.3g}"
    else:
        metric_str = f"SNR {metric_value:.1f}"
    return f"{label} ({', '.join(detail_parts)}): {hits} hits, {metric_str}"


def _detect_channel_bands(
    channel: str,
    rows: List[_PeakRow],
    all_arrays: Dict[str, np.ndarray],
    all_peak_rows_for_footprint: Dict[str, List[_PeakRow]],
    start: int,
    fs_hz: float,
    blank_samples: int,
    tolerance: int,
    merge_tol: int,
    recency: int,
    accepted: Dict[str, List[Dict[int, int]]],
    config: CandidateScanConfig,
    waveform_units: Any,
    *,
    algorithm_name: str,
    detector_params_fn: Callable[[float], Dict[str, Any]],
    score_filter_mode: str = "snr",  # "snr" | "corr" | "amplitude"
    min_score_value: float = 0.0,
    rule_item: Optional[ProposalDetectorItem] = None,
    rule_index: int = 0,
) -> List[CandidateProposal]:
    """Cluster recurring latency bands on a single channel from per-sweep peaks."""
    arr = all_arrays[channel]
    n_samples = int(arr.shape[1])
    max_idx = _max_sample_index(n_samples, fs_hz, blank_samples, config)
    support, recent_support = _support_maps(rows, n_samples, tolerance, recency)
    peaks, _ = find_peaks(
        support,
        height=float(config.min_hits),
        distance=max(1, merge_tol),
    )

    out: List[CandidateProposal] = []
    for center_idx in np.asarray(peaks, dtype=np.int64):
        center_idx = int(center_idx)
        if center_idx < blank_samples or center_idx >= max_idx:
            continue
        samples_by_sweep: Dict[int, int] = {}
        raw_scores: List[float] = []
        amps: List[float] = []
        snrs: List[float] = []
        local_seen: List[int] = []
        for local, row in enumerate(rows):
            nearest = _nearest_peak(row, center_idx, tolerance)
            if nearest is None:
                continue
            sample, score_val, amp = nearest
            global_stim = int(start) + int(local)
            samples_by_sweep[global_stim] = int(sample)
            raw_scores.append(float(score_val))
            amps.append(float(amp))
            if score_filter_mode == "corr":
                snrs.append(abs(float(amp)) / max(float(row.sigma), 1e-12))
            else:
                snrs.append(float(score_val))
            local_seen.append(local)

        hits = len(samples_by_sweep)
        if hits < int(config.min_hits):
            continue
        values = np.asarray(list(samples_by_sweep.values()), dtype=np.float64)
        latencies_ms = values / fs_hz * 1000.0
        if latencies_ms.size >= 2:
            med = float(np.median(latencies_ms))
            jitter_ms = 1.4826 * float(np.median(np.abs(latencies_ms - med)))
        else:
            jitter_ms = 0.0
        if jitter_ms > float(config.max_jitter_ms):
            continue

        median_raw = float(np.median(raw_scores)) if raw_scores else 0.0
        median_snr = float(np.median(snrs)) if snrs else 0.0
        median_abs_amp = float(np.median(np.abs(amps))) if amps else 0.0
        if score_filter_mode == "snr":
            if median_snr < float(min_score_value):
                continue
        elif score_filter_mode == "corr":
            if median_raw < float(min_score_value):
                continue
        elif score_filter_mode == "amplitude":
            if median_abs_amp < float(min_score_value):
                continue

        last_local = max(local_seen)
        first_local = min(local_seen)
        recent_hits = int(
            recent_support[min(max(center_idx, 0), max(n_samples - 1, 0))]
        )
        recency_score = min(1.0, recent_hits / float(recency))
        center_global = int(start) + last_local
        center_sample = int(round(float(np.median(values))))

        if _suppressed_by_accepted(
            channel, samples_by_sweep, accepted, tolerance, config
        ):
            continue

        polarity = 0.5
        if amps:
            pos = sum(1 for a in amps if a >= 0)
            polarity = max(pos, len(amps) - pos) / float(len(amps))

        waveform_score = _waveform_score(arr, local_seen, values.tolist(), fs_hz)
        if score_filter_mode == "corr":
            waveform_score = max(waveform_score, float(np.clip(median_raw, 0.0, 1.0)))

        footprint = 0.5
        other_channels = [ch for ch in all_peak_rows_for_footprint if ch != channel]
        if other_channels:
            matched = 0
            for local, sample in zip(local_seen, values):
                for other in other_channels:
                    other_rows = all_peak_rows_for_footprint[other]
                    if local >= len(other_rows):
                        continue
                    if (
                        _nearest_peak(other_rows[local], sample, tolerance)
                        is not None
                    ):
                        matched += 1
                        break
            footprint = matched / float(hits)

        lo_win = max(0, center_idx - merge_tol)
        hi_win = min(n_samples, center_idx + merge_tol + 1)
        outside = (
            np.concatenate([support[:lo_win], support[hi_win:]])
            if support.size
            else np.empty(0)
        )
        outside_best = float(np.max(outside)) if outside.size else 0.0
        distinctiveness = float(
            np.clip(
                (float(support[center_idx]) - outside_best)
                / max(float(support[center_idx]), 1.0),
                0.0,
                1.0,
            )
        )

        evidence = CandidateEvidence(
            hit_count=hits,
            recent_hit_count=recent_hits,
            jitter_ms=float(jitter_ms),
            hit_rate=hits / float(len(rows)),
            median_snr=median_snr,
            waveform_score=float(np.clip(waveform_score, 0.0, 1.0)),
            footprint_score=float(np.clip(footprint, 0.0, 1.0)),
            recency_score=float(np.clip(recency_score, 0.0, 1.0)),
            distinctiveness=distinctiveness,
        )
        score = _score_proposal(
            hits,
            jitter_ms,
            median_snr,
            evidence.waveform_score,
            evidence.recency_score,
            evidence.footprint_score,
            distinctiveness,
            config,
            n_sweeps=len(rows),
        )
        sigma = float(np.median([r.sigma for r in rows])) if rows else 0.0
        det_params = detector_params_fn(sigma)
        threshold_signal = float(
            det_params.get("threshold")
            or (float(config.min_peak_snr) * float(sigma))
        )

        matched_rules: List[Dict[str, Any]] = []
        reason = ""
        if rule_item is not None:
            if score_filter_mode == "corr":
                metric_label, metric_val = "corr", median_raw
            elif score_filter_mode == "amplitude":
                metric_label, metric_val = "amp", median_abs_amp
            else:
                metric_label, metric_val = "SNR", median_snr
            summary = _format_rule_summary(
                rule_item, channel, hits, metric_label, metric_val
            )
            matched_rules.append(
                {
                    "rule_index": int(rule_index),
                    "name": rule_item.display_label(),
                    "algorithm": rule_item.algorithm,
                    "channel": channel,
                    "threshold": float(rule_item.threshold),
                    "threshold_unit": rule_item.threshold_unit,
                    "shape": rule_item.template_shape
                    if rule_item.algorithm == "template"
                    else "",
                    "hits": int(hits),
                    "metric_label": metric_label,
                    "metric_value": float(metric_val),
                    "weight": float(rule_item.weight),
                    "summary": summary,
                }
            )
            reason = summary
        else:
            algos_used = [
                str(a).strip()
                for a in (getattr(config, "enabled_algorithms", None) or [])
                if str(a).strip()
            ]
            algo_desc = (
                " + ".join(algos_used) if len(algos_used) > 1 else algorithm_name
            )
            reason = (
                f"{algo_desc} ({channel}, >={float(config.min_peak_snr):.2g} std): "
                f"{hits} hits, SNR {median_snr:.1f}"
            )
            matched_rules.append(
                {
                    "rule_index": 0,
                    "name": algo_desc,
                    "algorithm": algorithm_name,
                    "channel": channel,
                    "threshold": float(config.min_peak_snr),
                    "threshold_unit": "std",
                    "shape": "",
                    "hits": int(hits),
                    "metric_label": "SNR",
                    "metric_value": float(median_snr),
                    "weight": 1.0,
                    "summary": reason,
                }
            )

        out.append(
            CandidateProposal(
                channel=channel,
                latency_center_samples=float(center_sample),
                latency_center_s=float(center_sample) / fs_hz,
                latency_tolerance_samples=float(tolerance),
                score=score,
                samples_by_sweep=samples_by_sweep,
                hits=hits,
                last_seen_stim=int(center_global),
                first_seen_stim=int(start) + int(first_local),
                polarity_fraction=float(polarity),
                waveform_correlation=float(evidence.waveform_score),
                snr=median_snr,
                neighbor_support=float(evidence.footprint_score),
                algorithm=algorithm_name,
                detector_params=det_params,
                evidence=evidence,
                threshold_signal=threshold_signal,
                signal_units=str(waveform_units or ""),
                reason=reason,
                matched_rules=matched_rules,
                _mean_waveform=_mean_snippet_2d(
                    arr, local_seen, values.tolist(), fs_hz
                ),
            )
        )
    return out


def _detect_channel_tracks(
    channel: str,
    rows: List[_PeakRow],
    all_arrays: Dict[str, np.ndarray],
    all_peak_rows_for_footprint: Dict[str, List[_PeakRow]],
    start: int,
    fs_hz: float,
    blank_samples: int,
    tolerance: int,
    merge_tol: int,
    recency: int,
    accepted: Dict[str, List[Dict[int, int]]],
    config: CandidateScanConfig,
    waveform_units: Any,
    *,
    algorithm_name: str,
    detector_params_fn: Callable[[float], Dict[str, Any]],
    score_filter_mode: str = "snr",  # "snr" | "corr" | "amplitude"
    min_score_value: float = 0.0,
    rule_item: Optional[ProposalDetectorItem] = None,
    rule_index: int = 0,
    use_registry_tracker: bool = True,
) -> List[CandidateProposal]:
    """Discover recurring units by tracing peaks across sweeps with the tracking algorithm.

    Unlike fixed-latency histogram clustering, sweep-to-sweep tracing advances
    ``prev_sample`` on every detected sweep (both forward and backward from each
    seed), allowing units undergoing activity-dependent slowing (ADS) or
    recovery to be captured as a single coherent proposal.
    """
    arr = all_arrays[channel]
    n_sweeps, n_samples = int(arr.shape[0]), int(arr.shape[1])
    if n_sweeps == 0 or n_samples == 0:
        return []

    track_win_ms = max(0.2, float(getattr(config, "tracking_window_ms", 4.0) or 4.0))
    half_win = max(1, int(round((track_win_ms / 1000.0) * fs_hz / 2.0)))
    max_skip = max(0, int(getattr(config, "tracking_max_skips", 2)))
    adaptive_tracking = bool(getattr(config, "adaptive_tracking", True))
    claim_tol = max(1, int(merge_tol), int(tolerance))
    max_idx = _max_sample_index(n_samples, fs_hz, blank_samples, config)

    # Collect candidate seed peaks from all sweeps, ranked by local temporal
    # recurrence (how many neighboring sweeps have a peak within half_win) first
    # and single-sweep SNR second, so recurring units beat isolated noise spikes.
    neighbor_radius = max(2, min(4, max_skip + 1))

    def _has_near_peak(indices: np.ndarray, sample_i: int, rad: int) -> bool:
        if indices.size == 0:
            return False
        pos = int(np.searchsorted(indices, sample_i))
        if pos < indices.size and abs(int(indices[pos]) - sample_i) <= rad:
            return True
        if pos > 0 and abs(int(indices[pos - 1]) - sample_i) <= rad:
            return True
        return False

    seeds: List[Tuple[int, float, int, int, float]] = []
    for local, row in enumerate(rows):
        if row.indices.size == 0:
            continue
        lo_nb = max(0, local - neighbor_radius)
        hi_nb = min(n_sweeps, local + neighbor_radius + 1)
        for idx_val, sc_val, amp_val in zip(row.indices, row.scores, row.amplitudes):
            s_i = int(idx_val)
            if s_i < blank_samples or s_i >= max_idx:
                continue
            local_sup = 0
            for nb in range(lo_nb, hi_nb):
                if nb != local and _has_near_peak(rows[nb].indices, s_i, half_win):
                    local_sup += 1
            seeds.append((local_sup, float(sc_val), int(local), s_i, float(amp_val)))

    if not seeds:
        return []

    seeds.sort(key=lambda t: (-t[0], -t[1], t[2]))

    sigma = float(np.median([r.sigma for r in rows])) if rows else 0.0
    base_det_params = detector_params_fn(sigma)

    # Decide whether we can invoke the SpikeDetectorRegistry per-sweep tracker
    # directly as a fallback when a sweep's pre-extracted peak list missed.
    can_direct_track = (
        use_registry_tracker
        and score_filter_mode != "corr"
        and algorithm_name not in ("template", "wavelet")
    )
    direct_detector = None
    if can_direct_track:
        try:
            direct_detector = SpikeDetectorRegistry.get(algorithm_name)
        except Exception:
            direct_detector = None

    claimed_by_sweep: Dict[int, List[int]] = {}

    def _is_claimed(local_s: int, sample_i: int) -> bool:
        pts = claimed_by_sweep.get(local_s)
        if not pts:
            return False
        for existing_s in pts:
            if abs(existing_s - sample_i) <= claim_tol:
                return True
        return False

    def _nearest_peak_with_polarity(
        row: _PeakRow, expected: int, radius: int, prefer_sign: float
    ) -> Optional[Tuple[int, float, float]]:
        if row.indices.size == 0:
            return None
        diffs = np.abs(row.indices.astype(np.float64) - float(expected))
        in_win = np.flatnonzero(diffs <= float(radius))
        if in_win.size == 0:
            return None
        if prefer_sign != 0.0 and in_win.size > 1:
            same_sign = [
                int(i)
                for i in in_win
                if (row.amplitudes[int(i)] * prefer_sign) >= 0.0
            ]
            if same_sign:
                best = min(same_sign, key=lambda i: float(diffs[i]))
                return (
                    int(row.indices[best]),
                    float(row.scores[best]),
                    float(row.amplitudes[best]),
                )
        best = int(in_win[int(np.argmin(diffs[in_win]))])
        return (
            int(row.indices[best]),
            float(row.scores[best]),
            float(row.amplitudes[best]),
        )

    out: List[CandidateProposal] = []
    max_attempts = max(200, int(config.max_candidates) * 30)
    max_tracks_per_channel = max(int(config.max_per_channel) * 4, 12)
    attempts = 0
    recent_cutoff_local = max(0, n_sweeps - int(recency))

    for _local_sup, seed_score, seed_local, seed_sample, seed_amp in seeds:
        if attempts >= max_attempts or len(out) >= max_tracks_per_channel:
            break
        if _is_claimed(seed_local, seed_sample):
            continue
        attempts += 1

        prefer_sign = 1.0 if seed_amp > 0 else (-1.0 if seed_amp < 0 else 0.0)
        step_params = dict(base_det_params)
        step_params["window_ms"] = track_win_ms
        step_params["max_skip"] = max_skip
        if algorithm_name == "basic" and "threshold" in step_params:
            t_mag = abs(float(step_params["threshold"]))
            if prefer_sign < 0:
                step_params["threshold"] = -t_mag
            else:
                step_params["threshold"] = t_mag

        # Trace forward and backward from (seed_local, seed_sample)
        traced_local: Dict[int, Tuple[int, float, float]] = {
            seed_local: (seed_sample, seed_score, seed_amp)
        }
        for direction in (1, -1):
            prev_sample = seed_sample
            misses = 0
            adapt_state = unit_tracking.AdaptiveTrackerState(
                half_win, enabled=adaptive_tracking
            )
            local = seed_local + direction
            while 0 <= local < n_sweeps:
                expected, radius = adapt_state.predict(
                    prev_sample,
                    misses,
                    n_samples,
                    min_sample=blank_samples,
                    max_sample=max_idx,
                )
                hit_tuple = _nearest_peak_with_polarity(
                    rows[local], expected, radius, prefer_sign
                )
                if hit_tuple is None and direct_detector is not None:
                    call_params = dict(step_params)
                    call_params["_precomputed_med"] = float(rows[local].median)
                    call_params["_precomputed_sigma"] = float(rows[local].sigma)
                    if adaptive_tracking and radius != half_win:
                        call_params["window_ms"] = (2.0 * float(radius) / fs_hz) * 1000.0
                    try:
                        det_idx = direct_detector.detect_sweep(
                            sweep_wf=arr[local],
                            sampling_rate=fs_hz,
                            expected_idx=expected,
                            params=call_params,
                        )
                    except Exception:
                        det_idx = None
                    if (
                        det_idx is not None
                        and blank_samples <= int(det_idx) < max_idx
                        and abs(int(det_idx) - expected) <= radius
                    ):
                        s_i = int(det_idx)
                        med_l = float(rows[local].median)
                        amp_l = float(arr[local, s_i] - med_l)
                        sig_l = max(float(rows[local].sigma), 1e-12)
                        snr_l = abs(amp_l) / sig_l
                        passes_filter = (
                            (score_filter_mode == "amplitude" and abs(amp_l) >= float(min_score_value))
                            or (score_filter_mode == "snr" and snr_l >= float(min_score_value))
                        )
                        if passes_filter:
                            hit_tuple = (s_i, snr_l, amp_l)

                if hit_tuple is not None and blank_samples <= hit_tuple[0] < max_idx:
                    traced_local[local] = hit_tuple
                    adapt_state.update(
                        prev_sample, hit_tuple[0], sweeps_elapsed=misses + 1
                    )
                    prev_sample = hit_tuple[0]
                    misses = 0
                else:
                    adapt_state.on_miss()
                    misses += 1
                    if misses > max_skip:
                        break
                local += direction

        hits = len(traced_local)
        if hits < int(config.min_hits):
            continue

        # Skip tracks that heavily overlap already-claimed tracks
        overlap_claimed = sum(
            1 for loc, (samp, _, _) in traced_local.items() if _is_claimed(loc, samp)
        )
        if overlap_claimed / float(hits) > 0.5:
            continue

        ordered_locals = sorted(traced_local.keys())
        samples_by_sweep: Dict[int, int] = {}
        raw_scores: List[float] = []
        amps: List[float] = []
        snrs: List[float] = []
        ordered_samples: List[int] = []
        for loc in ordered_locals:
            samp, sc_val, amp_val = traced_local[loc]
            samples_by_sweep[int(start) + int(loc)] = int(samp)
            ordered_samples.append(int(samp))
            raw_scores.append(float(sc_val))
            amps.append(float(amp_val))
            if score_filter_mode == "corr":
                snrs.append(abs(float(amp_val)) / max(float(rows[loc].sigma), 1e-12))
            else:
                snrs.append(float(sc_val))

        values = np.asarray(ordered_samples, dtype=np.float64)
        latencies_ms = values / fs_hz * 1000.0
        jitter_ms = _drift_aware_jitter_ms(latencies_ms, allow_drift=True)
        if jitter_ms > float(config.max_jitter_ms):
            continue

        median_raw = float(np.median(raw_scores)) if raw_scores else 0.0
        median_snr = float(np.median(snrs)) if snrs else 0.0
        median_abs_amp = float(np.median(np.abs(amps))) if amps else 0.0
        if score_filter_mode == "snr":
            if median_snr < float(min_score_value):
                continue
        elif score_filter_mode == "corr":
            if median_raw < float(min_score_value):
                continue
        elif score_filter_mode == "amplitude":
            if median_abs_amp < float(min_score_value):
                continue

        if _suppressed_by_accepted(
            channel, samples_by_sweep, accepted, max(tolerance, merge_tol), config
        ):
            continue

        # Claim all points of this accepted track
        for loc, samp in zip(ordered_locals, ordered_samples):
            claimed_by_sweep.setdefault(loc, []).append(samp)

        first_local = ordered_locals[0]
        last_local = ordered_locals[-1]
        recent_hits = sum(1 for loc in ordered_locals if loc >= recent_cutoff_local)
        recency_score = min(1.0, recent_hits / float(max(1, recency)))
        center_sample = int(round(float(np.median(values))))
        drift_ms = float(np.max(latencies_ms) - np.min(latencies_ms)) if latencies_ms.size >= 2 else 0.0

        polarity = 0.5
        if amps:
            pos = sum(1 for a in amps if a >= 0)
            polarity = max(pos, len(amps) - pos) / float(len(amps))

        waveform_score = _waveform_score(arr, ordered_locals, ordered_samples, fs_hz)
        if score_filter_mode == "corr":
            waveform_score = max(waveform_score, float(np.clip(median_raw, 0.0, 1.0)))

        footprint = 0.5
        other_channels = [ch for ch in all_peak_rows_for_footprint if ch != channel]
        if other_channels:
            matched = 0
            for loc, sample in zip(ordered_locals, ordered_samples):
                for other in other_channels:
                    other_rows = all_peak_rows_for_footprint[other]
                    if loc >= len(other_rows):
                        continue
                    if _nearest_peak(other_rows[loc], sample, tolerance) is not None:
                        matched += 1
                        break
            footprint = matched / float(hits)

        # Distinctiveness: fraction of detected sweeps where this peak is among
        # the clearest events (approximated cleanly by hit rate relative to background)
        distinctiveness = float(np.clip(hits / float(max(1, n_sweeps)), 0.0, 1.0))

        evidence = CandidateEvidence(
            hit_count=hits,
            recent_hit_count=recent_hits,
            jitter_ms=float(jitter_ms),
            hit_rate=hits / float(max(1, n_sweeps)),
            median_snr=median_snr,
            waveform_score=float(np.clip(waveform_score, 0.0, 1.0)),
            footprint_score=float(np.clip(footprint, 0.0, 1.0)),
            recency_score=float(np.clip(recency_score, 0.0, 1.0)),
            distinctiveness=distinctiveness,
        )
        score = _score_proposal(
            hits,
            jitter_ms,
            median_snr,
            evidence.waveform_score,
            evidence.recency_score,
            evidence.footprint_score,
            distinctiveness,
            config,
            n_sweeps=n_sweeps,
        )
        det_params = dict(base_det_params)
        det_params["window_ms"] = track_win_ms
        det_params["max_skip"] = max_skip
        det_params["adaptive_window"] = adaptive_tracking
        threshold_signal = float(
            det_params.get("threshold") or (float(config.min_peak_snr) * float(sigma))
        )

        drift_note = (
            f", tracked drift {drift_ms:.1f} ms"
            if drift_ms > max(1.0, float(config.tolerance_ms) * 1.5)
            else ""
        )
        matched_rules: List[Dict[str, Any]] = []
        reason = ""
        if rule_item is not None:
            if score_filter_mode == "corr":
                metric_label, metric_val = "corr", median_raw
            elif score_filter_mode == "amplitude":
                metric_label, metric_val = "amp", median_abs_amp
            else:
                metric_label, metric_val = "SNR", median_snr
            summary = (
                _format_rule_summary(
                    rule_item, channel, hits, metric_label, metric_val
                )
                + drift_note
            )
            matched_rules.append(
                {
                    "rule_index": int(rule_index),
                    "name": rule_item.display_label(),
                    "algorithm": rule_item.algorithm,
                    "channel": channel,
                    "threshold": float(rule_item.threshold),
                    "threshold_unit": rule_item.threshold_unit,
                    "shape": rule_item.template_shape
                    if rule_item.algorithm == "template"
                    else "",
                    "hits": int(hits),
                    "metric_label": metric_label,
                    "metric_value": float(metric_val),
                    "weight": float(rule_item.weight),
                    "summary": summary,
                }
            )
            reason = summary
        else:
            algos_used = [
                str(a).strip()
                for a in (getattr(config, "enabled_algorithms", None) or [])
                if str(a).strip()
            ]
            algo_desc = (
                " + ".join(algos_used) if len(algos_used) > 1 else algorithm_name
            )
            reason = (
                f"{algo_desc} ({channel}, >={float(config.min_peak_snr):.2g} std): "
                f"{hits} hits, SNR {median_snr:.1f}{drift_note}"
            )
            matched_rules.append(
                {
                    "rule_index": 0,
                    "name": algo_desc,
                    "algorithm": algorithm_name,
                    "channel": channel,
                    "threshold": float(config.min_peak_snr),
                    "threshold_unit": "std",
                    "shape": "",
                    "hits": int(hits),
                    "metric_label": "SNR",
                    "metric_value": float(median_snr),
                    "weight": 1.0,
                    "summary": reason,
                }
            )

        out.append(
            CandidateProposal(
                channel=channel,
                latency_center_samples=float(center_sample),
                latency_center_s=float(center_sample) / fs_hz,
                latency_tolerance_samples=float(tolerance),
                score=score,
                samples_by_sweep=samples_by_sweep,
                hits=hits,
                last_seen_stim=int(start) + int(last_local),
                first_seen_stim=int(start) + int(first_local),
                polarity_fraction=float(polarity),
                waveform_correlation=float(evidence.waveform_score),
                snr=median_snr,
                neighbor_support=float(evidence.footprint_score),
                algorithm=algorithm_name,
                detector_params=det_params,
                evidence=evidence,
                threshold_signal=threshold_signal,
                signal_units=str(waveform_units or ""),
                reason=reason,
                matched_rules=matched_rules,
                _mean_waveform=_mean_snippet_2d(
                    arr, ordered_locals, ordered_samples, fs_hz
                ),
            )
        )
    return out


def _harmonize_rule_proposals(
    raw_proposals: List[CandidateProposal],
    all_arrays: Dict[str, np.ndarray],
    start: int,
    fs_hz: float,
    merge_tol: int,
    recency: int,
    accepted: Dict[str, List[Dict[int, int]]],
    config: CandidateScanConfig,
) -> List[CandidateProposal]:
    """Harmonize proposals across multiple detector rules (and optionally channels)."""
    if not raw_proposals:
        return []

    def _weighted_key(p: CandidateProposal) -> Tuple[float, int]:
        w = 1.0
        if p.matched_rules:
            w = float(p.matched_rules[0].get("weight", 1.0) or 1.0)
        return (float(p.score) * w, int(p.hits))

    ordered = sorted(raw_proposals, key=_weighted_key, reverse=True)
    groups: List[List[CandidateProposal]] = []

    for prop in ordered:
        matched_group: Optional[List[CandidateProposal]] = None
        prop_sweeps = set(prop.samples_by_sweep.keys())
        for grp in groups:
            anchor = grp[0]
            lat_tol = max(
                float(merge_tol),
                float(anchor.latency_tolerance_samples),
                float(prop.latency_tolerance_samples),
            )
            if not _proposals_spatially_close(anchor, prop, lat_tol):
                continue

            anchor_sweeps = set()
            for m in grp:
                anchor_sweeps.update(m.samples_by_sweep.keys())
            min_len = max(1, min(len(anchor_sweeps), len(prop_sweeps)))
            overlap_ratio = len(anchor_sweeps & prop_sweeps) / float(min_len)

            if anchor.channel == prop.channel:
                corr = abs(
                    _snippet_correlation(anchor._mean_waveform, prop._mean_waveform)
                )
                if corr >= 0.45 or overlap_ratio >= 0.4:
                    matched_group = grp
                    break
            elif config.harmonize_across_channels:
                if overlap_ratio >= 0.5:
                    matched_group = grp
                    break

        if matched_group is not None:
            matched_group.append(prop)
        else:
            groups.append([prop])

    min_agree = max(1, int(getattr(config, "min_rule_agreement", 1) or 1))
    harmonized: List[CandidateProposal] = []
    for grp in groups:
        # Count distinct rules that matched this group
        distinct_rule_indices = {
            int(r.get("rule_index", i))
            for i, m in enumerate(grp)
            for r in (m.matched_rules or [{"rule_index": i}])
        }
        if len(distinct_rule_indices) < min_agree:
            continue

        primary = grp[0]
        if len(grp) == 1:
            harmonized.append(primary)
            continue

        # Merge sweeps: prefer primary-channel hits from highest-scoring rules
        merged_sweeps: Dict[int, int] = {}
        for m in grp:
            for stim, sample in m.samples_by_sweep.items():
                if stim not in merged_sweeps:
                    merged_sweeps[int(stim)] = int(sample)

        if not merged_sweeps:
            continue

        tol = max(1, int(round(float(primary.latency_tolerance_samples))))
        if _suppressed_by_accepted(
            primary.channel, merged_sweeps, accepted, tol, config
        ):
            continue

        ordered_stims = sorted(merged_sweeps.keys())
        values = np.asarray([merged_sweeps[s] for s in ordered_stims], dtype=np.float64)
        center_sample = int(round(float(np.median(values))))
        latencies_ms = values / fs_hz * 1000.0
        jitter_ms = _drift_aware_jitter_ms(
            latencies_ms, allow_drift=bool(getattr(config, "use_tracking", False))
        )
        hits = len(merged_sweeps)
        first_seen = min(merged_sweeps.keys())
        last_seen = max(merged_sweeps.keys())

        arr = all_arrays.get(primary.channel)
        n_sweeps = int(arr.shape[0]) if arr is not None else max(1, hits)
        recent_cutoff = int(start) + max(0, n_sweeps - int(recency))
        recent_hits = sum(1 for s in merged_sweeps if s >= recent_cutoff)
        recency_score = min(1.0, recent_hits / float(max(1, recency)))

        wf_score = max(float(m.evidence.waveform_score) for m in grp)
        fp_score = max(float(m.evidence.footprint_score) for m in grp)
        distinct_score = max(float(m.evidence.distinctiveness) for m in grp)
        best_snr = max(float(m.snr) for m in grp)

        evidence = CandidateEvidence(
            hit_count=hits,
            recent_hit_count=recent_hits,
            jitter_ms=float(jitter_ms),
            hit_rate=min(1.0, hits / float(max(1, n_sweeps))),
            median_snr=best_snr,
            waveform_score=float(np.clip(wf_score, 0.0, 1.0)),
            footprint_score=float(np.clip(fp_score, 0.0, 1.0)),
            recency_score=float(np.clip(recency_score, 0.0, 1.0)),
            distinctiveness=float(np.clip(distinct_score, 0.0, 1.0)),
        )
        base_score = _score_proposal(
            hits,
            jitter_ms,
            best_snr,
            evidence.waveform_score,
            evidence.recency_score,
            evidence.footprint_score,
            evidence.distinctiveness,
            config,
            n_sweeps=n_sweeps,
        )
        n_rules = len(distinct_rule_indices)
        # Multi-rule agreement bonus (capped at 1.0)
        agreement_bonus = min(0.15, 0.08 * max(0, n_rules - 1))
        final_score = float(min(1.0, base_score + agreement_bonus))

        # Collect deduplicated matched_rules and neighbor channels
        all_rules: List[Dict[str, Any]] = []
        seen_rule_keys = set()
        channels_seen: List[str] = [primary.channel]
        for m in grp:
            if m.channel not in channels_seen:
                channels_seen.append(m.channel)
            for r in m.matched_rules:
                rkey = (r.get("rule_index"), r.get("channel"))
                if rkey not in seen_rule_keys:
                    seen_rule_keys.add(rkey)
                    all_rules.append(dict(r))

        neighbors = list(primary.neighbor_channels)
        for ch in channels_seen[1:]:
            if ch not in neighbors:
                neighbors.append(ch)

        summaries = [str(r.get("summary") or r.get("name") or "") for r in all_rules]
        summaries = [s for s in summaries if s]
        if len(channels_seen) > 1:
            prefix = f"Harmonized across {', '.join(channels_seen)} ({len(all_rules)} rules)"
        else:
            prefix = f"Harmonized ({len(all_rules)} rules)"
        reason = f"{prefix}: " + " + ".join(summaries) if summaries else prefix

        harmonized.append(
            CandidateProposal(
                channel=primary.channel,
                latency_center_samples=float(center_sample),
                latency_center_s=float(center_sample) / fs_hz,
                latency_tolerance_samples=float(primary.latency_tolerance_samples),
                score=final_score,
                samples_by_sweep=merged_sweeps,
                hits=hits,
                last_seen_stim=int(last_seen),
                first_seen_stim=int(first_seen),
                polarity_fraction=float(primary.polarity_fraction),
                waveform_correlation=float(evidence.waveform_score),
                snr=best_snr,
                neighbor_support=float(evidence.footprint_score),
                algorithm=primary.algorithm,
                algorithm_id=str(getattr(primary, "algorithm_id", "") or ""),
                detector_params=dict(primary.detector_params or {}),
                template_refined=bool(any(getattr(p, "template_refined", False) for p in grp)),
                evidence=evidence,
                threshold_signal=float(primary.threshold_signal),
                signal_units=str(primary.signal_units),
                neighbor_channels=neighbors,
                reason=reason,
                matched_rules=all_rules,
                _mean_waveform=primary._mean_waveform,
            )
        )
    return harmonized


def _detect_channel_ads_proposals(
    channel: str,
    rows: List[_PeakRow],
    arr: np.ndarray,
    stim_times_s: np.ndarray,
    start: int,
    fs_hz: float,
    tolerance: int,
    recency: int,
    accepted: Dict[str, List[Dict[int, int]]],
    config: CandidateScanConfig,
) -> List[CandidateProposal]:
    """Run ADS-warped fibre discovery on one channel's extracted peak rows."""
    from .ads_model import discover_fibres_from_spikes, load_class_library

    n_sweeps, n_samples = arr.shape
    if n_sweeps < 8 or len(stim_times_s) < n_sweeps:
        return []

    custom_library = None
    lib_path = str(getattr(config, "ads_library_path", "") or "").strip()
    if lib_path:
        try:
            custom_library = load_class_library(lib_path)
        except Exception:  # noqa: BLE001 - fall back to default library
            logger.warning("Could not load ADS library from %s; using default", lib_path, exc_info=True)

    sw_list: List[np.ndarray] = []
    lat_list: List[np.ndarray] = []
    score_lookup: Dict[Tuple[int, int], float] = {}
    for local_i, row in enumerate(rows[:n_sweeps]):
        if row.indices.size == 0:
            continue
        sw_list.append(np.full(row.indices.size, local_i, dtype=int))
        lat_list.append((row.indices.astype(np.float64) / fs_hz) * 1000.0)
        for s_idx, sc in zip(row.indices, row.scores):
            score_lookup[(local_i, int(s_idx))] = float(sc)

    if not sw_list:
        return []

    spike_sweeps = np.concatenate(sw_list)
    spike_lats = np.concatenate(lat_list)
    min_sweeps = max(int(config.min_hits), min(25, max(8, n_sweeps // 6)))
    match_win = max(1.0, float(getattr(config, "ads_match_window_ms", 4.0) or 4.0))

    fibres = discover_fibres_from_spikes(
        stim_times_s[:n_sweeps],
        spike_sweeps,
        spike_lats,
        library=custom_library,
        max_fibres=max(1, int(config.max_per_channel)),
        match_window_ms=match_win,
        min_sweeps=min_sweeps,
        min_sweep_fraction=0.10,
        use_hill=True,
    )

    accepted_units = accepted.get(channel, [])
    suppress_thresh = float(getattr(config, "accepted_overlap_suppress", 0.6) or 0.6)
    half_wf = max(2, int(round(1.5 * fs_hz / 1000.0)))
    tol_samples = max(float(tolerance), match_win * fs_hz / 1000.0)
    out: List[CandidateProposal] = []

    for fibre in fibres:
        samples_by_sweep: Dict[int, int] = {}
        snrs: List[float] = []
        snippets: List[np.ndarray] = []

        for sw_local, lat_ms in zip(fibre.matched_sweeps, fibre.matched_latencies_ms):
            s_idx = int(np.clip(int(round(lat_ms * fs_hz / 1000.0)), 0, n_samples - 1))
            # Snap to nearest peak in that row if available
            row = rows[int(sw_local)]
            if row.indices.size > 0:
                nearest_i = int(np.argmin(np.abs(row.indices - s_idx)))
                s_idx = int(row.indices[nearest_i])
            global_stim = start + int(sw_local)
            samples_by_sweep[global_stim] = s_idx
            snrs.append(score_lookup.get((int(sw_local), s_idx), float(config.min_peak_snr)))
            lo = s_idx - half_wf
            hi = s_idx + half_wf + 1
            if lo >= 0 and hi <= n_samples:
                snippets.append(arr[int(sw_local), lo:hi])

        if len(samples_by_sweep) < int(config.min_hits):
            continue

        # Suppress if overlapping an already-accepted unit on this channel
        overlaps_accepted = False
        for acc_map in accepted_units:
            if not acc_map:
                continue
            ov = sum(
                1
                for g_st, s_idx in samples_by_sweep.items()
                if g_st in acc_map and abs(acc_map[g_st] - s_idx) <= tol_samples
            )
            if ov / max(1, len(samples_by_sweep)) >= suppress_thresh:
                overlaps_accepted = True
                break
        if overlaps_accepted:
            continue

        mean_wf: Optional[np.ndarray] = None
        wf_corr = 0.0
        if snippets:
            mat = np.vstack(snippets)
            mean_wf = np.mean(mat, axis=0)
            m0 = mean_wf - float(np.mean(mean_wf))
            mnorm = float(np.linalg.norm(m0))
            if mnorm > 1e-12:
                corrs = []
                for sn in mat:
                    s0 = sn - float(np.mean(sn))
                    snorm = float(np.linalg.norm(s0))
                    if snorm > 1e-12:
                        corrs.append(float(np.dot(s0, m0) / (snorm * mnorm)))
                if corrs:
                    wf_corr = float(np.mean(corrs))

        ordered_stims = sorted(samples_by_sweep.keys())
        hits = len(ordered_stims)
        recent_cutoff = start + n_sweeps - recency
        recent_hits = sum(1 for st in ordered_stims if st >= recent_cutoff)
        recency_score = min(1.0, float(recent_hits) / float(max(1, min(recency, hits))))
        median_snr = float(np.median(snrs)) if snrs else float(config.min_peak_snr)
        jitter_ms = float(fibre.fit.mae_ms) if np.isfinite(fibre.fit.mae_ms) else 1.0
        wf_score = float(np.clip(0.5 + 0.5 * wf_corr, 0.0, 1.0))

        # Use resting L0 or latest predicted latency as center
        center_ms = float(fibre.matched_latencies_ms[-1]) if len(fibre.matched_latencies_ms) else float(fibre.params.L0_ms)
        center_samples = float(center_ms * fs_hz / 1000.0)
        evidence = CandidateEvidence(
            hit_count=hits,
            recent_hit_count=recent_hits,
            jitter_ms=jitter_ms,
            hit_rate=float(hits) / float(max(1, n_sweeps)),
            median_snr=median_snr,
            waveform_score=wf_score,
            footprint_score=0.5,
            recency_score=recency_score,
            distinctiveness=float(np.clip(fibre.fit.r2, 0.0, 1.0)) if np.isfinite(fibre.fit.r2) else 0.5,
        )
        score = _score_proposal(
            hits,
            jitter_ms,
            median_snr,
            wf_score,
            recency_score,
            0.5,
            evidence.distinctiveness,
            config,
            n_sweeps=n_sweeps,
        )
        reason = (
            f"ADS {fibre.fibre_type} "
            f"(L0={fibre.params.L0_ms:.1f}ms, slow={fibre.fit.max_slowing_pct:.0f}%, R2={fibre.fit.r2:.2f})"
        )
        out.append(
            CandidateProposal(
                channel=channel,
                latency_center_samples=center_samples,
                latency_center_s=center_samples / fs_hz,
                latency_tolerance_samples=tol_samples,
                score=score,
                samples_by_sweep=samples_by_sweep,
                hits=hits,
                last_seen_stim=int(ordered_stims[-1]),
                first_seen_stim=int(ordered_stims[0]),
                waveform_correlation=wf_corr,
                snr=median_snr,
                algorithm=str(config.algorithm or "zscore"),
                detector_params=dict(config.detector_params or {}),
                evidence=evidence,
                reason=reason,
                fibre_type=str(fibre.fibre_type or ""),
                _mean_waveform=mean_wf,
            )
        )
    return out


def _compile_algorithm_assignment(
    algo: DetectionAlgorithm,
    assignment: ProposalAssignment,
    base_config: CandidateScanConfig,
    target_channels: List[str],
) -> Tuple[ProposalDetectorItem, CandidateScanConfig, List[Tuple[str, Dict[str, Any]]]]:
    """Compile a DetectionAlgorithm + ProposalAssignment into per-assignment scan settings.

    Returns ``(detector_item, assign_config, refine_filters)`` where
    ``refine_filters`` lists per-peak refine steps (``latency_window``,
    ``snr_gate``, canonical ``template_match``) to apply after peak extraction.
    """
    overrides = assignment.param_overrides or {}
    detect_item: Optional[ProposalDetectorItem] = None
    blank_ms = float(base_config.blank_ms)
    max_latency_ms = float(base_config.max_latency_ms)
    min_peak_dist_ms = float(base_config.min_peak_distance_ms)
    template_refine = False
    template_corr = float(base_config.template_corr_threshold)
    max_tpl_sweeps = int(base_config.max_template_refine_sweeps)
    use_tracking = False
    tracking_window_ms = float(base_config.tracking_window_ms)
    tracking_max_skips = int(base_config.tracking_max_skips)
    adaptive_tracking = bool(base_config.adaptive_tracking)
    min_hits = int(base_config.min_hits)
    max_jitter_ms = float(base_config.max_jitter_ms)
    use_ads = False
    ads_window_ms = float(base_config.ads_match_window_ms)
    refine_filters: List[Tuple[str, Dict[str, Any]]] = []

    rule_label = assignment.name or f"{algo.name} [{assignment.scope_label()}]"

    for idx, step_cfg in enumerate(algo.steps):
        if not step_cfg.enabled:
            continue
        p = _apply_step_overrides(idx, step_cfg, overrides)
        st = step_cfg.step_type

        if st == "zscore_detect" and detect_item is None:
            blank_ms = float(p.get("blank_ms", blank_ms))
            min_peak_dist_ms = float(p.get("min_distance_ms", min_peak_dist_ms))
            detect_item = ProposalDetectorItem(
                algorithm="zscore",
                channels=list(target_channels),
                threshold=float(p.get("z_thresh", 3.0)),
                threshold_unit="std",
                polarity=str(p.get("polarity", "both")),
                enabled=True,
                name=rule_label,
                weight=float(assignment.weight),
                params={
                    "use_mad": bool(p.get("use_mad", True)),
                    "min_distance_ms": min_peak_dist_ms,
                },
            )
        elif st == "peak_threshold_detect" and detect_item is None:
            blank_ms = float(p.get("blank_ms", blank_ms))
            min_peak_dist_ms = float(p.get("min_distance_ms", min_peak_dist_ms))
            detect_item = ProposalDetectorItem(
                algorithm="peak_crossing",
                channels=list(target_channels),
                threshold=float(p.get("threshold", 0.05)),
                threshold_unit=str(p.get("threshold_unit", "mV")),
                polarity=str(p.get("polarity", "both")),
                enabled=True,
                name=rule_label,
                weight=float(assignment.weight),
                params={"min_distance_ms": min_peak_dist_ms},
            )
        elif st == "wavelet_detect" and detect_item is None:
            blank_ms = float(p.get("blank_ms", blank_ms))
            min_peak_dist_ms = float(p.get("min_distance_ms", min_peak_dist_ms))
            detect_item = ProposalDetectorItem(
                algorithm="wavelet",
                channels=list(target_channels),
                threshold=float(p.get("threshold_sigma", 3.0)),
                threshold_unit="std",
                enabled=True,
                name=rule_label,
                weight=float(assignment.weight),
                params={
                    "wavelet": str(p.get("wavelet", "sym7")),
                    "level": int(p.get("level", 5)),
                    "min_distance_ms": min_peak_dist_ms,
                },
            )
        elif st == "template_detect" and detect_item is None:
            blank_ms = float(p.get("blank_ms", blank_ms))
            detect_item = ProposalDetectorItem(
                algorithm="template",
                channels=list(target_channels),
                threshold=float(p.get("corr_threshold", 0.6)),
                threshold_unit="corr",
                template_shape=str(p.get("template_shape", "biphasic_neg_pos")),
                template_width_ms=float(p.get("template_width_ms", 2.0)),
                enabled=True,
                name=rule_label,
                weight=float(assignment.weight),
                params={},
            )
        elif st == "template_match":
            template_refine = True
            template_corr = float(p.get("corr_threshold", template_corr))
            max_tpl_sweeps = int(p.get("max_refine_sweeps", max_tpl_sweeps))
            src = str(p.get("template_source", "auto"))
            if src != "auto":
                refine_filters.append(("template_match", dict(p)))
        elif st == "latency_window":
            lo_ms = float(p.get("min_latency_ms", 0.0))
            hi_ms = float(p.get("max_latency_ms", 0.0))
            if lo_ms > blank_ms:
                blank_ms = lo_ms
            if hi_ms > 0:
                max_latency_ms = hi_ms
            refine_filters.append(("latency_window", dict(p)))
        elif st == "snr_gate":
            refine_filters.append(("snr_gate", dict(p)))
        elif st == "latency_continuity":
            use_tracking = True
            tracking_window_ms = float(p.get("window_ms", tracking_window_ms))
            tracking_max_skips = int(p.get("max_skips", tracking_max_skips))
            adaptive_tracking = bool(p.get("adaptive_drift", adaptive_tracking))
            min_hits = int(p.get("min_hits", min_hits))
            max_jitter_ms = float(p.get("max_jitter_ms", max_jitter_ms))
        elif st == "ads_drift":
            use_ads = True
            ads_window_ms = float(p.get("match_window_ms", ads_window_ms))

    if detect_item is None:
        detect_item = ProposalDetectorItem(
            algorithm="zscore",
            channels=list(target_channels),
            threshold=float(base_config.min_peak_snr),
            threshold_unit="std",
            polarity="both",
            enabled=True,
            name=rule_label,
            weight=float(assignment.weight),
        )

    assign_cfg = replace(
        base_config,
        blank_ms=blank_ms,
        max_latency_ms=max_latency_ms,
        min_peak_distance_ms=min_peak_dist_ms,
        min_hits=min_hits,
        max_jitter_ms=max_jitter_ms,
        template_refine=template_refine,
        template_corr_threshold=template_corr,
        max_template_refine_sweeps=max_tpl_sweeps,
        use_tracking=use_tracking,
        tracking_window_ms=tracking_window_ms,
        tracking_max_skips=tracking_max_skips,
        adaptive_tracking=adaptive_tracking,
        use_ads_discovery=use_ads,
        ads_match_window_ms=ads_window_ms,
    )
    return detect_item, assign_cfg, refine_filters


def _apply_refine_filters_to_row(
    row: _PeakRow,
    trace: np.ndarray,
    fs_hz: float,
    refine_filters: List[Tuple[str, Dict[str, Any]]],
) -> _PeakRow:
    if not refine_filters or row.indices.size == 0:
        return row
    mask = np.ones(row.indices.size, dtype=bool)
    for st, p in refine_filters:
        if st == "latency_window":
            lo_s = int(round(float(p.get("min_latency_ms", 0.0)) * fs_hz / 1000.0))
            hi_ms = float(p.get("max_latency_ms", 0.0))
            hi_s = int(round(hi_ms * fs_hz / 1000.0)) if hi_ms > 0 else trace.size
            mask &= (row.indices >= lo_s) & (row.indices <= hi_s)
        elif st == "snr_gate":
            min_snr = float(p.get("min_snr", 3.0))
            pol = str(p.get("polarity", "both")).lower()
            sigma = max(1e-12, float(row.sigma))
            vals = trace[row.indices] - float(row.median)
            if pol == "positive":
                mask &= vals > 0
            elif pol == "negative":
                mask &= vals < 0
            mask &= (np.abs(vals) / sigma) >= min_snr
        elif st == "template_match":
            src = str(p.get("template_source", "auto"))
            if src != "auto":
                min_corr = float(p.get("corr_threshold", 0.35))
                width_ms = float(p.get("template_width_ms", 2.0))
                tpl = _synthetic_template(src, fs_hz, width_ms)
                for k in np.where(mask)[0]:
                    if _snippet_corr(trace, int(row.indices[k]), tpl) < min_corr:
                        mask[k] = False
        if not np.any(mask):
            break
    if np.all(mask):
        return row
    return _PeakRow(
        indices=row.indices[mask],
        scores=row.scores[mask],
        amplitudes=row.amplitudes[mask],
        sigma=row.sigma,
        median=row.median,
    )


def detect_candidates(
    erp_by_channel: Dict[str, np.ndarray],
    sampling_rate_hz: float,
    scan_start_stim: int,
    scan_end_stim: Optional[int],
    existing_units: Optional[Dict[str, Any]] = None,
    candidate_memory: Optional[Any] = None,
    config: Optional[CandidateScanConfig] = None,
    peak_finder: Optional[Callable[..., Any]] = None,
    waveform_units: Any = None,
    stim_times_s: Optional[Sequence[float]] = None,
    algorithm_library: Optional[Mapping[str, Any]] = None,
    channel_groups: Optional[Mapping[str, Sequence[str]]] = None,
    active_channels: Optional[Sequence[str]] = None,
) -> List[CandidateProposal]:
    """Detect recurring latency bands in stimulus-locked ERP arrays.

    ``erp_by_channel`` maps channel name to a ``n_sweeps x n_samples`` array.
    ``scan_start_stim`` is the global stimulus index of row 0; rows past
    ``scan_end_stim`` are ignored.  Accepted-unit suppression uses
    ``existing_units`` as ``{channel: [ {stim: sample}, ... ]}`` (a single map
    per channel is accepted as well).

    When ``config.proposal_assignments`` contains enabled
    :class:`ProposalAssignment` entries, each assignment runs its configured
    :class:`DetectionAlgorithm` pipeline on its scoped channel(s) or channel
    group (including duplicates), and harmonizes the resulting proposals.

    When ``config.proposal_items`` contains enabled :class:`ProposalDetectorItem`
    rules, each rule runs on its configured channel(s) and detector settings, and
    the resulting proposals are harmonized across rules with an explanation
    recorded in ``proposal.reason`` and ``proposal.matched_rules``.
    """
    config = config or CandidateScanConfig()
    peak_finder = peak_finder or _registry_peak_finder
    fs_hz = float(sampling_rate_hz or 0.0)
    if fs_hz <= 0:
        return []

    start = max(0, int(scan_start_stim))
    end = int(scan_end_stim) if scan_end_stim is not None else None

    candidate_memory = candidate_memory or []
    accepted = _normalize_existing_units(existing_units)

    all_arrays: Dict[str, np.ndarray] = {}
    blank_samples = _samples_for_ms(config.blank_ms, fs_hz)
    tolerance = max(1, int(round(float(config.tolerance_ms) * fs_hz / 1000.0)))
    recency = max(1, int(config.recency_window_sweeps))
    merge_tol = max(1, int(round(float(config.merge_tolerance_ms) * fs_hz / 1000.0)))

    for channel, erp in erp_by_channel.items():
        arr = _as_float_array(erp)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            continue
        channel = str(channel)
        n_avail = arr.shape[0]
        lo = 0
        hi = n_avail if end is None else min(n_avail, int(end) - start + 1)
        hi = min(hi, n_avail)
        if hi <= lo:
            continue
        all_arrays[channel] = arr[lo:hi]

    if not all_arrays:
        return []

    # Normalize proposal_assignments (composable DetectionAlgorithm pipelines)
    raw_assignments = getattr(config, "proposal_assignments", None) or []
    enabled_assignments: List[Tuple[int, ProposalAssignment]] = []
    for idx, raw_a in enumerate(raw_assignments):
        assign = ProposalAssignment.from_dict(raw_a)
        if assign.enabled:
            enabled_assignments.append((idx, assign))

    # Normalize legacy proposal_items if provided
    raw_items = getattr(config, "proposal_items", None) or []
    enabled_items: List[Tuple[int, ProposalDetectorItem]] = []
    for idx, raw_item in enumerate(raw_items):
        item = ProposalDetectorItem.from_dict(raw_item)
        if item.enabled:
            enabled_items.append((idx, item))

    proposals: List[CandidateProposal] = []
    peak_rows_by_channel: Dict[str, List[_PeakRow]] = {}

    if enabled_assignments:
        lib: Dict[str, DetectionAlgorithm] = default_algorithm_library()
        if algorithm_library:
            for k, v in algorithm_library.items():
                lib[str(k)] = DetectionAlgorithm.from_dict(v)

        avail_channels = list(all_arrays.keys())
        raw_assign_proposals: List[CandidateProposal] = []
        use_registry_tracker = peak_finder is _registry_peak_finder

        for rule_idx, assign in enabled_assignments:
            algo = lib.get(assign.algorithm_id)
            if algo is None:
                continue
            target_channels = assign.resolve_channels(
                avail_channels,
                active_channels=active_channels,
                channel_groups=channel_groups,
            )
            if not target_channels:
                continue

            item, assign_cfg, refine_filters = _compile_algorithm_assignment(
                algo, assign, config, target_channels
            )
            assign_blank = _samples_for_ms(assign_cfg.blank_ms, fs_hz)
            assign_tol = max(
                1, int(round(float(assign_cfg.tolerance_ms) * fs_hz / 1000.0))
            )
            assign_merge_tol = max(
                1, int(round(float(assign_cfg.merge_tolerance_ms) * fs_hz / 1000.0))
            )

            tpl_wf: Optional[np.ndarray] = None
            if item.algorithm == "template":
                tpl_wf = generate_template_shape(
                    item.template_shape,
                    fs_hz,
                    width_ms=item.template_width_ms,
                    custom_waveform=item.params.get("template_waveform"),
                )

            # Scope arrays to the assignment's channels so single-channel or
            # channel-group assignments remain isolated to their own channels.
            scoped_arrays = {ch: all_arrays[ch] for ch in target_channels}
            item_peak_rows: Dict[str, List[_PeakRow]] = {}
            for ch in target_channels:
                arr = scoped_arrays[ch]
                ch_max_idx = _max_sample_index(
                    arr.shape[1], fs_hz, assign_blank, assign_cfg
                )
                rows: List[_PeakRow] = []
                for local in range(arr.shape[0]):
                    row = _extract_peak_row_for_item(
                        arr[local],
                        fs_hz,
                        item,
                        assign_cfg,
                        peak_finder,
                        assign_blank,
                        waveform_units,
                        template_waveform=tpl_wf,
                        max_idx=ch_max_idx,
                    )
                    if refine_filters:
                        row = _apply_refine_filters_to_row(
                            row, arr[local], fs_hz, refine_filters
                        )
                    rows.append(row)
                item_peak_rows[ch] = rows
                peak_rows_by_channel.setdefault(ch, rows)

            unit_l = item.threshold_unit.lower()
            if item.algorithm == "template":
                score_mode = "corr"
                min_score = float(item.threshold)
            elif item.algorithm in ("peak_crossing", "basic") and unit_l in (
                "mv",
                "uv",
                "µv",
                "μv",
            ):
                score_mode = "amplitude"
                min_score = abs(
                    _threshold_to_signal_units(item.threshold, unit_l, waveform_units)
                )
            else:
                score_mode = "snr"
                min_score = float(item.threshold)

            def _make_assign_params(
                sigma: float,
                _item=item,
                _min=min_score,
                _mode=score_mode,
                _cfg=assign_cfg,
            ) -> Dict[str, Any]:
                if _item.algorithm == "template":
                    return {
                        "corr_threshold": float(_item.threshold),
                        "template_shape": _item.template_shape,
                        "template_width_ms": float(_item.template_width_ms),
                    }
                if _mode == "amplitude":
                    return {
                        "threshold": float(_min),
                        "polarity": _item.polarity,
                        "window_ms": max(1.0, float(_cfg.tolerance_ms) * 2.0),
                    }
                if _item.algorithm == "wavelet":
                    p = dict(_item.params or {})
                    p["threshold_sigma"] = float(_item.threshold)
                    return p
                p = dict(_item.params or {})
                p.setdefault("polarity", _item.polarity)
                p["z_thresh"] = float(_item.threshold)
                p.setdefault("use_mad", True)
                p.setdefault("min_distance_ms", float(_cfg.min_peak_distance_ms))
                return p

            for ch, rows in item_peak_rows.items():
                if assign_cfg.use_tracking:
                    ch_props = _detect_channel_tracks(
                        ch,
                        rows,
                        scoped_arrays,
                        item_peak_rows,
                        start,
                        fs_hz,
                        assign_blank,
                        assign_tol,
                        assign_merge_tol,
                        recency,
                        accepted,
                        assign_cfg,
                        waveform_units,
                        algorithm_name=item.tracking_algorithm(),
                        detector_params_fn=_make_assign_params,
                        score_filter_mode=score_mode,
                        min_score_value=min_score,
                        rule_item=item,
                        rule_index=rule_idx,
                        use_registry_tracker=use_registry_tracker,
                    )
                else:
                    ch_props = _detect_channel_bands(
                        ch,
                        rows,
                        scoped_arrays,
                        item_peak_rows,
                        start,
                        fs_hz,
                        assign_blank,
                        assign_tol,
                        assign_merge_tol,
                        recency,
                        accepted,
                        assign_cfg,
                        waveform_units,
                        algorithm_name=item.tracking_algorithm(),
                        detector_params_fn=_make_assign_params,
                        score_filter_mode=score_mode,
                        min_score_value=min_score,
                        rule_item=item,
                        rule_index=rule_idx,
                    )
                for p in ch_props:
                    p.algorithm_id = algo.id
                raw_assign_proposals.extend(ch_props)

                if assign_cfg.use_ads_discovery and stim_times_s is not None:
                    try:
                        st_arr = np.asarray(stim_times_s, dtype=np.float64)
                        ads_props = _detect_channel_ads_proposals(
                            ch,
                            rows,
                            scoped_arrays[ch],
                            st_arr,
                            start,
                            fs_hz,
                            assign_tol,
                            recency,
                            accepted,
                            assign_cfg,
                        )
                        for p in ads_props:
                            p.algorithm_id = algo.id
                        raw_assign_proposals.extend(ads_props)
                    except Exception:
                        pass

        proposals = _harmonize_rule_proposals(
            raw_assign_proposals,
            all_arrays,
            start,
            fs_hz,
            merge_tol,
            recency,
            accepted,
            config,
        )
    elif enabled_items:
        global_scan_channels = [
            str(c).strip()
            for c in (getattr(config, "scan_channels", None) or [])
            if str(c).strip() and str(c).strip() in all_arrays
        ]
        default_channels = (
            global_scan_channels if global_scan_channels else list(all_arrays.keys())
        )

        raw_rule_proposals: List[CandidateProposal] = []
        for rule_idx, item in enabled_items:
            target_channels = (
                [c for c in item.channels if c in all_arrays]
                if item.channels
                else list(default_channels)
            )
            if not target_channels:
                continue

            tpl_wf: Optional[np.ndarray] = None
            if item.algorithm == "template":
                tpl_wf = generate_template_shape(
                    item.template_shape,
                    fs_hz,
                    width_ms=item.template_width_ms,
                    custom_waveform=item.params.get("template_waveform"),
                )

            item_peak_rows: Dict[str, List[_PeakRow]] = {}
            for ch in target_channels:
                arr = all_arrays[ch]
                ch_max_idx = _max_sample_index(arr.shape[1], fs_hz, blank_samples, config)
                rows = [
                    _extract_peak_row_for_item(
                        arr[local],
                        fs_hz,
                        item,
                        config,
                        peak_finder,
                        blank_samples,
                        waveform_units,
                        template_waveform=tpl_wf,
                        max_idx=ch_max_idx,
                    )
                    for local in range(arr.shape[0])
                ]
                item_peak_rows[ch] = rows
                peak_rows_by_channel.setdefault(ch, rows)

            unit_l = item.threshold_unit.lower()
            if item.algorithm == "template":
                score_mode = "corr"
                min_score = float(item.threshold)
            elif item.algorithm in ("peak_crossing", "basic") and unit_l in (
                "mv",
                "uv",
                "µv",
                "μv",
            ):
                score_mode = "amplitude"
                min_score = abs(
                    _threshold_to_signal_units(item.threshold, unit_l, waveform_units)
                )
            else:
                score_mode = "snr"
                min_score = float(item.threshold)

            def _make_item_params(sigma: float, _item=item, _min=min_score, _mode=score_mode) -> Dict[str, Any]:
                if _item.algorithm == "template":
                    return {
                        "corr_threshold": float(_item.threshold),
                        "template_shape": _item.template_shape,
                        "template_width_ms": float(_item.template_width_ms),
                    }
                if _mode == "amplitude":
                    return {
                        "threshold": float(_min),
                        "polarity": _item.polarity,
                        "window_ms": max(1.0, float(config.tolerance_ms) * 2.0),
                    }
                if _item.algorithm == "wavelet":
                    p = dict(_item.params or {})
                    p["threshold_sigma"] = float(_item.threshold)
                    return p
                p = dict(_item.params or {})
                p.setdefault("polarity", _item.polarity)
                p["z_thresh"] = float(_item.threshold)
                p.setdefault("use_mad", True)
                p.setdefault("min_distance_ms", float(config.min_peak_distance_ms))
                return p

            use_tracking = bool(getattr(config, "use_tracking", False))
            use_registry_tracker = peak_finder is _registry_peak_finder
            for ch, rows in item_peak_rows.items():
                if use_tracking:
                    raw_rule_proposals.extend(
                        _detect_channel_tracks(
                            ch,
                            rows,
                            all_arrays,
                            item_peak_rows,
                            start,
                            fs_hz,
                            blank_samples,
                            tolerance,
                            merge_tol,
                            recency,
                            accepted,
                            config,
                            waveform_units,
                            algorithm_name=item.tracking_algorithm(),
                            detector_params_fn=_make_item_params,
                            score_filter_mode=score_mode,
                            min_score_value=min_score,
                            rule_item=item,
                            rule_index=rule_idx,
                            use_registry_tracker=use_registry_tracker,
                        )
                    )
                else:
                    raw_rule_proposals.extend(
                        _detect_channel_bands(
                            ch,
                            rows,
                            all_arrays,
                            item_peak_rows,
                            start,
                            fs_hz,
                            blank_samples,
                            tolerance,
                            merge_tol,
                            recency,
                            accepted,
                            config,
                            waveform_units,
                            algorithm_name=item.tracking_algorithm(),
                            detector_params_fn=_make_item_params,
                            score_filter_mode=score_mode,
                            min_score_value=min_score,
                            rule_item=item,
                            rule_index=rule_idx,
                        )
                    )

        proposals = _harmonize_rule_proposals(
            raw_rule_proposals,
            all_arrays,
            start,
            fs_hz,
            merge_tol,
            recency,
            accepted,
            config,
        )
    else:
        # Legacy single/ensemble mode
        for channel, arr in all_arrays.items():
            ch_max_idx = _max_sample_index(arr.shape[1], fs_hz, blank_samples, config)
            peak_rows_by_channel[channel] = [
                _extract_peak_row(
                    arr[local], fs_hz, config, peak_finder, blank_samples, max_idx=ch_max_idx
                )
                for local in range(arr.shape[0])
            ]
        use_tracking = bool(getattr(config, "use_tracking", False))
        enabled_algos = [
            str(a).strip()
            for a in (getattr(config, "enabled_algorithms", None) or [])
            if str(a).strip()
        ]
        use_registry_tracker = (
            peak_finder is _registry_peak_finder and len(enabled_algos) <= 1
        )
        for channel, rows in peak_rows_by_channel.items():
            if use_tracking:
                proposals.extend(
                    _detect_channel_tracks(
                        channel,
                        rows,
                        all_arrays,
                        peak_rows_by_channel,
                        start,
                        fs_hz,
                        blank_samples,
                        tolerance,
                        merge_tol,
                        recency,
                        accepted,
                        config,
                        waveform_units,
                        algorithm_name=str(config.algorithm or "zscore"),
                        detector_params_fn=lambda sigma: _detector_params(config, sigma),
                        score_filter_mode="snr",
                        min_score_value=float(config.min_peak_snr),
                        use_registry_tracker=use_registry_tracker,
                    )
                )
            else:
                proposals.extend(
                    _detect_channel_bands(
                        channel,
                        rows,
                        all_arrays,
                        peak_rows_by_channel,
                        start,
                        fs_hz,
                        blank_samples,
                        tolerance,
                        merge_tol,
                        recency,
                        accepted,
                        config,
                        waveform_units,
                        algorithm_name=str(config.algorithm or "zscore"),
                        detector_params_fn=lambda sigma: _detector_params(config, sigma),
                        score_filter_mode="snr",
                        min_score_value=float(config.min_peak_snr),
                    )
                )

    if bool(getattr(config, "use_ads_discovery", False)):
        # Build or normalize stimulus timestamps for the scanned window
        for channel, arr in all_arrays.items():
            n_sw = int(arr.shape[0])
            if n_sw < 8:
                continue
            rows = peak_rows_by_channel.get(channel)
            if rows is None:
                ch_max_idx = _max_sample_index(arr.shape[1], fs_hz, blank_samples, config)
                rows = [
                    _extract_peak_row(
                        arr[local], fs_hz, config, peak_finder, blank_samples, max_idx=ch_max_idx
                    )
                    for local in range(n_sw)
                ]
            if stim_times_s is not None and len(stim_times_s) >= n_sw:
                st_arr = np.asarray(stim_times_s[:n_sw], dtype=np.float64)
            else:
                # Fallback to 0.25 Hz uniform spacing if stimulus times were not supplied
                st_arr = np.arange(n_sw, dtype=np.float64) * 4.0
            try:
                proposals.extend(
                    _detect_channel_ads_proposals(
                        channel,
                        rows,
                        arr,
                        st_arr,
                        start,
                        fs_hz,
                        tolerance,
                        recency,
                        accepted,
                        config,
                    )
                )
            except Exception:  # noqa: BLE001 - ADS discovery is best-effort
                logger.debug("ADS candidate discovery failed on %s", channel, exc_info=True)

    if not proposals:
        return []

    # Optional second pass: rebuild a multi-channel template from the best
    # hits and re-detect each sweep around the band center (or traced trajectory).
    if config.template_refine:
        proposals.sort(key=lambda p: p.score, reverse=True)
        refine_budget = max(1, int(config.max_candidates))
        for i, proposal in enumerate(proposals[:refine_budget]):
            if proposal.hits < 3:
                continue
            arr = all_arrays.get(proposal.channel)
            if arr is None:
                continue
            local_sweeps = range(int(arr.shape[0]))
            try:
                proposals[i] = _refine_proposal(
                    proposal,
                    all_arrays,
                    local_sweeps,
                    start,
                    fs_hz,
                    config,
                )
            except Exception:  # noqa: BLE001 - refinement is best-effort
                logger.debug("Candidate template refinement failed", exc_info=True)
            proposals[i].hits = len(proposals[i].samples_by_sweep)
            ordered_stims = sorted(proposals[i].samples_by_sweep.keys())
            values = np.asarray(
                [proposals[i].samples_by_sweep[s] for s in ordered_stims],
                dtype=np.float64,
            )
            if values.size:
                latencies_ms = values / fs_hz * 1000.0
                proposals[i].evidence.hit_count = int(values.size)
                proposals[i].evidence.jitter_ms = _drift_aware_jitter_ms(
                    latencies_ms,
                    allow_drift=bool(getattr(config, "use_tracking", False)),
                )
            proposals[i].score = _score_proposal(
                proposals[i].hits,
                proposals[i].evidence.jitter_ms,
                proposals[i].snr,
                proposals[i].evidence.waveform_score,
                proposals[i].evidence.recency_score,
                proposals[i].evidence.footprint_score,
                proposals[i].evidence.distinctiveness,
                config,
                n_sweeps=int(arr.shape[0]),
            )
            if proposals[i].template_refined and proposals[i].reason and "template refined" not in proposals[i].reason:
                proposals[i].reason = f"{proposals[i].reason} + template refined"

    # Non-max suppression.
    proposals.sort(key=lambda p: (p.score, p.hits), reverse=True)
    kept: List[CandidateProposal] = []
    per_channel: Dict[str, int] = {}
    for proposal in proposals:
        if len(kept) >= int(config.max_candidates):
            break
        if per_channel.get(proposal.channel, 0) >= int(config.max_per_channel):
            continue
        suppress = False
        for other in kept:
            if other.channel != proposal.channel:
                continue
            if _proposals_spatially_close(
                other, proposal, max(merge_tol, proposal.latency_tolerance_samples)
            ):
                corr = abs(
                    _snippet_correlation(other._mean_waveform, proposal._mean_waveform)
                )
                # High waveform similarity at the same latency is a duplicate;
                # genuinely different waveforms may coexist in one band.
                if corr >= 0.5:
                    suppress = True
                    break
        if suppress:
            continue
        kept.append(proposal)
        per_channel[proposal.channel] = per_channel.get(proposal.channel, 0) + 1

    accepted_named = _normalize_existing_units_named(existing_units)
    if accepted_named:
        for prop in kept:
            tol_p = max(
                1,
                int(round(max(float(tolerance), float(prop.latency_tolerance_samples)))),
            )
            u_name, frac, cnt = _best_existing_overlap(
                prop.channel, prop.samples_by_sweep, accepted_named, tol_p
            )
            prop.overlap_unit_name = u_name
            prop.overlap_fraction = frac
            prop.overlap_count = cnt
    return kept
