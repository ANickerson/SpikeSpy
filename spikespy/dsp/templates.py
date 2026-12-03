from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.signal import fftconvolve, find_peaks

from spikespy.processing import MultiChannelTemplateMatcher


def compute_single_channel_template_conv(
    trace: np.ndarray,
    template: np.ndarray,
    peak_height_sigma: float = 2.0,
    min_distance: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized FFT template convolution and peak indices for a 1D trace."""
    tr = np.asarray(trace, dtype=np.float64).ravel()
    tmpl = np.asarray(template, dtype=np.float64).ravel()
    if tr.size == 0 or tmpl.size == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_f

    tmpl_centered = tmpl - np.mean(tmpl)
    norm = float(np.linalg.norm(tmpl_centered))
    if norm > 0:
        tmpl_norm = tmpl_centered / norm
    else:
        tmpl_norm = tmpl_centered

    conv = fftconvolve(tr - np.mean(tr), tmpl_norm[::-1], mode="same")
    std_conv = float(np.std(conv))
    conv_norm = conv / (std_conv if std_conv > 0 else 1.0)
    peaks, _ = find_peaks(conv_norm, height=peak_height_sigma, distance=max(1, int(min_distance)))
    return conv_norm, peaks.astype(np.int64), conv_norm[peaks].astype(np.float64)


def compute_multi_channel_sweep_conv(
    channel_traces: Dict[int, np.ndarray],
    templates: Dict[int, np.ndarray],
    weights: Optional[Dict[int, float]] = None,
    polarity: str = "positive",
    min_distance: int = 10,
    prominence_std: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute composite multi-channel template convolution score and extract candidate peaks."""
    if not channel_traces or not templates:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_f

    composite: Optional[np.ndarray] = None
    total_w = 0.0
    for ch, tmpl in templates.items():
        if ch not in channel_traces:
            continue
        raw = np.asarray(channel_traces[ch], dtype=np.float64).ravel()
        t = np.asarray(tmpl, dtype=np.float64).ravel()
        if raw.size == 0 or t.size == 0:
            continue
        w = float(weights.get(ch, 1.0)) if weights is not None else 1.0
        t_c = t - np.mean(t)
        t_norm = float(np.linalg.norm(t_c))
        if t_norm > 0:
            t_c = t_c / t_norm
        c = fftconvolve(raw - np.mean(raw), t_c[::-1], mode="same")
        if composite is None:
            composite = w * c
        else:
            n = min(composite.size, c.size)
            composite = composite[:n] + w * c[:n]
        total_w += w

    if composite is None or composite.size == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_f

    if total_w > 0:
        composite = composite / total_w

    search_sig = -composite if polarity == "negative" else composite
    prom = max(float(np.std(search_sig)) * float(prominence_std), 1e-12)
    peaks, _ = find_peaks(search_sig, distance=max(1, int(min_distance)), prominence=prom)
    return composite, peaks.astype(np.int64), composite[peaks].astype(np.float64)


def correlate_template_aligned(
    sweep: np.ndarray,
    template: np.ndarray,
    anchor_idx: Optional[int] = None,
) -> np.ndarray:
    """Compute cross-correlation of ``sweep`` with ``template`` aligned to ``anchor_idx``.

    Returns a float32 array of the same length as ``sweep`` whose value at index
    ``t`` is the normalized matched-filter score for a template occurrence whose
    anchor sample (``template[anchor_idx]``) lands at ``sweep[t]``.
    """
    sweep_arr = np.asarray(sweep, dtype=np.float32).ravel()
    n = sweep_arr.size
    if n == 0:
        return np.empty(0, dtype=np.float32)

    tpl = np.asarray(template, dtype=np.float32).ravel()[:n]
    m = tpl.size
    if m == 0:
        return np.zeros(n, dtype=np.float32)

    if anchor_idx is None:
        anchor = m // 2
    else:
        anchor = max(0, min(int(anchor_idx), m - 1))

    sweep_centered = sweep_arr - float(np.mean(sweep_arr))
    std_sweep = float(np.std(sweep_centered))
    norm_sweep = (sweep_centered / (std_sweep if std_sweep > 1e-8 else 1.0)).astype(
        np.float32, copy=False
    )

    tpl_centered = tpl - float(np.mean(tpl))
    std_tpl = float(np.std(tpl_centered))
    norm_tpl = (tpl_centered / (std_tpl if std_tpl > 1e-8 else 1.0)).astype(
        np.float32, copy=False
    )

    # Cross-correlation via reversed-template FFT convolution.
    # For a template occurrence anchored at t_s, scipy's mode="same" places the
    # peak at: t_s + (m - 1 - anchor) - (m - 1) // 2.
    raw = fftconvolve(norm_sweep, norm_tpl[::-1], mode="same").astype(np.float32)
    shift = (m - 1 - anchor) - ((m - 1) // 2)

    if shift == 0:
        aligned = raw[:n].copy()
    else:
        aligned = np.zeros(n, dtype=np.float32)
        if shift > 0:
            if shift < n:
                aligned[: n - shift] = raw[shift:n]
        else:
            s = -shift
            if s < n:
                aligned[s:n] = raw[: n - s]

    # Zero incomplete edge overlaps where the template extends past sweep bounds.
    if anchor > 0:
        aligned[:anchor] = 0.0
    post = m - 1 - anchor
    if post > 0:
        aligned[max(0, n - post) :] = 0.0

    return aligned


def extract_conv_peaks(
    conv_row: Optional[np.ndarray],
    percentile: float = 99.0,
    min_distance: int = 1,
    max_peaks: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract aligned peak sample indices and scores from a correlation row.

    Returns ``(peaks, scores)`` sorted by ascending sample index.
    """
    if conv_row is None or len(conv_row) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    arr = np.asarray(conv_row, dtype=np.float32).ravel()
    n = arr.size
    margin = min(1000, max(1, n // 10))
    inner = arr[margin:-margin] if n > 2 * margin else arr
    if inner.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    thresh = max(float(np.percentile(inner, percentile)), 1e-6)
    peaks, _ = find_peaks(arr, height=thresh, distance=max(1, int(min_distance)))
    if peaks.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    if max_peaks is not None and peaks.size > max_peaks:
        top_order = np.argsort(arr[peaks])[::-1][: int(max_peaks)]
        peaks = np.sort(peaks[top_order])

    peaks_i = peaks.astype(np.int64, copy=False)
    scores_f = arr[peaks_i].astype(np.float32, copy=False)
    return peaks_i, scores_f


__all__ = [
    "MultiChannelTemplateMatcher",
    "compute_single_channel_template_conv",
    "compute_multi_channel_sweep_conv",
    "correlate_template_aligned",
    "extract_conv_peaks",
]
