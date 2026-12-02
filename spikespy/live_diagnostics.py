"""Pure, Qt-free live-mode diagnostics for unit tracking health, electrode quality, and stimulus watchdog.

All functions operate on plain numpy arrays / Python lists so they can run
fast on throttled UI ticks or in background tests without Qt dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np


@dataclass
class UnitLiveHealth:
    """Real-time tracking health summary for one tracked unit."""

    unit_index: int
    name: str
    channel: str
    status: str  # "locked", "drifting", "lost", "idle"
    consecutive_misses: int = 0
    recent_hit_rate: float = 0.0
    latency_drift_ms: float = 0.0
    last_latency_ms: Optional[float] = None
    recent_latencies_ms: List[float] = field(default_factory=list)
    summary: str = ""


@dataclass
class ChannelSignalDiagnostics:
    """Real-time signal quality diagnostics for one channel."""

    channel: str
    rms: float = 0.0
    mad_sigma: float = 0.0
    peak_abs: float = 0.0
    clipping: bool = False
    hum_ratio: float = 0.0
    status: str = "ok"  # "ok", "clipping", "hum", "noisy", "flat"
    summary: str = ""


@dataclass
class StimWatchdogStatus:
    """Live stimulus frequency & inter-stimulus interval (ISI) watchdog state."""

    stim_count: int = 0
    stim_rate_hz: float = 0.0
    last_isi_s: float = 0.0
    median_isi_s: float = 0.0
    seconds_since_last_stim: float = 0.0
    status: str = "idle"  # "idle", "ok", "stalled", "double_trigger", "irregular"
    label: str = "Stim: waiting"


def _extract_sample_idx(item: Any) -> Optional[int]:
    if item is None:
        return None
    val = item[0] if isinstance(item, (tuple, list)) and len(item) > 0 else item
    try:
        idx = int(val)
        return idx if idx >= 0 else None
    except (TypeError, ValueError):
        return None


def compute_units_live_health(
    spike_groups: Sequence[Any],
    n_sweeps: int,
    fs_hz: float,
    *,
    window_sweeps: int = 20,
    drift_threshold_ms: float = 1.5,
    lost_misses: int = 3,
) -> List[UnitLiveHealth]:
    """Compute per-unit live tracking health (locked / drifting / lost / idle)."""
    fs = float(fs_hz or 0.0)
    if fs <= 0.0:
        fs = 30000.0
    total = max(0, int(n_sweeps or 0))
    win = max(4, int(window_sweeps))
    results: List[UnitLiveHealth] = []

    for unit_idx, sg in enumerate(spike_groups or []):
        ev = getattr(sg, "event", None)
        name = str(getattr(ev, "name", "") or f"unit_{unit_idx}").strip()
        channel = str(
            getattr(sg, "channel", "") or getattr(sg, "tracking_channel", "") or ""
        ).strip()
        idx_arr = getattr(sg, "idx_arr", None) or []

        # Skip placeholder empty unit_0 only if it has never had spikes and name is empty/default?
        # Keep all units with at least 1 spike or auto_track enabled so live strip stays uncluttered.
        all_hits: List[tuple] = []
        limit = min(len(idx_arr), total) if total > 0 else len(idx_arr)
        for stim in range(limit):
            s = _extract_sample_idx(idx_arr[stim])
            if s is not None:
                all_hits.append((stim, s))

        auto_track = bool(getattr(sg, "auto_track", False))
        if not all_hits and not auto_track:
            continue

        if not all_hits or total == 0:
            results.append(
                UnitLiveHealth(
                    unit_index=unit_idx,
                    name=name,
                    channel=channel,
                    status="idle",
                    summary=f"{name}: Idle",
                )
            )
            continue

        last_hit_stim = all_hits[-1][0]
        consecutive_misses = max(0, (total - 1) - last_hit_stim)

        win_start = max(0, total - win)
        recent_hits = [(st, s) for st, s in all_hits if st >= win_start]
        denom = max(1, total - win_start)
        recent_hit_rate = len(recent_hits) / float(denom)

        recent_lats_ms = [(s / fs) * 1000.0 for _, s in recent_hits[-12:]]
        last_lat_ms = (all_hits[-1][1] / fs) * 1000.0

        drift_ms = 0.0
        if len(recent_lats_ms) >= 6:
            tail = recent_lats_ms[-3:]
            head = recent_lats_ms[:-3]
            drift_ms = float(np.median(tail) - np.median(head))
        elif len(all_hits) >= 4:
            all_lats = [(s / fs) * 1000.0 for _, s in all_hits[-10:]]
            half = max(1, len(all_lats) // 2)
            drift_ms = float(np.median(all_lats[half:]) - np.median(all_lats[:half]))

        if consecutive_misses >= int(lost_misses):
            status = "lost"
            summary = f"{name}: Lost ({consecutive_misses} misses)"
        elif abs(drift_ms) >= float(drift_threshold_ms):
            status = "drifting"
            summary = f"{name}: Drifting ({drift_ms:+.2f} ms)"
        else:
            status = "locked"
            summary = f"{name}: Locked ({last_lat_ms:.1f} ms)"

        results.append(
            UnitLiveHealth(
                unit_index=unit_idx,
                name=name,
                channel=channel,
                status=status,
                consecutive_misses=int(consecutive_misses),
                recent_hit_rate=float(recent_hit_rate),
                latency_drift_ms=float(drift_ms),
                last_latency_ms=float(last_lat_ms),
                recent_latencies_ms=recent_lats_ms,
                summary=summary,
            )
        )
    return results


def compute_channel_diagnostics(
    traces_by_channel: Mapping[str, np.ndarray],
    fs_hz: float,
    *,
    clip_threshold: Optional[float] = None,
    hum_ratio_threshold: float = 0.35,
) -> List[ChannelSignalDiagnostics]:
    """Compute per-channel RMS, MAD noise floor, clipping, and 50/60 Hz hum ratio."""
    fs = float(fs_hz or 0.0)
    out: List[ChannelSignalDiagnostics] = []
    for ch, raw in (traces_by_channel or {}).items():
        arr = np.asarray(getattr(raw, "magnitude", raw), dtype=np.float64)
        if arr.ndim > 1:
            # Use the latest sweep for live responsiveness
            arr = arr[-1] if arr.shape[0] > 0 else arr.ravel()
        arr = arr.ravel()
        if arr.size == 0:
            continue

        med = float(np.median(arr))
        centered = arr - med
        rms = float(np.sqrt(np.mean(centered * centered)))
        mad = float(np.median(np.abs(centered)))
        mad_sigma = float(mad / 0.6745) if mad > 0 else rms
        peak_abs = float(np.max(np.abs(centered)))

        # Clipping detection: either explicit threshold or >= 5 consecutive saturated samples at peak
        clipping = False
        if clip_threshold is not None and peak_abs >= float(clip_threshold):
            clipping = True
        elif arr.size >= 16 and peak_abs > 1e-6:
            at_rail = np.abs(centered) >= (0.999 * peak_abs)
            if int(np.sum(at_rail)) >= max(6, int(0.02 * arr.size)):
                # Check for flat-topped run of >= 4 samples
                padded = np.concatenate(([False], at_rail, [False]))
                edges = np.diff(padded.astype(np.int8))
                starts = np.where(edges == 1)[0]
                ends = np.where(edges == -1)[0]
                if starts.size and int(np.max(ends - starts)) >= 4:
                    clipping = True

        # 50/60 Hz line-noise power ratio (only meaningful if trace >= 40 ms)
        hum_ratio = 0.0
        if fs > 0 and arr.size >= max(64, int(0.04 * fs)):
            spec = np.abs(np.fft.rfft(centered)) ** 2
            freqs = np.fft.rfftfreq(arr.size, d=1.0 / fs)
            total_power = float(np.sum(spec[1:]))  # exclude DC
            if total_power > 1e-18:
                hum_mask = ((freqs >= 47.0) & (freqs <= 53.0)) | (
                    (freqs >= 57.0) & (freqs <= 63.0)
                )
                hum_ratio = float(np.sum(spec[hum_mask]) / total_power)

        if rms <= 1e-9:
            status = "flat"
            summary = f"{ch}: Flat"
        elif clipping:
            status = "clipping"
            summary = f"{ch}: CLIPPING (peak {peak_abs:.3g})"
        elif hum_ratio >= float(hum_ratio_threshold):
            status = "hum"
            summary = f"{ch}: 50/60Hz Hum ({hum_ratio:.0%})"
        else:
            status = "ok"
            summary = f"{ch}: σ={mad_sigma:.3g}, RMS={rms:.3g}"

        out.append(
            ChannelSignalDiagnostics(
                channel=str(ch),
                rms=rms,
                mad_sigma=mad_sigma,
                peak_abs=peak_abs,
                clipping=clipping,
                hum_ratio=hum_ratio,
                status=status,
                summary=summary,
            )
        )
    return out


def compute_stim_watchdog(
    event_times_s: Sequence[float],
    *,
    now_elapsed_s: Optional[float] = None,
    double_trigger_s: float = 0.05,
    stall_factor: float = 3.0,
    min_stall_s: float = 5.0,
) -> StimWatchdogStatus:
    """Compute live stimulus rate / ISI and flag stalled or double-triggered TTLs."""
    times = np.asarray(
        getattr(event_times_s, "magnitude", event_times_s) if event_times_s is not None else [],
        dtype=np.float64,
    ).ravel()
    n = int(times.size)
    if n == 0:
        return StimWatchdogStatus(
            stim_count=0, status="idle", label="Stim: waiting"
        )
    if n == 1:
        since = (
            max(0.0, float(now_elapsed_s) - float(times[-1]))
            if now_elapsed_s is not None
            else 0.0
        )
        return StimWatchdogStatus(
            stim_count=1,
            seconds_since_last_stim=since,
            status="ok",
            label="Stim: 1 sweep",
        )

    isis = np.diff(times[-25:])
    pos_isis = isis[isis > 0]
    last_isi = float(isis[-1]) if isis.size else 0.0
    median_isi = float(np.median(pos_isis)) if pos_isis.size else max(last_isi, 1e-6)
    rate_hz = 1.0 / median_isi if median_isi > 1e-6 else 0.0
    since = (
        max(0.0, float(now_elapsed_s) - float(times[-1]))
        if now_elapsed_s is not None
        else 0.0
    )

    stall_limit = max(float(min_stall_s), float(stall_factor) * median_isi)
    if last_isi <= float(double_trigger_s):
        status = "double_trigger"
        label = f"⚠ Double TTL ({last_isi * 1000.0:.0f} ms)"
    elif now_elapsed_s is not None and since >= stall_limit:
        status = "stalled"
        label = f"⚠ Stim stalled ({since:.0f}s)"
    elif pos_isis.size >= 4 and abs(last_isi - median_isi) > 0.5 * median_isi:
        status = "irregular"
        label = f"Stim: {rate_hz:.2f} Hz (ISI {last_isi:.2f}s)"
    else:
        status = "ok"
        label = f"Stim: {rate_hz:.2f} Hz (ISI {median_isi:.2f}s)"

    return StimWatchdogStatus(
        stim_count=n,
        stim_rate_hz=float(rate_hz),
        last_isi_s=float(last_isi),
        median_isi_s=float(median_isi),
        seconds_since_last_stim=float(since),
        status=status,
        label=label,
    )
