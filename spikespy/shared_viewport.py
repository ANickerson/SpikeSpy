"""Shared viewport (X / Y / stimulation window) synchronization and unit-referenced bounds.

This module defines:
- A canonical viewport sync specification stored inside ``visual_settings["viewport_sync"]``
  on both ``ViewerState.shared_channel_sets`` and ``ContainerViewerState``.
- Pure coordinate conversion helpers (ms <-> samples / seconds) and unit-referenced
  bound computation (min/max latency, amplitude, and stimulation window around the
  focal ``stimno``).
- A reusable ``SharedViewportControlWidget`` for configuring sync toggles, unit
  reference, window direction (centered / trailing / leading / all), N stims, padding,
  and a 1-click lock/unlock toggle.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import quantities as pq
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

VALID_WINDOW_MODES = ("centered", "trailing", "leading", "all")


def default_viewport_sync() -> Dict[str, Any]:
    """Return a fresh default viewport synchronization configuration."""
    return {
        "sync_x": False,
        "sync_y": False,
        "sync_stims": False,
        "x_range_ms": None,
        "y_range": None,
        "stim_range": None,
        "n_stims_pre": 5,
        "n_stims_post": 5,
        # Unit-referenced dynamic bounds
        "unit_ref_locked": False,
        "unit_ref": "active",  # "active" or int unit index
        "unit_ref_x": True,
        "unit_ref_y": True,
        "unit_ref_stims": True,
        "unit_window_mode": "centered",  # "centered" | "trailing" | "leading" | "all"
        "unit_n_stims": 20,  # N stimulations from focal point (0 => all)
        "unit_x_pad_ms": 5.0,
        "unit_y_pad_frac": 0.15,
    }


def normalize_viewport_sync(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge a partial or persisted viewport sync dict onto defaults."""
    spec = default_viewport_sync()
    if not isinstance(raw, dict):
        return spec

    for key in (
        "sync_x",
        "sync_y",
        "sync_stims",
        "unit_ref_locked",
        "unit_ref_x",
        "unit_ref_y",
        "unit_ref_stims",
    ):
        if key in raw:
            spec[key] = bool(raw[key])

    for key in ("x_range_ms", "y_range", "stim_range"):
        if key in raw:
            val = raw[key]
            if (
                isinstance(val, (list, tuple))
                and len(val) == 2
                and val[0] is not None
                and val[1] is not None
            ):
                a, b = float(val[0]), float(val[1])
                spec[key] = (min(a, b), max(a, b))
            else:
                spec[key] = None

    for key in ("n_stims_pre", "n_stims_post", "unit_n_stims"):
        if key in raw and raw[key] is not None:
            try:
                spec[key] = max(0, int(raw[key]))
            except (TypeError, ValueError):
                pass

    if "unit_x_pad_ms" in raw and raw["unit_x_pad_ms"] is not None:
        try:
            spec["unit_x_pad_ms"] = max(0.0, float(raw["unit_x_pad_ms"]))
        except (TypeError, ValueError):
            pass

    if "unit_y_pad_frac" in raw and raw["unit_y_pad_frac"] is not None:
        try:
            spec["unit_y_pad_frac"] = max(0.0, float(raw["unit_y_pad_frac"]))
        except (TypeError, ValueError):
            pass

    if "unit_window_mode" in raw:
        wm = str(raw["unit_window_mode"] or "centered").lower()
        spec["unit_window_mode"] = wm if wm in VALID_WINDOW_MODES else "centered"

    if "unit_ref" in raw:
        ur = raw["unit_ref"]
        if ur is None or str(ur).lower() == "active":
            spec["unit_ref"] = "active"
        else:
            try:
                spec["unit_ref"] = max(0, int(ur))
            except (TypeError, ValueError):
                spec["unit_ref"] = "active"

    return spec


def get_sampling_rate_hz(state: Any) -> Optional[float]:
    """Extract sampling rate in Hz from ViewerState / ContainerViewerState."""
    if state is None:
        return None
    sr = getattr(state, "sampling_rate", None)
    if sr is None:
        sig = getattr(state, "analog_signal", None)
        if sig is not None:
            sr = getattr(sig, "sampling_rate", None)
    if sr is None:
        return None
    try:
        if hasattr(sr, "rescale"):
            return float(sr.rescale(pq.Hz).magnitude)
        if hasattr(sr, "magnitude"):
            return float(sr.magnitude)
        return float(sr)
    except Exception:
        return None


def sample_to_ms(sample: float, sr_hz: float, pre_offset_s: float = 0.0) -> float:
    pre_samples = int(round(float(pre_offset_s or 0.0) * sr_hz))
    return ((float(sample) - pre_samples) / sr_hz) * 1000.0


def ms_to_sample(ms: float, sr_hz: float, pre_offset_s: float = 0.0) -> float:
    pre_samples = int(round(float(pre_offset_s or 0.0) * sr_hz))
    return (float(ms) / 1000.0) * sr_hz + pre_samples


def compute_stim_window(
    focal_stimno: int,
    n_stims: int,
    window_mode: str,
    total_stims: int,
) -> Tuple[int, int]:
    """Compute inclusive ``(s_min, s_max)`` stimulation index bounds around ``focal_stimno``."""
    if total_stims <= 0:
        return (0, 0)
    max_idx = total_stims - 1
    focal = max(0, min(int(focal_stimno), max_idx))
    n = max(0, int(n_stims))
    mode = str(window_mode or "centered").lower()

    if mode == "all" or n == 0:
        return (0, max_idx)
    if mode == "trailing":
        return (max(0, focal - n), focal)
    if mode == "leading":
        return (focal, min(max_idx, focal + n))
    # Default: "centered"
    return (max(0, focal - n), min(max_idx, focal + n))


def _resolve_unit_idx(state: Any, unit_ref: Any) -> Optional[int]:
    if state is None:
        return None
    spike_groups = getattr(state, "spike_groups", None) or []
    if not spike_groups:
        return None
    if unit_ref == "active" or unit_ref is None:
        idx = int(getattr(state, "cur_spike_group", 0) or 0)
    else:
        try:
            idx = int(unit_ref)
        except (TypeError, ValueError):
            return None
    if 0 <= idx < len(spike_groups):
        return idx
    return None


def _collect_unit_spikes_in_window(
    state: Any,
    sg: Any,
    s_min: int,
    s_max: int,
    sr_hz: Optional[float],
    pre_offset_s: float,
) -> List[Tuple[int, float, Optional[int]]]:
    """Return list of ``(sweep_idx, latency_ms, sample_idx)`` for spikes in ``[s_min, s_max]``."""
    results: Dict[int, Tuple[float, Optional[int]]] = {}

    idx_arr = getattr(sg, "_idx_arr", None)
    if idx_arr is not None and sr_hz and sr_hz > 0:
        lo = max(0, s_min)
        hi = min(len(idx_arr) - 1, s_max)
        for sw in range(lo, hi + 1):
            item = idx_arr[sw]
            if item is None:
                continue
            sample = item[0] if isinstance(item, (tuple, list)) else item
            if sample is None:
                continue
            try:
                sample_f = float(sample)
                if np.isnan(sample_f):
                    continue
            except (TypeError, ValueError):
                continue
            lat_ms = sample_to_ms(sample_f, sr_hz, pre_offset_s)
            results[sw] = (lat_ms, int(round(sample_f)))

    event_signal = getattr(state, "event_signal", None)
    ev = getattr(sg, "event", None)
    if (
        event_signal is not None
        and len(event_signal) > 0
        and ev is not None
        and len(ev) > 0
    ):
        ev_s = (
            ev.rescale(pq.s).magnitude
            if hasattr(ev, "rescale")
            else np.asarray(ev, dtype=np.float64)
        )
        stim_s = (
            event_signal.rescale(pq.s).magnitude
            if hasattr(event_signal, "rescale")
            else np.asarray(event_signal, dtype=np.float64)
        )
        ev_s = np.asarray(ev_s, dtype=np.float64).ravel()
        stim_s = np.asarray(stim_s, dtype=np.float64).ravel()
        stim_starts = stim_s - pre_offset_s
        idx_sweeps = np.searchsorted(stim_starts, ev_s, side="right") - 1
        valid_mask = (
            (idx_sweeps >= s_min) & (idx_sweeps <= s_max) & (idx_sweeps < len(stim_s))
        )
        for sw, t_ev in zip(idx_sweeps[valid_mask], ev_s[valid_mask]):
            sw_i = int(sw)
            if sw_i in results:
                continue
            dt_ms = float((t_ev - stim_s[sw_i]) * 1000.0)
            if dt_ms >= -pre_offset_s * 1000.0 - 1e-6:
                sample_i = (
                    int(round(ms_to_sample(dt_ms, sr_hz, pre_offset_s)))
                    if (sr_hz and sr_hz > 0)
                    else None
                )
                results[sw_i] = (dt_ms, sample_i)

    return [(sw, lat, samp) for sw, (lat, samp) in sorted(results.items())]


def _get_erp_arrays_for_channels(
    state: Any, channels: Optional[Sequence[str]]
) -> List[np.ndarray]:
    """Fetch 2D ``(n_sweeps, n_samples)`` ERP arrays for the given channels (or active channel)."""
    arrays: List[np.ndarray] = []
    if state is None:
        return arrays

    def _to_2d(erp_obj) -> Optional[np.ndarray]:
        if erp_obj is None:
            return None
        arr = (
            erp_obj.magnitude if hasattr(erp_obj, "magnitude") else np.asarray(erp_obj)
        )
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[:, :, 0]
        if arr.ndim == 2 and arr.size > 0:
            return arr
        return None

    ch_list = [str(c) for c in (channels or []) if str(c).strip()]
    if ch_list and hasattr(state, "get_channel_erp"):
        for ch in ch_list:
            try:
                erp = state.get_channel_erp(ch)
            except Exception:
                erp = None
            arr = _to_2d(erp)
            if arr is not None:
                arrays.append(arr)

    if not arrays:
        erp = getattr(state, "analog_signal_erp", None)
        if erp is None and hasattr(state, "get_erp"):
            try:
                erp = state.get_erp()
            except Exception:
                erp = None
        arr = _to_2d(erp)
        if arr is not None:
            arrays.append(arr)

    return arrays


def resolve_unit_viewport_ranges(
    state: Any,
    spec: Dict[str, Any],
    focal_stimno: Optional[int] = None,
    channels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute unit-referenced ``x_range_ms``, ``y_range``, and ``stim_range``."""
    norm = normalize_viewport_sync(spec)
    out: Dict[str, Any] = {
        "x_range_ms": None,
        "y_range": None,
        "stim_range": None,
        "n_stims_pre": None,
        "n_stims_post": None,
    }
    if state is None:
        return out

    event_signal = getattr(state, "event_signal", None)
    total_stims = len(event_signal) if event_signal is not None else 0
    if total_stims <= 0:
        erp = getattr(state, "analog_signal_erp", None)
        if erp is not None:
            total_stims = len(erp)

    focal = (
        int(getattr(state, "stimno", 0) or 0)
        if focal_stimno is None
        else int(focal_stimno)
    )
    s_min, s_max = compute_stim_window(
        focal, norm["unit_n_stims"], norm["unit_window_mode"], total_stims
    )

    if norm["unit_ref_stims"] and total_stims > 0:
        out["stim_range"] = (float(s_min), float(s_max))
        out["n_stims_pre"] = max(0, focal - s_min)
        out["n_stims_post"] = max(0, s_max - focal)

    unit_idx = _resolve_unit_idx(state, norm["unit_ref"])
    if unit_idx is None:
        return out

    sg = state.spike_groups[unit_idx]
    sr_hz = get_sampling_rate_hz(state)
    pre_offset_s = float(getattr(state, "pre_offset_s", 0.0) or 0.0)

    spikes = _collect_unit_spikes_in_window(
        state, sg, s_min, s_max, sr_hz, pre_offset_s
    )
    if not spikes:
        return out

    lats_ms = [lat for _sw, lat, _samp in spikes]
    x_pad = float(norm["unit_x_pad_ms"])

    if norm["unit_ref_x"] and lats_ms:
        lo_ms = min(lats_ms) - x_pad
        hi_ms = max(lats_ms) + x_pad
        if hi_ms <= lo_ms:
            hi_ms = lo_ms + max(1.0, 2.0 * x_pad)
        out["x_range_ms"] = (float(lo_ms), float(hi_ms))

    if norm["unit_ref_y"]:
        unit_channels = list(channels) if channels else []
        if not unit_channels and hasattr(state, "get_unit_channels"):
            try:
                unit_channels = list(state.get_unit_channels(unit_idx) or [])
            except Exception:
                unit_channels = []
        erp_arrays = _get_erp_arrays_for_channels(state, unit_channels)
        if erp_arrays:
            # Sample waveform around each spike (using ±half_win samples around spike latency)
            half_win = (
                max(5, int(round((x_pad / 1000.0) * sr_hz)))
                if (sr_hz and sr_hz > 0)
                else 20
            )
            y_min_val = np.inf
            y_max_val = -np.inf
            for arr in erp_arrays:
                n_sweeps, n_samples = arr.shape
                for sw, _lat, samp in spikes:
                    if not (0 <= sw < n_sweeps) or samp is None:
                        continue
                    i0 = max(0, samp - half_win)
                    i1 = min(n_samples, samp + half_win + 1)
                    if i1 <= i0:
                        continue
                    seg = arr[sw, i0:i1]
                    if seg.size > 0:
                        seg_min = float(np.nanmin(seg))
                        seg_max = float(np.nanmax(seg))
                        if np.isfinite(seg_min) and seg_min < y_min_val:
                            y_min_val = seg_min
                        if np.isfinite(seg_max) and seg_max > y_max_val:
                            y_max_val = seg_max
            if np.isfinite(y_min_val) and np.isfinite(y_max_val):
                span = y_max_val - y_min_val
                pad = span * float(norm["unit_y_pad_frac"])
                if pad <= 0.0:
                    pad = max(abs(y_max_val) * 0.1, 1e-3)
                out["y_range"] = (float(y_min_val - pad), float(y_max_val + pad))

    return out


def resolve_effective_viewport(
    state: Any,
    spec: Optional[Dict[str, Any]],
    focal_stimno: Optional[int] = None,
    channels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return the effective canonical ranges to apply for ``spec``."""
    norm = normalize_viewport_sync(spec)
    eff: Dict[str, Any] = {
        "apply_x": bool(norm["sync_x"]),
        "apply_y": bool(norm["sync_y"]),
        "apply_stims": bool(norm["sync_stims"]),
        "x_range_ms": norm["x_range_ms"],
        "y_range": norm["y_range"],
        "stim_range": norm["stim_range"],
        "n_stims_pre": norm["n_stims_pre"],
        "n_stims_post": norm["n_stims_post"],
        "locked_x": False,
        "locked_y": False,
        "locked_stims": False,
    }

    if norm["unit_ref_locked"]:
        unit_ranges = resolve_unit_viewport_ranges(
            state, norm, focal_stimno=focal_stimno, channels=channels
        )
        if norm["unit_ref_x"]:
            eff["apply_x"] = True
            eff["locked_x"] = True
            if unit_ranges["x_range_ms"] is not None:
                eff["x_range_ms"] = unit_ranges["x_range_ms"]
        if norm["unit_ref_y"]:
            eff["apply_y"] = True
            eff["locked_y"] = True
            if unit_ranges["y_range"] is not None:
                eff["y_range"] = unit_ranges["y_range"]
        if norm["unit_ref_stims"]:
            eff["apply_stims"] = True
            eff["locked_stims"] = True
            if unit_ranges["stim_range"] is not None:
                eff["stim_range"] = unit_ranges["stim_range"]
                eff["n_stims_pre"] = unit_ranges["n_stims_pre"]
                eff["n_stims_post"] = unit_ranges["n_stims_post"]

    return eff


class SharedViewportControlWidget(QWidget):
    """Reusable UI for configuring shared X/Y/Stim viewport sync and unit-referenced lock."""

    configChanged = Signal(dict)

    def __init__(self, parent: Optional[QWidget] = None, state: Any = None):
        super().__init__(parent)
        self._state = state
        self._spec: Dict[str, Any] = default_viewport_sync()
        self._blocking = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Row 1: Sync axis toggles + 1-click Unit Lock button
        row1 = QHBoxLayout()
        row1.setSpacing(6)
        row1.addWidget(QLabel("<b>Sync:</b>", self))

        self.chk_sync_x = QCheckBox("X (ms)", self)
        self.chk_sync_x.setToolTip("Share X axis (latency in ms) across linked views")
        self.chk_sync_x.toggled.connect(self._on_control_changed)
        row1.addWidget(self.chk_sync_x)

        self.chk_sync_y = QCheckBox("Y (Amp)", self)
        self.chk_sync_y.setToolTip("Share Y amplitude range across linked views")
        self.chk_sync_y.toggled.connect(self._on_control_changed)
        row1.addWidget(self.chk_sync_y)

        self.chk_sync_stims = QCheckBox("Stims", self)
        self.chk_sync_stims.setToolTip(
            "Share stimulation window / trace count across linked views"
        )
        self.chk_sync_stims.toggled.connect(self._on_control_changed)
        row1.addWidget(self.chk_sync_stims)

        row1.addStretch()

        self.btn_unit_lock = QPushButton("🔓 Lock to Unit", self)
        self.btn_unit_lock.setCheckable(True)
        self.btn_unit_lock.setToolTip(
            "Lock selected axes to the referenced unit's min/max bounds over N stimulations.\n"
            "Click again at any time to unlock manual pan/zoom."
        )
        self.btn_unit_lock.toggled.connect(self._on_lock_toggled)
        row1.addWidget(self.btn_unit_lock)
        layout.addLayout(row1)

        # Row 2: Unit reference settings
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)

        grid.addWidget(QLabel("Unit:", self), 0, 0)
        self.combo_unit = QComboBox(self)
        self.combo_unit.currentIndexChanged.connect(self._on_control_changed)
        grid.addWidget(self.combo_unit, 0, 1)

        grid.addWidget(QLabel("Window:", self), 0, 2)
        self.combo_window = QComboBox(self)
        self.combo_window.addItem("Centered (±N)", "centered")
        self.combo_window.addItem("Trailing (N → focal)", "trailing")
        self.combo_window.addItem("Leading (focal → N)", "leading")
        self.combo_window.addItem("All Stims", "all")
        self.combo_window.currentIndexChanged.connect(self._on_control_changed)
        grid.addWidget(self.combo_window, 0, 3)

        grid.addWidget(QLabel("N Stims:", self), 1, 0)
        self.spin_n_stims = QSpinBox(self)
        self.spin_n_stims.setRange(0, 100000)
        self.spin_n_stims.setSpecialValueText("All")
        self.spin_n_stims.setValue(20)
        self.spin_n_stims.setToolTip(
            "Number of stimulations from focal point (0 = All)"
        )
        self.spin_n_stims.valueChanged.connect(self._on_control_changed)
        grid.addWidget(self.spin_n_stims, 1, 1)

        grid.addWidget(QLabel("X Pad (ms):", self), 1, 2)
        self.spin_x_pad = QDoubleSpinBox(self)
        self.spin_x_pad.setRange(0.0, 5000.0)
        self.spin_x_pad.setDecimals(1)
        self.spin_x_pad.setSingleStep(1.0)
        self.spin_x_pad.setValue(5.0)
        self.spin_x_pad.valueChanged.connect(self._on_control_changed)
        grid.addWidget(self.spin_x_pad, 1, 3)

        # Row 3: Which axes follow the unit when locked
        row3 = QHBoxLayout()
        row3.setSpacing(6)
        row3.addWidget(QLabel("Unit Ref Axes:", self))
        self.chk_unit_x = QCheckBox("X", self)
        self.chk_unit_x.setChecked(True)
        self.chk_unit_x.toggled.connect(self._on_control_changed)
        row3.addWidget(self.chk_unit_x)

        self.chk_unit_y = QCheckBox("Y", self)
        self.chk_unit_y.setChecked(True)
        self.chk_unit_y.toggled.connect(self._on_control_changed)
        row3.addWidget(self.chk_unit_y)

        self.chk_unit_stims = QCheckBox("Stims", self)
        self.chk_unit_stims.setChecked(True)
        self.chk_unit_stims.toggled.connect(self._on_control_changed)
        row3.addWidget(self.chk_unit_stims)
        row3.addStretch()

        layout.addLayout(grid)
        layout.addLayout(row3)

        self.refresh_units(state)
        self._update_lock_button_style(False)

    def refresh_units(self, state: Any = None):
        if state is not None:
            self._state = state
        cur_data = (
            self.combo_unit.currentData() if self.combo_unit.count() > 0 else "active"
        )
        with QSignalBlocker(self.combo_unit):
            self.combo_unit.clear()
            self.combo_unit.addItem("Active Unit", "active")
            spike_groups = getattr(self._state, "spike_groups", None) or []
            for idx, sg in enumerate(spike_groups):
                name = (
                    getattr(getattr(sg, "event", None), "name", None) or f"Unit {idx}"
                )
                self.combo_unit.addItem(f"Unit {idx}: {name}", idx)
            target_idx = self.combo_unit.findData(cur_data)
            self.combo_unit.setCurrentIndex(target_idx if target_idx >= 0 else 0)

    def _update_lock_button_style(self, locked: bool):
        if locked:
            self.btn_unit_lock.setText("🔒 Unit Locked (Unlock)")
            self.btn_unit_lock.setStyleSheet(
                "QPushButton { background-color: #d97706; color: white; font-weight: bold; padding: 2px 8px; }"
            )
        else:
            self.btn_unit_lock.setText("🔓 Lock to Unit")
            self.btn_unit_lock.setStyleSheet("")

    def set_config(self, spec: Optional[Dict[str, Any]]):
        self._spec = normalize_viewport_sync(spec)
        self._blocking = True
        try:
            with (
                QSignalBlocker(self.chk_sync_x),
                QSignalBlocker(self.chk_sync_y),
                QSignalBlocker(self.chk_sync_stims),
                QSignalBlocker(self.btn_unit_lock),
                QSignalBlocker(self.combo_unit),
                QSignalBlocker(self.combo_window),
                QSignalBlocker(self.spin_n_stims),
                QSignalBlocker(self.spin_x_pad),
                QSignalBlocker(self.chk_unit_x),
                QSignalBlocker(self.chk_unit_y),
                QSignalBlocker(self.chk_unit_stims),
            ):
                self.chk_sync_x.setChecked(self._spec["sync_x"])
                self.chk_sync_y.setChecked(self._spec["sync_y"])
                self.chk_sync_stims.setChecked(self._spec["sync_stims"])
                self.btn_unit_lock.setChecked(self._spec["unit_ref_locked"])
                self._update_lock_button_style(self._spec["unit_ref_locked"])

                u_idx = self.combo_unit.findData(self._spec["unit_ref"])
                self.combo_unit.setCurrentIndex(u_idx if u_idx >= 0 else 0)

                w_idx = self.combo_window.findData(self._spec["unit_window_mode"])
                self.combo_window.setCurrentIndex(w_idx if w_idx >= 0 else 0)

                self.spin_n_stims.setValue(int(self._spec["unit_n_stims"]))
                self.spin_x_pad.setValue(float(self._spec["unit_x_pad_ms"]))
                self.chk_unit_x.setChecked(self._spec["unit_ref_x"])
                self.chk_unit_y.setChecked(self._spec["unit_ref_y"])
                self.chk_unit_stims.setChecked(self._spec["unit_ref_stims"])
        finally:
            self._blocking = False

    def get_config(self) -> Dict[str, Any]:
        spec = dict(self._spec)
        spec.update(
            {
                "sync_x": self.chk_sync_x.isChecked(),
                "sync_y": self.chk_sync_y.isChecked(),
                "sync_stims": self.chk_sync_stims.isChecked(),
                "unit_ref_locked": self.btn_unit_lock.isChecked(),
                "unit_ref": self.combo_unit.currentData(),
                "unit_window_mode": self.combo_window.currentData() or "centered",
                "unit_n_stims": int(self.spin_n_stims.value()),
                "unit_x_pad_ms": float(self.spin_x_pad.value()),
                "unit_ref_x": self.chk_unit_x.isChecked(),
                "unit_ref_y": self.chk_unit_y.isChecked(),
                "unit_ref_stims": self.chk_unit_stims.isChecked(),
            }
        )
        return normalize_viewport_sync(spec)

    def _on_lock_toggled(self, checked: bool):
        self._update_lock_button_style(checked)
        if not self._blocking:
            self._spec = self.get_config()
            self.configChanged.emit(dict(self._spec))

    def _on_control_changed(self, *_args):
        if not self._blocking:
            self._spec = self.get_config()
            self.configChanged.emit(dict(self._spec))
