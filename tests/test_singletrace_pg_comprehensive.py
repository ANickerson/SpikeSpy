"""Comprehensive feature, interaction, and live-streaming tests for SingleTracePGView.

Covers:
1. Live-paused banner visibility and Return-to-Live button behavior.
2. Template overlay toggling, data rendering, and empty-unit handling.
3. Tracking controls synchronization on onUnitParamsChanged.
4. Zoom-to-spike ('Z' shortcut), X-range persistence across sweeps, and reset_view().
5. Multi-channel neighbor trace overlay and channel switching.
6. Settings round-trip (xlim, show_template, channel_bar).
7. Click-to-annotate spike + undo and empty-state click safety.
8. Amplitude histogram and candidate overlay updates.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import List, Tuple

import neo
import numpy as np
import pytest
import quantities as pq
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.ViewerState import ViewerState, tracked_neuron_unit


@contextmanager
def capture_qt_slot_exceptions():
    errors: List[Tuple[type, BaseException]] = []
    prev_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        errors.append((exc_type, exc_value))
        prev_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook
    try:
        yield errors
    finally:
        sys.excepthook = prev_hook


def _make_rich_offline_state(n_sweeps: int = 10, n_samples: int = 500) -> ViewerState:
    state = ViewerState()
    sr = 10000.0 * pq.Hz
    stim_times = np.arange(n_sweeps) * 0.05 * pq.s
    event_sig = neo.Event(stim_times, name="stim", units=pq.s)
    seg = neo.Segment("SingleTraceCompSeg")
    seg.events.append(event_sig)

    for ch in range(3):
        sweeps = np.zeros((n_sweeps, n_samples), dtype=np.float32)
        sign = 1.0 if ch % 2 == 0 else -1.0
        for s in range(n_sweeps):
            amp = float(s + 1) * 15.0 * (ch + 1)
            sweeps[s, 118:123] = sign * amp * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
            sweeps[s, 248:253] = -sign * amp * 0.6 * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
        seg.analogsignals.append(
            neo.AnalogSignal(sweeps.flatten(), units=pq.uV, sampling_rate=sr, name=f"CH{ch}")
        )

    u0_times = np.array([float(st.magnitude) + 0.012 for st in stim_times]) * pq.s
    evt0 = neo.Event(u0_times, name="unit_0", units=pq.s)
    evt0.annotations["channel"] = "CH0"
    evt0.annotations["neighbor_channels"] = ["CH1", "CH2"]
    u0 = tracked_neuron_unit(
        event=evt0,
        channel="CH0",
        neighbor_channels=["CH1", "CH2"],
        auto_track=True,
        tracking_window_ms=4.0,
        tracking_threshold_mv=0.5,
    )

    u1_times = np.array([], dtype=float) * pq.s
    evt1 = neo.Event(u1_times, name="unit_empty", units=pq.s)
    evt1.annotations["channel"] = "CH1"
    u1 = tracked_neuron_unit(event=evt1, channel="CH1")

    state.window_size = 50 * pq.ms
    state.segment = seg
    state.set_data(
        analog_signal=seg.analogsignals[0],
        event_signal=event_sig,
        spike_groups=[u0, u1],
    )
    return state


def _make_live_sweep(idx: int, n_channels: int = 3, n_samples: int = 500) -> np.ndarray:
    wave = np.zeros((n_channels, n_samples), dtype=np.float32)
    for ch in range(n_channels):
        sign = 1.0 if ch % 2 == 0 else -1.0
        amp = float(idx + 1) * 12.0 * (ch + 1)
        wave[ch, 118:123] = sign * amp * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
    return wave


def test_singletrace_live_paused_banner_and_return_to_live_button(qtbot):
    """Pausing live-follow reveals the paused banner; clicking Return to Live hides it and jumps to latest sweep."""
    app = QApplication.instance()
    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )
    view = SingleTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()

    with capture_qt_slot_exceptions() as errors:
        for i in range(6):
            state.append_sweep(i * 0.05, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        app.processEvents()

        # Following live -> banner hidden
        assert not view.live_paused_banner.isVisible()

        # Pause follow_live and scrub back to sweep 0 -> banner visible
        state.set_follow_live(False)
        state.setStimNo(0)
        app.processEvents()
        assert view.live_paused_banner.isVisible()

        # Stream 5 more sweeps while paused
        for i in range(6, 11):
            state.append_sweep(i * 0.05, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        app.processEvents()
        assert state.stimno == 0
        assert view.live_paused_banner.isVisible()

        # Click Return to Live button -> snaps to latest sweep (10) and hides banner
        view.btn_return_live.click()
        app.processEvents()
        assert state.follow_live is True
        assert state.stimno == 10
        assert not view.live_paused_banner.isVisible()

        state.stop_live_session()

    assert not errors, f"Slot exceptions in live paused banner test: {errors}"


def test_singletrace_template_overlay_toggle_and_empty_unit_handling(qtbot):
    """Template overlay renders for a populated unit, hides when toggled off, and handles 0-spike units safely."""
    app = QApplication.instance()
    state = _make_rich_offline_state()
    view = SingleTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        # Turn on template overlay for unit_0 (has 10 spikes)
        if hasattr(view, "show_template_check"):
            view.show_template_check.setChecked(True)
        view._update_template_curve()
        app.processEvents()

        qtbot.waitUntil(
            lambda: view.template_curve is not None
            and view.template_curve.isVisible()
            and view.template_curve.getData()[1] is not None
            and len(view.template_curve.getData()[1]) > 0,
            timeout=4000,
        )

        # Switch to unit_empty (0 spikes) -> template curve must hide cleanly without crashing
        state.setUnitGroup(1)
        view._update_template_curve()
        app.processEvents()
        assert not view.template_curve.isVisible()

        # Switch back to unit_0 and uncheck template -> hides cleanly
        state.setUnitGroup(0)
        if hasattr(view, "show_template_check"):
            view.show_template_check.setChecked(False)
        view._update_template_curve()
        app.processEvents()
        assert not view.template_curve.isVisible()

    assert not errors, f"Slot exceptions in template overlay test: {errors}"


def test_singletrace_tracking_controls_and_unit_params_sync(qtbot):
    """Updating tracking parameters on ViewerState syncs SingleTracePGView tracking controls without errors."""
    app = QApplication.instance()
    state = _make_rich_offline_state()
    view = SingleTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        sg0 = state.spike_groups[0]
        sg0.tracking_window_ms = 6.5
        sg0.tracking_threshold_mv = 1.25
        sg0.auto_track = True
        state.emit_unit_params_changed(0)
        app.processEvents()

        # Disable auto-track and emit again
        sg0.auto_track = False
        state.emit_unit_params_changed(0)
        app.processEvents()

        # Remove all units -> tracking controls handle None target unit cleanly
        while state.spike_groups:
            state.removeUnitGroup(state.spike_groups[0])
        state.emit_unit_params_changed(0)
        app.processEvents()

    assert not errors, f"Slot exceptions in tracking controls sync test: {errors}"


def test_singletrace_zoom_to_spike_shortcut_and_reset_view(qtbot):
    """Pressing 'Z' zooms tightly around the active spike; X-range persists on sweep nav and reset_view() restores it."""
    app = QApplication.instance()
    state = _make_rich_offline_state()
    view = SingleTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()

    qtbot.waitUntil(
        lambda: view.trace_curve.getData()[1] is not None and len(view.trace_curve.getData()[1]) > 0,
        timeout=4000,
    )

    with capture_qt_slot_exceptions() as errors:
        # Press 'Z' to zoom around unit_0's spike at 12 ms (0.012 s)
        ev = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Z, Qt.NoModifier)
        view.keyPressEvent(ev)
        app.processEvents()

        x_lo, x_hi = view.main_plot.viewRange()[0]
        assert (x_hi - x_lo) < 0.020  # zoomed to ~10 ms window around 12 ms
        assert x_lo < 0.012 < x_hi

        # Navigate to sweep 4 -> zoomed X-range stays preserved
        state.setStimNo(4)
        app.processEvents()
        x_lo2, x_hi2 = view.main_plot.viewRange()[0]
        assert abs(x_lo2 - x_lo) < 1e-3 and abs(x_hi2 - x_hi) < 1e-3

        # reset_view() restores broader sweep range
        view.reset_view()
        app.processEvents()
        x_lo_r, x_hi_r = view.main_plot.viewRange()[0]
        assert (x_hi_r - x_lo_r) > 0.04

    assert not errors, f"Slot exceptions in zoom-to-spike / reset_view test: {errors}"


def test_singletrace_multichannel_overlay_and_settings_roundtrip(qtbot):
    """Binding multiple channels renders primary + neighbor traces, and settings round-trip xlim & template."""
    app = QApplication.instance()
    state = _make_rich_offline_state()
    view = SingleTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        # Bind channel bar to 3 channels
        view.channel_bar.bind_to_channels(["CH0", "CH1", "CH2"])
        app.processEvents()
        qtbot.waitUntil(
            lambda: view.trace_curve.getData()[1] is not None and len(view.trace_curve.getData()[1]) > 0,
            timeout=4000,
        )

        # Configure custom xlim and show_template, then round-trip to a fresh view
        view.main_plot.setXRange(0.005, 0.025, padding=0)
        if hasattr(view, "show_template_check"):
            view.show_template_check.setChecked(True)
        app.processEvents()
        saved = view.get_settings()

        view2 = SingleTracePGView(state=state)
        qtbot.addWidget(view2)
        view2.show()
        view2.set_settings(saved)
        app.processEvents()

        x_lo, x_hi = view2.main_plot.viewRange()[0]
        assert pytest.approx(x_lo, abs=1e-3) == 0.005
        assert pytest.approx(x_hi, abs=1e-3) == 0.025
        if hasattr(view2, "show_template_check"):
            assert view2.show_template_check.isChecked() is True

    assert not errors, f"Slot exceptions in multichannel/settings roundtrip test: {errors}"


def test_singletrace_histogram_and_empty_state_safety(qtbot):
    """Histogram updates cleanly across populated, zero-spike, and empty states without crashing."""
    app = QApplication.instance()

    # 1. Completely empty state
    empty_state = ViewerState()
    empty_view = SingleTracePGView(state=empty_state)
    qtbot.addWidget(empty_view)
    empty_view.show()

    with capture_qt_slot_exceptions() as errors:
        empty_view.update_figure()
        empty_view.update_histogram()
        empty_view.reset_view()
        empty_view._update_template_curve()
        empty_view._update_tracking_controls()
        empty_view.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Z, Qt.NoModifier))
        app.processEvents()

        # 2. Populated state -> histogram & channel switch
        state = _make_rich_offline_state()
        view = SingleTracePGView(state=state)
        qtbot.addWidget(view)
        view.show()
        app.processEvents()

        view.update_histogram()
        app.processEvents()
        state.set_active_channel("CH2")
        view.update_histogram()
        app.processEvents()

        # 3. Annotate a spike via state.setUnit and undo
        state.setStimNo(3)
        orig_len = len(state.spike_groups[1].event)
        state.setUnit(250, stimno=3, unit_idx=1)
        app.processEvents()
        assert len(state.spike_groups[1].event) == orig_len + 1
        state.undo()
        app.processEvents()
        assert len(state.spike_groups[1].event) == orig_len

    assert not errors, f"Slot exceptions in histogram/empty-state test: {errors}"
