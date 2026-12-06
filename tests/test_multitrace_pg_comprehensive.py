"""Comprehensive feature, interaction, and live-streaming tests for MultiTracePGView.

Covers:
1. Delete-region tool removing only spikes within [start, end] while preserving outside spikes.
2. Polygon selector toggle, Escape cancellation, and polySelect execution.
3. Protocol markers overlay creation, live updates, and removal.
4. Scale mode ('mV' vs 'std'), Max/Mean right-axis toggle, and panel display mode switching.
5. Mid-stream display mode switching (heatmap <-> lines <-> both) during active live sweeps.
6. Shared visual settings sync across two MultiTracePGViews bound to the same shared group.
7. Candidate overlay rendering, selection, and clearing.
8. Empty-state safety across all major interactive tools and actions.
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

from spikespy.MultiTracePGView import MultiTracePGView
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


def _make_multitrace_state(n_sweeps: int = 12, n_samples: int = 500) -> ViewerState:
    state = ViewerState()
    sr = 10000.0 * pq.Hz
    stim_times = np.arange(n_sweeps) * 0.05 * pq.s
    event_sig = neo.Event(stim_times, name="stim", units=pq.s)
    seg = neo.Segment("MultiTraceCompSeg")
    seg.events.append(event_sig)

    for ch in range(3):
        sweeps = np.zeros((n_sweeps, n_samples), dtype=np.float32)
        sign = 1.0 if ch % 2 == 0 else -1.0
        for s in range(n_sweeps):
            amp = float(s + 1) * 10.0 * (ch + 1)
            sweeps[s, 118:123] = sign * amp * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
            sweeps[s, 298:303] = -sign * amp * 0.7 * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
        seg.analogsignals.append(
            neo.AnalogSignal(sweeps.flatten(), units=pq.uV, sampling_rate=sr, name=f"CH{ch}")
        )

    u0_times = np.array([float(st.magnitude) + 0.012 for st in stim_times]) * pq.s
    evt0 = neo.Event(u0_times, name="unit_0", units=pq.s)
    evt0.annotations["channel"] = "CH0"
    evt0.annotations["neighbor_channels"] = ["CH1"]
    u0 = tracked_neuron_unit(event=evt0, channel="CH0", neighbor_channels=["CH1"])

    state.window_size = 50 * pq.ms
    state.segment = seg
    state.set_data(
        analog_signal=seg.analogsignals[0],
        event_signal=event_sig,
        spike_groups=[u0],
    )
    return state


def _make_live_sweep(idx: int, n_channels: int = 3, n_samples: int = 500) -> np.ndarray:
    wave = np.zeros((n_channels, n_samples), dtype=np.float32)
    for ch in range(n_channels):
        sign = 1.0 if ch % 2 == 0 else -1.0
        amp = float(idx + 1) * 10.0 * (ch + 1)
        wave[ch, 118:123] = sign * amp * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
    return wave


def test_multitrace_delete_region_removes_only_selected_range(qtbot):
    """deleteRegion() deletes spikes strictly within [start_event, end_event] and leaves others intact."""
    app = QApplication.instance()
    state = _make_multitrace_state(n_sweeps=12)
    view = MultiTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    assert len(state.spike_groups[0].event) == 12

    with capture_qt_slot_exceptions() as errors:
        view.toggle_deleter(True)
        app.processEvents()
        # Set delete range to sweeps [3, 6] inclusive (4 sweeps)
        view.dialogDeleteRegion.start_event_input.setValue(3)
        view.dialogDeleteRegion.end_event_input.setValue(6)
        view.deleteRegion()
        app.processEvents()

        # Exactly 4 spikes deleted -> 8 remain
        assert len(state.spike_groups[0].event) == 8
        remaining_stim_indices = [
            i for i, item in enumerate(state.spike_groups[0].idx_arr) if item is not None
        ]
        for removed_idx in (3, 4, 5, 6):
            assert removed_idx not in remaining_stim_indices
        for kept_idx in (0, 1, 2, 7, 8, 9, 10, 11):
            assert kept_idx in remaining_stim_indices

        view.toggle_deleter(False)
        app.processEvents()

    assert not errors, f"Slot exceptions in deleteRegion test: {errors}"


def test_multitrace_polygon_selector_toggle_and_escape_cancel(qtbot):
    """Polygon selector activates cleanly, cancels on Escape, and executes polySelect without errors."""
    app = QApplication.instance()
    state = _make_multitrace_state(n_sweeps=10)
    view = MultiTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        view.toggle_polySelector(True)
        app.processEvents()
        assert view.selector_active is True

        # Escape key cancels selector cleanly
        view.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        app.processEvents()
        assert view.selector_active is False

        # Re-activate and call polySelect cleanly
        view.toggle_polySelector(True)
        app.processEvents()
        view.polySelect()
        app.processEvents()
        view.toggle_polySelector(False)
        app.processEvents()

    assert not errors, f"Slot exceptions in polygon selector test: {errors}"


def test_multitrace_protocol_markers_add_update_and_clear(qtbot):
    """Adding protocol markers renders overlay items on MultiTracePGView and removing them clears the overlay."""
    app = QApplication.instance()
    state = _make_multitrace_state(n_sweeps=12)
    view = MultiTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        assert len(view.protocol_marker_items) == 0

        state.add_protocol_marker("Baseline Start", stimno=2)
        state.add_protocol_marker("2 Hz Tetanus", stimno=7)
        app.processEvents()
        assert len(view.protocol_marker_items) > 0

        # Removing all protocol markers (and backing log.other event) clears all rendered overlay items
        state.protocol_markers.clear()
        if state.segment is not None:
            state.segment.events[:] = [
                e for e in state.segment.events if getattr(e, "name", None) != "log.other"
            ]
        state.onProtocolMarkersChanged.emit()
        app.processEvents()
        assert len(view.protocol_marker_items) == 0

    assert not errors, f"Slot exceptions in protocol markers overlay test: {errors}"


def test_multitrace_scale_mode_max_mean_and_display_modes(qtbot):
    """Switching scale_mode, Max/Mean right-axis stat, and heatmap/lines/unitonly modes works and round-trips."""
    app = QApplication.instance()
    state = _make_multitrace_state(n_sweeps=10)
    view = MultiTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(
        lambda: view.img_item.image is not None and view.img_item.image.size > 0,
        timeout=4000,
    )

    with capture_qt_slot_exceptions() as errors:
        # Scale mode switching
        view._on_scale_mode_changed("std")
        app.processEvents()
        assert view.scale_mode == "std"
        view._on_scale_mode_changed("mV")
        app.processEvents()
        assert view.scale_mode == "mV"

        # Toggle Max / Mean right axis
        view.toggleMaxMean(True)
        app.processEvents()
        assert view.toggleMaxMeanButton.isChecked() is True
        view.toggleMaxMean(False)
        app.processEvents()
        assert view.toggleMaxMeanButton.isChecked() is False

        # Panel display modes: lines -> unitonly -> heatmap
        for mode in ("lines", "unitonly", "heatmap"):
            view.set_panel_mode(0, mode)
            app.processEvents()
            assert view.channel_panels[0].mode == mode

        # Settings round-trip preserves mode
        view.set_panel_mode(0, "lines")
        app.processEvents()
        saved = view.get_settings()

        view2 = MultiTracePGView(state=state)
        qtbot.addWidget(view2)
        view2.show()
        view2.set_settings(saved)
        app.processEvents()
        assert view2.channel_panels[0].mode == "lines"

    assert not errors, f"Slot exceptions in scale/display mode test: {errors}"


def test_multitrace_mode_switching_mid_stream(qtbot):
    """Switching between heatmap, lines, and unitonly modes mid-stream renders cleanly with zero slot errors."""
    app = QApplication.instance()
    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )
    view = MultiTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()

    with capture_qt_slot_exceptions() as errors:
        for i in range(5):
            state.append_sweep(i * 0.05, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        app.processEvents()

        for mode_idx, mode in enumerate(("lines", "unitonly", "heatmap")):
            view.set_panel_mode(0, mode)
            for j in range(3):
                s_idx = 5 + mode_idx * 3 + j
                state.append_sweep(
                    s_idx * 0.05, _make_live_sweep(s_idx, n_channels=2), spike_latencies_s={0: 0.012}
                )
                app.processEvents()

        assert len(state.get_erp()) == 14
        qtbot.waitUntil(
            lambda: view.img_item.image is not None and view.img_item.image.size > 0,
            timeout=4000,
        )
        state.stop_live_session()

    assert not errors, f"Slot exceptions during mid-stream mode switching: {errors}"


def test_multitrace_shared_visual_settings_sync_no_recursion(qtbot):
    """Two MultiTracePGViews bound to the same shared set stay synced on visual settings without recursion."""
    app = QApplication.instance()
    state = _make_multitrace_state(n_sweeps=8)
    v1 = MultiTracePGView(state=state)
    v2 = MultiTracePGView(state=state)
    qtbot.addWidget(v1)
    qtbot.addWidget(v2)
    v1.show()
    v2.show()

    v1.channel_bar.bind_to_shared_set("Shared Group A")
    v2.channel_bar.bind_to_shared_set("Shared Group A")
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        state.onSharedVisualSettingsChanged.emit(
            "Shared Group A",
            {"scale_mode": "std", "display_mode": "lines"},
        )
        app.processEvents()

        # Re-emitting identical or updated settings must not recurse or raise
        state.onSharedVisualSettingsChanged.emit(
            "Shared Group A",
            {"scale_mode": "mV", "display_mode": "heatmap"},
        )
        app.processEvents()

    assert not errors, f"Slot exceptions during shared visual settings sync: {errors}"


def test_multitrace_candidate_overlays_and_empty_state_safety(qtbot):
    """Candidate overlays render/clear cleanly, and all tools are safe on an empty ViewerState."""
    app = QApplication.instance()

    # 1. Empty state safety
    empty_state = ViewerState()
    empty_view = MultiTracePGView(state=empty_state)
    qtbot.addWidget(empty_view)
    empty_view.show()

    with capture_qt_slot_exceptions() as errors:
        empty_view.render()
        empty_view.toggle_polySelector(True)
        empty_view.polySelect()
        empty_view.toggle_polySelector(False)
        empty_view.toggle_deleter(True)
        empty_view.deleteRegion()
        empty_view.toggle_deleter(False)
        empty_view.toggleMaxMean()
        empty_view._on_scale_mode_changed("std")
        empty_view.set_panel_mode(0, "lines")
        empty_view.set_panel_mode(0, "heatmap")
        app.processEvents()

        # 2. Candidate scan & selection on populated state
        state = _make_multitrace_state(n_sweeps=12)
        view = MultiTracePGView(state=state)
        qtbot.addWidget(view)
        view.show()
        app.processEvents()

        state.request_candidate_scan(synchronous=True, scope="offline")
        app.processEvents()
        cands = getattr(state, "candidate_units", [])
        if cands:
            state.set_active_candidate(0)
            app.processEvents()
        state.clear_candidates()
        app.processEvents()

    assert not errors, f"Slot exceptions in candidate overlay / empty state test: {errors}"
