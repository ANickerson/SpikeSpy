"""Tests for real-time recording session UX improvements across
OpenEphysController, OpenEphysStreamWorker, ViewerState, OpenEphysLiveView, and MdiView.
"""

from __future__ import annotations

import json
import os
import time
from unittest.mock import patch

import neo
import numpy as np
import pytest
import quantities as pq
from PySide6.QtWidgets import QMessageBox

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from spikespy.SpikeSpy import MdiView
from spikespy.ViewerState import ViewerState, tracked_neuron_unit
from spikespy.open_ephys_addin.oe_controller import OpenEphysController
from spikespy.open_ephys_addin.oe_live_view import OpenEphysLiveView
from tests.mock_open_ephys_server import MockOpenEphysServer


def _make_live_state_with_sweeps(n_sweeps: int = 4) -> ViewerState:
    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )
    n_samples = 500
    for i in range(n_sweeps):
        wave = np.ones((2, n_samples), dtype=np.float32) * (i + 1)
        state.append_sweep(
            stim_timestamp=float(i) * 0.2,
            sweep_waveform=wave,
            spike_latencies_s={0: 0.01 + i * 0.001},
        )
    return state


def test_viewer_state_dirty_tracking_elapsed_backlog_and_checkpoint(tmp_path):
    state = ViewerState()
    assert state.has_unsaved_live_data() is False
    assert state.get_live_elapsed_s() == 0.0
    assert state.get_sweeps_since_pause() == 0

    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
    )
    assert state.has_unsaved_live_data() is False

    wave = np.ones(500, dtype=np.float32)
    state.append_sweep(stim_timestamp=0.1, sweep_waveform=wave)
    assert state.has_unsaved_live_data() is True

    # Pause follow-live and append 3 more sweeps -> backlog == 3
    state.set_follow_live(False)
    for i in range(1, 4):
        state.append_sweep(stim_timestamp=0.1 + i * 0.2, sweep_waveform=wave)
    assert state.get_sweeps_since_pause() == 3

    # Re-enable follow-live -> backlog resets to 0
    state.set_follow_live(True)
    assert state.get_sweeps_since_pause() == 0

    # Add protocol marker and verify atomic checkpoint
    state.add_protocol_marker("Baseline Start", stimno=2, category="protocol")
    ckpt_path = tmp_path / "live_checkpoint.json"
    written = state.save_live_checkpoint(path=ckpt_path)
    assert written == ckpt_path
    assert ckpt_path.exists()
    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert data["n_sweeps"] == 4
    assert len(data["protocol_markers"]) == 1
    assert data["protocol_markers"][0]["label"] == "Baseline Start"

    # Elapsed time accumulates and pauses across stop/resume
    time.sleep(0.03)
    state.stop_live_session()
    elapsed_after_stop = state.get_live_elapsed_s()
    assert elapsed_after_stop > 0.0
    time.sleep(0.03)
    assert state.get_live_elapsed_s() == pytest.approx(elapsed_after_stop, abs=1e-6)

    # Telemetry signal emits merged payload with elapsed_s
    received = []
    state.onLiveTelemetryChanged.connect(lambda d: received.append(d))
    state.update_live_telemetry({"stream_health": "receiving_sweeps", "dropped_sweeps": 2})
    assert len(received) == 1
    assert received[0]["stream_health"] == "receiving_sweeps"
    assert received[0]["dropped_sweeps"] == 2
    assert "elapsed_s" in received[0]

    # Mark saved clears dirty flag
    state.mark_session_saved()
    assert state.has_unsaved_live_data() is False


def test_async_controller_and_auto_configure_non_blocking(qtbot):
    server = MockOpenEphysServer(
        host="127.0.0.1",
        data_port=5616,
        event_port=5617,
        http_port=37535,
        n_channels=4,
        sample_rate=30000.0,
        stim_freq_hz=5.0,
    )
    server.start()
    try:
        state = ViewerState()
        live_view = OpenEphysLiveView(state=state)
        qtbot.addWidget(live_view)

        live_view.spin_data_port.setValue(5616)
        live_view.spin_event_port.setValue(5617)
        live_view.spin_http_port.setValue(37535)
        live_view.controller.host = "127.0.0.1"
        live_view.controller.port = 37535

        # 1. Async poll + streamer discovery
        discovered = []
        live_view.controller.streamerDiscovered.connect(lambda pid: discovered.append(pid))
        live_view.controller.poll_status_async(discover_streamer=True)
        qtbot.waitUntil(lambda: len(discovered) >= 1, timeout=2000)
        assert discovered[-1] == 103
        assert live_view.spin_target_proc.value() == 103

        # 2. Async Auto-Configure selects Custom SpikeSpy C++ Plugin and shows inline notice
        live_view.combo_stream_mode.setCurrentIndex(0)
        live_view.btn_auto_configure_oe.click()
        qtbot.waitUntil(lambda: live_view.combo_stream_mode.currentIndex() == 1, timeout=2000)
        assert not live_view.lbl_inline_notice.isHidden()

        # 3. Async OE Record toggle
        live_view.toggle_oe_recording()
        qtbot.waitUntil(lambda: live_view.controller._last_status == "RECORD", timeout=2000)
        assert live_view.controller.get_status() == "RECORD"
        qtbot.waitUntil(lambda: "Stop OE Recording" in live_view.btn_toggle_oe_record.text(), timeout=2000)

        live_view.toggle_oe_recording()
        qtbot.waitUntil(lambda: live_view.controller._last_status == "IDLE", timeout=2000)
        assert live_view.controller.get_status() == "IDLE"

        # 4. Async stimulus voltage sends message without modal dialog
        live_view.spin_stim_volt.setValue(7.5)
        live_view._send_stim_voltage()
        qtbot.waitUntil(
            lambda: any("setStimVoltage: 7.5" in m.get("text", "") for m in server.received_messages),
            timeout=2000,
        )
    finally:
        server.stop()


def test_live_view_collapsible_settings_health_strip_and_param_locks(qtbot):
    state = ViewerState()
    live_view = OpenEphysLiveView(state=state)
    qtbot.addWidget(live_view)

    # Initially expanded and window/pre-stim unlocked
    assert live_view.conn_settings_widget.isHidden() is False
    assert live_view.spin_window_ms.isEnabled() is True
    assert live_view.spin_pre_ms.isEnabled() is True

    # Collapsing connection settings hides conn_settings_widget
    live_view.set_connection_settings_expanded(False)
    assert live_view.conn_settings_widget.isHidden() is True
    live_view.set_connection_settings_expanded(True)
    assert live_view.conn_settings_widget.isHidden() is False

    # Receiving stats updates 3-state health strip, signal quality, dropped badge, and forwards telemetry
    telemetry_events = []
    state.onLiveTelemetryChanged.connect(lambda d: telemetry_events.append(d))
    live_view._on_stats_updated(
        {
            "sweeps_received": 0,
            "spikes_received": 0,
            "last_stim_freq_hz": 0.0,
            "stream_health": "data_no_triggers",
            "vpp_uv": 120.4,
            "rms_uv": 18.2,
            "dropped_sweeps": 3,
            "plugin_connected": True,
        }
    )
    assert "Waiting for Triggers" in live_view.lbl_stream_health.text()
    assert "120.4" in live_view.lbl_signal_quality.text()
    assert "18.2" in live_view.lbl_signal_quality.text()
    assert not live_view.lbl_dropped_sweeps.isHidden()
    assert "3" in live_view.lbl_dropped_sweeps.text()
    assert len(telemetry_events) == 1
    assert telemetry_events[0]["stream_health"] == "data_no_triggers"

    # Parameter locks activate once sweeps are recorded and unlock on reset_session
    state.start_live_session(sampling_rate=10000.0, window_size_ms=50.0, channel_name="CH0")
    state.append_sweep(stim_timestamp=0.1, sweep_waveform=np.zeros(500, dtype=np.float32))
    live_view._update_session_param_locks()
    assert live_view.spin_window_ms.isEnabled() is False
    assert live_view.spin_pre_ms.isEnabled() is False

    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        live_view.reset_session()
    assert live_view.spin_window_ms.isEnabled() is True
    assert live_view.spin_pre_ms.isEnabled() is True


def test_mdi_cockpit_telemetry_shortcuts_jump_menu_and_unsaved_guard(qtbot):
    state = _make_live_state_with_sweeps(n_sweeps=4)
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)

    # Cockpit buttons exist
    assert hasattr(mdi, "btn_cockpit_stream")
    assert hasattr(mdi, "btn_cockpit_oe_record")
    assert hasattr(mdi, "lbl_live_telemetry")

    # Telemetry updates cockpit bar while streaming
    state.update_live_telemetry(
        {
            "stream_health": "receiving_sweeps",
            "last_stim_freq_hz": 2.0,
            "dropped_sweeps": 1,
        }
    )
    assert not mdi.lbl_live_telemetry.isHidden()
    assert "2.0 Hz" in mdi.lbl_live_telemetry.text()
    assert "Drop: 1" in mdi.lbl_live_telemetry.text()

    # Pause follow-live and add 2 sweeps -> cockpit pill shows (+2 new)
    state.set_follow_live(False)
    wave = np.ones((2, 500), dtype=np.float32)
    state.append_sweep(stim_timestamp=1.0, sweep_waveform=wave)
    state.append_sweep(stim_timestamp=1.2, sweep_waveform=wave)
    mdi._update_live_cockpit_bar()
    assert "PAUSED" in mdi.lbl_live_status_pill.text()
    assert "+2 new" in mdi.lbl_live_status_pill.text()

    # Backspace safety guard while streaming + follow_live displays status bar hint
    state.set_follow_live(True)
    mdi._on_backspace_pressed()
    assert "Pause Follow Live" in mdi.statusBar().currentMessage()

    # Quick protocol markers + Jump to Marker submenu
    state.setStimNo(2, user_set=True)
    mdi.add_quick_protocol_marker("2 Hz Tetanus Start")
    mdi._populate_marker_jump_menu()
    jump_actions = mdi.marker_jump_menu.actions()
    assert any("2 Hz Tetanus Start" in a.text() for a in jump_actions)
    state.setStimNo(5, user_set=True)
    jump_actions[0].trigger()
    assert state.stimno == 2

    # Unsaved live session close guard blocks close when user clicks Cancel
    mdi._force_unsaved_prompt_in_tests = True
    with patch.object(QMessageBox, "warning", return_value=QMessageBox.Cancel):
        assert mdi._confirm_discard_unsaved_live_session("close") is False
    with patch.object(QMessageBox, "warning", return_value=QMessageBox.Discard):
        assert mdi._confirm_discard_unsaved_live_session("close") is True
    mdi._force_unsaved_prompt_in_tests = False

    # Spacebar in offline static session falls through to setUnit(-1) instead of toggling follow_live
    offline_state = ViewerState()
    seg = neo.Segment(name="OfflineSeg")
    sr = 10000.0 * pq.Hz
    ev = neo.Event(np.array([0.1, 0.3]) * pq.s, name="stim", units=pq.s)
    sig = neo.AnalogSignal(np.zeros(5000, dtype=np.float32), units=pq.uV, sampling_rate=sr, name="CH0")
    u_ev = neo.Event(np.array([0.11, 0.31]) * pq.s, name="unit_0", units=pq.s)
    sg = tracked_neuron_unit(event=u_ev, channel="CH0")
    seg.events.extend([ev, u_ev])
    seg.analogsignals.append(sig)
    offline_state.segment = seg
    offline_state.set_data(analog_signal=sig, event_signal=ev, spike_groups=[sg])

    mdi_offline = MdiView(state=offline_state, check_updates=False)
    qtbot.addWidget(mdi_offline)
    assert offline_state.follow_live is True
    mdi_offline._on_space_pressed()
    # Should stay follow_live=True (did not toggle follow_live in offline static session)
    assert offline_state.follow_live is True


def test_configurable_protocol_phases_dialog_menu_and_shortcuts(qtbot):
    from spikespy.SpikeSpy import ProtocolPhasesDialog

    # 1. Dialog add, reorder, remove, reset defaults
    defaults = ["Phase A", "Phase B"]
    dlg = ProtocolPhasesDialog(phases=["Phase A", "Phase B"], defaults=defaults)
    qtbot.addWidget(dlg)

    dlg.edit_new_phase.setText("Phase C")
    dlg._add_phase()
    assert dlg.get_phases() == ["Phase A", "Phase B", "Phase C"]

    # Move Phase C up one slot
    dlg.list_phases.setCurrentRow(2)
    dlg._move_selected(-1)
    assert dlg.get_phases() == ["Phase A", "Phase C", "Phase B"]

    # Remove Phase C
    dlg._remove_selected()
    assert dlg.get_phases() == ["Phase A", "Phase B"]

    # Reset restores defaults
    dlg.edit_new_phase.setText("Custom X")
    dlg._add_phase()
    dlg._reset_defaults()
    assert dlg.get_phases() == defaults

    # 2. MdiView.set_protocol_phases rebuilds menu, shortcuts, and persists to settings_file
    state = _make_live_state_with_sweeps(n_sweeps=3)
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)

    orig_saved = mdi.settings_file.value("protocol_phases", None)
    try:
        custom_phases = ["Warmup", "1 Hz Stim", "Capsaicin", "Washout"]
        mdi.set_protocol_phases(custom_phases, persist=True)

        assert mdi.get_protocol_phases() == custom_phases
        menu_labels = [
            a.text()
            for a in mdi.btn_add_marker.menu().actions()
            if not a.isSeparator()
        ]
        for label in custom_phases:
            assert label in menu_labels
        assert any("Configure Phases" in lbl for lbl in menu_labels)

        # Shortcuts rebuilt to match custom phases (Ctrl+1..Ctrl+4)
        assert len(mdi.shortcut_protocol_markers) == 4
        assert [sc.key().toString() for sc in mdi.shortcut_protocol_markers] == [
            "Ctrl+1",
            "Ctrl+2",
            "Ctrl+3",
            "Ctrl+4",
        ]

        # Reloading from settings_file restores the persisted custom phases
        assert mdi._load_protocol_phases() == custom_phases
    finally:
        if orig_saved is None:
            mdi.settings_file.remove("protocol_phases")
        else:
            mdi.settings_file.setValue("protocol_phases", orig_saved)
        mdi.settings_file.sync()


def test_saved_layouts_in_dropdown_and_configurable(qtbot):
    state = _make_live_state_with_sweeps(n_sweeps=3)
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)

    test_names = ["_TestLayoutAlpha", "_TestLayoutBeta", "_TestLayoutRenamed"]
    orig_order = mdi.settings_file.value("saved_layout_order", None)
    try:
        # Clean any leftovers before test
        for n in test_names:
            mdi.delete_saved_perspective(n)

        mdi.save_perspective_as("_TestLayoutAlpha")
        mdi.save_perspective_as("_TestLayoutBeta")

        # Both appear directly in the Layouts dropdown (no separate Load dialog item)
        menu_texts = [
            a.text()
            for a in mdi.btn_layouts.menu().actions()
            if not a.isSeparator()
        ]
        assert "⭐ _TestLayoutAlpha" in menu_texts
        assert "⭐ _TestLayoutBeta" in menu_texts
        assert "Load Saved Layout..." not in menu_texts
        assert mdi.manage_layouts_menu is not None

        # Reorder Beta above Alpha
        mdi.move_saved_perspective("_TestLayoutBeta", -1)
        saved = mdi.get_saved_perspectives()
        assert saved.index("_TestLayoutBeta") < saved.index("_TestLayoutAlpha")

        # Rename Alpha -> Renamed
        assert mdi.rename_saved_perspective("_TestLayoutAlpha", "_TestLayoutRenamed") is True
        saved = mdi.get_saved_perspectives()
        assert "_TestLayoutAlpha" not in saved
        assert "_TestLayoutRenamed" in saved
        menu_texts = [a.text() for a in mdi.btn_layouts.menu().actions() if not a.isSeparator()]
        assert "⭐ _TestLayoutRenamed" in menu_texts

        # Delete both
        assert mdi.delete_saved_perspective("_TestLayoutBeta") is True
        assert mdi.delete_saved_perspective("_TestLayoutRenamed") is True
        saved = mdi.get_saved_perspectives()
        assert "_TestLayoutBeta" not in saved
        assert "_TestLayoutRenamed" not in saved
    finally:
        for n in test_names:
            mdi.delete_saved_perspective(n)
        if orig_order is None:
            mdi.settings_file.remove("saved_layout_order")
        else:
            mdi.settings_file.setValue("saved_layout_order", orig_order)
        mdi.settings_file.sync()


