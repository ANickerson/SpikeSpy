"""Live streaming robustness test suite.

Covers real-world failure modes during active live acquisition:
1. Opening components BEFORE live streaming starts (0 -> 1 -> N sweeps).
2. Dynamically creating and deleting components MID-STREAM while sweeps arrive.
3. Pausing live-follow (history scrubbing) and resuming while sweeps continue in background.
4. Adding, annotating, switching, and deleting units mid-stream without index errors.
5. Switching active channels mid-stream across multi-channel live buffers.
6. Full live session lifecycle: start -> stream -> stop -> resume -> stop -> clear -> restart.
7. Malformed / edge-case sweeps (NaN, Inf, flatline zeros) and throttled frame flushing.
"""

from __future__ import annotations

import gc
import os
import sys
from contextlib import contextmanager
from typing import List, Tuple

import neo
import numpy as np
import pytest
import quantities as pq
import shiboken6
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from spikespy.ActiveUnitInfoView import ActiveUnitInfoView
from spikespy.MultiTraceFixedPGView import MultiTraceFixedPGView
from spikespy.MultiTracePGView import MultiTracePGView
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.SpikeGroupTable import SpikeGroupTableView
from spikespy.SpikeSpy import MdiView
from spikespy.UnitFootprintPGView import UnitFootprintPGView
from spikespy.UnitPGView import UnitPGView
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


def _make_live_sweep(sweep_idx: int, n_channels: int = 3, n_samples: int = 500) -> np.ndarray:
    """Deterministic multi-channel sweep waveform with distinct polarity per channel."""
    wave = np.zeros((n_channels, n_samples), dtype=np.float32)
    for ch in range(n_channels):
        sign = 1.0 if ch % 2 == 0 else -1.0
        amp = float(sweep_idx + 1) * 8.0 * (ch + 1)
        wave[ch, :] = sign * amp * 0.05
        # Spike at sample 120 (12 ms at 10 kHz)
        wave[ch, 118:123] = sign * amp * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
    return wave


def _find_dock(mdi: MdiView, widget):
    for dw in mdi.dock_manager.dockWidgets():
        if dw.widget() is widget:
            return dw
    return None


def test_views_opened_before_live_stream_transition_from_empty_to_streaming(qtbot):
    """Views created on an empty ViewerState must seamlessly render sweep #0, #1, ..., #N as live data starts."""
    app = QApplication.instance()
    state = ViewerState()

    mt = MultiTracePGView(state=state)
    mt_fixed = MultiTraceFixedPGView(state=state)
    st = SingleTracePGView(state=state)
    uv = UnitPGView(state=state)
    fp = UnitFootprintPGView(state=state)
    tbl = SpikeGroupTableView(state=state)
    info = ActiveUnitInfoView(state=state)

    for v in (mt, mt_fixed, st, uv, fp, tbl, info):
        qtbot.addWidget(v)
        v.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        state.start_live_session(
            sampling_rate=10000.0,
            window_size_ms=50.0,
            units=pq.uV,
            channel_name="CH0",
            aux_channels=["CH1", "CH2"],
        )
        app.processEvents()

        # First single sweep (edge case: n_sweeps == 1)
        state.append_sweep(
            stim_timestamp=0.0,
            sweep_waveform=_make_live_sweep(0),
            spike_latencies_s={0: 0.012},
        )
        app.processEvents()
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None and len(st.trace_curve.getData()[1]) > 0,
            timeout=4000,
        )
        qtbot.waitUntil(
            lambda: mt.img_item.image is not None and mt.img_item.image.size > 0,
            timeout=4000,
        )
        assert tbl.spike_tablemodel.rowCount() >= 1

        # Stream 14 more sweeps -> 15 total
        for i in range(1, 15):
            state.append_sweep(
                stim_timestamp=i * 0.1,
                sweep_waveform=_make_live_sweep(i),
                spike_latencies_s={0: 0.012},
            )
            app.processEvents()

        qtbot.waitUntil(
            lambda: len(state.get_erp()) == 15
            and st.trace_curve.getData()[1] is not None
            and float(np.max(st.trace_curve.getData()[1])) > 100.0,  # sweep 14 CH0 peak = 120 uV
            timeout=4000,
        )
        qtbot.waitUntil(
            lambda: uv.mean_curve.getData()[1] is not None and len(uv.mean_curve.getData()[1]) > 0,
            timeout=4000,
        )
        qtbot.waitUntil(lambda: "N=15" in info.lbl_metrics.text(), timeout=4000)

        state.stop_live_session()
        app.processEvents()

    assert not errors, f"Slot exceptions during empty->live transition: {errors}"


def test_dynamic_create_and_delete_components_mid_stream(qtbot):
    """Opening new views mid-stream shows existing sweeps; closing views mid-stream leaves no dangling slots."""
    app = QApplication.instance()
    state = ViewerState()
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)
    mdi.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        state.start_live_session(
            sampling_rate=10000.0,
            window_size_ms=50.0,
            units=pq.uV,
            channel_name="CH0",
            aux_channels=["CH1", "CH2"],
        )

        # Stream 10 sweeps before opening any views
        for i in range(10):
            state.append_sweep(
                stim_timestamp=i * 0.1,
                sweep_waveform=_make_live_sweep(i),
                spike_latencies_s={0: 0.012},
            )
        app.processEvents()

        # Open multiple views MID-STREAM
        mt = mdi.newWindow("MultiTrace (PyQtGraph)", wrap_in_channel_group=False)
        st = mdi.newWindow("SingleTrace (PyQtGraph)", wrap_in_channel_group=False)
        uv = mdi.newWindow("UnitView (PyQtGraph)", wrap_in_channel_group=False)
        fp = mdi.newWindow("UnitFootprint (PyQtGraph)", wrap_in_channel_group=False)
        tbl = mdi.newWindow("SpikeGroupTable", wrap_in_channel_group=False)
        info = mdi.newWindow("ActiveUnitInfo", wrap_in_channel_group=False)
        app.processEvents()

        # Newly opened views must immediately display the 10 already-buffered sweeps
        qtbot.waitUntil(
            lambda: mt.img_item.image is not None
            and mt.img_item.image.size > 0
            and st.trace_curve.getData()[1] is not None
            and len(st.trace_curve.getData()[1]) > 0,
            timeout=4000,
        )
        qtbot.waitUntil(lambda: "N=10" in info.lbl_metrics.text(), timeout=4000)

        # Stream 5 more sweeps -> all open views update to 15
        for i in range(10, 15):
            state.append_sweep(
                stim_timestamp=i * 0.1,
                sweep_waveform=_make_live_sweep(i),
                spike_latencies_s={0: 0.012},
            )
        app.processEvents()
        qtbot.waitUntil(lambda: "N=15" in info.lbl_metrics.text(), timeout=4000)

        # Delete half the views MID-STREAM
        for doomed in (mt, uv, fp):
            dock = _find_dock(mdi, doomed)
            assert dock is not None
            dock.closeDockWidget()
        app.processEvents()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
        gc.collect()

        for doomed in (mt, uv, fp):
            assert not shiboken6.isValid(doomed)

        # Continue streaming 10 more sweeps -> remaining views must update cleanly with zero exceptions
        for i in range(15, 25):
            state.append_sweep(
                stim_timestamp=i * 0.1,
                sweep_waveform=_make_live_sweep(i),
                spike_latencies_s={0: 0.012},
            )
        app.processEvents()

        qtbot.waitUntil(
            lambda: "N=25" in info.lbl_metrics.text()
            and st.trace_curve.getData()[1] is not None
            and float(np.max(st.trace_curve.getData()[1])) > 180.0,  # sweep 24 peak = 200 uV
            timeout=4000,
        )
        assert tbl.spike_tablemodel.rowCount() >= 1

        state.stop_live_session()

    mdi.close()
    app.processEvents()
    assert not errors, f"Slot exceptions during mid-stream create/delete: {errors}"


def test_follow_live_pause_scrub_and_resume_during_stream(qtbot):
    """Pausing follow_live pins views to historical sweep while new sweeps buffer; resuming jumps to latest."""
    app = QApplication.instance()
    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )

    st = SingleTracePGView(state=state)
    mt = MultiTracePGView(state=state)
    qtbot.addWidget(st)
    qtbot.addWidget(mt)
    st.show()
    mt.show()

    with capture_qt_slot_exceptions() as errors:
        for i in range(6):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2))
        app.processEvents()
        assert state.stimno == 5

        # Pause live-follow and scrub back to sweep 1 (CH0 peak = 16 uV)
        state.set_follow_live(False)
        state.setStimNo(1)
        app.processEvents()
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None
            and 10.0 < float(np.max(st.trace_curve.getData()[1])) < 25.0,
            timeout=4000,
        )

        # Stream 10 more sweeps in the background -> stimno must stay pinned at 1
        for i in range(6, 16):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2))
        app.processEvents()

        assert len(state.get_erp()) == 16
        assert state.stimno == 1
        assert float(np.max(st.trace_curve.getData()[1])) < 25.0

        # Resume follow_live -> must jump to latest sweep (15, peak = 128 uV)
        state.set_follow_live(True)
        app.processEvents()
        assert state.stimno == 15
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None
            and float(np.max(st.trace_curve.getData()[1])) > 100.0,
            timeout=4000,
        )

        state.stop_live_session()

    assert not errors, f"Slot exceptions during pause/scrub/resume: {errors}"


def test_unit_crud_and_channel_switching_mid_stream(qtbot):
    """Adding, editing, switching, and deleting units + switching channels mid-stream stays consistent."""
    app = QApplication.instance()
    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1", "CH2"],
    )

    st = SingleTracePGView(state=state)
    mt = MultiTracePGView(state=state)
    uv = UnitPGView(state=state)
    tbl = SpikeGroupTableView(state=state)
    info = ActiveUnitInfoView(state=state)
    for v in (st, mt, uv, tbl, info):
        qtbot.addWidget(v)
        v.show()

    with capture_qt_slot_exceptions() as errors:
        for i in range(5):
            state.append_sweep(i * 0.1, _make_live_sweep(i), spike_latencies_s={0: 0.012})
        app.processEvents()

        # Add a second unit mid-stream and annotate a spike on it
        state.addUnitGroup()
        u1_idx = len(state.spike_groups) - 1
        state.spike_groups[u1_idx].channel = "CH1"
        state.setUnitGroup(u1_idx)
        state.setUnit(120, stimno=3, unit_idx=u1_idx)
        app.processEvents()
        assert tbl.spike_tablemodel.rowCount() == 2
        qtbot.waitUntil(
            lambda: state.spike_groups[u1_idx].event.name in info.lbl_unit_title.text(),
            timeout=4000,
        )

        # Switch active channel to CH1 (negative polarity) mid-stream
        state.set_active_channel("CH1")
        for i in range(5, 10):
            state.append_sweep(i * 0.1, _make_live_sweep(i), spike_latencies_s={0: 0.012, u1_idx: 0.012})
        app.processEvents()

        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None
            and float(np.min(st.trace_curve.getData()[1])) < -100.0,
            timeout=4000,
        )

        # Delete active unit mid-stream while more sweeps arrive
        state.removeUnitGroup(state.spike_groups[u1_idx])
        for i in range(10, 14):
            state.append_sweep(i * 0.1, _make_live_sweep(i), spike_latencies_s={0: 0.012})
        app.processEvents()

        assert tbl.spike_tablemodel.rowCount() == 1
        assert len(state.get_erp()) == 14

        state.stop_live_session()

    assert not errors, f"Slot exceptions during mid-stream unit CRUD / channel switch: {errors}"


def test_live_session_stop_resume_clear_restart_cycle(qtbot):
    """Views remain valid and accurate across start -> stop -> resume -> stop -> clear -> restart."""
    app = QApplication.instance()
    state = ViewerState()
    st = SingleTracePGView(state=state)
    mt = MultiTracePGView(state=state)
    tbl = SpikeGroupTableView(state=state)
    for v in (st, mt, tbl):
        qtbot.addWidget(v)
        v.show()

    with capture_qt_slot_exceptions() as errors:
        # Session 1: 5 sweeps
        state.start_live_session(
            sampling_rate=10000.0, window_size_ms=50.0, units=pq.uV, channel_name="CH0", aux_channels=["CH1"]
        )
        for i in range(5):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        state.stop_live_session()
        app.processEvents()
        assert len(state.get_erp()) == 5

        # Resume session 1: +4 sweeps -> 9 total
        state.resume_live_session()
        for i in range(5, 9):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        state.stop_live_session()
        app.processEvents()
        assert len(state.get_erp()) == 9

        # Clear and start fresh Session 2: 3 sweeps
        state.clear_live_session()
        app.processEvents()
        state.start_live_session(
            sampling_rate=10000.0, window_size_ms=50.0, units=pq.uV, channel_name="CH0", aux_channels=["CH1"]
        )
        for i in range(3):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2))
        app.processEvents()

        assert len(state.get_erp()) == 3
        assert state.stimno == 2
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None and len(st.trace_curve.getData()[1]) > 0,
            timeout=4000,
        )
        state.stop_live_session()

    assert not errors, f"Slot exceptions during stop/resume/clear/restart cycle: {errors}"


def test_malformed_sweeps_and_throttled_frame_flush(qtbot, monkeypatch):
    """NaN/Inf/flatline sweeps and throttled live frame intervals must not crash or drop final sweep updates."""
    app = QApplication.instance()
    # Enable real frame throttling (override autouse fixture's 0 ms)
    monkeypatch.setattr(ViewerState, "live_frame_interval_ms", 50)

    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )

    st = SingleTracePGView(state=state)
    mt = MultiTracePGView(state=state)
    qtbot.addWidget(st)
    qtbot.addWidget(mt)
    st.show()
    mt.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        # Sweep 0: all zeros (flatline)
        state.append_sweep(0.0, np.zeros((2, 500), dtype=np.float32))
        # Sweep 1: contains NaN and Inf
        bad = np.ones((2, 500), dtype=np.float32) * 5.0
        bad[0, 50] = np.nan
        bad[0, 100] = np.inf
        bad[1, 150] = -np.inf
        state.append_sweep(0.1, bad)
        # Rapid burst of 18 normal sweeps under throttling
        for i in range(2, 20):
            state.append_sweep(i * 0.01, _make_live_sweep(i, n_channels=2))

        # Explicit flush must deliver the final sweep (index 19) to views
        state.flush_live_frame()
        app.processEvents()

        assert len(state.get_erp()) == 20
        assert state.stimno == 19
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None
            and float(np.nanmax(st.trace_curve.getData()[1])) > 140.0,  # sweep 19 peak = 160 uV
            timeout=4000,
        )
        state.stop_live_session()

    assert not errors, f"Slot exceptions during malformed sweeps / throttled flush: {errors}"


def test_layout_perspective_switching_mid_stream(qtbot):
    """Switching between Live Search and Live Tracking layouts mid-stream preserves singleton and updates cleanly."""
    app = QApplication.instance()
    state = ViewerState()
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)
    mdi.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        mdi.apply_default_layout("Live Search Layout (Electrode Hunting)")
        app.processEvents()
        live_widget_before = mdi._open_ephys_live_dock.widget()

        # Start live streaming while in Live Search Layout
        state.start_live_session(
            sampling_rate=10000.0,
            window_size_ms=50.0,
            units=pq.uV,
            channel_name="CH0",
            aux_channels=["CH1", "CH2"],
        )
        for i in range(6):
            state.append_sweep(i * 0.1, _make_live_sweep(i), spike_latencies_s={0: 0.012})
        app.processEvents()

        # Disable auto-scan timer before switching layouts
        state.set_auto_scan_live(False)

        # Switch to Live Tracking Layout MID-STREAM
        mdi.apply_default_layout("Live Tracking Layout (Protocol Execution)")
        app.processEvents()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()

        # Stream 6 more sweeps in Live Tracking Layout
        for i in range(6, 12):
            state.append_sweep(i * 0.1, _make_live_sweep(i), spike_latencies_s={0: 0.012})
        app.processEvents()

        # Switch back to Live Search Layout MID-STREAM
        mdi.apply_default_layout("Live Search Layout (Electrode Hunting)")
        app.processEvents()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
        state.set_auto_scan_live(False)

        # OpenEphysLive singleton must remain the exact same instance
        assert mdi._open_ephys_live_dock.widget() is live_widget_before

        for i in range(12, 16):
            state.append_sweep(i * 0.1, _make_live_sweep(i), spike_latencies_s={0: 0.012})
        app.processEvents()

        assert len(state.get_erp()) == 16
        state.stop_live_session()

    mdi.close()
    app.processEvents()
    assert not errors, f"Slot exceptions during mid-stream layout switching: {errors}"


def test_in_flight_worker_cancellation_on_close_and_session_clear(qtbot):
    """Closing a view or clearing a live session while render tasks are in-flight must not crash or leak stale data."""
    app = QApplication.instance()
    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )

    mt_doomed = MultiTracePGView(state=state)
    st_surviving = SingleTracePGView(state=state)
    qtbot.addWidget(st_surviving)
    mt_doomed.show()
    st_surviving.show()

    with capture_qt_slot_exceptions() as errors:
        # Trigger rapid render submissions on both views
        for i in range(10):
            state.append_sweep(i * 0.05, _make_live_sweep(i, n_channels=2))
        mt_doomed.render()
        st_surviving.update_figure()

        # Immediately close and delete mt_doomed while background render may still be in-flight
        mt_doomed.close()
        mt_doomed.deleteLater()
        app.processEvents()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()

        # Clear live session and start a new session with distinct negative-polarity amplitude on CH0
        state.stop_live_session()
        state.clear_live_session()
        state.start_live_session(
            sampling_rate=10000.0,
            window_size_ms=50.0,
            units=pq.uV,
            channel_name="CH0",
            aux_channels=["CH1"],
        )
        neg_wave = np.full((2, 500), -42.0, dtype=np.float32)
        state.append_sweep(0.0, neg_wave)
        app.processEvents()

        qtbot.waitUntil(
            lambda: st_surviving.trace_curve.getData()[1] is not None
            and len(st_surviving.trace_curve.getData()[1]) == 500
            and float(np.mean(st_surviving.trace_curve.getData()[1])) < -30.0,
            timeout=4000,
        )
        state.stop_live_session()

    assert not errors, f"Slot exceptions during in-flight worker cancellation: {errors}"


def test_live_session_geometry_change_channels_rate_and_window(qtbot):
    """Open PG views must adapt cleanly when a new live session changes channel count, sample rate, and window size."""
    app = QApplication.instance()
    state = ViewerState()

    mt = MultiTracePGView(state=state)
    mt_fixed = MultiTraceFixedPGView(state=state)
    st = SingleTracePGView(state=state)
    uv = UnitPGView(state=state)
    fp = UnitFootprintPGView(state=state)
    for v in (mt, mt_fixed, st, uv, fp):
        qtbot.addWidget(v)
        v.show()

    with capture_qt_slot_exceptions() as errors:
        # Session A: 2 channels, 10 kHz, 50 ms -> 500 samples/sweep
        state.start_live_session(
            sampling_rate=10000.0,
            window_size_ms=50.0,
            units=pq.uV,
            channel_name="CH0",
            aux_channels=["CH1"],
        )
        for i in range(5):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2, n_samples=500), spike_latencies_s={0: 0.012})
        app.processEvents()
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None and len(st.trace_curve.getData()[1]) == 500,
            timeout=4000,
        )

        # Stop, clear, and restart with Session B: 4 channels, 20 kHz, 100 ms -> 2000 samples/sweep
        state.stop_live_session()
        state.clear_live_session()
        state.start_live_session(
            sampling_rate=20000.0,
            window_size_ms=100.0,
            units=pq.uV,
            channel_name="CH0",
            aux_channels=["CH1", "CH2", "CH3"],
        )
        for i in range(5):
            state.append_sweep(
                i * 0.2,
                _make_live_sweep(i, n_channels=4, n_samples=2000),
                spike_latencies_s={0: 0.006},
            )
        app.processEvents()

        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None and len(st.trace_curve.getData()[1]) == 2000,
            timeout=4000,
        )
        assert len(state.get_available_channels()) == 4
        assert state.get_erp().shape == (5, 2000)

        # Switch to the newly added 4th channel CH3
        state.set_active_channel("CH3")
        app.processEvents()
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None and float(np.min(st.trace_curve.getData()[1])) < -100.0,
            timeout=4000,
        )
        state.stop_live_session()

    assert not errors, f"Slot exceptions during live session geometry change: {errors}"


def test_live_checkpoint_save_contains_sweeps_units_and_markers(tmp_path):
    """Live checkpoint JSON atomically persists stimulus timestamps, tracked units, and protocol markers."""
    import json

    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )
    for i in range(8):
        state.append_sweep(
            stim_timestamp=i * 0.25,
            sweep_waveform=_make_live_sweep(i, n_channels=2),
            spike_latencies_s={0: 0.012},
        )
    state.add_protocol_marker("2 Hz Tetanus Start", stimno=4)

    ckpt_path = tmp_path / "live_checkpoint.json"
    saved = state.save_live_checkpoint(path=ckpt_path)
    assert saved is not None
    assert ckpt_path.exists()

    payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert len(payload["stim_times_s"]) == 8
    assert pytest.approx(payload["stim_times_s"][-1], abs=1e-6) == 1.75
    assert len(payload["units"]) >= 1
    assert len(payload["units"][0]["spike_times_s"]) == 8
    assert any(m.get("label") == "2 Hz Tetanus Start" for m in payload.get("protocol_markers", []))

    state.stop_live_session()


def test_duplicate_bursty_and_clock_reset_ttl_timestamps_mid_stream(qtbot):
    """OnlineTTLDetector refractory gating + duplicate/out-of-order timestamps in append_sweep must not crash views."""
    from spikespy.processing import OnlineTTLDetector

    # 1. OnlineTTLDetector must suppress bursty chatter within refractory window
    sr = 10000.0
    det = OnlineTTLDetector(threshold=2.5, min_width_samples=2, refractory_s=0.05)
    chunk = np.zeros(2000, dtype=np.float32)  # 200 ms
    # Pulse 1 at sample 100 (10 ms)
    chunk[100:110] = 5.0
    # Chatter pulse at sample 200 (20 ms, inside 50 ms refractory -> must be ignored)
    chunk[200:210] = 5.0
    # Pulse 2 at sample 800 (80 ms, outside 50 ms refractory -> must be detected)
    chunk[800:810] = 5.0
    triggers = det.process_chunk(chunk, start_sample=0, sample_rate=sr)
    assert len(triggers) == 2

    # 2. ViewerState + open views must tolerate duplicate, overlapping, and clock-reset timestamps
    app = QApplication.instance()
    state = ViewerState()
    state.start_live_session(
        sampling_rate=sr,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )

    mt = MultiTracePGView(state=state)
    st = SingleTracePGView(state=state)
    info = ActiveUnitInfoView(state=state)
    for v in (mt, st, info):
        qtbot.addWidget(v)
        v.show()

    with capture_qt_slot_exceptions() as errors:
        timestamps = [0.0, 0.1, 0.1, 0.105, 0.2, 0.02, 0.3]  # duplicate, overlapping, and backwards clock reset
        for idx, ts in enumerate(timestamps):
            state.append_sweep(
                stim_timestamp=ts,
                sweep_waveform=_make_live_sweep(idx, n_channels=2),
                spike_latencies_s={0: 0.012},
            )
            app.processEvents()

        assert len(state.get_erp()) == len(timestamps)
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None and len(st.trace_curve.getData()[1]) == 500,
            timeout=4000,
        )
        state.stop_live_session()

    assert not errors, f"Slot exceptions on duplicate/clock-reset TTL timestamps: {errors}"


def test_zmq_disconnect_malformed_frames_and_reconnect(qtbot):
    """Stream worker survives malformed ZMQ frames, server disconnect, and mid-stream reconnect without hanging."""
    import time
    from spikespy.open_ephys_addin import OpenEphysLiveView
    from tests.mock_open_ephys_server import MockOpenEphysServer

    data_port, event_port, http_port = 5626, 5627, 37545
    server1 = MockOpenEphysServer(
        host="127.0.0.1",
        data_port=data_port,
        event_port=event_port,
        http_port=http_port,
        n_channels=2,
        sample_rate=10000.0,
        stim_freq_hz=10.0,
    )
    server1.start()

    state = ViewerState()
    live_view = OpenEphysLiveView(state=state)
    qtbot.addWidget(live_view)
    live_view.spin_data_port.setValue(data_port)
    live_view.spin_event_port.setValue(event_port)
    live_view.spin_http_port.setValue(http_port)

    server2 = None
    try:
        with capture_qt_slot_exceptions() as errors:
            live_view.start_stream()
            qtbot.waitUntil(lambda: state.get_erp() is not None and len(state.get_erp()) >= 3, timeout=8000)
            sweeps_before_drop = len(state.get_erp())

            # Inject malformed/truncated frames directly onto the ZMQ data PUB socket
            if getattr(server1, "_data_sock", None) is not None:
                try:
                    server1._data_sock.send_multipart([b"GARBAGE_TOPIC", b"{not valid json"])
                    server1._data_sock.send_multipart([b"DATA"])
                except Exception:
                    pass

            # Simulate sudden Open Ephys crash / disconnect
            server1.stop()
            time.sleep(0.25)
            QApplication.instance().processEvents()

            # Restart server on the same ports (simulating Open Ephys restart / reconnect)
            server2 = MockOpenEphysServer(
                host="127.0.0.1",
                data_port=data_port,
                event_port=event_port,
                http_port=http_port,
                n_channels=2,
                sample_rate=10000.0,
                stim_freq_hz=10.0,
            )
            server2.start()

            # Worker should recover and continue appending sweeps
            qtbot.waitUntil(
                lambda: state.get_erp() is not None and len(state.get_erp()) > sweeps_before_drop + 2,
                timeout=8000,
            )

            # Stopping stream must shut down worker thread cleanly without hanging
            live_view.stop_stream()
            QApplication.instance().processEvents()
            assert live_view.worker is None or not live_view.worker.isRunning()

        assert not errors, f"Slot exceptions during ZMQ disconnect/reconnect: {errors}"
    finally:
        try:
            live_view.stop_stream()
        except Exception:
            pass
        server1.stop()
        if server2 is not None:
            server2.stop()


def test_undo_during_active_live_streaming(qtbot):
    """Undoing a spike edit or unit deletion mid-stream must restore the unit without losing live sweeps."""
    app = QApplication.instance()
    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )

    tbl = SpikeGroupTableView(state=state)
    info = ActiveUnitInfoView(state=state)
    st = SingleTracePGView(state=state)
    for v in (tbl, info, st):
        qtbot.addWidget(v)
        v.show()

    with capture_qt_slot_exceptions() as errors:
        for i in range(6):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        app.processEvents()
        assert len(state.spike_groups) == 1
        assert len(state.spike_groups[0].event) == 6

        # Edit a spike latency on sweep 2 (records undo entry)
        orig_latency = float(state.spike_groups[0].event[2].rescale(pq.s).magnitude)
        state.setUnit(220, stimno=2, unit_idx=0)
        app.processEvents()

        # Continue streaming 4 more sweeps BEFORE hitting undo
        for i in range(6, 10):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        app.processEvents()
        assert len(state.get_erp()) == 10

        # Trigger undo -> live buffer must still have all 10 sweeps, and no crash
        state.undo()
        app.processEvents()
        assert len(state.get_erp()) == 10
        assert len(state.spike_groups) == 1
        # Sweep 2 spike should be restored to original latency
        restored_times = state.spike_groups[0].event.rescale(pq.s).magnitude
        assert np.any(np.isclose(restored_times, orig_latency, atol=1e-3))

        # Stream 2 more sweeps after undo to verify pipeline remains healthy
        for i in range(10, 12):
            state.append_sweep(i * 0.1, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        app.processEvents()
        assert len(state.get_erp()) == 12

        state.stop_live_session()

    assert not errors, f"Slot exceptions during live undo: {errors}"


def test_live_disk_cache_spillover_scrub_save_and_cleanup(qtbot, tmp_path):
    """Disk-backed live buffers scrub cleanly, save/reload via NIX, and delete temp cache files on clear."""
    from pathlib import Path
    from spikespy.io_manager import load_file, save_state_to_nix

    app = QApplication.instance()
    state = ViewerState()
    state.live_disk_cache = True
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )

    st = SingleTracePGView(state=state)
    qtbot.addWidget(st)
    st.show()

    with capture_qt_slot_exceptions() as errors:
        # Stream 40 sweeps with distinct amplitudes
        for i in range(40):
            state.append_sweep(i * 0.05, _make_live_sweep(i, n_channels=2), spike_latencies_s={0: 0.012})
        app.processEvents()
        assert len(state.get_erp()) == 40

        # Collect any disk-backed cache file paths currently owned by the live buffers
        cache_paths = []
        for buf in getattr(state, "_live_erp_buffers", {}).values():
            p = getattr(buf, "_backing_path", None) or getattr(buf, "_mmap_path", None)
            if p is not None:
                cache_paths.append(Path(p))

        # Scrub back to sweep 0 and switch channels while disk-backed
        state.set_follow_live(False)
        state.setStimNo(0)
        app.processEvents()
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None
            and 5.0 < float(np.max(st.trace_curve.getData()[1])) < 15.0,
            timeout=4000,
        )
        state.set_active_channel("CH1")
        app.processEvents()
        qtbot.waitUntil(
            lambda: st.trace_curve.getData()[1] is not None
            and float(np.min(st.trace_curve.getData()[1])) < -10.0,
            timeout=4000,
        )

        # Stop, save to NIX, and verify reload preserves all 40 sweeps
        state.stop_live_session()
        nix_path = tmp_path / "disk_cache_session.h5"
        save_state_to_nix(str(nix_path), state.spike_groups, data=state.segment)
        assert nix_path.exists()
        loaded_seg, _, loaded_evt, loaded_sgs = load_file(str(nix_path), "h5")
        assert loaded_seg is not None
        assert len(loaded_evt) == 40
        assert len(loaded_sgs) >= 1

        # Clear live session -> temp disk-cache files must be removed
        state.clear_live_session()
        app.processEvents()
        for p in cache_paths:
            assert not p.exists(), f"Leaked disk-cache file after clear_live_session: {p}"

    assert not errors, f"Slot exceptions during disk-cache spillover/cleanup: {errors}"


def test_mdi_close_event_during_active_live_stream(qtbot):
    """Closing MdiView while live streaming and auto-scan are active shuts down cleanly with zero slot exceptions."""
    app = QApplication.instance()
    state = ViewerState()
    mdi = MdiView(state=state, check_updates=False)
    mdi.show()
    app.processEvents()

    with capture_qt_slot_exceptions() as errors:
        mdi.apply_default_layout("Live Search Layout (Electrode Hunting)")
        app.processEvents()

        state.start_live_session(
            sampling_rate=10000.0,
            window_size_ms=50.0,
            units=pq.uV,
            channel_name="CH0",
            aux_channels=["CH1", "CH2"],
        )
        for i in range(8):
            state.append_sweep(i * 0.1, _make_live_sweep(i), spike_latencies_s={0: 0.012})
        app.processEvents()

        # Close the entire main window while streaming is still active!
        mdi.close()
        app.processEvents()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
        gc.collect()

        # Clean up state after window close; emitting stop must not crash any lingering slot
        state.set_auto_scan_live(False)
        state.stop_live_session()
        app.processEvents()

    assert not errors, f"Slot exceptions during MdiView.closeEvent mid-stream: {errors}"


