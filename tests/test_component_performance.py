"""Performance benchmark and regression tests for all registered SpikeSpy components.

Measures and enforces generous, CI-safe latency budgets across every component in
``spikespy.SpikeSpy.window_options``:
1. Creation + deletion latency (instantiation, initial render, and teardown).
2. Live-streaming sweep-update latency (20-sweep burst per component).
3. Rapid stimulus scrubbing and channel-switching latency.
4. Combined multi-view Live Cockpit frame budget under throttled 20 Hz streaming
   verified with ``UIWatchdog``.
"""

from __future__ import annotations

import gc
import os
import time
from typing import List

import neo
import numpy as np
import pytest
import quantities as pq
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from spikespy.ActiveUnitInfoView import ActiveUnitInfoView
from spikespy.MultiTracePGView import MultiTracePGView
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.SpikeGroupTable import SpikeGroupTableView
from spikespy.SpikeSpy import MdiView, window_options
from spikespy.UnitFootprintPGView import UnitFootprintPGView
from spikespy.UnitPGView import UnitPGView
from spikespy.ViewSettingsPanel import ViewSettingsPanel
from spikespy.ViewerState import ViewerState, tracked_neuron_unit
from spikespy.open_ephys_addin.oe_live_view import OpenEphysLiveView
from spikespy.ui_diagnostics import UIWatchdog


ALL_WINDOW_KEYS: List[str] = list(window_options.keys())

LEGACY_MPL_KEYS = {
    "MultiTrace",
    "MultiTraceFixedView",
    "UnitView",
    "UnitFootprintView",
    "SingleTraceView",
    "Events",
}


def _flush_deferred_deletes(app: QApplication) -> None:
    app.processEvents()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    gc.collect()


def _make_live_sweep(sweep_idx: int, n_channels: int = 3, n_samples: int = 500) -> np.ndarray:
    wave = np.zeros((n_channels, n_samples), dtype=np.float32)
    for ch in range(n_channels):
        sign = 1.0 if ch % 2 == 0 else -1.0
        amp = float((sweep_idx % 10) + 1) * 10.0 * (ch + 1)
        wave[ch, :] = sign * amp * 0.05
        wave[ch, 118:123] = sign * amp * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
    return wave


def _build_offline_state(n_sweeps: int = 20, n_samples: int = 500) -> ViewerState:
    state = ViewerState()
    sr = 10000.0 * pq.Hz
    stim_times = np.arange(n_sweeps) * 0.05 * pq.s
    event_sig = neo.Event(stim_times, name="stim", units=pq.s)
    seg = neo.Segment("PerfSeg")
    seg.events.append(event_sig)

    for ch in range(3):
        sweeps = np.zeros((n_sweeps, n_samples), dtype=np.float32)
        for s in range(n_sweeps):
            sweeps[s, 118:123] = (ch + 1) * (s + 1) * 2.0
        sig = neo.AnalogSignal(sweeps.flatten(), units=pq.uV, sampling_rate=sr, name=f"CH{ch}")
        seg.analogsignals.append(sig)

    u0_times = np.array([float(st.magnitude) + 0.012 for st in stim_times]) * pq.s
    evt0 = neo.Event(u0_times, name="unit_0", units=pq.s)
    evt0.annotations["channel"] = "CH0"
    evt0.annotations["neighbor_channels"] = ["CH1"]
    u0 = tracked_neuron_unit(event=evt0, channel="CH0", neighbor_channels=["CH1"])

    state.window_size = 50 * pq.ms
    state.segment = seg
    state.set_data(analog_signal=seg.analogsignals[0], event_signal=event_sig, spike_groups=[u0])
    return state


@pytest.fixture(scope="module")
def perf_mdi(qapp):
    state = _build_offline_state(n_sweeps=20, n_samples=500)
    mdi = MdiView(state=state, check_updates=False)
    mdi.show()
    qapp.processEvents()
    yield mdi, state
    mdi.close()
    _flush_deferred_deletes(qapp)


@pytest.mark.parametrize("window_key", ALL_WINDOW_KEYS)
def test_component_create_and_delete_latency(qapp, perf_mdi, window_key):
    """Creating and cleanly tearing down any registered component stays within latency budget."""
    mdi, _state = perf_mdi

    t0 = time.perf_counter()
    widget = mdi.newWindow(window_key, wrap_in_channel_group=False)
    qapp.processEvents()
    create_ms = (time.perf_counter() - t0) * 1000.0

    dock = next(dw for dw in mdi.dock_manager.dockWidgets() if dw.widget() is widget)
    t1 = time.perf_counter()
    dock.closeDockWidget()
    _flush_deferred_deletes(qapp)
    delete_ms = (time.perf_counter() - t1) * 1000.0

    create_budget_ms = 4000.0 if window_key in LEGACY_MPL_KEYS or window_key == "OpenEphysLive" else 2500.0
    delete_budget_ms = 1500.0

    assert create_ms < create_budget_ms, (
        f"{window_key} creation took {create_ms:.1f} ms (budget {create_budget_ms:.0f} ms)"
    )
    assert delete_ms < delete_budget_ms, (
        f"{window_key} deletion took {delete_ms:.1f} ms (budget {delete_budget_ms:.0f} ms)"
    )


@pytest.mark.parametrize("window_key", ALL_WINDOW_KEYS)
def test_component_live_sweep_burst_latency(qapp, window_key):
    """Every registered component handles a 20-sweep live burst without blocking the GUI thread."""
    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1", "CH2"],
    )
    # Seed 5 initial sweeps before timing so one-time setup is excluded
    for i in range(5):
        state.append_sweep(i * 0.05, _make_live_sweep(i), spike_latencies_s={0: 0.012})

    widget = window_options[window_key](state=state)
    widget.show()
    qapp.processEvents()

    n_burst = 20
    try:
        t0 = time.perf_counter()
        for i in range(5, 5 + n_burst):
            state.append_sweep(i * 0.05, _make_live_sweep(i), spike_latencies_s={0: 0.012})
            qapp.processEvents()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = elapsed_ms / n_burst

        # PG/Qt components must easily sustain >= 10 Hz (<100 ms/sweep); legacy MPL gets a looser budget
        per_sweep_budget_ms = 250.0 if window_key in LEGACY_MPL_KEYS else 100.0
        assert avg_ms < per_sweep_budget_ms, (
            f"{window_key} averaged {avg_ms:.1f} ms/sweep over {n_burst} live sweeps "
            f"(budget {per_sweep_budget_ms:.0f} ms/sweep)"
        )
    finally:
        state.stop_live_session()
        widget.close()
        widget.deleteLater()
        _flush_deferred_deletes(qapp)


@pytest.mark.parametrize("window_key", ALL_WINDOW_KEYS)
def test_component_scrub_and_channel_switch_latency(qapp, window_key):
    """Rapidly scrubbing stimuli and switching channels stays responsive for every component."""
    state = _build_offline_state(n_sweeps=20, n_samples=500)
    widget = window_options[window_key](state=state)
    widget.show()
    qapp.processEvents()

    try:
        # 15 stimulus scrubs
        t0 = time.perf_counter()
        for s in range(15):
            state.setStimNo(s)
            qapp.processEvents()
        scrub_avg_ms = ((time.perf_counter() - t0) * 1000.0) / 15.0

        # 6 channel switches
        channels = ["CH0", "CH1", "CH2", "CH0", "CH1", "CH2"]
        t1 = time.perf_counter()
        for ch in channels:
            state.set_active_channel(ch)
            qapp.processEvents()
        ch_avg_ms = ((time.perf_counter() - t1) * 1000.0) / len(channels)

        scrub_budget_ms = 300.0 if window_key in LEGACY_MPL_KEYS else 120.0
        if window_key == "MultiTrace (PyQtGraph)":
            ch_budget_ms = 1500.0
        elif window_key in LEGACY_MPL_KEYS:
            ch_budget_ms = 750.0
        else:
            ch_budget_ms = 400.0

        assert scrub_avg_ms < scrub_budget_ms, (
            f"{window_key} scrub averaged {scrub_avg_ms:.1f} ms/step (budget {scrub_budget_ms:.0f} ms)"
        )
        assert ch_avg_ms < ch_budget_ms, (
            f"{window_key} channel switch averaged {ch_avg_ms:.1f} ms/step (budget {ch_budget_ms:.0f} ms)"
        )
    finally:
        widget.close()
        widget.deleteLater()
        _flush_deferred_deletes(qapp)


def test_combined_live_cockpit_frame_budget(qapp, monkeypatch):
    """All 8 core live cockpit views running simultaneously stay responsive with zero severe UIWatchdog stalls."""
    # Enable production live frame coalescing (~30 fps)
    monkeypatch.setattr(ViewerState, "live_frame_interval_ms", 33)

    state = ViewerState()
    state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1", "CH2"],
    )
    for i in range(5):
        state.append_sweep(i * 0.05, _make_live_sweep(i), spike_latencies_s={0: 0.012})

    views = [
        MultiTracePGView(state=state),
        SingleTracePGView(state=state),
        UnitPGView(state=state),
        UnitFootprintPGView(state=state),
        SpikeGroupTableView(state=state),
        ActiveUnitInfoView(state=state),
        ViewSettingsPanel(state=state),
        OpenEphysLiveView(state=state),
    ]
    for v in views:
        v.show()
    qapp.processEvents()

    watchdog = UIWatchdog(stall_threshold_ms=500.0, heartbeat_interval_ms=30, log_to_stderr=False)
    watchdog.start()
    try:
        n_sweeps = 30
        t0 = time.perf_counter()
        for i in range(5, 5 + n_sweeps):
            state.append_sweep(i * 0.05, _make_live_sweep(i), spike_latencies_s={0: 0.012})
            qapp.processEvents()
        state.flush_live_frame()
        qapp.processEvents()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = elapsed_ms / n_sweeps

        assert len(state.get_erp()) == 5 + n_sweeps
        assert avg_ms < 400.0, (
            f"Combined 8-view live cockpit averaged {avg_ms:.1f} ms/sweep (budget < 400 ms on offscreen CPU)"
        )
        assert len(watchdog.reports) == 0, (
            f"UIWatchdog detected {len(watchdog.reports)} stall(s) >= 500 ms during cockpit stream"
        )
    finally:
        watchdog.stop()
        state.stop_live_session()
        for v in views:
            v.close()
            v.deleteLater()
        _flush_deferred_deletes(qapp)
