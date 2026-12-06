"""Round-trip tests for unit CSV and NPZ import/export in spikespy.io_manager.

Covers:
1. export_units_csv -> import_units_csv round-trip preserving timestamps, channels,
   neighbor channels, and tracking parameters across multiple units (including empty units).
2. export_units_npz round-trip on both offline and stopped live-session states.
3. Graceful handling of malformed / missing-column / empty CSV files.
"""

from __future__ import annotations

import os
import neo
import numpy as np
import pytest
import quantities as pq

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from spikespy.ViewerState import ViewerState, tracked_neuron_unit
from spikespy.io_manager import (
    export_units_csv,
    export_units_npz,
    import_units_csv,
)


def _make_state_with_rich_units() -> ViewerState:
    state = ViewerState()
    sr = 10000.0 * pq.Hz
    n_sweeps = 6
    n_samples = 500
    stim_times = np.arange(n_sweeps) * 0.05 * pq.s
    event_sig = neo.Event(stim_times, name="stim", units=pq.s)

    seg = neo.Segment("UnitIOSeg")
    seg.events.append(event_sig)
    for ch in range(3):
        wave = np.zeros((n_sweeps, n_samples), dtype=np.float32)
        wave[:, 118:123] = (ch + 1) * 20.0
        sig = neo.AnalogSignal(wave.flatten(), units=pq.uV, sampling_rate=sr, name=f"CH{ch}")
        seg.analogsignals.append(sig)

    u0_times = np.array([float(st.magnitude) + 0.012 for st in stim_times]) * pq.s
    evt0 = neo.Event(u0_times, name="unit_0", units=pq.s)
    evt0.annotations["channel"] = "CH0"
    evt0.annotations["neighbor_channels"] = ["CH1", "CH2"]
    u0 = tracked_neuron_unit(
        event=evt0,
        channel="CH0",
        neighbor_channels=["CH1", "CH2"],
        auto_track=True,
        tracking_window_ms=4.5,
        tracking_threshold_mv=0.75,
        tracking_max_skips=3,
    )

    u1_times = np.array([float(stim_times[i].magnitude) + 0.025 for i in (0, 2, 4)]) * pq.s
    evt1 = neo.Event(u1_times, name="unit_1", units=pq.s)
    evt1.annotations["channel"] = "CH1"
    u1 = tracked_neuron_unit(
        event=evt1,
        channel="CH1",
        neighbor_channels=[],
        auto_track=False,
    )

    # Empty unit (0 spikes) should not crash export
    evt2 = neo.Event(np.array([], dtype=float) * pq.s, name="unit_empty", units=pq.s)
    u2 = tracked_neuron_unit(event=evt2, channel="CH2")

    state.window_size = 50 * pq.ms
    state.segment = seg
    state.set_data(
        analog_signal=seg.analogsignals[0],
        event_signal=event_sig,
        spike_groups=[u0, u1, u2],
    )
    return state


def test_export_and_import_units_csv_roundtrip(tmp_path):
    """Exporting units to CSV and importing them back preserves spikes, channels, neighbors, and tracking settings."""
    state = _make_state_with_rich_units()
    csv_path = tmp_path / "units_export.csv"

    export_units_csv(str(csv_path), state.spike_groups, state.event_signal)
    assert csv_path.exists()
    assert csv_path.stat().st_size > 0

    imported = import_units_csv(str(csv_path))
    # Two non-empty units should be restored
    assert len(imported) == 2

    by_name = {sg.event.name: sg for sg in imported}
    assert "unit_0" in by_name
    assert "unit_1" in by_name

    u0 = by_name["unit_0"]
    assert len(u0.event) == 6
    assert u0.channel == "CH0"
    assert u0.neighbor_channels == ["CH1", "CH2"]
    assert u0.auto_track is True
    assert pytest.approx(u0.tracking_window_ms, abs=1e-3) == 4.5
    assert pytest.approx(u0.tracking_threshold_mv, abs=1e-3) == 0.75
    assert u0.tracking_max_skips == 3
    np.testing.assert_allclose(
        u0.event.rescale(pq.s).magnitude,
        state.spike_groups[0].event.rescale(pq.s).magnitude,
        atol=1e-4,
    )

    u1 = by_name["unit_1"]
    assert len(u1.event) == 3
    assert u1.channel == "CH1"
    assert u1.auto_track is False


def test_import_units_csv_malformed_and_empty_files(tmp_path):
    """Malformed or empty CSV files return [] gracefully without crashing."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert import_units_csv(str(empty_csv)) == []

    no_ts_csv = tmp_path / "no_ts.csv"
    no_ts_csv.write_text("SpikeID,Channel\nunit_0,CH0\n", encoding="utf-8")
    assert import_units_csv(str(no_ts_csv)) == []

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("SpikeID,Timestamp_ms,Channel\n", encoding="utf-8")
    assert import_units_csv(str(header_only)) == []


def test_export_units_npz_offline_and_post_live_session(tmp_path):
    """export_units_npz writes a valid readable .npz archive for both offline and stopped live sessions."""
    # 1. Offline state
    state = _make_state_with_rich_units()
    npz_offline = tmp_path / "offline_units.npz"
    export_units_npz(str(npz_offline), state)
    assert npz_offline.exists()

    with np.load(str(npz_offline), allow_pickle=True) as data:
        assert len(data.files) > 0

    # 2. Stopped live session
    live_state = ViewerState()
    live_state.start_live_session(
        sampling_rate=10000.0,
        window_size_ms=50.0,
        units=pq.uV,
        channel_name="CH0",
        aux_channels=["CH1"],
    )
    for i in range(6):
        wave = np.ones((2, 500), dtype=np.float32) * (i + 1)
        live_state.append_sweep(
            stim_timestamp=i * 0.1,
            sweep_waveform=wave,
            spike_latencies_s={0: 0.012},
        )
    live_state.stop_live_session()

    npz_live = tmp_path / "live_units.npz"
    export_units_npz(str(npz_live), live_state)
    assert npz_live.exists()
    with np.load(str(npz_live), allow_pickle=True) as data:
        assert len(data.files) > 0
