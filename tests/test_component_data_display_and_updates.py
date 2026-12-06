"""Tests verifying that each SpikeSpy view component displays data when needed
and updates accurately as ViewerState changes (offline load, stim navigation,
channel switches, unit CRUD, and hidden-to-visible catch-up).
"""

from __future__ import annotations

import os
import numpy as np
import pytest
import quantities as pq
import neo
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from spikespy.ActiveUnitInfoView import ActiveUnitInfoView
from spikespy.ChannelPurposeView import ChannelPurposeWidget
from spikespy.MultiTraceFixedPGView import MultiTraceFixedPGView
from spikespy.MultiTracePGView import MultiTracePGView
from spikespy.NeoSettingsView import NeoSettingsView
from spikespy.SharedChannelPanel import SharedChannelPanel
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.SpikeGroupTable import SpikeGroupTableView
from spikespy.UnitFootprintPGView import UnitFootprintPGView
from spikespy.UnitPGView import UnitPGView
from spikespy.ViewerState import ViewerState, tracked_neuron_unit
from spikespy.legacy_mpl import EventView, MultiTraceView, SingleTraceView


def _make_distinct_multichannel_data(n_sweeps: int = 8, n_samples: int = 500):
    """Build a Segment with distinct per-sweep and per-channel waveforms so tests
    can verify that views actually render the right sweep and right channel.
    """
    sr = 10000.0 * pq.Hz
    stim_times = np.arange(n_sweeps) * 0.05 * pq.s
    event_sig = neo.Event(stim_times, name="stim", units=pq.s)
    seg = neo.Segment("DataDisplaySeg")
    seg.events.append(event_sig)

    # CH0 has amplitude scaling with sweep index (positive), CH1 has negative baseline + higher freq
    ch_signals = []
    for ch_idx in range(3):
        sweeps = np.zeros((n_sweeps, n_samples), dtype=np.float32)
        for s in range(n_sweeps):
            base_amp = float(s + 1) * 10.0 * (ch_idx + 1)
            sign = 1.0 if ch_idx % 2 == 0 else -1.0
            sweeps[s, :] = sign * base_amp * 0.1
            # Put a sharp deterministic spike peak at sample 120 (unit 0) and 250 (unit 1)
            sweeps[s, 118:123] = sign * base_amp * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
            sweeps[s, 248:253] = -sign * base_amp * 0.8 * np.array([0.3, 0.7, 1.0, 0.7, 0.3], dtype=np.float32)
        sig = neo.AnalogSignal(
            sweeps.flatten(),
            units=pq.uV,
            sampling_rate=sr,
            name=f"CH{ch_idx}",
        )
        seg.analogsignals.append(sig)
        ch_signals.append(sig)

    u0_times = np.array([float(stim_times[i].magnitude) + 0.012 for i in range(n_sweeps)]) * pq.s
    evt0 = neo.Event(u0_times, name="unit_alpha", units=pq.s)
    evt0.annotations["channel"] = "CH0"
    evt0.annotations["neighbor_channels"] = ["CH1", "CH2"]
    u0 = tracked_neuron_unit(event=evt0, channel="CH0", neighbor_channels=["CH1", "CH2"])

    u1_times = np.array([float(stim_times[i].magnitude) + 0.025 for i in range(n_sweeps // 2)]) * pq.s
    evt1 = neo.Event(u1_times, name="unit_beta", units=pq.s)
    evt1.annotations["channel"] = "CH1"
    evt1.annotations["neighbor_channels"] = ["CH0"]
    u1 = tracked_neuron_unit(event=evt1, channel="CH1", neighbor_channels=["CH0"])

    return seg, ch_signals, event_sig, [u0, u1]


def _load_data_into_state(state: ViewerState, n_sweeps: int = 8):
    seg, ch_signals, event_sig, units = _make_distinct_multichannel_data(n_sweeps=n_sweeps)
    state.window_size = 50 * pq.ms
    state.segment = seg
    state.set_data(
        analog_signal=ch_signals[0],
        event_signal=event_sig,
        spike_groups=units,
    )
    return seg, ch_signals, event_sig, units


def _wait_for_condition(qtbot, predicate, timeout: int = 4000):
    qtbot.waitUntil(predicate, timeout=timeout)


def test_single_trace_pg_empty_to_loaded_and_updates(qtbot):
    """SingleTracePGView starts empty, renders on data load, and updates on stim & channel changes."""
    app = QApplication.instance()
    state = ViewerState()
    view = SingleTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    # Empty state: no trace points
    x_empty, y_empty = view.trace_curve.getData()
    assert x_empty is None or len(x_empty) == 0

    # Load data -> trace must render for sweep 0 on CH0
    _load_data_into_state(state, n_sweeps=8)
    _wait_for_condition(
        qtbot,
        lambda: view.trace_curve.getData()[1] is not None and len(view.trace_curve.getData()[1]) > 0,
    )
    _, y_s0_ch0 = view.trace_curve.getData()
    peak_s0_ch0 = float(np.max(y_s0_ch0))
    assert peak_s0_ch0 > 5.0  # sweep 0 CH0 peak is +10 uV

    # Change stimno to sweep 5 -> amplitude must increase (sweep 5 CH0 peak is +60 uV)
    state.setStimNo(5)
    _wait_for_condition(
        qtbot,
        lambda: view.trace_curve.getData()[1] is not None
        and float(np.max(view.trace_curve.getData()[1])) > peak_s0_ch0 * 3.0,
    )

    # Switch active channel to CH1 (negative polarity) -> trace polarity must flip
    state.set_active_channel("CH1")
    _wait_for_condition(
        qtbot,
        lambda: view.trace_curve.getData()[1] is not None
        and float(np.min(view.trace_curve.getData()[1])) < -50.0,
    )


def test_multitrace_pg_empty_to_loaded_and_updates(qtbot):
    """MultiTracePGView renders waterfall image on data load and updates on sweep/channel changes."""
    app = QApplication.instance()
    state = ViewerState()
    view = MultiTracePGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    # Empty state: no image rendered yet
    assert view.img_item.image is None or view.img_item.image.size == 0

    # Load 8 sweeps -> image must populate
    _load_data_into_state(state, n_sweeps=8)
    _wait_for_condition(
        qtbot,
        lambda: view.img_item.image is not None and view.img_item.image.size > 0,
    )
    img_ch0 = np.array(view.img_item.image, copy=True)
    assert img_ch0.ndim == 2
    assert img_ch0.shape[0] > 0 and img_ch0.shape[1] > 0

    # Updating stimno must move the current-stimulus indicator line
    state.setStimNo(4)
    app.processEvents()
    if hasattr(view, "curstim_line") and view.curstim_line is not None:
        assert int(round(view.curstim_line.value())) == 4

    # Switching channel must update the displayed image content
    state.set_active_channel("CH1")
    _wait_for_condition(
        qtbot,
        lambda: view.img_item.image is not None
        and not np.allclose(view.img_item.image, img_ch0),
    )


def test_multitrace_fixed_pg_empty_to_loaded_and_updates(qtbot):
    """MultiTraceFixedPGView renders stacked sweep curves on load and updates on stim/channel change."""
    app = QApplication.instance()
    state = ViewerState()
    view = MultiTraceFixedPGView(state=state)
    qtbot.addWidget(view)
    view.show()
    app.processEvents()

    x0, y0 = view.lines_curve.getData()
    assert x0 is None or len(x0) == 0

    _load_data_into_state(state, n_sweeps=8)
    _wait_for_condition(
        qtbot,
        lambda: view.lines_curve.getData()[1] is not None and len(view.lines_curve.getData()[1]) > 0,
    )
    _, y_ch0 = view.lines_curve.getData()
    y_ch0 = np.array(y_ch0, copy=True)

    # Active sweep highlight updates on stimno change
    state.setStimNo(3)
    app.processEvents()
    _, active_y = view.active_curve.getData()
    assert active_y is not None and len(active_y) > 0

    # Switching channel updates displayed curves
    state.set_active_channel("CH1")
    _wait_for_condition(
        qtbot,
        lambda: view.lines_curve.getData()[1] is not None
        and not np.allclose(
            np.nan_to_num(view.lines_curve.getData()[1]),
            np.nan_to_num(y_ch0),
        ),
    )


def test_unit_pg_and_footprint_pg_empty_to_loaded_and_unit_switch(qtbot):
    """UnitPGView and UnitFootprintPGView render unit waveforms on load and update when switching units."""
    app = QApplication.instance()
    state = ViewerState()
    unit_view = UnitPGView(state=state)
    fp_view = UnitFootprintPGView(state=state)
    qtbot.addWidget(unit_view)
    qtbot.addWidget(fp_view)
    unit_view.show()
    fp_view.show()
    app.processEvents()

    # Empty state
    ux0, _ = unit_view.mean_curve.getData()
    assert ux0 is None or len(ux0) == 0

    # Load data with 2 units
    _load_data_into_state(state, n_sweeps=8)
    _wait_for_condition(
        qtbot,
        lambda: unit_view.mean_curve.getData()[1] is not None
        and len(unit_view.mean_curve.getData()[1]) > 0,
    )
    _wait_for_condition(
        qtbot,
        lambda: fp_view.img_item is not None
        and fp_view.img_item.image is not None
        and fp_view.img_item.image.size > 0,
    )

    mean_u0 = np.array(unit_view.mean_curve.getData()[1], copy=True)
    fp_u0 = np.array(fp_view.img_item.image, copy=True)

    # Switch active unit to unit 1 (different channel & opposite spike polarity)
    state.setUnitGroup(1)
    _wait_for_condition(
        qtbot,
        lambda: unit_view.mean_curve.getData()[1] is not None
        and not np.allclose(unit_view.mean_curve.getData()[1], mean_u0),
    )
    _wait_for_condition(
        qtbot,
        lambda: fp_view.img_item is not None
        and fp_view.img_item.image is not None
        and (
            fp_view.img_item.image.shape != fp_u0.shape
            or not np.allclose(fp_view.img_item.image, fp_u0)
        ),
    )


def test_spike_group_table_and_active_unit_info_crud_updates(qtbot):
    """SpikeGroupTableView and ActiveUnitInfoView stay synced across load, add, edit, switch, and delete."""
    app = QApplication.instance()
    state = ViewerState()
    table_view = SpikeGroupTableView(state=state)
    info_view = ActiveUnitInfoView(state=state)
    qtbot.addWidget(table_view)
    qtbot.addWidget(info_view)
    table_view.show()
    info_view.show()
    app.processEvents()

    # Empty state
    assert table_view.spike_tablemodel.rowCount() == 0
    assert "No Unit" in info_view.lbl_unit_title.text()

    # Load 2 units
    _load_data_into_state(state, n_sweeps=8)
    app.processEvents()
    assert table_view.spike_tablemodel.rowCount() == 2
    assert "unit_alpha" in info_view.lbl_unit_title.text()
    assert "N=8" in info_view.lbl_metrics.text()

    # Switch active unit to unit 1
    state.setUnitGroup(1)
    app.processEvents()
    assert "unit_beta" in info_view.lbl_unit_title.text()
    assert "N=4" in info_view.lbl_metrics.text()

    # Add a spike to unit 1 on sweep 5 -> spike count updates from 4 to 5
    state.setUnit(250, stimno=5, unit_idx=1)
    app.processEvents()
    _wait_for_condition(qtbot, lambda: "N=5" in info_view.lbl_metrics.text())

    # Add a 3rd unit -> table row count increases to 3
    state.addUnitGroup()
    app.processEvents()
    assert table_view.spike_tablemodel.rowCount() == 3

    # Delete all units -> table becomes empty and ActiveUnitInfoView reverts to No Unit
    while len(state.spike_groups) > 0:
        state.removeUnitGroup(state.spike_groups[0])
    app.processEvents()
    assert table_view.spike_tablemodel.rowCount() == 0
    assert "No Unit" in info_view.lbl_unit_title.text()


def test_metadata_and_control_views_update_on_load_and_changes(qtbot):
    """NeoSettingsView, EventView, SharedChannelPanel, and ChannelPurposeWidget update on state changes."""
    app = QApplication.instance()
    state = ViewerState()

    neo_settings = NeoSettingsView(state=state)
    event_view = EventView(state=state)
    shared_panel = SharedChannelPanel(state=state)
    purpose_view = ChannelPurposeWidget(state=state)
    for w in (neo_settings, event_view, shared_panel, purpose_view):
        qtbot.addWidget(w)
        w.show()
    app.processEvents()

    # Initially empty
    assert neo_settings.analogSignalCombo.count() == 0
    assert neo_settings.eventSignalCombo.count() == 0

    # Load 3 channels + stim event + 2 units
    _load_data_into_state(state, n_sweeps=8)
    app.processEvents()

    # NeoSettingsView populated with 3 analog signals and 1 event
    assert neo_settings.analogSignalCombo.count() == 3
    assert neo_settings.eventSignalCombo.count() >= 1
    assert neo_settings.analogSignalCombo.currentText() == "CH0"

    # Switching channel updates NeoSettingsView combo
    state.set_active_channel("CH2")
    app.processEvents()
    assert neo_settings.analogSignalCombo.currentText() == "CH2"

    # EventView populated with stim timestamps
    _wait_for_condition(qtbot, lambda: event_view.model.rowCount(None) == 8)

    # SharedChannelPanel unit combo reflects both units
    assert shared_panel.combo_unit.count() >= 2

    # ChannelPurposeWidget displays configured channel roles and updates when roles change
    assert purpose_view.table.rowCount() == len(state.get_channel_roles())
    new_roles = [
        {"channel_idx": 0, "purpose": "microneurography", "name": "CH0"},
        {"channel_idx": 1, "purpose": "microneurography", "name": "CH1"},
        {"channel_idx": 2, "purpose": "ttl_sync", "name": "CH2"},
    ]
    state.set_channel_roles(new_roles)
    _wait_for_condition(qtbot, lambda: purpose_view.table.rowCount() == 3)


def test_legacy_mpl_views_empty_to_loaded_and_updates(qtbot):
    """Legacy Matplotlib MultiTraceView and SingleTraceView render data on load and update on stim change."""
    app = QApplication.instance()
    state = ViewerState()
    mt_mpl = MultiTraceView(state=state)
    st_mpl = SingleTraceView(state=state)
    qtbot.addWidget(mt_mpl)
    qtbot.addWidget(st_mpl)
    mt_mpl.show()
    st_mpl.show()
    app.processEvents()

    _load_data_into_state(state, n_sweeps=8)
    app.processEvents()

    # SingleTraceView should have plotted trace lines with data
    st_lines = st_mpl.ax.get_lines()
    assert len(st_lines) > 0
    assert any(len(line.get_ydata()) > 0 for line in st_lines)

    # MultiTraceView should have rendered an image or lines on its axes
    has_mpl_content = len(mt_mpl.ax.images) > 0 or len(mt_mpl.ax.get_lines()) > 0
    assert has_mpl_content

    # Changing stimno updates without error
    state.setStimNo(4)
    app.processEvents()


def test_hidden_views_catch_up_when_shown_again(qtbot):
    """Views that cull updates while hidden must catch up to the latest data as soon as they become visible."""
    app = QApplication.instance()
    state = ViewerState()
    _load_data_into_state(state, n_sweeps=6)

    mt_view = MultiTracePGView(state=state)
    st_view = SingleTracePGView(state=state)
    qtbot.addWidget(mt_view)
    qtbot.addWidget(st_view)
    mt_view.show()
    st_view.show()
    _wait_for_condition(
        qtbot,
        lambda: mt_view.img_item.image is not None
        and st_view.trace_curve.getData()[1] is not None
        and len(st_view.trace_curve.getData()[1]) > 0,
    )

    # Hide both views
    mt_view.hide()
    st_view.hide()
    app.processEvents()

    # Change stimno and channel while hidden
    state.setStimNo(5)
    state.set_active_channel("CH1")
    app.processEvents()

    # Show views again -> they must catch up and render CH1 sweep 5 (negative polarity < -50 uV)
    mt_view.show()
    st_view.show()
    app.processEvents()

    _wait_for_condition(
        qtbot,
        lambda: st_view.trace_curve.getData()[1] is not None
        and float(np.min(st_view.trace_curve.getData()[1])) < -50.0,
    )
    if hasattr(mt_view, "curstim_line") and mt_view.curstim_line is not None:
        _wait_for_condition(qtbot, lambda: int(round(mt_view.curstim_line.value())) == 5)
