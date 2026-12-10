"""Tests for Offline Mode vs Live Mode switching across ViewerState, MdiView, and panels."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import neo
import numpy as np
import quantities as pq
from PySide6.QtWidgets import QApplication

from spikespy.ActiveUnitInfoView import ActiveUnitInfoView
from spikespy.ChannelGroupBar import ChannelGroupBar
from spikespy.ChannelGroupContainer import ChannelGroupContainerView
from spikespy.ChannelPurposeView import ChannelPurposeWidget
from spikespy.MultiTracePGView import MultiTracePGView
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.SpikeProposalConfigView import SpikeProposalConfigView
from spikespy.SpikeSpy import MdiView
from spikespy.TrackingView import TrackingView
from spikespy.ViewerState import ViewerState, tracked_neuron_unit
from spikespy.ViewSettingsPanel import ViewSettingsPanel


def _make_state(n_sweeps: int = 8, n_samples: int = 500, fs_hz: float = 10000.0) -> ViewerState:
    state = ViewerState()
    dt_s = n_samples / fs_hz
    times = np.arange(n_sweeps) * dt_s * pq.s
    ev = neo.Event(times, name="stim", units=pq.s)
    rng = np.random.default_rng(42)
    data = rng.normal(0.0, 0.02, size=(n_sweeps, n_samples)).astype(np.float32)
    for i in range(n_sweeps):
        data[i, 120] += 1.2
    sig = neo.AnalogSignal(
        data.flatten(), units=pq.mV, sampling_rate=fs_hz * pq.Hz, name="CH0"
    )
    u_ev = neo.Event(times + 0.012 * pq.s, name="unit_0", units=pq.s)
    sg = tracked_neuron_unit(event=u_ev, channel="CH0")
    seg = neo.Segment("offline_mode_test")
    seg.analogsignals.append(sig)
    seg.events.extend([ev, u_ev])
    state.segment = seg
    state.window_size = 50.0 * pq.ms
    state.set_data(analog_signal=sig, event_signal=ev, spike_groups=[sg])
    return state


def test_offline_mode_mdi_toolbar_shortcuts_and_persistence(qtbot):
    state = _make_state()
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)
    orig_saved = mdi.settings_file.value("offline_mode", None)

    try:
        # Simulate live session with telemetry and diagnostics
        state.start_live_session(sampling_rate=10000.0, window_size_ms=50.0, channel_name="CH0")
        wave = np.ones(500, dtype=np.float32)
        for i in range(4):
            state.append_sweep(stim_timestamp=i * 0.2, sweep_waveform=wave)
        state.update_live_telemetry(
            {"stream_health": "receiving_sweeps", "last_stim_freq_hz": 5.0}
        )
        mdi._update_live_cockpit_bar()
        QApplication.processEvents()

        assert state.is_offline_mode() is False
        assert mdi.btn_offline_mode.isChecked() is False
        assert mdi.act_offline_mode.isChecked() is False
        assert mdi._act_cockpit_stream.isVisible() is True
        assert mdi._act_live_status_pill.isVisible() is True
        assert mdi._act_follow_live_pill.isVisible() is True
        assert mdi._act_live_telemetry.isVisible() is True

        # Switch to Offline Mode via toolbar button
        mdi.btn_offline_mode.click()
        QApplication.processEvents()

        assert state.is_offline_mode() is True
        assert state.is_streaming is False
        assert mdi.btn_offline_mode.isChecked() is True
        assert mdi.act_offline_mode.isChecked() is True
        assert "Offline" in mdi.btn_offline_mode.text()

        # All live cockpit controls, diagnostics, and paused/health strips hidden
        for attr in (
            "_act_cockpit_stream",
            "_act_cockpit_oe_record",
            "_act_live_status_pill",
            "_act_live_telemetry",
            "_act_stim_watchdog",
            "_act_electrode_diag",
            "_act_follow_live_pill",
        ):
            assert getattr(mdi, attr).isVisible() is False, f"{attr} should be hidden in offline mode"
        assert mdi.global_live_paused_bar.isHidden() is True
        assert mdi.unit_health_bar.isHidden() is True

        # Manual sweep navigation does NOT trigger pause/viewing history
        state.follow_live = True
        state.setStimNo(1, user_set=True)
        assert state.stimno == 1
        assert state.follow_live is True

        # Live-only shortcuts behave cleanly in offline mode
        assert mdi._toggle_follow_live() is False
        mdi._on_space_pressed()
        assert state.follow_live is True
        mdi._on_backspace_pressed()
        assert "Pause Follow Live" not in mdi.statusBar().currentMessage()

        # Switch back to Live Mode -> live toolbar controls reappear
        mdi.set_offline_mode(False)
        QApplication.processEvents()
        assert state.is_offline_mode() is False
        assert mdi.btn_offline_mode.isChecked() is False
        assert mdi.act_offline_mode.isChecked() is False
        assert mdi._act_cockpit_stream.isVisible() is True
        assert mdi._act_live_status_pill.isVisible() is True
        assert mdi._act_follow_live_pill.isVisible() is True
        assert mdi._act_live_telemetry.isVisible() is True

        # Starting a live session automatically exits Offline Mode
        mdi.set_offline_mode(True)
        assert state.is_offline_mode() is True
        state.start_live_session(sampling_rate=10000.0, window_size_ms=50.0, channel_name="CH0")
        assert state.is_offline_mode() is False
    finally:
        if orig_saved is None:
            mdi.settings_file.remove("offline_mode")
        else:
            mdi.settings_file.setValue("offline_mode", orig_saved)
        mdi.settings_file.sync()


def test_offline_mode_hides_viewing_history_banners_on_pg_views(qtbot):
    state = _make_state()
    st_view = SingleTracePGView(state=state)
    mt_view = MultiTracePGView(state=state)
    qtbot.addWidget(st_view)
    qtbot.addWidget(mt_view)
    st_view.show()
    mt_view.show()
    QApplication.processEvents()

    # In live mode, manual navigation pauses follow_live and shows Viewing History banners
    state.setStimNo(2, user_set=True)
    QApplication.processEvents()
    assert state.follow_live is False
    assert st_view.live_paused_banner.isVisible() is True
    assert mt_view.live_paused_banner.isVisible() is True

    # Switching to Offline Mode immediately hides Viewing History banners
    state.set_offline_mode(True)
    QApplication.processEvents()
    assert st_view.live_paused_banner.isVisible() is False
    assert mt_view.live_paused_banner.isVisible() is False

    # Further navigation in Offline Mode never re-shows Viewing History banners
    state.setStimNo(4, user_set=True)
    QApplication.processEvents()
    assert st_view.live_paused_banner.isVisible() is False
    assert mt_view.live_paused_banner.isVisible() is False


def test_offline_mode_hides_live_controls_across_panels(qtbot):
    state = _make_state()

    bar = ChannelGroupBar(state=state)
    container = ChannelGroupContainerView(state=state)
    settings_panel = ViewSettingsPanel(state=state)
    unit_info = ActiveUnitInfoView(state=state)
    tracking = TrackingView(state=state)
    proposals = SpikeProposalConfigView(state=state)
    purposes = ChannelPurposeWidget(state=state)

    for w in (bar, container, settings_panel, unit_info, tracking, proposals, purposes):
        qtbot.addWidget(w)

    # Put settings panel on stream page to verify auto-fallback in offline mode
    settings_panel.set_page("stream")
    assert settings_panel._current_page == "stream"

    # Enable Offline Mode
    state.set_offline_mode(True)
    QApplication.processEvents()

    # ChannelGroupBar
    assert bar.act_follow_events.isVisible() is False
    assert bar.chk_follow_events.isHidden() is True
    bar_modes = [bar.combo_channel.itemData(i) for i in range(bar.combo_channel.count())]
    assert (bar.MODE_FOLLOW_LIVE, None) not in bar_modes

    # ChannelGroupContainerView
    assert container._act_follow_live.isVisible() is False
    assert container._act_follow_events.isVisible() is False
    assert container.chk_follow_live.isHidden() is True
    assert container.chk_follow_events.isHidden() is True
    # Container local navigation does not pause follow_live in offline mode
    container.view_state.setStimNo(3, user_set=True)
    assert container.view_state.follow_live is True

    # ViewSettingsPanel: live-only sub-groups hide in offline mode while unified Recording & Sweep Settings stay accessible
    assert settings_panel.chk_follow_events.isHidden() is True
    assert settings_panel.btn_page_stream.isHidden() is False
    assert "Recording" in settings_panel.btn_page_stream.text()
    assert settings_panel.grp_recording_dataset.isHidden() is False
    assert settings_panel.grp_stream_status.isHidden() is True
    assert settings_panel.grp_stream_acq.isHidden() is True
    assert settings_panel.grp_stream_trig.isHidden() is True
    assert settings_panel.grp_stream_perf.isHidden() is True
    assert settings_panel.grp_stream_conn.isHidden() is True

    # ActiveUnitInfoView, TrackingView, SpikeProposalConfigView, ChannelPurposeWidget
    assert unit_info.chk_auto_track.isHidden() is True
    assert tracking.qcb_auto_track.isHidden() is True
    assert proposals.chk_auto_scan.isHidden() is True
    assert proposals.grp_live_cadence.isHidden() is True
    assert purposes.chk_auto_apply_live.isHidden() is True

    # Switching back to Live Mode restores all controls
    state.set_offline_mode(False)
    QApplication.processEvents()

    assert bar.act_follow_events.isVisible() is True
    assert container._act_follow_live.isVisible() is True
    assert container._act_follow_events.isVisible() is True
    assert settings_panel.chk_follow_events.isHidden() is False
    assert settings_panel.btn_page_stream.isHidden() is False
    assert "Stream" in settings_panel.btn_page_stream.text()
    assert settings_panel.grp_recording_dataset.isHidden() is False
    assert settings_panel.grp_stream_status.isHidden() is False
    assert settings_panel.grp_stream_acq.isHidden() is False
    assert settings_panel.grp_stream_trig.isHidden() is False
    assert settings_panel.grp_stream_perf.isHidden() is False
    assert settings_panel.grp_stream_conn.isHidden() is False
    assert unit_info.chk_auto_track.isHidden() is False
    assert tracking.qcb_auto_track.isHidden() is False
    assert proposals.chk_auto_scan.isHidden() is False
    assert proposals.grp_live_cadence.isHidden() is False
    assert purposes.chk_auto_apply_live.isHidden() is False
