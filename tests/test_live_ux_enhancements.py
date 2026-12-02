"""Tests for the 6 live-mode UX enhancements:
1. Freeze-on-Inspect + global 'Jump to Live' banner
2. Live Candidate Triage Strip & keyboard shortcuts
3. Per-Unit Live Health & Drift Strip
4. Interactive draggable proposal threshold & blanking overlays on SingleTracePGView
5. Live Electrode & Stimulus Diagnostics
6. Protocol Phase Automation (layout, auto-scan, checkpoint)
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import neo
import numpy as np
import pytest
import quantities as pq
from PySide6.QtWidgets import QLineEdit

from spikespy.candidate_detection import ProposalDetectorItem
from spikespy.live_diagnostics import (
    compute_channel_diagnostics,
    compute_stim_watchdog,
    compute_units_live_health,
)
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.SpikeSpy import MdiView, ProtocolPhasesDialog
from spikespy.ViewerState import ViewerState


def _make_multich_state(channel_peaks, *, n_sweeps=16, n_samples=1000, fs_hz=10000.0):
    state = ViewerState()
    sweep_dt_s = float(n_samples) / float(fs_hz)
    times = np.arange(n_sweeps) * sweep_dt_s * pq.s
    event = neo.Event(times, name="stim", units=pq.s)
    seg = neo.Segment("live_ux_test")
    sigs = []
    rng = np.random.default_rng(17)
    for ch_name, peaks in channel_peaks.items():
        data = rng.normal(0.0, 0.02, size=(n_sweeps, n_samples)).astype(np.float32)
        for i, pk in enumerate(peaks):
            if pk is not None and i < n_sweeps:
                data[i, int(pk)] += 1.5
        sig = neo.AnalogSignal(
            data.flatten(), units=pq.mV, sampling_rate=fs_hz * pq.Hz, name=ch_name
        )
        seg.analogsignals.append(sig)
        sigs.append(sig)
    seg.events.append(event)
    state.segment = seg
    state.window_size = 50.0 * pq.ms
    state.set_data(analog_signal=sigs[0], event_signal=event, spike_groups=[])
    return state


# ---------------------------------------------------------------------------
# 1. Pure live diagnostics (unit health, channel quality, stim watchdog)
# ---------------------------------------------------------------------------


def test_compute_units_live_health_states():
    class _DummyEvent:
        def __init__(self, name):
            self.name = name

    class _DummyUnit:
        def __init__(self, name, channel, idx_arr, auto_track=True):
            self.event = _DummyEvent(name)
            self.channel = channel
            self.idx_arr = idx_arr
            self.auto_track = auto_track

    fs_hz = 10000.0
    n_sweeps = 16
    locked_u = _DummyUnit("u_locked", "CH0", [(150, 1)] * n_sweeps)
    # Drifting unit shifts by +25 samples (+2.5 ms) over last sweeps
    drift_arr = [(150, 1)] * 12 + [(175, 1)] * 4
    drift_u = _DummyUnit("u_drift", "CH0", drift_arr)
    # Lost unit missed last 4 sweeps
    lost_arr = [(150, 1)] * 12 + [None] * 4
    lost_u = _DummyUnit("u_lost", "CH1", lost_arr)
    # Idle unit (auto_track enabled, no spikes yet)
    idle_u = _DummyUnit("u_idle", "CH1", [None] * n_sweeps, auto_track=True)

    health = compute_units_live_health(
        [locked_u, drift_u, lost_u, idle_u], n_sweeps=n_sweeps, fs_hz=fs_hz
    )
    by_name = {h.name: h for h in health}
    assert by_name["u_locked"].status == "locked"
    assert by_name["u_drift"].status == "drifting"
    assert by_name["u_drift"].latency_drift_ms == pytest.approx(2.5, abs=0.1)
    assert by_name["u_lost"].status == "lost"
    assert by_name["u_lost"].consecutive_misses == 4
    assert by_name["u_idle"].status == "idle"


def test_compute_channel_diagnostics_normal_clipping_and_hum():
    fs_hz = 10000.0
    rng = np.random.default_rng(5)
    t = np.arange(1000) / fs_hz  # 100 ms

    normal = rng.normal(0.0, 0.02, size=1000)
    clipped = normal.copy()
    clipped[200:240] = 5.0  # flat-topped saturation rail
    hum = 0.01 * normal + 0.5 * np.sin(2.0 * np.pi * 50.0 * t)

    diags = compute_channel_diagnostics(
        {"CH0": normal, "CH1": clipped, "CH2": hum}, fs_hz=fs_hz
    )
    by_ch = {d.channel: d for d in diags}
    assert by_ch["CH0"].status == "ok"
    assert by_ch["CH1"].status == "clipping"
    assert by_ch["CH1"].clipping is True
    assert by_ch["CH2"].status == "hum"
    assert by_ch["CH2"].hum_ratio > 0.5


def test_compute_stim_watchdog_ok_double_trigger_and_stalled():
    ok = compute_stim_watchdog(np.arange(10) * 2.0, now_elapsed_s=19.0)
    assert ok.status == "ok"
    assert ok.stim_rate_hz == pytest.approx(0.5, abs=0.05)

    dbl = compute_stim_watchdog([0.0, 2.0, 4.0, 4.02])
    assert dbl.status == "double_trigger"
    assert "Double TTL" in dbl.label

    stalled = compute_stim_watchdog(np.arange(10) * 1.0, now_elapsed_s=25.0)
    assert stalled.status == "stalled"
    assert "stalled" in stalled.label.lower()


# ---------------------------------------------------------------------------
# 2. Freeze-on-Inspect + Global Jump-to-Live + Candidate Triage Strip & Shortcuts
# ---------------------------------------------------------------------------


def test_freeze_on_inspect_global_banner_and_candidate_triage_shortcuts(qtbot):
    state = _make_multich_state({"CH0": [150] * 16, "CH1": [280] * 16})
    state.update_candidate_config(
        scan_channels=["CH0", "CH1"], min_peak_snr=5.0, template_refine=False
    )
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)

    # Simulate live streaming session
    state.is_streaming = True
    state.set_follow_live(True)
    assert state.request_candidate_scan(synchronous=True, scope="offline")
    assert len(state.get_visible_candidates()) == 2
    assert not mdi.candidate_triage_bar.isHidden()

    # Cycle to first candidate -> freezes live auto-scroll and shows global paused banner
    cid1 = mdi.cycle_active_candidate(1)
    assert cid1 is not None
    assert state.active_candidate_id == cid1
    assert state.follow_live is False
    assert not mdi.global_live_paused_bar.isHidden()
    assert "Live paused" in mdi.lbl_global_live_paused.text()

    # Clicking "Jump to Live" resumes follow_live and hides paused banner
    mdi.btn_global_jump_live.click()
    assert state.follow_live is True
    assert mdi.global_live_paused_bar.isHidden()

    # Cycle to second candidate and discard via triage method -> auto-advances to remaining
    cid2 = mdi.cycle_active_candidate(1)
    assert cid2 is not None and cid2 != cid1
    assert mdi.discard_active_candidate() is True
    assert len(state.get_visible_candidates()) == 1
    assert state.active_candidate_id == cid1

    # Accept remaining candidate -> triage bar hides when 0 pending remain
    new_idx = mdi.accept_active_candidate()
    assert new_idx >= 1
    assert len(state.get_visible_candidates()) == 0
    assert mdi.candidate_triage_bar.isHidden()

    # Shortcut guard ignores triage callback when a QLineEdit has focus
    edit = QLineEdit(mdi)
    edit.show()
    edit.setFocus()
    called = []
    if edit.hasFocus():
        mdi._handle_triage_shortcut(lambda: called.append(True))
        assert called == []


# ---------------------------------------------------------------------------
# 3. Per-Unit Live Health Strip & Diagnostics Pills in MdiView
# ---------------------------------------------------------------------------


def test_unit_health_strip_and_diagnostics_pills_in_mdi(qtbot):
    state = _make_multich_state({"CH0": [150] * 16, "CH1": [280] * 16})
    state.addUnitGroup()
    u1 = state.spike_groups[-1]
    u1.event.name = "fibre_A"
    u1.channel = "CH1"
    u1.auto_track = True
    u1.idx_arr = [(280, 1)] * 12 + [None] * 4  # Lost (4 misses)

    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)

    state.is_streaming = True
    mdi._update_live_cockpit_bar()

    assert not mdi.unit_health_bar.isHidden()
    assert len(mdi._unit_health_buttons) >= 1
    lost_btns = [b for b in mdi._unit_health_buttons if "fibre_A" in b.text()]
    assert len(lost_btns) == 1
    assert "Lost" in lost_btns[0].text()

    # Clicking the health pill jumps to fibre_A and switches to CH1
    lost_btns[0].click()
    assert state.analog_signal.name == "CH1"
    assert state.cur_spike_group == len(state.spike_groups) - 1

    # Stim watchdog and electrode diagnostics pills are visible during streaming
    assert not mdi.lbl_stim_watchdog.isHidden()
    assert "10.00 Hz" in mdi.lbl_stim_watchdog.text()
    assert not mdi.lbl_electrode_diag.isHidden()
    assert "CH0" in mdi.lbl_electrode_diag.text() or "CH1" in mdi.lbl_electrode_diag.text()


# ---------------------------------------------------------------------------
# 4. Draggable Proposal Threshold & Blanking Overlays on SingleTracePGView
# ---------------------------------------------------------------------------


def test_single_trace_draggable_proposal_overlays_sync_with_config(qtbot):
    state = _make_multich_state({"CH0": [150] * 10})
    state.update_candidate_config(
        blank_ms=1.5,
        proposal_items=[
            ProposalDetectorItem(
                algorithm="peak_crossing",
                channels=["CH0"],
                threshold=0.4,
                threshold_unit="mV",
                polarity="both",
            )
        ],
    )
    view = SingleTracePGView(state=state)
    qtbot.addWidget(view)
    view.update_figure(force=True)

    assert view.proposal_blank_region.isVisible()
    assert view.proposal_thresh_pos_line.isVisible()
    assert view.proposal_thresh_neg_line.isVisible()

    # Simulate dragging blanking region to 3.25 ms
    view.proposal_blank_region.setRegion((0.0, 0.00325))
    view._on_proposal_blank_region_dragged()
    assert state.candidate_config.blank_ms == pytest.approx(3.25, abs=0.05)

    # Simulate dragging positive threshold line to med + 0.75 mV
    med = view._proposal_overlay_context[2]
    view.proposal_thresh_pos_line.setValue(med + 0.75)
    view._on_proposal_thresh_line_dragged(is_positive=True)
    assert state.candidate_config.proposal_items[0].threshold == pytest.approx(0.75, abs=0.02)

    # Unchecking "Proposal overlays" hides all 3 items
    view.show_proposal_overlays_check.setChecked(False)
    view.update_figure(force=True)
    assert not view.proposal_blank_region.isVisible()
    assert not view.proposal_thresh_pos_line.isVisible()
    assert not view.proposal_thresh_neg_line.isVisible()


# ---------------------------------------------------------------------------
# 5. Protocol Phase Automation
# ---------------------------------------------------------------------------


def test_protocol_phase_automation_dialog_and_execution(qtbot):
    state = _make_multich_state({"CH0": [150] * 10})
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)

    # Test ProtocolPhasesDialog automation controls
    dlg = ProtocolPhasesDialog(
        phases=["Search", "2 Hz Stim"],
        defaults=["Search", "2 Hz Stim"],
        phase_actions={},
        available_layouts=["SearchLayout", "TrackLayout"],
        parent=mdi,
    )
    qtbot.addWidget(dlg)
    dlg.list_phases.setCurrentRow(0)
    dlg.combo_phase_layout.setCurrentIndex(dlg.combo_phase_layout.findData("SearchLayout"))
    dlg.combo_phase_auto_scan.setCurrentIndex(dlg.combo_phase_auto_scan.findData("on"))
    dlg.chk_phase_checkpoint.setChecked(True)
    actions = dlg.get_phase_actions()
    assert actions["Search"] == {
        "layout": "SearchLayout",
        "auto_scan": "on",
        "checkpoint": True,
    }

    # Wire actions onto MdiView and trigger phase marker
    mdi.set_protocol_phase_actions(actions, persist=False)
    loaded_layouts = []
    checkpoints = []
    mdi.load_perspective = lambda name: (loaded_layouts.append(name) or True)
    state.save_live_checkpoint = lambda: checkpoints.append(True)

    state.set_auto_scan_live(False)
    marker = mdi.add_quick_protocol_marker("Search")
    assert marker is not None
    assert loaded_layouts == ["SearchLayout"]
    assert state.auto_scan_live is True
    assert checkpoints == [True]
