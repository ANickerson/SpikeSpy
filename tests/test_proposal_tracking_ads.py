"""Tests for tracing-based proposal detection (Activity-Dependent Slowing / ADS)
and the simplified progressive-disclosure SpikeProposalConfigView UI.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import neo
import numpy as np
import pytest
import quantities as pq

from spikespy.candidate_detection import (
    CandidateScanConfig,
    ProposalDetectorItem,
    detect_candidates,
    generate_template_shape,
)
from spikespy.SpikeProposalConfigView import PROPOSAL_PRESETS, SpikeProposalConfigView
from spikespy.unit_tracking import trace_bidirectional
from spikespy.ViewerState import ViewerState


def _make_ads_erp(
    *,
    fs_hz: float = 10000.0,
    n_samples: int = 800,
    drop_sweeps=(),
    weak_sweeps=(),
    shape_name: str = "biphasic_neg_pos",
):
    """Build a 40-sweep synthetic C-fiber ERP exhibiting Activity-Dependent Slowing.

    Sweeps  0..9 : 0.25 Hz baseline at 30.0 ms (sample 300)
    Sweeps 10..29: 2 Hz train slowing +0.6 ms/sweep (30.6 ms -> 42.0 ms, +12 ms drift)
    Sweeps 30..39: 0.25 Hz recovery -0.4 ms/sweep (41.6 ms -> 38.0 ms)
    """
    n_sweeps = 40
    rng = np.random.default_rng(123)
    erp = rng.normal(0.0, 0.015, size=(n_sweeps, n_samples)).astype(np.float64)
    shape_wf = generate_template_shape(shape_name, fs_hz, width_ms=2.0)
    half = shape_wf.size // 2

    expected_samples = {}
    for i in range(n_sweeps):
        if i < 10:
            lat_ms = 30.0
        elif i < 30:
            lat_ms = 30.0 + (i - 9) * 0.6
        else:
            lat_ms = 42.0 - (i - 29) * 0.4
        samp = int(round(lat_ms * fs_hz / 1000.0))
        expected_samples[i] = samp
        if i in drop_sweeps:
            continue
        amp = 0.10 if i in weak_sweeps else 2.2
        s0 = max(0, samp - half)
        s1 = min(n_samples, samp + half + 1)
        w0 = s0 - (samp - half)
        w1 = w0 + (s1 - s0)
        erp[i, s0:s1] += amp * shape_wf[w0:w1]

    return erp, expected_samples


def test_trace_bidirectional_follows_ads_drift_and_skips():
    fs_hz = 10000.0
    erp, expected = _make_ads_erp(fs_hz=fs_hz, drop_sweeps=(15, 25))
    # Seed in the middle of the slowing train (sweep 20)
    traced = trace_bidirectional(
        erp,
        fs_hz,
        seed_stim=20,
        seed_sample=expected[20],
        algorithm="zscore",
        params={"z_thresh": 4.0, "polarity": "both", "window_ms": 4.0},
        max_skip=2,
        min_sample=10,
    )
    # Should recover all 38 present sweeps (all 40 minus the 2 dropped sweeps)
    assert len(traced) == 38
    assert 15 not in traced
    assert 25 not in traced
    for stim, samp in traced.items():
        assert abs(samp - expected[stim]) <= 2


def test_detect_candidates_tracks_activity_dependent_slowing_and_recovery():
    fs_hz = 10000.0
    erp, expected = _make_ads_erp(fs_hz=fs_hz, drop_sweeps=(18,))

    # Static fixed-latency bands miss most of the 12 ms ADS drift
    static_cfg = CandidateScanConfig(
        use_tracking=False,
        template_refine=False,
        min_peak_snr=4.0,
        tolerance_ms=1.0,
        min_hits=3,
    )
    static_props = detect_candidates({"CH0": erp}, fs_hz, 0, 39, config=static_cfg)
    max_static_hits = max((p.hits for p in static_props), default=0)
    assert max_static_hits < 20

    # Tracking-enabled proposals follow the entire ADS + recovery trajectory in ONE proposal
    track_cfg = CandidateScanConfig(
        use_tracking=True,
        tracking_window_ms=4.0,
        tracking_max_skips=2,
        template_refine=False,
        min_peak_snr=4.0,
        min_hits=3,
    )
    props = detect_candidates({"CH0": erp}, fs_hz, 0, 39, config=track_cfg)
    assert len(props) == 1
    p = props[0]
    assert p.hits == 39  # all 40 sweeps except dropped sweep 18
    assert p.first_seen_stim == 0
    assert p.last_seen_stim == 39
    # Drift-aware jitter remains small despite 12 ms total ADS drift
    assert p.evidence.jitter_ms < 0.5
    assert "tracked drift" in p.reason
    for stim, samp in p.samples_by_sweep.items():
        assert abs(samp - expected[stim]) <= 2


def test_ads_template_refinement_follows_drifting_trajectory():
    fs_hz = 10000.0
    # Sweeps 16 and 24 are weak (below 5.0 sigma peak threshold) right in the middle of ADS
    erp, expected = _make_ads_erp(fs_hz=fs_hz, weak_sweeps=(16, 24))

    cfg_no_ref = CandidateScanConfig(
        use_tracking=True,
        tracking_window_ms=4.0,
        tracking_max_skips=2,
        template_refine=False,
        min_peak_snr=5.0,
    )
    props_no_ref = detect_candidates({"CH0": erp}, fs_hz, 0, 39, config=cfg_no_ref)
    assert len(props_no_ref) == 1
    assert props_no_ref[0].hits == 38

    cfg_ref = CandidateScanConfig(
        use_tracking=True,
        tracking_window_ms=4.0,
        tracking_max_skips=2,
        template_refine=True,
        template_corr_threshold=0.35,
        min_peak_snr=5.0,
    )
    props_ref = detect_candidates({"CH0": erp}, fs_hz, 0, 39, config=cfg_ref)
    assert len(props_ref) == 1
    assert props_ref[0].template_refined
    assert props_ref[0].hits == 40
    assert abs(props_ref[0].samples_by_sweep[16] - expected[16]) <= 3
    assert abs(props_ref[0].samples_by_sweep[24] - expected[24]) <= 3


def test_ads_harmonization_across_peak_and_template_rules():
    fs_hz = 10000.0
    erp, expected = _make_ads_erp(fs_hz=fs_hz, drop_sweeps=(20,))

    cfg = CandidateScanConfig(
        use_tracking=True,
        tracking_window_ms=4.0,
        tracking_max_skips=2,
        template_refine=False,
        proposal_items=[
            ProposalDetectorItem(
                algorithm="peak_crossing",
                channels=["CH0"],
                threshold=4.0,
                threshold_unit="std",
            ),
            ProposalDetectorItem(
                algorithm="template",
                channels=["CH0"],
                threshold=0.75,
                threshold_unit="corr",
                template_shape="biphasic_neg_pos",
                template_width_ms=2.0,
            ),
        ],
    )
    props = detect_candidates({"CH0": erp}, fs_hz, 0, 39, config=cfg)
    assert len(props) == 1
    assert props[0].hits == 39
    assert len(props[0].matched_rules) == 2
    assert "Harmonized (2 rules)" in props[0].reason
    for stim, samp in props[0].samples_by_sweep.items():
        assert abs(samp - expected[stim]) <= 2


def test_simplified_proposal_config_view_progressive_disclosure_and_tracking_controls(
    qtbot,
):
    state = ViewerState()
    erp, _ = _make_ads_erp()
    n_sweeps = erp.shape[0]
    times = np.arange(n_sweeps) * 0.08 * pq.s
    event = neo.Event(times, name="stim", units=pq.s)
    sig = neo.AnalogSignal(
        erp.astype(np.float32).flatten(),
        units=pq.mV,
        sampling_rate=10000.0 * pq.Hz,
        name="CH0",
    )
    seg = neo.Segment("ads_ui_test")
    seg.analogsignals.append(sig)
    seg.events.append(event)
    state.segment = seg
    state.window_size = 80 * pq.ms
    state.set_data(analog_signal=sig, event_signal=event, spike_groups=[])

    view = SpikeProposalConfigView(state=state)
    qtbot.addWidget(view)

    # Steps 1 & 2 are open by default; secondary/advanced steps start collapsed with live badges
    assert view.sec_step1_detect.is_expanded()
    assert view.sec_step2_link.is_expanded()
    assert not view.sec_step1_extra.is_expanded()
    assert not view.sec_custom_rules.is_expanded()
    assert not view.sec_step3_refine.is_expanded()
    assert not view.sec_step4_filter.is_expanded()
    assert not view.sec_advanced.is_expanded()
    assert not view.sec_live_timing.is_expanded()

    # Pipeline overview banner explains all 4 steps live
    summary = view.lbl_pipeline_summary.text()
    assert "1. Detect:" in summary
    assert "2. Link:" in summary
    assert "ADS Trace" in summary
    assert "3. Refine:" in summary
    assert "4. Filter:" in summary
    assert "activity-dependent slowing" in view.lbl_step2_explain.text()

    # Channel checklist stays tucked away while Auto is enabled, and reveals when unchecked
    assert view.chk_scan_use_active_channels.isChecked()
    assert view.list_scan_channels.isHidden()
    view.chk_scan_use_active_channels.setChecked(False)
    assert not view.list_scan_channels.isHidden()
    view.chk_scan_use_active_channels.setChecked(True)
    assert view.list_scan_channels.isHidden()

    # Tracking (ADS) controls are in Step 2 and sync bidirectionally
    assert view.chk_use_tracking.isChecked() is True
    assert view.spin_tracking_window_ms.value() == pytest.approx(4.0)
    assert view.spin_tracking_max_skips.value() == 2

    view.spin_tracking_window_ms.setValue(6.5)
    view.spin_tracking_max_skips.setValue(4)
    assert state.candidate_config.tracking_window_ms == pytest.approx(6.5)
    assert state.candidate_config.tracking_max_skips == 4

    view.chk_use_tracking.setChecked(False)
    assert state.candidate_config.use_tracking is False
    assert not view.tracking_params_row_widget.isEnabled()
    assert "Fixed Band" in view.lbl_pipeline_summary.text()
    assert "Does not follow latency drift" in view.lbl_step2_explain.text()

    # ADS preset restores tracking and applies tuned values
    assert "ADS / Drift Tracking (C-Fibre)" in PROPOSAL_PRESETS
    view.apply_preset("ADS / Drift Tracking (C-Fibre)")
    assert state.candidate_config.use_tracking is True
    assert view.chk_use_tracking.isChecked() is True
    assert state.candidate_config.tracking_window_ms == pytest.approx(4.5)
    assert state.candidate_config.tracking_max_skips == 3
    assert view.tracking_params_row_widget.isEnabled()

    # Settings roundtrip preserves tracking fields
    saved = view.get_settings()
    assert saved["use_tracking"] is True
    assert saved["tracking_window_ms"] == pytest.approx(4.5)
    assert saved["tracking_max_skips"] == 3

    # Adding a custom rule auto-expands Custom Rules and shows override notice
    assert view.combo_algorithm.isEnabled()
    view.add_proposal_item("peak_crossing")
    assert view.sec_custom_rules.is_expanded()
    assert not view.lbl_custom_rules_notice.isHidden()
    assert not view.combo_algorithm.isEnabled()

    # Removing the custom rule re-enables the simple single-detector picker
    view.list_proposal_items.setCurrentRow(0)
    view.btn_remove_rule.click()
    assert view.lbl_custom_rules_notice.isHidden()
    assert view.combo_algorithm.isEnabled()

    # Scan discovers the ADS unit as a single candidate and accepting preserves tracking_window_ms
    assert view.trigger_scan(synchronous=True)
    visible = state.get_visible_candidates()
    assert len(visible) == 1
    assert visible[0].hit_count == 40
    new_idx = state.accept_candidate(visible[0].candidate_id)
    assert new_idx >= 1
    assert state.spike_groups[new_idx].tracking_window_ms >= 4.5
