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

    # Secondary sections start collapsed while Detection Algorithms table is immediately visible
    assert not view.sec_limits.is_expanded()
    assert not view.sec_live_timing.is_expanded()
    assert view.table_assignments.rowCount() == 1
    assert "Latency Check" in view.table_assignments.item(0, 3).text()

    # ADS preset selects the ADS Drift Tracking (C-Fibre) pipeline algorithm
    assert "ADS / Drift Tracking (C-Fibre)" in PROPOSAL_PRESETS
    view.apply_preset("ADS / Drift Tracking (C-Fibre)")
    assert len(state.candidate_config.proposal_assignments) == 1
    assert state.candidate_config.proposal_assignments[0].algorithm_id == "ads_c_fibre"
    assert "ADS Drift" in view.table_assignments.item(0, 3).text()

    # Settings roundtrip preserves the ADS assignment
    saved = view.get_settings()
    assert saved["proposal_assignments"][0]["algorithm_id"] == "ads_c_fibre"

    # Scan discovers the ADS unit as the top candidate and accepting propagates ads_c_fibre
    assert view.trigger_scan(synchronous=True)
    visible = state.get_visible_candidates()
    assert len(visible) >= 1
    assert visible[0].hit_count >= 35
    new_idx = state.accept_candidate(visible[0].candidate_id)
    assert new_idx >= 1
    assert state.spike_groups[new_idx].algorithm_id == "ads_c_fibre"


def test_blanking_end_blank_and_max_latency_suppress_boundary_artifacts():
    fs_hz = 10000.0
    n_sweeps, n_samples = 40, 1000  # 100 ms sweeps
    rng = np.random.default_rng(99)
    erp = rng.normal(0.0, 0.015, size=(n_sweeps, n_samples)).astype(np.float64)
    shape_wf = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)
    half = shape_wf.size // 2

    def _add_peak(sweep_i, sample_i, amp):
        s0 = max(0, sample_i - half)
        s1 = min(n_samples, sample_i + half + 1)
        erp[sweep_i, s0:s1] += amp * shape_wf[s0 - (sample_i - half) : s1 - (sample_i - half)]

    for i in range(n_sweeps):
        # Early stimulus artifact at 4.0 ms (sample 40)
        _add_peak(i, 40, 5.0)
        # Trailing next-stimulus artifact at 98.0 ms (sample 980)
        _add_peak(i, 980, 6.0)
        # Real unit at 45.0 ms (sample 450)
        _add_peak(i, 450, 2.0)
        # Late unit at 75.0 ms (sample 750)
        _add_peak(i, 750, 2.2)

    # Default blank_ms=10.0, end_blank_ms=5.0 ignores 4ms and 98ms artifacts
    cfg = CandidateScanConfig(template_refine=False, min_peak_snr=4.0)
    props = detect_candidates({"CH0": erp}, fs_hz, 0, n_sweeps - 1, config=cfg)
    lats_ms = sorted(round(p.latency_center_s * 1000.0) for p in props)
    assert lats_ms == [45, 75]

    # Explicit max_latency_ms=60.0 excludes the 75ms unit as well
    cfg_cap = CandidateScanConfig(
        template_refine=False, min_peak_snr=4.0, max_latency_ms=60.0
    )
    props_cap = detect_candidates({"CH0": erp}, fs_hz, 0, n_sweeps - 1, config=cfg_cap)
    assert len(props_cap) == 1
    assert abs(props_cap[0].latency_center_s * 1000.0 - 45.0) <= 1.0


def test_local_recurrence_seeding_ignores_high_snr_single_sweep_noise():
    fs_hz = 10000.0
    n_sweeps, n_samples = 60, 1000  # 100 ms sweeps
    rng = np.random.default_rng(7)
    erp = rng.normal(0.0, 0.015, size=(n_sweeps, n_samples)).astype(np.float64)
    shape_wf = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)
    half = shape_wf.size // 2

    # Inject 300 isolated high-SNR noise spikes (> max_attempts=240!) at random latencies
    for _ in range(300):
        sw = int(rng.integers(0, n_sweeps))
        samp = int(rng.integers(150, 850))
        if abs(samp - 400) < 40:
            continue
        erp[sw, samp] += float(rng.uniform(0.4, 1.0))

    # Real recurring unit at 40.0 ms with moderate amplitude
    for sw in range(n_sweeps):
        s0 = 400 - half
        s1 = 400 + half + 1
        erp[sw, s0:s1] += 0.25 * shape_wf

    cfg = CandidateScanConfig(
        template_refine=False,
        min_peak_snr=3.5,
        max_candidates=3,
        max_per_channel=1,
    )
    props = detect_candidates({"CH0": erp}, fs_hz, 0, n_sweeps - 1, config=cfg)
    assert len(props) == 1
    assert abs(props[0].latency_center_s * 1000.0 - 40.0) <= 1.0
    assert props[0].hits >= 50


def test_adaptive_window_follows_rapid_ads_drift_and_syncs_in_tracking_view(qtbot):
    from spikespy.TrackingView import TrackingView

    fs_hz = 10000.0
    n_sweeps, n_samples = 25, 1000
    rng = np.random.default_rng(42)
    erp = rng.normal(0.0, 0.015, size=(n_sweeps, n_samples)).astype(np.float64)
    shape_wf = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)
    half = shape_wf.size // 2

    # Accelerate from +1.0 ms/sweep to +2.6 ms/sweep (exceeds fixed half_win=2.0ms!)
    lat_ms = 25.0
    expected = {}
    for i in range(n_sweeps):
        if i > 0:
            step = 1.0 if i <= 3 else 2.6
            lat_ms += step
        samp = int(round(lat_ms * fs_hz / 1000.0))
        expected[i] = samp
        s0 = max(0, samp - half)
        s1 = min(n_samples, samp + half + 1)
        erp[i, s0:s1] += 2.0 * shape_wf[s0 - (samp - half) : s1 - (samp - half)]

    fixed = trace_bidirectional(
        erp,
        fs_hz,
        seed_stim=0,
        seed_sample=expected[0],
        algorithm="zscore",
        params={"z_thresh": 4.0, "polarity": "both", "window_ms": 4.0, "adaptive_window": False},
        max_skip=1,
    )
    adaptive = trace_bidirectional(
        erp,
        fs_hz,
        seed_stim=0,
        seed_sample=expected[0],
        algorithm="zscore",
        params={"z_thresh": 4.0, "polarity": "both", "window_ms": 4.0, "adaptive_window": True},
        max_skip=1,
    )
    assert len(fixed) <= 6
    assert len(adaptive) == n_sweeps

    # Verify TrackingView exposes and persists Adaptive Drift Window
    state = ViewerState()
    sig = neo.AnalogSignal(np.zeros((1000, 1)) * pq.mV, sampling_rate=fs_hz * pq.Hz)
    evt = neo.Event(np.array([0.0, 0.05]) * pq.s)
    state.set_data(analog_signal=sig, event_signal=evt, spike_groups=[])
    tv = TrackingView(state=state)
    qtbot.addWidget(tv)
    assert hasattr(tv, "qcb_adaptive_window")
    assert tv.qcb_adaptive_window.isChecked() is False
    tv.qcb_adaptive_window.setChecked(True)
    assert state.getUnitGroup().tracking_params.get("adaptive_window") is True

