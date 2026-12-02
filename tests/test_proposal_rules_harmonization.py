"""Tests for configurable spike proposal detector items, harmonization, and reasons."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import neo
import numpy as np
import pytest
import quantities as pq
from PySide6.QtCore import Qt

from spikespy.ActiveUnitInfoView import ActiveUnitInfoView
from spikespy.candidate_detection import (
    CandidateScanConfig,
    ProposalDetectorItem,
    detect_candidates,
    generate_template_shape,
)
from spikespy.SpikeGroupTable import SpikeGroupTableView
from spikespy.SpikeProposalConfigView import SpikeProposalConfigView
from spikespy.ViewerState import ViewerState


def _inject_shape(erp, center_sample, shape_wf, amplitudes):
    """Inject a centered waveform shape into a 2D ERP array (n_sweeps x n_samples)."""
    half = shape_wf.size // 2
    n_sweeps, n_samples = erp.shape
    for i in range(n_sweeps):
        amp = amplitudes[i] if i < len(amplitudes) else 0.0
        if amp == 0.0:
            continue
        s0 = max(0, center_sample - half)
        s1 = min(n_samples, center_sample + half + 1)
        w0 = s0 - (center_sample - half)
        w1 = w0 + (s1 - s0)
        erp[i, s0:s1] += float(amp) * shape_wf[w0:w1]


def _make_multich_state_with_erps(erp_dict, *, fs_hz=10000.0, units=pq.mV):
    state = ViewerState()
    first = next(iter(erp_dict.values()))
    n_sweeps, n_samples = first.shape
    times = np.arange(n_sweeps) * 0.1 * pq.s
    event = neo.Event(times, name="stim", units=pq.s)
    seg = neo.Segment("rules_test")
    sigs = []
    for ch_name, arr in erp_dict.items():
        sig = neo.AnalogSignal(
            np.asarray(arr, dtype=np.float32).flatten(),
            units=units,
            sampling_rate=fs_hz * pq.Hz,
            name=ch_name,
        )
        seg.analogsignals.append(sig)
        sigs.append(sig)
    seg.events.append(event)
    state.segment = seg
    state.window_size = (n_samples / fs_hz) * 1000.0 * pq.ms
    state.set_data(analog_signal=sigs[0], event_signal=event, spike_groups=[])
    return state


def test_peak_crossing_rule_std_and_mv_and_uv_unit_conversion():
    fs_hz = 10000.0
    rng = np.random.default_rng(101)
    erp_ch0 = rng.normal(0.0, 0.02, size=(16, 400)).astype(np.float64)
    erp_ch1 = rng.normal(0.0, 0.02, size=(16, 400)).astype(np.float64)
    erp_ch0[:, 120] += 0.25  # 0.25 mV (~12.5 std)
    erp_ch1[:, 220] += 0.80  # 0.80 mV
    erp_ch1[:, 300] += 0.20  # 0.20 mV (below 0.5 mV threshold)

    # Rule 1: Peak crossing on CH0 in std; Rule 2: Peak crossing on CH1 in mV (>= 0.5 mV)
    cfg = CandidateScanConfig(
        template_refine=False,
        proposal_items=[
            ProposalDetectorItem(
                algorithm="peak_crossing",
                channels=["CH0"],
                threshold=4.0,
                threshold_unit="std",
                polarity="positive",
            ),
            ProposalDetectorItem(
                algorithm="peak_crossing",
                channels=["CH1"],
                threshold=0.5,
                threshold_unit="mV",
                polarity="positive",
            ),
        ],
    )
    proposals = detect_candidates(
        {"CH0": erp_ch0, "CH1": erp_ch1},
        fs_hz,
        0,
        15,
        config=cfg,
        waveform_units=pq.mV,
    )
    assert len(proposals) == 2
    by_ch = {p.channel: p for p in proposals}
    assert set(by_ch.keys()) == {"CH0", "CH1"}
    assert abs(by_ch["CH0"].latency_center_samples - 120) <= 2
    assert abs(by_ch["CH1"].latency_center_samples - 220) <= 2
    assert "Peak Crossing" in by_ch["CH0"].reason
    assert "4 std" in by_ch["CH0"].reason
    assert "0.5 mV" in by_ch["CH1"].reason

    # Same mV threshold on uV-scaled data (0.5 mV == 500 uV)
    erp_ch1_uv = erp_ch1 * 1000.0
    cfg_uv = CandidateScanConfig(
        template_refine=False,
        proposal_items=[
            ProposalDetectorItem(
                algorithm="peak_crossing",
                channels=["CH1"],
                threshold=0.5,
                threshold_unit="mV",
                polarity="positive",
            ),
        ],
    )
    props_uv = detect_candidates(
        {"CH1": erp_ch1_uv},
        fs_hz,
        0,
        15,
        config=cfg_uv,
        waveform_units=pq.uV,
    )
    assert len(props_uv) == 1
    assert abs(props_uv[0].latency_center_samples - 220) <= 2


def test_template_matching_rule_discriminates_spike_shapes():
    fs_hz = 10000.0
    rng = np.random.default_rng(7)
    erp_ch0 = rng.normal(0.0, 0.01, size=(16, 400)).astype(np.float64)
    erp_ch1 = rng.normal(0.0, 0.01, size=(16, 400)).astype(np.float64)

    biphasic = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)
    mono_pos = generate_template_shape("monophasic_pos", fs_hz, width_ms=2.0)

    _inject_shape(erp_ch0, 150, biphasic, [2.0] * 16)
    _inject_shape(erp_ch1, 200, mono_pos, [2.0] * 16)

    cfg = CandidateScanConfig(
        template_refine=False,
        proposal_items=[
            ProposalDetectorItem(
                algorithm="template",
                channels=["CH0", "CH1"],
                threshold=0.90,
                threshold_unit="corr",
                template_shape="biphasic_neg_pos",
                template_width_ms=2.0,
            ),
        ],
    )
    proposals = detect_candidates(
        {"CH0": erp_ch0, "CH1": erp_ch1}, fs_hz, 0, 15, config=cfg
    )
    assert len(proposals) == 1
    p = proposals[0]
    assert p.channel == "CH0"
    assert abs(p.latency_center_samples - 150) <= 2
    assert p.hits == 16
    assert "Template Match" in p.reason
    assert "Biphasic (-/+)" in p.reason
    assert "corr" in p.reason


def test_harmonization_merges_rules_recovers_sweeps_and_explains_reason():
    fs_hz = 10000.0
    rng = np.random.default_rng(21)
    erp = rng.normal(0.0, 0.015, size=(16, 400)).astype(np.float64)
    biphasic = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)

    # First 10 sweeps are strong (caught by both peak crossing and template),
    # last 6 sweeps are weaker (missed by high peak threshold, caught by template match)
    amps = [2.5] * 10 + [0.35] * 6
    _inject_shape(erp, 160, biphasic, amps)

    cfg = CandidateScanConfig(
        template_refine=False,
        proposal_items=[
            ProposalDetectorItem(
                algorithm="peak_crossing",
                channels=["CH0"],
                threshold=5.0,
                threshold_unit="std",
                polarity="both",
            ),
            ProposalDetectorItem(
                algorithm="template",
                channels=["CH0"],
                threshold=0.70,
                threshold_unit="corr",
                template_shape="biphasic_neg_pos",
                template_width_ms=2.0,
            ),
        ],
    )
    proposals = detect_candidates({"CH0": erp}, fs_hz, 0, 15, config=cfg)
    assert len(proposals) == 1
    prop = proposals[0]
    assert prop.channel == "CH0"
    assert abs(prop.latency_center_samples - 160) <= 2
    assert prop.hits > 10  # template rule recovered weak sweeps
    assert len(prop.matched_rules) == 2
    assert "Harmonized (2 rules)" in prop.reason
    assert "Peak Crossing" in prop.reason
    assert "Template Match" in prop.reason


def test_min_rule_agreement_consensus_filter():
    fs_hz = 10000.0
    rng = np.random.default_rng(33)
    erp = rng.normal(0.0, 0.01, size=(16, 500)).astype(np.float64)
    biphasic = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)
    mono_pos = generate_template_shape("monophasic_pos", fs_hz, width_ms=2.0)

    # Band A at sample 140 matches BOTH peak crossing & biphasic template
    _inject_shape(erp, 140, biphasic, [2.5] * 16)
    # Band B at sample 320 matches ONLY peak crossing (wrong shape for biphasic template)
    _inject_shape(erp, 320, mono_pos, [2.5] * 16)

    items = [
        ProposalDetectorItem(
            algorithm="peak_crossing",
            channels=["CH0"],
            threshold=4.0,
            threshold_unit="std",
        ),
        ProposalDetectorItem(
            algorithm="template",
            channels=["CH0"],
            threshold=0.90,
            threshold_unit="corr",
            template_shape="biphasic_neg_pos",
            template_width_ms=2.0,
        ),
    ]
    union_props = detect_candidates(
        {"CH0": erp},
        fs_hz,
        0,
        15,
        config=CandidateScanConfig(
            template_refine=False, proposal_items=items, min_rule_agreement=1
        ),
    )
    assert len(union_props) == 2

    consensus_props = detect_candidates(
        {"CH0": erp},
        fs_hz,
        0,
        15,
        config=CandidateScanConfig(
            template_refine=False, proposal_items=items, min_rule_agreement=2
        ),
    )
    assert len(consensus_props) == 1
    assert abs(consensus_props[0].latency_center_samples - 140) <= 2
    assert len(consensus_props[0].matched_rules) == 2


def test_cross_channel_harmonization_merges_simultaneous_bands():
    fs_hz = 10000.0
    rng = np.random.default_rng(55)
    erp_ch0 = rng.normal(0.0, 0.01, size=(16, 400)).astype(np.float64)
    erp_ch1 = rng.normal(0.0, 0.01, size=(16, 400)).astype(np.float64)
    biphasic = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)

    _inject_shape(erp_ch0, 180, biphasic, [3.0] * 16)
    _inject_shape(erp_ch1, 180, biphasic, [1.5] * 16)

    items = [
        ProposalDetectorItem(
            algorithm="peak_crossing",
            channels=["CH0"],
            threshold=4.0,
            threshold_unit="std",
        ),
        ProposalDetectorItem(
            algorithm="template",
            channels=["CH1"],
            threshold=0.75,
            threshold_unit="corr",
            template_shape="biphasic_neg_pos",
            template_width_ms=2.0,
        ),
    ]

    separate = detect_candidates(
        {"CH0": erp_ch0, "CH1": erp_ch1},
        fs_hz,
        0,
        15,
        config=CandidateScanConfig(
            template_refine=False,
            proposal_items=items,
            harmonize_across_channels=False,
        ),
    )
    assert len(separate) == 2

    merged = detect_candidates(
        {"CH0": erp_ch0, "CH1": erp_ch1},
        fs_hz,
        0,
        15,
        config=CandidateScanConfig(
            template_refine=False,
            proposal_items=items,
            harmonize_across_channels=True,
        ),
    )
    assert len(merged) == 1
    assert "Harmonized across" in merged[0].reason
    assert len(merged[0].matched_rules) == 2
    other_ch = "CH1" if merged[0].channel == "CH0" else "CH0"
    assert other_ch in merged[0].neighbor_channels


def test_template_matching_using_existing_tracked_unit_shape(qtbot):
    fs_hz = 10000.0
    rng = np.random.default_rng(77)
    erp = rng.normal(0.0, 0.01, size=(14, 500)).astype(np.float64)
    tri = generate_template_shape("triphasic", fs_hz, width_ms=2.0)

    # Seed an accepted unit at sample 120 and a second identical-shape unit at sample 320
    _inject_shape(erp, 120, tri, [2.5] * 14)
    _inject_shape(erp, 320, tri, [2.5] * 14)

    state = _make_multich_state_with_erps({"CH0": erp}, fs_hz=fs_hz)
    # Create an existing tracked unit at sample 120
    state.addUnitGroup()
    seed_sg = state.spike_groups[-1]
    seed_sg.event.name = "seed_unit"
    seed_sg.idx_arr = [(120, 1) for _ in range(14)]
    seed_sg.channel = "CH0"

    state.update_candidate_config(
        template_refine=False,
        proposal_items=[
            ProposalDetectorItem(
                algorithm="template",
                channels=["CH0"],
                threshold=0.80,
                threshold_unit="corr",
                template_shape="unit:seed_unit",
                template_width_ms=2.0,
            )
        ],
    )
    assert state.request_candidate_scan(synchronous=True, scope="offline")
    visible = state.get_visible_candidates()
    assert len(visible) == 1
    cand = visible[0]
    # Band at 120 is suppressed by seed_unit; band at 320 is discovered via unit:seed_unit template
    assert abs(cand.latency_center_samples - 320) <= 2
    assert "unit:seed_unit" in cand.proposal_reason


def test_proposal_config_view_rules_ui_reason_display_and_persistence(qtbot):
    fs_hz = 10000.0
    rng = np.random.default_rng(99)
    erp_ch0 = rng.normal(0.0, 0.015, size=(16, 500)).astype(np.float64)
    erp_ch1 = rng.normal(0.0, 0.015, size=(16, 500)).astype(np.float64)
    biphasic = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)
    _inject_shape(erp_ch0, 150, biphasic, [2.0] * 16)
    _inject_shape(erp_ch1, 250, biphasic, [2.0] * 16)

    state = _make_multich_state_with_erps({"CH0": erp_ch0, "CH1": erp_ch1}, fs_hz=fs_hz)
    config_view = SpikeProposalConfigView(state=state)
    info_view = ActiveUnitInfoView(state=state)
    table_view = SpikeGroupTableView(state=state)
    for w in (config_view, info_view, table_view):
        qtbot.addWidget(w)

    def _check_rule_channels(view, target_channels):
        view.btn_rule_channels_none.click()
        for r in range(view.list_rule_channels.count()):
            it = view.list_rule_channels.item(r)
            if it.text() in target_channels:
                it.setCheckState(Qt.Checked)

    # Add Peak Crossing rule on CH1 in mV via UI
    config_view.btn_add_peak_rule.click()
    assert config_view.list_proposal_items.count() == 1
    assert not config_view.rule_editor_widget.isHidden()

    _check_rule_channels(config_view, {"CH1"})
    mv_idx = config_view.combo_rule_unit.findData("mV")
    assert mv_idx >= 0
    config_view.combo_rule_unit.setCurrentIndex(mv_idx)
    config_view.spin_rule_threshold.setValue(0.3)

    # Add Template Match rule on CH1 with biphasic_neg_pos
    config_view.btn_add_template_rule.click()
    assert config_view.list_proposal_items.count() == 2
    _check_rule_channels(config_view, {"CH1"})
    config_view.spin_rule_threshold.setValue(0.65)

    assert len(state.candidate_config.proposal_items) == 2
    assert state.candidate_config.proposal_items[0].channels == ["CH1"]
    assert state.candidate_config.proposal_items[0].threshold_unit == "mV"
    assert state.candidate_config.proposal_items[1].algorithm == "template"
    assert state.candidate_config.proposal_items[1].channels == ["CH1"]

    # Settings roundtrip preserves proposal_items and harmonization flags
    config_view.spin_min_rule_agreement.setValue(2)
    config_view.chk_harmonize_across_channels.setChecked(True)
    saved = config_view.get_settings()
    assert len(saved["proposal_items"]) == 2
    assert saved["min_rule_agreement"] == 2
    assert saved["harmonize_across_channels"] is True

    state2 = _make_multich_state_with_erps({"CH0": erp_ch0, "CH1": erp_ch1}, fs_hz=fs_hz)
    config_view2 = SpikeProposalConfigView(state=state2)
    qtbot.addWidget(config_view2)
    config_view2.set_settings(saved)
    assert len(state2.candidate_config.proposal_items) == 2
    assert state2.candidate_config.min_rule_agreement == 2
    assert state2.candidate_config.harmonize_across_channels is True

    # Run scan on state: CH1 band is proposed and harmonized across both rules
    assert config_view.trigger_scan(synchronous=True)
    assert config_view.list_candidates.count() == 1
    assert "[2 rules]" in config_view.list_candidates.item(0).text()

    # Select candidate -> reason appears in SpikeProposalConfigView, ActiveUnitInfoView, SpikeGroupTableView
    config_view.list_candidates.setCurrentRow(0)
    config_view._on_candidate_item_clicked(config_view.list_candidates.item(0))
    assert not config_view.lbl_candidate_reason.isHidden()
    assert "Harmonized (2 rules)" in config_view.lbl_candidate_reason.text()
    assert "Peak Crossing" in config_view.lbl_candidate_reason.text()
    assert "Template Match" in config_view.lbl_candidate_reason.text()

    assert not info_view.lbl_candidate_reason.isHidden()
    assert "Harmonized (2 rules)" in info_view.lbl_candidate_reason.text()

    # SpikeGroupTableView tooltip and notes summary include the reason
    model = table_view.spike_tablemodel
    cand_row = model.row_for_item(("candidate", int(state.active_candidate_id)))
    assert cand_row >= 0
    tooltip = model.data(model.index(cand_row, 0), Qt.ToolTipRole)
    notes = model.data(model.index(cand_row, 5), Qt.DisplayRole)
    assert "Harmonized (2 rules)" in tooltip
    assert "Harmonized (2 rules)" in notes

    # Candidate store export/restore preserves proposal_reason and matched_rules
    exported = state.export_candidate_store()
    state.clear_candidates()
    assert state.restore_candidate_store(exported)
    restored = state.get_visible_candidates()
    assert len(restored) == 1
    assert "Harmonized (2 rules)" in restored[0].proposal_reason
    assert len(restored[0].matched_rules) == 2


def test_per_rule_multi_channel_set_selection_in_ui(qtbot):
    fs_hz = 10000.0
    rng = np.random.default_rng(123)
    erp_ch0 = rng.normal(0.0, 0.015, size=(16, 500)).astype(np.float64)
    erp_ch1 = rng.normal(0.0, 0.015, size=(16, 500)).astype(np.float64)
    erp_ch2 = rng.normal(0.0, 0.015, size=(16, 500)).astype(np.float64)
    biphasic = generate_template_shape("biphasic_neg_pos", fs_hz, width_ms=2.0)
    _inject_shape(erp_ch0, 120, biphasic, [2.0] * 16)
    _inject_shape(erp_ch1, 220, biphasic, [2.0] * 16)
    _inject_shape(erp_ch2, 320, biphasic, [2.0] * 16)

    state = _make_multich_state_with_erps(
        {"CH0": erp_ch0, "CH1": erp_ch1, "CH2": erp_ch2}, fs_hz=fs_hz
    )
    view = SpikeProposalConfigView(state=state)
    qtbot.addWidget(view)

    # Add a Peak Crossing rule and monitor specifically the channel set {CH1, CH2}
    view.btn_add_peak_rule.click()
    assert view.chk_rule_use_global_channels.isChecked()
    assert view.list_rule_channels.count() == 3

    for r in range(view.list_rule_channels.count()):
        it = view.list_rule_channels.item(r)
        if it.text() in ("CH1", "CH2"):
            it.setCheckState(Qt.Checked)

    assert not view.chk_rule_use_global_channels.isChecked()
    assert state.candidate_config.proposal_items[0].channels == ["CH1", "CH2"]
    assert "CH1, CH2" in view.list_proposal_items.item(0).text()

    assert view.trigger_scan(synchronous=True)
    assert {c.channel for c in state.get_visible_candidates()} == {"CH1", "CH2"}

    # Clicking "All" monitors all 3 channels; toggling "Use Global Scan Channels" resets to []
    view.btn_rule_channels_all.click()
    assert state.candidate_config.proposal_items[0].channels == ["CH0", "CH1", "CH2"]
    view.chk_rule_use_global_channels.setChecked(True)
    assert state.candidate_config.proposal_items[0].channels == []

