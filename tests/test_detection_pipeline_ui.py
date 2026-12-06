import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import neo
import numpy as np
import pytest
import quantities as pq
from PySide6.QtCore import Qt

from spikespy.AlgorithmEditorDialog import AlgorithmEditorWidget
from spikespy.candidate_detection import CandidateScanConfig, detect_candidates
from spikespy.dsp.pipeline import (
    AlgorithmStepConfig,
    DetectionAlgorithm,
    ProposalAssignment,
    default_algorithm_library,
    detect_sweep_with_algorithm,
)
from spikespy.SpikeGroupTable import SpikeGroupTableView
from spikespy.SpikeProposalConfigView import SpikeProposalConfigView
from spikespy.TrackingView import TrackingView
from spikespy.ViewerState import ViewerState


def _make_multichannel_state(channel_peaks, *, n_sweeps=16, n_samples=1000, fs_hz=10000.0):
    state = ViewerState()
    times = np.arange(n_sweeps) * 0.1 * pq.s
    event = neo.Event(times, name="stim", units=pq.s)
    seg = neo.Segment("pipeline_test")
    signals = []
    rng = np.random.default_rng(7)
    for ch_name, peaks_by_sweep in channel_peaks.items():
        data = rng.normal(0.0, 0.01, size=(n_sweeps, n_samples)).astype(np.float32)
        for i, peak in enumerate(peaks_by_sweep):
            if peak is not None and i < n_sweeps:
                # Biphasic spike shape centered at peak
                p = int(peak)
                if 2 <= p < n_samples - 2:
                    data[i, p - 1] -= 0.4
                    data[i, p] += 1.2
                    data[i, p + 1] -= 0.3
        sig = neo.AnalogSignal(
            data.flatten(), units=pq.mV, sampling_rate=fs_hz * pq.Hz, name=ch_name
        )
        seg.analogsignals.append(sig)
        signals.append(sig)
    seg.events.append(event)
    state.segment = seg
    state.window_size = 50 * pq.ms
    state.set_data(analog_signal=signals[0], event_signal=event, spike_groups=[])
    return state


def test_composable_algorithm_steps_and_roundtrip():
    algo = DetectionAlgorithm(
        id="custom_three_step",
        name="Detect + Template + Latency",
        steps=[
            AlgorithmStepConfig("zscore_detect", params={"z_thresh": 3.5, "blank_ms": 5.0}),
            AlgorithmStepConfig("template_match", params={"corr_threshold": 0.4}),
            AlgorithmStepConfig(
                "latency_continuity",
                params={"window_ms": 3.0, "max_skips": 2, "adaptive_drift": True},
            ),
        ],
    )
    restored = DetectionAlgorithm.from_dict(algo.to_dict())
    assert restored.id == "custom_three_step"
    assert len(restored.steps) == 3
    assert "Z-Score" in restored.summary()
    assert "Template Match" in restored.summary()
    assert "Latency Check" in restored.summary()

    # An algorithm with completely different steps (no template, no continuity)
    simple_algo = DetectionAlgorithm(
        id="thresh_window_only",
        name="Threshold + Window",
        steps=[
            AlgorithmStepConfig(
                "peak_threshold_detect",
                params={"threshold": 0.5, "threshold_unit": "mV", "blank_ms": 0.0},
            ),
            AlgorithmStepConfig(
                "latency_window",
                params={"min_latency_ms": 15.0, "max_latency_ms": 25.0},
            ),
        ],
    )
    trace = np.zeros(500, dtype=np.float64)
    trace[100] = 1.5  # 10 ms -> outside latency_window (15..25 ms)
    trace[200] = 1.2  # 20 ms -> inside latency_window
    hit = detect_sweep_with_algorithm(simple_algo, trace, fs_hz=10000.0)
    assert hit == 200


def test_proposal_assignments_duplicates_single_channel_and_channel_groups():
    state = _make_multichannel_state(
        {
            "CH0": [150] * 16,
            "CH1": [220] * 16,
            "CH2": [300] * 16,
        }
    )
    state.add_channel_group("ProbeA", ["CH0", "CH1"])

    # 1. Duplicate the same algorithm across two isolated individual channels (CH0 and CH2)
    a1 = ProposalAssignment(
        algorithm_id="fast_peak_latency",
        channel_scope="channels",
        channels=["CH0"],
    )
    a2 = ProposalAssignment(
        algorithm_id="fast_peak_latency",
        channel_scope="channels",
        channels=["CH2"],
    )
    state.update_candidate_config(proposal_assignments=[a1, a2])
    assert state.request_candidate_scan(synchronous=True, scope="offline")
    cands = state.get_visible_candidates()
    assert {c.channel for c in cands} == {"CH0", "CH2"}
    assert all(c.algorithm_id == "fast_peak_latency" for c in cands)

    # Accepting a candidate propagates its algorithm_id to the tracked unit
    unit_idx = state.accept_candidate(cands[0].candidate_id)
    assert unit_idx >= 0
    assert state.spike_groups[unit_idx].algorithm_id == "fast_peak_latency"

    # 2. Scope an algorithm to a channel group (ProbeA = CH0, CH1) -> CH2 excluded
    state.clear_candidates()
    state.spike_groups.clear()
    grp_assign = ProposalAssignment(
        algorithm_id="balanced_zscore_template",
        channel_scope="group:ProbeA",
    )
    state.update_candidate_config(proposal_assignments=[grp_assign])
    assert state.request_candidate_scan(synchronous=True, scope="offline")
    grp_cands = state.get_visible_candidates()
    assert {c.channel for c in grp_cands} == {"CH0", "CH1"}
    assert all(c.algorithm_id == "balanced_zscore_template" for c in grp_cands)


def test_unit_tracking_uses_assigned_detection_algorithm():
    state = _make_multichannel_state({"CH0": [180 + i for i in range(12)]}, n_sweeps=12)
    # Seed unit_0 with a single spike at sweep 0, sample 180
    t0 = state.event_signal[0] + (180 / state.analog_signal.sampling_rate)
    state.updateUnit(event=neo.Event(np.array([t0.rescale(pq.s).magnitude]) * pq.s))
    state.set_unit_algorithm(0, "balanced_zscore_template")

    added = state.track_unit_range(0, only_missing=True)
    assert len(added) >= 8
    # Drifting spike should be tracked closely on later sweeps
    assert abs(added[5] - 185) <= 2


def test_algorithm_editor_and_ui_integration(qtbot):
    state = _make_multichannel_state(
        {
            "CH0": [150] * 14,
            "CH1": [240] * 14,
        },
        n_sweeps=14,
    )
    state.add_channel_group("Group1", ["CH0", "CH1"])

    # 1. AlgorithmEditorWidget: create new algorithm, add a template_match step, verify state sync
    editor = AlgorithmEditorWidget(state=state)
    qtbot.addWidget(editor)
    initial_count = editor.list_algorithms.count()
    editor.btn_new.click()
    assert editor.list_algorithms.count() == initial_count + 1
    new_id = editor.current_algorithm_id()
    assert new_id is not None
    editor.edit_name.setText("My Custom Pipeline")
    editor._on_meta_edited()
    assert state.get_detection_algorithm(new_id).name == "My Custom Pipeline"

    # Add template_match step
    tpl_idx = editor.combo_add_step.findData("template_match")
    assert tpl_idx >= 0
    editor.combo_add_step.setCurrentIndex(tpl_idx)
    editor.btn_add_step.click()
    assert len(state.get_detection_algorithm(new_id).steps) == 3

    # 2. SpikeProposalConfigView: add & duplicate assignments, verify settings roundtrip
    prop_view = SpikeProposalConfigView(state=state)
    qtbot.addWidget(prop_view)
    prop_view.btn_add_assignment.click()
    assert prop_view.table_assignments.rowCount() == 1
    prop_view.btn_dup_assignment.click()
    assert prop_view.table_assignments.rowCount() == 2
    assert len(state.candidate_config.proposal_assignments) == 2

    saved = prop_view.get_settings()
    assert "algorithm_library" in saved
    assert new_id in saved["algorithm_library"]
    assert len(saved["proposal_assignments"]) == 2

    state2 = _make_multichannel_state({"CH0": [150] * 10}, n_sweeps=10)
    prop_view2 = SpikeProposalConfigView(state=state2)
    qtbot.addWidget(prop_view2)
    prop_view2.set_settings(saved)
    assert state2.get_detection_algorithm(new_id) is not None
    assert len(state2.candidate_config.proposal_assignments) == 2
    assert prop_view2.table_assignments.rowCount() == 2

    # 3. SpikeGroupTableView: algorithm column (11) reads & updates unit algorithm_id
    table = SpikeGroupTableView(state=state)
    qtbot.addWidget(table)
    model = table.spike_tablemodel
    assert model.headers[11] == "algorithm"
    idx_algo = model.index(0, 11)
    assert model.setData(idx_algo, new_id, Qt.EditRole)
    assert state.spike_groups[0].algorithm_id == new_id
    assert model.data(idx_algo, Qt.DisplayRole) == "My Custom Pipeline"

    # 4. TrackingView: reflects unit's pipeline algorithm and displays its steps
    tv = TrackingView(state=state)
    qtbot.addWidget(tv)
    assert tv.qcb_algorithm.currentData() == f"pipeline:{new_id}"
    assert not tv.lbl_pipeline_summary.isHidden()
    assert "Template Match" in tv.lbl_pipeline_summary.text()
