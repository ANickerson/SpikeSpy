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

    # 2. SpikeProposalConfigView: starts with 1 default assignment; add & duplicate, verify roundtrip
    prop_view = SpikeProposalConfigView(state=state)
    qtbot.addWidget(prop_view)
    assert prop_view.table_assignments.rowCount() == 1
    prop_view.btn_add_assignment.click()
    assert prop_view.table_assignments.rowCount() == 2
    prop_view.btn_dup_assignment.click()
    assert prop_view.table_assignments.rowCount() == 3
    assert len(state.candidate_config.proposal_assignments) == 3

    saved = prop_view.get_settings()
    assert "algorithm_library" in saved
    assert new_id in saved["algorithm_library"]
    assert len(saved["proposal_assignments"]) == 3

    state2 = _make_multichannel_state({"CH0": [150] * 10}, n_sweeps=10)
    prop_view2 = SpikeProposalConfigView(state=state2)
    qtbot.addWidget(prop_view2)
    prop_view2.set_settings(saved)
    assert state2.get_detection_algorithm(new_id) is not None
    assert len(state2.candidate_config.proposal_assignments) == 3
    assert prop_view2.table_assignments.rowCount() == 3

    # 3. SpikeGroupTableView: algorithm column (11) reads & updates unit algorithm_id
    table = SpikeGroupTableView(state=state)
    qtbot.addWidget(table)
    model = table.spike_tablemodel
    assert model.headers[11] == "algorithm"
    idx_algo = model.index(0, 11)
    assert model.setData(idx_algo, new_id, Qt.EditRole)
    assert state.spike_groups[0].algorithm_id == new_id
    assert model.data(idx_algo, Qt.DisplayRole) == "My Custom Pipeline"

    # 4. TrackingView & ActiveUnitInfoView: reflect unit's pipeline algorithm and display its steps
    from spikespy.ActiveUnitInfoView import ActiveUnitInfoView

    tv = TrackingView(state=state)
    info = ActiveUnitInfoView(state=state)
    qtbot.addWidget(tv)
    qtbot.addWidget(info)
    assert tv.qcb_algorithm.currentData() == f"pipeline:{new_id}"
    assert not tv.lbl_pipeline_summary.isHidden()
    assert "Template Match" in tv.lbl_pipeline_summary.text()
    assert info.combo_algorithm.currentData() == f"pipeline:{new_id}"
    assert not info.lbl_pipeline_summary.isHidden()
    assert "Template Match" in info.lbl_pipeline_summary.text()


def test_persistence_qsettings_user_presets_json_and_nix(qtbot, tmp_path):
    from PySide6.QtCore import QSettings

    from spikespy.io_manager import save_state_to_nix

    ini_path = str(tmp_path / "spikespy_test.ini")
    qs = QSettings(ini_path, QSettings.Format.IniFormat)

    # 1. QSettings auto-persistence of custom DetectionAlgorithm across sessions
    state1 = _make_multichannel_state({"CH0": [150] * 10, "CH1": [220] * 10}, n_sweeps=10)
    state1._algorithm_qsettings = qs
    state1.load_algorithm_library_from_settings()
    custom_algo = DetectionAlgorithm(
        id="lab_cfibre_v1",
        name="Lab C-Fibre v1",
        steps=[
            AlgorithmStepConfig("zscore_detect", params={"z_thresh": 2.8}),
            AlgorithmStepConfig("template_match", params={"corr_threshold": 0.42}),
            AlgorithmStepConfig("latency_continuity", params={"window_ms": 3.5}),
        ],
    )
    state1.set_detection_algorithm(custom_algo)

    # Fresh session loads it automatically from QSettings
    state_reloaded = ViewerState()
    state_reloaded._algorithm_qsettings = qs
    state_reloaded.load_algorithm_library_from_settings()
    got = state_reloaded.get_detection_algorithm("lab_cfibre_v1")
    assert got is not None
    assert got.name == "Lab C-Fibre v1"
    assert len(got.steps) == 3

    # 2. User-saved proposal profile (Save / Apply / Delete)
    prop1 = SpikeProposalConfigView(state=state1)
    qtbot.addWidget(prop1)
    state1.update_candidate_config(
        proposal_assignments=[
            ProposalAssignment(
                algorithm_id="lab_cfibre_v1",
                channel_scope="channels",
                channels=["CH0"],
            ),
            ProposalAssignment(
                algorithm_id="lab_cfibre_v1",
                channel_scope="channels",
                channels=["CH1"],
            ),
        ]
    )
    assert prop1.save_current_as_preset("Two-Channel C-Fibre")
    assert prop1.combo_preset.findText("Two-Channel C-Fibre") >= 0
    assert prop1.btn_delete_preset.isEnabled()

    # Load that profile in a fresh panel/session
    state2 = _make_multichannel_state({"CH0": [150] * 10, "CH1": [220] * 10}, n_sweeps=10)
    state2._algorithm_qsettings = qs
    state2.load_algorithm_library_from_settings()
    prop2 = SpikeProposalConfigView(state=state2)
    qtbot.addWidget(prop2)
    assert prop2.combo_preset.findText("Two-Channel C-Fibre") >= 0
    prop2.apply_preset("Two-Channel C-Fibre")
    assert len(state2.candidate_config.proposal_assignments) == 2
    assert prop2.table_assignments.rowCount() == 2

    # Delete user preset
    assert prop2.delete_user_preset("Two-Channel C-Fibre")
    assert prop2.combo_preset.findText("Two-Channel C-Fibre") < 0

    # 3. Export & Import JSON via AlgorithmEditorWidget
    json_file = tmp_path / "my_algos.json"
    editor1 = AlgorithmEditorWidget(state=state1, initial_algorithm_id="lab_cfibre_v1")
    qtbot.addWidget(editor1)
    assert editor1.export_to_path(str(json_file), only_current=True) == 1
    assert json_file.exists()

    state3 = ViewerState()
    state3._algorithm_qsettings = QSettings(
        str(tmp_path / "clean.ini"), QSettings.Format.IniFormat
    )
    state3.load_algorithm_library_from_settings()
    assert state3.get_detection_algorithm("lab_cfibre_v1") is None
    editor3 = AlgorithmEditorWidget(state=state3)
    qtbot.addWidget(editor3)
    imported = editor3.import_from_path(str(json_file))
    assert len(imported) == 1
    assert state3.get_detection_algorithm("lab_cfibre_v1") is not None

    # 4. Embed custom algorithm in NIX .h5 and auto-restore on reload
    h5_path = tmp_path / "recording_with_algo.h5"
    state1.set_unit_algorithm(0, "lab_cfibre_v1")
    save_state_to_nix(
        str(h5_path),
        state1.spike_groups,
        state1.segment,
        algorithm_library=state1.algorithm_library,
    )
    assert h5_path.exists()

    state4 = ViewerState()
    state4._algorithm_qsettings = QSettings(
        str(tmp_path / "clean2.ini"), QSettings.Format.IniFormat
    )
    state4.load_algorithm_library_from_settings()
    assert state4.get_detection_algorithm("lab_cfibre_v1") is None
    state4.loadFile(str(h5_path), type="h5", blocking=True)
    assert state4.get_detection_algorithm("lab_cfibre_v1") is not None
    assert any(sg.algorithm_id == "lab_cfibre_v1" for sg in state4.spike_groups)


def test_overlap_display_validation_and_find_similar_unit(qtbot, tmp_path):
    from PySide6.QtCore import QSettings

    from spikespy.ActiveUnitInfoView import ActiveUnitInfoView

    # CH0 has an annotated unit at sample 150; CH1 has a similar unannotated unit at sample 260
    state = _make_multichannel_state(
        {"CH0": [150] * 14, "CH1": [260] * 14}, n_sweeps=14
    )
    state._algorithm_qsettings = QSettings(
        str(tmp_path / "val_test.ini"), QSettings.Format.IniFormat
    )
    # Annotate unit_0 on CH0 across all 14 sweeps
    sr = state.analog_signal.sampling_rate
    times_s = [
        float((state.event_signal[i] + 150 / sr).rescale(pq.s).magnitude)
        for i in range(14)
    ]
    evt = neo.Event(np.array(times_s) * pq.s, name="unit_0")
    state.updateUnit(event=evt)
    state.spike_groups[0].channel = "CH0"
    state.update_idx_arrs()

    # 1. Existing-unit overlap display & "Show existing matches" toggle
    prop_view = SpikeProposalConfigView(state=state)
    qtbot.addWidget(prop_view)
    # Scope to CH0 only
    scope_cb = prop_view.table_assignments.cellWidget(0, 2)
    ch0_idx = next(i for i in range(scope_cb.count()) if "Channel: CH0" in scope_cb.itemText(i))
    scope_cb.setCurrentIndex(ch0_idx)

    # Default: existing unit on CH0 is suppressed
    assert not prop_view.chk_show_existing_overlaps.isChecked()
    assert prop_view.trigger_scan(synchronous=True)
    assert prop_view.list_candidates.count() == 0

    # Enable "Show existing matches": CH0 unit appears with overlap badge
    prop_view.chk_show_existing_overlaps.setChecked(True)
    assert prop_view.trigger_scan(synchronous=True)
    assert prop_view.list_candidates.count() == 1
    row_text = prop_view.list_candidates.item(0).text()
    assert "Matches unit_0" in row_text
    prop_view.list_candidates.setCurrentRow(0)
    prop_view._on_candidate_item_clicked(prop_view.list_candidates.item(0))
    assert "Existing-unit overlap:" in prop_view.lbl_candidate_reason.text()

    # 2. AlgorithmEditorWidget validation in Tracking and Proposal modes
    editor = AlgorithmEditorWidget(state=state, initial_algorithm_id="balanced_zscore_template")
    qtbot.addWidget(editor)
    assert editor.combo_val_unit.count() >= 1
    res_track = editor.run_validation()
    assert res_track is not None
    assert res_track["recall"] >= 0.85
    assert "Recall" in editor.lbl_val_result.text()

    prop_mode_idx = editor.combo_val_mode.findData("proposal")
    editor.combo_val_mode.setCurrentIndex(prop_mode_idx)
    res_prop = editor.run_validation()
    assert res_prop is not None
    assert res_prop["recall"] >= 0.85
    assert "proposal(s)" in editor.lbl_val_result.text()

    # 3. Find Similar Unit from ActiveUnitInfoView discovers the unannotated unit on CH1
    state.clear_candidates()
    state.update_candidate_config(show_existing_overlaps=False)
    info = ActiveUnitInfoView(state=state)
    qtbot.addWidget(info)
    sim_algo_id = info.find_similar_to_active_unit(
        channel_scope="all", synchronous=True
    )
    assert sim_algo_id is not None
    algo_obj = state.get_detection_algorithm(sim_algo_id)
    assert algo_obj is not None
    assert "Similar to unit_0" in algo_obj.name
    cands = state.get_visible_candidates()
    assert {c.channel for c in cands} == {"CH1"}


