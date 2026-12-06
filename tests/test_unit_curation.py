"""Tests for unit curation engine, UnitCurationView, and proposal-to-curation handoff."""

from __future__ import annotations

import numpy as np
import quantities as pq
from neo import AnalogSignal, Event, Segment

from spikespy.AlgorithmEditorDialog import AlgorithmEditorDialog
from spikespy.SpikeProposalConfigView import SpikeProposalConfigView
from spikespy.UnitCurationView import UnitCurationView
from spikespy.ViewerState import ViewerState, tracked_neuron_unit
from spikespy.dsp.pipeline import ProposalAssignment, default_algorithm_library
from spikespy.unit_curation import analyze_unit_curation


def _make_synthetic_curation_erp(
    n_stims: int = 24,
    n_samples: int = 1200,
    sr_hz: float = 10000.0,
    seed: int = 42,
):
    """Create a 2D ERP with a clean biphasic unit at ~45 ms (sample 450),
    plus:
      - sweep 6: true spike is present at 450, but annotation is misaligned to 520 (noise)
      - sweep 12: pure noise spike annotated at 450 (no real spike there)
      - sweep 15: true spike is present at 450, but omitted from annotations (gap)
      - sweep 19: true spike is present at 452, omitted from annotations (gap)
    """
    rng = np.random.default_rng(seed)
    erp = rng.normal(0.0, 0.08, size=(n_stims, n_samples)).astype(np.float64)

    t = np.arange(-12, 13, dtype=np.float64)
    # Distinct biphasic spike waveform (amplitude ~2.2 mV)
    wave = -2.2 * np.exp(-0.5 * (t / 2.2) ** 2) + 1.1 * np.exp(-0.5 * ((t - 5.0) / 3.0) ** 2)

    true_samples = {}
    for s in range(n_stims):
        if s == 12:
            # No real spike on sweep 12 (false positive annotation test)
            continue
        center = 450 + int(round(0.2 * s))  # mild smooth drift
        erp[s, center - 12 : center + 13] += wave
        true_samples[s] = center

    # Annotated detections with deliberate errors:
    detections = dict(true_samples)
    detections[6] = true_samples[6] + 45  # misaligned by +4.5 ms -> should suggest re-snap
    detections[12] = 452  # false positive on noise -> low corr, should be flagged
    detections.pop(15)  # missed spike (gap)
    detections.pop(19)  # missed spike (gap)

    return erp, detections, true_samples, sr_hz


def _make_state_with_unit(erp, detections, sr_hz=10000.0):
    n_stims, n_samples = erp.shape
    # Flatten into a continuous AnalogSignal with stimulus events spaced cleanly
    pad = 200
    stride = n_samples + pad
    total_len = n_stims * stride
    sig_data = np.zeros((total_len, 1), dtype=np.float64)
    event_times = []
    spike_times = []
    for s in range(n_stims):
        start = s * stride
        sig_data[start : start + n_samples, 0] = erp[s]
        t_stim = start / sr_hz
        event_times.append(t_stim)
        if s in detections:
            spike_times.append((start + detections[s]) / sr_hz)

    seg = Segment()
    sig = AnalogSignal(
        sig_data,
        units=pq.mV,
        sampling_rate=sr_hz * pq.Hz,
        name="CH0",
    )
    seg.analogsignals.append(sig)
    stim_evt = Event(times=np.array(event_times) * pq.s, name="Stim")
    seg.events.append(stim_evt)

    unit_evt = Event(times=np.array(spike_times) * pq.s, name="Unit_A")
    unit_evt.annotations["type"] = "unit"
    unit_evt.annotations["algorithm_id"] = "builtin_threshold_peak"
    seg.events.append(unit_evt)

    state = ViewerState()
    state.segment = seg
    tracked = tracked_neuron_unit(
        event=unit_evt,
        channel="CH0",
        algorithm_id="builtin_threshold_peak",
        idx_arr=[None] * n_stims,
    )
    state.window_size = (n_samples / sr_hz) * pq.s
    state.set_data(
        analog_signal=sig,
        event_signal=stim_evt,
        spike_groups=[tracked],
    )
    state.setUnitGroup(0)
    # Ensure exact idx_arr matches detections
    sg = state.spike_groups[0]
    sg.algorithm_id = "builtin_threshold_peak"
    idx_arr = [None] * n_stims
    for s, x in detections.items():
        idx_arr[s] = (int(x), 1)
    sg._idx_arr = idx_arr
    return state


def test_analyze_unit_curation_flags_outliers_and_missed_gaps():
    erp, detections, true_samples, sr_hz = _make_synthetic_curation_erp()
    lib = default_algorithm_library()
    algo = lib.get("builtin_threshold_peak") or next(iter(lib.values()))

    report = analyze_unit_curation(
        erp,
        detections,
        sr_hz,
        unit_name="Unit_A",
        algorithm=algo,
        inconsistency_threshold=0.35,
        gap_min_confidence=0.50,
        window_ms=6.0,
    )

    assert report.total_stims == 24
    assert report.total_spikes == len(detections)

    inconsistent_stims = {it.stim_idx: it for it in report.inconsistent_spikes}
    # Both misaligned sweep 6 and noise false-positive sweep 12 must be flagged
    assert 6 in inconsistent_stims
    assert 12 in inconsistent_stims
    # Sweep 6 should suggest re-snapping right back near its true peak
    assert inconsistent_stims[6].suggested_sample is not None
    assert abs(inconsistent_stims[6].suggested_sample - true_samples[6]) <= 2
    # Clean sweeps should not be false-flagged
    assert 3 not in inconsistent_stims
    assert 10 not in inconsistent_stims

    missed_stims = {it.stim_idx: it for it in report.missed_spikes}
    assert 15 in missed_stims
    assert 19 in missed_stims
    assert abs(missed_stims[15].suggested_sample - true_samples[15]) <= 2
    assert abs(missed_stims[19].suggested_sample - true_samples[19]) <= 2
    assert missed_stims[15].score >= 0.70

    # Dismissed keys are excluded
    report2 = analyze_unit_curation(
        erp,
        detections,
        sr_hz,
        unit_name="Unit_A",
        algorithm=algo,
        window_ms=6.0,
        dismissed_keys={("inconsistent", 12), ("missed", 15)},
    )
    assert all(it.stim_idx != 12 for it in report2.inconsistent_spikes)
    assert all(it.stim_idx != 15 for it in report2.missed_spikes)


def test_unit_curation_view_triage_and_settings(qtbot):
    erp, detections, true_samples, sr_hz = _make_synthetic_curation_erp()
    state = _make_state_with_unit(erp, detections, sr_hz)

    view = UnitCurationView(state=state)
    qtbot.addWidget(view)
    view.spin_window_ms.setValue(6.0)
    report = view.refresh()
    assert report is not None
    assert view.table_queue.rowCount() >= 4

    # Selecting a row jumps state.stimno to that sweep
    view._on_cell_clicked(0, 0)
    first_item = view.selected_item()
    assert first_item is not None
    assert state.stimno == first_item.stim_idx

    # Filter to Missed -> accept high-confidence gaps
    idx_missed = view.combo_filter.findData("missed")
    view.combo_filter.setCurrentIndex(idx_missed)
    n_inserted = view.accept_high_confidence_gaps(min_confidence=0.65)
    assert n_inserted >= 2
    sg = state.spike_groups[0]
    assert sg.idx_arr[15] is not None
    assert sg.idx_arr[19] is not None

    # Filter to Inconsistent -> delete sweep 12, re-snap sweep 6
    idx_inc = view.combo_filter.findData("inconsistent")
    view.combo_filter.setCurrentIndex(idx_inc)
    view.refresh()
    for row, it in enumerate(view._displayed_items):
        if it.stim_idx == 12:
            view.table_queue.setCurrentCell(row, 0)
            assert view.delete_selected_spike() is True
            break
    assert sg.idx_arr[12] is None

    for row, it in enumerate(view._displayed_items):
        if it.stim_idx == 6:
            view.table_queue.setCurrentCell(row, 0)
            assert view.accept_or_resnap_selected() is True
            break
    snapped_sample = sg.idx_arr[6][0] if isinstance(sg.idx_arr[6], tuple) else sg.idx_arr[6]
    assert abs(int(snapped_sample) - true_samples[6]) <= 2

    # Settings round-trip
    settings = view.get_settings()
    view2 = UnitCurationView()
    qtbot.addWidget(view2)
    view2.set_settings(settings)
    assert view2.get_settings() == settings


def test_proposal_accept_and_curate_and_algorithm_rescan_dialog(qtbot):
    erp, detections, _true_samples, sr_hz = _make_synthetic_curation_erp()
    state = _make_state_with_unit(erp, detections, sr_hz)
    algo_id = next(iter(default_algorithm_library().keys()))

    # AlgorithmEditorDialog pre-selects validation unit & supports Apply & Rescan
    dlg = AlgorithmEditorDialog(
        state=state,
        initial_algorithm_id=algo_id,
        initial_validation_unit_idx=0,
        show_rescan_button=True,
    )
    qtbot.addWidget(dlg)
    assert dlg.editor.combo_val_unit.currentData() == 0
    assert dlg.btn_apply_rescan is not None
    dlg.btn_apply_rescan.click()
    assert dlg.rescan_requested is True

    # SpikeProposalConfigView Accept & Curate emits onUnitCurationRequested
    state.update_candidate_config(
        proposal_assignments=[
            ProposalAssignment(
                algorithm_id=algo_id,
                channel_scope="active",
            )
        ],
        show_existing_overlaps=True,
    )
    panel = SpikeProposalConfigView(state=state)
    qtbot.addWidget(panel)
    panel.trigger_scan(synchronous=True)
    assert panel.list_candidates.count() >= 1
    panel.list_candidates.setCurrentRow(0)

    curation_requests = []
    state.onUnitCurationRequested.connect(lambda idx: curation_requests.append(idx))
    panel.btn_accept_and_curate.click()
    assert len(curation_requests) == 1
    assert curation_requests[0] == state.cur_spike_group


def test_unit_pg_view_embedded_curation_and_compound_undo(qtbot):
    from spikespy.UnitPGView import UnitPGView

    erp, detections, _true_samples, sr_hz = _make_synthetic_curation_erp()
    state = _make_state_with_unit(erp, detections, sr_hz)

    uv = UnitPGView(state=state)
    qtbot.addWidget(uv)

    # Collapsed by default; badge shows counts once refreshed
    assert uv.is_curation_expanded() is False
    uv.curation_view.spin_window_ms.setValue(6.0)
    uv.set_curation_expanded(True)
    assert uv.is_curation_expanded() is True
    assert "outliers" in uv.btn_toggle_curation.text() or "missed" in uv.btn_toggle_curation.text()

    # Selecting an item with a suggested_sample populates the green suggested_curve overlay
    assert uv.curation_view.table_queue.rowCount() >= 2
    uv.curation_view._on_cell_clicked(0, 0)
    x_data, y_data = uv.suggested_curve.getData()
    assert x_data is not None and len(x_data) > 5
    assert y_data is not None and len(y_data) == len(x_data)

    # Settings round-trip
    saved = uv.get_settings()
    assert saved["curation_expanded"] is True
    uv.set_curation_expanded(False)
    assert uv.is_curation_expanded() is False
    x_cleared, _ = uv.suggested_curve.getData()
    assert x_cleared is None or len(x_cleared) == 0
    uv.set_settings(saved)
    assert uv.is_curation_expanded() is True

    # Compound Undo: accept_high_confidence_gaps inserts >=2 gaps and a single undo reverts all of them
    sg = state.spike_groups[0]
    assert sg.idx_arr[15] is None and sg.idx_arr[19] is None
    n_inserted = uv.curation_view.accept_high_confidence_gaps(min_confidence=0.65)
    assert n_inserted >= 2
    assert sg.idx_arr[15] is not None and sg.idx_arr[19] is not None
    state.undo()
    assert sg.idx_arr[15] is None and sg.idx_arr[19] is None


def test_unit_pg_view_2d_heatmap_and_click_to_focus(qtbot):
    from PySide6.QtCore import Qt
    from spikespy.UnitPGView import UnitPGView

    erp, detections, _true_samples, sr_hz = _make_synthetic_curation_erp()
    state = _make_state_with_unit(erp, detections, sr_hz)

    uv = UnitPGView(state=state)
    qtbot.addWidget(uv)
    uv.resize(600, 500)
    uv.show()
    qtbot.wait(30)

    # Heatmap is visible by default and populated with (n_stims, 2*w + 1)
    assert uv.is_heatmap_visible() is True
    img = uv.heatmap_img.image
    assert img is not None
    assert img.shape == (24, 2 * uv.w + 1)
    # Interior gap sweep 15 is populated via interpolated expected latency
    assert np.isfinite(img[15]).any()

    # Clicking row 14 on heatmap_plot focuses sweep 14 and updates heatmap_cur_line
    scene_pt = uv.heatmap_plot.vb.mapViewToScene(
        uv.heatmap_plot.vb.viewRect().center()
    )
    # Map exact view coordinate (x=0, y=14) -> scene coordinate
    from PySide6.QtCore import QPointF
    scene_pt = uv.heatmap_plot.vb.mapViewToScene(QPointF(0.0, 14.0))

    class _FakeClickEvent:
        def button(self):
            return Qt.LeftButton

        def scenePos(self):
            return scene_pt

    uv._on_click(_FakeClickEvent())
    assert state.stimno == 14
    assert float(uv.heatmap_cur_line.value()) == 14.0

    # Toggle visibility & settings round-trip
    uv.set_heatmap_visible(False)
    assert uv.is_heatmap_visible() is False
    saved = uv.get_settings()
    assert saved["show_heatmap"] is False
    uv.set_heatmap_visible(True)
    assert uv.is_heatmap_visible() is True
    uv.set_settings(saved)
    assert uv.is_heatmap_visible() is False


