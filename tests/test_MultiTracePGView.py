import pytest
import numpy as np
import neo
import quantities as pq
from spikespy.ViewerState import ViewerState, tracked_neuron_unit
from spikespy.MultiTraceView import MultiTraceView
from spikespy.MultiTracePGView import MultiTracePGView
from spikespy.MultiTraceFixedPGView import MultiTraceFixedPGView
from spikespy.UnitPGView import UnitPGView
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.viewer_worker import TaskType


@pytest.fixture()
def synthetic_state():
    state = ViewerState()
    sampling_rate = 10000 * pq.Hz
    n_samples = 30000
    sig_data = np.random.randn(n_samples) * 0.1
    asig = neo.AnalogSignal(sig_data, units=pq.mV, sampling_rate=sampling_rate, name="sig1")

    ev_times = np.arange(0.1, 2.5, 0.2) * pq.s
    ev = neo.Event(ev_times, name="stim")

    seg = neo.Segment("test_seg")
    seg.analogsignals.append(asig)
    seg.events.append(ev)
    state.segment = seg

    u_times = ev_times + 0.015 * pq.s
    u_ev = neo.Event(u_times, name="unit_0")
    sg = tracked_neuron_unit(event=u_ev)

    state.set_data(analog_signal=asig, event_signal=ev, spike_groups=[sg])
    return state


def test_multitrace_pgview_init_and_selector(qtbot, synthetic_state):
    view = MultiTracePGView(state=synthetic_state)
    qtbot.addWidget(view)
    view.show()

    assert view.state == synthetic_state
    assert view.mode == "heatmap"

    # Step through stimuli
    synthetic_state.setStimNo(3)
    assert synthetic_state.stimno == 3

    # Test settings round-trip
    settings = view.get_settings()
    assert "xlim" in settings
    assert "mode" in settings
    view.set_settings(settings)

    # Test mode toggle
    view.mode = "lines"
    view.setup_figure()
    assert view.lines_curve.isVisible()

    view.mode = "heatmap"
    view.setup_figure()
    assert view.img_item.isVisible()

    # Test selector toggle & point placement
    view.toggle_polySelector(True)
    assert view.selector_active is True

    # Place vertices
    view.selector_points = [[150.0, 0.0], [155.0, 3.0], [160.0, 6.0]]
    view._redraw_selector()
    assert view.selector_line_item.isVisible()
    assert view.corridor_item.isVisible()

    # Execute polySelect
    view.dialogPolySelect.window_size_input.setValue(10)
    view.dialogPolySelect.minimumThreshold.setValue(0.0)
    view.polySelect()

    # Selector should be inactive and cleared after track
    assert view.selector_active is False
    assert len(view.selector_points) == 0


def test_multitrace_fixed_pgview(qtbot, synthetic_state):
    view = MultiTraceFixedPGView(state=synthetic_state)
    qtbot.addWidget(view)
    view.show()

    assert view.state == synthetic_state
    synthetic_state.setStimNo(4)
    assert view.active_curve.isVisible()

    # Settings test
    settings = view.get_settings()
    assert "n_lines_pre" in settings
    assert "scale" in settings
    view.set_settings({"n_lines_pre": 3, "scale": 2.0})
    assert view.settings["n_lines_pre"] == 3


def test_unit_pgview(qtbot, synthetic_state):
    view = UnitPGView(state=synthetic_state)
    qtbot.addWidget(view)
    view.show()

    assert view.state == synthetic_state
    synthetic_state.setStimNo(2)
    assert len(view.lines) > 0
    assert view.selected_curve.isVisible()


def test_single_trace_pgview(qtbot, synthetic_state):
    view = SingleTracePGView(state=synthetic_state)
    qtbot.addWidget(view)
    view.show()

    assert view.state == synthetic_state
    synthetic_state.setStimNo(1)
    assert view.trace_curve.isVisible()

    # Test zoom shortcut
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtCore import QEvent, Qt

    event = QKeyEvent(QEvent.KeyPress, Qt.Key_Z, Qt.NoModifier)
    view.keyPressEvent(event)

    settings = view.get_settings()
    assert "xlim" in settings


@pytest.fixture()
def live_streaming_state():
    state = ViewerState()
    state.start_live_session(sampling_rate=10000.0, window_size_ms=100.0, units=pq.uV)
    yield state
    state.stop_live_session()


def test_multitrace_pgview_live_streaming(qtbot, live_streaming_state):
    assert live_streaming_state.is_streaming is True
    view = MultiTracePGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    # Append first sweep
    w0 = np.random.randn(1000).astype(np.float32) * 50.0
    idx0 = live_streaming_state.append_sweep(1.0, w0)
    assert idx0 == 0
    view.on_new_sweep(idx0)

    assert view.img_item.isVisible()
    x_range = view.main_plot.viewRange()[0]
    y_range = view.main_plot.viewRange()[1]
    assert x_range[1] == 1000
    assert y_range[1] >= 1

    # Test mode toggle in live mode
    view.mode = "lines"
    view.on_new_sweep(idx0)
    assert view.lines_curve.isVisible()

    view.mode = "unitonly"
    view.on_new_sweep(idx0)
    assert not view.img_item.isVisible()
    assert not view.lines_curve.isVisible()

    view.mode = "heatmap"
    view.on_new_sweep(idx0)
    assert view.img_item.isVisible()

    # Test visibility culling
    view.setVisible(False)
    assert view.is_view_culled() is True

    w1 = np.random.randn(1000).astype(np.float32) * 50.0
    idx1 = live_streaming_state.append_sweep(2.0, w1)
    view.on_new_sweep(idx1)
    assert view._dirty is True

    view.setVisible(True)
    assert view.is_view_culled() is False
    assert view._dirty is False


def test_multitrace_fixed_pgview_live_streaming(qtbot, live_streaming_state):
    view = MultiTraceFixedPGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    # Initially before sweeps arrive
    assert view._auto_scale_needed is True

    # First sweep arrives
    w0 = np.random.randn(1000).astype(np.float32) * 50.0
    idx0 = live_streaming_state.append_sweep(1.0, w0)
    assert idx0 == 0

    assert view._auto_scale_needed is False
    assert view.active_curve.isVisible()

    x_range = view.main_plot.viewRange()[0]
    assert np.isclose(x_range[1], (1000 - 1) / 10000.0, atol=1e-3)

    # Append more sweeps
    for i in range(5):
        w = np.random.randn(1000).astype(np.float32) * 50.0
        live_streaming_state.append_sweep(2.0 + i, w)
    view.update_figure()
    assert view.lines_curve.isVisible()


def test_single_trace_pgview_live_streaming(qtbot, live_streaming_state):
    view = SingleTracePGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    assert getattr(view, "_setup_done", False) is False

    # First sweep arrives
    w0 = np.random.randn(1000).astype(np.float32) * 50.0
    idx0 = live_streaming_state.append_sweep(1.0, w0)
    assert idx0 == 0

    assert view._setup_done is True
    assert view.trace_curve.isVisible()
    x_range = view.main_plot.viewRange()[0]
    assert np.isclose(x_range[1], 1000 / 10000.0, atol=1e-3)

    # Subsequent sweeps
    w1 = np.random.randn(1000).astype(np.float32) * 50.0
    idx1 = live_streaming_state.append_sweep(2.0, w1)
    assert idx1 == 1
    assert view.trace_curve.isVisible()


def test_unit_pgview_live_streaming(qtbot, live_streaming_state):
    view = UnitPGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    # Sweep 0 with unit spike
    w0 = np.zeros(1000, dtype=np.float32)
    w0[250] = 100.0
    idx0 = live_streaming_state.append_sweep(1.0, w0)
    live_streaming_state.setUnit(250, stimno=0)

    assert len(view.lines) > 0
    assert view.mean_curve.isVisible()
    assert view.selected_curve.isVisible()

    # Sweep 1 with unit spike
    w1 = np.zeros(1000, dtype=np.float32)
    w1[260] = 95.0
    idx1 = live_streaming_state.append_sweep(2.0, w1)
    live_streaming_state.setUnit(260, stimno=1)

    assert len(view.lines) == 2
    assert view.mean_curve.isVisible()


def test_multitrace_pgview_renders_new_units_detected_in_streaming(qtbot, live_streaming_state):
    view = MultiTracePGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    # Append 3 sweeps
    for i in range(3):
        w = np.random.randn(1000).astype(np.float32) * 50.0
        live_streaming_state.append_sweep(1.0 + i, w)

    # Unit 0 is detected/annotated
    live_streaming_state.setUnit(150, stimno=0, unit_idx=0)
    live_streaming_state.setUnit(160, stimno=1, unit_idx=0)

    # Tracked unit scatter points should be plotted
    assert len(view.tracked_unit_scatter.data) == 2
    assert view.tracked_unit_scatter.isVisible()

    # Now a new unit is added and detected
    view.includeAllUnitsCheckBox.setChecked(True)
    live_streaming_state.addUnitGroup()
    assert len(live_streaming_state.spike_groups) == 2
    live_streaming_state.setUnit(300, stimno=0, unit_idx=1)
    live_streaming_state.setUnit(310, stimno=1, unit_idx=1)

    # Other unit scatter must render the new unit's points
    assert len(view.other_unit_scatters) > 0
    assert any(len(scat.data) == 2 for scat in view.other_unit_scatters)


def test_multitrace_pgview_respects_user_set_y_zoom_on_new_unit_and_sweeps(qtbot, live_streaming_state):
    view = MultiTracePGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    # Append 30 sweeps
    for i in range(30):
        w = np.random.randn(1000).astype(np.float32) * 50.0
        live_streaming_state.append_sweep(1.0 + i, w)

    # User sets y-axis zoom on sweeps 10 to 20
    view.main_plot.setYRange(10.0, 20.0, padding=0)
    y_range_before = view.main_plot.viewRange()[1]
    assert np.isclose(y_range_before[0], 10.0, atol=0.5)
    assert np.isclose(y_range_before[1], 20.0, atol=0.5)

    # New unit added/detected
    live_streaming_state.addUnitGroup()
    live_streaming_state.setUnit(200, stimno=15, unit_idx=1)

    # Verify Y-axis zoom was preserved and not reset to 0..30
    y_range_after = view.main_plot.viewRange()[1]
    assert np.isclose(y_range_after[0], 10.0, atol=0.5)
    assert np.isclose(y_range_after[1], 20.0, atol=0.5)


def test_multitrace_pgview_visible_slice_rendering(qtbot, live_streaming_state):
    view = MultiTracePGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    # Append 50 sweeps
    for i in range(50):
        w = np.random.randn(1000).astype(np.float32) * 50.0
        live_streaming_state.append_sweep(1.0 + i, w)

    # Zoom in to sweeps 20..30
    view.main_plot.setYRange(20.0, 30.0, padding=0)

    # Captured payload from _schedule_render
    submitted_payloads = []
    orig_submit = view._task_manager.submit_render

    def capture_submit(viewer_id, task_type, payload, priority=None):
        if task_type == TaskType.MULTI_TRACE_RENDER:
            submitted_payloads.append(payload)
        return orig_submit(viewer_id, task_type, payload, priority=priority)

    view._task_manager.submit_render = capture_submit
    try:
        view._schedule_render(live_streaming_state.stimno)
        assert len(submitted_payloads) > 0
        p = submitted_payloads[-1]
        assert "slice_rect" in p
        slice_rect = p["slice_rect"]
        # Sub-slice rect height should be much smaller than 50 sweeps
        assert slice_rect[3] < 50
        assert p["erp_data"].shape[0] < 50
    finally:
        view._task_manager.submit_render = orig_submit


def test_multitrace_fixed_pgview_buffer_at_top_and_bottom(qtbot, live_streaming_state):
    view = MultiTraceFixedPGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    # Append 5 sweeps
    for i in range(5):
        w = np.random.randn(1000).astype(np.float32) * 50.0
        live_streaming_state.append_sweep(1.0 + i, w)

    view.update_figure()
    y_range = view.main_plot.viewRange()[1]
    # Should have buffer below 0 (e.g. -1.0) and above n_display - 1 (e.g. n_display)
    assert y_range[0] <= -0.9, f"Expected top buffer <= -0.9, got {y_range[0]}"
    assert y_range[1] >= 5.0, f"Expected bottom buffer >= 5.0, got {y_range[1]}"


def test_multitrace_pgview_redraws_during_continuous_upward_scroll(qtbot, live_streaming_state):
    """Continuous upward scrolling on the heatmap must schedule redraws while scrolling, not only after release."""
    view = MultiTracePGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    for i in range(120):
        w = np.random.randn(1000).astype(np.float32) * 50.0
        live_streaming_state.append_sweep(1.0 + i, w)

    view.main_plot.setYRange(90.0, 115.0, padding=0)
    qtbot.wait(50)

    submitted_rects = []
    orig_submit = view._task_manager.submit_render

    def capture_submit(viewer_id, task_type, payload, priority=None):
        if task_type == TaskType.MULTI_TRACE_RENDER and "slice_rect" in payload:
            submitted_rects.append(payload["slice_rect"])
        return orig_submit(viewer_id, task_type, payload, priority=priority)

    view._task_manager.submit_render = capture_submit
    try:
        # Simulate rapid continuous upward drag events (every 15ms < old 60ms debounce)
        for step in range(8):
            y_top = 85.0 - step * 8.0
            view.main_plot.setYRange(y_top, y_top + 25.0, padding=0)
            qtbot.wait(15)

        # Must have triggered multiple redraws during the drag itself (not deferred until release)
        assert len(submitted_rects) >= 2
        assert submitted_rects[-1][1] < submitted_rects[0][1]
    finally:
        view._task_manager.submit_render = orig_submit


def test_multitrace_pgview_hides_and_redraws_when_unit_turned_off_in_settings(qtbot, live_streaming_state):
    """Turning off unit overlays via ViewSettingsPanel must immediately hide & clear overlays in heatmap and lines modes."""
    from spikespy.ViewSettingsPanel import ViewSettingsPanel

    view = MultiTracePGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    for i in range(10):
        w = np.random.randn(1000).astype(np.float32) * 50.0
        live_streaming_state.append_sweep(1.0 + i, w)

    live_streaming_state.setUnit(150, stimno=0, unit_idx=0)
    live_streaming_state.setUnit(160, stimno=1, unit_idx=0)
    live_streaming_state.addUnitGroup()
    live_streaming_state.setUnit(300, stimno=0, unit_idx=1)

    settings_panel = ViewSettingsPanel(state=live_streaming_state)
    qtbot.addWidget(settings_panel)
    settings_panel.setActiveView(view)

    # Enable others, verify both tracked and other overlays are visible
    settings_panel.chk_mt_inc_all.setChecked(True)
    assert view.tracked_unit_scatter.isVisible()
    assert len(view.tracked_unit_scatter.data) == 2
    assert any(scat.isVisible() and len(scat.data) == 1 for scat in view.other_unit_scatters)

    # Turn off active unit in settings panel
    settings_panel.chk_mt_inc_unit.setChecked(False)
    assert not view.includeUnitCheckbox.isChecked()
    assert not view.tracked_unit_scatter.isVisible()
    assert len(view.tracked_unit_scatter.data) == 0

    # Turn off other units in settings panel
    settings_panel.chk_mt_inc_all.setChecked(False)
    assert not view.includeAllUnitsCheckBox.isChecked()
    assert all((not scat.isVisible()) and len(scat.data) == 0 for scat in view.other_unit_scatters)

    # In lines mode, turning tracked unit off must also hide highlight_segments and points_scatter
    view.mode = "lines"
    settings_panel.chk_mt_inc_unit.setChecked(True)
    view.setup_figure()
    assert view.highlight_segments.isVisible()
    assert view.points_scatter.isVisible()

    settings_panel.chk_mt_inc_unit.setChecked(False)
    assert not view.highlight_segments.isVisible()
    assert not view.points_scatter.isVisible()
    assert len(view.points_scatter.data) == 0


def test_multitrace_pgview_unit_overlay_uses_translucent_highlight(qtbot, live_streaming_state):
    """Unit overlays on heatmap/lines must use translucent brushes so underlying data stays visible."""
    from spikespy.MultiTracePGView import (
        TRACKED_UNIT_OVERLAY_ALPHA,
        OTHER_UNIT_OVERLAY_ALPHA,
        UNIT_ONLY_TRACKED_ALPHA,
    )

    view = MultiTracePGView(state=live_streaming_state)
    qtbot.addWidget(view)
    view.show()

    for i in range(5):
        w = np.random.randn(1000).astype(np.float32) * 50.0
        live_streaming_state.append_sweep(1.0 + i, w)

    live_streaming_state.setUnit(150, stimno=0, unit_idx=0)
    live_streaming_state.addUnitGroup()
    live_streaming_state.setUnit(300, stimno=0, unit_idx=1)
    view.includeAllUnitsCheckBox.setChecked(True)

    # Heatmap mode: brushes must be translucent (< 128 alpha)
    tracked_brush = view.tracked_unit_scatter.opts["brush"]
    assert tracked_brush.color().alpha() == TRACKED_UNIT_OVERLAY_ALPHA
    assert tracked_brush.color().alpha() < 128

    assert len(view.other_unit_scatters) > 0
    other_brush = view.other_unit_scatters[0].opts["brush"]
    assert other_brush.color().alpha() == OTHER_UNIT_OVERLAY_ALPHA
    assert other_brush.color().alpha() < 128

    # Unit-only mode: higher opacity since there is no underlying data
    view.mode = "unitonly"
    view.plot_spikegroups()
    assert view.tracked_unit_scatter.opts["brush"].color().alpha() == UNIT_ONLY_TRACKED_ALPHA


