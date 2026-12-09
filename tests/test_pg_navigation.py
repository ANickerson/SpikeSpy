import numpy as np
import pytest
import pyqtgraph as pg
from PySide6.QtCore import Qt, QPoint, QEvent
from PySide6.QtGui import QMouseEvent

from spikespy.ViewerState import ViewerState
from spikespy.MultiTracePGView import MultiTracePGView
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.MultiTraceFixedPGView import MultiTraceFixedPGView
from spikespy.UnitPGView import UnitPGView
from spikespy.UnitFootprintPGView import UnitFootprintPGView
from spikespy.ViewSettingsPanel import ViewSettingsPanel


def test_pg_views_navigation_modes(qtbot, synthetic_state):
    """
    Test that all PyQtGraph plots support Matplotlib-like navigation modes
    (Normal, Pan, Zoom to Rect), updating ViewBox mouse modes and cursors.
    """
    views = [
        MultiTracePGView(state=synthetic_state),
        SingleTracePGView(state=synthetic_state),
        MultiTraceFixedPGView(state=synthetic_state),
        UnitPGView(state=synthetic_state),
        UnitFootprintPGView(state=synthetic_state),
    ]

    for view in views:
        qtbot.addWidget(view)
        view.show()

        # Initial mode is normal/empty
        assert view.get_nav_mode() == ""
        assert not view.is_nav_active()

        # Enable Pan mode
        view.set_nav_mode("pan")
        assert view.get_nav_mode() == "pan"
        assert view.is_nav_active()
        plot = view.get_primary_nav_plot()
        assert plot is not None
        assert plot.vb.state["mouseMode"] == pg.ViewBox.PanMode
        assert plot.vb.state["mouseEnabled"] == [True, True]
        assert plot.vb.cursor().shape() == Qt.OpenHandCursor

        # Enable Zoom mode (box / rect zoom)
        view.set_nav_mode("zoom")
        assert view.get_nav_mode() == "zoom"
        assert view.is_nav_active()
        assert plot.vb.state["mouseMode"] == pg.ViewBox.RectMode
        assert plot.vb.state["mouseEnabled"] == [True, True]
        assert plot.vb.cursor().shape() == Qt.CrossCursor

        # Return to Normal mode
        view.set_nav_mode("")
        assert view.get_nav_mode() == ""
        assert not view.is_nav_active()
        assert plot.vb.state["mouseEnabled"] == [False, False]
        assert plot.vb.cursor().shape() == Qt.ArrowCursor


def test_clicks_suppressed_when_nav_active(qtbot, synthetic_state):
    """
    Verify that plot click actions (e.g. changing active sweep in MultiTracePGView
    or setting spike latency in SingleTracePGView) are suppressed when Pan or Zoom
    is active, matching Matplotlib toolbar behavior.
    """
    mt_view = MultiTracePGView(state=synthetic_state)
    qtbot.addWidget(mt_view)
    mt_view.show()

    initial_stim = synthetic_state.stimno

    # In Pan mode, clicking on plot should NOT change stimno
    mt_view.set_nav_mode("pan")
    # Simulate a left click on the ViewBox
    vb = mt_view.main_plot.vb
    scene_pos = vb.mapViewToScene(pg.Point(100, 5))

    class MockClickEvent:
        def button(self):
            return Qt.LeftButton

        def scenePos(self):
            return scene_pos

        def accept(self):
            pass

    event = MockClickEvent()
    mt_view._on_plot_clicked(event)
    assert synthetic_state.stimno == initial_stim

    # In Normal mode, clicking DOES select the sweep
    mt_view.set_nav_mode("")
    mt_view._on_plot_clicked(event)
    assert synthetic_state.stimno == 5


def test_view_settings_panel_controls_navigation_mode(qtbot, synthetic_state):
    """
    Test that the Properties window (ViewSettingsPanel) contains controls to
    enable Pan, Zoom, and Normal modes on the active PyQtGraph view.
    """
    panel = ViewSettingsPanel(state=synthetic_state)
    qtbot.addWidget(panel)
    panel.show()

    pg_view = SingleTracePGView(state=synthetic_state)
    qtbot.addWidget(pg_view)
    pg_view.show()

    panel.setActiveView(pg_view)
    panel.set_settings_page("nav")
    assert panel.grp_navigation.isVisible()
    assert panel.btn_nav_normal.isChecked()

    # Click Pan button in panel
    panel.btn_nav_pan.click()
    assert pg_view.get_nav_mode() == "pan"
    assert pg_view.is_nav_active()

    # Click Zoom button in panel
    panel.btn_nav_zoom.click()
    assert pg_view.get_nav_mode() == "zoom"
    assert pg_view.is_nav_active()

    # Click Normal button in panel
    panel.btn_nav_normal.click()
    assert pg_view.get_nav_mode() == ""
    assert not pg_view.is_nav_active()


def test_view_settings_panel_manual_xy_positions(qtbot, synthetic_state):
    """
    Test that the user can manually specify x/y positions in ViewSettingsPanel,
    that applying them updates the plot, and that plot range changes update the spinboxes.
    """
    panel = ViewSettingsPanel(state=synthetic_state)
    qtbot.addWidget(panel)
    panel.show()

    mt_view = MultiTracePGView(state=synthetic_state)
    qtbot.addWidget(mt_view)
    mt_view.show()

    panel.setActiveView(mt_view)

    # Manually specify X and Y limits in the panel
    panel.spin_xlim_min.setValue(50.0)
    panel.spin_xlim_max.setValue(250.0)
    panel.spin_ylim_min.setValue(2.0)
    panel.spin_ylim_max.setValue(8.0)

    panel.btn_apply_limits.click()

    # Verify the plot's range updated
    (xmin, xmax), (ymin, ymax) = mt_view.get_view_range()
    assert np.isclose(xmin, 50.0, atol=1.0)
    assert np.isclose(xmax, 250.0, atol=1.0)
    assert np.isclose(ymin, 2.0, atol=0.5)
    assert np.isclose(ymax, 8.0, atol=0.5)

    # Now zoom the plot programmatically (or via mouse drag)
    mt_view.main_plot.setXRange(100.0, 180.0, padding=0)
    mt_view.main_plot.setYRange(3.0, 6.0, padding=0)

    # The spinboxes in the panel should reflect the new limits
    assert np.isclose(panel.spin_xlim_min.value(), 100.0, atol=1.0)
    assert np.isclose(panel.spin_xlim_max.value(), 180.0, atol=1.0)
    assert np.isclose(panel.spin_ylim_min.value(), 3.0, atol=0.5)
    assert np.isclose(panel.spin_ylim_max.value(), 6.0, atol=0.5)


def test_view_settings_panel_reset_button(qtbot, synthetic_state):
    """
    Test that the Reset / Auto Range button in ViewSettingsPanel resets view range.
    """
    panel = ViewSettingsPanel(state=synthetic_state)
    qtbot.addWidget(panel)
    panel.show()

    fixed_view = MultiTraceFixedPGView(state=synthetic_state)
    qtbot.addWidget(fixed_view)
    fixed_view.show()

    panel.setActiveView(fixed_view)

    # Zoom in tightly
    panel.spin_xlim_min.setValue(0.01)
    panel.spin_xlim_max.setValue(0.02)
    panel.btn_apply_limits.click()

    cur_x = fixed_view.get_view_range()[0]
    assert np.isclose(cur_x[0], 0.01, atol=1e-3)
    assert np.isclose(cur_x[1], 0.02, atol=1e-3)

    # Click Reset in the panel
    panel.btn_nav_reset.click()

    # View range should be restored to full sweep range (> 0.05s)
    new_x = fixed_view.get_view_range()[0]
    assert new_x[1] > 0.05


def test_app_bar_mouse_mode_applies_across_all_views(qtbot, synthetic_state):
    """
    Verify that the top app bar Mouse Mode controls (Select / Pan / Zoom) apply
    globally across all open PyQtGraph views, ChannelGroupContainer views,
    legacy Matplotlib views, and newly created views, and stay synced with
    ViewSettingsPanel and per-view mode changes.
    """
    from spikespy.SpikeSpy import MdiView
    from spikespy.container_view_state import ContainerViewerState
    from spikespy.legacy_mpl.MultiTraceFixedView import MultiTraceFixedView

    mdi = MdiView(state=synthetic_state)
    qtbot.addWidget(mdi)
    mdi.show()

    # App bar buttons exist and default to Select ("")
    assert mdi.btn_mouse_select.isChecked()
    assert not mdi.btn_mouse_pan.isChecked()
    assert not mdi.btn_mouse_zoom.isChecked()
    assert synthetic_state.get_nav_mode() == ""

    mt_view = MultiTracePGView(state=synthetic_state)
    st_view = SingleTracePGView(state=synthetic_state)
    unit_view = UnitPGView(state=synthetic_state)
    container_state = ContainerViewerState(synthetic_state)
    container_child = MultiTraceFixedPGView(state=container_state)
    mpl_view = MultiTraceFixedView(state=synthetic_state)
    panel = ViewSettingsPanel(state=synthetic_state)

    for w in (mt_view, st_view, unit_view, container_child, mpl_view, panel):
        qtbot.addWidget(w)
        w.show()

    panel.setActiveView(mt_view)

    # Switch to Pan from the top app bar -> applies to all views
    mdi.btn_mouse_pan.click()
    assert synthetic_state.get_nav_mode() == "pan"
    assert mdi.btn_mouse_pan.isChecked()
    assert panel.btn_nav_pan.isChecked()
    for v in (mt_view, st_view, unit_view, container_child):
        assert v.get_nav_mode() == "pan"
        plot = v.get_primary_nav_plot()
        assert plot.vb.state["mouseMode"] == pg.ViewBox.PanMode
        assert plot.vb.state["mouseEnabled"] == [True, True]
        assert plot.vb.cursor().shape() == Qt.OpenHandCursor
    assert "pan" in str(mpl_view.matplotlib_toolbar.mode).lower()

    # Switch to Zoom from the top app bar -> applies to all views
    mdi.btn_mouse_zoom.click()
    assert synthetic_state.get_nav_mode() == "zoom"
    assert mdi.btn_mouse_zoom.isChecked()
    assert panel.btn_nav_zoom.isChecked()
    for v in (mt_view, st_view, unit_view, container_child):
        assert v.get_nav_mode() == "zoom"
        plot = v.get_primary_nav_plot()
        assert plot.vb.state["mouseMode"] == pg.ViewBox.RectMode
        assert plot.vb.state["mouseEnabled"] == [True, True]
        assert plot.vb.cursor().shape() == Qt.CrossCursor
    assert "zoom" in str(mpl_view.matplotlib_toolbar.mode).lower()

    # Newly created views inherit the active global mode ("zoom")
    late_view = SingleTracePGView(state=synthetic_state)
    qtbot.addWidget(late_view)
    late_view.show()
    assert late_view.get_nav_mode() == "zoom"
    assert late_view.get_primary_nav_plot().vb.state["mouseMode"] == pg.ViewBox.RectMode

    # Changing mode via a single view or ViewSettingsPanel syncs back to app bar & all views
    st_view.set_nav_mode("pan")
    assert synthetic_state.get_nav_mode() == "pan"
    assert mdi.btn_mouse_pan.isChecked()
    assert late_view.get_nav_mode() == "pan"
    assert mt_view.get_nav_mode() == "pan"

    # Switch back to Select from the top app bar -> restores normal selection across all views
    mdi.btn_mouse_select.click()
    assert synthetic_state.get_nav_mode() == ""
    assert mdi.btn_mouse_select.isChecked()
    assert panel.btn_nav_normal.isChecked()
    for v in (mt_view, st_view, unit_view, container_child, late_view):
        assert v.get_nav_mode() == ""
        assert not v.is_nav_active()
        plot = v.get_primary_nav_plot()
        assert plot.vb.state["mouseEnabled"] == [False, False]
        assert plot.vb.cursor().shape() == Qt.ArrowCursor
    assert str(mpl_view.matplotlib_toolbar.mode) == ""


def test_app_bar_reset_resets_active_view(qtbot, synthetic_state):
    """Verify the top app bar Reset button resets the active view's range."""
    from spikespy.SpikeSpy import MdiView

    mdi = MdiView(state=synthetic_state)
    qtbot.addWidget(mdi)
    mdi.show()

    fixed_view = MultiTraceFixedPGView(state=synthetic_state)
    qtbot.addWidget(fixed_view)
    fixed_view.show()
    mdi.settings_panel.setActiveView(fixed_view)

    fixed_view.set_view_range(x_range=(0.01, 0.02))
    cur_x = fixed_view.get_view_range()[0]
    assert np.isclose(cur_x[0], 0.01, atol=1e-3)
    assert np.isclose(cur_x[1], 0.02, atol=1e-3)

    mdi.btn_mouse_reset.click()
    new_x = fixed_view.get_view_range()[0]
    assert new_x[1] > 0.05


def test_zoom_directly_to_select_exits_rect_mode_across_all_views(qtbot, synthetic_state):
    """Regression test: switching Zoom -> Select must exit PyQtGraph RectMode on all plots."""
    from spikespy.SpikeSpy import MdiView
    from spikespy.UnitFootprintPGView import UnitFootprintPGView

    mdi = MdiView(state=synthetic_state)
    qtbot.addWidget(mdi)
    mdi.show()

    views = [
        MultiTracePGView(state=synthetic_state),
        SingleTracePGView(state=synthetic_state),
        MultiTraceFixedPGView(state=synthetic_state),
        UnitPGView(state=synthetic_state),
        UnitFootprintPGView(state=synthetic_state),
    ]
    for v in views:
        qtbot.addWidget(v)
        v.show()

    # Enter Zoom mode
    mdi.btn_mouse_zoom.click()
    for v in views:
        plots = v.get_nav_plots()
        assert plots
        for p in plots:
            assert p.vb.state["mouseMode"] == pg.ViewBox.RectMode
            assert p.vb.state["mouseEnabled"] == [True, True]

    # Return directly from Zoom -> Select (without going through Pan)
    mdi.btn_mouse_select.click()
    for v in views:
        assert v.get_nav_mode() == ""
        for p in v.get_nav_plots():
            assert p.vb.state["mouseMode"] == pg.ViewBox.PanMode
            assert p.vb.state["mouseEnabled"] == [False, False]
            assert p.vb.cursor().shape() == Qt.ArrowCursor

    # Even if a single plot drifted back to RectMode, clicking Select again force-resyncs it
    drifted_vb = views[0].get_nav_plots()[0].vb
    drifted_vb.setMouseMode(pg.ViewBox.RectMode)
    mdi.btn_mouse_select.click()
    assert drifted_vb.state["mouseMode"] == pg.ViewBox.PanMode
    assert drifted_vb.state["mouseEnabled"] == [False, False]


class _MockAxisWheelEvent:
    def __init__(self, scene_pos, pos, delta=120):
        self._scene_pos = pg.Point(scene_pos)
        self._pos = pg.Point(pos)
        self._delta = delta
        self.accepted = False
        self.ignored = False

    def scenePos(self):
        return self._scene_pos

    def pos(self):
        return self._pos

    def delta(self):
        return self._delta

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.ignored = True


class _MockAxisDragEvent:
    def __init__(self, scene_down, pos, last_pos, button=Qt.LeftButton, finish=True):
        self._scene_down = pg.Point(scene_down)
        self._pos = pg.Point(pos)
        self._last_pos = pg.Point(last_pos)
        self._button = button
        self._finish = finish
        self.accepted = False
        self.ignored = False

    def buttonDownScenePos(self):
        return self._scene_down

    def buttonDownPos(self, button=None):
        return self._last_pos

    def pos(self):
        return self._pos

    def lastPos(self):
        return self._last_pos

    def button(self):
        return self._button

    def isFinish(self):
        return self._finish

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.ignored = True


@pytest.mark.parametrize("mode", ["", "pan", "zoom"])
def test_axis_wheel_zoom_and_drag_pan_work_in_all_modes(qtbot, synthetic_state, mode):
    """
    Scrolling or dragging over the X or Y axis should always zoom/pan that axis
    regardless of navigation mode (Normal, Pan, Zoom), while leaving canvas-level
    mouseEnabled behavior unchanged.
    """
    view = SingleTracePGView(state=synthetic_state)
    qtbot.addWidget(view)
    view.show()
    qtbot.wait(20)

    plot = view.main_plot
    vb = plot.vb
    x_axis = plot.getAxis("bottom")
    y_axis = plot.getAxis("left")

    view.set_nav_mode(mode)
    expected_mouse_enabled = [False, False] if mode == "" else [True, True]
    assert vb.state["mouseEnabled"] == expected_mouse_enabled

    # Set known explicit view range
    plot.setXRange(0.0, 100.0, padding=0)
    plot.setYRange(-50.0, 50.0, padding=0)

    # 1. Wheel zoom on X axis (bottom) changes X range only
    # Note: AxisItem.sceneBoundingRect() includes grid lines overlapping the ViewBox,
    # so pick a point on the actual axis strip outside vb.sceneBoundingRect().
    vb_scene = vb.sceneBoundingRect()
    x_before, y_before = plot.viewRange()
    x_axis_scene = pg.Point(vb_scene.center().x(), vb_scene.bottom() + 5.0)
    x_vb_center = vb.boundingRect().center()
    wheel_x = _MockAxisWheelEvent(scene_pos=x_axis_scene, pos=x_vb_center, delta=120)
    x_axis.wheelEvent(wheel_x)
    x_after, y_after = plot.viewRange()
    assert wheel_x.accepted
    assert (x_after[1] - x_after[0]) < (x_before[1] - x_before[0])
    assert np.allclose(y_after, y_before)
    assert vb.state["mouseEnabled"] == expected_mouse_enabled

    # 2. Wheel zoom on Y axis (left) changes Y range only
    x_before, y_before = plot.viewRange()
    y_axis_scene = pg.Point(vb_scene.left() - 5.0, vb_scene.center().y())
    wheel_y = _MockAxisWheelEvent(scene_pos=y_axis_scene, pos=x_vb_center, delta=120)
    y_axis.wheelEvent(wheel_y)
    x_after, y_after = plot.viewRange()
    assert wheel_y.accepted
    assert (y_after[1] - y_after[0]) < (y_before[1] - y_before[0])
    assert np.allclose(x_after, x_before)
    assert vb.state["mouseEnabled"] == expected_mouse_enabled

    # 3. Left-drag pan on X axis (bottom) shifts X range only
    x_before, y_before = plot.viewRange()
    drag_x = _MockAxisDragEvent(
        scene_down=x_axis_scene,
        pos=pg.Point(x_vb_center.x() + 40.0, x_vb_center.y()),
        last_pos=x_vb_center,
    )
    x_axis.mouseDragEvent(drag_x)
    x_after, y_after = plot.viewRange()
    assert drag_x.accepted
    assert not np.allclose(x_after, x_before)
    assert np.isclose(x_after[1] - x_after[0], x_before[1] - x_before[0])
    assert np.allclose(y_after, y_before)
    assert vb.state["mouseEnabled"] == expected_mouse_enabled

    # 4. Left-drag pan on Y axis (left) shifts Y range only
    x_before, y_before = plot.viewRange()
    drag_y = _MockAxisDragEvent(
        scene_down=y_axis_scene,
        pos=pg.Point(x_vb_center.x(), x_vb_center.y() + 40.0),
        last_pos=x_vb_center,
    )
    y_axis.mouseDragEvent(drag_y)
    x_after, y_after = plot.viewRange()
    assert drag_y.accepted
    assert not np.allclose(y_after, y_before)
    assert np.isclose(y_after[1] - y_after[0], y_before[1] - y_before[0])
    assert np.allclose(x_after, x_before)
    assert vb.state["mouseEnabled"] == expected_mouse_enabled

    # 5. In Normal mode, canvas-level wheel/drag (axis=None) must still be ignored
    if mode == "":
        x_before, y_before = plot.viewRange()
        canvas_wheel = _MockAxisWheelEvent(
            scene_pos=vb.sceneBoundingRect().center(), pos=x_vb_center, delta=120
        )
        vb.wheelEvent(canvas_wheel)
        assert canvas_wheel.ignored
        x_after, y_after = plot.viewRange()
        assert np.allclose(x_after, x_before)
        assert np.allclose(y_after, y_before)


def test_view_settings_panel_relative_unit_and_stim_limits(qtbot, synthetic_state):
    """
    Test setting image limits relative to a unit and stimulus number (both explicit
    and tracked/active unit & stimulus), including auto-follow and mode round-trips.
    """
    import neo
    import quantities as pq
    from spikespy.ViewerState import tracked_neuron_unit
    from spikespy.shared_viewport import get_sampling_rate_hz

    sr_hz = get_sampling_rate_hz(synthetic_state)
    stim_s = synthetic_state.event_signal.rescale(pq.s).magnitude

    # Configure two units with distinct known spike sample latencies across sweeps:
    # Unit 0: sample 200 at stim 3, sample 220 at stim 5
    # Unit 1: sample 400 at stim 3, sample 450 at stim 5
    u0_times = np.array([stim_s[3] + 200.0 / sr_hz, stim_s[5] + 220.0 / sr_hz]) * pq.s
    u1_times = np.array([stim_s[3] + 400.0 / sr_hz, stim_s[5] + 450.0 / sr_hz]) * pq.s
    synthetic_state.spike_groups = [
        tracked_neuron_unit(event=neo.Event(u0_times, name="UnitA")),
        tracked_neuron_unit(event=neo.Event(u1_times, name="UnitB")),
    ]
    synthetic_state.cur_spike_group = 0
    synthetic_state.setStimNo(3)

    panel = ViewSettingsPanel(state=synthetic_state)
    qtbot.addWidget(panel)
    panel.show()

    mt_view = MultiTracePGView(state=synthetic_state)
    qtbot.addWidget(mt_view)
    mt_view.show()
    panel.setActiveView(mt_view)

    # 1. Verify switching across Absolute -> Diff -> Relative -> Absolute preserves widgets
    panel.combo_range_mode.setCurrentIndex(1)
    assert panel.range_stack.currentIndex() == 1
    panel.combo_range_mode.setCurrentIndex(2)
    assert panel.range_stack.currentIndex() == 2
    panel.combo_range_mode.setCurrentIndex(0)
    assert panel.range_stack.currentIndex() == 0

    # 2. Switch to Relative (unit & stimulus) mode
    panel.combo_range_mode.setCurrentIndex(2)
    assert panel.combo_rel_unit.currentData() == "tracked"
    assert panel.chk_rel_track_stim.isChecked()
    assert not panel.spin_rel_stim.isEnabled()
    assert panel.spin_rel_stim.value() == 3

    # Apply relative limits around tracked unit (Unit 0 @ stim 3 -> X=200, Y=3)
    panel.spin_x_rel_min.setValue(-50.0)
    panel.spin_x_rel_max.setValue(50.0)
    panel.spin_y_rel_min.setValue(-1.0)
    panel.spin_y_rel_max.setValue(2.0)
    panel.btn_apply_limits.click()

    (xmin, xmax), (ymin, ymax) = mt_view.get_view_range()
    assert np.isclose(xmin, 150.0, atol=1.0)
    assert np.isclose(xmax, 250.0, atol=1.0)
    assert np.isclose(ymin, 2.0, atol=0.5)
    assert np.isclose(ymax, 5.0, atol=0.5)

    # 3. Select explicit Unit 1 and explicit Stimulus 5 (X=450, Y=5)
    panel.chk_rel_track_stim.setChecked(False)
    assert panel.spin_rel_stim.isEnabled()
    idx_u1 = next(
        i for i in range(panel.combo_rel_unit.count())
        if panel.combo_rel_unit.itemData(i) == 1
    )
    panel.combo_rel_unit.setCurrentIndex(idx_u1)
    panel.spin_rel_stim.setValue(5)
    panel.spin_x_rel_min.setValue(-30.0)
    panel.spin_x_rel_max.setValue(30.0)
    panel.spin_y_rel_min.setValue(-2.0)
    panel.spin_y_rel_max.setValue(2.0)
    panel.btn_apply_limits.click()

    (xmin, xmax), (ymin, ymax) = mt_view.get_view_range()
    assert np.isclose(xmin, 420.0, atol=1.0)
    assert np.isclose(xmax, 480.0, atol=1.0)
    assert np.isclose(ymin, 3.0, atol=0.5)
    assert np.isclose(ymax, 7.0, atol=0.5)

    # 4. Nearest-sweep fallback: Unit 1 has no spike at stim 4 (nearest is 3 -> 400 or 5 -> 450)
    panel.spin_rel_stim.setValue(6)  # nearest spike is stim 5 (sample 450)
    panel.btn_apply_limits.click()
    (xmin, xmax), (ymin, ymax) = mt_view.get_view_range()
    assert np.isclose(xmin, 420.0, atol=1.0)
    assert np.isclose(xmax, 480.0, atol=1.0)
    assert np.isclose(ymin, 4.0, atol=0.5)
    assert np.isclose(ymax, 8.0, atol=0.5)
    assert "nearest stim 5" in panel.lbl_rel_ref.text()

    # 5. Auto-follow tracked unit & tracked stimulus changes
    panel.combo_rel_unit.setCurrentIndex(0)  # (Tracked / Active Unit)
    panel.chk_rel_track_stim.setChecked(True)
    panel.spin_x_rel_min.setValue(-40.0)
    panel.spin_x_rel_max.setValue(40.0)
    panel.spin_y_rel_min.setValue(-1.0)
    panel.spin_y_rel_max.setValue(1.0)
    panel.chk_rel_follow.setChecked(True)

    # Change tracked stimulus to 5 (Unit 0 @ stim 5 -> X=220, Y=5)
    synthetic_state.setStimNo(5)
    (xmin, xmax), (ymin, ymax) = mt_view.get_view_range()
    assert np.isclose(xmin, 180.0, atol=1.0)
    assert np.isclose(xmax, 260.0, atol=1.0)
    assert np.isclose(ymin, 4.0, atol=0.5)
    assert np.isclose(ymax, 6.0, atol=0.5)

    # Switch tracked/active unit to Unit 1 (Unit 1 @ stim 5 -> X=450, Y=5)
    synthetic_state.cur_spike_group = 1
    synthetic_state.onActiveUnitChanged.emit(1)
    (xmin, xmax), (ymin, ymax) = mt_view.get_view_range()
    assert np.isclose(xmin, 410.0, atol=1.0)
    assert np.isclose(xmax, 490.0, atol=1.0)
    assert np.isclose(ymin, 4.0, atol=0.5)
    assert np.isclose(ymax, 6.0, atol=0.5)

    # 6. Seconds-based X view (SingleTracePGView): X ref is in seconds, Y ref is 0
    st_view = SingleTracePGView(state=synthetic_state)
    qtbot.addWidget(st_view)
    st_view.show()
    panel.chk_rel_follow.setChecked(False)
    panel.setActiveView(st_view)
    panel.spin_x_rel_min.setValue(-0.005)
    panel.spin_x_rel_max.setValue(0.005)
    panel.spin_y_rel_min.setValue(-2.0)
    panel.spin_y_rel_max.setValue(2.0)
    panel.btn_apply_limits.click()

    expected_x_s = 450.0 / sr_hz
    (xmin, xmax), (ymin, ymax) = st_view.get_view_range()
    assert np.isclose(xmin, expected_x_s - 0.005, atol=1e-3)
    assert np.isclose(xmax, expected_x_s + 0.005, atol=1e-3)
    assert np.isclose(ymin, -2.0, atol=0.2)
    assert np.isclose(ymax, 2.0, atol=0.2)


def test_view_settings_panel_relative_anchors_and_nav_enhancements(qtbot, synthetic_state):
    """
    Test unit-relative anchor modes (most_recent, mean, minmax), X unit conversion (ms <-> samples),
    per-axis apply & auto-range, symmetric +/- toggles, presets, Fit Unit, zoom Back/Forward
    history, and per-view config memory / settings persistence.
    """
    import neo
    import quantities as pq
    from spikespy.ViewerState import tracked_neuron_unit
    from spikespy.shared_viewport import get_sampling_rate_hz

    sr_hz = get_sampling_rate_hz(synthetic_state)
    stim_s = synthetic_state.event_signal.rescale(pq.s).magnitude

    # Unit 0 has 3 spikes: stim 2 -> 100 samp, stim 4 -> 200 samp, stim 7 -> 300 samp
    # mean = 200, min = 100, max = 300, most_recent = 300 (@ stim 7)
    u0_times = (
        np.array(
            [
                stim_s[2] + 100.0 / sr_hz,
                stim_s[4] + 200.0 / sr_hz,
                stim_s[7] + 300.0 / sr_hz,
            ]
        )
        * pq.s
    )
    synthetic_state.spike_groups = [
        tracked_neuron_unit(event=neo.Event(u0_times, name="UnitAnchor")),
    ]
    synthetic_state.cur_spike_group = 0
    synthetic_state.setStimNo(2)

    panel = ViewSettingsPanel(state=synthetic_state)
    qtbot.addWidget(panel)
    panel.show()

    mt_view = MultiTracePGView(state=synthetic_state)
    qtbot.addWidget(mt_view)
    mt_view.show()
    panel.setActiveView(mt_view)

    # Dynamic unit suffixes for MultiTracePGView (samples & sweeps)
    assert panel.spin_xlim_min.suffix() == " samp"
    assert panel.spin_ylim_min.suffix() == " sw"

    panel.combo_range_mode.setCurrentIndex(2)  # Relative

    def _select_anchor(anchor_key: str):
        idx = next(
            i
            for i in range(panel.combo_rel_anchor.count())
            if panel.combo_rel_anchor.itemData(i) == anchor_key
        )
        panel.combo_rel_anchor.setCurrentIndex(idx)

    # 1. Most Recent Event anchor (sample 300 @ stim 7, while current stim is 2)
    panel.spin_x_rel_min.setValue(-25.0)
    panel.spin_x_rel_max.setValue(25.0)
    panel.spin_y_rel_min.setValue(-1.0)
    panel.spin_y_rel_max.setValue(1.0)
    _select_anchor("most_recent")
    (xmin, xmax), (ymin, ymax) = mt_view.get_view_range()
    assert np.isclose(xmin, 275.0, atol=1.0)
    assert np.isclose(xmax, 325.0, atol=1.0)
    assert np.isclose(ymin, 1.0, atol=0.5)
    assert np.isclose(ymax, 3.0, atol=0.5)
    assert "latest @ stim 7" in panel.lbl_rel_ref.text()

    # 2. Mean anchor (mean = 200 samples)
    _select_anchor("mean")
    (xmin, xmax), _ = mt_view.get_view_range()
    assert np.isclose(xmin, 175.0, atol=1.0)
    assert np.isclose(xmax, 225.0, atol=1.0)
    assert "mean of 3" in panel.lbl_rel_ref.text()

    # 3. Min / Max bounds anchor (min=100, max=300; offsets -25..+25 -> 75..325)
    _select_anchor("minmax")
    (xmin, xmax), _ = mt_view.get_view_range()
    assert np.isclose(xmin, 75.0, atol=1.0)
    assert np.isclose(xmax, 325.0, atol=1.0)
    assert "min..max of 3" in panel.lbl_rel_ref.text()

    # 4. X Units conversion: switch to ms and apply +/-5ms preset around Mean (200 samp)
    _select_anchor("mean")
    ms_idx = next(
        i for i in range(panel.combo_x_unit.count()) if panel.combo_x_unit.itemData(i) == "ms"
    )
    panel.combo_x_unit.setCurrentIndex(ms_idx)
    assert panel.spin_x_rel_min.suffix() == " ms"
    panel.btn_preset_5ms.click()
    half_samp = 0.005 * sr_hz
    (xmin, xmax), _ = mt_view.get_view_range()
    assert np.isclose(xmin, 200.0 - half_samp, atol=1.5)
    assert np.isclose(xmax, 200.0 + half_samp, atol=1.5)

    # 5. Per-axis apply: uncheck Y so applying X offset leaves Y unchanged
    _, (y_before_min, y_before_max) = mt_view.get_view_range()
    panel.chk_rel_apply_y.setChecked(False)
    panel.spin_x_rel_min.setValue(-2.0)
    panel.spin_x_rel_max.setValue(2.0)
    panel.btn_apply_limits.click()
    (xmin, xmax), (y_after_min, y_after_max) = mt_view.get_view_range()
    assert np.isclose(y_after_min, y_before_min, atol=0.1)
    assert np.isclose(y_after_max, y_before_max, atol=0.1)
    assert np.isclose(xmax - xmin, 0.004 * sr_hz, atol=2.0)
    panel.chk_rel_apply_y.setChecked(True)

    # 6. Symmetric +/- toggle mirrors max -> -max
    panel.chk_rel_sym_x.setChecked(True)
    assert not panel.spin_x_rel_min.isEnabled()
    panel.spin_x_rel_max.setValue(3.0)
    panel._on_rel_max_edited_x()
    assert np.isclose(panel.spin_x_rel_min.value(), -3.0, atol=1e-3)
    panel.chk_rel_sym_x.setChecked(False)

    # 7. Fit Unit covers all spikes (100..300 samp, sweeps 2..7) with padding
    panel.btn_fit_unit.click()
    (xmin, xmax), (ymin, ymax) = mt_view.get_view_range()
    assert xmin < 100.0 and xmax > 300.0
    assert ymin <= 2.0 and ymax >= 7.0

    # 8. Zoom Back / Forward history
    assert panel.btn_nav_back.isEnabled()
    fit_x = (xmin, xmax)
    panel.btn_nav_back.click()
    back_x, _ = mt_view.get_view_range()
    assert not np.allclose(back_x, fit_x)
    assert panel.btn_nav_forward.isEnabled()
    panel.btn_nav_forward.click()
    fwd_x, _ = mt_view.get_view_range()
    assert np.allclose(fwd_x, fit_x, atol=1.0)

    # 9. Per-axis Auto X leaves Y untouched
    panel.combo_range_mode.setCurrentIndex(0)
    panel.combo_x_unit.setCurrentIndex(0)  # Native
    panel.spin_xlim_min.setValue(120.0)
    panel.spin_xlim_max.setValue(180.0)
    panel.spin_ylim_min.setValue(2.0)
    panel.spin_ylim_max.setValue(5.0)
    panel.btn_apply_limits.click()
    panel.btn_auto_x.click()
    (ax_min, ax_max), (ay_min, ay_max) = mt_view.get_view_range()
    assert (ax_max - ax_min) > 100.0
    assert np.isclose(ay_min, 2.0, atol=0.5)
    assert np.isclose(ay_max, 5.0, atol=0.5)

    # 10. Per-view nav config memory + get_settings/set_settings persistence
    panel.combo_range_mode.setCurrentIndex(2)
    _select_anchor("minmax")
    st_view = SingleTracePGView(state=synthetic_state)
    qtbot.addWidget(st_view)
    st_view.show()
    panel.setActiveView(st_view)
    assert panel.spin_xlim_min.suffix() == " s"
    assert panel.spin_ylim_min.suffix() == " mV"
    panel.combo_range_mode.setCurrentIndex(0)

    # Switch back to mt_view -> restores Relative + minmax
    panel.setActiveView(mt_view)
    assert panel.combo_range_mode.currentIndex() == 2
    assert panel.combo_rel_anchor.currentData() == "minmax"

    # Settings round-trip
    saved = panel.get_settings()
    assert saved["navigation"]["range_mode"] == 2
    assert saved["navigation"]["rel_anchor"] == "minmax"
    panel2 = ViewSettingsPanel(state=synthetic_state)
    qtbot.addWidget(panel2)
    panel2.set_settings(saved)
    assert panel2.combo_range_mode.currentIndex() == 2
    assert panel2.combo_rel_anchor.currentData() == "minmax"

    # 11. Scaling & Colour Scale sub-group lives in grp_navigation and adapts to active view
    panel.set_settings_page("nav")
    panel.setActiveView(mt_view)
    assert panel.grp_navigation.isVisible()
    assert panel.grp_nav_scaling.isVisible()
    assert panel.nav_mt_scaling_widget.isVisible()
    assert not panel.nav_fix_scaling_widget.isVisible()
    assert not panel.nav_st_scaling_widget.isVisible()

    panel.setActiveView(st_view)
    assert panel.grp_nav_scaling.isVisible()
    assert panel.nav_st_scaling_widget.isVisible()
    assert not panel.nav_mt_scaling_widget.isVisible()

    fix_view = MultiTraceFixedPGView(state=synthetic_state)
    qtbot.addWidget(fix_view)
    fix_view.show()
    panel.setActiveView(fix_view)
    assert panel.grp_nav_scaling.isVisible()
    assert panel.nav_fix_scaling_widget.isVisible()
    assert not panel.nav_mt_scaling_widget.isVisible()
    assert not panel.nav_st_scaling_widget.isVisible()



