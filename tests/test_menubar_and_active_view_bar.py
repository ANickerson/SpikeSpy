import numpy as np
import neo
import quantities as pq

from spikespy.SpikeSpy import MdiView
from spikespy.ViewerState import ViewerState
from spikespy.helpers import notify_view_selected


def _make_state(n_sweeps: int = 4) -> ViewerState:
    rng = np.random.default_rng(42)
    fs = 1000.0
    n_samples = 500
    seg = neo.Segment()
    data = rng.standard_normal(n_samples * n_sweeps).astype(np.float32) * 10.0
    sig = neo.AnalogSignal(data, units=pq.uV, sampling_rate=fs * pq.Hz, name="Ch0")
    seg.analogsignals.append(sig)
    evt = neo.Event(times=np.arange(n_sweeps) * 0.5 * pq.s, name="Stim")
    seg.events.append(evt)
    state = ViewerState()
    state.segment = seg
    state.set_data(analog_signal=sig, event_signal=evt)
    return state


def test_top_menubar_structure_and_legacy_perspectives_removed(qtbot):
    state = _make_state()
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)

    menubar_actions = mdi.menubar.actions()
    top_menu_names = [act.text().replace("&", "") for act in menubar_actions]
    for expected in ("File", "Edit", "Panels", "Layouts", "Channels", "Markers", "View", "Help"):
        assert expected in top_menu_names

    # Legacy perspectives removed from Edit menu and MdiView
    edit_labels = [a.text().lower() for a in mdi.edit_menu.actions()]
    assert "save perspective" not in edit_labels
    assert "load perspective" not in edit_labels
    assert not hasattr(mdi, "savePerspectives")
    assert not hasattr(mdi, "loadPerspectives")

    # Add Panel & Layouts moved off main toolbar into top menu bar
    assert not hasattr(mdi, "btn_add_panel")
    assert not hasattr(mdi, "btn_layouts")
    assert mdi.panels_menu.menuAction() in menubar_actions
    assert mdi.layouts_menu.menuAction() in menubar_actions

    # Markers mirrored in both toolbar button and top menu bar
    assert hasattr(mdi, "btn_add_marker")
    tb_marker_labels = [a.text() for a in mdi.btn_add_marker.menu().actions() if not a.isSeparator()]
    mb_marker_labels = [a.text() for a in mdi.markers_menu.actions() if not a.isSeparator()]
    assert tb_marker_labels == mb_marker_labels

    # Jump to Marker populates in both menus
    mdi.add_quick_protocol_marker("Baseline")
    mdi._populate_marker_jump_menu()
    assert len(mdi._marker_jump_menus) == 2
    for jump_menu in mdi._marker_jump_menus:
        assert any("Baseline" in a.text() for a in jump_menu.actions())


def test_active_view_bar_tracks_focus_and_syncs_settings(qtbot):
    state = _make_state()
    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)

    bar = mdi.active_view_bar
    assert bar is not None
    assert mdi.act_toggle_active_view_bar.isChecked() is True

    # Focusing MultiTracePGView switches ActiveViewBar to MultiTrace controls
    mt = mdi.newWindow("MultiTrace (PyQtGraph)")
    notify_view_selected(mt, ensure_panel_visible=False)
    assert bar.active_view is mt
    assert bar.stack.currentWidget() is bar.page_multitrace

    # Changing mode in ActiveViewBar updates the view and syncs ViewSettingsPanel
    bar.combo_mt_mode.setCurrentIndex(1)  # "Lines / Traces"
    assert getattr(mt, "mode", None) == "lines"
    assert mdi.settings_panel.combo_mt_mode.currentIndex() == 1

    # Focusing SingleTracePGView switches ActiveViewBar to SingleTrace controls
    st = mdi.newWindow("SingleTrace (PyQtGraph)")
    notify_view_selected(st, ensure_panel_visible=False)
    assert bar.active_view is st
    assert bar.stack.currentWidget() is bar.page_singletrace

    bar.spin_st_maxima.setValue(12)
    assert st.select_local_maxima_width == 12
    assert mdi.settings_panel.spin_st_maxima.value() == 12

    # Toggle visibility via View menu action
    mdi.act_toggle_active_view_bar.setChecked(False)
    assert bar.isVisible() is False
    mdi.act_toggle_active_view_bar.setChecked(True)
    assert bar.isHidden() is False
