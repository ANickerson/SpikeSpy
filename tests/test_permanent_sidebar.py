import numpy as np
import quantities as pq
import neo
import pytest

from spikespy.ActiveUnitInfoView import ActiveUnitInfoView
from spikespy.NeoSettingsView import NeoSettingsView
from spikespy.SharedChannelPanel import SharedChannelPanel
from spikespy.SpikeSpy import MdiView
from spikespy.ViewerState import ViewerState
from spikespy.ViewSettingsPanel import ViewSettingsPanel
from spikespy.helpers import notify_view_selected


@pytest.fixture
def sidebar_state():
    sr = 1000.0 * pq.Hz
    sig = neo.AnalogSignal(
        np.random.randn(2000, 2) * pq.uV,
        sampling_rate=sr,
        t_start=0.0 * pq.s,
        name="ch0",
    )
    ev = neo.Event(times=np.array([0.2, 0.7, 1.2]) * pq.s, name="stim")
    seg = neo.Segment(name="test_seg")
    seg.analogsignals.append(sig)
    seg.events.append(ev)
    state = ViewerState()
    state.segment = seg
    state.set_data(analog_signal=sig, event_signal=ev)
    return state


def test_vscode_sidebar_initial_state(qtbot, sidebar_state):
    mdi = MdiView(state=sidebar_state, check_updates=False)
    qtbot.addWidget(mdi)
    mdi.show()
    qtbot.wait(20)

    # Expanded by default with all 6 permanent panels in the dedicated ActivitySidebar
    assert mdi.is_sidebar_collapsed() is False
    assert mdi.sidebar.count() == 6
    assert mdi.sidebar.active_panel_id() == "view_settings"
    assert mdi.sidebar.active_widget() is mdi.settings_panel

    widget_types = [type(w) for w in mdi.sidebar.panel_widgets()]
    assert widget_types == [
        ViewSettingsPanel,
        ViewSettingsPanel,
        ViewSettingsPanel,
        ViewSettingsPanel,
        ActiveUnitInfoView,
        SharedChannelPanel,
    ]
    assert [sp.current_page for sp in mdi._sidebar_settings_panels] == [
        "view",
        "channels",
        "nav",
        "stream",
    ]
    for sp in mdi._sidebar_settings_panels:
        assert sp.page_bar.isVisible() is False
    assert mdi.stream_settings_panel.header_frame.isVisible() is False

    # Dedicated sidebar lives outside QtAds dock_manager
    assert len(mdi.dock_manager.dockWidgets()) == 0


def test_vscode_sidebar_survives_closing_all_windows(qtbot, sidebar_state):
    mdi = MdiView(state=sidebar_state, check_updates=False)
    qtbot.addWidget(mdi)
    mdi.show()
    qtbot.wait(20)

    mdi.newWindow("MultiTrace")
    mdi.newWindow("SingleTraceView")
    qtbot.wait(20)

    mdi.clear_dock_area()
    qtbot.wait(20)
    assert len(mdi.dock_manager.dockWidgets()) == 0
    assert mdi.sidebar.count() == 6
    assert mdi.is_sidebar_collapsed() is False


def test_vscode_sidebar_collapse_expand_and_no_raise_on_focus(qtbot, sidebar_state):
    mdi = MdiView(state=sidebar_state, check_updates=False)
    qtbot.addWidget(mdi)
    mdi.show()
    qtbot.wait(20)

    mt = mdi.newWindow("MultiTrace")
    st = mdi.newWindow("SingleTraceView")
    qtbot.wait(20)

    # Switch to Active Unit Info tab in sidebar
    mdi.open_or_show_active_unit_info()
    assert mdi.sidebar.active_panel_id() == "active_unit_info"

    # Focusing/selecting a workspace view updates settings silently WITHOUT bringing View Settings to front
    notify_view_selected(st)
    qtbot.wait(20)
    assert mdi.settings_panel.active_view is st
    assert mdi.channels_settings_panel.active_view is st
    assert mdi.nav_settings_panel.active_view is st
    assert mdi.sidebar.active_panel_id() == "active_unit_info"

    # Clicking the already-active Activity Bar icon collapses the sidebar (VS Code behavior)
    active_btn = mdi.sidebar.get_entry("active_unit_info").button
    active_btn.click()
    assert mdi.is_sidebar_collapsed() is True
    assert mdi.sidebar.sidebar_pane.isVisible() is False

    # Focusing another view while collapsed still updates settings without un-collapsing or switching tabs
    notify_view_selected(mt, ensure_panel_visible=True)
    qtbot.wait(20)
    assert mdi.settings_panel.active_view is mt
    assert mdi.is_sidebar_collapsed() is True
    assert mdi.sidebar.active_panel_id() == "active_unit_info"

    # Clicking another Activity Bar icon expands and activates that panel
    mdi.sidebar.get_entry("channels").button.click()
    assert mdi.is_sidebar_collapsed() is False
    assert mdi.sidebar.active_panel_id() == "channels"

    # Toggle collapse via shortcut/helper works too
    assert mdi.toggle_sidebar_collapsed() is True
    assert mdi.toggle_sidebar_collapsed() is False


def test_vscode_sidebar_add_remove_and_popout_panels(qtbot, sidebar_state):
    mdi = MdiView(state=sidebar_state, check_updates=False)
    qtbot.addWidget(mdi)
    mdi.show()
    qtbot.wait(20)

    # '+' menu populates addable panels
    mdi.sidebar._on_add_menu_about_to_show()
    menu_texts = [a.text() for a in mdi.sidebar.add_panel_menu.actions() if not a.isSeparator()]
    assert any("Spike Proposal Config" in t for t in menu_texts)
    assert any("Pinned View Settings" in t for t in menu_texts)

    # Adding a panel adds an Activity Bar entry and activates it
    added = mdi.add_panel_to_sidebar("SpikeGroupTable", title="Spike Groups", icon_text="📋")
    assert added is not None
    assert mdi.sidebar.count() == 7
    custom_id = mdi.sidebar.active_panel_id()
    assert custom_id.startswith("custom_SpikeGroupTable_")
    assert mdi.sidebar.active_widget() is added

    # Permanent panels cannot be removed by remove_panel()
    assert mdi.sidebar.remove_panel("view_settings") is None
    assert mdi.sidebar.count() == 7

    # Popping out moves the custom panel to the main dock workspace
    mdi.sidebar._popout_panel(custom_id)
    assert mdi.sidebar.count() == 6
    assert any(dw.widget() is added for dw in mdi.dock_manager.dockWidgets())


def test_vscode_sidebar_open_helpers_and_layouts_no_duplicates(qtbot, sidebar_state):
    mdi = MdiView(state=sidebar_state, check_updates=False)
    qtbot.addWidget(mdi)
    mdi.show()
    qtbot.wait(20)

    assert mdi.open_or_show_view_settings_panel() is mdi.settings_panel
    assert mdi.open_or_show_channels_settings_panel() is mdi.channels_settings_panel
    assert mdi.open_or_show_nav_settings_panel() is mdi.nav_settings_panel
    assert mdi.open_or_show_stream_settings_panel() is mdi.stream_settings_panel
    assert mdi.open_or_show_active_unit_info() is mdi.active_unit_info_panel
    assert mdi.open_or_show_shared_channel_panel() is mdi.shared_channel_panel
    # Recording Settings now redirects to the unified Recording & Stream panel
    assert mdi.open_or_show_neo_settings() is mdi.stream_settings_panel

    # Layouts reuse dedicated sidebar panels instead of duplicating them in dock_manager
    mdi.apply_default_layout("Shared Channel Group Suite")
    qtbot.wait(20)
    assert mdi.sidebar.get_panel("shared_channels") is mdi.shared_channel_panel
    assert not any(
        isinstance(dw.widget(), SharedChannelPanel)
        for dw in mdi.dock_manager.dockWidgetsMap().values()
    )

    mdi.apply_default_layout("Live Tracking Layout (Protocol Execution)")
    qtbot.wait(20)
    assert mdi.sidebar.get_panel("active_unit_info") is mdi.active_unit_info_panel
    assert not any(
        isinstance(dw.widget(), ActiveUnitInfoView)
        for dw in mdi.dock_manager.dockWidgetsMap().values()
    )

    # Named perspective save & load preserves dedicated sidebar without duplicates
    mdi.save_perspective_as("SidebarTestPerspective")
    mdi.clear_dock_area()
    assert mdi.load_perspective("SidebarTestPerspective") is True
    qtbot.wait(20)
    assert mdi.sidebar.count() == 6


def test_unified_recording_and_stream_panel_controls(qtbot):
    sr = 1000.0 * pq.Hz
    sig0 = neo.AnalogSignal(
        np.random.randn(2000, 1) * pq.uV, sampling_rate=sr, t_start=0.0 * pq.s, name="ch0"
    )
    sig1 = neo.AnalogSignal(
        np.random.randn(2000, 1) * pq.uV, sampling_rate=sr, t_start=0.0 * pq.s, name="ch1"
    )
    ev0 = neo.Event(times=np.array([0.2, 0.7, 1.2]) * pq.s, name="stim_a")
    ev1 = neo.Event(times=np.array([0.3, 0.8]) * pq.s, name="stim_b")
    seg = neo.Segment(name="multi_seg")
    seg.analogsignals.extend([sig0, sig1])
    seg.events.extend([ev0, ev1])

    state = ViewerState()
    state.set_data(analog_signal=sig0, event_signal=ev0, segment=seg)

    mdi = MdiView(state=state, check_updates=False)
    qtbot.addWidget(mdi)
    mdi.show()
    qtbot.wait(20)

    rec_panel = mdi.stream_settings_panel
    chan_panel = mdi.channels_settings_panel

    # Default Analog Channel & Event Channel combos are populated and synced
    assert rec_panel.combo_recording_analog.count() == 2
    assert rec_panel.combo_recording_analog.currentText() == "ch0"
    assert rec_panel.combo_recording_event.count() >= 2
    assert rec_panel.combo_recording_event.currentText() == "stim_a"

    # Switching analog channel via unified panel updates state
    idx_ch1 = rec_panel.combo_recording_analog.findText("ch1")
    rec_panel.combo_recording_analog.setCurrentIndex(idx_ch1)
    assert state.analog_signal.name == "ch1"

    # Switching channel via state updates combo
    state.set_active_channel("ch0")
    assert rec_panel.combo_recording_analog.currentText() == "ch0"

    # Switching event channel via unified panel updates state
    idx_ev1 = rec_panel.combo_recording_event.findText("stim_b")
    rec_panel.combo_recording_event.setCurrentIndex(idx_ev1)
    assert state.event_signal is ev1

    # Unified Sweep Window updates both state.window_size and live_config["window_ms"]
    rec_panel.spin_stream_window_ms.setValue(1200.0)
    assert float(state.window_size.rescale(pq.ms).magnitude) == pytest.approx(1200.0)
    assert float(state.live_config["window_ms"]) == pytest.approx(1200.0)

    # Programmatic state.set_window_size syncs back into the unified spinbox
    state.set_window_size(750)
    assert rec_panel.spin_stream_window_ms.value() == pytest.approx(750.0)

    # Auto-switch to unit's channel now lives in the Channels sidebar panel
    assert state.auto_switch_unit_channel is False
    chan_panel.chk_auto_unit_chan.setChecked(True)
    assert state.auto_switch_unit_channel is True

    # Offline mode adapts sidebar tab icon/title and hides live-only sub-groups
    state.set_offline_mode(True)
    qtbot.wait(20)
    entry = mdi.sidebar.get_entry("stream")
    assert entry.title == "Recording Settings"
    assert entry.button.text() == "📼"
    assert rec_panel.grp_recording_dataset.isHidden() is False
    assert rec_panel.grp_stream_conn.isHidden() is True

