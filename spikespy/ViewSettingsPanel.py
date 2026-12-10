import logging
from typing import Any, Dict, List, Optional, Union

import PySide6
import quantities as pq
from PySide6.QtCore import QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .ActiveUnitInfoView import ActiveUnitInfoView
from .ChannelGroupBar import ChannelGroupBar, ChannelGroupEditorPane
from .ChannelPurposeView import ChannelPurposeWidget
from .MultiTracePlotManager import MultiTracePlotManager


class ViewSettingsPanel(QWidget):
    """
    Settings side panel for individual view settings that follows the focused / selected window
    rather than having a cluttered toolbar on top of each view.
    """

    settingsChanged = Signal()
    pageChanged = Signal(str)
    pinStateChanged = Signal(bool, object)

    _VALID_PAGES = ("view", "channels", "unit", "nav", "stream", "all")

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        state=None,
        initial_page: str = "view",
        pinned_view: Optional[QWidget] = None,
        show_page_bar: bool = False,
    ):
        super().__init__(parent)
        self.state = state
        self.active_view: Optional[QWidget] = None
        self._active_state_connections = []
        self._current_view_connections = []
        self._block_updates = False
        self._syncing_streaming = False
        self._show_page_bar: bool = bool(show_page_bar)
        self._current_page: str = (
            initial_page if initial_page in self._VALID_PAGES else "view"
        )
        self.is_pinned: bool = False
        self.pinned_view: Optional[QWidget] = None
        self._nav_view_configs: Dict[int, Dict[str, Any]] = {}
        self._nav_history: Dict[int, List] = {}
        self._nav_history_idx: Dict[int, int] = {}
        self._nav_restoring_history: bool = False

        self.setWindowTitle("View Settings")
        self.setMinimumWidth(240)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        # 1. Header with Selected Window Name & Target Pinning Controls
        header_frame = QFrame(self)
        self.header_frame = header_frame
        header_frame.setFrameShape(QFrame.StyledPanel)
        header_frame.setStyleSheet(
            "background: #eef2f7; border-radius: 4px; padding: 4px;"
        )
        h_layout = QVBoxLayout(header_frame)
        h_layout.setContentsMargins(4, 4, 4, 4)

        self.lbl_view_title = QLabel("<b>No View Selected</b>", header_frame)
        self.lbl_view_title.setWordWrap(True)
        h_layout.addWidget(self.lbl_view_title)

        self.lbl_view_sub = QLabel(
            "Click any view window to edit its settings.", header_frame
        )
        self.lbl_view_sub.setStyleSheet("color: #666; font-size: 11px;")
        h_layout.addWidget(self.lbl_view_sub)

        target_row = QHBoxLayout()
        target_row.setContentsMargins(0, 2, 0, 2)
        target_row.setSpacing(4)

        self.combo_target_view = QComboBox(header_frame)
        self.combo_target_view.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_target_view.setMinimumContentsLength(10)
        self.combo_target_view.setToolTip(
            "Choose 'Follow Focused View' or select a specific view window to pin this settings panel to it."
        )
        self.combo_target_view.currentIndexChanged.connect(
            self._on_target_combo_changed
        )
        target_row.addWidget(self.combo_target_view, 1)

        self.btn_pin_view = QToolButton(header_frame)
        self.btn_pin_view.setText("📌")
        self.btn_pin_view.setCheckable(True)
        self.btn_pin_view.setToolTip(
            "Pin / lock this settings panel to a specific view window instead of following focus"
        )
        self.btn_pin_view.toggled.connect(self._on_pin_toggled)
        target_row.addWidget(self.btn_pin_view)

        self.btn_spawn_pinned = QToolButton(header_frame)
        self.btn_spawn_pinned.setText("🗗")
        self.btn_spawn_pinned.setToolTip(
            "Open a new dockable settings panel pinned to the current view or split out the current page"
        )
        self.btn_spawn_pinned.clicked.connect(self._on_spawn_pinned_clicked)
        target_row.addWidget(self.btn_spawn_pinned)

        h_layout.addLayout(target_row)

        self.chk_hide_top_bars = QCheckBox("Remove Top Bars from Views", header_frame)
        self.chk_hide_top_bars.setToolTip(
            "Globally remove top bars from views so settings are controlled exclusively from this properties pane."
        )
        if self.state is not None:
            self.chk_hide_top_bars.setChecked(
                getattr(self.state, "hide_view_top_bars", False)
            )
        self.chk_hide_top_bars.toggled.connect(self._on_hide_top_bars_toggled)
        h_layout.addWidget(self.chk_hide_top_bars)

        main_layout.addWidget(header_frame)

        # 1a. Paginated Settings Group Buttons
        self.page_bar = QFrame(self)
        self.page_bar.setFrameShape(QFrame.NoFrame)
        page_bar_layout = QHBoxLayout(self.page_bar)
        page_bar_layout.setContentsMargins(0, 0, 0, 0)
        page_bar_layout.setSpacing(2)

        self.page_button_group = QButtonGroup(self)
        self.page_button_group.setExclusive(True)
        self.page_buttons: Dict[str, QAbstractButton] = {}

        page_specs = [
            ("view", "btn_page_view", "📊 View", "View & Plot Settings (Ctrl+1)", "Ctrl+1"),
            ("channels", "btn_page_channels", "🔀 Channels", "Channel & Unit Selection (Ctrl+2)", "Ctrl+2"),
            ("unit", "btn_page_unit", "🎯 Unit", "Active Unit Info & Auto-Tracking (Ctrl+3)", "Ctrl+3"),
            ("nav", "btn_page_nav", "🧭 Nav", "Plot Navigation & Axis Limits (Ctrl+4)", "Ctrl+4"),
            ("stream", "btn_page_stream", "📡 Rec/Stream", "Recording, Sweep & Live Stream Settings (Ctrl+5)", "Ctrl+5"),
            ("all", "btn_page_all", "☰ All", "Show All Settings Groups Together", None),
        ]

        btn_style = (
            "QToolButton { padding: 2px 3px; font-size: 11px; border: 1px solid #cbd5e1; border-radius: 3px; background: #f8fafc; }"
            "QToolButton:checked { background: #2563eb; color: white; border-color: #1d4ed8; font-weight: bold; }"
        )
        self._page_shortcuts: List[QShortcut] = []
        for page_key, attr_name, label, tip, shortcut_seq in page_specs:
            btn = QToolButton(self.page_bar)
            btn.setText(label)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.setStyleSheet(btn_style)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setContextMenuPolicy(Qt.CustomContextMenu)
            btn.clicked.connect(
                lambda _checked=False, k=page_key: self.set_settings_page(k)
            )
            btn.customContextMenuRequested.connect(
                lambda pos, k=page_key, b=btn: self._show_page_button_context_menu(
                    k, b, pos
                )
            )
            self.page_button_group.addButton(btn)
            self.page_buttons[page_key] = btn
            setattr(self, attr_name, btn)
            page_bar_layout.addWidget(btn)
            if shortcut_seq is not None:
                sc = QShortcut(
                    QKeySequence(shortcut_seq),
                    self,
                    context=Qt.WidgetWithChildrenShortcut,
                )
                sc.activated.connect(
                    lambda k=page_key: self.set_settings_page(k)
                )
                self._page_shortcuts.append(sc)

        main_layout.addWidget(self.page_bar)
        self.page_bar.setVisible(self._show_page_bar)
        self._update_subpanel_chrome()

        # 2. Scroll area containing paginated settings editors
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)

        self.container_widget = QWidget()
        self.container_layout = QVBoxLayout(self.container_widget)
        self.container_layout.setContentsMargins(0, 0, 0, 0)
        self.container_layout.setSpacing(8)

        # 2a. Channel & Unit Selector for Selected Window
        self.grp_unit_selector = QGroupBox("Channel & Unit Selection", self)
        self.grp_channel_selector = self.grp_unit_selector
        grp_layout = QVBoxLayout(self.grp_unit_selector)
        grp_layout.setContentsMargins(6, 4, 6, 4)
        grp_layout.setSpacing(4)

        # Unit selection row
        row_unit = QHBoxLayout()
        row_unit.addWidget(QLabel("Unit:"))
        self.combo_unit = QComboBox(self.grp_unit_selector)
        self.combo_unit.setToolTip(
            "Select target unit group for the active window.\n"
            "When inside a channel group, changing this affects all views in the group."
        )
        self.combo_unit.currentIndexChanged.connect(self._on_unit_selection_changed)
        row_unit.addWidget(self.combo_unit, 1)
        grp_layout.addLayout(row_unit)

        # Channel / Group selection row + Settings Button
        row_chan = QHBoxLayout()
        row_chan.addWidget(QLabel("Channel:"))
        self.combo_channel = QComboBox(self.grp_unit_selector)
        self.combo_channel.setToolTip(
            "Select channel or channel group:\n"
            "- Auto (Active Channel): follow global active recording channel\n"
            "- Unit Assigned Channels: primary & neighbor channels configured for the unit\n"
            "- Unit Detected Channels: channels dynamically detected from the unit's footprint\n"
            "- Auto (Live Stream Input): track incoming live streaming channels\n"
            "- [Group] ...: use a saved channel group\n"
            "- Individual Channel: pick a specific channel"
        )
        self.combo_channel.currentIndexChanged.connect(self._on_channel_selection_changed)
        row_chan.addWidget(self.combo_channel, 1)

        self.btn_channel_settings = QToolButton(self.grp_unit_selector)
        self.btn_channel_settings.setText("⚙")
        self.btn_channel_settings.setCheckable(True)
        self.btn_channel_settings.setToolTip("Open / toggle Channel Groups editor pane")
        self.btn_channel_settings.toggled.connect(self._on_toggle_channel_groups_editor)
        row_chan.addWidget(self.btn_channel_settings)
        grp_layout.addLayout(row_chan)

        # Follow Live Events and Sync Visuals checkboxes row
        row_live = QHBoxLayout()
        self.chk_follow_events = QCheckBox("📡 Follow Live Events", self.grp_unit_selector)
        self.chk_follow_events.setToolTip(
            "Follow live new events (keep event index in sync with latest). Shortcut: Ctrl+L"
        )
        self.chk_follow_events.toggled.connect(self._on_follow_events_toggled)
        row_live.addWidget(self.chk_follow_events)

        self.chk_sync_group_visuals = QCheckBox("🔗 Sync Visuals Across Group", self.grp_unit_selector)
        self.chk_sync_group_visuals.setChecked(True)
        self.chk_sync_group_visuals.setToolTip(
            "Broadcast visual setting changes (scale mode, color scale, trace scale, X range) "
            "to sibling views in the same channel group container or shared channel set."
        )
        row_live.addWidget(self.chk_sync_group_visuals)
        grp_layout.addLayout(row_live)

        self.chk_auto_unit_chan = QCheckBox("Auto-switch to unit's channel", self.grp_unit_selector)
        self.chk_auto_unit_chan.setToolTip(
            "Automatically switch the global default analog channel to a unit's assigned channel "
            "when selecting that unit."
        )
        self.chk_auto_unit_chan.toggled.connect(self._on_auto_unit_chan_toggled)
        grp_layout.addWidget(self.chk_auto_unit_chan)

        # Compatibility controls kept hidden in layout (so existing tests or callers can still use them)
        row_opts = QHBoxLayout()
        self.chk_multichannel = QCheckBox("Multi-Ch", self.grp_unit_selector)
        self.chk_multichannel.setToolTip("Display or integrate all channels in the selected group/unit")
        self.chk_multichannel.toggled.connect(self._on_multichannel_toggled)
        self.chk_multichannel.setVisible(False)
        row_opts.addWidget(self.chk_multichannel)

        self.btn_shift_prev = QPushButton("<", self.grp_unit_selector)
        self.btn_shift_prev.setFixedWidth(24)
        self.btn_shift_prev.clicked.connect(lambda: self._shift_channel_group(-1))
        self.btn_shift_prev.setVisible(False)
        row_opts.addWidget(self.btn_shift_prev)

        self.btn_shift_next = QPushButton(">", self.grp_unit_selector)
        self.btn_shift_next.setFixedWidth(24)
        self.btn_shift_next.clicked.connect(lambda: self._shift_channel_group(1))
        self.btn_shift_next.setVisible(False)
        row_opts.addWidget(self.btn_shift_next)

        self.btn_group_menu = QToolButton(self.grp_unit_selector)
        self.btn_group_menu.setText("Group ▾")
        self.btn_group_menu.setPopupMode(QToolButton.InstantPopup)
        self._build_panel_group_menu()
        self.btn_group_menu.setVisible(False)
        row_opts.addWidget(self.btn_group_menu)
        grp_layout.addLayout(row_opts)

        # Collapsible Channel Groups Editor Pane
        self.channel_groups_editor = ChannelGroupEditorPane(parent=self, state=self.state)
        self.channel_groups_editor.setVisible(False)
        self.channel_groups_editor.groupsChanged.connect(self._on_editor_groups_changed)
        grp_layout.addWidget(self.channel_groups_editor)

        self.container_layout.addWidget(self.grp_unit_selector)

        # Keyboard shortcut for toggling following live events
        self.shortcut_toggle_live_events = QShortcut(
            QKeySequence("Ctrl+L"), self, context=Qt.WidgetWithChildrenShortcut
        )
        self.shortcut_toggle_live_events.activated.connect(self.toggle_follow_live_events)

        # Compact Active Unit Info & Tracking section
        self.grp_active_unit_info = QGroupBox("Active Unit Info & Tracking", self)
        unit_info_layout = QVBoxLayout(self.grp_active_unit_info)
        unit_info_layout.setContentsMargins(4, 4, 4, 4)
        self.unit_info_widget = ActiveUnitInfoView(
            parent=self.grp_active_unit_info, state=self.state, compact=True
        )
        unit_info_layout.addWidget(self.unit_info_widget)
        self.container_layout.addWidget(self.grp_active_unit_info)

        # Empty placeholder widget
        self.placeholder = QLabel("Select a view to display its configuration options.")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setStyleSheet("color: #888; padding: 20px;")
        self.container_layout.addWidget(self.placeholder)

        # Channel Group Container sub-view & layout controls
        self.grp_container = self._create_container_group()
        self.container_layout.addWidget(self.grp_container)
        self.grp_container.setVisible(False)

        # MultiTrace settings group
        self.grp_multitrace = self._create_multitrace_group()
        self.container_layout.addWidget(self.grp_multitrace)
        self.grp_multitrace.setVisible(False)

        # SingleTrace settings group
        self.grp_singletrace = self._create_singletrace_group()
        self.container_layout.addWidget(self.grp_singletrace)
        self.grp_singletrace.setVisible(False)

        # MultiTraceFixed settings group
        self.grp_fixed = self._create_fixed_group()
        self.container_layout.addWidget(self.grp_fixed)
        self.grp_fixed.setVisible(False)

        # Unit analysis settings group
        self.grp_unit = self._create_unit_group()
        self.container_layout.addWidget(self.grp_unit)
        self.grp_unit.setVisible(False)

        # Plot Navigation & Limits group
        self.grp_navigation = self._create_navigation_group()
        self.container_layout.addWidget(self.grp_navigation)
        self.grp_navigation.setVisible(False)

        # Live & Streaming Settings group
        self.grp_streaming = self._create_streaming_group()
        self.container_layout.addWidget(self.grp_streaming)
        self.grp_streaming.setVisible(False)

        # Channel Purposes & Preprocessing group
        self.grp_channel_purpose = self._create_channel_purpose_group()
        self.container_layout.addWidget(self.grp_channel_purpose)
        self.grp_channel_purpose.setVisible(False)

        self.container_layout.addStretch()
        self.scroll.setWidget(self.container_widget)
        main_layout.addWidget(self.scroll, 1)

        if self.state is not None:
            self._connect_state_signals()
            self._refresh_unit_combo()
            self._refresh_channel_combo()
            self._sync_follow_events_checkbox()
            self._sync_auto_unit_chan_checkbox()
            self._sync_recording_dataset_controls()
            self._sync_streaming_controls_from_state()

        self.refresh_target_views()
        initial_btn = self.page_buttons.get(self._current_page)
        if initial_btn is not None:
            with QSignalBlocker(initial_btn):
                initial_btn.setChecked(True)
        self._update_page_visibility()

        if pinned_view is not None:
            self.pin_to_view(pinned_view)

    # ---------------------------------------------------------
    # Editor Creation
    # ---------------------------------------------------------
    def _create_container_group(self) -> QGroupBox:
        grp = QGroupBox("Channel Group Sub-Views", self)
        layout = QVBoxLayout(grp)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)

        self.btn_container_add_subview = QToolButton(grp)
        self.btn_container_add_subview.setText("+ Add Sub-View ▾")
        self.btn_container_add_subview.setPopupMode(QToolButton.InstantPopup)
        self.btn_container_add_subview.setToolTip(
            "Add a trace, unit, or nested channel group view into this Channel Group container."
        )
        self._container_add_menu = QMenu(self.btn_container_add_subview)
        self.btn_container_add_subview.setMenu(self._container_add_menu)
        btn_row.addWidget(self.btn_container_add_subview)

        self.btn_container_layout = QToolButton(grp)
        self.btn_container_layout.setText("📐 Layout ▾")
        self.btn_container_layout.setPopupMode(QToolButton.InstantPopup)
        self.btn_container_layout.setToolTip(
            "Arrange sub-views inside this Channel Group container."
        )
        self._container_layout_menu = QMenu(self.btn_container_layout)
        self.btn_container_layout.setMenu(self._container_layout_menu)
        btn_row.addWidget(self.btn_container_layout)

        self.btn_container_flip_split = QPushButton("⬍ Flip Split", grp)
        self.btn_container_flip_split.setToolTip(
            "Toggle horizontal or vertical arrangement of sub-views in this container."
        )
        self.btn_container_flip_split.clicked.connect(self._on_container_flip_split)
        btn_row.addWidget(self.btn_container_flip_split)

        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.lbl_container_status = QLabel("", grp)
        self.lbl_container_status.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(self.lbl_container_status)

        return grp

    def _populate_container(self, container):
        self._container_add_menu.clear()
        if hasattr(container, "populate_add_view_menu"):
            container.populate_add_view_menu(self._container_add_menu)

        self._container_layout_menu.clear()
        if hasattr(container, "populate_layout_menu"):
            container.populate_layout_menu(self._container_layout_menu)
            for act in self._container_layout_menu.actions():
                act.triggered.connect(lambda _=False, c=container: self._update_container_status(c))

        for sig_name in ("viewAdded", "viewRemoved"):
            sig = getattr(container, sig_name, None)
            if sig is not None:
                try:
                    slot = lambda _w=None, c=container: self._on_container_views_changed(c)
                    sig.connect(slot)
                    self._current_view_connections.append((sig, slot))
                except Exception:
                    pass

        self._update_container_status(container)

    def _on_container_views_changed(self, container):
        self._update_container_status(container)
        self.refresh_target_views()

    def _update_container_status(self, container=None):
        if container is None:
            container = self._find_parent_container(self.active_view)
        if container is None or not self._is_view_alive(container):
            self.lbl_container_status.setText("")
            return
        n_views = len(getattr(container, "sub_views", []))
        layout_name = getattr(container, "_current_layout", "vertical")
        noun = "sub-view" if n_views == 1 else "sub-views"
        if n_views == 0:
            self.lbl_container_status.setText(
                "No sub-views yet — click '+ Add Sub-View' or right-click inside the container."
            )
        else:
            self.lbl_container_status.setText(f"{n_views} {noun} • layout: {layout_name}")

    def _on_container_flip_split(self):
        container = self._find_parent_container(self.active_view)
        if container is not None and hasattr(container, "_toggle_orientation"):
            container._toggle_orientation()
            self._update_container_status(container)

    def _create_multitrace_group(self) -> QGroupBox:
        grp = QGroupBox("MultiTrace Configuration")
        layout = QVBoxLayout(grp)

        # Display Mode
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self.combo_mt_mode = QComboBox()
        self.combo_mt_mode.addItems(["Heatmap", "Lines / Traces", "Unit Only"])
        self.combo_mt_mode.currentIndexChanged.connect(self._on_mt_mode_changed)
        mode_layout.addWidget(self.combo_mt_mode)
        layout.addLayout(mode_layout)

        # Stimulus and Unit checkboxes
        self.chk_mt_lock_stim = QCheckBox("Lock to Stimulus Sweep")
        self.chk_mt_lock_stim.toggled.connect(self._on_mt_lock_stim_toggled)
        layout.addWidget(self.chk_mt_lock_stim)

        self.chk_mt_inc_unit = QCheckBox("Show Active Unit Overlay")
        self.chk_mt_inc_unit.toggled.connect(self._on_mt_inc_unit_toggled)
        layout.addWidget(self.chk_mt_inc_unit)

        self.chk_mt_inc_all = QCheckBox("Show All Units Overlay")
        self.chk_mt_inc_all.toggled.connect(self._on_mt_inc_all_toggled)
        layout.addWidget(self.chk_mt_inc_all)

        # Tools
        btn_layout = QHBoxLayout()
        self.btn_mt_poly = QPushButton("PolySelect")
        self.btn_mt_poly.clicked.connect(self._on_mt_poly_clicked)
        btn_layout.addWidget(self.btn_mt_poly)

        self.btn_mt_del = QPushButton("Delete Region")
        self.btn_mt_del.clicked.connect(self._on_mt_del_clicked)
        btn_layout.addWidget(self.btn_mt_del)
        layout.addLayout(btn_layout)

        # Per-plot management (channel plots and summary line graphs)
        self.lbl_mt_plots = QLabel("<b>Plots</b>")
        self.lbl_mt_plots.setToolTip(
            "Add, remove, reorder and configure each channel or summary plot"
        )
        layout.addWidget(self.lbl_mt_plots)
        self.lbl_mt_plots.setVisible(False)
        self.mt_plot_manager = MultiTracePlotManager(grp)
        self.mt_plot_manager.setVisible(False)
        layout.addWidget(self.mt_plot_manager)

        return grp

    def _create_singletrace_group(self) -> QGroupBox:
        grp = QGroupBox("SingleTrace Configuration")
        layout = QVBoxLayout(grp)

        self.chk_st_multi = QCheckBox("Multi-Channel Overlay")
        self.chk_st_multi.toggled.connect(self._on_st_multi_toggled)
        layout.addWidget(self.chk_st_multi)

        self.chk_st_conv = QCheckBox("Show Conv Peaks")
        self.chk_st_conv.toggled.connect(self._on_st_conv_toggled)
        layout.addWidget(self.chk_st_conv)

        form = QFormLayout()
        self.spin_st_maxima = QSpinBox()
        self.spin_st_maxima.setRange(1, 500)
        self.spin_st_maxima.setValue(1)
        self.spin_st_maxima.valueChanged.connect(self._on_st_maxima_changed)
        form.addRow("Maxima Width:", self.spin_st_maxima)
        layout.addLayout(form)

        return grp

    def _create_fixed_group(self) -> QGroupBox:
        grp = QGroupBox("MultiTraceFixed Configuration")
        layout = QFormLayout(grp)

        self.combo_fix_axis_mode = QComboBox()
        self.combo_fix_axis_mode.addItems(["Sweep", "Time"])
        self.combo_fix_axis_mode.currentIndexChanged.connect(
            self._on_fix_axis_mode_changed
        )
        layout.addRow("Y-Axis Mode:", self.combo_fix_axis_mode)

        self.spin_fix_pre = QSpinBox()
        self.spin_fix_pre.setRange(0, 100)
        self.spin_fix_pre.setValue(5)
        self.spin_fix_pre.valueChanged.connect(self._on_fix_sweeps_changed)
        layout.addRow("Pre-Sweeps:", self.spin_fix_pre)

        self.spin_fix_post = QSpinBox()
        self.spin_fix_post.setRange(0, 100)
        self.spin_fix_post.setValue(5)
        self.spin_fix_post.valueChanged.connect(self._on_fix_sweeps_changed)
        layout.addRow("Post-Sweeps:", self.spin_fix_post)

        self.spin_fix_time_window = QDoubleSpinBox()
        self.spin_fix_time_window.setRange(0.1, 3600.0)
        self.spin_fix_time_window.setValue(10.0)
        self.spin_fix_time_window.setSingleStep(1.0)
        self.spin_fix_time_window.setSuffix(" s")
        self.spin_fix_time_window.valueChanged.connect(self._on_fix_time_window_changed)
        layout.addRow("Time Window:", self.spin_fix_time_window)

        return grp

    def _create_unit_group(self) -> QGroupBox:
        grp = QGroupBox("Unit Analysis Configuration")
        layout = QVBoxLayout(grp)

        self.chk_unit_neighbors = QCheckBox("Show Neighbor Channels")
        self.chk_unit_neighbors.toggled.connect(self._on_unit_neighbors_toggled)
        layout.addWidget(self.chk_unit_neighbors)

        form = QFormLayout()
        self.spin_unit_window = QDoubleSpinBox()
        self.spin_unit_window.setRange(0.5, 500.0)
        self.spin_unit_window.setValue(4.0)
        self.spin_unit_window.setSuffix(" ms")
        self.spin_unit_window.valueChanged.connect(self._on_unit_window_changed)
        form.addRow("Window Width:", self.spin_unit_window)

        self.spin_unit_last_n = QSpinBox()
        self.spin_unit_last_n.setRange(1, 500)
        self.spin_unit_last_n.setValue(20)
        self.spin_unit_last_n.valueChanged.connect(self._on_unit_last_n_changed)
        form.addRow("Last N Events:", self.spin_unit_last_n)
        layout.addLayout(form)

        return grp

    def _create_navigation_group(self) -> QGroupBox:
        grp = QGroupBox("Plot Navigation, Limits & Scaling")
        layout = QVBoxLayout(grp)

        # Mode row: Normal, Pan, Zoom, Back, Forward, Reset
        mode_box = QHBoxLayout()
        mode_box.addWidget(QLabel("Mode:"))

        self.btn_nav_normal = QPushButton("Normal")
        self.btn_nav_normal.setCheckable(True)
        self.btn_nav_normal.setChecked(True)
        self.btn_nav_normal.setToolTip("Normal selection / annotation mode")

        self.btn_nav_pan = QPushButton("Pan")
        self.btn_nav_pan.setCheckable(True)
        self.btn_nav_pan.setToolTip(
            "Pan with left-drag, zoom with right-drag / scroll wheel"
        )

        self.btn_nav_zoom = QPushButton("Zoom")
        self.btn_nav_zoom.setCheckable(True)
        self.btn_nav_zoom.setToolTip("Zoom to rectangle (drag with left mouse)")

        self.btn_nav_back = QToolButton()
        self.btn_nav_back.setText("◀")
        self.btn_nav_back.setEnabled(False)
        self.btn_nav_back.setToolTip("Previous view range (zoom back)")

        self.btn_nav_forward = QToolButton()
        self.btn_nav_forward.setText("▶")
        self.btn_nav_forward.setEnabled(False)
        self.btn_nav_forward.setToolTip("Next view range (zoom forward)")

        self.btn_nav_reset = QPushButton("Reset")
        self.btn_nav_reset.setToolTip("Reset view range to default limits")

        self.nav_button_group = QButtonGroup(self)
        self.nav_button_group.addButton(self.btn_nav_normal)
        self.nav_button_group.addButton(self.btn_nav_pan)
        self.nav_button_group.addButton(self.btn_nav_zoom)
        self.nav_button_group.setExclusive(True)

        mode_box.addWidget(self.btn_nav_normal)
        mode_box.addWidget(self.btn_nav_pan)
        mode_box.addWidget(self.btn_nav_zoom)
        mode_box.addWidget(self.btn_nav_back)
        mode_box.addWidget(self.btn_nav_forward)
        mode_box.addWidget(self.btn_nav_reset)
        layout.addLayout(mode_box)

        self.btn_nav_normal.clicked.connect(lambda: self._on_nav_mode_btn_clicked(""))
        self.btn_nav_pan.clicked.connect(lambda: self._on_nav_mode_btn_clicked("pan"))
        self.btn_nav_zoom.clicked.connect(lambda: self._on_nav_mode_btn_clicked("zoom"))
        self.btn_nav_back.clicked.connect(self._on_nav_back_clicked)
        self.btn_nav_forward.clicked.connect(self._on_nav_forward_clicked)
        self.btn_nav_reset.clicked.connect(self._on_nav_reset_clicked)

        # Range Mode & X Units row
        range_mode_layout = QHBoxLayout()
        range_mode_layout.addWidget(QLabel("Range Mode:"))
        self.combo_range_mode = QComboBox()
        self.combo_range_mode.addItems([
            "Absolute (min/max)",
            "Diff (center + width/height)",
            "Relative (unit & stimulus)",
        ])
        self.combo_range_mode.currentIndexChanged.connect(self._on_range_mode_changed)
        range_mode_layout.addWidget(self.combo_range_mode, 1)
        layout.addLayout(range_mode_layout)

        x_unit_layout = QHBoxLayout()
        x_unit_layout.addWidget(QLabel("X Units:"))
        self.combo_x_unit = QComboBox()
        self.combo_x_unit.addItem("Native (view default)", userData="native")
        self.combo_x_unit.addItem("Milliseconds (ms)", userData="ms")
        self.combo_x_unit.addItem("Samples", userData="samples")
        self.combo_x_unit.addItem("Seconds (s)", userData="s")
        self.combo_x_unit.setToolTip(
            "Display and input units for X limits and offsets (converted automatically to/from the active plot)"
        )
        self.combo_x_unit.currentIndexChanged.connect(self._on_x_unit_changed)
        x_unit_layout.addWidget(self.combo_x_unit, 1)
        layout.addLayout(x_unit_layout)

        # Stacked Manual Limits Forms (0=Absolute, 1=Diff, 2=Relative)
        self.range_stack = QStackedWidget()

        # --- Page 0: Absolute mode ---
        abs_page = QWidget()
        abs_form = QFormLayout(abs_page)
        abs_form.setContentsMargins(0, 0, 0, 0)

        self.x_abs_layout = QHBoxLayout()
        self.spin_xlim_min = QDoubleSpinBox()
        self.spin_xlim_min.setRange(-1e9, 1e9)
        self.spin_xlim_min.setDecimals(4)
        self.spin_xlim_min.setSingleStep(1.0)
        self.spin_xlim_min.setKeyboardTracking(False)

        self.spin_xlim_max = QDoubleSpinBox()
        self.spin_xlim_max.setRange(-1e9, 1e9)
        self.spin_xlim_max.setDecimals(4)
        self.spin_xlim_max.setSingleStep(1.0)
        self.spin_xlim_max.setKeyboardTracking(False)

        self.x_abs_layout.addWidget(self.spin_xlim_min)
        self.x_abs_layout.addWidget(QLabel("to"))
        self.x_abs_layout.addWidget(self.spin_xlim_max)
        abs_form.addRow("X Range:", self.x_abs_layout)

        self.y_abs_layout = QHBoxLayout()
        self.spin_ylim_min = QDoubleSpinBox()
        self.spin_ylim_min.setRange(-1e9, 1e9)
        self.spin_ylim_min.setDecimals(4)
        self.spin_ylim_min.setSingleStep(1.0)
        self.spin_ylim_min.setKeyboardTracking(False)

        self.spin_ylim_max = QDoubleSpinBox()
        self.spin_ylim_max.setRange(-1e9, 1e9)
        self.spin_ylim_max.setDecimals(4)
        self.spin_ylim_max.setSingleStep(1.0)
        self.spin_ylim_max.setKeyboardTracking(False)

        self.y_abs_layout.addWidget(self.spin_ylim_min)
        self.y_abs_layout.addWidget(QLabel("to"))
        self.y_abs_layout.addWidget(self.spin_ylim_max)
        abs_form.addRow("Y Range:", self.y_abs_layout)

        self.range_stack.addWidget(abs_page)

        # --- Page 1: Diff mode ---
        diff_page = QWidget()
        diff_form = QFormLayout(diff_page)
        diff_form.setContentsMargins(0, 0, 0, 0)

        self.x_diff_layout = QHBoxLayout()
        self.spin_x_center = QDoubleSpinBox()
        self.spin_x_center.setRange(-1e9, 1e9)
        self.spin_x_center.setDecimals(4)
        self.spin_x_center.setSingleStep(1.0)
        self.spin_x_center.setKeyboardTracking(False)
        self.spin_x_center.setToolTip("Center of X range")

        self.spin_x_width = QDoubleSpinBox()
        self.spin_x_width.setRange(0.0, 2e9)
        self.spin_x_width.setDecimals(4)
        self.spin_x_width.setSingleStep(1.0)
        self.spin_x_width.setKeyboardTracking(False)
        self.spin_x_width.setToolTip("Width of X range")

        self.x_diff_layout.addWidget(QLabel("Center:"))
        self.x_diff_layout.addWidget(self.spin_x_center)
        self.x_diff_layout.addWidget(QLabel("Width:"))
        self.x_diff_layout.addWidget(self.spin_x_width)
        diff_form.addRow("X Range:", self.x_diff_layout)

        self.y_diff_layout = QHBoxLayout()
        self.spin_y_center = QDoubleSpinBox()
        self.spin_y_center.setRange(-1e9, 1e9)
        self.spin_y_center.setDecimals(4)
        self.spin_y_center.setSingleStep(1.0)
        self.spin_y_center.setKeyboardTracking(False)
        self.spin_y_center.setToolTip("Center of Y range")

        self.spin_y_height = QDoubleSpinBox()
        self.spin_y_height.setRange(0.0, 2e9)
        self.spin_y_height.setDecimals(4)
        self.spin_y_height.setSingleStep(1.0)
        self.spin_y_height.setKeyboardTracking(False)
        self.spin_y_height.setToolTip("Height of Y range")

        self.y_diff_layout.addWidget(QLabel("Center:"))
        self.y_diff_layout.addWidget(self.spin_y_center)
        self.y_diff_layout.addWidget(QLabel("Height:"))
        self.y_diff_layout.addWidget(self.spin_y_height)
        diff_form.addRow("Y Range:", self.y_diff_layout)

        self.range_stack.addWidget(diff_page)

        # --- Page 2: Relative (unit & stimulus) mode ---
        rel_page = QWidget()
        rel_form = QFormLayout(rel_page)
        rel_form.setContentsMargins(0, 0, 0, 0)

        self.combo_rel_unit = QComboBox()
        self.combo_rel_unit.setToolTip(
            "Reference unit for X offset. '(Tracked / Active Unit)' uses the currently tracked/active unit if set."
        )
        self.combo_rel_unit.addItem("(Tracked / Active Unit)", userData="tracked")
        self.combo_rel_unit.addItem("(None)", userData=None)
        rel_form.addRow("Unit:", self.combo_rel_unit)

        self.combo_rel_anchor = QComboBox()
        self.combo_rel_anchor.addItem("At Stimulus (or nearest)", userData="at_stim")
        self.combo_rel_anchor.addItem("Most Recent Event", userData="most_recent")
        self.combo_rel_anchor.addItem("Mean", userData="mean")
        self.combo_rel_anchor.addItem("Min / Max (bounds)", userData="minmax")
        self.combo_rel_anchor.setToolTip(
            "How the unit's X anchor is computed: spike at the target stimulus, the unit's most recent event, mean latency, or min/max latency bounds."
        )
        rel_form.addRow("Unit Ref:", self.combo_rel_anchor)

        stim_row = QHBoxLayout()
        self.spin_rel_stim = QSpinBox()
        self.spin_rel_stim.setRange(0, 10_000_000)
        self.spin_rel_stim.setKeyboardTracking(False)
        self.spin_rel_stim.setToolTip("Reference stimulus number")
        self.spin_rel_stim.setEnabled(False)

        self.chk_rel_track_stim = QCheckBox("Tracked")
        self.chk_rel_track_stim.setChecked(True)
        self.chk_rel_track_stim.setToolTip(
            "Use the currently tracked/selected stimulus number if set"
        )
        stim_row.addWidget(self.spin_rel_stim, 1)
        stim_row.addWidget(self.chk_rel_track_stim)
        rel_form.addRow("Stimulus:", stim_row)

        self.x_rel_layout = QHBoxLayout()
        self.chk_rel_apply_x = QCheckBox()
        self.chk_rel_apply_x.setChecked(True)
        self.chk_rel_apply_x.setToolTip("Apply X offset relative to unit")

        self.spin_x_rel_min = QDoubleSpinBox()
        self.spin_x_rel_min.setRange(-1e9, 1e9)
        self.spin_x_rel_min.setDecimals(4)
        self.spin_x_rel_min.setSingleStep(1.0)
        self.spin_x_rel_min.setKeyboardTracking(False)
        self.spin_x_rel_min.setToolTip("Lower X offset relative to unit anchor")

        self.spin_x_rel_max = QDoubleSpinBox()
        self.spin_x_rel_max.setRange(-1e9, 1e9)
        self.spin_x_rel_max.setDecimals(4)
        self.spin_x_rel_max.setSingleStep(1.0)
        self.spin_x_rel_max.setKeyboardTracking(False)
        self.spin_x_rel_max.setToolTip("Upper X offset relative to unit anchor")

        self.chk_rel_sym_x = QCheckBox("±")
        self.chk_rel_sym_x.setChecked(False)
        self.chk_rel_sym_x.setToolTip("Keep X offset symmetric (-max to +max)")

        self.x_rel_layout.addWidget(self.chk_rel_apply_x)
        self.x_rel_layout.addWidget(self.spin_x_rel_min, 1)
        self.x_rel_layout.addWidget(QLabel("to"))
        self.x_rel_layout.addWidget(self.spin_x_rel_max, 1)
        self.x_rel_layout.addWidget(self.chk_rel_sym_x)
        rel_form.addRow("X Offset:", self.x_rel_layout)

        self.y_rel_layout = QHBoxLayout()
        self.chk_rel_apply_y = QCheckBox()
        self.chk_rel_apply_y.setChecked(True)
        self.chk_rel_apply_y.setToolTip("Apply Y offset relative to stimulus")

        self.spin_y_rel_min = QDoubleSpinBox()
        self.spin_y_rel_min.setRange(-1e9, 1e9)
        self.spin_y_rel_min.setDecimals(4)
        self.spin_y_rel_min.setSingleStep(1.0)
        self.spin_y_rel_min.setKeyboardTracking(False)
        self.spin_y_rel_min.setToolTip("Lower Y offset relative to stimulus number")

        self.spin_y_rel_max = QDoubleSpinBox()
        self.spin_y_rel_max.setRange(-1e9, 1e9)
        self.spin_y_rel_max.setDecimals(4)
        self.spin_y_rel_max.setSingleStep(1.0)
        self.spin_y_rel_max.setKeyboardTracking(False)
        self.spin_y_rel_max.setToolTip("Upper Y offset relative to stimulus number")

        self.chk_rel_sym_y = QCheckBox("±")
        self.chk_rel_sym_y.setChecked(False)
        self.chk_rel_sym_y.setToolTip("Keep Y offset symmetric (-max to +max)")

        self.y_rel_layout.addWidget(self.chk_rel_apply_y)
        self.y_rel_layout.addWidget(self.spin_y_rel_min, 1)
        self.y_rel_layout.addWidget(QLabel("to"))
        self.y_rel_layout.addWidget(self.spin_y_rel_max, 1)
        self.y_rel_layout.addWidget(self.chk_rel_sym_y)
        rel_form.addRow("Y Offset:", self.y_rel_layout)

        # Quick presets row
        preset_row = QHBoxLayout()
        preset_row.setSpacing(3)
        self.btn_preset_2ms = QPushButton("±2ms")
        self.btn_preset_2ms.setToolTip("Set X offset to ±2 ms around unit anchor")
        self.btn_preset_5ms = QPushButton("±5ms")
        self.btn_preset_5ms.setToolTip("Set X offset to ±5 ms around unit anchor")
        self.btn_preset_10ms = QPushButton("±10ms")
        self.btn_preset_10ms.setToolTip("Set X offset to ±10 ms around unit anchor")
        self.btn_preset_20sw = QPushButton("±20sw")
        self.btn_preset_20sw.setToolTip("Set Y offset to ±20 sweeps around stimulus")
        self.btn_fit_unit = QPushButton("Fit Unit")
        self.btn_fit_unit.setToolTip("Fit view to the selected/tracked unit's full latency and sweep extent")
        for b in (
            self.btn_preset_2ms,
            self.btn_preset_5ms,
            self.btn_preset_10ms,
            self.btn_preset_20sw,
            self.btn_fit_unit,
        ):
            b.setStyleSheet("padding: 2px 4px; font-size: 11px;")
            preset_row.addWidget(b)
        rel_form.addRow("Presets:", preset_row)

        self.chk_rel_follow = QCheckBox("Auto-follow tracked unit / stimulus")
        self.chk_rel_follow.setChecked(False)
        self.chk_rel_follow.setToolTip(
            "Automatically re-apply relative limits when the tracked unit or stimulus changes"
        )
        rel_form.addRow(self.chk_rel_follow)

        self.lbl_rel_ref = QLabel("Ref: X=0, Y=0")
        self.lbl_rel_ref.setStyleSheet("color: #666; font-size: 11px;")
        self.lbl_rel_ref.setWordWrap(True)
        rel_form.addRow(self.lbl_rel_ref)

        self.range_stack.addWidget(rel_page)
        layout.addWidget(self.range_stack)

        # Action Buttons
        btn_action_layout = QHBoxLayout()
        self.btn_apply_limits = QPushButton("Apply Limits")
        self.btn_apply_limits.clicked.connect(self._on_apply_limits_clicked)
        btn_action_layout.addWidget(self.btn_apply_limits, 1)

        self.btn_auto_x = QPushButton("Auto X")
        self.btn_auto_x.setToolTip("Auto-range X axis only")
        self.btn_auto_x.clicked.connect(self._on_auto_x_clicked)
        btn_action_layout.addWidget(self.btn_auto_x)

        self.btn_auto_y = QPushButton("Auto Y")
        self.btn_auto_y.setToolTip("Auto-range Y axis only")
        self.btn_auto_y.clicked.connect(self._on_auto_y_clicked)
        btn_action_layout.addWidget(self.btn_auto_y)
        layout.addLayout(btn_action_layout)

        # Backwards-compatible alias for Reset / Auto Range
        self.btn_auto_limits = self.btn_nav_reset

        self.spin_xlim_min.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_xlim_max.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_ylim_min.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_ylim_max.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_x_center.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_x_width.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_y_center.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_y_height.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_x_rel_min.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_x_rel_max.editingFinished.connect(self._on_rel_max_edited_x)
        self.spin_y_rel_min.editingFinished.connect(self._on_apply_limits_clicked)
        self.spin_y_rel_max.editingFinished.connect(self._on_rel_max_edited_y)
        self.combo_rel_unit.currentIndexChanged.connect(self._on_rel_reference_changed)
        self.combo_rel_anchor.currentIndexChanged.connect(self._on_rel_reference_changed)
        self.spin_rel_stim.editingFinished.connect(self._on_rel_reference_changed)
        self.chk_rel_track_stim.toggled.connect(self._on_rel_track_stim_toggled)
        self.chk_rel_apply_x.toggled.connect(self._on_rel_apply_axis_toggled)
        self.chk_rel_apply_y.toggled.connect(self._on_rel_apply_axis_toggled)
        self.chk_rel_sym_x.toggled.connect(self._on_rel_sym_x_toggled)
        self.chk_rel_sym_y.toggled.connect(self._on_rel_sym_y_toggled)
        self.btn_preset_2ms.clicked.connect(lambda: self._apply_rel_x_preset_ms(2.0))
        self.btn_preset_5ms.clicked.connect(lambda: self._apply_rel_x_preset_ms(5.0))
        self.btn_preset_10ms.clicked.connect(lambda: self._apply_rel_x_preset_ms(10.0))
        self.btn_preset_20sw.clicked.connect(lambda: self._apply_rel_y_preset_sweeps(20.0))
        self.btn_fit_unit.clicked.connect(self._on_fit_unit_clicked)

        # --- Scaling & Colour Scale sub-group (context-sensitive per active view) ---
        self.grp_nav_scaling = QGroupBox("Scaling & Colour Scale", grp)
        scaling_layout = QVBoxLayout(self.grp_nav_scaling)
        scaling_layout.setContentsMargins(6, 6, 6, 6)
        scaling_layout.setSpacing(4)

        # MultiTrace colour scale (std / mV, Min / Max)
        self.nav_mt_scaling_widget = QWidget(self.grp_nav_scaling)
        mt_scale_form = QFormLayout(self.nav_mt_scaling_widget)
        mt_scale_form.setContentsMargins(0, 0, 0, 0)

        self.combo_mt_scale_mode = QComboBox()
        self.combo_mt_scale_mode.addItems(["std", "mV"])
        self.combo_mt_scale_mode.currentTextChanged.connect(self._on_mt_scale_mode_changed)
        mt_scale_form.addRow("Scale Mode:", self.combo_mt_scale_mode)

        self.spin_mt_lower = QDoubleSpinBox()
        self.spin_mt_lower.setRange(0.0, 100.0)
        self.spin_mt_lower.setValue(0.5)
        self.spin_mt_lower.setSingleStep(0.1)
        self.spin_mt_lower.valueChanged.connect(self._on_mt_percentiles_changed)
        mt_scale_form.addRow("Colour Min:", self.spin_mt_lower)

        self.spin_mt_upper = QDoubleSpinBox()
        self.spin_mt_upper.setRange(0.0, 100.0)
        self.spin_mt_upper.setValue(2.0)
        self.spin_mt_upper.setSingleStep(0.1)
        self.spin_mt_upper.valueChanged.connect(self._on_mt_percentiles_changed)
        mt_scale_form.addRow("Colour Max:", self.spin_mt_upper)

        scaling_layout.addWidget(self.nav_mt_scaling_widget)
        self.nav_mt_scaling_widget.setVisible(False)

        # MultiTraceFixed amplitude scaling
        self.nav_fix_scaling_widget = QWidget(self.grp_nav_scaling)
        fix_scale_form = QFormLayout(self.nav_fix_scaling_widget)
        fix_scale_form.setContentsMargins(0, 0, 0, 0)

        self.combo_fix_scale_mode = QComboBox()
        self.combo_fix_scale_mode.addItems(["mV", "std"])
        self.combo_fix_scale_mode.currentTextChanged.connect(self._on_fix_scale_mode_changed)
        fix_scale_form.addRow("Scale Mode:", self.combo_fix_scale_mode)

        self.spin_fix_scale = QDoubleSpinBox()
        self.spin_fix_scale.setRange(0.001, 100.0)
        self.spin_fix_scale.setValue(1.0)
        self.spin_fix_scale.setSingleStep(0.1)
        self.spin_fix_scale.valueChanged.connect(self._on_fix_scale_changed)
        fix_scale_form.addRow("Trace Amplitude Scale:", self.spin_fix_scale)

        scaling_layout.addWidget(self.nav_fix_scaling_widget)
        self.nav_fix_scaling_widget.setVisible(False)

        # SingleTrace channel spacing
        self.nav_st_scaling_widget = QWidget(self.grp_nav_scaling)
        st_scale_form = QFormLayout(self.nav_st_scaling_widget)
        st_scale_form.setContentsMargins(0, 0, 0, 0)

        self.spin_st_spacing = QDoubleSpinBox()
        self.spin_st_spacing.setRange(0.0, 1000.0)
        self.spin_st_spacing.setValue(1.0)
        self.spin_st_spacing.setSingleStep(0.2)
        self.spin_st_spacing.valueChanged.connect(self._on_st_spacing_changed)
        st_scale_form.addRow("Channel Spacing:", self.spin_st_spacing)

        scaling_layout.addWidget(self.nav_st_scaling_widget)
        self.nav_st_scaling_widget.setVisible(False)

        layout.addWidget(self.grp_nav_scaling)
        self.grp_nav_scaling.setVisible(False)

        return grp

    def _create_streaming_group(self) -> QGroupBox:
        grp = QGroupBox("Recording & Stream Settings", self)
        layout = QVBoxLayout(grp)
        layout.setSpacing(6)

        # Status & Quick Actions (live-only)
        status_grp = QGroupBox("Live Stream Status", grp)
        self.grp_stream_status = status_grp
        status_layout = QVBoxLayout(status_grp)
        status_layout.setContentsMargins(6, 6, 6, 6)
        status_layout.setSpacing(4)

        self.lbl_stream_status = QLabel("Offline", status_grp)
        self.lbl_stream_status.setStyleSheet("color: #475569; font-weight: bold;")
        status_layout.addWidget(self.lbl_stream_status)

        btn_row = QHBoxLayout()
        self.btn_stream_toggle = QPushButton("Start Live Stream", status_grp)
        self.btn_stream_toggle.clicked.connect(self._on_stream_toggle_clicked)
        btn_row.addWidget(self.btn_stream_toggle)

        self.btn_open_live_cockpit = QPushButton("Live Cockpit...", status_grp)
        self.btn_open_live_cockpit.clicked.connect(self._on_open_live_cockpit_clicked)
        btn_row.addWidget(self.btn_open_live_cockpit)
        status_layout.addLayout(btn_row)

        self.chk_stream_follow_live = QCheckBox("📡 Follow Live Sweeps", status_grp)
        self.chk_stream_follow_live.setChecked(True)
        self.chk_stream_follow_live.toggled.connect(self._on_stream_follow_live_toggled)
        status_layout.addWidget(self.chk_stream_follow_live)
        layout.addWidget(status_grp)

        # Recording & Sweep Settings (unified for both offline and live)
        rec_grp = QGroupBox("Recording & Sweep Settings", grp)
        self.grp_recording_dataset = rec_grp
        rec_form = QFormLayout(rec_grp)
        rec_form.setContentsMargins(6, 6, 6, 6)
        rec_form.setSpacing(4)

        self.combo_recording_analog = QComboBox(rec_grp)
        self.combo_recording_analog.setToolTip(
            "Global default analog channel used by views set to 'Auto (Active Channel)' "
            "and unit analysis fallbacks."
        )
        self.combo_recording_analog.currentIndexChanged.connect(
            self._on_recording_analog_changed
        )
        rec_form.addRow("Default Analog Channel:", self.combo_recording_analog)

        self.combo_recording_event = QComboBox(rec_grp)
        self.combo_recording_event.setToolTip(
            "Stimulus/trigger event channel used to slice sweeps and compute latencies."
        )
        self.combo_recording_event.currentIndexChanged.connect(
            self._on_recording_event_changed
        )
        rec_form.addRow("Event Channel:", self.combo_recording_event)

        self.spin_stream_window_ms = QDoubleSpinBox(rec_grp)
        self.spin_stream_window_ms.setRange(10.0, 5000.0)
        self.spin_stream_window_ms.setSingleStep(50.0)
        self.spin_stream_window_ms.setValue(500.0)
        self.spin_stream_window_ms.setSuffix(" ms")
        self.spin_stream_window_ms.setKeyboardTracking(False)
        self.spin_stream_window_ms.setToolTip(
            "Sweep / ERP window duration after each stimulus event (applies to both offline and live)."
        )
        self.spin_stream_window_ms.valueChanged.connect(self._on_sweep_window_changed)
        rec_form.addRow("Sweep Window:", self.spin_stream_window_ms)
        layout.addWidget(rec_grp)

        # Live Acquisition Channels (live-only)
        acq_grp = QGroupBox("Live Acquisition Channels", grp)
        self.grp_stream_acq = acq_grp
        acq_form = QFormLayout(acq_grp)
        acq_form.setContentsMargins(6, 6, 6, 6)
        acq_form.setSpacing(4)

        self.spin_stream_rec_chan = QSpinBox(acq_grp)
        self.spin_stream_rec_chan.setRange(0, 512)
        self.spin_stream_rec_chan.setValue(0)
        self.spin_stream_rec_chan.valueChanged.connect(self._on_streaming_ui_changed)
        acq_form.addRow("Recording Channel:", self.spin_stream_rec_chan)

        self.edit_stream_active_chans = QLineEdit("0-3", acq_grp)
        self.edit_stream_active_chans.editingFinished.connect(
            self._on_streaming_ui_changed
        )
        acq_form.addRow("Active Channels:", self.edit_stream_active_chans)

        self.spin_stream_pre_ms = QDoubleSpinBox(acq_grp)
        self.spin_stream_pre_ms.setRange(0.0, 500.0)
        self.spin_stream_pre_ms.setValue(0.0)
        self.spin_stream_pre_ms.setSuffix(" ms")
        self.spin_stream_pre_ms.valueChanged.connect(self._on_streaming_ui_changed)
        acq_form.addRow("Pre-Stimulus:", self.spin_stream_pre_ms)
        layout.addWidget(acq_grp)

        # Trigger & Pulse Alignment (live-only)
        trig_grp = QGroupBox("Live Trigger & Pulse Alignment", grp)
        self.grp_stream_trig = trig_grp
        trig_form = QFormLayout(trig_grp)
        trig_form.setContentsMargins(6, 6, 6, 6)
        trig_form.setSpacing(4)

        self.combo_stream_trig_source = QComboBox(trig_grp)
        self.combo_stream_trig_source.addItem("Digital TTL Event", "ttl")
        self.combo_stream_trig_source.addItem("Analog ADC Channel", "analog")
        self.combo_stream_trig_source.currentIndexChanged.connect(
            self._on_streaming_ui_changed
        )
        trig_form.addRow("Trigger Source:", self.combo_stream_trig_source)

        self.spin_stream_adc_chan = QSpinBox(trig_grp)
        self.spin_stream_adc_chan.setRange(0, 64)
        self.spin_stream_adc_chan.setValue(1)
        self.spin_stream_adc_chan.valueChanged.connect(self._on_streaming_ui_changed)
        trig_form.addRow("Analog ADC Chan:", self.spin_stream_adc_chan)

        self.spin_stream_ttl_thresh = QDoubleSpinBox(trig_grp)
        self.spin_stream_ttl_thresh.setRange(0.05, 20.0)
        self.spin_stream_ttl_thresh.setDecimals(2)
        self.spin_stream_ttl_thresh.setSingleStep(0.1)
        self.spin_stream_ttl_thresh.setValue(2.5)
        self.spin_stream_ttl_thresh.setSuffix(" V")
        self.spin_stream_ttl_thresh.valueChanged.connect(self._on_streaming_ui_changed)
        trig_form.addRow("TTL Threshold:", self.spin_stream_ttl_thresh)

        self.spin_stream_ttl_refrac = QDoubleSpinBox(trig_grp)
        self.spin_stream_ttl_refrac.setRange(1.0, 5000.0)
        self.spin_stream_ttl_refrac.setDecimals(1)
        self.spin_stream_ttl_refrac.setValue(100.0)
        self.spin_stream_ttl_refrac.setSuffix(" ms")
        self.spin_stream_ttl_refrac.valueChanged.connect(self._on_streaming_ui_changed)
        trig_form.addRow("TTL Refractory:", self.spin_stream_ttl_refrac)

        self.chk_stream_auto_align = QCheckBox(
            "Auto-Align Trigger Sample Clock", trig_grp
        )
        self.chk_stream_auto_align.setChecked(True)
        self.chk_stream_auto_align.toggled.connect(self._on_streaming_ui_changed)
        trig_form.addRow("", self.chk_stream_auto_align)
        layout.addWidget(trig_grp)

        # Online Filtering & Performance (live-only)
        perf_grp = QGroupBox("Online Filtering & Performance", grp)
        self.grp_stream_perf = perf_grp
        perf_form = QFormLayout(perf_grp)
        perf_form.setContentsMargins(6, 6, 6, 6)
        perf_form.setSpacing(4)

        self.chk_stream_filter = QCheckBox("Online Bandpass Filter", perf_grp)
        self.chk_stream_filter.setChecked(True)
        self.chk_stream_filter.toggled.connect(self._on_streaming_ui_changed)
        perf_form.addRow("", self.chk_stream_filter)

        self.spin_stream_filter_low = QDoubleSpinBox(perf_grp)
        self.spin_stream_filter_low.setRange(1.0, 5000.0)
        self.spin_stream_filter_low.setValue(500.0)
        self.spin_stream_filter_low.setSuffix(" Hz")
        self.spin_stream_filter_low.valueChanged.connect(self._on_streaming_ui_changed)
        perf_form.addRow("Filter Low:", self.spin_stream_filter_low)

        self.spin_stream_filter_high = QDoubleSpinBox(perf_grp)
        self.spin_stream_filter_high.setRange(100.0, 20000.0)
        self.spin_stream_filter_high.setValue(7000.0)
        self.spin_stream_filter_high.setSuffix(" Hz")
        self.spin_stream_filter_high.valueChanged.connect(self._on_streaming_ui_changed)
        perf_form.addRow("Filter High:", self.spin_stream_filter_high)

        self.chk_stream_disk_cache = QCheckBox("Disk-Backed Live Buffer", perf_grp)
        self.chk_stream_disk_cache.setChecked(True)
        self.chk_stream_disk_cache.toggled.connect(self._on_streaming_ui_changed)
        perf_form.addRow("", self.chk_stream_disk_cache)

        self.spin_stream_refresh_ms = QSpinBox(perf_grp)
        self.spin_stream_refresh_ms.setRange(10, 500)
        self.spin_stream_refresh_ms.setValue(33)
        self.spin_stream_refresh_ms.setSuffix(" ms")
        self.spin_stream_refresh_ms.valueChanged.connect(self._on_streaming_ui_changed)
        perf_form.addRow("UI Refresh Rate:", self.spin_stream_refresh_ms)
        layout.addWidget(perf_grp)

        # Connection (ZMQ / HTTP) (live-only)
        conn_grp = QGroupBox("Connection (ZMQ / HTTP)", grp)
        self.grp_stream_conn = conn_grp
        conn_form = QFormLayout(conn_grp)
        conn_form.setContentsMargins(6, 6, 6, 6)
        conn_form.setSpacing(4)

        self.edit_stream_host = QLineEdit("127.0.0.1", conn_grp)
        self.edit_stream_host.editingFinished.connect(self._on_streaming_ui_changed)
        conn_form.addRow("Host:", self.edit_stream_host)

        self.spin_stream_data_port = QSpinBox(conn_grp)
        self.spin_stream_data_port.setRange(1024, 65535)
        self.spin_stream_data_port.setValue(5556)
        self.spin_stream_data_port.valueChanged.connect(self._on_streaming_ui_changed)
        conn_form.addRow("Data Port:", self.spin_stream_data_port)

        self.spin_stream_event_port = QSpinBox(conn_grp)
        self.spin_stream_event_port.setRange(1024, 65535)
        self.spin_stream_event_port.setValue(5557)
        self.spin_stream_event_port.valueChanged.connect(self._on_streaming_ui_changed)
        conn_form.addRow("Event Port:", self.spin_stream_event_port)

        self.spin_stream_http_port = QSpinBox(conn_grp)
        self.spin_stream_http_port.setRange(1024, 65535)
        self.spin_stream_http_port.setValue(37497)
        self.spin_stream_http_port.valueChanged.connect(self._on_streaming_ui_changed)
        conn_form.addRow("HTTP Port:", self.spin_stream_http_port)

        self.combo_stream_mode = QComboBox(conn_grp)
        self.combo_stream_mode.addItem("Standard OE ZMQ + Events", "zmq_raw")
        self.combo_stream_mode.addItem("SpikeSpy C++ Plugin (Pre-Sliced)", "sliced_erp")
        self.combo_stream_mode.currentIndexChanged.connect(
            self._on_streaming_ui_changed
        )
        conn_form.addRow("Stream Mode:", self.combo_stream_mode)
        layout.addWidget(conn_grp)

        return grp

    def _create_channel_purpose_group(self) -> QGroupBox:
        grp = QGroupBox("Channel Purposes & Preprocessing", self)
        layout = QVBoxLayout(grp)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.channel_purpose_widget = ChannelPurposeWidget(
            parent=grp, state=self.state, compact=True
        )
        layout.addWidget(self.channel_purpose_widget)
        return grp

    # ---------------------------------------------------------
    # Active View Tracking & Population
    # ---------------------------------------------------------
    def _is_view_alive(self, w: Optional[QWidget]) -> bool:
        if w is None:
            return False
        try:
            _ = w.objectName()
            return True
        except RuntimeError:
            return False

    def _is_configurable_view(self, w: Optional[QWidget]) -> bool:
        if not self._is_view_alive(w):
            return False
        c_name = w.__class__.__name__
        if any(
            k in c_name
            for k in (
                "MultiTraceView",
                "MultiTracePGView",
                "SingleTraceView",
                "SingleTracePGView",
                "MultiTraceFixed",
                "UnitView",
                "UnitFootprint",
                "UnitPG",
                "ChannelGroupContainer",
            )
        ):
            return True
        return hasattr(w, "populate_settings_panel") and callable(
            getattr(w, "populate_settings_panel")
        )

    def _disconnect_current_view(self):
        """Cleanly disconnect any signals from the previously active view."""
        self._disconnect_navigation_signals()
        self._disconnect_active_state_signals()
        for sig, slot in getattr(self, "_current_view_connections", []):
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        if hasattr(self, "_current_view_connections"):
            self._current_view_connections.clear()
        if hasattr(self, "mt_plot_manager"):
            self.mt_plot_manager.set_view(None)
        self.active_view = None

    def _disconnect_active_state_signals(self):
        for sig, slot in self._active_state_connections:
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._active_state_connections.clear()

    def _connect_active_state_signals(self, view: Optional[QWidget]):
        """Listen to the active view's own (per-container) follow/index signals."""
        self._disconnect_active_state_signals()
        if view is None:
            return
        state = getattr(view, "view_state", None) or getattr(view, "state", None)
        if state is None:
            return
        for name in ("onFollowLiveChanged", "onStimNoChange", "onNewSweep"):
            sig = getattr(state, name, None)
            if sig is None:
                continue
            try:
                sig.connect(self._sync_follow_events_checkbox)
                self._active_state_connections.append(
                    (sig, self._sync_follow_events_checkbox)
                )
            except (TypeError, RuntimeError):
                pass

    def _on_focus_changed(self, old: Optional[QWidget], new: Optional[QWidget]):
        if new is not None:
            self.setActiveView(new)

    def set_state(self, state):
        self.state = state
        if hasattr(self, "unit_info_widget") and self.unit_info_widget is not None:
            self.unit_info_widget.set_state(state)
        if hasattr(self, "channel_groups_editor") and self.channel_groups_editor is not None:
            self.channel_groups_editor.setState(state)
        if hasattr(self, "channel_purpose_widget") and self.channel_purpose_widget is not None:
            self.channel_purpose_widget.setState(state)
        if self.state is not None:
            self._connect_state_signals()
            self._refresh_unit_combo()
            self._refresh_channel_combo()
            self._sync_follow_events_checkbox()
            self._sync_streaming_controls_from_state()
            if hasattr(self, "chk_hide_top_bars"):
                self.chk_hide_top_bars.setChecked(getattr(self.state, "hide_view_top_bars", False))

    def setState(self, state):
        self.set_state(state)

    # ---------------------------------------------------------
    # Pagination & Pinning
    # ---------------------------------------------------------
    @property
    def current_page(self) -> str:
        return self._current_page

    def get_settings_page(self) -> str:
        return self._current_page

    def _update_subpanel_chrome(self):
        """Tailor header chrome for dedicated dockable sub-panels (when page_bar is hidden)."""
        if not hasattr(self, "header_frame"):
            return
        if self._show_page_bar:
            self.header_frame.setVisible(True)
            if hasattr(self, "chk_hide_top_bars"):
                self.chk_hide_top_bars.setVisible(True)
            return
        is_global_stream = self._current_page == "stream"
        self.header_frame.setVisible(not is_global_stream)
        if hasattr(self, "chk_hide_top_bars"):
            self.chk_hide_top_bars.setVisible(self._current_page in ("view", "all"))

    def set_settings_page(self, page_key: str):
        if page_key not in self._VALID_PAGES:
            return
        changed = self._current_page != page_key
        self._current_page = page_key
        btn = self.page_buttons.get(page_key)
        if btn is not None:
            with QSignalBlocker(btn):
                btn.setChecked(True)
        self._update_subpanel_chrome()
        self._update_page_visibility()
        if changed:
            self.pageChanged.emit(page_key)

    set_page = set_settings_page

    def _show_page_button_context_menu(self, page_key: str, btn: QWidget, pos):
        menu = QMenu(btn)
        page_names = {
            "view": "View",
            "channels": "Channels",
            "unit": "Unit",
            "nav": "Nav",
            "stream": "Recording & Stream",
            "all": "All",
        }
        label = page_names.get(page_key, page_key.capitalize())
        act = menu.addAction(f"Open '{label}' in Split Settings Panel")
        act.triggered.connect(
            lambda _checked=False, k=page_key: self._spawn_split_panel(
                target_view=self.active_view if self.is_pinned else None,
                pinned=self.is_pinned,
                page=k,
            )
        )
        menu.exec(btn.mapToGlobal(pos))

    def _find_mdi_view(self):
        curr = self.parentWidget() if hasattr(self, "parentWidget") else None
        while curr is not None:
            if curr.__class__.__name__ == "MdiView" or hasattr(curr, "new_settings_panel"):
                return curr
            curr = curr.parentWidget() if hasattr(curr, "parentWidget") else None
        win = self.window()
        if win is not None and (
            win.__class__.__name__ == "MdiView" or hasattr(win, "new_settings_panel")
        ):
            return win
        app = QApplication.instance()
        if app is not None:
            for top_w in app.topLevelWidgets():
                if top_w.__class__.__name__ == "MdiView" or hasattr(top_w, "new_settings_panel"):
                    return top_w
        return None

    def _spawn_split_panel(
        self,
        target_view: Optional[QWidget] = None,
        pinned: bool = False,
        page: str = "view",
    ):
        mdi = self._find_mdi_view()
        if mdi is not None and hasattr(mdi, "new_settings_panel"):
            mdi.new_settings_panel(
                target_view=target_view, pinned=pinned, page=page
            )

    def _get_view_display_name(self, view: QWidget) -> str:
        mdi = self._find_mdi_view()
        if mdi is not None and hasattr(mdi, "dock_manager") and mdi.dock_manager is not None:
            for dw in mdi.dock_manager.dockWidgets():
                w = dw.widget() if hasattr(dw, "widget") else None
                if w is view:
                    return dw.windowTitle() or view.__class__.__name__
                if w is not None and hasattr(w, "sub_views") and view in w.sub_views:
                    parent_title = dw.windowTitle() or w.__class__.__name__
                    return f"{parent_title} → {view.__class__.__name__}"
        title = view.windowTitle() if hasattr(view, "windowTitle") else ""
        return title or view.__class__.__name__

    def refresh_target_views(self):
        if not hasattr(self, "combo_target_view"):
            return
        with QSignalBlocker(self.combo_target_view):
            self.combo_target_view.clear()
            self.combo_target_view.addItem("🎯 Follow Focused View", userData=None)

            views: List[tuple] = []
            seen = set()
            mdi = self._find_mdi_view()
            if mdi is not None and hasattr(mdi, "dock_manager") and mdi.dock_manager is not None:
                for dw in mdi.dock_manager.dockWidgets():
                    w = dw.widget() if hasattr(dw, "widget") else None
                    if w is None or isinstance(w, ViewSettingsPanel):
                        continue
                    if not self._is_view_alive(w):
                        continue
                    dw_title = dw.windowTitle() or w.__class__.__name__
                    if hasattr(w, "sub_views"):
                        if self._is_configurable_view(w) and id(w) not in seen:
                            seen.add(id(w))
                            views.append((dw_title, w))
                        for sv in getattr(w, "sub_views", []):
                            if self._is_configurable_view(sv) and id(sv) not in seen:
                                seen.add(id(sv))
                                views.append((f"  {dw_title} → {sv.__class__.__name__}", sv))
                    elif self._is_configurable_view(w) and id(w) not in seen:
                        seen.add(id(w))
                        views.append((dw_title, w))

            if (
                self.is_pinned
                and self._is_view_alive(self.pinned_view)
                and id(self.pinned_view) not in seen
            ):
                seen.add(id(self.pinned_view))
                views.append((self._get_view_display_name(self.pinned_view), self.pinned_view))

            for label, vw in views:
                self.combo_target_view.addItem(f"📌 {label}", userData=vw)

            if self.is_pinned and self._is_view_alive(self.pinned_view):
                selected_idx = 0
                for idx in range(1, self.combo_target_view.count()):
                    if self.combo_target_view.itemData(idx) is self.pinned_view:
                        selected_idx = idx
                        break
                self.combo_target_view.setCurrentIndex(selected_idx)
            else:
                self.combo_target_view.setCurrentIndex(0)

    def pin_to_view(self, view: Optional[QWidget]):
        resolved = self._resolve_view(view) if view is not None else None
        if resolved is None or not self._is_configurable_view(resolved):
            resolved = self.active_view
        if resolved is None or not self._is_view_alive(resolved):
            return
        self.is_pinned = False
        self.setActiveView(resolved, force=True)
        self.is_pinned = True
        self.pinned_view = self.active_view
        with QSignalBlocker(self.btn_pin_view):
            self.btn_pin_view.setChecked(True)
        self.refresh_target_views()
        self.lbl_view_sub.setText("📌 Pinned to window (fixed)")
        self.pinStateChanged.emit(True, self.pinned_view)

    def unpin_view(self):
        self.is_pinned = False
        self.pinned_view = None
        with QSignalBlocker(self.btn_pin_view):
            self.btn_pin_view.setChecked(False)
        with QSignalBlocker(self.combo_target_view):
            if self.combo_target_view.count() > 0:
                self.combo_target_view.setCurrentIndex(0)
        if self.active_view is not None and self._is_view_alive(self.active_view):
            self.lbl_view_sub.setText("Settings follow this active view.")
        else:
            self.lbl_view_sub.setText("Click any view window to edit its settings.")
        self.pinStateChanged.emit(False, None)

    def set_pinned(self, pinned: bool, target_view: Optional[QWidget] = None):
        if pinned:
            self.pin_to_view(target_view or self.active_view)
        else:
            self.unpin_view()

    def _on_pin_toggled(self, checked: bool):
        if checked:
            target = self.combo_target_view.currentData()
            if target is None:
                target = self.active_view
            if target is None or not self._is_view_alive(target):
                with QSignalBlocker(self.btn_pin_view):
                    self.btn_pin_view.setChecked(False)
                return
            self.pin_to_view(target)
        else:
            self.unpin_view()

    def _on_target_combo_changed(self, idx: int):
        target = self.combo_target_view.itemData(idx)
        if target is None:
            if self.is_pinned:
                self.unpin_view()
        else:
            self.pin_to_view(target)

    def _on_spawn_pinned_clicked(self):
        self._spawn_split_panel(
            target_view=self.active_view,
            pinned=(self.active_view is not None),
            page=self._current_page,
        )

    def _update_page_visibility(self):
        page = self._current_page
        in_view = page in ("view", "all")
        in_channels = page in ("channels", "all")
        in_unit = page in ("unit", "all")
        in_nav = page in ("nav", "all")
        in_stream = page in ("stream", "all")

        alive = self._is_view_alive(self.active_view)
        if not alive:
            self.placeholder.setVisible(in_view)
            self.grp_container.setVisible(False)
            self.grp_multitrace.setVisible(False)
            self.grp_singletrace.setVisible(False)
            self.grp_fixed.setVisible(False)
            self.grp_unit.setVisible(False)
            if getattr(self, "_custom_plugin_grp", None) is not None:
                self._custom_plugin_grp.setVisible(False)
            self.grp_navigation.setVisible(False)
            if hasattr(self, "grp_nav_scaling"):
                self.grp_nav_scaling.setVisible(False)
                self.nav_mt_scaling_widget.setVisible(False)
                self.nav_fix_scaling_widget.setVisible(False)
                self.nav_st_scaling_widget.setVisible(False)
            self.grp_unit_selector.setVisible(in_channels)
            self.grp_active_unit_info.setVisible(in_unit)
            self.grp_streaming.setVisible(in_stream)
            if hasattr(self, "grp_channel_purpose"):
                self.grp_channel_purpose.setVisible(in_channels or in_stream)
            return

        c_name = self.active_view.__class__.__name__
        is_mt = "MultiTraceView" in c_name or "MultiTracePGView" in c_name
        is_st = "SingleTraceView" in c_name or "SingleTracePGView" in c_name
        is_fix = "MultiTraceFixed" in c_name
        is_unit = "UnitView" in c_name or "UnitFootprint" in c_name or "UnitPG" in c_name
        has_custom = getattr(self, "_custom_plugin_grp", None) is not None
        has_container = self._find_parent_container(self.active_view) is not None
        has_any_view_grp = is_mt or is_st or is_fix or is_unit or has_custom or has_container
        has_nav = (
            hasattr(self.active_view, "get_view_range")
            and callable(getattr(self.active_view, "get_view_range"))
        ) or hasattr(self.active_view, "ax")
        has_scaling = is_mt or is_fix or is_st

        self.grp_container.setVisible(in_view and has_container)
        self.grp_multitrace.setVisible(in_view and is_mt)
        self.grp_singletrace.setVisible(in_view and is_st)
        self.grp_fixed.setVisible(in_view and is_fix)
        self.grp_unit.setVisible(in_view and is_unit)
        if has_custom:
            self._custom_plugin_grp.setVisible(in_view)
        self.placeholder.setVisible(in_view and not has_any_view_grp)
        self.grp_unit_selector.setVisible(in_channels)
        self.grp_active_unit_info.setVisible(in_unit)
        self.grp_navigation.setVisible(in_nav and (has_nav or has_scaling))
        if hasattr(self, "grp_nav_scaling"):
            self.grp_nav_scaling.setVisible(has_scaling)
            self.nav_mt_scaling_widget.setVisible(is_mt)
            self.nav_fix_scaling_widget.setVisible(is_fix)
            self.nav_st_scaling_widget.setVisible(is_st)
        self.grp_streaming.setVisible(in_stream)
        if hasattr(self, "grp_channel_purpose"):
            self.grp_channel_purpose.setVisible(in_channels or in_stream)

    def _find_live_view(self):
        mdi = self._find_mdi_view()
        if mdi is not None and hasattr(mdi, "dock_manager") and mdi.dock_manager is not None:
            for dw in mdi.dock_manager.dockWidgets():
                w = dw.widget() if hasattr(dw, "widget") else None
                if w is not None and w.__class__.__name__ == "OpenEphysLiveView":
                    return w
        return None

    def _on_stream_toggle_clicked(self):
        live_view = self._find_live_view()
        if live_view is not None and hasattr(live_view, "toggle_stream"):
            live_view.toggle_stream()
        else:
            mdi = self._find_mdi_view()
            if mdi is not None and hasattr(mdi, "newWindow"):
                live_view = mdi.newWindow("OpenEphysLive")
                if live_view is not None and hasattr(live_view, "toggle_stream"):
                    live_view.toggle_stream()
            elif self.state is not None:
                if getattr(self.state, "is_streaming", False):
                    if hasattr(self.state, "stop_live_session"):
                        self.state.stop_live_session()
                elif hasattr(self.state, "start_live_session"):
                    self.state.start_live_session()
        self._sync_streaming_controls_from_state()

    def _on_open_live_cockpit_clicked(self):
        mdi = self._find_mdi_view()
        if mdi is not None and hasattr(mdi, "newWindow"):
            mdi.newWindow("OpenEphysLive")

    def _on_stream_follow_live_toggled(self, checked: bool):
        if self._syncing_streaming:
            return
        self.set_follow_live_events(checked)

    def _on_streaming_ui_changed(self, *args):
        if self._syncing_streaming or self.state is None:
            return
        if hasattr(self.state, "update_live_config"):
            trig_src = self.combo_stream_trig_source.currentData() or "ttl"
            stream_mode = self.combo_stream_mode.currentData() or "zmq_raw"
            self.state.update_live_config(
                rec_chan=self.spin_stream_rec_chan.value(),
                active_channels=self.edit_stream_active_chans.text(),
                window_ms=self.spin_stream_window_ms.value(),
                pre_ms=self.spin_stream_pre_ms.value(),
                trigger_source=trig_src,
                adc_trigger_chan=self.spin_stream_adc_chan.value(),
                ttl_threshold_v=self.spin_stream_ttl_thresh.value(),
                ttl_refractory_ms=self.spin_stream_ttl_refrac.value(),
                auto_align_clock=self.chk_stream_auto_align.isChecked(),
                online_filter=self.chk_stream_filter.isChecked(),
                filter_low_hz=self.spin_stream_filter_low.value(),
                filter_high_hz=self.spin_stream_filter_high.value(),
                live_disk_cache=self.chk_stream_disk_cache.isChecked(),
                ui_refresh_rate_ms=self.spin_stream_refresh_ms.value(),
                host=self.edit_stream_host.text().strip(),
                data_port=self.spin_stream_data_port.value(),
                event_port=self.spin_stream_event_port.value(),
                http_port=self.spin_stream_http_port.value(),
                stream_mode=stream_mode,
            )
        self.settingsChanged.emit()

    def _on_auto_unit_chan_toggled(self, checked: bool):
        if self.state is not None:
            self.state.auto_switch_unit_channel = bool(checked)
        self.settingsChanged.emit()

    def _sync_auto_unit_chan_checkbox(self, *args):
        if not hasattr(self, "chk_auto_unit_chan") or self.state is None:
            return
        with QSignalBlocker(self.chk_auto_unit_chan):
            self.chk_auto_unit_chan.setChecked(
                bool(getattr(self.state, "auto_switch_unit_channel", False))
            )

    def _on_recording_analog_changed(self, _index: int):
        if self._syncing_streaming or self.state is None:
            return
        data = self.combo_recording_analog.currentData()
        if data is None:
            return
        if hasattr(self.state, "set_active_channel"):
            self.state.set_active_channel(data)
        elif hasattr(self.state, "set_data"):
            self.state.set_data(analog_signal=data)
        self.settingsChanged.emit()

    def _on_recording_event_changed(self, _index: int):
        if self._syncing_streaming or self.state is None:
            return
        data = self.combo_recording_event.currentData()
        if data is None:
            return
        if hasattr(self.state, "set_data"):
            self.state.set_data(event_signal=data)
        self.settingsChanged.emit()

    def _on_sweep_window_changed(self, value_ms: float):
        if self._syncing_streaming or self.state is None:
            return
        val = float(value_ms)
        if hasattr(self.state, "update_live_config"):
            self.state.update_live_config(window_ms=val)
        if not getattr(self.state, "is_streaming", False) and hasattr(
            self.state, "set_window_size"
        ):
            cur_ws = getattr(self.state, "window_size", None)
            cur_ms = None
            if cur_ws is not None:
                try:
                    cur_ms = float(cur_ws.rescale(pq.ms).magnitude)
                except Exception:
                    try:
                        cur_ms = float(cur_ws) * 1000.0
                    except Exception:
                        cur_ms = None
            if cur_ms is None or abs(cur_ms - val) > 1e-6:
                self.state.set_window_size(val)
        self.settingsChanged.emit()

    def _sync_recording_analog_selection(self, channel_name: str = ""):
        if not hasattr(self, "combo_recording_analog"):
            return
        with QSignalBlocker(self.combo_recording_analog):
            idx = -1
            if channel_name:
                idx = self.combo_recording_analog.findText(str(channel_name))
            if idx < 0 and self.state is not None and self.state.analog_signal is not None:
                idx = self.combo_recording_analog.findData(self.state.analog_signal)
                if idx < 0:
                    sig_name = getattr(self.state.analog_signal, "name", "")
                    if sig_name:
                        idx = self.combo_recording_analog.findText(str(sig_name))
            if idx >= 0:
                self.combo_recording_analog.setCurrentIndex(idx)

    def _sync_recording_dataset_controls(self, *args):
        if self.state is None or not hasattr(self, "combo_recording_analog"):
            return
        prev_sync = self._syncing_streaming
        self._syncing_streaming = True
        try:
            seg = getattr(self.state, "segment", None)
            with QSignalBlocker(self.combo_recording_analog), QSignalBlocker(
                self.combo_recording_event
            ):
                self.combo_recording_analog.clear()
                self.combo_recording_event.clear()
                if seg is not None:
                    for asig in getattr(seg, "analogsignals", []) or []:
                        self.combo_recording_analog.addItem(
                            getattr(asig, "name", "") or "Analog", userData=asig
                        )
                    for evt in getattr(seg, "events", []) or []:
                        self.combo_recording_event.addItem(
                            getattr(evt, "name", "") or "Event", userData=evt
                        )
                if self.state.analog_signal is not None:
                    a_idx = self.combo_recording_analog.findData(self.state.analog_signal)
                    if a_idx < 0:
                        a_name = getattr(self.state.analog_signal, "name", "")
                        if a_name:
                            a_idx = self.combo_recording_analog.findText(str(a_name))
                    if a_idx >= 0:
                        self.combo_recording_analog.setCurrentIndex(a_idx)
                if self.state.event_signal is not None:
                    e_idx = self.combo_recording_event.findData(self.state.event_signal)
                    if e_idx < 0:
                        e_name = getattr(self.state.event_signal, "name", "")
                        if e_name:
                            e_idx = self.combo_recording_event.findText(str(e_name))
                    if e_idx >= 0:
                        self.combo_recording_event.setCurrentIndex(e_idx)

            ws = getattr(self.state, "window_size", None)
            if ws is not None and hasattr(self, "spin_stream_window_ms"):
                try:
                    ws_ms = float(ws.rescale(pq.ms).magnitude)
                except Exception:
                    try:
                        ws_ms = float(ws) * 1000.0
                    except Exception:
                        ws_ms = None
                if ws_ms is not None:
                    with QSignalBlocker(self.spin_stream_window_ms):
                        self.spin_stream_window_ms.setValue(ws_ms)
        finally:
            self._syncing_streaming = prev_sync

    def _sync_streaming_controls_from_state(self, *args):
        if not hasattr(self, "grp_streaming") or self.state is None:
            return
        self._syncing_streaming = True
        try:
            is_streaming = bool(getattr(self.state, "is_streaming", False))
            if is_streaming:
                self.lbl_stream_status.setText("● LIVE")
                self.lbl_stream_status.setStyleSheet("color: #166534; font-weight: bold;")
                self.btn_stream_toggle.setText("Stop Live Stream")
            else:
                self.lbl_stream_status.setText("○ Offline")
                self.lbl_stream_status.setStyleSheet("color: #475569; font-weight: bold;")
                self.btn_stream_toggle.setText("Start Live Stream")

            following = bool(getattr(self.state, "follow_live", True))
            with QSignalBlocker(self.chk_stream_follow_live):
                self.chk_stream_follow_live.setChecked(following)

            cfg = (
                self.state.get_live_config()
                if hasattr(self.state, "get_live_config")
                else getattr(self.state, "live_config", {})
            )
            if not isinstance(cfg, dict):
                return

            widgets = [
                self.spin_stream_rec_chan,
                self.edit_stream_active_chans,
                self.spin_stream_window_ms,
                self.spin_stream_pre_ms,
                self.combo_stream_trig_source,
                self.spin_stream_adc_chan,
                self.spin_stream_ttl_thresh,
                self.spin_stream_ttl_refrac,
                self.chk_stream_auto_align,
                self.chk_stream_filter,
                self.spin_stream_filter_low,
                self.spin_stream_filter_high,
                self.chk_stream_disk_cache,
                self.spin_stream_refresh_ms,
                self.edit_stream_host,
                self.spin_stream_data_port,
                self.spin_stream_event_port,
                self.spin_stream_http_port,
                self.combo_stream_mode,
            ]
            blockers = [QSignalBlocker(w) for w in widgets]
            try:
                if "rec_chan" in cfg:
                    self.spin_stream_rec_chan.setValue(int(cfg["rec_chan"]))
                if "active_channels" in cfg:
                    self.edit_stream_active_chans.setText(str(cfg["active_channels"]))
                if "window_ms" in cfg:
                    self.spin_stream_window_ms.setValue(float(cfg["window_ms"]))
                if "pre_ms" in cfg:
                    self.spin_stream_pre_ms.setValue(float(cfg["pre_ms"]))
                if "trigger_source" in cfg:
                    idx = self.combo_stream_trig_source.findData(str(cfg["trigger_source"]))
                    if idx >= 0:
                        self.combo_stream_trig_source.setCurrentIndex(idx)
                if "adc_trigger_chan" in cfg:
                    self.spin_stream_adc_chan.setValue(int(cfg["adc_trigger_chan"]))
                if "ttl_threshold_v" in cfg:
                    self.spin_stream_ttl_thresh.setValue(float(cfg["ttl_threshold_v"]))
                if "ttl_refractory_ms" in cfg:
                    self.spin_stream_ttl_refrac.setValue(float(cfg["ttl_refractory_ms"]))
                if "auto_align_clock" in cfg:
                    self.chk_stream_auto_align.setChecked(bool(cfg["auto_align_clock"]))
                if "online_filter" in cfg:
                    self.chk_stream_filter.setChecked(bool(cfg["online_filter"]))
                if "filter_low_hz" in cfg:
                    self.spin_stream_filter_low.setValue(float(cfg["filter_low_hz"]))
                if "filter_high_hz" in cfg:
                    self.spin_stream_filter_high.setValue(float(cfg["filter_high_hz"]))
                if "live_disk_cache" in cfg:
                    self.chk_stream_disk_cache.setChecked(bool(cfg["live_disk_cache"]))
                if "ui_refresh_rate_ms" in cfg:
                    self.spin_stream_refresh_ms.setValue(int(cfg["ui_refresh_rate_ms"]))
                if "host" in cfg:
                    self.edit_stream_host.setText(str(cfg["host"]))
                if "data_port" in cfg:
                    self.spin_stream_data_port.setValue(int(cfg["data_port"]))
                if "event_port" in cfg:
                    self.spin_stream_event_port.setValue(int(cfg["event_port"]))
                if "http_port" in cfg:
                    self.spin_stream_http_port.setValue(int(cfg["http_port"]))
                if "stream_mode" in cfg:
                    idx = self.combo_stream_mode.findData(str(cfg["stream_mode"]))
                    if idx >= 0:
                        self.combo_stream_mode.setCurrentIndex(idx)
            finally:
                del blockers
        finally:
            self._syncing_streaming = False

    def show_channel_groups_editor(self, open_pane: bool = True, target_bar: Optional[ChannelGroupBar] = None):
        """Shows or hides the Channel Groups editor pane inside the View Settings panel."""
        if open_pane and self._current_page not in ("channels", "all"):
            self.set_settings_page("channels")
        self.grp_unit_selector.setVisible(self._current_page in ("channels", "all") or bool(open_pane))
        with QSignalBlocker(self.btn_channel_settings):
            self.btn_channel_settings.setChecked(bool(open_pane))
        self.channel_groups_editor.setVisible(bool(open_pane))
        if open_pane:
            bar = target_bar if target_bar is not None else self._get_active_channel_bar()
            self.channel_groups_editor.set_active_bar(bar)
            self.channel_groups_editor.refresh()

    def _on_toggle_channel_groups_editor(self, checked: bool):
        self.channel_groups_editor.setVisible(checked)
        if checked:
            self.channel_groups_editor.set_active_bar(self._get_active_channel_bar())
            self.channel_groups_editor.refresh()

    def _on_editor_groups_changed(self):
        self._refresh_channel_combo()
        self._sync_channel_selection_from_bar()
        container = self._find_parent_container(self.active_view)
        if container is not None and hasattr(container, "_sync_all_children"):
            container._sync_all_children()
        self.settingsChanged.emit()

    def _connect_state_signals(self):
        if self.state is None:
            return
        if not hasattr(self, "_state_connections"):
            self._state_connections = []
        for sig, slot in self._state_connections:
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._state_connections.clear()

        if hasattr(self.state, "onUnitGroupChange"):
            self._state_connections.append((self.state.onUnitGroupChange, self._on_state_unit_changed))
            self.state.onUnitGroupChange.connect(self._on_state_unit_changed)
        if hasattr(self.state, "onActiveUnitChanged"):
            self._state_connections.append((self.state.onActiveUnitChanged, self._on_state_unit_changed))
            self.state.onActiveUnitChanged.connect(self._on_state_unit_changed)
        if hasattr(self.state, "onUnitListChanged"):
            self._state_connections.append((self.state.onUnitListChanged, self._refresh_unit_combo))
            self.state.onUnitListChanged.connect(self._refresh_unit_combo)
        if hasattr(self.state, "onLoadNewFile"):
            self._state_connections.append((self.state.onLoadNewFile, self._refresh_unit_combo))
            self.state.onLoadNewFile.connect(self._refresh_unit_combo)
            self._state_connections.append((self.state.onLoadNewFile, self._sync_recording_dataset_controls))
            self.state.onLoadNewFile.connect(self._sync_recording_dataset_controls)
            self._state_connections.append((self.state.onLoadNewFile, self._sync_auto_unit_chan_checkbox))
            self.state.onLoadNewFile.connect(self._sync_auto_unit_chan_checkbox)
        if hasattr(self.state, "onHideViewTopBarsChanged"):
            self._state_connections.append((self.state.onHideViewTopBarsChanged, self._on_hide_top_bars_state_changed))
            self.state.onHideViewTopBarsChanged.connect(self._on_hide_top_bars_state_changed)
        if hasattr(self.state, "onNavModeChanged"):
            self._state_connections.append((self.state.onNavModeChanged, self._on_view_nav_mode_changed))
            self.state.onNavModeChanged.connect(self._on_view_nav_mode_changed)
            if hasattr(self.state, "get_nav_mode"):
                self._on_view_nav_mode_changed(self.state.get_nav_mode())
        if hasattr(self.state, "onChannelGroupsChanged"):
            self._state_connections.append((self.state.onChannelGroupsChanged, self._refresh_channel_combo))
            self.state.onChannelGroupsChanged.connect(self._refresh_channel_combo)
        if hasattr(self.state, "onChannelChange"):
            self._state_connections.append((self.state.onChannelChange, self._refresh_channel_combo))
            self.state.onChannelChange.connect(self._refresh_channel_combo)
            self._state_connections.append((self.state.onChannelChange, self._sync_recording_analog_selection))
            self.state.onChannelChange.connect(self._sync_recording_analog_selection)
        if hasattr(self.state, "onSharedChannelSetChanged"):
            self._state_connections.append((self.state.onSharedChannelSetChanged, self._refresh_channel_combo))
            self.state.onSharedChannelSetChanged.connect(self._refresh_channel_combo)
        if hasattr(self.state, "onFollowLiveChanged"):
            self._state_connections.append((self.state.onFollowLiveChanged, self._sync_follow_events_checkbox))
            self.state.onFollowLiveChanged.connect(self._sync_follow_events_checkbox)
            self._state_connections.append((self.state.onFollowLiveChanged, self._sync_streaming_controls_from_state))
            self.state.onFollowLiveChanged.connect(self._sync_streaming_controls_from_state)
        if hasattr(self.state, "onStimNoChange"):
            self._state_connections.append((self.state.onStimNoChange, self._sync_follow_events_checkbox))
            self.state.onStimNoChange.connect(self._sync_follow_events_checkbox)
            self._state_connections.append((self.state.onStimNoChange, self._on_rel_state_updated))
            self.state.onStimNoChange.connect(self._on_rel_state_updated)
        if hasattr(self.state, "onUnitSpikeChanged"):
            self._state_connections.append((self.state.onUnitSpikeChanged, self._on_rel_state_updated))
            self.state.onUnitSpikeChanged.connect(self._on_rel_state_updated)
        if hasattr(self.state, "onNewSweep"):
            self._state_connections.append((self.state.onNewSweep, self._sync_follow_events_checkbox))
            self.state.onNewSweep.connect(self._sync_follow_events_checkbox)
        if hasattr(self.state, "onLiveConfigChanged"):
            self._state_connections.append((self.state.onLiveConfigChanged, self._sync_streaming_controls_from_state))
            self.state.onLiveConfigChanged.connect(self._sync_streaming_controls_from_state)
        if hasattr(self.state, "onStreamStateChanged"):
            self._state_connections.append((self.state.onStreamStateChanged, self._sync_streaming_controls_from_state))
            self.state.onStreamStateChanged.connect(self._sync_streaming_controls_from_state)
        if hasattr(self.state, "onOfflineModeChanged"):
            self._state_connections.append((self.state.onOfflineModeChanged, self._update_offline_mode_ui))
            self.state.onOfflineModeChanged.connect(self._update_offline_mode_ui)
        self._update_offline_mode_ui()
        if hasattr(self, "combo_rel_unit"):
            self._refresh_rel_unit_combo()

    def _update_offline_mode_ui(self, *args):
        offline = bool(getattr(self.state, "offline_mode", False)) if self.state is not None else False
        show_live = not offline
        if hasattr(self, "chk_follow_events"):
            self.chk_follow_events.setVisible(show_live)
        if hasattr(self, "btn_page_stream"):
            self.btn_page_stream.setVisible(True)
            self.btn_page_stream.setText("📼 Recording" if offline else "📡 Rec/Stream")
        if hasattr(self, "grp_streaming"):
            self.grp_streaming.setTitle(
                "Recording Settings" if offline else "Recording & Stream Settings"
            )
        for attr in (
            "grp_stream_status",
            "grp_stream_acq",
            "grp_stream_trig",
            "grp_stream_perf",
            "grp_stream_conn",
        ):
            grp = getattr(self, attr, None)
            if grp is not None:
                grp.setVisible(show_live)
        if hasattr(self, "grp_recording_dataset"):
            self.grp_recording_dataset.setVisible(True)
        if hasattr(self, "combo_channel"):
            self._refresh_channel_combo()

    def _find_parent_container(self, view: Optional[QWidget]) -> Optional[Any]:
        if view is None:
            return None
        if not self._is_view_alive(view):
            return None
        if view.__class__.__name__ == "ChannelGroupContainerView":
            return view
        curr = view.parentWidget() if hasattr(view, "parentWidget") else None
        while curr is not None:
            if curr.__class__.__name__ == "ChannelGroupContainerView":
                return curr
            curr = curr.parentWidget() if hasattr(curr, "parentWidget") else None
        win = self.window()
        if win is not None:
            for cgc in win.findChildren(QWidget):
                if cgc.__class__.__name__ == "ChannelGroupContainerView":
                    if hasattr(cgc, "sub_views") and view in cgc.sub_views:
                        return cgc
        return None

    def _refresh_unit_combo(self):
        curr_data = self.combo_unit.currentData()
        with QSignalBlocker(self.combo_unit):
            self.combo_unit.clear()
            self.combo_unit.addItem("(Follow Active Unit)", userData=None)
            if self.state and hasattr(self.state, "spike_groups") and self.state.spike_groups:
                for i, sg in enumerate(self.state.spike_groups):
                    u_name = getattr(sg.event, "name", f"unit_{i}") or f"unit_{i}"
                    ch = getattr(sg, "channel", "")
                    ch_info = f" [{ch}]" if ch else ""
                    self.combo_unit.addItem(f"Unit {i}: {u_name}{ch_info}", userData=i)
            restored = False
            if curr_data is not None:
                for idx in range(self.combo_unit.count()):
                    if self.combo_unit.itemData(idx) == curr_data:
                        self.combo_unit.setCurrentIndex(idx)
                        restored = True
                        break
            if not restored:
                self.combo_unit.setCurrentIndex(0)
        if hasattr(self, "combo_rel_unit"):
            self._refresh_rel_unit_combo()

    def _resolve_active_view_bound_unit(self, view: Optional[QWidget]) -> Optional[int]:
        if view is None or not self._is_view_alive(view):
            return None
        container = self._find_parent_container(view)
        if container is not None and hasattr(container, "channel_bar") and container.channel_bar is not None:
            return container.channel_bar.get_bound_unit()
        if hasattr(view, "channel_bar") and view.channel_bar is not None:
            return view.channel_bar.get_bound_unit()
        if hasattr(view, "get_target_unit_idx") and callable(getattr(view, "get_target_unit_idx")):
            if hasattr(view, "channel_bar") and hasattr(view.channel_bar, "is_unit_locked") and view.channel_bar.is_unit_locked():
                return view.get_target_unit_idx()
        return None

    def _on_state_unit_changed(self, *args):
        self._refresh_unit_combo()
        if self.active_view is not None:
            bound = self._resolve_active_view_bound_unit(self.active_view)
            with QSignalBlocker(self.combo_unit):
                target_idx = 0
                for idx in range(self.combo_unit.count()):
                    if self.combo_unit.itemData(idx) == bound:
                        target_idx = idx
                        break
                self.combo_unit.setCurrentIndex(target_idx)
            if hasattr(self, "unit_info_widget") and self.unit_info_widget is not None:
                self.unit_info_widget.set_target_unit(bound)
        else:
            if hasattr(self, "unit_info_widget") and self.unit_info_widget is not None:
                self.unit_info_widget.set_target_unit(None)
        if hasattr(self, "combo_rel_unit"):
            self._on_rel_state_updated()

    def _on_unit_selection_changed(self, idx: int):
        if self._block_updates or self.active_view is None:
            return
        selected_unit = self.combo_unit.itemData(idx)
        container = self._find_parent_container(self.active_view)
        if container is not None:
            # When within a channel group, changing unit affects all groups
            if hasattr(container, "channel_bar") and container.channel_bar is not None:
                container.channel_bar.bind_to_unit(selected_unit)
            if hasattr(container, "_sync_all_children"):
                container._sync_all_children()

            win = self.window()
            if win is not None:
                for cgc in win.findChildren(QWidget):
                    if cgc is not container and cgc.__class__.__name__ == "ChannelGroupContainerView":
                        if hasattr(cgc, "channel_bar") and cgc.channel_bar is not None:
                            cgc.channel_bar.bind_to_unit(selected_unit)
                        if hasattr(cgc, "_sync_all_children"):
                            cgc._sync_all_children()

            if hasattr(self.active_view, "channel_bar") and self.active_view.channel_bar is not None:
                self.active_view.channel_bar.bind_to_unit(selected_unit)
        else:
            if hasattr(self.active_view, "channel_bar") and self.active_view.channel_bar is not None:
                self.active_view.channel_bar.bind_to_unit(selected_unit)
            elif hasattr(self.active_view, "bind_to_unit"):
                self.active_view.bind_to_unit(selected_unit)
        if hasattr(self, "unit_info_widget") and self.unit_info_widget is not None:
            self.unit_info_widget.set_target_unit(selected_unit)
        self.settingsChanged.emit()

    def _get_active_channel_bar(self) -> Optional[ChannelGroupBar]:
        if self.active_view is None:
            return None
        if not self._is_view_alive(self.active_view):
            return None
        container = self._find_parent_container(self.active_view)
        if container is not None and hasattr(container, "channel_bar") and container.channel_bar is not None:
            return container.channel_bar
        if hasattr(self.active_view, "channel_bar") and self.active_view.channel_bar is not None:
            return self.active_view.channel_bar
        return None

    def _refresh_channel_combo(self):
        curr_data = self.combo_channel.currentData()
        target_bar = self._get_active_channel_bar()
        if target_bar is not None and curr_data is None:
            curr_data = target_bar.get_channel_mode()

        with QSignalBlocker(self.combo_channel):
            self.combo_channel.clear()
            self.combo_channel.addItem("Auto (Active Channel)", userData=(ChannelGroupBar.MODE_FOLLOW_GLOBAL, None))
            self.combo_channel.addItem("Unit Assigned Channels", userData=(ChannelGroupBar.MODE_FOLLOW_UNIT, None))
            self.combo_channel.addItem("Unit Detected Channels", userData=(ChannelGroupBar.MODE_UNIT_DETECTED, None))
            is_offline = bool(getattr(self.state, "offline_mode", False)) if self.state is not None else False
            curr_is_live = isinstance(curr_data, (tuple, list)) and len(curr_data) == 2 and curr_data[0] == ChannelGroupBar.MODE_FOLLOW_LIVE
            if not is_offline or curr_is_live:
                self.combo_channel.addItem("Auto (Live Stream Input)", userData=(ChannelGroupBar.MODE_FOLLOW_LIVE, None))

            if self.state:
                all_groups = self.state.get_all_channel_groups() if hasattr(self.state, "get_all_channel_groups") else {}
                if all_groups:
                    self.combo_channel.insertSeparator(self.combo_channel.count())
                    for g_name, g_chans in all_groups.items():
                        preview = f" ({len(g_chans)} ch: {', '.join(g_chans[:3])}{'...' if len(g_chans)>3 else ''})"
                        self.combo_channel.addItem(f"[Group] {g_name}{preview}", userData=(ChannelGroupBar.MODE_GROUP, g_name))

                self.combo_channel.insertSeparator(self.combo_channel.count())
                self.combo_channel.addItem("Shared Group A", userData=(ChannelGroupBar.MODE_SHARED_SET, "Shared Group A"))
                self.combo_channel.addItem("Shared Group B", userData=(ChannelGroupBar.MODE_SHARED_SET, "Shared Group B"))

                avail = self.state.get_available_channels() if hasattr(self.state, "get_available_channels") else []
                if avail:
                    self.combo_channel.insertSeparator(self.combo_channel.count())
                    for ch in avail:
                        self.combo_channel.addItem(ch, userData=(ChannelGroupBar.MODE_SINGLE, ch))

            restored = False
            if curr_data is not None and isinstance(curr_data, (tuple, list)) and len(curr_data) == 2:
                for idx in range(self.combo_channel.count()):
                    d = self.combo_channel.itemData(idx)
                    if isinstance(d, (tuple, list)) and len(d) == 2 and d[0] == curr_data[0] and (curr_data[1] is None or d[1] == curr_data[1]):
                        self.combo_channel.setCurrentIndex(idx)
                        restored = True
                        break
            if not restored:
                self.combo_channel.setCurrentIndex(0)

    def _build_panel_group_menu(self):
        menu = QMenu(self.btn_group_menu)
        menu.addAction("Edit Channels in Group...", self._open_channel_group_dialog)
        menu.addAction("Quick 4-Ch Tetrode Group", self._quick_select_tetrode)
        menu.addSeparator()
        menu.addAction("Shift Group -4 Channels", lambda: self._shift_channel_group(-4))
        menu.addAction("Shift Group +4 Channels", lambda: self._shift_channel_group(4))
        menu.addAction("Shift by Group Span (-N)", lambda: self._shift_group_by_span(-1))
        menu.addAction("Shift by Group Span (+N)", lambda: self._shift_group_by_span(1))
        menu.addSeparator()
        menu.addAction("Assign Group to Bound Unit", self._assign_group_to_unit)
        menu.addAction("Save Current Group as Named Preset...", self._save_group_preset)
        menu.addAction("Auto-Detect Unit Channels (Footprint)", self._auto_detect_unit_channels)
        self.btn_group_menu.setMenu(menu)

    def _on_channel_selection_changed(self, idx: int):
        if self._block_updates:
            return
        curr_data = self.combo_channel.itemData(idx)
        if curr_data is None or not isinstance(curr_data, (tuple, list)) or len(curr_data) != 2:
            return
        mode, val = curr_data
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            c_idx = target_bar.find_channel_data_index(mode, val)
            if c_idx >= 0 and target_bar.combo_channel.currentIndex() != c_idx:
                target_bar.combo_channel.setCurrentIndex(c_idx)
            elif c_idx < 0:
                if mode == ChannelGroupBar.MODE_SINGLE:
                    target_bar.bind_to_channel(str(val))
                elif mode == ChannelGroupBar.MODE_GROUP:
                    target_bar.bind_to_group(str(val))
                elif mode == ChannelGroupBar.MODE_FOLLOW_GLOBAL:
                    target_bar.set_channel_mode_global()
                elif mode == ChannelGroupBar.MODE_FOLLOW_LIVE:
                    target_bar.set_channel_mode_live()
                elif mode == ChannelGroupBar.MODE_FOLLOW_UNIT:
                    target_bar.set_channel_mode_unit()
                elif mode == ChannelGroupBar.MODE_UNIT_DETECTED:
                    target_bar.set_channel_mode_unit_detected()
                elif mode == ChannelGroupBar.MODE_SHARED_SET:
                    target_bar.bind_to_shared_set(str(val))

            container = self._find_parent_container(self.active_view)
            if container is not None and hasattr(container, "_sync_all_children"):
                container._sync_all_children()
            with QSignalBlocker(self.chk_multichannel):
                self.chk_multichannel.setChecked(target_bar.is_multichannel())
        elif self.state is not None:
            if mode == ChannelGroupBar.MODE_SINGLE and hasattr(self.state, "set_channel"):
                self.state.set_channel(str(val))
        self.settingsChanged.emit()

    def _on_multichannel_toggled(self, checked: bool):
        if self._block_updates:
            return
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            if target_bar.chk_multichannel.isChecked() != checked:
                target_bar.chk_multichannel.setChecked(checked)
            container = self._find_parent_container(self.active_view)
            if container is not None and hasattr(container, "_sync_all_children"):
                container._sync_all_children()
        self.settingsChanged.emit()

    def _shift_channel_group(self, step: int):
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            target_bar.shift_group(step)
            container = self._find_parent_container(self.active_view)
            if container is not None and hasattr(container, "_sync_all_children"):
                container._sync_all_children()
            self._sync_channel_selection_from_bar()
        elif self.state is not None:
            avail = self.state.get_available_channels() if hasattr(self.state, "get_available_channels") else []
            if avail:
                cur = getattr(self.state.analog_signal, "name", avail[0])
                shifted = self.state.shift_channels([cur], step=step)
                if shifted and hasattr(self.state, "set_channel"):
                    self.state.set_channel(shifted[0])
            self._refresh_channel_combo()
        self.settingsChanged.emit()

    def _shift_group_by_span(self, direction: int = 1):
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            target_bar.shift_group_by_span(direction)
            container = self._find_parent_container(self.active_view)
            if container is not None and hasattr(container, "_sync_all_children"):
                container._sync_all_children()
            self._sync_channel_selection_from_bar()

    def _open_channel_group_dialog(self):
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            target_bar.open_channel_group_dialog()
            container = self._find_parent_container(self.active_view)
            if container is not None and hasattr(container, "_sync_all_children"):
                container._sync_all_children()
            self._sync_channel_selection_from_bar()
        else:
            from .ChannelGroupBar import ChannelGroupDialog
            dlg = ChannelGroupDialog(parent=self, state=self.state)
            if dlg.exec() == QDialog.Accepted:
                self._refresh_channel_combo()

    def _quick_select_tetrode(self):
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            target_bar.quick_select_tetrode()
            container = self._find_parent_container(self.active_view)
            if container is not None and hasattr(container, "_sync_all_children"):
                container._sync_all_children()
            self._sync_channel_selection_from_bar()

    def _assign_group_to_unit(self):
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            target_bar.assign_group_to_unit()
            container = self._find_parent_container(self.active_view)
            if container is not None and hasattr(container, "_sync_all_children"):
                container._sync_all_children()
            self._sync_channel_selection_from_bar()

    def _save_group_preset(self):
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            target_bar.save_group_preset()
            self._refresh_channel_combo()

    def _auto_detect_unit_channels(self):
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            target_bar.auto_detect_unit_channels()
            container = self._find_parent_container(self.active_view)
            if container is not None and hasattr(container, "_sync_all_children"):
                container._sync_all_children()
            self._sync_channel_selection_from_bar()

    def _sync_channel_selection_from_bar(self):
        target_bar = self._get_active_channel_bar()
        if target_bar is not None:
            mode, val = target_bar.get_channel_mode()
            with QSignalBlocker(self.combo_channel):
                for idx in range(self.combo_channel.count()):
                    d = self.combo_channel.itemData(idx)
                    if isinstance(d, (tuple, list)) and len(d) == 2 and d[0] == mode and (val is None or d[1] == val):
                        self.combo_channel.setCurrentIndex(idx)
                        break
            with QSignalBlocker(self.chk_multichannel):
                self.chk_multichannel.setChecked(target_bar.is_multichannel())
            if hasattr(self, "channel_groups_editor") and self.channel_groups_editor is not None:
                self.channel_groups_editor.set_active_bar(target_bar)
        self._sync_follow_events_checkbox()

    def is_following_live_events(self) -> bool:
        """Determines if the active view / container / state is following live new events."""
        if self.active_view is not None and not self._is_view_alive(self.active_view):
            self.active_view = None
        target_bar = self._get_active_channel_bar()
        if target_bar is not None and hasattr(target_bar, "is_following_live_events"):
            return target_bar.is_following_live_events()
        container = self._find_parent_container(self.active_view)
        if container is not None and hasattr(container, "is_following_live_events"):
            return container.is_following_live_events()
        if self.state is not None and hasattr(self.state, "is_following_live_events"):
            return self.state.is_following_live_events()
        return self.chk_follow_events.isChecked()

    def set_follow_live_events(self, enable: bool = True):
        """Enables or disables following live new events."""
        target_bar = self._get_active_channel_bar()
        container = self._find_parent_container(self.active_view)
        if target_bar is not None and hasattr(target_bar, "set_follow_live_events"):
            target_bar.set_follow_live_events(enable)
        elif container is not None and hasattr(container, "set_follow_live_events"):
            container.set_follow_live_events(enable)
        elif self.state is not None and hasattr(self.state, "set_follow_live"):
            self.state.set_follow_live(enable)
        self._sync_follow_events_checkbox()

    def toggle_follow_live_events(self):
        """Toggles following live new events."""
        if self.state is not None and bool(getattr(self.state, "offline_mode", False)):
            return
        self.set_follow_live_events(not self.is_following_live_events())

    def _on_follow_events_toggled(self, checked: bool):
        if self._block_updates:
            return
        self.set_follow_live_events(checked)

    def _sync_follow_events_checkbox(self, *args):
        following = self.is_following_live_events()
        if self.chk_follow_events.isChecked() != following:
            with QSignalBlocker(self.chk_follow_events):
                self.chk_follow_events.setChecked(following)

    def _on_hide_top_bars_toggled(self, checked: bool):
        if self.state is not None:
            self.state.set_hide_view_top_bars(checked)

    def _on_hide_top_bars_state_changed(self, hide: bool):
        if self.chk_hide_top_bars.isChecked() != hide:
            with QSignalBlocker(self.chk_hide_top_bars):
                self.chk_hide_top_bars.setChecked(hide)
        from .helpers import apply_top_bars_visibility
        app = QApplication.instance()
        if app is not None:
            for top_w in app.topLevelWidgets():
                if top_w is not self:
                    apply_top_bars_visibility(top_w, hide)

    def closeEvent(self, event):
        if getattr(self, "_focus_connected", False):
            app = QApplication.instance()
            if app is not None:
                try:
                    app.focusChanged.disconnect(self._on_focus_changed)
                except (TypeError, RuntimeError):
                    pass
            self._focus_connected = False
        if hasattr(self, "_state_connections"):
            for sig, slot in self._state_connections:
                try:
                    sig.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
            self._state_connections.clear()
        self._disconnect_current_view()
        super().closeEvent(event)

    def _resolve_view(self, w: Optional[QWidget]) -> Optional[QWidget]:
        if w is None:
            return None
        # Check if w is part of ViewSettingsPanel itself
        curr = w
        while curr is not None:
            if curr is self:
                return (
                    self.active_view
                )  # User is interacting with ViewSettingsPanel; do not switch view!
            curr = curr.parentWidget() if hasattr(curr, "parentWidget") else None

        # Now search up for a view widget or dock area
        curr = w
        found_view = None
        while curr is not None:
            c_name = curr.__class__.__name__
            if any(
                k in c_name
                for k in (
                    "MultiTrace",
                    "SingleTrace",
                    "UnitView",
                    "UnitFootprint",
                    "UnitPG",
                    "ChannelGroupContainer",
                )
            ) or hasattr(curr, "populate_settings_panel"):
                found_view = curr
                break

            # Check CDockWidget unwrapping
            if (
                c_name == "CDockWidget"
                and hasattr(curr, "widget")
                and callable(getattr(curr, "widget"))
            ):
                try:
                    inner = curr.widget()
                    if inner is self:
                        return self.active_view
                    if inner is not None:
                        found_view = inner
                        break
                except TypeError:
                    pass

            # Check CDockWidgetTab unwrapping
            elif (
                c_name == "CDockWidgetTab"
                and hasattr(curr, "dockWidget")
                and callable(getattr(curr, "dockWidget"))
            ):
                try:
                    dw = curr.dockWidget()
                    inner = dw.widget() if dw is not None else None
                    if inner is self:
                        return self.active_view
                    if inner is not None:
                        found_view = inner
                        break
                except TypeError:
                    pass

            # Check CDockAreaWidget or title bar / tab bar having dockAreaWidget()
            if hasattr(curr, "dockAreaWidget") and callable(getattr(curr, "dockAreaWidget")):
                try:
                    area = curr.dockAreaWidget()
                    if area and hasattr(area, "currentDockWidget") and callable(getattr(area, "currentDockWidget")):
                        dw = area.currentDockWidget()
                        inner = dw.widget() if dw and hasattr(dw, "widget") else None
                        if inner is self:
                            return self.active_view
                        if inner is not None:
                            found_view = inner
                            break
                except TypeError:
                    pass

            # Check if curr itself is a CDockAreaWidget
            if hasattr(curr, "currentDockWidget") and callable(getattr(curr, "currentDockWidget")):
                try:
                    dw = curr.currentDockWidget()
                    inner = dw.widget() if dw and hasattr(dw, "widget") else None
                    if inner is self:
                        return self.active_view
                    if inner is not None:
                        found_view = inner
                        break
                except TypeError:
                    pass

            curr = curr.parentWidget() if hasattr(curr, "parentWidget") else None

        if found_view is not None:
            # If it's a ChannelGroupContainerView, see if w was inside one of its sub_views
            if hasattr(found_view, "sub_views") and len(found_view.sub_views) > 0:
                for sv in found_view.sub_views:
                    temp = w
                    while temp is not None and temp is not found_view:
                        if temp is sv:
                            return sv
                        temp = (
                            temp.parentWidget()
                            if hasattr(temp, "parentWidget")
                            else None
                        )
                # Check if w was in an area of container's dock_manager
                if hasattr(found_view, "dock_manager") and found_view.dock_manager is not None:
                    curr_d = w
                    while curr_d is not None and curr_d is not found_view:
                        if hasattr(curr_d, "dockAreaWidget") and callable(getattr(curr_d, "dockAreaWidget")):
                            area = curr_d.dockAreaWidget()
                            if area and hasattr(area, "currentDockWidget") and area.currentDockWidget():
                                candidate = area.currentDockWidget().widget()
                                if candidate in found_view.sub_views:
                                    return candidate
                        if hasattr(curr_d, "currentDockWidget") and callable(getattr(curr_d, "currentDockWidget")):
                            candidate = curr_d.currentDockWidget().widget()
                            if candidate in found_view.sub_views:
                                return candidate
                        curr_d = curr_d.parentWidget() if hasattr(curr_d, "parentWidget") else None
                    focused = found_view.dock_manager.focusedDockWidget()
                    if focused and hasattr(focused, "widget") and focused.widget() in found_view.sub_views:
                        return focused.widget()
                return found_view.sub_views[0]

            if self._is_configurable_view(found_view):
                return found_view
            return None
        return None

    def setActiveView(self, view: Optional[QWidget], force: bool = False):
        """Sets the active view to display/edit in this settings panel.
        Retains the latest valid configurable visualizer when non-configurable panels are clicked.
        """
        if self.is_pinned and not force:
            if not self._is_view_alive(self.pinned_view):
                self.is_pinned = False
                self.pinned_view = None
                with QSignalBlocker(self.btn_pin_view):
                    self.btn_pin_view.setChecked(False)
                self.refresh_target_views()
                self.pinStateChanged.emit(False, None)
            else:
                candidate = self._resolve_view(view) if view is not None else None
                if candidate is not self.pinned_view:
                    return

        if view is None:
            self._disconnect_current_view()
            self.lbl_view_title.setText("<b>No View Selected</b>")
            self.lbl_view_sub.setText("Click any view window to edit its settings.")
            if (
                hasattr(self, "_custom_plugin_grp")
                and self._custom_plugin_grp is not None
            ):
                self._custom_plugin_grp.setVisible(False)
                self._custom_plugin_grp.deleteLater()
                self._custom_plugin_grp = None
            if hasattr(self, "unit_info_widget") and self.unit_info_widget is not None:
                self.unit_info_widget.set_target_unit(None)
            self._update_page_visibility()
            self._block_updates = False
            return

        resolved = self._resolve_view(view)
        if not self._is_configurable_view(resolved):
            if self._is_configurable_view(self.active_view):
                return
            # Look through parent's dock_manager if available
            parent_widget = self.parent()
            found_fallback = None
            if (
                parent_widget is not None
                and hasattr(parent_widget, "dock_manager")
                and parent_widget.dock_manager is not None
            ):
                for dw in parent_widget.dock_manager.dockWidgets():
                    if hasattr(dw, "widget") and callable(getattr(dw, "widget")):
                        candidate = self._resolve_view(dw.widget())
                        if self._is_configurable_view(candidate):
                            found_fallback = candidate
                            break
            if found_fallback is not None:
                resolved = found_fallback
            else:
                return

        if force and self.is_pinned and view is not None:
            self.pinned_view = resolved

        if not force and self.active_view == resolved and self._is_view_alive(self.active_view):
            return

        if self._is_view_alive(self.active_view) and self.active_view is not resolved:
            self._nav_view_configs[id(self.active_view)] = self._capture_nav_config()

        self.active_view = resolved
        self._connect_active_state_signals(resolved)
        view = resolved
        self._block_updates = True
        try:
            # Hide all groups first
            self.placeholder.setVisible(False)
            self.grp_container.setVisible(False)
            self.grp_multitrace.setVisible(False)
            if hasattr(self, "mt_plot_manager"):
                self.mt_plot_manager.set_view(None)
            self.grp_singletrace.setVisible(False)
            self.grp_fixed.setVisible(False)
            self.grp_unit.setVisible(False)
            self.grp_navigation.setVisible(False)
            self._disconnect_navigation_signals()
            if hasattr(self, "_custom_plugin_grp") and self._custom_plugin_grp is not None:
                self._custom_plugin_grp.setVisible(False)
                self._custom_plugin_grp.deleteLater()
                self._custom_plugin_grp = None

            if view is None:
                self.lbl_view_title.setText("<b>No View Selected</b>")
                self.lbl_view_sub.setText("Click any view window to edit its settings.")
                self._update_page_visibility()
                return

            bound_unit = self._resolve_active_view_bound_unit(view)

            with QSignalBlocker(self.combo_unit):
                target_idx = 0
                for idx in range(self.combo_unit.count()):
                    if self.combo_unit.itemData(idx) == bound_unit:
                        target_idx = idx
                        break
                self.combo_unit.setCurrentIndex(target_idx)

            if hasattr(self, "unit_info_widget") and self.unit_info_widget is not None:
                self.unit_info_widget.set_target_unit(bound_unit)

            for sig, slot in getattr(self, "_current_view_connections", []):
                try:
                    sig.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
            if hasattr(self, "_current_view_connections"):
                self._current_view_connections.clear()

            target_bar = self._get_active_channel_bar()
            if target_bar is not None:
                self._sync_channel_selection_from_bar()
                try:
                    target_bar.bindingChanged.connect(self._on_active_bar_binding_changed)
                    self._current_view_connections.append((target_bar.bindingChanged, self._on_active_bar_binding_changed))
                except Exception:
                    pass
            else:
                self._refresh_channel_combo()
                self._sync_follow_events_checkbox()

            c_name = view.__class__.__name__
            self.lbl_view_title.setText(f"<b>{c_name}</b>")
            if self.is_pinned and self.pinned_view is view:
                self.lbl_view_sub.setText("📌 Pinned to window (fixed)")
            else:
                self.lbl_view_sub.setText("Settings follow this active view.")

            # Detect MultiTrace (Matplotlib or PG)
            if "MultiTraceView" in c_name or "MultiTracePGView" in c_name:
                self._populate_multitrace(view)

            # Detect SingleTrace (Matplotlib or PG)
            elif "SingleTraceView" in c_name or "SingleTracePGView" in c_name:
                self._populate_singletrace(view)

            # Detect MultiTraceFixed (Matplotlib or PG)
            elif "MultiTraceFixed" in c_name:
                self._populate_fixed(view)

            # Detect UnitView / UnitFootprint (Matplotlib or PG)
            elif "UnitView" in c_name or "UnitFootprint" in c_name or "UnitPG" in c_name:
                self._populate_unit(view)

            elif hasattr(view, "populate_settings_panel") and callable(
                getattr(view, "populate_settings_panel")
            ):
                self._custom_plugin_grp = QGroupBox(f"{c_name} Configuration")
                custom_form = QFormLayout(self._custom_plugin_grp)
                view.populate_settings_panel(self, custom_form)
                self.container_layout.insertWidget(
                    self.container_layout.count() - 1, self._custom_plugin_grp
                )

            else:
                self.placeholder.setText(
                    f"{c_name} has no view-specific visual parameters."
                )

            # Populate Channel Group Container controls if active view is or lives in a container
            parent_container = self._find_parent_container(view)
            if parent_container is not None:
                self._populate_container(parent_container)

            # Populate Navigation & Limits group if supported
            if (
                hasattr(view, "get_view_range")
                and callable(getattr(view, "get_view_range"))
            ) or hasattr(view, "ax"):
                self._populate_navigation(view)

            self._update_page_visibility()
        finally:
            self._block_updates = False

    def get_settings(self) -> dict:
        pinned_title = ""
        if self.is_pinned and self._is_view_alive(self.pinned_view):
            pinned_title = self._get_view_display_name(self.pinned_view)
        return {
            "current_page": self._current_page,
            "is_pinned": bool(self.is_pinned),
            "pinned_view_title": pinned_title,
            "navigation": self._capture_nav_config(),
        }

    def set_settings(self, s: dict):
        if not isinstance(s, dict):
            return
        page = s.get("current_page")
        if page in self._VALID_PAGES:
            self.set_settings_page(page)
        nav_cfg = s.get("navigation")
        if isinstance(nav_cfg, dict):
            self._apply_nav_config(nav_cfg)
        if s.get("is_pinned"):
            pinned_title = s.get("pinned_view_title") or ""
            target = None
            if pinned_title:
                mdi = self._find_mdi_view()
                if mdi is not None and hasattr(mdi, "dock_manager") and mdi.dock_manager is not None:
                    for dw in mdi.dock_manager.dockWidgets():
                        w = dw.widget() if hasattr(dw, "widget") else None
                        if w is None or isinstance(w, ViewSettingsPanel):
                            continue
                        if (dw.windowTitle() or w.__class__.__name__) == pinned_title:
                            target = w
                            break
                        if hasattr(w, "sub_views"):
                            for sv in getattr(w, "sub_views", []):
                                if self._get_view_display_name(sv) == pinned_title:
                                    target = sv
                                    break
                            if target is not None:
                                break
            if target is not None:
                self.pin_to_view(target)
        elif "is_pinned" in s and not s.get("is_pinned"):
            self.unpin_view()

    def _populate_multitrace(self, view):
        supports_plots = hasattr(view, "get_plot_specs") and callable(
            getattr(view, "get_plot_specs")
        )
        if hasattr(self, "mt_plot_manager"):
            self.mt_plot_manager.setVisible(supports_plots)
            if hasattr(self, "lbl_mt_plots"):
                self.lbl_mt_plots.setVisible(supports_plots)
            self.mt_plot_manager.set_view(view if supports_plots else None)

        # Scale mode
        cur_scale_mode = getattr(view, "scale_mode", "std")
        if hasattr(view, "get_settings") and callable(getattr(view, "get_settings")):
            try:
                cur_scale_mode = view.get_settings().get("scale_mode", cur_scale_mode)
            except Exception:
                pass
        idx = self.combo_mt_scale_mode.findText(cur_scale_mode)
        if idx >= 0:
            self.combo_mt_scale_mode.setCurrentIndex(idx)

        # Mode
        mode = getattr(view, "mode", "heatmap")
        if mode == "lines":
            self.combo_mt_mode.setCurrentIndex(1)
        elif mode == "unitonly":
            self.combo_mt_mode.setCurrentIndex(2)
        else:
            self.combo_mt_mode.setCurrentIndex(0)

        # Percentiles / Scale
        if hasattr(view, "lowerSpinBox") and hasattr(view, "upperSpinBox"):
            self.spin_mt_lower.setRange(
                view.lowerSpinBox.minimum(), view.lowerSpinBox.maximum()
            )
            self.spin_mt_upper.setRange(
                view.upperSpinBox.minimum(), view.upperSpinBox.maximum()
            )
            self.spin_mt_lower.setValue(float(view.lowerSpinBox.value()))
            self.spin_mt_upper.setValue(float(view.upperSpinBox.value()))

        # Checkboxes
        if hasattr(view, "lock_to_stimCheckBox"):
            self.chk_mt_lock_stim.setChecked(view.lock_to_stimCheckBox.isChecked())
        elif hasattr(view, "lock_to_stim"):
            self.chk_mt_lock_stim.setChecked(bool(view.lock_to_stim))

        if hasattr(view, "includeUnitCheckbox"):
            self.chk_mt_inc_unit.setChecked(view.includeUnitCheckbox.isChecked())

        if hasattr(view, "includeAllUnitsCheckBox"):
            self.chk_mt_inc_all.setChecked(view.includeAllUnitsCheckBox.isChecked())

    def _populate_singletrace(self, view):
        if hasattr(view, "channel_bar") and view.channel_bar is not None:
            self.chk_st_multi.setChecked(view.channel_bar.is_multichannel())
        elif hasattr(view, "chk_multichannel"):
            self.chk_st_multi.setChecked(view.chk_multichannel.isChecked())

        if hasattr(view, "chk_multichannel_conv"):
            self.chk_st_conv.setChecked(view.chk_multichannel_conv.isChecked())
        elif hasattr(view, "chk_conv_peaks"):
            self.chk_st_conv.setChecked(view.chk_conv_peaks.isChecked())

        if hasattr(view, "spin_chan_spacing"):
            self.spin_st_spacing.setValue(float(view.spin_chan_spacing.value()))
        elif hasattr(view, "spacing"):
            self.spin_st_spacing.setValue(float(view.spacing))

        if hasattr(view, "select_local_maxima_width"):
            self.spin_st_maxima.setValue(int(view.select_local_maxima_width))

    def _populate_fixed(self, view):
        # Scale mode
        cur_scale_mode = "mV"
        if hasattr(view, "get_settings") and callable(getattr(view, "get_settings")):
            try:
                cur_scale_mode = view.get_settings().get("scale_mode", cur_scale_mode)
            except Exception:
                pass
        elif hasattr(view, "settings") and isinstance(view.settings, dict):
            cur_scale_mode = view.settings.get("scale_mode", cur_scale_mode)
        if hasattr(self, "combo_fix_scale_mode"):
            idx = self.combo_fix_scale_mode.findText(cur_scale_mode)
            if idx >= 0:
                self.combo_fix_scale_mode.setCurrentIndex(idx)

        if hasattr(self, "combo_fix_axis_mode"):
            if hasattr(view, "y_axis_combo"):
                self.combo_fix_axis_mode.setCurrentIndex(
                    view.y_axis_combo.currentIndex()
                )
            elif hasattr(view, "settings") and "y_axis_mode" in view.settings:
                idx = 1 if view.settings.get("y_axis_mode") == "time" else 0
                self.combo_fix_axis_mode.setCurrentIndex(idx)

        if hasattr(view, "scale_spinner"):
            self.spin_fix_scale.setValue(float(view.scale_spinner.value()))
        elif hasattr(view, "scale"):
            self.spin_fix_scale.setValue(float(view.scale))

        if hasattr(view, "pre_spinner"):
            self.spin_fix_pre.setValue(int(view.pre_spinner.value()))
        elif hasattr(view, "pre_sweeps"):
            self.spin_fix_pre.setValue(int(view.pre_sweeps))

        if hasattr(view, "post_spinner"):
            self.spin_fix_post.setValue(int(view.post_spinner.value()))
        elif hasattr(view, "post_sweeps"):
            self.spin_fix_post.setValue(int(view.post_sweeps))

        if hasattr(self, "spin_fix_time_window"):
            if hasattr(view, "time_window_spinner"):
                self.spin_fix_time_window.setValue(
                    float(view.time_window_spinner.value())
                )
            elif hasattr(view, "settings") and "time_window_s" in view.settings:
                self.spin_fix_time_window.setValue(
                    float(view.settings.get("time_window_s", 10.0))
                )

    def _populate_unit(self, view):
        if hasattr(view, "chk_show_neighbors"):
            self.chk_unit_neighbors.setChecked(view.chk_show_neighbors.isChecked())

        if hasattr(view, "spin_window_ms"):
            self.spin_unit_window.setValue(float(view.spin_window_ms.value()))
        elif hasattr(view, "window_size"):
            self.spin_unit_window.setValue(float(view.window_size))

        if hasattr(view, "spin_last_n"):
            self.spin_unit_last_n.setValue(int(view.spin_last_n.value()))

    # ---------------------------------------------------------
    # Shared Visual Settings Broadcasting
    # ---------------------------------------------------------
    def _on_active_bar_binding_changed(self):
        self._sync_channel_selection_from_bar()
        if self.active_view is not None and self._is_view_alive(self.active_view):
            bound = self._resolve_active_view_bound_unit(self.active_view)
            with QSignalBlocker(self.combo_unit):
                target_idx = 0
                for idx in range(self.combo_unit.count()):
                    if self.combo_unit.itemData(idx) == bound:
                        target_idx = idx
                        break
                self.combo_unit.setCurrentIndex(target_idx)
            if hasattr(self, "unit_info_widget") and self.unit_info_widget is not None:
                self.unit_info_widget.set_target_unit(bound)

    def _broadcast_shared_visual_settings(self, **kwargs):
        if (
            not hasattr(self, "chk_sync_group_visuals")
            or not self.chk_sync_group_visuals.isChecked()
            or not kwargs
        ):
            return

        clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
        if not clean_kwargs:
            return

        # 1. Broadcast to ChannelGroupContainerView if active view lives inside one
        container = self._find_parent_container(self.active_view)
        if container is not None:
            if (
                hasattr(container, "chk_sync_visuals")
                and not container.chk_sync_visuals.isChecked()
            ):
                pass
            else:
                if (
                    getattr(container, "view_state", None) is not None
                    and hasattr(container.view_state, "update_visual_settings")
                ):
                    container.view_state.update_visual_settings(**clean_kwargs)
                if hasattr(container, "sub_views"):
                    for sv in container.sub_views:
                        if sv is not self.active_view and hasattr(sv, "apply_shared_visual_settings"):
                            sv.apply_shared_visual_settings(clean_kwargs)

        # 2. Broadcast to shared channel set if bound to one
        target_bar = self._get_active_channel_bar()
        if target_bar is not None and hasattr(target_bar, "get_channel_mode"):
            mode, val = target_bar.get_channel_mode()
            if (
                mode == ChannelGroupBar.MODE_SHARED_SET
                and val
                and self.state is not None
                and hasattr(self.state, "update_shared_visual_settings")
            ):
                self.state.update_shared_visual_settings(val, **clean_kwargs)

    # ---------------------------------------------------------
    # Event Handlers to update active view
    # ---------------------------------------------------------
    def _on_mt_scale_mode_changed(self, text: str):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "scale_mode_combo"):
            self.active_view.scale_mode_combo.setCurrentText(text)
        elif hasattr(self.active_view, "_on_scale_mode_changed"):
            self.active_view.scale_mode = text
            self.active_view._on_scale_mode_changed(text)
        elif hasattr(self.active_view, "set_settings"):
            self.active_view.set_settings({"scale_mode": text})
        self._broadcast_shared_visual_settings(scale_mode=text)
        self.settingsChanged.emit()

    def _on_fix_scale_mode_changed(self, text: str):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "scale_mode_combo"):
            self.active_view.scale_mode_combo.setCurrentText(text)
        elif hasattr(self.active_view, "set_scale_setting"):
            self.active_view.set_scale_setting(text)
        elif hasattr(self.active_view, "set_settings"):
            self.active_view.set_settings({"scale_mode": text})
        self._broadcast_shared_visual_settings(scale_mode=text)
        self.settingsChanged.emit()

    def _on_mt_mode_changed(self, idx: int):
        if self._block_updates or not self.active_view:
            return
        modes = ["heatmap", "lines", "unitonly"]
        m = modes[idx]
        if hasattr(self.active_view, "set_mode"):
            self.active_view.set_mode(m)
        elif hasattr(self.active_view, "mode"):
            self.active_view.mode = m
            if hasattr(self.active_view, "update_axis"):
                self.active_view.update_axis()
            elif hasattr(self.active_view, "update_plot"):
                self.active_view.update_plot()
            elif hasattr(self.active_view, "setup_figure"):
                self.active_view.setup_figure()
        self.settingsChanged.emit()

    def _on_mt_percentiles_changed(self):
        if self._block_updates or not self.active_view:
            return
        low = self.spin_mt_lower.value()
        high = self.spin_mt_upper.value()
        if hasattr(self.active_view, "lowerSpinBox"):
            self.active_view.lowerSpinBox.setValue(low)
        if hasattr(self.active_view, "upperSpinBox"):
            self.active_view.upperSpinBox.setValue(high)
        if hasattr(self.active_view, "set_percentiles"):
            self.active_view.set_percentiles(low, high)
        elif hasattr(self.active_view, "update_axis"):
            self.active_view.update_axis()
        self._broadcast_shared_visual_settings(color_scale=(float(low), float(high)))
        self.settingsChanged.emit()

    def _on_mt_lock_stim_toggled(self, checked: bool):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "lock_to_stimCheckBox"):
            self.active_view.lock_to_stimCheckBox.setChecked(checked)
        elif hasattr(self.active_view, "lock_to_stim"):
            self.active_view.lock_to_stim = checked
            if hasattr(self.active_view, "update_axis"):
                self.active_view.update_axis()
        self.settingsChanged.emit()

    def _on_mt_inc_unit_toggled(self, checked: bool):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "includeUnitCheckbox"):
            self.active_view.includeUnitCheckbox.setChecked(checked)
        elif hasattr(self.active_view, "update_axis"):
            self.active_view.update_axis()
        self.settingsChanged.emit()

    def _on_mt_inc_all_toggled(self, checked: bool):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "includeAllUnitsCheckBox"):
            self.active_view.includeAllUnitsCheckBox.setChecked(checked)
        elif hasattr(self.active_view, "update_axis"):
            self.active_view.update_axis()
        self.settingsChanged.emit()

    def _on_mt_poly_clicked(self):
        if not self.active_view:
            return
        if hasattr(self.active_view, "polySelectButton"):
            self.active_view.polySelectButton.click()
        elif hasattr(self.active_view, "toggle_polySelector"):
            self.active_view.toggle_polySelector()

    def _on_mt_del_clicked(self):
        if not self.active_view:
            return
        if hasattr(self.active_view, "deleterButton"):
            self.active_view.deleterButton.click()
        elif hasattr(self.active_view, "toggle_deleter"):
            self.active_view.toggle_deleter()

    def _on_st_multi_toggled(self, checked: bool):
        if self._block_updates or not self.active_view:
            return
        if (
            hasattr(self.active_view, "channel_bar")
            and self.active_view.channel_bar is not None
        ):
            self.active_view.channel_bar.chk_multichannel.setChecked(checked)
        elif hasattr(self.active_view, "chk_multichannel"):
            self.active_view.chk_multichannel.setChecked(checked)
        self.settingsChanged.emit()

    def _on_st_conv_toggled(self, checked: bool):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "chk_multichannel_conv"):
            self.active_view.chk_multichannel_conv.setChecked(checked)
        elif hasattr(self.active_view, "chk_conv_peaks"):
            self.active_view.chk_conv_peaks.setChecked(checked)
        self.settingsChanged.emit()

    def _on_st_spacing_changed(self, val: float):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "spin_chan_spacing"):
            self.active_view.spin_chan_spacing.setValue(int(round(val)))
        elif hasattr(self.active_view, "spin_spacing"):
            self.active_view.spin_spacing.setValue(val)
        elif hasattr(self.active_view, "spacing"):
            self.active_view.spacing = val
            if hasattr(self.active_view, "update_plot"):
                self.active_view.update_plot()
        self.settingsChanged.emit()

    def _on_st_maxima_changed(self, val: int):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "select_local_maxima_width"):
            self.active_view.select_local_maxima_width = val
        self.settingsChanged.emit()

    def _on_fix_scale_changed(self, val: float):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "scale_spinner"):
            self.active_view.scale_spinner.setValue(val)
        elif hasattr(self.active_view, "scale"):
            self.active_view.scale = val
            if hasattr(self.active_view, "update_plot"):
                self.active_view.update_plot()
            elif hasattr(self.active_view, "plot"):
                self.active_view.plot()
        self._broadcast_shared_visual_settings(trace_scale=float(val))
        self.settingsChanged.emit()

    def _on_fix_sweeps_changed(self):
        if self._block_updates or not self.active_view:
            return
        pre = self.spin_fix_pre.value()
        post = self.spin_fix_post.value()
        if hasattr(self.active_view, "pre_spinner"):
            self.active_view.pre_spinner.setValue(pre)
        elif hasattr(self.active_view, "pre_sweeps"):
            self.active_view.pre_sweeps = pre

        if hasattr(self.active_view, "post_spinner"):
            self.active_view.post_spinner.setValue(post)
        elif hasattr(self.active_view, "post_sweeps"):
            self.active_view.post_sweeps = post

        if hasattr(self.active_view, "update_plot"):
            self.active_view.update_plot()
        elif hasattr(self.active_view, "plot"):
            self.active_view.plot()
        self.settingsChanged.emit()

    def _on_fix_axis_mode_changed(self, idx: int):
        if self._block_updates or not self.active_view:
            return
        mode = "time" if idx == 1 else "sweep"
        if hasattr(self.active_view, "set_settings"):
            self.active_view.set_settings({"y_axis_mode": mode})
        elif hasattr(self.active_view, "y_axis_combo"):
            self.active_view.y_axis_combo.setCurrentIndex(idx)
        self.settingsChanged.emit()

    def _on_fix_time_window_changed(self, val: float):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "set_settings"):
            self.active_view.set_settings({"time_window_s": val})
        elif hasattr(self.active_view, "time_window_spinner"):
            self.active_view.time_window_spinner.setValue(val)
        self.settingsChanged.emit()

    def _on_unit_neighbors_toggled(self, checked: bool):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "chk_show_neighbors"):
            self.active_view.chk_show_neighbors.setChecked(checked)
        self.settingsChanged.emit()

    def _on_unit_window_changed(self, val: float):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "spin_window_ms"):
            self.active_view.spin_window_ms.setValue(val)
        elif hasattr(self.active_view, "window_size"):
            self.active_view.window_size = val
            if hasattr(self.active_view, "update_plot"):
                self.active_view.update_plot()
        self.settingsChanged.emit()

    def _on_unit_last_n_changed(self, val: int):
        if self._block_updates or not self.active_view:
            return
        if hasattr(self.active_view, "spin_last_n"):
            self.active_view.spin_last_n.setValue(val)
        self.settingsChanged.emit()

    # ---------------------------------------------------------
    # Navigation & Limits Handlers
    # ---------------------------------------------------------
    def _get_effective_state(self, view=None):
        if self.state is not None:
            return self.state
        if view is not None:
            return getattr(view, "state", None)
        if self._is_view_alive(self.active_view):
            return getattr(self.active_view, "state", None)
        return None

    def _get_active_view_range(self, view=None):
        target = view if view is not None else self.active_view
        if not self._is_view_alive(target):
            return None
        if hasattr(target, "get_view_range") and callable(
            getattr(target, "get_view_range")
        ):
            (xmin, xmax), (ymin, ymax) = target.get_view_range()
            return (float(min(xmin, xmax)), float(max(xmin, xmax))), (
                float(min(ymin, ymax)),
                float(max(ymin, ymax)),
            )
        if hasattr(target, "ax"):
            xlim = target.ax.get_xlim()
            ylim = target.ax.get_ylim()
            return (float(min(xlim)), float(max(xlim))), (
                float(min(ylim)),
                float(max(ylim)),
            )
        return None

    def _apply_raw_view_range(self, view, x_range=None, y_range=None):
        if not self._is_view_alive(view):
            return
        if hasattr(view, "set_view_range") and callable(getattr(view, "set_view_range")):
            view.set_view_range(x_range, y_range)
        elif hasattr(view, "ax"):
            if x_range is not None:
                view.ax.set_xlim(x_range[0], x_range[1])
            if y_range is not None:
                view.ax.set_ylim(y_range[0], y_range[1])
            if hasattr(view, "view") and hasattr(view.view, "draw_idle"):
                view.view.draw_idle()
            elif hasattr(view, "canvas") and hasattr(view.canvas, "draw_idle"):
                view.canvas.draw_idle()

    def _capture_nav_config(self) -> Dict[str, Any]:
        if not hasattr(self, "combo_range_mode"):
            return {}
        return {
            "range_mode": int(self.combo_range_mode.currentIndex()),
            "x_unit": self.combo_x_unit.currentData() if hasattr(self, "combo_x_unit") else "native",
            "rel_unit": self.combo_rel_unit.currentData() if hasattr(self, "combo_rel_unit") else "tracked",
            "rel_anchor": self.combo_rel_anchor.currentData() if hasattr(self, "combo_rel_anchor") else "at_stim",
            "rel_track_stim": bool(self.chk_rel_track_stim.isChecked()) if hasattr(self, "chk_rel_track_stim") else True,
            "rel_stim": int(self.spin_rel_stim.value()) if hasattr(self, "spin_rel_stim") else 0,
            "rel_follow": bool(self.chk_rel_follow.isChecked()) if hasattr(self, "chk_rel_follow") else False,
            "rel_apply_x": bool(self.chk_rel_apply_x.isChecked()) if hasattr(self, "chk_rel_apply_x") else True,
            "rel_apply_y": bool(self.chk_rel_apply_y.isChecked()) if hasattr(self, "chk_rel_apply_y") else True,
            "rel_sym_x": bool(self.chk_rel_sym_x.isChecked()) if hasattr(self, "chk_rel_sym_x") else False,
            "rel_sym_y": bool(self.chk_rel_sym_y.isChecked()) if hasattr(self, "chk_rel_sym_y") else False,
        }

    def _apply_nav_config(self, cfg: Dict[str, Any]):
        if not isinstance(cfg, dict) or not hasattr(self, "combo_range_mode"):
            return
        prev_block = self._block_updates
        self._block_updates = True
        try:
            if "range_mode" in cfg:
                rm = int(cfg["range_mode"])
                if 0 <= rm < self.combo_range_mode.count():
                    self.combo_range_mode.setCurrentIndex(rm)
                    if hasattr(self, "range_stack") and rm < self.range_stack.count():
                        self.range_stack.setCurrentIndex(rm)
            if "x_unit" in cfg and hasattr(self, "combo_x_unit"):
                for i in range(self.combo_x_unit.count()):
                    if self.combo_x_unit.itemData(i) == cfg["x_unit"]:
                        self.combo_x_unit.setCurrentIndex(i)
                        break
            if "rel_unit" in cfg and hasattr(self, "combo_rel_unit"):
                for i in range(self.combo_rel_unit.count()):
                    if self.combo_rel_unit.itemData(i) == cfg["rel_unit"]:
                        self.combo_rel_unit.setCurrentIndex(i)
                        break
            if "rel_anchor" in cfg and hasattr(self, "combo_rel_anchor"):
                for i in range(self.combo_rel_anchor.count()):
                    if self.combo_rel_anchor.itemData(i) == cfg["rel_anchor"]:
                        self.combo_rel_anchor.setCurrentIndex(i)
                        break
            if "rel_track_stim" in cfg and hasattr(self, "chk_rel_track_stim"):
                self.chk_rel_track_stim.setChecked(bool(cfg["rel_track_stim"]))
            if "rel_stim" in cfg and hasattr(self, "spin_rel_stim") and not self.chk_rel_track_stim.isChecked():
                self.spin_rel_stim.setValue(int(cfg["rel_stim"]))
            if "rel_follow" in cfg and hasattr(self, "chk_rel_follow"):
                self.chk_rel_follow.setChecked(bool(cfg["rel_follow"]))
            if "rel_apply_x" in cfg and hasattr(self, "chk_rel_apply_x"):
                self.chk_rel_apply_x.setChecked(bool(cfg["rel_apply_x"]))
            if "rel_apply_y" in cfg and hasattr(self, "chk_rel_apply_y"):
                self.chk_rel_apply_y.setChecked(bool(cfg["rel_apply_y"]))
            if "rel_sym_x" in cfg and hasattr(self, "chk_rel_sym_x"):
                self.chk_rel_sym_x.setChecked(bool(cfg["rel_sym_x"]))
            if "rel_sym_y" in cfg and hasattr(self, "chk_rel_sym_y"):
                self.chk_rel_sym_y.setChecked(bool(cfg["rel_sym_y"]))
            self._update_rel_axis_enabled_states()
        finally:
            self._block_updates = prev_block

    # --- Unit conversion helpers for X & Y limits ---
    def _get_view_native_x_unit(self, view=None) -> str:
        target = view if view is not None else self.active_view
        cls_name = target.__class__.__name__ if target is not None else ""
        if cls_name in (
            "SingleTracePGView",
            "SingleTraceView",
            "MultiTraceFixedPGView",
            "MultiTraceFixedView",
        ):
            return "s"
        if cls_name in ("UnitPGView", "UnitView"):
            return "ms"
        return "samples"

    def _get_view_native_y_unit(self, view=None) -> str:
        target = view if view is not None else self.active_view
        cls_name = target.__class__.__name__ if target is not None else ""
        if cls_name in (
            "SingleTracePGView",
            "SingleTraceView",
            "MultiTraceFixedPGView",
            "MultiTraceFixedView",
        ):
            return "mV"
        if cls_name == "MultiTracePGView" and getattr(target, "y_axis_mode", "sweep") == "time":
            return "s"
        return "sweeps"

    def _get_effective_x_unit(self, view=None) -> str:
        sel = self.combo_x_unit.currentData() if hasattr(self, "combo_x_unit") else "native"
        if not sel or sel == "native":
            return self._get_view_native_x_unit(view)
        return str(sel)

    def _native_x_to_display(self, val_native: float, view=None, is_delta: bool = False) -> float:
        from .shared_viewport import get_sampling_rate_hz, sample_to_ms

        native_u = self._get_view_native_x_unit(view)
        disp_u = self._get_effective_x_unit(view)
        if native_u == disp_u:
            return float(val_native)

        state = self._get_effective_state(view)
        sr_hz = get_sampling_rate_hz(state) or 0.0
        pre_offset_s = float(getattr(state, "pre_offset_s", 0.0) or 0.0) if state is not None else 0.0

        # Convert native -> ms
        if native_u == "ms":
            val_ms = float(val_native)
        elif native_u == "s":
            val_ms = float(val_native) * 1000.0
        else:  # samples
            if sr_hz <= 0:
                return float(val_native)
            val_ms = (float(val_native) / sr_hz) * 1000.0 if is_delta else sample_to_ms(val_native, sr_hz, pre_offset_s)

        # Convert ms -> disp_u
        if disp_u == "ms":
            return val_ms
        if disp_u == "s":
            return val_ms / 1000.0
        # samples
        if sr_hz <= 0:
            return float(val_native)
        from .shared_viewport import ms_to_sample
        return (val_ms / 1000.0) * sr_hz if is_delta else ms_to_sample(val_ms, sr_hz, pre_offset_s)

    def _display_x_to_native(self, val_display: float, view=None, is_delta: bool = False) -> float:
        from .shared_viewport import get_sampling_rate_hz, ms_to_sample, sample_to_ms

        native_u = self._get_view_native_x_unit(view)
        disp_u = self._get_effective_x_unit(view)
        if native_u == disp_u:
            return float(val_display)

        state = self._get_effective_state(view)
        sr_hz = get_sampling_rate_hz(state) or 0.0
        pre_offset_s = float(getattr(state, "pre_offset_s", 0.0) or 0.0) if state is not None else 0.0

        # Convert disp_u -> ms
        if disp_u == "ms":
            val_ms = float(val_display)
        elif disp_u == "s":
            val_ms = float(val_display) * 1000.0
        else:  # samples
            if sr_hz <= 0:
                return float(val_display)
            val_ms = (float(val_display) / sr_hz) * 1000.0 if is_delta else sample_to_ms(val_display, sr_hz, pre_offset_s)

        # Convert ms -> native_u
        if native_u == "ms":
            return val_ms
        if native_u == "s":
            return val_ms / 1000.0
        # samples
        if sr_hz <= 0:
            return float(val_display)
        return (val_ms / 1000.0) * sr_hz if is_delta else ms_to_sample(val_ms, sr_hz, pre_offset_s)

    def _update_limit_spinbox_units(self, view=None):
        x_u = self._get_effective_x_unit(view)
        y_u = self._get_view_native_y_unit(view)

        x_suffix_map = {"samples": " samp", "ms": " ms", "s": " s"}
        x_step_map = {"samples": 10.0, "ms": 1.0, "s": 0.005}
        x_dec_map = {"samples": 2, "ms": 3, "s": 4}

        y_suffix_map = {"sweeps": " sw", "s": " s", "mV": " mV"}
        y_step_map = {"sweeps": 1.0, "s": 1.0, "mV": 0.1}
        y_dec_map = {"sweeps": 2, "s": 3, "mV": 4}

        x_suf = x_suffix_map.get(x_u, "")
        x_step = x_step_map.get(x_u, 1.0)
        x_dec = x_dec_map.get(x_u, 4)

        y_suf = y_suffix_map.get(y_u, "")
        y_step = y_step_map.get(y_u, 1.0)
        y_dec = y_dec_map.get(y_u, 4)

        for sp in (
            self.spin_xlim_min,
            self.spin_xlim_max,
            self.spin_x_center,
            self.spin_x_width,
            self.spin_x_rel_min,
            self.spin_x_rel_max,
        ):
            with QSignalBlocker(sp):
                sp.setSuffix(x_suf)
                sp.setSingleStep(x_step)
                sp.setDecimals(x_dec)

        for sp in (
            self.spin_ylim_min,
            self.spin_ylim_max,
            self.spin_y_center,
            self.spin_y_height,
            self.spin_y_rel_min,
            self.spin_y_rel_max,
        ):
            with QSignalBlocker(sp):
                sp.setSuffix(y_suf)
                sp.setSingleStep(y_step)
                sp.setDecimals(y_dec)

    def _on_x_unit_changed(self, idx: int):
        if self._block_updates:
            return
        self._block_updates = True
        try:
            self._update_limit_spinbox_units(self.active_view)
            vr = self._get_active_view_range(self.active_view)
            if vr is not None:
                (xmin, xmax), (ymin, ymax) = vr
                self._populate_range_spinboxes(
                    xmin, xmax, ymin, ymax, view=self.active_view
                )
        finally:
            self._block_updates = False

    # --- Zoom History (Back / Forward) ---
    def _update_nav_history_buttons(self, view=None):
        if not hasattr(self, "btn_nav_back"):
            return
        target = view if view is not None else self.active_view
        if not self._is_view_alive(target):
            self.btn_nav_back.setEnabled(False)
            self.btn_nav_forward.setEnabled(False)
            return
        vid = id(target)
        hist = self._nav_history.get(vid, [])
        idx = self._nav_history_idx.get(vid, -1)
        self.btn_nav_back.setEnabled(idx > 0)
        self.btn_nav_forward.setEnabled(0 <= idx < len(hist) - 1)

    def _record_nav_history(self, view, x_range, y_range):
        if self._nav_restoring_history or not self._is_view_alive(view):
            return
        vid = id(view)
        hist = self._nav_history.setdefault(vid, [])
        idx = self._nav_history_idx.get(vid, -1)
        entry = (
            (float(x_range[0]), float(x_range[1])),
            (float(y_range[0]), float(y_range[1])),
        )
        if 0 <= idx < len(hist):
            cur_x, cur_y = hist[idx]
            if (
                abs(cur_x[0] - entry[0][0]) < 1e-6
                and abs(cur_x[1] - entry[0][1]) < 1e-6
                and abs(cur_y[0] - entry[1][0]) < 1e-6
                and abs(cur_y[1] - entry[1][1]) < 1e-6
            ):
                self._update_nav_history_buttons(view)
                return
            del hist[idx + 1 :]
        hist.append(entry)
        if len(hist) > 50:
            hist.pop(0)
        self._nav_history_idx[vid] = len(hist) - 1
        self._update_nav_history_buttons(view)

    def _step_nav_history(self, delta: int):
        if not self._is_view_alive(self.active_view):
            return
        vid = id(self.active_view)
        hist = self._nav_history.get(vid, [])
        idx = self._nav_history_idx.get(vid, -1)
        new_idx = idx + delta
        if not (0 <= new_idx < len(hist)):
            return
        self._nav_history_idx[vid] = new_idx
        x_range, y_range = hist[new_idx]
        self._nav_restoring_history = True
        self._block_updates = True
        try:
            self._apply_raw_view_range(self.active_view, x_range, y_range)
            self._populate_range_spinboxes(
                x_range[0], x_range[1], y_range[0], y_range[1], view=self.active_view
            )
        finally:
            self._block_updates = False
            self._nav_restoring_history = False
        self._update_nav_history_buttons(self.active_view)
        self.settingsChanged.emit()

    def _on_nav_back_clicked(self):
        self._step_nav_history(-1)

    def _on_nav_forward_clicked(self):
        self._step_nav_history(1)

    # --- Relative (unit & stimulus) helpers ---
    def _refresh_rel_unit_combo(self):
        if not hasattr(self, "combo_rel_unit"):
            return
        state = self._get_effective_state()
        curr_data = self.combo_rel_unit.currentData()
        with QSignalBlocker(self.combo_rel_unit):
            self.combo_rel_unit.clear()
            self.combo_rel_unit.addItem("(Tracked / Active Unit)", userData="tracked")
            self.combo_rel_unit.addItem("(None)", userData=None)
            if state is not None and getattr(state, "spike_groups", None):
                for i, sg in enumerate(state.spike_groups):
                    u_name = getattr(getattr(sg, "event", None), "name", None) or f"unit_{i}"
                    ch = getattr(sg, "channel", "")
                    ch_info = f" [{ch}]" if ch else ""
                    self.combo_rel_unit.addItem(f"Unit {i}: {u_name}{ch_info}", userData=i)
            restored = False
            for idx in range(self.combo_rel_unit.count()):
                if self.combo_rel_unit.itemData(idx) == curr_data:
                    self.combo_rel_unit.setCurrentIndex(idx)
                    restored = True
                    break
            if not restored:
                self.combo_rel_unit.setCurrentIndex(0)

    def _sync_rel_stim_widget(self, state=None):
        if not hasattr(self, "spin_rel_stim"):
            return
        st = state if state is not None else self._get_effective_state()
        ev = getattr(st, "event_signal", None) if st is not None else None
        max_stim = max(0, len(ev) - 1) if ev is not None and len(ev) > 0 else 10_000_000
        with QSignalBlocker(self.spin_rel_stim):
            self.spin_rel_stim.setMaximum(max_stim)
            if self.chk_rel_track_stim.isChecked():
                cur_stim = int(getattr(st, "stimno", 0) or 0) if st is not None else 0
                cur_stim = max(0, min(cur_stim, max_stim))
                self.spin_rel_stim.setValue(cur_stim)
        self.spin_rel_stim.setEnabled(not self.chk_rel_track_stim.isChecked())

    def _update_rel_axis_enabled_states(self):
        if not hasattr(self, "chk_rel_apply_x"):
            return
        en_x = self.chk_rel_apply_x.isChecked()
        sym_x = self.chk_rel_sym_x.isChecked()
        self.spin_x_rel_max.setEnabled(en_x)
        self.chk_rel_sym_x.setEnabled(en_x)
        self.spin_x_rel_min.setEnabled(en_x and not sym_x)

        en_y = self.chk_rel_apply_y.isChecked()
        sym_y = self.chk_rel_sym_y.isChecked()
        self.spin_y_rel_max.setEnabled(en_y)
        self.chk_rel_sym_y.setEnabled(en_y)
        self.spin_y_rel_min.setEnabled(en_y and not sym_y)

    def _get_unit_all_spikes(self, state, sg):
        """Return ``(sweeps_np, samples_np)`` as 1D arrays for all valid spikes of ``sg``."""
        import numpy as np
        from .shared_viewport import get_sampling_rate_hz

        if sg is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

        sr_hz = get_sampling_rate_hz(state)
        pre_offset_s = float(getattr(state, "pre_offset_s", 0.0) or 0.0) if state is not None else 0.0
        event_signal = getattr(state, "event_signal", None) if state is not None else None
        window_size = getattr(state, "window_size", None) if state is not None else None

        if (
            event_signal is not None
            and len(event_signal) > 0
            and sr_hz
            and sr_hz > 0
            and hasattr(sg, "get_valid_sweep_indices_and_samples")
        ):
            try:
                sweeps, samples = sg.get_valid_sweep_indices_and_samples(
                    event_signal, sr_hz, window_size, pre_offset_s=pre_offset_s
                )
                if len(sweeps) > 0:
                    return np.asarray(sweeps, dtype=np.int64), np.asarray(samples, dtype=np.float64)
            except Exception:
                pass

        idx_arr = getattr(sg, "idx_arr", None)
        if idx_arr is not None:
            sw_list = []
            samp_list = []
            for sw, entry in enumerate(idx_arr):
                if entry is None:
                    continue
                val = entry[0] if isinstance(entry, (tuple, list)) else entry
                if val is None:
                    continue
                try:
                    val_f = float(val)
                    if not np.isnan(val_f):
                        sw_list.append(int(sw))
                        samp_list.append(val_f)
                except (TypeError, ValueError):
                    continue
            if sw_list:
                return np.asarray(sw_list, dtype=np.int64), np.asarray(samp_list, dtype=np.float64)

        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    def _get_unit_anchor_samples(self, state, sg, stimno: int, anchor_mode: str = "at_stim"):
        """Return ``(sample_min, sample_max, note)`` according to ``anchor_mode``.

        Supported ``anchor_mode`` values:
        - ``"at_stim"``: spike at ``stimno`` (falling back to nearest sweep)
        - ``"most_recent"``: spike at the latest (highest sweep index) event of ``sg``
        - ``"mean"``: mean sample latency across all spikes of ``sg``
        - ``"minmax"``: ``(min_sample, max_sample)`` bounds across all spikes of ``sg``
        """
        import numpy as np

        if sg is None:
            return None, None, "no unit"

        sweeps, samples = self._get_unit_all_spikes(state, sg)
        if len(samples) == 0:
            return None, None, "no spikes"

        if anchor_mode == "most_recent":
            last_i = int(np.argmax(sweeps))
            s = float(samples[last_i])
            return s, s, f"latest @ stim {int(sweeps[last_i])}"

        if anchor_mode == "mean":
            m = float(np.mean(samples))
            return m, m, f"mean of {len(samples)}"

        if anchor_mode == "minmax":
            lo = float(np.min(samples))
            hi = float(np.max(samples))
            return lo, hi, f"min..max of {len(samples)}"

        # Default: "at_stim" (exact stimno first, else nearest sweep)
        exact = np.where(sweeps == int(stimno))[0]
        if len(exact) > 0:
            s = float(samples[exact[0]])
            return s, s, f"@ stim {int(stimno)}"
        nearest_i = int(np.argmin(np.abs(sweeps - int(stimno))))
        s = float(samples[nearest_i])
        return s, s, f"nearest stim {int(sweeps[nearest_i])}"

    def _sample_to_view_native_x(self, sample_pos: float, state, view=None) -> float:
        from .shared_viewport import get_sampling_rate_hz

        native_u = self._get_view_native_x_unit(view)
        if native_u == "ms":
            # UnitPGView / UnitView are already centered at 0 ms around the spike
            return 0.0
        if native_u == "s":
            sr_hz = get_sampling_rate_hz(state) or 0.0
            pre_offset_s = float(getattr(state, "pre_offset_s", 0.0) or 0.0) if state is not None else 0.0
            return (float(sample_pos) - pre_offset_s * sr_hz) / sr_hz if sr_hz > 0 else 0.0
        return float(sample_pos)

    def _resolve_relative_unit(self, target, state):
        unit_sel = self.combo_rel_unit.currentData() if hasattr(self, "combo_rel_unit") else "tracked"
        spike_groups = getattr(state, "spike_groups", None) if state is not None else None
        if unit_sel == "tracked":
            bound = self._resolve_active_view_bound_unit(target) if target is not None else None
            cand = bound if bound is not None else (getattr(state, "cur_spike_group", None) if state is not None else None)
            if cand is not None and spike_groups and 0 <= int(cand) < len(spike_groups):
                idx = int(cand)
                return idx, spike_groups[idx], unit_sel
        elif isinstance(unit_sel, int):
            if spike_groups and 0 <= unit_sel < len(spike_groups):
                return unit_sel, spike_groups[unit_sel], unit_sel
        return None, None, unit_sel

    def _resolve_relative_reference(self, view=None):
        """Resolve ``(x_ref_min, x_ref_max, y_ref_min, y_ref_max, info_text)`` in native view coordinates."""
        target = view if view is not None else self.active_view
        state = self._get_effective_state(target)
        cls_name = target.__class__.__name__ if target is not None else ""

        # 1. Resolve stimulus number (tracked current stimno or explicit spinbox value)
        ev = getattr(state, "event_signal", None) if state is not None else None
        n_stims = len(ev) if ev is not None else 0
        if self.chk_rel_track_stim.isChecked():
            stimno = int(getattr(state, "stimno", 0) or 0) if state is not None else 0
            if n_stims > 0:
                stimno = max(0, min(stimno, n_stims - 1))
        else:
            stimno = int(self.spin_rel_stim.value())

        # 2. Resolve unit & anchor mode
        unit_idx, sg, unit_sel = self._resolve_relative_unit(target, state)
        anchor_mode = (
            self.combo_rel_anchor.currentData()
            if hasattr(self, "combo_rel_anchor")
            else "at_stim"
        ) or "at_stim"

        # 3. Resolve X reference bounds in native view coordinates
        x_ref_min, x_ref_max = 0.0, 0.0
        x_note = "no unit"
        if sg is not None:
            s_lo, s_hi, note = self._get_unit_anchor_samples(state, sg, stimno, anchor_mode)
            if s_lo is not None and s_hi is not None:
                x_ref_min = self._sample_to_view_native_x(s_lo, state, target)
                x_ref_max = self._sample_to_view_native_x(s_hi, state, target)
                x_note = f"Unit {unit_idx} ({note})"
            else:
                x_note = f"Unit {unit_idx} ({note})"
        elif unit_sel == "tracked":
            x_note = "no tracked unit"

        # 4. Resolve Y reference in native view coordinates
        y_unit = self._get_view_native_y_unit(target)
        if y_unit == "mV":
            y_ref = 0.0
        elif cls_name == "MultiTracePGView" and y_unit == "s":
            stim_times_s = target._get_stim_times_s() if hasattr(target, "_get_stim_times_s") else None
            if stim_times_s is not None and len(stim_times_s) > 0:
                cur_stim = int(getattr(state, "stimno", 0) or 0) if state is not None else 0
                t_sel = stim_times_s[min(max(0, cur_stim), len(stim_times_s) - 1)]
                t_ref = stim_times_s[min(max(0, stimno), len(stim_times_s) - 1)]
                y_ref = float(t_ref - t_sel)
            else:
                y_ref = float(stimno)
        else:
            y_ref = float(stimno)

        disp_x_lo = self._native_x_to_display(x_ref_min, target, is_delta=False)
        disp_x_hi = self._native_x_to_display(x_ref_max, target, is_delta=False)
        if abs(disp_x_hi - disp_x_lo) > 1e-9:
            x_disp_str = f"{disp_x_lo:.4g}..{disp_x_hi:.4g}"
        else:
            x_disp_str = f"{disp_x_lo:.4g}"
        stim_tag = f"Stim {stimno}" + (" [tracked]" if self.chk_rel_track_stim.isChecked() else "")
        info = f"Ref: X={x_disp_str} ({x_note}), Y={y_ref:.4g} ({stim_tag})"
        return x_ref_min, x_ref_max, y_ref, y_ref, info

    def _populate_range_spinboxes(self, xmin: float, xmax: float, ymin: float, ymax: float, view=None):
        mode = self.combo_range_mode.currentIndex()
        disp_xmin = self._native_x_to_display(xmin, view, is_delta=False)
        disp_xmax = self._native_x_to_display(xmax, view, is_delta=False)
        if mode == 0:  # Absolute
            self.spin_xlim_min.setValue(disp_xmin)
            self.spin_xlim_max.setValue(disp_xmax)
            self.spin_ylim_min.setValue(ymin)
            self.spin_ylim_max.setValue(ymax)
        elif mode == 1:  # Diff
            self.spin_x_center.setValue((disp_xmin + disp_xmax) / 2.0)
            self.spin_x_width.setValue(disp_xmax - disp_xmin)
            self.spin_y_center.setValue((ymin + ymax) / 2.0)
            self.spin_y_height.setValue(ymax - ymin)
        else:  # Relative (unit & stimulus)
            self._sync_rel_stim_widget(self._get_effective_state(view))
            x_ref_min, x_ref_max, y_ref_min, y_ref_max, info = self._resolve_relative_reference(view)
            dx_min = self._native_x_to_display(xmin - x_ref_min, view, is_delta=True)
            dx_max = self._native_x_to_display(xmax - x_ref_max, view, is_delta=True)
            self.spin_x_rel_min.setValue(dx_min)
            self.spin_x_rel_max.setValue(dx_max)
            self.spin_y_rel_min.setValue(ymin - y_ref_min)
            self.spin_y_rel_max.setValue(ymax - y_ref_max)
            self.lbl_rel_ref.setText(info)

    def _populate_navigation(self, view):
        self._block_updates = True
        try:
            # Mode
            mode = ""
            if hasattr(view, "get_nav_mode") and callable(
                getattr(view, "get_nav_mode")
            ):
                mode = view.get_nav_mode()
            elif (
                hasattr(view, "matplotlib_toolbar")
                and view.matplotlib_toolbar is not None
            ):
                tb_mode = getattr(view.matplotlib_toolbar, "mode", "")
                if "pan" in tb_mode.lower():
                    mode = "pan"
                elif "zoom" in tb_mode.lower():
                    mode = "zoom"

            if mode == "pan":
                self.btn_nav_pan.setChecked(True)
            elif mode == "zoom":
                self.btn_nav_zoom.setChecked(True)
            else:
                self.btn_nav_normal.setChecked(True)

            # Refresh relative reference widgets & restore per-view nav config if saved
            self._refresh_rel_unit_combo()
            saved_cfg = self._nav_view_configs.get(id(view))
            if saved_cfg is not None:
                self._apply_nav_config(saved_cfg)
            self._sync_rel_stim_widget(self._get_effective_state(view))
            self._update_limit_spinbox_units(view)
            self._update_rel_axis_enabled_states()
            _, _, _, _, info = self._resolve_relative_reference(view)
            self.lbl_rel_ref.setText(info)

            # Range & initial history entry
            vr = self._get_active_view_range(view)
            if vr is not None:
                (xmin, xmax), (ymin, ymax) = vr
                self._populate_range_spinboxes(xmin, xmax, ymin, ymax, view=view)
                if id(view) not in self._nav_history:
                    self._record_nav_history(view, (xmin, xmax), (ymin, ymax))
                else:
                    self._update_nav_history_buttons(view)

            if hasattr(view, "get_view_range") and callable(
                getattr(view, "get_view_range")
            ):
                plot = (
                    view.get_primary_nav_plot()
                    if hasattr(view, "get_primary_nav_plot")
                    else None
                )
                if plot is not None and hasattr(plot, "vb") and plot.vb is not None:
                    self._connected_vb = plot.vb
                    plot.vb.sigRangeChanged.connect(self._on_plot_range_changed)

                if hasattr(view, "register_nav_mode_callback"):
                    self._connected_nav_view = view
                    view.register_nav_mode_callback(self._on_view_nav_mode_changed)
        finally:
            self._block_updates = False

    def _disconnect_navigation_signals(self):
        if hasattr(self, "_connected_vb") and self._connected_vb is not None:
            try:
                self._connected_vb.sigRangeChanged.disconnect(
                    self._on_plot_range_changed
                )
            except Exception:
                pass
            self._connected_vb = None

        if (
            hasattr(self, "_connected_nav_view")
            and self._connected_nav_view is not None
        ):
            try:
                self._connected_nav_view.unregister_nav_mode_callback(
                    self._on_view_nav_mode_changed
                )
            except Exception:
                pass
            self._connected_nav_view = None

    def _on_plot_range_changed(self, *args):
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if (
            self.spin_xlim_min.hasFocus()
            or self.spin_xlim_max.hasFocus()
            or self.spin_ylim_min.hasFocus()
            or self.spin_ylim_max.hasFocus()
            or self.spin_x_center.hasFocus()
            or self.spin_x_width.hasFocus()
            or self.spin_y_center.hasFocus()
            or self.spin_y_height.hasFocus()
            or self.spin_x_rel_min.hasFocus()
            or self.spin_x_rel_max.hasFocus()
            or self.spin_y_rel_min.hasFocus()
            or self.spin_y_rel_max.hasFocus()
        ):
            return
        vr = self._get_active_view_range(self.active_view)
        if vr is not None:
            (xmin, xmax), (ymin, ymax) = vr
            self._record_nav_history(self.active_view, (xmin, xmax), (ymin, ymax))
            self._block_updates = True
            try:
                self._populate_range_spinboxes(
                    xmin, xmax, ymin, ymax, view=self.active_view
                )
            finally:
                self._block_updates = False

    def _on_range_mode_changed(self, idx: int):
        if hasattr(self, "range_stack") and 0 <= idx < self.range_stack.count():
            self.range_stack.setCurrentIndex(idx)
        if self._block_updates:
            return
        self._block_updates = True
        try:
            if idx == 2:
                self._refresh_rel_unit_combo()
                self._sync_rel_stim_widget()
                self._update_rel_axis_enabled_states()
                _, _, _, _, info = self._resolve_relative_reference()
                self.lbl_rel_ref.setText(info)
            vr = self._get_active_view_range()
            if vr is not None:
                (xmin, xmax), (ymin, ymax) = vr
                self._populate_range_spinboxes(
                    xmin, xmax, ymin, ymax, view=self.active_view
                )
        finally:
            self._block_updates = False

    def _on_rel_track_stim_toggled(self, checked: bool):
        self._sync_rel_stim_widget()
        self._on_rel_reference_changed()

    def _on_rel_apply_axis_toggled(self, checked: bool):
        self._update_rel_axis_enabled_states()

    def _on_rel_sym_x_toggled(self, checked: bool):
        self._update_rel_axis_enabled_states()
        if checked and not self._block_updates:
            val = abs(float(self.spin_x_rel_max.value()))
            with QSignalBlocker(self.spin_x_rel_min), QSignalBlocker(self.spin_x_rel_max):
                self.spin_x_rel_max.setValue(val)
                self.spin_x_rel_min.setValue(-val)
            self._on_apply_limits_clicked()

    def _on_rel_sym_y_toggled(self, checked: bool):
        self._update_rel_axis_enabled_states()
        if checked and not self._block_updates:
            val = abs(float(self.spin_y_rel_max.value()))
            with QSignalBlocker(self.spin_y_rel_min), QSignalBlocker(self.spin_y_rel_max):
                self.spin_y_rel_max.setValue(val)
                self.spin_y_rel_min.setValue(-val)
            self._on_apply_limits_clicked()

    def _on_rel_max_edited_x(self):
        if self.chk_rel_sym_x.isChecked():
            val = abs(float(self.spin_x_rel_max.value()))
            with QSignalBlocker(self.spin_x_rel_min), QSignalBlocker(self.spin_x_rel_max):
                self.spin_x_rel_max.setValue(val)
                self.spin_x_rel_min.setValue(-val)
        self._on_apply_limits_clicked()

    def _on_rel_max_edited_y(self):
        if self.chk_rel_sym_y.isChecked():
            val = abs(float(self.spin_y_rel_max.value()))
            with QSignalBlocker(self.spin_y_rel_min), QSignalBlocker(self.spin_y_rel_max):
                self.spin_y_rel_max.setValue(val)
                self.spin_y_rel_min.setValue(-val)
        self._on_apply_limits_clicked()

    def _apply_rel_x_preset_ms(self, half_ms: float):
        if not self._is_view_alive(self.active_view):
            return
        from .shared_viewport import get_sampling_rate_hz

        disp_u = self._get_effective_x_unit(self.active_view)
        if disp_u == "ms":
            half_disp = float(half_ms)
        elif disp_u == "s":
            half_disp = float(half_ms) / 1000.0
        else:  # samples
            sr_hz = get_sampling_rate_hz(self._get_effective_state(self.active_view)) or 1000.0
            half_disp = (float(half_ms) / 1000.0) * sr_hz

        with QSignalBlocker(self.chk_rel_apply_x), QSignalBlocker(self.spin_x_rel_min), QSignalBlocker(self.spin_x_rel_max):
            self.chk_rel_apply_x.setChecked(True)
            self.spin_x_rel_min.setValue(-half_disp)
            self.spin_x_rel_max.setValue(half_disp)
        self._update_rel_axis_enabled_states()
        self._on_apply_limits_clicked()

    def _apply_rel_y_preset_sweeps(self, half_sw: float):
        if not self._is_view_alive(self.active_view):
            return
        with QSignalBlocker(self.chk_rel_apply_y), QSignalBlocker(self.spin_y_rel_min), QSignalBlocker(self.spin_y_rel_max):
            self.chk_rel_apply_y.setChecked(True)
            self.spin_y_rel_min.setValue(-float(half_sw))
            self.spin_y_rel_max.setValue(float(half_sw))
        self._update_rel_axis_enabled_states()
        self._on_apply_limits_clicked()

    def _on_fit_unit_clicked(self):
        """Fit active view to the selected/tracked unit's full latency and sweep extent."""
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        import numpy as np
        from .shared_viewport import get_sampling_rate_hz

        state = self._get_effective_state(self.active_view)
        _, sg, _ = self._resolve_relative_unit(self.active_view, state)
        if sg is None:
            return
        sweeps, samples = self._get_unit_all_spikes(state, sg)
        if len(samples) == 0:
            return

        x_lo = self._sample_to_view_native_x(float(np.min(samples)), state, self.active_view)
        x_hi = self._sample_to_view_native_x(float(np.max(samples)), state, self.active_view)
        native_x_u = self._get_view_native_x_unit(self.active_view)
        sr_hz = get_sampling_rate_hz(state) or 0.0
        if native_x_u == "s":
            pad_x = 0.005
        elif native_x_u == "ms":
            pad_x = 5.0
        else:
            pad_x = (0.005 * sr_hz) if sr_hz > 0 else 20.0
        new_x = (x_lo - pad_x, x_hi + pad_x)

        y_u = self._get_view_native_y_unit(self.active_view)
        vr = self._get_active_view_range(self.active_view)
        if y_u == "sweeps":
            sw_lo = float(np.min(sweeps))
            sw_hi = float(np.max(sweeps))
            pad_y = max(1.0, 0.1 * (sw_hi - sw_lo))
            new_y = (max(0.0, sw_lo - pad_y), sw_hi + pad_y)
        else:
            new_y = vr[1] if vr is not None else None

        self._block_updates = True
        try:
            self._apply_raw_view_range(self.active_view, new_x, new_y)
            after = self._get_active_view_range(self.active_view)
            if after is not None:
                self._record_nav_history(self.active_view, after[0], after[1])
                self._populate_range_spinboxes(
                    after[0][0], after[0][1], after[1][0], after[1][1], view=self.active_view
                )
        finally:
            self._block_updates = False
        self._broadcast_shared_visual_settings(
            x_range=new_x, y_range=new_y if y_u == "sweeps" else None
        )
        self.settingsChanged.emit()

    def _on_rel_reference_changed(self, *args):
        if self._block_updates:
            return
        _, _, _, _, info = self._resolve_relative_reference()
        self.lbl_rel_ref.setText(info)
        if (
            self.combo_range_mode.currentIndex() == 2
            and self._is_view_alive(self.active_view)
        ):
            self._on_apply_limits_clicked()

    def _on_rel_state_updated(self, *args):
        if not hasattr(self, "combo_rel_unit"):
            return
        self._sync_rel_stim_widget()
        _, _, _, _, info = self._resolve_relative_reference()
        self.lbl_rel_ref.setText(info)
        if (
            self._block_updates
            or self.combo_range_mode.currentIndex() != 2
            or not self._is_view_alive(self.active_view)
        ):
            return
        if self.chk_rel_follow.isChecked():
            self._on_apply_limits_clicked()
        else:
            vr = self._get_active_view_range(self.active_view)
            if vr is not None:
                (xmin, xmax), (ymin, ymax) = vr
                self._block_updates = True
                try:
                    self._populate_range_spinboxes(
                        xmin, xmax, ymin, ymax, view=self.active_view
                    )
                finally:
                    self._block_updates = False

    def _on_view_nav_mode_changed(self, mode: str):
        if self._block_updates:
            return
        self._block_updates = True
        try:
            if mode == "pan":
                self.btn_nav_pan.setChecked(True)
            elif mode == "zoom":
                self.btn_nav_zoom.setChecked(True)
            else:
                self.btn_nav_normal.setChecked(True)
        finally:
            self._block_updates = False

    def _on_nav_mode_btn_clicked(self, mode: str):
        if self._block_updates:
            return
        if self.state is not None and hasattr(self.state, "set_nav_mode"):
            self.state.set_nav_mode(mode)
        if self._is_view_alive(self.active_view):
            if hasattr(self.active_view, "set_nav_mode") and callable(
                getattr(self.active_view, "set_nav_mode")
            ):
                if getattr(self.active_view, "get_nav_mode", lambda: None)() != (
                    self.state.get_nav_mode()
                    if self.state is not None and hasattr(self.state, "get_nav_mode")
                    else mode
                ):
                    self.active_view.set_nav_mode(mode)
            elif (
                hasattr(self.active_view, "matplotlib_toolbar")
                and self.active_view.matplotlib_toolbar is not None
            ):
                from .helpers import apply_nav_mode_to_mpl_toolbar
                apply_nav_mode_to_mpl_toolbar(self.active_view.matplotlib_toolbar, mode)
        self.settingsChanged.emit()

    def _on_apply_limits_clicked(self):
        if self._block_updates or not self._is_view_alive(self.active_view):
            return

        mode = self.combo_range_mode.currentIndex()
        apply_x = True
        apply_y = True

        if mode == 0:  # Absolute
            xmin = self._display_x_to_native(float(self.spin_xlim_min.value()), self.active_view, is_delta=False)
            xmax = self._display_x_to_native(float(self.spin_xlim_max.value()), self.active_view, is_delta=False)
            ymin = float(self.spin_ylim_min.value())
            ymax = float(self.spin_ylim_max.value())
        elif mode == 1:  # Diff
            x_center_d = float(self.spin_x_center.value())
            x_width_d = float(self.spin_x_width.value())
            xmin = self._display_x_to_native(x_center_d - x_width_d / 2.0, self.active_view, is_delta=False)
            xmax = self._display_x_to_native(x_center_d + x_width_d / 2.0, self.active_view, is_delta=False)
            y_center = float(self.spin_y_center.value())
            y_height = float(self.spin_y_height.value())
            ymin = y_center - y_height / 2.0
            ymax = y_center + y_height / 2.0
        else:  # Relative (unit & stimulus)
            apply_x = self.chk_rel_apply_x.isChecked()
            apply_y = self.chk_rel_apply_y.isChecked()
            if not apply_x and not apply_y:
                return
            x_ref_min, x_ref_max, y_ref_min, y_ref_max, info = self._resolve_relative_reference(self.active_view)
            self.lbl_rel_ref.setText(info)
            cur_vr = self._get_active_view_range(self.active_view)
            if apply_x:
                dx_min = self._display_x_to_native(float(self.spin_x_rel_min.value()), self.active_view, is_delta=True)
                dx_max = self._display_x_to_native(float(self.spin_x_rel_max.value()), self.active_view, is_delta=True)
                xmin = x_ref_min + dx_min
                xmax = x_ref_max + dx_max
            else:
                xmin, xmax = cur_vr[0] if cur_vr is not None else (0.0, 1.0)
            if apply_y:
                ymin = y_ref_min + float(self.spin_y_rel_min.value())
                ymax = y_ref_max + float(self.spin_y_rel_max.value())
            else:
                ymin, ymax = cur_vr[1] if cur_vr is not None else (0.0, 1.0)

        if apply_x and xmin >= xmax:
            xmax = xmin + 1.0
            if mode == 0:
                self.spin_xlim_max.setValue(self._native_x_to_display(xmax, self.active_view, is_delta=False))
            elif mode == 1:
                self.spin_x_width.setValue(self._native_x_to_display(1.0, self.active_view, is_delta=True))
            else:
                self.spin_x_rel_max.setValue(float(self.spin_x_rel_min.value()) + 1.0)
        if apply_y and ymin >= ymax:
            ymax = ymin + 1.0
            if mode == 0:
                self.spin_ylim_max.setValue(ymax)
            elif mode == 1:
                self.spin_y_height.setValue(1.0)
            else:
                self.spin_y_rel_max.setValue(float(self.spin_y_rel_min.value()) + 1.0)

        x_arg = (xmin, xmax) if apply_x else None
        y_arg = (ymin, ymax) if apply_y else None

        self._block_updates = True
        try:
            self._apply_raw_view_range(self.active_view, x_arg, y_arg)
            after = self._get_active_view_range(self.active_view)
            if after is not None:
                self._record_nav_history(self.active_view, after[0], after[1])
        finally:
            self._block_updates = False

        broadcast_kwargs = {}
        if apply_x:
            broadcast_kwargs["x_range"] = (xmin, xmax)
        if apply_y and self._get_view_native_y_unit(self.active_view) == "sweeps":
            broadcast_kwargs["y_range"] = (ymin, ymax)
        if broadcast_kwargs:
            self._broadcast_shared_visual_settings(**broadcast_kwargs)
        self.settingsChanged.emit()

    def _on_auto_x_clicked(self):
        self._auto_single_axis("x")

    def _on_auto_y_clicked(self):
        self._auto_single_axis("y")

    def _auto_single_axis(self, axis: str):
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        before = self._get_active_view_range(self.active_view)
        self._block_updates = True
        try:
            if hasattr(self.active_view, "reset_view") and callable(
                getattr(self.active_view, "reset_view")
            ):
                self.active_view.reset_view()
            elif hasattr(self.active_view, "ax"):
                self.active_view.ax.autoscale(axis=axis)
            # Restore the untouched axis
            if before is not None:
                if axis == "x":
                    self._apply_raw_view_range(self.active_view, x_range=None, y_range=before[1])
                else:
                    self._apply_raw_view_range(self.active_view, x_range=before[0], y_range=None)
            after = self._get_active_view_range(self.active_view)
            if after is not None:
                self._record_nav_history(self.active_view, after[0], after[1])
                self._populate_range_spinboxes(
                    after[0][0], after[0][1], after[1][0], after[1][1], view=self.active_view
                )
        finally:
            self._block_updates = False
        self.settingsChanged.emit()

    def _on_auto_limits_clicked(self):
        self._on_nav_reset_clicked()

    def _on_nav_reset_clicked(self):
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "reset_view") and callable(
            getattr(self.active_view, "reset_view")
        ):
            self.active_view.reset_view()
        elif hasattr(self.active_view, "matplotlib_toolbar") and hasattr(
            self.active_view.matplotlib_toolbar, "home"
        ):
            self.active_view.matplotlib_toolbar.home()

        vr = self._get_active_view_range(self.active_view)
        if vr is not None:
            (xmin, xmax), (ymin, ymax) = vr
            self._record_nav_history(self.active_view, (xmin, xmax), (ymin, ymax))
            self._block_updates = True
            try:
                self._populate_range_spinboxes(
                    xmin, xmax, ymin, ymax, view=self.active_view
                )
            finally:
                self._block_updates = False
        self.settingsChanged.emit()
