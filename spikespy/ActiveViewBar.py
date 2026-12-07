"""Contextual top toolbar displaying quick settings for the currently focused view."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QWidget,
)

try:
    from shiboken6 import isValid as _qt_is_valid
except Exception:
    _qt_is_valid = lambda _obj: True


def _make_page(parent: QWidget) -> tuple[QWidget, QHBoxLayout]:
    page = QWidget(parent)
    layout = QHBoxLayout(page)
    layout.setContentsMargins(2, 0, 2, 0)
    layout.setSpacing(6)
    return page, layout


class ActiveViewBar(QToolBar):
    """Slim contextual toolbar mirroring the most-used settings of the active view."""

    settingsChanged = Signal()
    openSettingsRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None, state=None):
        super().__init__("Active View Settings", parent)
        self.setObjectName("ActiveViewBar")
        self.setMovable(False)
        self.state = state
        self.active_view: Optional[QWidget] = None
        self._block_updates: bool = False

        # Active view badge
        self.lbl_active_view = QLabel("No View Selected", self)
        self.lbl_active_view.setObjectName("lbl_active_view_badge")
        self.lbl_active_view.setStyleSheet(
            "QLabel#lbl_active_view_badge {"
            " background: #e2e8f0; color: #1e293b; font-weight: bold;"
            " border-radius: 4px; padding: 2px 8px; }"
        )
        self.addWidget(self.lbl_active_view)

        # Stacked contextual quick controls
        self.stack = QStackedWidget(self)
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # 0. Empty / generic page
        self.page_empty, empty_l = _make_page(self.stack)
        self.lbl_empty_hint = QLabel("Click a view to edit its quick settings", self.page_empty)
        self.lbl_empty_hint.setStyleSheet("color: #64748b;")
        empty_l.addWidget(self.lbl_empty_hint)
        empty_l.addStretch(1)
        self.stack.addWidget(self.page_empty)

        # 1. MultiTrace page
        self.page_multitrace, mt_l = _make_page(self.stack)
        mt_l.addWidget(QLabel("Mode:", self.page_multitrace))
        self.combo_mt_mode = QComboBox(self.page_multitrace)
        self.combo_mt_mode.addItems(["Heatmap", "Lines / Traces", "Unit Only"])
        self.combo_mt_mode.currentIndexChanged.connect(self._on_mt_mode_changed)
        mt_l.addWidget(self.combo_mt_mode)

        mt_l.addWidget(QLabel("Scale:", self.page_multitrace))
        self.combo_mt_scale_mode = QComboBox(self.page_multitrace)
        self.combo_mt_scale_mode.addItems(["std", "mV"])
        self.combo_mt_scale_mode.currentTextChanged.connect(self._on_mt_scale_mode_changed)
        mt_l.addWidget(self.combo_mt_scale_mode)

        mt_l.addWidget(QLabel("Min:", self.page_multitrace))
        self.spin_mt_lower = QDoubleSpinBox(self.page_multitrace)
        self.spin_mt_lower.setRange(0.0, 100.0)
        self.spin_mt_lower.setSingleStep(0.1)
        self.spin_mt_lower.setDecimals(2)
        self.spin_mt_lower.setMaximumWidth(70)
        self.spin_mt_lower.valueChanged.connect(self._on_mt_percentiles_changed)
        mt_l.addWidget(self.spin_mt_lower)

        mt_l.addWidget(QLabel("Max:", self.page_multitrace))
        self.spin_mt_upper = QDoubleSpinBox(self.page_multitrace)
        self.spin_mt_upper.setRange(0.0, 100.0)
        self.spin_mt_upper.setSingleStep(0.1)
        self.spin_mt_upper.setDecimals(2)
        self.spin_mt_upper.setMaximumWidth(70)
        self.spin_mt_upper.valueChanged.connect(self._on_mt_percentiles_changed)
        mt_l.addWidget(self.spin_mt_upper)

        self.chk_mt_lock_stim = QCheckBox("Lock Stim", self.page_multitrace)
        self.chk_mt_lock_stim.toggled.connect(self._on_mt_lock_stim_toggled)
        mt_l.addWidget(self.chk_mt_lock_stim)

        self.chk_mt_inc_unit = QCheckBox("Unit", self.page_multitrace)
        self.chk_mt_inc_unit.setToolTip("Show Active Unit Overlay")
        self.chk_mt_inc_unit.toggled.connect(self._on_mt_inc_unit_toggled)
        mt_l.addWidget(self.chk_mt_inc_unit)

        self.chk_mt_inc_all = QCheckBox("All Units", self.page_multitrace)
        self.chk_mt_inc_all.setToolTip("Show All Units Overlay")
        self.chk_mt_inc_all.toggled.connect(self._on_mt_inc_all_toggled)
        mt_l.addWidget(self.chk_mt_inc_all)

        self.btn_mt_poly = QPushButton("PolySelect", self.page_multitrace)
        self.btn_mt_poly.clicked.connect(self._on_mt_poly_clicked)
        mt_l.addWidget(self.btn_mt_poly)

        self.btn_mt_del = QPushButton("Delete Region", self.page_multitrace)
        self.btn_mt_del.clicked.connect(self._on_mt_del_clicked)
        mt_l.addWidget(self.btn_mt_del)
        mt_l.addStretch(1)
        self.stack.addWidget(self.page_multitrace)

        # 2. SingleTrace page
        self.page_singletrace, st_l = _make_page(self.stack)
        self.chk_st_multi = QCheckBox("Multi-Channel", self.page_singletrace)
        self.chk_st_multi.toggled.connect(self._on_st_multi_toggled)
        st_l.addWidget(self.chk_st_multi)

        self.chk_st_conv = QCheckBox("Conv Peaks", self.page_singletrace)
        self.chk_st_conv.toggled.connect(self._on_st_conv_toggled)
        st_l.addWidget(self.chk_st_conv)

        st_l.addWidget(QLabel("Spacing:", self.page_singletrace))
        self.spin_st_spacing = QDoubleSpinBox(self.page_singletrace)
        self.spin_st_spacing.setRange(0.0, 1000.0)
        self.spin_st_spacing.setSingleStep(0.2)
        self.spin_st_spacing.setMaximumWidth(75)
        self.spin_st_spacing.valueChanged.connect(self._on_st_spacing_changed)
        st_l.addWidget(self.spin_st_spacing)

        st_l.addWidget(QLabel("Maxima:", self.page_singletrace))
        self.spin_st_maxima = QSpinBox(self.page_singletrace)
        self.spin_st_maxima.setRange(1, 500)
        self.spin_st_maxima.setMaximumWidth(65)
        self.spin_st_maxima.valueChanged.connect(self._on_st_maxima_changed)
        st_l.addWidget(self.spin_st_maxima)
        st_l.addStretch(1)
        self.stack.addWidget(self.page_singletrace)

        # 3. MultiTraceFixed page
        self.page_fixed, fix_l = _make_page(self.stack)
        fix_l.addWidget(QLabel("Y-Axis:", self.page_fixed))
        self.combo_fix_axis_mode = QComboBox(self.page_fixed)
        self.combo_fix_axis_mode.addItems(["Sweep", "Time"])
        self.combo_fix_axis_mode.currentIndexChanged.connect(self._on_fix_axis_mode_changed)
        fix_l.addWidget(self.combo_fix_axis_mode)

        fix_l.addWidget(QLabel("Scale:", self.page_fixed))
        self.combo_fix_scale_mode = QComboBox(self.page_fixed)
        self.combo_fix_scale_mode.addItems(["mV", "std"])
        self.combo_fix_scale_mode.currentTextChanged.connect(self._on_fix_scale_mode_changed)
        fix_l.addWidget(self.combo_fix_scale_mode)

        fix_l.addWidget(QLabel("Amp:", self.page_fixed))
        self.spin_fix_scale = QDoubleSpinBox(self.page_fixed)
        self.spin_fix_scale.setRange(0.001, 100.0)
        self.spin_fix_scale.setSingleStep(0.1)
        self.spin_fix_scale.setMaximumWidth(70)
        self.spin_fix_scale.valueChanged.connect(self._on_fix_scale_changed)
        fix_l.addWidget(self.spin_fix_scale)

        self.lbl_fix_pre = QLabel("Pre:", self.page_fixed)
        fix_l.addWidget(self.lbl_fix_pre)
        self.spin_fix_pre = QSpinBox(self.page_fixed)
        self.spin_fix_pre.setRange(0, 100)
        self.spin_fix_pre.setMaximumWidth(60)
        self.spin_fix_pre.valueChanged.connect(self._on_fix_sweeps_changed)
        fix_l.addWidget(self.spin_fix_pre)

        self.lbl_fix_post = QLabel("Post:", self.page_fixed)
        fix_l.addWidget(self.lbl_fix_post)
        self.spin_fix_post = QSpinBox(self.page_fixed)
        self.spin_fix_post.setRange(0, 100)
        self.spin_fix_post.setMaximumWidth(60)
        self.spin_fix_post.valueChanged.connect(self._on_fix_sweeps_changed)
        fix_l.addWidget(self.spin_fix_post)

        self.lbl_fix_time_window = QLabel("Window:", self.page_fixed)
        fix_l.addWidget(self.lbl_fix_time_window)
        self.spin_fix_time_window = QDoubleSpinBox(self.page_fixed)
        self.spin_fix_time_window.setRange(0.1, 3600.0)
        self.spin_fix_time_window.setSingleStep(1.0)
        self.spin_fix_time_window.setSuffix(" s")
        self.spin_fix_time_window.setMaximumWidth(80)
        self.spin_fix_time_window.valueChanged.connect(self._on_fix_time_window_changed)
        fix_l.addWidget(self.spin_fix_time_window)
        fix_l.addStretch(1)
        self.stack.addWidget(self.page_fixed)

        # 4. Unit Analysis page (UnitPGView / UnitView / UnitFootprint)
        self.page_unit, unit_l = _make_page(self.stack)
        self.chk_unit_neighbors = QCheckBox("Neighbor Channels", self.page_unit)
        self.chk_unit_neighbors.toggled.connect(self._on_unit_neighbors_toggled)
        unit_l.addWidget(self.chk_unit_neighbors)

        unit_l.addWidget(QLabel("Window:", self.page_unit))
        self.spin_unit_window = QDoubleSpinBox(self.page_unit)
        self.spin_unit_window.setRange(0.5, 500.0)
        self.spin_unit_window.setSuffix(" ms")
        self.spin_unit_window.setMaximumWidth(85)
        self.spin_unit_window.valueChanged.connect(self._on_unit_window_changed)
        unit_l.addWidget(self.spin_unit_window)

        self.lbl_unit_last_n = QLabel("Last N:", self.page_unit)
        unit_l.addWidget(self.lbl_unit_last_n)
        self.spin_unit_last_n = QSpinBox(self.page_unit)
        self.spin_unit_last_n.setRange(1, 500)
        self.spin_unit_last_n.setMaximumWidth(65)
        self.spin_unit_last_n.valueChanged.connect(self._on_unit_last_n_changed)
        unit_l.addWidget(self.spin_unit_last_n)
        unit_l.addStretch(1)
        self.stack.addWidget(self.page_unit)

        # 5. ChannelGroupContainer page
        self.page_container, ctr_l = _make_page(self.stack)
        self.btn_container_add_subview = QToolButton(self.page_container)
        self.btn_container_add_subview.setText("+ Add Sub-View ▾")
        self.btn_container_add_subview.setPopupMode(QToolButton.InstantPopup)
        self._container_add_menu = QMenu(self.btn_container_add_subview)
        self.btn_container_add_subview.setMenu(self._container_add_menu)
        ctr_l.addWidget(self.btn_container_add_subview)

        self.btn_container_layout = QToolButton(self.page_container)
        self.btn_container_layout.setText("📐 Layout ▾")
        self.btn_container_layout.setPopupMode(QToolButton.InstantPopup)
        self._container_layout_menu = QMenu(self.btn_container_layout)
        self.btn_container_layout.setMenu(self._container_layout_menu)
        ctr_l.addWidget(self.btn_container_layout)
        ctr_l.addStretch(1)
        self.stack.addWidget(self.page_container)

        self.addWidget(self.stack)

        # Right-hand button to reveal full ViewSettingsPanel
        self.btn_open_settings = QPushButton("⚙ All Settings", self)
        self.btn_open_settings.setToolTip("Open or focus the full View Settings panel")
        self.btn_open_settings.clicked.connect(lambda _c=False: self.openSettingsRequested.emit())
        self.addWidget(self.btn_open_settings)

    def _is_view_alive(self, view: Optional[QWidget]) -> bool:
        return view is not None and _qt_is_valid(view)

    def _view_title(self, view: QWidget) -> str:
        title = ""
        if hasattr(view, "windowTitle"):
            try:
                title = (view.windowTitle() or "").strip()
            except RuntimeError:
                title = ""
        return title or view.__class__.__name__

    def setActiveView(self, view: Optional[QWidget], force: bool = False) -> None:
        if view is None:
            self.active_view = None
            self.lbl_active_view.setText("No View Selected")
            self.lbl_empty_hint.setText("Click a view to edit its quick settings")
            self.stack.setCurrentWidget(self.page_empty)
            return

        if not self._is_view_alive(view):
            return

        if not force and self.active_view is view:
            return

        self.active_view = view
        self.refresh()

    def refresh(self) -> None:
        view = self.active_view
        if not self._is_view_alive(view):
            self.active_view = None
            self.lbl_active_view.setText("No View Selected")
            self.lbl_empty_hint.setText("Click a view to edit its quick settings")
            self.stack.setCurrentWidget(self.page_empty)
            return

        self._block_updates = True
        try:
            c_name = view.__class__.__name__
            self.lbl_active_view.setText(self._view_title(view))

            if c_name in ("MultiTracePGView", "MultiTraceView"):
                self._populate_multitrace(view)
                self.stack.setCurrentWidget(self.page_multitrace)
            elif c_name in ("SingleTracePGView", "SingleTraceView"):
                self._populate_singletrace(view)
                self.stack.setCurrentWidget(self.page_singletrace)
            elif c_name in ("MultiTraceFixedPGView", "MultiTraceFixedView"):
                self._populate_fixed(view)
                self.stack.setCurrentWidget(self.page_fixed)
            elif c_name in ("UnitPGView", "UnitView", "UnitFootprintPGView", "UnitFootprintView"):
                self._populate_unit(view)
                self.stack.setCurrentWidget(self.page_unit)
            elif c_name == "ChannelGroupContainerView":
                self._populate_container(view)
                self.stack.setCurrentWidget(self.page_container)
            else:
                self.lbl_empty_hint.setText(f"{c_name} — use ⚙ All Settings for options")
                self.stack.setCurrentWidget(self.page_empty)
        finally:
            self._block_updates = False

    # ---------------------------------------------------------
    # Populate helpers
    # ---------------------------------------------------------
    def _populate_multitrace(self, view: QWidget) -> None:
        mode = getattr(view, "mode", "heatmap")
        if mode == "lines":
            self.combo_mt_mode.setCurrentIndex(1)
        elif mode == "unitonly":
            self.combo_mt_mode.setCurrentIndex(2)
        else:
            self.combo_mt_mode.setCurrentIndex(0)

        cur_scale_mode = getattr(view, "scale_mode", "std")
        if hasattr(view, "get_settings") and callable(getattr(view, "get_settings")):
            try:
                cur_scale_mode = view.get_settings().get("scale_mode", cur_scale_mode)
            except Exception:
                pass
        idx = self.combo_mt_scale_mode.findText(cur_scale_mode)
        if idx >= 0:
            self.combo_mt_scale_mode.setCurrentIndex(idx)

        if hasattr(view, "lowerSpinBox") and hasattr(view, "upperSpinBox"):
            self.spin_mt_lower.setRange(view.lowerSpinBox.minimum(), view.lowerSpinBox.maximum())
            self.spin_mt_upper.setRange(view.upperSpinBox.minimum(), view.upperSpinBox.maximum())
            self.spin_mt_lower.setValue(float(view.lowerSpinBox.value()))
            self.spin_mt_upper.setValue(float(view.upperSpinBox.value()))

        if hasattr(view, "lock_to_stimCheckBox"):
            self.chk_mt_lock_stim.setChecked(view.lock_to_stimCheckBox.isChecked())
        elif hasattr(view, "lock_to_stim"):
            self.chk_mt_lock_stim.setChecked(bool(view.lock_to_stim))

        if hasattr(view, "includeUnitCheckbox"):
            self.chk_mt_inc_unit.setChecked(view.includeUnitCheckbox.isChecked())
        if hasattr(view, "includeAllUnitsCheckBox"):
            self.chk_mt_inc_all.setChecked(view.includeAllUnitsCheckBox.isChecked())

    def _populate_singletrace(self, view: QWidget) -> None:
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

    def _populate_fixed(self, view: QWidget) -> None:
        cur_scale_mode = "mV"
        if hasattr(view, "get_settings") and callable(getattr(view, "get_settings")):
            try:
                cur_scale_mode = view.get_settings().get("scale_mode", cur_scale_mode)
            except Exception:
                pass
        elif hasattr(view, "settings") and isinstance(view.settings, dict):
            cur_scale_mode = view.settings.get("scale_mode", cur_scale_mode)
        idx = self.combo_fix_scale_mode.findText(cur_scale_mode)
        if idx >= 0:
            self.combo_fix_scale_mode.setCurrentIndex(idx)

        axis_idx = 0
        if hasattr(view, "y_axis_combo"):
            axis_idx = view.y_axis_combo.currentIndex()
        elif hasattr(view, "settings") and "y_axis_mode" in view.settings:
            axis_idx = 1 if view.settings.get("y_axis_mode") == "time" else 0
        self.combo_fix_axis_mode.setCurrentIndex(axis_idx)
        self._update_fixed_mode_visibility(axis_idx)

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

        if hasattr(view, "time_window_spinner"):
            self.spin_fix_time_window.setValue(float(view.time_window_spinner.value()))
        elif hasattr(view, "settings") and "time_window_s" in view.settings:
            self.spin_fix_time_window.setValue(float(view.settings.get("time_window_s", 10.0)))

    def _update_fixed_mode_visibility(self, axis_idx: int) -> None:
        is_time = axis_idx == 1
        self.lbl_fix_pre.setVisible(not is_time)
        self.spin_fix_pre.setVisible(not is_time)
        self.lbl_fix_post.setVisible(not is_time)
        self.spin_fix_post.setVisible(not is_time)
        self.lbl_fix_time_window.setVisible(is_time)
        self.spin_fix_time_window.setVisible(is_time)

    def _populate_unit(self, view: QWidget) -> None:
        has_neighbors = hasattr(view, "chk_show_neighbors")
        self.chk_unit_neighbors.setVisible(has_neighbors)
        if has_neighbors:
            self.chk_unit_neighbors.setChecked(view.chk_show_neighbors.isChecked())

        if hasattr(view, "spin_window_ms"):
            self.spin_unit_window.setValue(float(view.spin_window_ms.value()))
        elif hasattr(view, "window_size"):
            self.spin_unit_window.setValue(float(view.window_size))

        has_last_n = hasattr(view, "spin_last_n")
        self.lbl_unit_last_n.setVisible(has_last_n)
        self.spin_unit_last_n.setVisible(has_last_n)
        if has_last_n:
            self.spin_unit_last_n.setValue(int(view.spin_last_n.value()))

    def _populate_container(self, container: QWidget) -> None:
        self._container_add_menu.clear()
        if hasattr(container, "populate_add_view_menu"):
            container.populate_add_view_menu(self._container_add_menu)
        self._container_layout_menu.clear()
        if hasattr(container, "populate_layout_menu"):
            container.populate_layout_menu(self._container_layout_menu)

    # ---------------------------------------------------------
    # Event handlers -> update active view
    # ---------------------------------------------------------
    def _on_mt_mode_changed(self, idx: int) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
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
        self.settingsChanged.emit()

    def _on_mt_scale_mode_changed(self, text: str) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "scale_mode_combo"):
            self.active_view.scale_mode_combo.setCurrentText(text)
        elif hasattr(self.active_view, "_on_scale_mode_changed"):
            self.active_view.scale_mode = text
            self.active_view._on_scale_mode_changed(text)
        elif hasattr(self.active_view, "set_settings"):
            self.active_view.set_settings({"scale_mode": text})
        self.settingsChanged.emit()

    def _on_mt_percentiles_changed(self) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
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
        self.settingsChanged.emit()

    def _on_mt_lock_stim_toggled(self, checked: bool) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "lock_to_stimCheckBox"):
            self.active_view.lock_to_stimCheckBox.setChecked(checked)
        elif hasattr(self.active_view, "lock_to_stim"):
            self.active_view.lock_to_stim = checked
            if hasattr(self.active_view, "update_axis"):
                self.active_view.update_axis()
        self.settingsChanged.emit()

    def _on_mt_inc_unit_toggled(self, checked: bool) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "includeUnitCheckbox"):
            self.active_view.includeUnitCheckbox.setChecked(checked)
        elif hasattr(self.active_view, "update_axis"):
            self.active_view.update_axis()
        self.settingsChanged.emit()

    def _on_mt_inc_all_toggled(self, checked: bool) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "includeAllUnitsCheckBox"):
            self.active_view.includeAllUnitsCheckBox.setChecked(checked)
        elif hasattr(self.active_view, "update_axis"):
            self.active_view.update_axis()
        self.settingsChanged.emit()

    def _on_mt_poly_clicked(self) -> None:
        if not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "polySelectButton"):
            self.active_view.polySelectButton.click()
        elif hasattr(self.active_view, "toggle_polySelector"):
            self.active_view.toggle_polySelector()

    def _on_mt_del_clicked(self) -> None:
        if not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "deleterButton"):
            self.active_view.deleterButton.click()
        elif hasattr(self.active_view, "toggle_deleter"):
            self.active_view.toggle_deleter()

    def _on_st_multi_toggled(self, checked: bool) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "channel_bar") and self.active_view.channel_bar is not None:
            self.active_view.channel_bar.chk_multichannel.setChecked(checked)
        elif hasattr(self.active_view, "chk_multichannel"):
            self.active_view.chk_multichannel.setChecked(checked)
        self.settingsChanged.emit()

    def _on_st_conv_toggled(self, checked: bool) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "chk_multichannel_conv"):
            self.active_view.chk_multichannel_conv.setChecked(checked)
        elif hasattr(self.active_view, "chk_conv_peaks"):
            self.active_view.chk_conv_peaks.setChecked(checked)
        self.settingsChanged.emit()

    def _on_st_spacing_changed(self, val: float) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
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

    def _on_st_maxima_changed(self, val: int) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "select_local_maxima_width"):
            self.active_view.select_local_maxima_width = val
        self.settingsChanged.emit()

    def _on_fix_axis_mode_changed(self, idx: int) -> None:
        self._update_fixed_mode_visibility(idx)
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        mode = "time" if idx == 1 else "sweep"
        if hasattr(self.active_view, "set_settings"):
            self.active_view.set_settings({"y_axis_mode": mode})
        elif hasattr(self.active_view, "y_axis_combo"):
            self.active_view.y_axis_combo.setCurrentIndex(idx)
        self.settingsChanged.emit()

    def _on_fix_scale_mode_changed(self, text: str) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "scale_mode_combo"):
            self.active_view.scale_mode_combo.setCurrentText(text)
        elif hasattr(self.active_view, "set_scale_setting"):
            self.active_view.set_scale_setting(text)
        elif hasattr(self.active_view, "set_settings"):
            self.active_view.set_settings({"scale_mode": text})
        self.settingsChanged.emit()

    def _on_fix_scale_changed(self, val: float) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "scale_spinner"):
            self.active_view.scale_spinner.setValue(val)
        elif hasattr(self.active_view, "scale"):
            self.active_view.scale = val
            if hasattr(self.active_view, "update_plot"):
                self.active_view.update_plot()
            elif hasattr(self.active_view, "plot"):
                self.active_view.plot()
        self.settingsChanged.emit()

    def _on_fix_sweeps_changed(self) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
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

    def _on_fix_time_window_changed(self, val: float) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "set_settings"):
            self.active_view.set_settings({"time_window_s": val})
        elif hasattr(self.active_view, "time_window_spinner"):
            self.active_view.time_window_spinner.setValue(val)
        self.settingsChanged.emit()

    def _on_unit_neighbors_toggled(self, checked: bool) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "chk_show_neighbors"):
            self.active_view.chk_show_neighbors.setChecked(checked)
        self.settingsChanged.emit()

    def _on_unit_window_changed(self, val: float) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "spin_window_ms"):
            self.active_view.spin_window_ms.setValue(val)
        elif hasattr(self.active_view, "window_size"):
            self.active_view.window_size = val
            if hasattr(self.active_view, "update_plot"):
                self.active_view.update_plot()
        self.settingsChanged.emit()

    def _on_unit_last_n_changed(self, val: int) -> None:
        if self._block_updates or not self._is_view_alive(self.active_view):
            return
        if hasattr(self.active_view, "spin_last_n"):
            self.active_view.spin_last_n.setValue(val)
        self.settingsChanged.emit()
