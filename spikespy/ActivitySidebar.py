"""VS Code-style Activity Bar and collapsible dedicated sidebar container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

try:
    from shiboken6 import isValid as _qt_is_valid
except Exception:
    _qt_is_valid = lambda _obj: True


@dataclass
class SidebarPanelEntry:
    panel_id: str
    title: str
    icon_text: str
    widget: QWidget
    button: QToolButton
    permanent: bool = True


class ActivitySidebar(QWidget):
    """Manages a VS Code-style far-left Activity Bar and a separate collapsible Side Pane.

    The caller places `activity_bar` on the far left of the main layout and
    `sidebar_pane` as the left widget of a `QSplitter` alongside the main dock area.
    """

    panelActivated = Signal(str)
    collapsedChanged = Signal(bool)
    panelAdded = Signal(str, object)
    panelRemoved = Signal(str, object)
    popoutRequested = Signal(str, object)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._entries: Dict[str, SidebarPanelEntry] = {}
        self._order: List[str] = []
        self._active_id: Optional[str] = None
        self._collapsed: bool = False
        self._add_menu_builder: Optional[Callable[[QMenu], None]] = None

        # 1. Far-left Activity Bar (always visible vertical icon rail)
        self.activity_bar = QFrame(parent)
        self.activity_bar.setObjectName("ActivityBar")
        self.activity_bar.setFixedWidth(44)
        self.activity_bar.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.activity_bar.setStyleSheet(
            "QFrame#ActivityBar {"
            " background: #f1f5f9; border-right: 1px solid #cbd5e1;"
            "}"
            "QToolButton[activityItem='true'] {"
            " border: none; border-left: 3px solid transparent;"
            " border-radius: 0px; padding: 6px 0px; font-size: 16px;"
            " color: #475569; background: transparent;"
            "}"
            "QToolButton[activityItem='true']:hover {"
            " background: #e2e8f0; color: #0f172a;"
            "}"
            "QToolButton[activityItem='true']:checked {"
            " border-left: 3px solid #2563eb; background: #e2e8f0; color: #0f172a;"
            "}"
            "QToolButton#ActivityBarAddButton {"
            " border: none; border-radius: 4px; padding: 6px 0px;"
            " font-size: 16px; font-weight: bold; color: #334155;"
            "}"
            "QToolButton#ActivityBarAddButton:hover {"
            " background: #e2e8f0; color: #0f172a;"
            "}"
        )

        self._bar_layout = QVBoxLayout(self.activity_bar)
        self._bar_layout.setContentsMargins(0, 4, 0, 6)
        self._bar_layout.setSpacing(2)

        self._buttons_layout = QVBoxLayout()
        self._buttons_layout.setContentsMargins(0, 0, 0, 0)
        self._buttons_layout.setSpacing(2)
        self._bar_layout.addLayout(self._buttons_layout)
        self._bar_layout.addStretch(1)

        # Bottom "+" button to add panels to the sidebar
        self.btn_add_panel = QToolButton(self.activity_bar)
        self.btn_add_panel.setObjectName("ActivityBarAddButton")
        self.btn_add_panel.setText("+")
        self.btn_add_panel.setFixedSize(40, 34)
        self.btn_add_panel.setToolTip("Add a panel to the sidebar")
        self.btn_add_panel.setPopupMode(QToolButton.InstantPopup)
        self.add_panel_menu = QMenu(self.btn_add_panel)
        self.add_panel_menu.aboutToShow.connect(self._on_add_menu_about_to_show)
        self.btn_add_panel.setMenu(self.add_panel_menu)
        self._bar_layout.addWidget(self.btn_add_panel, 0, Qt.AlignHCenter)

        # 2. Collapsible Side Panel Pane (placed inside QSplitter next to dock_manager)
        self.sidebar_pane = QFrame(parent)
        self.sidebar_pane.setObjectName("ActivitySidebarPane")
        self.sidebar_pane.setMinimumWidth(220)
        self.sidebar_pane.setStyleSheet(
            "QFrame#ActivitySidebarPane {"
            " background: #ffffff; border-right: 1px solid #cbd5e1;"
            "}"
        )
        pane_layout = QVBoxLayout(self.sidebar_pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)
        pane_layout.setSpacing(0)

        # Header bar showing current panel title + actions
        self.header_bar = QFrame(self.sidebar_pane)
        self.header_bar.setObjectName("ActivitySidebarHeader")
        self.header_bar.setStyleSheet(
            "QFrame#ActivitySidebarHeader {"
            " background: #f8fafc; border-bottom: 1px solid #e2e8f0;"
            "}"
        )
        hdr_layout = QHBoxLayout(self.header_bar)
        hdr_layout.setContentsMargins(10, 5, 6, 5)
        hdr_layout.setSpacing(4)

        self.lbl_title = QLabel("SIDEBAR", self.header_bar)
        self.lbl_title.setStyleSheet(
            "font-weight: bold; font-size: 11px; color: #334155;"
        )
        hdr_layout.addWidget(self.lbl_title, 1)

        self.btn_popout = QToolButton(self.header_bar)
        self.btn_popout.setText("↗")
        self.btn_popout.setToolTip("Move this panel out to the main workspace")
        self.btn_popout.setAutoRaise(True)
        self.btn_popout.clicked.connect(self._on_popout_clicked)
        self.btn_popout.setVisible(False)
        hdr_layout.addWidget(self.btn_popout)

        self.btn_remove = QToolButton(self.header_bar)
        self.btn_remove.setText("✕")
        self.btn_remove.setToolTip("Remove this panel from the sidebar")
        self.btn_remove.setAutoRaise(True)
        self.btn_remove.clicked.connect(self._on_remove_clicked)
        self.btn_remove.setVisible(False)
        hdr_layout.addWidget(self.btn_remove)

        self.btn_collapse = QToolButton(self.header_bar)
        self.btn_collapse.setText("◀")
        self.btn_collapse.setToolTip("Collapse sidebar (Ctrl+B)")
        self.btn_collapse.setAutoRaise(True)
        self.btn_collapse.clicked.connect(lambda _c=False: self.set_collapsed(True))
        hdr_layout.addWidget(self.btn_collapse)

        pane_layout.addWidget(self.header_bar)

        self.stack = QStackedWidget(self.sidebar_pane)
        pane_layout.addWidget(self.stack, 1)

    # ---------------------------------------------------------
    # Add-panel menu configuration
    # ---------------------------------------------------------
    def set_add_menu_builder(self, builder: Callable[[QMenu], None]) -> None:
        """Sets a callback that populates the Activity Bar '+' popup menu."""
        self._add_menu_builder = builder

    def _on_add_menu_about_to_show(self) -> None:
        self.add_panel_menu.clear()
        if self._add_menu_builder is not None:
            self._add_menu_builder(self.add_panel_menu)

    # ---------------------------------------------------------
    # Panel registration & management
    # ---------------------------------------------------------
    def add_panel(
        self,
        panel_id: str,
        title: str,
        icon_text: str,
        widget: QWidget,
        *,
        permanent: bool = True,
        activate: bool = False,
    ) -> str:
        """Adds a panel to the sidebar and creates its Activity Bar button."""
        if panel_id in self._entries:
            if activate:
                self.activate_panel(panel_id, reveal_if_collapsed=True)
            return panel_id

        btn = QToolButton(self.activity_bar)
        btn.setProperty("activityItem", True)
        btn.setText(icon_text)
        btn.setToolTip(title)
        btn.setCheckable(True)
        btn.setFixedSize(44, 38)
        btn.clicked.connect(
            lambda _checked=False, pid=panel_id: self._on_activity_button_clicked(pid)
        )
        btn.setContextMenuPolicy(Qt.CustomContextMenu)
        btn.customContextMenuRequested.connect(
            lambda pos, pid=panel_id, b=btn: self._show_button_context_menu(pid, b, pos)
        )

        self._buttons_layout.addWidget(btn)
        self.stack.addWidget(widget)

        entry = SidebarPanelEntry(
            panel_id=panel_id,
            title=title,
            icon_text=icon_text,
            widget=widget,
            button=btn,
            permanent=permanent,
        )
        self._entries[panel_id] = entry
        self._order.append(panel_id)

        if self._active_id is None or activate:
            self.activate_panel(panel_id, reveal_if_collapsed=activate)

        self.panelAdded.emit(panel_id, widget)
        return panel_id

    def remove_panel(self, panel_id: str, *, allow_permanent: bool = False) -> Optional[QWidget]:
        """Removes a panel from the sidebar and returns its widget."""
        entry = self._entries.get(panel_id)
        if entry is None:
            return None
        if entry.permanent and not allow_permanent:
            return None

        self._entries.pop(panel_id, None)
        if panel_id in self._order:
            self._order.remove(panel_id)

        widget = entry.widget
        if _qt_is_valid(widget):
            self.stack.removeWidget(widget)
            widget.setParent(None)

        if _qt_is_valid(entry.button):
            self._buttons_layout.removeWidget(entry.button)
            entry.button.setParent(None)
            entry.button.deleteLater()

        if self._active_id == panel_id:
            next_id = self._order[0] if self._order else None
            self._active_id = None
            if next_id is not None:
                self.activate_panel(next_id, reveal_if_collapsed=not self._collapsed)
            else:
                self.lbl_title.setText("SIDEBAR")
                self._update_header_buttons()

        self.panelRemoved.emit(panel_id, widget)
        return widget

    def get_panel(self, panel_id: str) -> Optional[QWidget]:
        entry = self._entries.get(panel_id)
        return entry.widget if entry is not None else None

    def get_entry(self, panel_id: str) -> Optional[SidebarPanelEntry]:
        return self._entries.get(panel_id)

    def panel_ids(self) -> List[str]:
        return list(self._order)

    def panel_widgets(self) -> List[QWidget]:
        return [self._entries[pid].widget for pid in self._order if pid in self._entries]

    def active_panel_id(self) -> Optional[str]:
        return self._active_id

    def active_widget(self) -> Optional[QWidget]:
        if self._active_id is None:
            return None
        entry = self._entries.get(self._active_id)
        return entry.widget if entry is not None else None

    def count(self) -> int:
        return len(self._order)

    # ---------------------------------------------------------
    # Activation & collapse/expand
    # ---------------------------------------------------------
    def activate_panel(
        self,
        panel_id: str,
        *,
        reveal_if_collapsed: bool = True,
        switch_tab: bool = True,
    ) -> Optional[QWidget]:
        """Activates the given sidebar panel (respecting reveal/switch flags)."""
        entry = self._entries.get(panel_id)
        if entry is None:
            return None

        if switch_tab or self._active_id is None:
            self._active_id = panel_id
            if _qt_is_valid(entry.widget):
                self.stack.setCurrentWidget(entry.widget)
            self.lbl_title.setText(entry.title.upper())
            self._update_header_buttons()

        if reveal_if_collapsed and self._collapsed:
            self.set_collapsed(False)
        else:
            self._sync_button_checked_states()

        if switch_tab:
            self.panelActivated.emit(panel_id)
        return entry.widget

    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        collapsed = bool(collapsed)
        if self._collapsed == collapsed:
            self.sidebar_pane.setVisible(not collapsed)
            self._sync_button_checked_states()
            return
        self._collapsed = collapsed
        self.sidebar_pane.setVisible(not collapsed)
        self._sync_button_checked_states()
        self.collapsedChanged.emit(self._collapsed)

    def toggle_collapsed(self) -> bool:
        self.set_collapsed(not self._collapsed)
        return self._collapsed

    # ---------------------------------------------------------
    # Internal UI handlers
    # ---------------------------------------------------------
    def _on_activity_button_clicked(self, panel_id: str) -> None:
        if panel_id == self._active_id and not self._collapsed:
            # Clicking the already-active icon collapses the sidebar (VS Code behavior)
            self.set_collapsed(True)
        else:
            self.activate_panel(panel_id, reveal_if_collapsed=True, switch_tab=True)

    def _sync_button_checked_states(self) -> None:
        for pid, entry in self._entries.items():
            if not _qt_is_valid(entry.button):
                continue
            should_check = (not self._collapsed) and (pid == self._active_id)
            entry.button.blockSignals(True)
            entry.button.setChecked(should_check)
            entry.button.blockSignals(False)

    def _update_header_buttons(self) -> None:
        entry = self._entries.get(self._active_id) if self._active_id else None
        is_custom = entry is not None and not entry.permanent
        self.btn_popout.setVisible(is_custom)
        self.btn_remove.setVisible(is_custom)

    def _on_popout_clicked(self) -> None:
        if self._active_id is None:
            return
        entry = self._entries.get(self._active_id)
        if entry is None or entry.permanent:
            return
        pid = entry.panel_id
        widget = self.remove_panel(pid)
        if widget is not None:
            self.popoutRequested.emit(pid, widget)

    def _on_remove_clicked(self) -> None:
        if self._active_id is None:
            return
        entry = self._entries.get(self._active_id)
        if entry is None or entry.permanent:
            return
        widget = self.remove_panel(entry.panel_id)
        if widget is not None and _qt_is_valid(widget):
            widget.deleteLater()

    def _show_button_context_menu(self, panel_id: str, btn: QToolButton, pos) -> None:
        entry = self._entries.get(panel_id)
        if entry is None:
            return
        menu = QMenu(btn)
        act_open = QAction(f"Show {entry.title}", menu)
        act_open.triggered.connect(
            lambda _c=False, pid=panel_id: self.activate_panel(pid, reveal_if_collapsed=True)
        )
        menu.addAction(act_open)
        if not entry.permanent:
            menu.addSeparator()
            act_popout = QAction("Move to Main Workspace", menu)
            act_popout.triggered.connect(lambda _c=False, pid=panel_id: self._popout_panel(pid))
            menu.addAction(act_popout)
            act_remove = QAction("Remove from Sidebar", menu)
            act_remove.triggered.connect(lambda _c=False, pid=panel_id: self._delete_panel(pid))
            menu.addAction(act_remove)
        menu.exec(btn.mapToGlobal(pos))

    def _popout_panel(self, panel_id: str) -> None:
        widget = self.remove_panel(panel_id)
        if widget is not None:
            self.popoutRequested.emit(panel_id, widget)

    def _delete_panel(self, panel_id: str) -> None:
        widget = self.remove_panel(panel_id)
        if widget is not None and _qt_is_valid(widget):
            widget.deleteLater()
