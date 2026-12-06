import cProfile
import copy
import json
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime
from os import environ
from pathlib import Path
from typing import Any, List, Optional, Union
from csv import writer

import matplotlib
import matplotlib.style as mplstyle
import neo
import numpy as np
import PySide6
import quantities as pq
import logging
from matplotlib.widgets import PolygonSelector
from neo.io import NixIO, NixIOFr
from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QModelIndex,
    QObject,
    Qt,
    Signal,
    Slot,
    QSettings,
    QTimer,
)
from PySide6.QtGui import QAction, QColor, QShortcut, QKeySequence, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMdiArea,
    QMdiSubWindow,
    QMenu,
    QMenuBar,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableView,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QMessageBox,
    QScrollArea,
    QTextEdit,
    QLabel,
)

from spikespy.check_update import ReleaseNotesDialog, VersionCheckThread
from spikespy.live_diagnostics import (
    compute_channel_diagnostics,
    compute_stim_watchdog,
    compute_units_live_health,
)
from spikespy.processing import MultiAnalogSignal

# import PySide6QtAds as QtAds
from .mng_file_selector import QNeoSelector
from .legacy_mpl import (
    MultiTraceView,
    SingleTraceView,
    UnitView,
    UnitFootprintView,
    EventView,
    MultiTraceFixedView,
)
from .NeoSettingsView import NeoSettingsView
from .SpikeGroupTable import SpikeGroupTableView
from .TrackingView import TrackingView
from .ViewerState import ViewerState, prompt_for_neo_file, tracked_neuron_unit
from .io_manager import (
    export_units_csv,
    export_units_npz,
    import_units_csv,
    prompt_for_neo_folder,
    save_state_to_nix,
)
from .UnitSuggestor import UnitSuggestor
from .open_ephys_addin import OpenEphysLiveView
from .ChannelGroupBar import ChannelGroupBar, ChannelGroupDialog
from .SharedChannelPanel import SharedChannelPanel
from .ChannelGroupContainer import ChannelGroupContainerView
from .ViewSettingsPanel import ViewSettingsPanel
from .ActiveUnitInfoView import ActiveUnitInfoView
from .SpikeProposalConfigView import SpikeProposalConfigView
from .UnitCurationView import UnitCurationView
from .ChannelPurposeView import ChannelPurposeWidget, ChannelPurposeDialog
from .helpers import apply_top_bars_visibility, notify_view_selected
from .dsp.detectors import (
    DetectorParamSpec,
    SpikeDetectorPlugin,
    SpikeDetectorRegistry,
    register_spike_detector,
)
import PySide6QtAds as QtAds
from typing import Dict

try:
    from .MultiTracePGView import MultiTracePGView
    from .MultiTraceFixedPGView import MultiTraceFixedPGView
    from .SingleTracePGView import SingleTracePGView
    from .UnitPGView import UnitPGView
    from .UnitFootprintPGView import UnitFootprintPGView
    _has_pg = True
except Exception as _e:
    logging.warning(f"PyQtGraph views not loaded: {_e}")
    _has_pg = False

mplstyle.use("fast")

window_options = {
    # 'TraceAnnotation': TraceView,
    "MultiTrace": MultiTraceView,
    "MultiTraceFixedView": MultiTraceFixedView,
    "UnitView": UnitView,
    "UnitFootprintView": UnitFootprintView,
    "SpikeGroupTable": SpikeGroupTableView,
    "SingleTraceView": SingleTraceView,
    "Settings": NeoSettingsView,
    "TrackingView": TrackingView,
    "Data": QNeoSelector,
    "Events": EventView,
    "OpenEphysLive": OpenEphysLiveView,
    "SharedChannelPanel": SharedChannelPanel,
    "ChannelGroupContainer": ChannelGroupContainerView,
    "ChannelPurpose": ChannelPurposeWidget,
    "ViewSettings": ViewSettingsPanel,
    "ActiveUnitInfo": ActiveUnitInfoView,
    "SpikeProposalConfig": SpikeProposalConfigView,
    "UnitCuration": UnitCurationView,
}
if _has_pg:
    window_options.update(
        {
            "MultiTrace (PyQtGraph)": MultiTracePGView,
            "MultiTraceFixed (PyQtGraph)": MultiTraceFixedPGView,
            "SingleTrace (PyQtGraph)": SingleTracePGView,
            "UnitView (PyQtGraph)": UnitPGView,
            "UnitFootprint (PyQtGraph)": UnitFootprintPGView,
        }
    )

suggestors: Dict[str, UnitSuggestor] = {}


class ProtocolPhasesDialog(QDialog):
    """Dialog for adding, editing, reordering, and removing protocol marker phases and automation."""

    def __init__(
        self,
        phases: List[str],
        defaults: List[str],
        parent: Optional[QWidget] = None,
        phase_actions: Optional[Dict[str, Dict[str, Any]]] = None,
        available_layouts: Optional[List[str]] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Configure Protocol Phases")
        self.setMinimumSize(460, 440)
        self._defaults = list(defaults)
        self._phase_actions: Dict[str, Dict[str, Any]] = {
            str(k): dict(v)
            for k, v in (phase_actions or {}).items()
            if isinstance(v, dict)
        }
        self._available_layouts: List[str] = [
            str(x) for x in (available_layouts or []) if str(x).strip()
        ]
        self._syncing_auto = False

        layout = QVBoxLayout(self)

        hint = QLabel(
            "Customize protocol phases for quick tagging. "
            "The first 9 phases are automatically assigned Ctrl+1 through Ctrl+9. "
            "Optionally configure automatic actions (layout switch, live auto-scan, checkpoint) per phase.",
            self,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        add_row = QHBoxLayout()
        self.edit_new_phase = QLineEdit(self)
        self.edit_new_phase.setPlaceholderText("New phase name (e.g., 2 Hz Tetanus Start)...")
        self.edit_new_phase.returnPressed.connect(self._add_phase)
        self.btn_add = QPushButton("Add", self)
        self.btn_add.clicked.connect(self._add_phase)
        add_row.addWidget(self.edit_new_phase, 1)
        add_row.addWidget(self.btn_add)
        layout.addLayout(add_row)

        list_row = QHBoxLayout()
        self.list_phases = QListWidget(self)
        self.list_phases.setDragDropMode(QAbstractItemView.InternalMove)
        self.list_phases.setDefaultDropAction(Qt.MoveAction)
        self.list_phases.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_phases.currentRowChanged.connect(self._on_phase_selection_changed)
        list_row.addWidget(self.list_phases, 1)

        side_btns = QVBoxLayout()
        self.btn_up = QPushButton("↑ Up", self)
        self.btn_up.clicked.connect(lambda: self._move_selected(-1))
        self.btn_down = QPushButton("↓ Down", self)
        self.btn_down.clicked.connect(lambda: self._move_selected(1))
        self.btn_rename = QPushButton("Rename", self)
        self.btn_rename.clicked.connect(self._rename_selected)
        self.btn_remove = QPushButton("Remove", self)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_reset = QPushButton("Reset Defaults", self)
        self.btn_reset.clicked.connect(self._reset_defaults)
        for btn in (self.btn_up, self.btn_down, self.btn_rename, self.btn_remove):
            side_btns.addWidget(btn)
        side_btns.addStretch(1)
        side_btns.addWidget(self.btn_reset)
        list_row.addLayout(side_btns)
        layout.addLayout(list_row, 1)

        # Phase automation settings
        self.grp_phase_auto = QGroupBox("Selected Phase Automation", self)
        auto_form = QFormLayout(self.grp_phase_auto)
        auto_form.setContentsMargins(8, 8, 8, 8)
        auto_form.setSpacing(4)

        self.combo_phase_layout = QComboBox(self.grp_phase_auto)
        self.combo_phase_layout.addItem("(Unchanged)", "")
        for lname in self._available_layouts:
            self.combo_phase_layout.addItem(lname, lname)
        self.combo_phase_layout.currentIndexChanged.connect(self._on_phase_auto_changed)
        auto_form.addRow("Switch Layout:", self.combo_phase_layout)

        self.combo_phase_auto_scan = QComboBox(self.grp_phase_auto)
        self.combo_phase_auto_scan.addItem("(Unchanged)", "")
        self.combo_phase_auto_scan.addItem("Enable Live Auto-Scan", "on")
        self.combo_phase_auto_scan.addItem("Disable Live Auto-Scan", "off")
        self.combo_phase_auto_scan.currentIndexChanged.connect(self._on_phase_auto_changed)
        auto_form.addRow("Live Auto-Scan:", self.combo_phase_auto_scan)

        self.chk_phase_checkpoint = QCheckBox(
            "Save Live Checkpoint on Phase Start", self.grp_phase_auto
        )
        self.chk_phase_checkpoint.toggled.connect(self._on_phase_auto_changed)
        auto_form.addRow(self.chk_phase_checkpoint)
        layout.addWidget(self.grp_phase_auto)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._populate(phases)
        if self.list_phases.count() > 0:
            self.list_phases.setCurrentRow(0)
        else:
            self._on_phase_selection_changed(-1)

    def _populate(self, phases: List[str]):
        self.list_phases.clear()
        for label in phases:
            text = str(label).strip()
            if not text:
                continue
            item = QListWidgetItem(text)
            item.setFlags(item.flags() | Qt.ItemIsEditable)
            self.list_phases.addItem(item)

    def _current_phase_label(self) -> str:
        item = self.list_phases.currentItem()
        return item.text().strip() if item is not None else ""

    def _on_phase_selection_changed(self, row: int):
        label = self._current_phase_label() if row >= 0 else ""
        self.grp_phase_auto.setEnabled(bool(label))
        cfg = dict(self._phase_actions.get(label, {})) if label else {}
        self._syncing_auto = True
        try:
            lname = str(cfg.get("layout", "") or "")
            if lname and self.combo_phase_layout.findData(lname) < 0:
                self.combo_phase_layout.addItem(lname, lname)
            lidx = self.combo_phase_layout.findData(lname)
            self.combo_phase_layout.setCurrentIndex(max(0, lidx))

            ascan = str(cfg.get("auto_scan", "") or "")
            aidx = self.combo_phase_auto_scan.findData(ascan)
            self.combo_phase_auto_scan.setCurrentIndex(max(0, aidx))

            self.chk_phase_checkpoint.setChecked(bool(cfg.get("checkpoint", False)))
        finally:
            self._syncing_auto = False

    def _on_phase_auto_changed(self, *_args):
        if self._syncing_auto:
            return
        label = self._current_phase_label()
        if not label:
            return
        entry = {
            "layout": str(self.combo_phase_layout.currentData() or ""),
            "auto_scan": str(self.combo_phase_auto_scan.currentData() or ""),
            "checkpoint": bool(self.chk_phase_checkpoint.isChecked()),
        }
        if entry["layout"] or entry["auto_scan"] or entry["checkpoint"]:
            self._phase_actions[label] = entry
        else:
            self._phase_actions.pop(label, None)

    def _add_phase(self):
        text = self.edit_new_phase.text().strip()
        if not text:
            return
        existing = [
            self.list_phases.item(i).text().strip()
            for i in range(self.list_phases.count())
        ]
        if text in existing:
            self.list_phases.setCurrentRow(existing.index(text))
            self.edit_new_phase.clear()
            return
        item = QListWidgetItem(text)
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        self.list_phases.addItem(item)
        self.list_phases.setCurrentItem(item)
        self.edit_new_phase.clear()

    def _move_selected(self, delta: int):
        row = self.list_phases.currentRow()
        if row < 0:
            return
        new_row = row + delta
        if not (0 <= new_row < self.list_phases.count()):
            return
        item = self.list_phases.takeItem(row)
        self.list_phases.insertItem(new_row, item)
        self.list_phases.setCurrentRow(new_row)

    def _rename_selected(self):
        item = self.list_phases.currentItem()
        if item is not None:
            self.list_phases.editItem(item)

    def _remove_selected(self):
        row = self.list_phases.currentRow()
        if row >= 0:
            item = self.list_phases.takeItem(row)
            if item is not None:
                self._phase_actions.pop(item.text().strip(), None)

    def _reset_defaults(self):
        self._phase_actions.clear()
        self._populate(self._defaults)
        if self.list_phases.count() > 0:
            self.list_phases.setCurrentRow(0)

    def get_phases(self) -> List[str]:
        phases: List[str] = []
        seen = set()
        for i in range(self.list_phases.count()):
            text = self.list_phases.item(i).text().strip()
            if text and text not in seen:
                seen.add(text)
                phases.append(text)
        return phases

    def get_phase_actions(self) -> Dict[str, Dict[str, Any]]:
        valid = set(self.get_phases())
        return {
            k: dict(v)
            for k, v in self._phase_actions.items()
            if k in valid and isinstance(v, dict)
        }


class MdiView(QMainWindow):
    # signals
    loadFile = Signal(str, str)
    _saveCompleted = Signal(str, bool, str)

    _PROTOCOL_MARKER_PRESETS = (
        "Baseline Start",
        "2 Hz Tetanus Start",
        "2 Hz Tetanus End",
        "Recovery",
        "Mechanical Stim",
        "Patient Movement / Artifact",
    )

    def _is_permanent_sidebar_dock(self, dw) -> bool:
        if dw is None:
            return False
        return dw in getattr(self, "_permanent_sidebar_docks", [])

    def _configure_permanent_sidebar_dock(self, dock: QtAds.CDockWidget):
        dock.setFeature(QtAds.CDockWidget.DockWidgetClosable, False)
        dock.setFeature(QtAds.CDockWidget.DockWidgetDeleteOnClose, False)
        dock.setFeature(QtAds.CDockWidget.DockWidgetForceCloseWithArea, False)
        dock.setFeature(QtAds.CDockWidget.DockWidgetPinnable, True)

    def _init_permanent_sidebar(self):
        """Creates the permanent, collapsible left sidebar containing core tool sub-panels."""
        self._permanent_sidebar_docks: List[QtAds.CDockWidget] = []

        self.settings_panel = ViewSettingsPanel(
            parent=self, state=self.state, initial_page="view", show_page_bar=False
        )
        self.dock_settings = QtAds.CDockWidget("View Settings")
        self.dock_settings.setWidget(self.settings_panel)
        self._configure_permanent_sidebar_dock(self.dock_settings)

        self.channels_settings_panel = ViewSettingsPanel(
            parent=self, state=self.state, initial_page="channels", show_page_bar=False
        )
        self.channels_settings_panel.setWindowTitle("Channels")
        self.dock_channels_settings = QtAds.CDockWidget("Channels")
        self.dock_channels_settings.setWidget(self.channels_settings_panel)
        self._configure_permanent_sidebar_dock(self.dock_channels_settings)

        self.nav_settings_panel = ViewSettingsPanel(
            parent=self, state=self.state, initial_page="nav", show_page_bar=False
        )
        self.nav_settings_panel.setWindowTitle("Axis Limits")
        self.dock_nav_settings = QtAds.CDockWidget("Axis Limits")
        self.dock_nav_settings.setWidget(self.nav_settings_panel)
        self._configure_permanent_sidebar_dock(self.dock_nav_settings)

        self.stream_settings_panel = ViewSettingsPanel(
            parent=self, state=self.state, initial_page="stream", show_page_bar=False
        )
        self.stream_settings_panel.setWindowTitle("Streaming")
        self.dock_stream_settings = QtAds.CDockWidget("Streaming")
        self.dock_stream_settings.setWidget(self.stream_settings_panel)
        self._configure_permanent_sidebar_dock(self.dock_stream_settings)

        self._sidebar_settings_panels: List[ViewSettingsPanel] = [
            self.settings_panel,
            self.channels_settings_panel,
            self.nav_settings_panel,
            self.stream_settings_panel,
        ]

        self.active_unit_info_panel = ActiveUnitInfoView(parent=self, state=self.state)
        self.dock_active_unit_info = QtAds.CDockWidget("Active Unit Info")
        self.dock_active_unit_info.setWidget(self.active_unit_info_panel)
        self._configure_permanent_sidebar_dock(self.dock_active_unit_info)

        self.shared_channel_panel = SharedChannelPanel(parent=self, state=self.state)
        self.dock_shared_channel = QtAds.CDockWidget("Shared Channels")
        self.dock_shared_channel.setWidget(self.shared_channel_panel)
        self._configure_permanent_sidebar_dock(self.dock_shared_channel)

        self.neo_settings_panel = NeoSettingsView(parent=self, state=self.state)
        self.dock_neo_settings = QtAds.CDockWidget("Recording Settings")
        self.dock_neo_settings.setWidget(self.neo_settings_panel)
        self._configure_permanent_sidebar_dock(self.dock_neo_settings)

        self._permanent_sidebar_docks = [
            self.dock_settings,
            self.dock_channels_settings,
            self.dock_nav_settings,
            self.dock_stream_settings,
            self.dock_active_unit_info,
            self.dock_shared_channel,
            self.dock_neo_settings,
        ]

        sidebar_area = self.dock_manager.addDockWidget(
            QtAds.LeftDockWidgetArea, self.dock_settings
        )
        for dock in self._permanent_sidebar_docks[1:]:
            self.dock_manager.addDockWidgetTabToArea(dock, sidebar_area)

        self._sidebar_area = sidebar_area
        if sidebar_area is not None:
            try:
                sidebar_area.setCurrentDockWidget(self.dock_settings)
            except Exception:
                pass
        if hasattr(self.dock_settings, "setAsCurrentTab"):
            try:
                self.dock_settings.setAsCurrentTab()
            except Exception:
                pass

    def _ensure_permanent_sidebar(self):
        """Ensures all permanent sidebar panels exist and remain accessible (docked or auto-hidden)."""
        if not getattr(self, "_permanent_sidebar_docks", None):
            self._init_permanent_sidebar()
            return

        all_docks = set(self.dock_manager.dockWidgetsMap().values())
        sidebar_area = None
        for dw in self._permanent_sidebar_docks:
            try:
                if dw.autoHideDockContainer() is None and dw.dockAreaWidget() is not None and not dw.isClosed():
                    sidebar_area = dw.dockAreaWidget()
                    break
            except RuntimeError:
                pass

        for dw in list(self._permanent_sidebar_docks):
            try:
                self._configure_permanent_sidebar_dock(dw)
                in_autohide = dw.autoHideDockContainer() is not None
                if in_autohide:
                    continue
                if dw not in all_docks or dw.dockAreaWidget() is None:
                    if sidebar_area is None:
                        sidebar_area = self.dock_manager.addDockWidget(
                            QtAds.LeftDockWidgetArea, dw
                        )
                    else:
                        self.dock_manager.addDockWidgetTabToArea(dw, sidebar_area)
                elif dw.isClosed():
                    dw.toggleView(True)
                    if dw.dockAreaWidget() is None:
                        if sidebar_area is None:
                            sidebar_area = self.dock_manager.addDockWidget(
                                QtAds.LeftDockWidgetArea, dw
                            )
                        else:
                            self.dock_manager.addDockWidgetTabToArea(dw, sidebar_area)
            except RuntimeError:
                pass

        if sidebar_area is not None:
            self._sidebar_area = sidebar_area

    def is_sidebar_collapsed(self) -> bool:
        """Returns True if all permanent sidebar panels are currently collapsed into the auto-hide rail."""
        docks = getattr(self, "_permanent_sidebar_docks", [])
        if not docks:
            return False
        for dw in docks:
            try:
                if dw.autoHideDockContainer() is None:
                    return False
            except RuntimeError:
                return False
        return True

    def set_sidebar_collapsed(self, collapsed: bool):
        """Collapses the permanent sidebar into the left auto-hide rail or expands it back to a left dock area."""
        self._ensure_permanent_sidebar()
        docks = getattr(self, "_permanent_sidebar_docks", [])
        if not docks:
            return

        if collapsed:
            for dw in docks:
                try:
                    if dw.autoHideDockContainer() is None:
                        dw.setAutoHide(True, QtAds.SideBarLeft)
                except RuntimeError:
                    pass
        else:
            active_dock = self.dock_settings
            first_area = None
            for dw in docks:
                try:
                    if dw.autoHideDockContainer() is not None:
                        dw.setAutoHide(False)
                    if dw.isClosed():
                        dw.toggleView(True)
                    if first_area is None:
                        if dw.dockAreaWidget() is None:
                            first_area = self.dock_manager.addDockWidget(
                                QtAds.LeftDockWidgetArea, dw
                            )
                        else:
                            first_area = dw.dockAreaWidget()
                    else:
                        if dw.dockAreaWidget() is not first_area:
                            self.dock_manager.addDockWidgetTabToArea(dw, first_area)
                except RuntimeError:
                    pass
            if first_area is not None:
                self._sidebar_area = first_area
                try:
                    first_area.setCurrentDockWidget(active_dock)
                except Exception:
                    pass
            if hasattr(active_dock, "setAsCurrentTab"):
                try:
                    active_dock.setAsCurrentTab()
                except Exception:
                    pass

    def toggle_sidebar_collapsed(self) -> bool:
        """Toggles the permanent left sidebar between collapsed (auto-hide) and expanded."""
        new_collapsed = not self.is_sidebar_collapsed()
        self.set_sidebar_collapsed(new_collapsed)
        return new_collapsed

    def _activate_sidebar_dock(
        self,
        dock: QtAds.CDockWidget,
        reveal_if_collapsed: bool = True,
        switch_tab: bool = True,
    ):
        self._ensure_permanent_sidebar()
        if dock is None:
            return None
        container = dock.autoHideDockContainer()
        if container is not None:
            if reveal_if_collapsed:
                try:
                    container.collapseView(False)
                except Exception:
                    dock.show()
            return dock.widget()
        if dock.isClosed():
            dock.toggleView(True)
            if dock.dockAreaWidget() is None:
                self.dock_manager.addDockWidget(QtAds.LeftDockWidgetArea, dock)
        dock.show()
        if switch_tab:
            dock.raise_()
            if dock.dockAreaWidget() is not None:
                try:
                    dock.dockAreaWidget().setCurrentDockWidget(dock)
                except Exception:
                    pass
            if hasattr(dock, "setAsCurrentTab") and callable(getattr(dock, "setAsCurrentTab")):
                try:
                    dock.setAsCurrentTab()
                except Exception:
                    pass
        return dock.widget()

    def clear_dock_area(self, include_sidebar: bool = False):
        """Closes all open workspace dock widgets while preserving the permanent sidebar."""
        all_docks: List[QtAds.CDockWidget] = list(self.dock_manager.dockWidgets())
        for ahc in list(self.dock_manager.autoHideWidgets()):
            try:
                dw = ahc.dockWidget()
                if dw is not None and dw not in all_docks:
                    all_docks.append(dw)
            except RuntimeError:
                pass

        live_dock = getattr(self, "_open_ephys_live_dock", None)
        for dw in all_docks:
            if not include_sidebar and self._is_permanent_sidebar_dock(dw):
                continue
            if not include_sidebar and live_dock is not None and dw is live_dock:
                # Preserve singleton OpenEphysLive dock (DockWidgetDeleteOnClose=False)
                # across layout switches so an active live stream is never torn down.
                dw.closeDockWidget()
                continue
            w = dw.widget()
            # Cancel pending idle draws on canvases before close/deletion
            for target in ([w] + (w.get_child_views() if hasattr(w, "get_child_views") else [])):
                for c_attr in ("view", "canvas", "figure_canvas"):
                    cv = getattr(target, c_attr, None)
                    if cv is not None:
                        try:
                            cv._draw_pending = False
                            PySide6.QtCore.QCoreApplication.removePostedEvents(cv)
                        except Exception:
                            pass
            dw.closeDockWidget()
            self.dock_manager.removeDockWidget(dw)
        self.cur_windows.clear()
        if include_sidebar:
            self._open_ephys_live_dock = None
        if hasattr(self, "extra_settings_panels"):
            self.extra_settings_panels.clear()
        if include_sidebar:
            self._permanent_sidebar_docks = []
            self._sidebar_settings_panels = []
            self.dock_settings = None
            self.settings_panel = None
            self.dock_channels_settings = None
            self.channels_settings_panel = None
            self.dock_nav_settings = None
            self.nav_settings_panel = None
            self.dock_stream_settings = None
            self.stream_settings_panel = None
            self.dock_active_unit_info = None
            self.active_unit_info_panel = None
            self.dock_shared_channel = None
            self.shared_channel_panel = None
            self.dock_neo_settings = None
            self.neo_settings_panel = None
            self._sidebar_area = None
        else:
            self._ensure_permanent_sidebar()

    def save_perspective_as(self, name: str):
        if not name:
            return
        name = str(name).strip()
        if not name:
            return
        logging.info(f"Saving perspective '{name}' to settings file: {self.settings_file.fileName()}")
        self.dock_manager.addPerspective(name)
        group_key = f"perspective_{name}" if name != "main" else "view"
        self.settings_file.beginGroup(group_key)
        self.dock_manager.savePerspectives(self.settings_file)
        class_to_str = {v: k for k, v in self.window_options.items()}
        view_widgets = [
            x
            for x in self.dock_manager.dockWidgets()
            if not self._is_permanent_sidebar_dock(x)
            and not isinstance(x.widget(), ViewSettingsPanel)
            and x is not getattr(self, "dock_settings", None)
            and x.windowTitle() != "View Settings"
        ]
        self.settings_file.beginWriteArray("window", len(view_widgets))
        for i, x in enumerate(view_widgets):
            self.settings_file.setArrayIndex(i)
            self.settings_file.setValue("name", x.windowTitle())
            w_widget = x.widget()
            self.settings_file.setValue("class", class_to_str.get(type(w_widget), ""))
            try:
                settings = w_widget.get_settings()
            except Exception:
                settings = {}
            self.settings_file.setValue("settings", settings)

        self.settings_file.endArray()
        self.settings_file.endGroup()
        if name != "main":
            order = self._load_saved_layout_order()
            if name not in order:
                order.append(name)
                self._save_saved_layout_order(order)
        self.settings_file.sync()
        self._rebuild_layouts_menu()

    def _load_saved_layout_order(self) -> List[str]:
        raw = None
        if hasattr(self, "settings_file") and self.settings_file is not None:
            raw = self.settings_file.value("saved_layout_order", None)
        if isinstance(raw, str) and raw.strip():
            try:
                data = json.loads(raw)
                if isinstance(data, list):
                    return [str(x).strip() for x in data if str(x).strip()]
            except Exception:
                return []
        elif isinstance(raw, (list, tuple)):
            return [str(x).strip() for x in raw if str(x).strip()]
        return []

    def _save_saved_layout_order(self, order: List[str]) -> None:
        if hasattr(self, "settings_file") and self.settings_file is not None:
            seen = set()
            cleaned = []
            for item in order or []:
                s = str(item).strip()
                if s and s not in seen:
                    seen.add(s)
                    cleaned.append(s)
            self.settings_file.setValue("saved_layout_order", json.dumps(cleaned))
            self.settings_file.sync()

    def get_saved_perspectives(self) -> List[str]:
        """Return all saved layout names in user-configured order."""
        discovered: List[str] = []
        if hasattr(self, "settings_file") and self.settings_file is not None:
            for g in self.settings_file.childGroups():
                if g.startswith("perspective_"):
                    p_name = g[len("perspective_") :]
                    if p_name and p_name not in discovered:
                        discovered.append(p_name)
        if hasattr(self, "dock_manager") and self.dock_manager is not None:
            for p_name in list(self.dock_manager.perspectiveNames()):
                if p_name and p_name != "main" and p_name not in discovered:
                    discovered.append(p_name)

        saved_order = self._load_saved_layout_order()
        ordered: List[str] = [n for n in saved_order if n in discovered]
        for n in discovered:
            if n not in ordered:
                ordered.append(n)
        return ordered

    def reorder_saved_perspectives(self, order: List[str]) -> List[str]:
        """Persist a new display order for saved layouts in the Layouts dropdown."""
        existing = self.get_saved_perspectives()
        new_order = [n for n in order if n in existing]
        for n in existing:
            if n not in new_order:
                new_order.append(n)
        self._save_saved_layout_order(new_order)
        self._rebuild_layouts_menu()
        return new_order

    def move_saved_perspective(self, name: str, delta: int) -> List[str]:
        """Move a saved layout up (-1) or down (+1) in the Layouts dropdown."""
        order = self.get_saved_perspectives()
        if name not in order:
            return order
        idx = order.index(name)
        new_idx = idx + int(delta)
        if not (0 <= new_idx < len(order)):
            return order
        order[idx], order[new_idx] = order[new_idx], order[idx]
        return self.reorder_saved_perspectives(order)

    def delete_saved_perspective(self, name: str) -> bool:
        """Delete a saved layout from QSettings and the dock manager."""
        name = str(name or "").strip()
        if not name:
            return False
        removed = False
        if hasattr(self, "dock_manager") and self.dock_manager is not None:
            if name in self.dock_manager.perspectiveNames():
                try:
                    self.dock_manager.removePerspective(name)
                    removed = True
                except Exception:
                    pass
        if hasattr(self, "settings_file") and self.settings_file is not None:
            group_key = f"perspective_{name}"
            if group_key in self.settings_file.childGroups():
                self.settings_file.remove(group_key)
                removed = True
            order = [n for n in self._load_saved_layout_order() if n != name]
            self._save_saved_layout_order(order)
            self.settings_file.sync()
        self._rebuild_layouts_menu()
        if removed:
            sb = self.statusBar()
            if sb is not None:
                sb.showMessage(f"Deleted saved layout '{name}'", 2500)
        return removed

    def rename_saved_perspective(self, old_name: str, new_name: str) -> bool:
        """Rename a saved layout in QSettings while preserving its dock arrangement and order."""
        old_name = str(old_name or "").strip()
        new_name = str(new_name or "").strip()
        if not old_name or not new_name or old_name == new_name:
            return False
        if not (hasattr(self, "settings_file") and self.settings_file is not None):
            return False

        old_group = f"perspective_{old_name}"
        new_group = f"perspective_{new_name}"
        if old_group not in self.settings_file.childGroups():
            return False

        # Read all keys under old_group
        self.settings_file.beginGroup(old_group)
        keys = list(self.settings_file.allKeys())
        copied = [(k, self.settings_file.value(k)) for k in keys]
        self.settings_file.endGroup()

        # Write under new_group, updating stored perspective name entries
        self.settings_file.remove(new_group)
        self.settings_file.beginGroup(new_group)
        for k, v in copied:
            if (k == old_name or k.endswith(f"/{old_name}")):
                new_k = k[: -len(old_name)] + new_name
                self.settings_file.setValue(new_k, v)
            elif k.endswith("/Name") and v == old_name:
                self.settings_file.setValue(k, new_name)
            else:
                self.settings_file.setValue(k, v)
        self.settings_file.endGroup()

        self.settings_file.remove(old_group)
        if hasattr(self, "dock_manager") and self.dock_manager is not None:
            if old_name in self.dock_manager.perspectiveNames():
                try:
                    self.dock_manager.removePerspective(old_name)
                except Exception:
                    pass

        order = self._load_saved_layout_order()
        if old_name in order:
            order = [new_name if n == old_name else n for n in order]
        elif new_name not in order:
            order.append(new_name)
        self._save_saved_layout_order(order)
        self.settings_file.sync()
        self._rebuild_layouts_menu()
        sb = self.statusBar()
        if sb is not None:
            sb.showMessage(f"Renamed layout '{old_name}' → '{new_name}'", 2500)
        return True

    def _prompt_rename_perspective(self, old_name: str):
        app = QApplication.instance()
        if app is not None and app.platformName() == "offscreen":
            return
        new_name, ok = QInputDialog.getText(
            self, "Rename Layout", f"New name for '{old_name}':", text=old_name
        )
        if ok and new_name and new_name.strip():
            self.rename_saved_perspective(old_name, new_name.strip())

    def load_perspective(self, name: str) -> bool:
        if not name:
            return False
        logging.info(f"Loading perspective '{name}' from settings file: {self.settings_file.fileName()}")
        group_key = f"perspective_{name}"
        if group_key not in self.settings_file.childGroups() and name == "main":
            group_key = "view"

        self.clear_dock_area()

        self.settings_file.beginGroup(group_key)
        self.dock_manager.loadPerspectives(self.settings_file)
        n_windows = self.settings_file.beginReadArray("window")
        for x in range(n_windows):
            self.settings_file.setArrayIndex(x)
            cls_name = self.settings_file.value("class")
            win_name = self.settings_file.value("name")
            settings = self.settings_file.value("settings")
            if cls_name in self.window_options:
                w = self.newWindow(cls_name, name=win_name)
                if hasattr(w, "set_settings") and settings:
                    try:
                        w.set_settings(settings)
                    except Exception:
                        pass
        self.settings_file.endArray()
        self.settings_file.endGroup()

        opened = False
        if name in self.dock_manager.perspectiveNames():
            self.dock_manager.openPerspective(name)
            opened = True

        # Ensure permanent sidebar panels remain intact after perspective restore
        self._ensure_permanent_sidebar()
        self.open_or_show_view_settings_panel(reveal_if_collapsed=False, switch_tab=False)

        # Follow the active or first configurable view in the newly loaded layout
        first_view = None
        for dw in self.dock_manager.dockWidgets():
            if self._is_permanent_sidebar_dock(dw):
                continue
            w = dw.widget()
            if w is not None and w is not getattr(self, "settings_panel", None):
                if hasattr(self, "settings_panel") and self.settings_panel is not None:
                    resolved = self.settings_panel._resolve_view(w)
                    if self.settings_panel._is_configurable_view(resolved):
                        first_view = resolved
                        break
        if first_view is not None:
            notify_view_selected(first_view, ensure_panel_visible=False)

        return opened

    def savePerspectives(self):
        self.save_perspective_as("main")

    def loadPerspectives(self):
        self.load_perspective("main")

    def prompt_save_perspective(self):
        default_name = "Custom Layout"
        if QApplication.instance() and QApplication.instance().platformName() == "offscreen":
            name = default_name
            ok = True
        else:
            name, ok = QInputDialog.getText(self, "Save Current Layout", "Layout Name:", text=default_name)
        if ok and name and name.strip():
            self.save_perspective_as(name.strip())

    def prompt_load_perspective(self):
        names = self.get_saved_perspectives()
        if not names:
            if QApplication.instance() and QApplication.instance().platformName() != "offscreen":
                QMessageBox.information(self, "No Layouts", "No saved layouts found.")
            return
        if QApplication.instance() and QApplication.instance().platformName() == "offscreen":
            selected = names[0]
            ok = True
        else:
            selected, ok = QInputDialog.getItem(self, "Load Layout", "Select Layout:", names, 0, False)
        if ok and selected:
            self.load_perspective(selected)

    def _rebuild_layouts_menu(self) -> None:
        menu = getattr(self, "_layout_menu", None)
        if menu is None:
            return
        menu.clear()

        menu.addAction(
            "🔍 Live Search Layout (Electrode Hunting)",
            lambda: self.apply_default_layout("Live Search Layout (Electrode Hunting)"),
        )
        menu.addAction(
            "🎯 Live Tracking Layout (Protocol Execution)",
            lambda: self.apply_default_layout("Live Tracking Layout (Protocol Execution)"),
        )
        menu.addSeparator()
        menu.addAction(
            "Shared Channel Group Suite (Synced)",
            lambda: self.apply_default_layout("Shared Channel Group Suite"),
        )
        menu.addAction(
            "Default Analysis Layout",
            lambda: self.apply_default_layout("Default Analysis Layout"),
        )
        menu.addAction(
            "Dual Unit Compare",
            lambda: self.apply_default_layout("Dual Unit Compare"),
        )
        menu.addAction(
            "Single Trace Inspector",
            lambda: self.apply_default_layout("Single Trace Inspector"),
        )

        saved_names = self.get_saved_perspectives()
        menu.addSeparator()
        if saved_names:
            for idx, p_name in enumerate(saved_names):
                menu.addAction(
                    f"⭐ {p_name}",
                    lambda _checked=False, name=p_name: self.load_perspective(name),
                )
            self.manage_layouts_menu = menu.addMenu("⚙ Manage Saved Layouts")
            for idx, p_name in enumerate(saved_names):
                sub = self.manage_layouts_menu.addMenu(p_name)
                sub.addAction(
                    "Update with Current Layout",
                    lambda _checked=False, name=p_name: self.save_perspective_as(name),
                )
                sub.addAction(
                    "Rename...",
                    lambda _checked=False, name=p_name: self._prompt_rename_perspective(name),
                )
                act_up = sub.addAction(
                    "↑ Move Up",
                    lambda _checked=False, name=p_name: self.move_saved_perspective(name, -1),
                )
                act_up.setEnabled(idx > 0)
                act_down = sub.addAction(
                    "↓ Move Down",
                    lambda _checked=False, name=p_name: self.move_saved_perspective(name, 1),
                )
                act_down.setEnabled(idx < len(saved_names) - 1)
                sub.addSeparator()
                sub.addAction(
                    "Delete",
                    lambda _checked=False, name=p_name: self.delete_saved_perspective(name),
                )
        else:
            self.manage_layouts_menu = None
            empty_act = menu.addAction("(No saved layouts)")
            empty_act.setEnabled(False)

        menu.addSeparator()
        menu.addAction("Save Current Layout As...", self.prompt_save_perspective)
        menu.addAction(
            "Reset to Default Layout",
            lambda: self.apply_default_layout("Default Analysis Layout"),
        )

    def open_or_show_shared_channel_panel(self):
        """Opens or activates the permanent SharedChannelPanel tab in the sidebar."""
        self._ensure_permanent_sidebar()
        if getattr(self, "dock_shared_channel", None) is not None:
            return self._activate_sidebar_dock(self.dock_shared_channel)
        for dw in self.dock_manager.dockWidgetsMap().values():
            if isinstance(dw.widget(), SharedChannelPanel):
                return self._activate_sidebar_dock(dw)
        return self.newWindow("SharedChannelPanel", pos=QtAds.BottomDockWidgetArea)

    def open_or_show_channel_purpose_panel(self):
        """Opens or activates the ChannelPurposeWidget dock panel."""
        for dw in self.dock_manager.dockWidgets():
            if isinstance(dw.widget(), ChannelPurposeWidget):
                if dw.isClosed():
                    dw.toggleView(True)
                    if dw.dockAreaWidget() is None:
                        self.dock_manager.addDockWidget(QtAds.RightDockWidgetArea, dw)
                dw.show()
                dw.raise_()
                if dw.dockAreaWidget() is not None:
                    try:
                        dw.dockAreaWidget().setCurrentDockWidget(dw)
                    except Exception:
                        pass
                if hasattr(dw, "setAsCurrentTab") and callable(getattr(dw, "setAsCurrentTab")):
                    try:
                        dw.setAsCurrentTab()
                    except Exception:
                        pass
                return dw.widget()
        return self.newWindow("ChannelPurpose", pos=QtAds.RightDockWidgetArea)

    def open_channel_purpose_dialog(self):
        """Opens ChannelPurposeDialog to configure APTrack/channel roles and reload/preprocess."""
        initial_roles = (
            self.state.get_channel_roles()
            if self.state is not None and hasattr(self.state, "get_channel_roles")
            else None
        )
        dlg = ChannelPurposeDialog(
            parent=self, state=self.state, initial_roles=initial_roles
        )
        accepted = dlg.exec_() if hasattr(dlg, "exec_") else dlg.exec()
        if accepted and self.state is not None:
            rec_no = dlg.get_config().get("record")
            if hasattr(self.state, "reload_with_channel_roles"):
                self.state.reload_with_channel_roles(dlg.get_roles(), record_no=rec_no)
            elif hasattr(self.state, "set_channel_roles"):
                self.state.set_channel_roles(dlg.get_roles(), apply_preprocess=True)
        return dlg

    def open_or_show_active_unit_info(self):
        """Opens or activates the permanent ActiveUnitInfoView tab in the sidebar."""
        self._ensure_permanent_sidebar()
        if getattr(self, "dock_active_unit_info", None) is not None:
            return self._activate_sidebar_dock(self.dock_active_unit_info)
        for dw in self.dock_manager.dockWidgetsMap().values():
            if isinstance(dw.widget(), ActiveUnitInfoView):
                return self._activate_sidebar_dock(dw)
        return self.newWindow("ActiveUnitInfo", pos=QtAds.RightDockWidgetArea)

    def open_or_show_neo_settings(self):
        """Opens or activates the permanent Recording Settings (NeoSettingsView) tab in the sidebar."""
        self._ensure_permanent_sidebar()
        if getattr(self, "dock_neo_settings", None) is not None:
            return self._activate_sidebar_dock(self.dock_neo_settings)
        for dw in self.dock_manager.dockWidgetsMap().values():
            if isinstance(dw.widget(), NeoSettingsView):
                return self._activate_sidebar_dock(dw)
        return self.newWindow("Settings", pos=QtAds.LeftDockWidgetArea)

    def open_or_show_spike_proposal_config(self):
        """Opens or activates the SpikeProposalConfigView dock panel."""
        for dw in self.dock_manager.dockWidgets():
            if isinstance(dw.widget(), SpikeProposalConfigView):
                if dw.isClosed():
                    dw.toggleView(True)
                    if dw.dockAreaWidget() is None:
                        self.dock_manager.addDockWidget(QtAds.RightDockWidgetArea, dw)
                dw.show()
                dw.raise_()
                if dw.dockAreaWidget() is not None:
                    try:
                        dw.dockAreaWidget().setCurrentDockWidget(dw)
                    except Exception:
                        pass
                if hasattr(dw, "setAsCurrentTab") and callable(getattr(dw, "setAsCurrentTab")):
                    try:
                        dw.setAsCurrentTab()
                    except Exception:
                        pass
                return dw.widget()
        return self.newWindow("SpikeProposalConfig", pos=QtAds.RightDockWidgetArea)

    def open_or_show_unit_curation(self):
        """Opens or activates UnitView (PyQtGraph) with its curation drawer expanded,
        falling back to standalone UnitCurationView if PyQtGraph is unavailable."""
        def _reveal_dock(dw):
            if dw.isClosed():
                dw.toggleView(True)
                if dw.dockAreaWidget() is None:
                    self.dock_manager.addDockWidget(QtAds.RightDockWidgetArea, dw)
            dw.show()
            dw.raise_()
            if dw.dockAreaWidget() is not None:
                try:
                    dw.dockAreaWidget().setCurrentDockWidget(dw)
                except Exception:
                    pass
            if hasattr(dw, "setAsCurrentTab") and callable(getattr(dw, "setAsCurrentTab")):
                try:
                    dw.setAsCurrentTab()
                except Exception:
                    pass

        if _has_pg and "UnitView (PyQtGraph)" in self.window_options:
            for dw in self.dock_manager.dockWidgets():
                w = dw.widget()
                target = None
                if isinstance(w, UnitPGView):
                    target = w
                elif hasattr(w, "inner_widget") and isinstance(
                    getattr(w, "inner_widget", None), UnitPGView
                ):
                    target = w.inner_widget
                if target is not None:
                    _reveal_dock(dw)
                    target.set_curation_expanded(True)
                    return target
            w = self.newWindow("UnitView (PyQtGraph)", pos=QtAds.RightDockWidgetArea)
            target = (
                w
                if isinstance(w, UnitPGView)
                else getattr(w, "inner_widget", None)
            )
            if isinstance(target, UnitPGView):
                target.set_curation_expanded(True)
                return target
            return w

        for dw in self.dock_manager.dockWidgets():
            if isinstance(dw.widget(), UnitCurationView):
                _reveal_dock(dw)
                try:
                    dw.widget().refresh()
                except Exception:
                    pass
                return dw.widget()
        return self.newWindow("UnitCuration", pos=QtAds.RightDockWidgetArea)

    def open_or_show_view_settings_panel(
        self, reveal_if_collapsed: bool = True, switch_tab: bool = True
    ):
        """Opens or brings to front the permanent View Settings panel in the left sidebar."""
        self._ensure_permanent_sidebar()
        return self._activate_sidebar_dock(
            self.dock_settings,
            reveal_if_collapsed=reveal_if_collapsed,
            switch_tab=switch_tab,
        )

    def open_or_show_channels_settings_panel(
        self, reveal_if_collapsed: bool = True, switch_tab: bool = True
    ):
        """Opens or brings to front the Channels settings sub-panel in the left sidebar."""
        self._ensure_permanent_sidebar()
        return self._activate_sidebar_dock(
            self.dock_channels_settings,
            reveal_if_collapsed=reveal_if_collapsed,
            switch_tab=switch_tab,
        )

    def open_or_show_nav_settings_panel(
        self, reveal_if_collapsed: bool = True, switch_tab: bool = True
    ):
        """Opens or brings to front the Axis Limits settings sub-panel in the left sidebar."""
        self._ensure_permanent_sidebar()
        return self._activate_sidebar_dock(
            self.dock_nav_settings,
            reveal_if_collapsed=reveal_if_collapsed,
            switch_tab=switch_tab,
        )

    def open_or_show_stream_settings_panel(
        self, reveal_if_collapsed: bool = True, switch_tab: bool = True
    ):
        """Opens or brings to front the Streaming settings sub-panel in the left sidebar."""
        self._ensure_permanent_sidebar()
        return self._activate_sidebar_dock(
            self.dock_stream_settings,
            reveal_if_collapsed=reveal_if_collapsed,
            switch_tab=switch_tab,
        )

    def _refresh_all_settings_panel_targets(self):
        panels: List[ViewSettingsPanel] = []
        if getattr(self, "settings_panel", None) is not None:
            panels.append(self.settings_panel)
        for sp in list(getattr(self, "_sidebar_settings_panels", [])) + list(
            getattr(self, "extra_settings_panels", [])
        ):
            if sp is not None and sp not in panels:
                panels.append(sp)
        for sp in panels:
            try:
                if hasattr(sp, "refresh_target_views"):
                    sp.refresh_target_views()
            except RuntimeError:
                pass

    def new_settings_panel(
        self,
        target_view: Optional[QWidget] = None,
        pinned: bool = False,
        page: str = "view",
        title: Optional[str] = None,
        dock_area=QtAds.RightDockWidgetArea,
    ) -> ViewSettingsPanel:
        panel = ViewSettingsPanel(
            parent=self, state=self.state, initial_page=page, show_page_bar=False
        )
        target = (
            target_view
            if target_view is not None
            else (
                self.settings_panel.active_view
                if getattr(self, "settings_panel", None) is not None
                else None
            )
        )
        if target is not None:
            if pinned:
                panel.pin_to_view(target)
            else:
                panel.setActiveView(target)

        if title is None:
            if pinned and panel.active_view is not None:
                view_title = panel._get_view_display_name(panel.active_view)
                dock_title = f"Settings ({page.capitalize()}): {view_title}"
            else:
                dock_title = f"{page.capitalize()} Settings"
        else:
            dock_title = title

        dock = QtAds.CDockWidget(dock_title)
        dock.setWidget(panel)
        dock.setFeature(QtAds.CDockWidget.DockWidgetDeleteOnClose, True)
        dock.setFeature(QtAds.CDockWidget.DockWidgetForceCloseWithArea, True)
        self.dock_manager.addDockWidget(dock_area, dock)
        dock.show()
        dock.raise_()

        if not hasattr(self, "extra_settings_panels"):
            self.extra_settings_panels = []
        self.extra_settings_panels.append(panel)
        self._refresh_all_settings_panel_targets()
        return panel

    def open_channel_groups_editor_pane(self):
        """Opens the Channels settings sub-panel and expands the Channel Groups editor pane."""
        panel = self.open_or_show_channels_settings_panel()
        if panel is not None and hasattr(panel, "show_channel_groups_editor"):
            panel.show_channel_groups_editor(open_pane=True)
        return panel

    def _on_hide_top_bars_changed(self, hide: bool):
        if hasattr(self, "act_hide_top_bars") and self.act_hide_top_bars.isChecked() != hide:
            self.act_hide_top_bars.setChecked(hide)
        if hasattr(self, "settings_file"):
            self.settings_file.setValue("hide_view_top_bars", hide)
        self.apply_top_bars_visibility_all(hide)

    def set_offline_mode(self, offline: bool):
        """Switch between Offline Mode (hides live streaming UI) and Live Mode."""
        offline = bool(offline)
        state = getattr(self, "state", None)
        if offline and state is not None and bool(getattr(state, "is_streaming", False)):
            dock = getattr(self, "_open_ephys_live_dock", None)
            live_view = None
            if dock is not None:
                try:
                    w = dock.widget()
                    if isinstance(w, OpenEphysLiveView):
                        live_view = w
                except RuntimeError:
                    live_view = None
            if live_view is not None and hasattr(live_view, "stop_stream"):
                live_view.stop_stream()
            elif hasattr(state, "stop_live_session"):
                state.stop_live_session()
        if state is not None and hasattr(state, "set_offline_mode"):
            state.set_offline_mode(offline)
        self._on_offline_mode_changed(offline)

    def _on_offline_mode_changed(self, offline: bool):
        offline = bool(offline)
        if hasattr(self, "act_offline_mode") and self.act_offline_mode.isChecked() != offline:
            self.act_offline_mode.blockSignals(True)
            self.act_offline_mode.setChecked(offline)
            self.act_offline_mode.blockSignals(False)
        if hasattr(self, "btn_offline_mode"):
            self.btn_offline_mode.blockSignals(True)
            self.btn_offline_mode.setChecked(offline)
            if offline:
                self.btn_offline_mode.setText("📂 Offline Mode")
                self.btn_offline_mode.setStyleSheet(
                    "background: #e2e8f0; color: #1e293b; border: 1px solid #94a3b8; "
                    "border-radius: 6px; padding: 2px 8px; font-weight: bold;"
                )
            else:
                self.btn_offline_mode.setText("📡 Live Mode")
                self.btn_offline_mode.setStyleSheet("")
            self.btn_offline_mode.blockSignals(False)
        if hasattr(self, "settings_file"):
            self.settings_file.setValue("offline_mode", offline)
        self._update_live_cockpit_bar()

    def apply_top_bars_visibility_all(self, hide: bool):
        if not hasattr(self, "dock_manager") or self.dock_manager is None:
            return
        for dw in self.dock_manager.dockWidgets():
            if self._is_permanent_sidebar_dock(dw):
                continue
            w = dw.widget()
            if w is not None and w is not getattr(self, "settings_panel", None):
                apply_top_bars_visibility(w, hide)

    def _on_dock_area_created(self, area):
        if area is not None and not getattr(area, "_spikespy_current_changed_connected", False):
            area.currentChanged.connect(self._on_dock_area_current_changed)
            area._spikespy_current_changed_connected = True

    def _on_dock_area_current_changed(self, index: int):
        area = self.sender()
        if area is not None and hasattr(area, "currentDockWidget") and callable(getattr(area, "currentDockWidget")):
            dw = area.currentDockWidget()
            if dw and hasattr(dw, "widget") and dw.widget():
                notify_view_selected(dw.widget())

    def _on_focused_dock_widget_changed(self, old, new):
        if new and new.widget():
            notify_view_selected(new.widget())

    def _on_app_focus_changed(self, old, new):
        if new is not None:
            notify_view_selected(new, ensure_panel_visible=False)

    def closeEvent(self, event):
        if not self._confirm_discard_unsaved_live_session("close"):
            event.ignore()
            return
        timer = getattr(self, "_live_cockpit_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except RuntimeError:
                pass
        app = QApplication.instance()
        if app is not None:
            try:
                app.focusChanged.disconnect(self._on_app_focus_changed)
            except (TypeError, RuntimeError):
                pass
            try:
                app.removeEventFilter(self)
            except (TypeError, RuntimeError):
                pass
        super().closeEvent(event)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
            if isinstance(obj, QWidget):
                notify_view_selected(obj, ensure_panel_visible=(event.type() == QEvent.MouseButtonPress))
        return super().eventFilter(obj, event)

    def apply_default_layout(self, layout_name: str):
        """
        Applies a predefined multi-panel dock layout.
        Supported layouts:
        - 'Shared Channel Group Suite' / 'Shared Channel Group Suite (Synced)':
            MultiTrace on Left (bound to Shared Group A)
            SingleTraceView on Right Top (bound to Shared Group A)
            UnitView on Right Bottom (bound to Shared Group A)
            SharedChannelPanel docked at Bottom
        - 'Default Analysis Layout':
            MultiTrace on Left
            SingleTraceView on Right Top
            UnitView on Right Bottom
            SpikeGroupTable at Bottom
        - 'Dual Unit Compare':
            Unit 0 MultiTrace on Left
            Unit 1 MultiTrace on Right
        - 'Single Trace Inspector':
            SingleTraceView on Left
            UnitFootprintView on Right
            SpikeGroupTable at Bottom
        """
        self.clear_dock_area()
        layout_clean = layout_name.strip()

        if "Shared Channel Group Suite" in layout_clean:
            self.newWindow("MultiTrace", pos=QtAds.LeftDockWidgetArea, shared_set="Shared Group A")
            self.newWindow("SingleTraceView", pos=QtAds.RightDockWidgetArea, shared_set="Shared Group A")
            self.newWindow("UnitView", pos=QtAds.RightDockWidgetArea, shared_set="Shared Group A")
            self.open_or_show_shared_channel_panel()

        elif layout_clean in ("Default Analysis Layout", "Reset to Default Layout"):
            self.newWindow("MultiTrace", pos=QtAds.LeftDockWidgetArea)
            self.newWindow("SingleTraceView", pos=QtAds.RightDockWidgetArea)
            self.newWindow("UnitView", pos=QtAds.RightDockWidgetArea)
            self.newWindow("SpikeGroupTable", pos=QtAds.BottomDockWidgetArea)

        elif "Dual Unit Compare" in layout_clean:
            u0 = 0 if self.state and len(self.state.spike_groups) > 0 else None
            u1 = 1 if self.state and len(self.state.spike_groups) > 1 else u0
            self.newWindow("MultiTrace", pos=QtAds.LeftDockWidgetArea, target_unit=u0)
            self.newWindow("MultiTrace", pos=QtAds.RightDockWidgetArea, target_unit=u1)

        elif "Single Trace Inspector" in layout_clean:
            self.newWindow("SingleTraceView", pos=QtAds.LeftDockWidgetArea)
            self.newWindow("UnitFootprintView", pos=QtAds.RightDockWidgetArea)
            self.newWindow("SpikeGroupTable", pos=QtAds.BottomDockWidgetArea)

        elif "Live Search Layout" in layout_clean:
            if self.state is not None and hasattr(self.state, "set_offline_mode"):
                self.state.set_offline_mode(False)
            mt_key = "MultiTrace (PyQtGraph)" if _has_pg and "MultiTrace (PyQtGraph)" in self.window_options else "MultiTrace"
            st_key = "SingleTrace (PyQtGraph)" if _has_pg and "SingleTrace (PyQtGraph)" in self.window_options else "SingleTraceView"
            self.newWindow("OpenEphysLive", pos=QtAds.LeftDockWidgetArea)
            self.newWindow(mt_key, pos=QtAds.LeftDockWidgetArea)
            self.newWindow(st_key, pos=QtAds.RightDockWidgetArea)
            self.newWindow("SpikeGroupTable", pos=QtAds.BottomDockWidgetArea)
            if self.state is not None and hasattr(self.state, "set_auto_scan_live"):
                self.state.set_auto_scan_live(True)

        elif "Live Tracking Layout" in layout_clean:
            if self.state is not None and hasattr(self.state, "set_offline_mode"):
                self.state.set_offline_mode(False)
            mt_key = "MultiTrace (PyQtGraph)" if _has_pg and "MultiTrace (PyQtGraph)" in self.window_options else "MultiTrace"
            st_key = "SingleTrace (PyQtGraph)" if _has_pg and "SingleTrace (PyQtGraph)" in self.window_options else "SingleTraceView"
            uv_key = "UnitView (PyQtGraph)" if _has_pg and "UnitView (PyQtGraph)" in self.window_options else "UnitView"
            self.newWindow(mt_key, pos=QtAds.LeftDockWidgetArea, shared_set="Shared Group A")
            self.newWindow(st_key, pos=QtAds.RightDockWidgetArea, shared_set="Shared Group A")
            self.newWindow(uv_key, pos=QtAds.RightDockWidgetArea, shared_set="Shared Group A")
            self.open_or_show_active_unit_info()
            self.newWindow("SpikeGroupTable", pos=QtAds.BottomDockWidgetArea)

    def handle_version_check_result(self, result):
        if result is not None:
            version, release_notes = result
            dialog = ReleaseNotesDialog(version, release_notes)
            dialog.exec()

    def __init__(
        self,
        parent: PySide6.QtWidgets.QWidget = None,
        state: ViewerState = None,
        check_updates=False,
        **kwargs,
    ) -> None:
        super().__init__(parent)
        self.settings_file = QSettings(
            QSettings.Format.IniFormat, QSettings.Scope.UserScope, "spikespy"
        )
        self._protocol_phases: List[str] = self._load_protocol_phases()

        self.window_options = window_options
        self.cur_windows = []
        self.extra_settings_panels: List[ViewSettingsPanel] = []

        self.version_check_thread = VersionCheckThread()
        self.version_check_thread.worker.result.connect(
            self.handle_version_check_result
        )
        if check_updates:
            self.version_check_thread.start()

        from importlib.metadata import version as get_version

        version = get_version("spikespy")
        self.setWindowTitle(f"SpikeSpy - {version}")
        self.state = state or ViewerState(**kwargs)
        self._force_unsaved_prompt_in_tests = False
        self.loadFile.connect(self._dispatch_load_file)
        self._saveCompleted.connect(self._on_save_completed)
        self.state.onFileLoaded.connect(self.updateRecents)
        self.state.onLoadNewFile.connect(
            lambda self=self: self.setWindowTitle(
                f"SpikeSpy ({version}) - {Path(self.state.title).name}"
            )
        )
        self._open_ephys_live_dock = None
        QtAds.CDockManager.setAutoHideConfigFlags(QtAds.CDockManager.DefaultAutoHideConfig)
        QtAds.CDockManager.setAutoHideConfigFlag(
            QtAds.CDockManager.AutoHideButtonTogglesArea, True
        )
        QtAds.CDockManager.setAutoHideConfigFlag(
            QtAds.CDockManager.AutoHideHasCloseButton, False
        )
        self.dock_manager = QtAds.CDockManager(self)
        self.dock_manager.addPerspective("main")
        self.dock_manager.dockAreaCreated.connect(self._on_dock_area_created)
        if hasattr(self.dock_manager, "openedDockAreas"):
            for da in self.dock_manager.openedDockAreas():
                self._on_dock_area_created(da)

        # Permanent collapsible Left Sidebar (expanded by default)
        self._init_permanent_sidebar()
        self.dock_manager.focusedDockWidgetChanged.connect(self._on_focused_dock_widget_changed)

        if hasattr(self.state, "onHideViewTopBarsChanged"):
            self.state.onHideViewTopBarsChanged.connect(self._on_hide_top_bars_changed)
        if hasattr(self.state, "onOfflineModeChanged"):
            self.state.onOfflineModeChanged.connect(self._on_offline_mode_changed)

        saved_hide_top_bars = self.settings_file.value("hide_view_top_bars", False, type=bool)
        if self.state is not None and saved_hide_top_bars:
            self.state.set_hide_view_top_bars(True)

        saved_offline_mode = self.settings_file.value("offline_mode", False, type=bool)
        if (
            self.state is not None
            and saved_offline_mode
            and not bool(getattr(self.state, "is_streaming", False))
        ):
            self.state.set_offline_mode(True)

        app = QApplication.instance()
        if app is not None:
            app.focusChanged.connect(self._on_app_focus_changed)
            app.installEventFilter(self)

        self.mdi = QMdiArea()
        # self.setCentralWidget(self.mdi)

        # for k in [
        #     "MultiTrace",
        #     "UnitView",
        #     "SpikeGroupTable",
        #     "SingleTraceView",
        #     "TrackingView",
        # ]:
        #     self.newWindow(k)

        self.toolbar = self.addToolBar("Main")

        # 1. [+ Add Panel ▾] QToolButton with categorized popup menu
        self.btn_add_panel = QToolButton(self)
        self.btn_add_panel.setText("+ Add Panel ▾")
        self.btn_add_panel.setPopupMode(QToolButton.InstantPopup)
        add_panel_menu = QMenu(self.btn_add_panel)

        menu_traces = add_panel_menu.addMenu("Trace & Heatmap Views")
        if "MultiTrace (PyQtGraph)" in self.window_options:
            menu_traces.addAction("MultiTrace (PyQtGraph)", lambda: self.newWindow("MultiTrace (PyQtGraph)"))
        if "MultiTraceFixed (PyQtGraph)" in self.window_options:
            menu_traces.addAction("MultiTraceFixed (PyQtGraph)", lambda: self.newWindow("MultiTraceFixed (PyQtGraph)"))
        if "SingleTrace (PyQtGraph)" in self.window_options:
            menu_traces.addAction("SingleTrace (PyQtGraph)", lambda: self.newWindow("SingleTrace (PyQtGraph)"))
        menu_traces.addAction("TrackingView", lambda: self.newWindow("TrackingView"))
        menu_traces.addAction("OpenEphysLive", lambda: self.newWindow("OpenEphysLive"))

        menu_unit = add_panel_menu.addMenu("Unit Analysis")
        menu_unit.addAction("Active Unit Info & Tracking", lambda: self.open_or_show_active_unit_info())
        menu_unit.addAction("Spike Proposal Config", lambda: self.open_or_show_spike_proposal_config())
        if "UnitView (PyQtGraph)" in self.window_options:
            menu_unit.addAction("UnitView (PyQtGraph)", lambda: self.newWindow("UnitView (PyQtGraph)"))
        if "UnitFootprint (PyQtGraph)" in self.window_options:
            menu_unit.addAction("UnitFootprint (PyQtGraph)", lambda: self.newWindow("UnitFootprint (PyQtGraph)"))

        menu_channels = add_panel_menu.addMenu("Channel Groups")
        menu_channels.addAction("Channel Group Sub-Window", lambda: self.newWindow("ChannelGroupContainer"))
        menu_channels.addAction("Shared Channel Controller", lambda: self.open_or_show_shared_channel_panel())
        menu_channels.addAction("Channel Purposes & Preprocessing", lambda: self.open_or_show_channel_purpose_panel())

        menu_tables = add_panel_menu.addMenu("Tables & Controllers")
        menu_tables.addAction("Active Unit Info & Tracking", lambda: self.open_or_show_active_unit_info())
        menu_tables.addAction("Spike Proposal Config", lambda: self.open_or_show_spike_proposal_config())
        menu_tables.addAction("Channel Purposes & Preprocessing", lambda: self.open_or_show_channel_purpose_panel())
        menu_tables.addAction("View Settings Panel", lambda: self.open_or_show_view_settings_panel())
        menu_tables.addAction("Channels Settings Panel", lambda: self.open_or_show_channels_settings_panel())
        menu_tables.addAction("Axis Limits Panel", lambda: self.open_or_show_nav_settings_panel())
        menu_tables.addAction("Streaming Settings Panel", lambda: self.open_or_show_stream_settings_panel())
        menu_tables.addAction("Pinned Settings for Active View", lambda: self.new_settings_panel(pinned=True))
        menu_tables.addAction("SharedChannelPanel", lambda: self.open_or_show_shared_channel_panel())
        menu_tables.addAction("SpikeGroupTable", lambda: self.newWindow("SpikeGroupTable"))
        menu_tables.addAction("Events", lambda: self.newWindow("Events"))
        menu_tables.addAction("Data", lambda: self.newWindow("Data"))
        menu_tables.addAction("Recording Settings", lambda: self.open_or_show_neo_settings())

        add_panel_menu.addSeparator()
        menu_legacy = add_panel_menu.addMenu("Legacy")
        menu_legacy.addAction("MultiTrace (Matplotlib)", lambda: self.newWindow("MultiTrace"))
        menu_legacy.addAction("MultiTraceFixedView (Matplotlib)", lambda: self.newWindow("MultiTraceFixedView"))
        menu_legacy.addAction("SingleTraceView (Matplotlib)", lambda: self.newWindow("SingleTraceView"))
        menu_legacy.addAction("UnitView (Matplotlib)", lambda: self.newWindow("UnitView"))
        menu_legacy.addAction("UnitFootprintView (Matplotlib)", lambda: self.newWindow("UnitFootprintView"))

        self.btn_add_panel.setMenu(add_panel_menu)
        self.toolbar.addWidget(self.btn_add_panel)

        # 2. [ 🎛 Shared Channel Controller ] QAction
        self.act_shared_ctrl = QAction("🎛 Shared Channel Controller", self)
        self.act_shared_ctrl.setToolTip("Open or bring to focus the Shared Channel Controller panel")
        self.act_shared_ctrl.triggered.connect(self.open_or_show_shared_channel_panel)
        self.toolbar.addAction(self.act_shared_ctrl)

        self.act_unit_info = QAction("🎯 Active Unit Info", self)
        self.act_unit_info.setToolTip("Open or bring to focus the Active Unit Info & Tracking panel")
        self.act_unit_info.triggered.connect(self.open_or_show_active_unit_info)
        self.toolbar.addAction(self.act_unit_info)

        self.act_proposal_config = QAction("🔬 Proposal Config", self)
        self.act_proposal_config.setToolTip("Open or bring to focus the Spike Proposal & Candidate Search Configuration panel")
        self.act_proposal_config.triggered.connect(self.open_or_show_spike_proposal_config)
        self.toolbar.addAction(self.act_proposal_config)

        # 3. [ 📐 Layouts ▾ ] QToolButton with popup menu
        self.btn_layouts = QToolButton(self)
        self.btn_layouts.setText("📐 Layouts ▾")
        self.btn_layouts.setPopupMode(QToolButton.InstantPopup)
        self._layout_menu = QMenu(self.btn_layouts)
        self._layout_menu.aboutToShow.connect(self._rebuild_layouts_menu)
        self.btn_layouts.setMenu(self._layout_menu)
        self._rebuild_layouts_menu()
        self.toolbar.addWidget(self.btn_layouts)

        # 3b. Global Mouse Mode Bar (applies across all views)
        self.toolbar.addSeparator()

        self.btn_mouse_select = QPushButton("↖ Select", self)
        self.btn_mouse_select.setCheckable(True)
        self.btn_mouse_select.setChecked(True)
        self.btn_mouse_select.setToolTip(
            "Select / Annotate mode — click to select sweeps or mark spikes across all views"
        )

        self.btn_mouse_pan = QPushButton("✋ Pan", self)
        self.btn_mouse_pan.setCheckable(True)
        self.btn_mouse_pan.setToolTip(
            "Pan mode — left-drag to pan, right-drag / scroll wheel to zoom across all views"
        )

        self.btn_mouse_zoom = QPushButton("🔍 Zoom", self)
        self.btn_mouse_zoom.setCheckable(True)
        self.btn_mouse_zoom.setToolTip(
            "Zoom mode — left-drag rectangle to zoom across all views"
        )

        self.btn_mouse_reset = QPushButton("↺ Reset", self)
        self.btn_mouse_reset.setToolTip("Reset view range on the active view")

        self.mouse_mode_button_group = QButtonGroup(self)
        self.mouse_mode_button_group.setExclusive(True)
        self.mouse_mode_button_group.addButton(self.btn_mouse_select)
        self.mouse_mode_button_group.addButton(self.btn_mouse_pan)
        self.mouse_mode_button_group.addButton(self.btn_mouse_zoom)

        self.btn_mouse_select.clicked.connect(lambda _checked=False: self.set_mouse_mode(""))
        self.btn_mouse_pan.clicked.connect(lambda _checked=False: self.set_mouse_mode("pan"))
        self.btn_mouse_zoom.clicked.connect(lambda _checked=False: self.set_mouse_mode("zoom"))
        self.btn_mouse_reset.clicked.connect(lambda _checked=False: self.reset_active_view_range())

        self.toolbar.addWidget(self.btn_mouse_select)
        self.toolbar.addWidget(self.btn_mouse_pan)
        self.toolbar.addWidget(self.btn_mouse_zoom)
        self.toolbar.addWidget(self.btn_mouse_reset)

        if hasattr(self.state, "onNavModeChanged"):
            self.state.onNavModeChanged.connect(self._sync_mouse_mode_toolbar)
            self.state.onUnitCurationRequested.connect(
                lambda _idx: self.open_or_show_unit_curation()
            )
            self._sync_mouse_mode_toolbar(self.state.get_nav_mode())

        # 4. Mode Switcher & Live Cockpit Telemetry / Transport Bar
        self.toolbar.addSeparator()

        self.btn_offline_mode = QPushButton("📡 Live Mode", self)
        self.btn_offline_mode.setCheckable(True)
        self.btn_offline_mode.setChecked(bool(getattr(self.state, "offline_mode", False)))
        self.btn_offline_mode.setToolTip(
            "Switch between Offline Mode (hides live streaming UI) and Live Mode"
        )
        self.btn_offline_mode.clicked.connect(lambda checked=False: self.set_offline_mode(checked))
        self._act_offline_mode_btn = self.toolbar.addWidget(self.btn_offline_mode)

        self.btn_cockpit_stream = QPushButton("▶ Live", self)
        self.btn_cockpit_stream.setToolTip("Start or stop the Open Ephys live stream")
        self.btn_cockpit_stream.clicked.connect(lambda _checked=False: self._on_cockpit_stream_clicked())
        self._act_cockpit_stream = self.toolbar.addWidget(self.btn_cockpit_stream)

        self.btn_cockpit_oe_record = QPushButton("● Rec OE", self)
        self.btn_cockpit_oe_record.setToolTip("Toggle Open Ephys GUI recording (RECORD / IDLE)")
        self.btn_cockpit_oe_record.clicked.connect(lambda _checked=False: self._on_cockpit_oe_record_clicked())
        self._act_cockpit_oe_record = self.toolbar.addWidget(self.btn_cockpit_oe_record)

        self.lbl_live_status_pill = QLabel("○ Offline", self)
        self.lbl_live_status_pill.setToolTip("Live acquisition status and current sweep index")
        self._act_live_status_pill = self.toolbar.addWidget(self.lbl_live_status_pill)

        self.lbl_live_telemetry = QLabel("", self)
        self.lbl_live_telemetry.setToolTip("Live session elapsed time, stimulation frequency, stream health, and drop count")
        self.lbl_live_telemetry.setVisible(False)
        self._act_live_telemetry = self.toolbar.addWidget(self.lbl_live_telemetry)
        self._act_live_telemetry.setVisible(False)

        self.lbl_stim_watchdog = QLabel("", self)
        self.lbl_stim_watchdog.setToolTip("Live stimulus frequency / ISI watchdog")
        self.lbl_stim_watchdog.setVisible(False)
        self._act_stim_watchdog = self.toolbar.addWidget(self.lbl_stim_watchdog)
        self._act_stim_watchdog.setVisible(False)

        self.lbl_electrode_diag = QLabel("", self)
        self.lbl_electrode_diag.setToolTip("Live electrode noise floor, clipping, and 50/60 Hz hum diagnostics")
        self.lbl_electrode_diag.setVisible(False)
        self._act_electrode_diag = self.toolbar.addWidget(self.lbl_electrode_diag)
        self._act_electrode_diag.setVisible(False)

        self.btn_follow_live_pill = QPushButton("📡 Follow Live", self)
        self.btn_follow_live_pill.setCheckable(True)
        self.btn_follow_live_pill.setChecked(bool(getattr(self.state, "follow_live", True)))
        self.btn_follow_live_pill.setToolTip("Toggle automatic following of incoming live sweeps (Space / Ctrl+L)")
        self.btn_follow_live_pill.clicked.connect(lambda _checked=False: self._toggle_follow_live())
        self._act_follow_live_pill = self.toolbar.addWidget(self.btn_follow_live_pill)

        self._protocol_phase_actions: Dict[str, Dict[str, Any]] = (
            self._load_protocol_phase_actions()
        )
        self.btn_add_marker = QToolButton(self)
        self.btn_add_marker.setText("🏷 + Marker (M) ▾")
        self.btn_add_marker.setPopupMode(QToolButton.MenuButtonPopup)
        self.btn_add_marker.clicked.connect(self.prompt_add_protocol_marker)
        self._marker_menu = QMenu(self.btn_add_marker)
        self.btn_add_marker.setMenu(self._marker_menu)
        self._rebuild_protocol_marker_menu()
        self.toolbar.addWidget(self.btn_add_marker)

        # 5. Secondary Live UX Strip (hidden when all sub-bars are inactive)
        self.addToolBarBreak(Qt.TopToolBarArea)
        self.live_ux_toolbar = QToolBar("Live UX Strip", self)
        self.live_ux_toolbar.setObjectName("LiveUXToolbar")
        self.live_ux_toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, self.live_ux_toolbar)

        # 5a. Global Freeze-on-Inspect / Jump-to-Live Banner
        self.global_live_paused_bar = QFrame(self.live_ux_toolbar)
        self.global_live_paused_bar.setObjectName("global_live_paused_bar")
        self.global_live_paused_bar.setStyleSheet(
            "QFrame#global_live_paused_bar { background: #fef3c7; border: 1px solid #f59e0b; "
            "border-radius: 4px; padding: 1px 6px; }"
        )
        glp_layout = QHBoxLayout(self.global_live_paused_bar)
        glp_layout.setContentsMargins(4, 1, 4, 1)
        glp_layout.setSpacing(6)
        self.lbl_global_live_paused = QLabel(
            "⏸ Live paused", self.global_live_paused_bar
        )
        self.lbl_global_live_paused.setStyleSheet("color: #92400e; font-weight: bold;")
        self.btn_global_jump_live = QPushButton(
            "📡 Jump to Live", self.global_live_paused_bar
        )
        self.btn_global_jump_live.setToolTip("Resume following incoming live sweeps (Space / Ctrl+L)")
        self.btn_global_jump_live.clicked.connect(
            lambda _checked=False: self.state.set_follow_live(True)
            if self.state is not None
            else None
        )
        glp_layout.addWidget(self.lbl_global_live_paused)
        glp_layout.addWidget(self.btn_global_jump_live)
        self.global_live_paused_bar.setVisible(False)
        self._act_global_live_paused = self.live_ux_toolbar.addWidget(
            self.global_live_paused_bar
        )

        # 5b. Live Candidate Triage Strip
        self.candidate_triage_bar = QFrame(self.live_ux_toolbar)
        self.candidate_triage_bar.setObjectName("candidate_triage_bar")
        self.candidate_triage_bar.setStyleSheet(
            "QFrame#candidate_triage_bar { background: #eff6ff; border: 1px solid #93c5fd; "
            "border-radius: 4px; padding: 1px 6px; }"
        )
        ct_layout = QHBoxLayout(self.candidate_triage_bar)
        ct_layout.setContentsMargins(4, 1, 4, 1)
        ct_layout.setSpacing(4)
        self.lbl_triage_summary = QLabel("🔬 0 Pending", self.candidate_triage_bar)
        self.lbl_triage_summary.setStyleSheet("color: #1e3a8a; font-size: 11px;")
        self.btn_triage_prev = QPushButton("◀ [", self.candidate_triage_bar)
        self.btn_triage_prev.setToolTip("Previous pending candidate ([)")
        self.btn_triage_prev.clicked.connect(lambda _c=False: self.cycle_active_candidate(-1))
        self.btn_triage_next = QPushButton("] ▶", self.candidate_triage_bar)
        self.btn_triage_next.setToolTip("Next pending candidate (])")
        self.btn_triage_next.clicked.connect(lambda _c=False: self.cycle_active_candidate(1))
        self.btn_triage_accept = QPushButton("✓ Accept (A)", self.candidate_triage_bar)
        self.btn_triage_accept.setToolTip("Accept active candidate into a tracked unit (A)")
        self.btn_triage_accept.clicked.connect(lambda _c=False: self.accept_active_candidate())
        self.btn_triage_discard = QPushButton("✕ Discard (X)", self.candidate_triage_bar)
        self.btn_triage_discard.setToolTip("Discard active candidate (X)")
        self.btn_triage_discard.clicked.connect(lambda _c=False: self.discard_active_candidate())
        ct_layout.addWidget(self.lbl_triage_summary)
        ct_layout.addWidget(self.btn_triage_prev)
        ct_layout.addWidget(self.btn_triage_next)
        ct_layout.addWidget(self.btn_triage_accept)
        ct_layout.addWidget(self.btn_triage_discard)
        self.candidate_triage_bar.setVisible(False)
        self._act_candidate_triage = self.live_ux_toolbar.addWidget(
            self.candidate_triage_bar
        )

        # 5c. Per-Unit Live Health & Drift Strip
        self.unit_health_bar = QWidget(self.live_ux_toolbar)
        self._unit_health_layout = QHBoxLayout(self.unit_health_bar)
        self._unit_health_layout.setContentsMargins(4, 1, 4, 1)
        self._unit_health_layout.setSpacing(4)
        self._unit_health_buttons: List[QPushButton] = []
        self.unit_health_bar.setVisible(False)
        self._act_unit_health = self.live_ux_toolbar.addWidget(self.unit_health_bar)
        self.live_ux_toolbar.setVisible(False)

        # Candidate Triage Keyboard Shortcuts ([ / ] cycle, A accept, X discard)
        self.shortcut_candidate_prev = QShortcut(QKeySequence("["), self)
        self.shortcut_candidate_prev.setContext(Qt.ApplicationShortcut)
        self.shortcut_candidate_prev.activated.connect(
            lambda: self._handle_triage_shortcut(lambda: self.cycle_active_candidate(-1))
        )
        self.shortcut_candidate_next = QShortcut(QKeySequence("]"), self)
        self.shortcut_candidate_next.setContext(Qt.ApplicationShortcut)
        self.shortcut_candidate_next.activated.connect(
            lambda: self._handle_triage_shortcut(lambda: self.cycle_active_candidate(1))
        )
        self.shortcut_candidate_accept = QShortcut(QKeySequence("A"), self)
        self.shortcut_candidate_accept.setContext(Qt.ApplicationShortcut)
        self.shortcut_candidate_accept.activated.connect(
            lambda: self._handle_triage_shortcut(self.accept_active_candidate)
        )
        self.shortcut_candidate_discard = QShortcut(QKeySequence("X"), self)
        self.shortcut_candidate_discard.setContext(Qt.ApplicationShortcut)
        self.shortcut_candidate_discard.activated.connect(
            lambda: self._handle_triage_shortcut(self.discard_active_candidate)
        )

        self._live_checkpoint_tick_count = 0
        self._live_cockpit_timer = QTimer(self)
        self._live_cockpit_timer.setInterval(1000)
        self._live_cockpit_timer.timeout.connect(self._on_live_cockpit_tick)

        for sig_name in (
            "onStreamStateChanged",
            "onNewSweep",
            "onStimNoChange",
            "onFollowLiveChanged",
            "onLoadNewFile",
            "onLiveTelemetryChanged",
            "onCandidatesChanged",
            "onCandidateSelectionChanged",
            "onUnitListChanged",
            "onUnitChange",
        ):
            sig = getattr(self.state, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                sig.connect(self._update_live_cockpit_bar)
        self._update_live_cockpit_bar()

        # Menu bar
        self.menubar = self.menuBar()

        file_menu = self.menubar.addMenu("&File")
        file_menu.addAction(
            QAction("Open...", self, shortcut="Ctrl+O", triggered=lambda: self.open())
        )
        file_menu.addAction(
            QAction(
                "Open Folder...",
                self,
                shortcut="Ctrl+Shift+O",
                triggered=self.open_folder,
            )
        )
        file_menu.addAction(
            QAction(
                "Configure APTrack / Channel Purposes...",
                self,
                triggered=self.open_channel_purpose_dialog,
            )
        )
        self.recent_menu = file_menu.addMenu("Open Recent")
        file_menu.addAction(
            QAction(
                "Save as nixio",
                self,
                shortcut="Ctrl+S",
                triggered=lambda: self.save_as(),
            )
        )
        file_menu.addAction(
            QAction(
                "Export spikes as csv",
                self,
                shortcut="Ctrl+E",
                triggered=lambda: self.export_csv(),
            )
        )
        file_menu.addAction(
            QAction(
                "import spikes csv",
                self,
                shortcut="Ctrl+I",
                triggered=lambda: self.import_csv(),
            )
        )

        self.updateRecents(None, None)

        self.settings_file.endArray()

        edit_menu = self.menubar.addMenu("&Edit")
        edit_menu.addAction(
            QAction(
                "undo", self, shortcut="Ctrl+Z", triggered=lambda: self.state.undo()
            )
        )
        edit_menu.addAction(
            QAction("save perspective", self, triggered=self.savePerspectives)
        )
        edit_menu.addAction(
            QAction("load perspective", self, triggered=self.loadPerspectives)
        )

        channels_menu = self.menubar.addMenu("&Channels")
        channels_menu.addAction(
            QAction(
                "New Channel Group Sub-Window...",
                self,
                triggered=lambda: self.newWindow("ChannelGroupContainer"),
            )
        )
        channels_menu.addAction(
            QAction(
                "Shared Channel Controller...",
                self,
                triggered=self.open_or_show_shared_channel_panel,
            )
        )
        channels_menu.addAction(
            QAction(
                "Manage Channel Groups...",
                self,
                triggered=lambda: ChannelGroupDialog(parent=self, state=self.state).exec(),
            )
        )
        channels_menu.addAction(
            QAction(
                "Open Dual Unit View (Unit 0 & Unit 1)...",
                self,
                triggered=self.open_dual_unit_view,
            )
        )
        channels_menu.addSeparator()
        channels_menu.addAction(
            QAction(
                "Channel Purposes & Preprocessing...",
                self,
                triggered=self.open_or_show_channel_purpose_panel,
            )
        )
        channels_menu.addAction(
            QAction(
                "Re-run Preprocessing / Reload with Roles",
                self,
                triggered=lambda: (
                    self.state.reload_with_channel_roles()
                    if self.state is not None and hasattr(self.state, "reload_with_channel_roles")
                    else None
                ),
            )
        )

        view_menu = self.menubar.addMenu("&View")
        self.act_toggle_sidebar = QAction("Toggle Left Sidebar", self, shortcut="Ctrl+B")
        self.act_toggle_sidebar.setToolTip(
            "Collapse or expand the permanent left sidebar (auto-hide rail)"
        )
        self.act_toggle_sidebar.triggered.connect(lambda _checked=False: self.toggle_sidebar_collapsed())
        view_menu.addAction(self.act_toggle_sidebar)
        self.act_close_all_windows = QAction("Close All Windows", self)
        self.act_close_all_windows.setToolTip(
            "Close all workspace windows while keeping the permanent left sidebar"
        )
        self.act_close_all_windows.triggered.connect(lambda _checked=False: self.clear_dock_area())
        view_menu.addAction(self.act_close_all_windows)
        view_menu.addSeparator()
        self.act_offline_mode = QAction("Offline Mode", self, checkable=True)
        self.act_offline_mode.setChecked(bool(getattr(self.state, "offline_mode", False)))
        self.act_offline_mode.setToolTip(
            "Switch to Offline Mode to hide live streaming controls, paused/history banners, and other online-only UI."
        )
        self.act_offline_mode.triggered.connect(lambda checked: self.set_offline_mode(checked))
        view_menu.addAction(self.act_offline_mode)
        self.act_hide_top_bars = QAction("Remove View Top Bars", self, checkable=True)
        self.act_hide_top_bars.setChecked(getattr(self.state, "hide_view_top_bars", False))
        self.act_hide_top_bars.setToolTip(
            "Globally remove top bars from views so settings are controlled exclusively from the properties pane."
        )
        self.act_hide_top_bars.triggered.connect(lambda checked: self.state.set_hide_view_top_bars(checked))
        view_menu.addAction(self.act_hide_top_bars)
        view_menu.addAction(
            QAction("View Settings Panel...", self, triggered=lambda: self.open_or_show_view_settings_panel())
        )
        view_menu.addAction(
            QAction("Channels Settings...", self, triggered=lambda: self.open_or_show_channels_settings_panel())
        )
        view_menu.addAction(
            QAction("Axis Limits...", self, triggered=lambda: self.open_or_show_nav_settings_panel())
        )
        view_menu.addAction(
            QAction("Streaming Settings...", self, triggered=lambda: self.open_or_show_stream_settings_panel())
        )
        view_menu.addAction(
            QAction("Recording Settings...", self, triggered=self.open_or_show_neo_settings)
        )
        view_menu.addAction(
            QAction(
                "Pinned Settings for Active View",
                self,
                triggered=lambda: self.new_settings_panel(pinned=True),
            )
        )

        help_menu = self.menubar.addMenu("Help")

        def showInfo():
            info = InfoDialog()
            info.exec()

        help_menu.addAction(QAction("About", self, triggered=showInfo))
        help_menu.addAction(
            QAction(
                "Check for updates",
                self,
                triggered=lambda: self.version_check_thread.start(),
            )
        )

        # key shortcuts
        self.profiler = cProfile.Profile()
        self.is_profiling = False
        self.shortcut_profile = QShortcut(QKeySequence(Qt.Key_F1), self)

        def profile():
            if self.is_profiling:
                self.profiler.disable()
                self.is_profiling = False
                nom = QFileDialog.getSaveFileName(self, "Export profile")
                if nom is None:

                    return
                self.profiler.dump_stats(nom[0])
                self.profiler = cProfile.Profile()
                import subprocess

                subprocess.run(["snakeviz", nom[0]])

            else:
                self.is_profiling = True
                self.profiler.enable()

        self.shortcut_profile.activated.connect(lambda: profile())

        self.shortcut_next = QShortcut(
            QKeySequence(Qt.Key_Down), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_next.activated.connect(lambda: self._navigate_stim(1))

        self.shortcut_skip_next = QShortcut(
            QKeySequence(Qt.Key_PageDown), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_skip_next.activated.connect(lambda: self._navigate_stim(5))

        self.shortcut_prev = QShortcut(
            QKeySequence(Qt.Key_Up), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_prev.activated.connect(lambda: self._navigate_stim(-1))

        self.shortcut_skip_prev = QShortcut(
            QKeySequence(Qt.Key_PageUp), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_skip_prev.activated.connect(lambda: self._navigate_stim(-5))

        self.shortcut_del = QShortcut(
            QKeySequence(Qt.Key_Backspace), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_del.activated.connect(self._on_backspace_pressed)

        self.shortcut_copylast = QShortcut(
            QKeySequence(Qt.Key_Space), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_copylast.activated.connect(self._on_space_pressed)
        self.shortcut_follow_live = self.shortcut_copylast

        self.shortcut_copynext = QShortcut(
            QKeySequence(Qt.Modifier.SHIFT | Qt.Key.Key_Space),
            self,
            context=Qt.ApplicationShortcut,
        )
        self.shortcut_copynext.activated.connect(lambda: self._active_viewer_state().setUnit(-2))

        self.move_mode = "snap"

        def move(dist=1, mode=None):
            print(f"move {dist}")
            s = self._active_viewer_state()
            sg = s.spike_groups[s.cur_spike_group]
            sr = 10000.0
            if hasattr(s, "sampling_rate") and s.sampling_rate is not None:
                sr = float(s.sampling_rate.rescale(pq.Hz).magnitude) if hasattr(s.sampling_rate, "magnitude") else float(s.sampling_rate)
            elif s.analog_signal is not None and hasattr(s.analog_signal, "sampling_rate"):
                sr = float(s.analog_signal.sampling_rate.rescale(pq.Hz).magnitude) if hasattr(s.analog_signal.sampling_rate, "magnitude") else float(s.analog_signal.sampling_rate)

            cur_point = None
            if s.event_signal is not None and s.stimno < len(s.event_signal) and hasattr(sg, "get_latencies"):
                cur_ev = s.event_signal[s.stimno]
                lat = sg.get_latencies(np.array([cur_ev.magnitude]) * cur_ev.units)[0]
                if not np.isnan(lat):
                    cur_point = int(round(float((lat.rescale(pq.s) * sr).magnitude)))
            elif getattr(sg, "idx_arr", None) is not None and s.stimno < len(sg.idx_arr):
                item = sg.idx_arr[s.stimno]
                if item is not None:
                    cur_point = item[0]

            if cur_point is None:
                return

            if mode is None:
                mode = self.move_mode
            if mode == "snap":
                pts = s.get_peaks()[s.stimno]
                i = pts.searchsorted(cur_point)

                if dist > 0 and pts[i] != cur_point:
                    dist -= 1

                dist = pts[i + dist] - cur_point

            s.setUnit(cur_point + dist)  # TODO: make method

        self.shortcut_left = QShortcut(
            QKeySequence(Qt.Key_Left), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_left.activated.connect(lambda: move(-1))

        self.shortcut_right = QShortcut(
            QKeySequence(Qt.Key_Right), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_right.activated.connect(lambda: move(1))

        self.shortcut_numbers = [
            QShortcut(QKeySequence(Qt.Key_1), self, context=Qt.ApplicationShortcut),
            QShortcut(QKeySequence(Qt.Key_2), self, context=Qt.ApplicationShortcut),
            QShortcut(QKeySequence(Qt.Key_3), self, context=Qt.ApplicationShortcut),
            QShortcut(QKeySequence(Qt.Key_4), self, context=Qt.ApplicationShortcut),
            QShortcut(QKeySequence(Qt.Key_5), self, context=Qt.ApplicationShortcut),
            QShortcut(QKeySequence(Qt.Key_6), self, context=Qt.ApplicationShortcut),
            QShortcut(QKeySequence(Qt.Key_7), self, context=Qt.ApplicationShortcut),
            QShortcut(QKeySequence(Qt.Key_8), self, context=Qt.ApplicationShortcut),
            QShortcut(QKeySequence(Qt.Key_9), self, context=Qt.ApplicationShortcut),
        ]
        for i, x in enumerate(self.shortcut_numbers):
            x.activated.connect(lambda i=i: self.state.setUnitGroup(i))

        def add_select_new_unit():
            self.state.addUnitGroup()
            x = len(self.state.spike_groups)
            self.state.setUnitGroup(x - 1)

        self.shortcut_new_unit = QShortcut(
            QKeySequence(Qt.CTRL | Qt.Key_N), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_new_unit.activated.connect(add_select_new_unit)

        def toggle_snap():
            self.move_mode = None if self.move_mode == "snap" else "snap"

        self.shortcut_snap = QShortcut(
            QKeySequence(Qt.Key_S), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_snap.activated.connect(toggle_snap)

        def copy_previous():
            s = self._active_viewer_state()
            sg = s.spike_groups[s.cur_spike_group]
            sr = 10000.0
            if hasattr(s, "sampling_rate") and s.sampling_rate is not None:
                sr = float(s.sampling_rate.rescale(pq.Hz).magnitude) if hasattr(s.sampling_rate, "magnitude") else float(s.sampling_rate)
            elif s.analog_signal is not None and hasattr(s.analog_signal, "sampling_rate"):
                sr = float(s.analog_signal.sampling_rate.rescale(pq.Hz).magnitude) if hasattr(s.analog_signal.sampling_rate, "magnitude") else float(s.analog_signal.sampling_rate)

            new_x = None
            if s.event_signal is not None and s.stimno > 0 and hasattr(sg, "get_latencies"):
                search_evts = s.event_signal[0 : s.stimno]
                lats = sg.get_latencies(search_evts)
                for k in range(len(lats) - 1, -1, -1):
                    if not np.isnan(lats[k]):
                        new_x = int(round(float((lats[k].rescale(pq.s) * sr).magnitude)))
                        break
            elif getattr(sg, "idx_arr", None) is not None:
                try:
                    new_x = next(
                        sg.idx_arr[x][0]
                        for x in range(s.stimno - 1, -1, -1)
                        if sg.idx_arr[x] is not None
                    )
                except StopIteration:
                    pass

            if new_x is not None:
                # localise to nearest peak
                cur_erp = s.get_erp()[s.stimno]
                start_w = max(0, new_x - 300)
                end_w = min(len(cur_erp), new_x + 300)
                if end_w > start_w:
                    offset = np.argmax(cur_erp[start_w:end_w]) - (new_x - start_w)
                    s.setUnit(new_x + offset)

        self.shortcut_copy_previous = QShortcut(
            QKeySequence(Qt.Key_C), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_copy_previous.activated.connect(copy_previous)

        self.shortcut_toggle_live_events = QShortcut(
            QKeySequence("Ctrl+L"), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_toggle_live_events.activated.connect(self._toggle_follow_live)

        self.shortcut_marker = QShortcut(
            QKeySequence(Qt.Key_M), self, context=Qt.ApplicationShortcut
        )
        self.shortcut_marker.activated.connect(self.prompt_add_protocol_marker)

        self.shortcut_protocol_markers = []
        self._rebuild_protocol_marker_shortcuts()

    def _load_protocol_phases(self) -> List[str]:
        """Load user-configured protocol phases from QSettings, falling back to defaults."""
        raw = None
        if hasattr(self, "settings_file") and self.settings_file is not None:
            raw = self.settings_file.value("protocol_phases", None)
        parsed: List[str] = []
        if isinstance(raw, str) and raw.strip():
            try:
                data = json.loads(raw)
                if isinstance(data, list):
                    parsed = [str(x).strip() for x in data if str(x).strip()]
            except Exception:
                parsed = []
        elif isinstance(raw, (list, tuple)):
            parsed = [str(x).strip() for x in raw if str(x).strip()]
        if not parsed:
            return list(self._PROTOCOL_MARKER_PRESETS)
        # Deduplicate while preserving order
        seen = set()
        result: List[str] = []
        for label in parsed:
            if label not in seen:
                seen.add(label)
                result.append(label)
        return result or list(self._PROTOCOL_MARKER_PRESETS)

    def _save_protocol_phases(self) -> None:
        if hasattr(self, "settings_file") and self.settings_file is not None:
            self.settings_file.setValue(
                "protocol_phases", json.dumps(list(self._protocol_phases))
            )
            self.settings_file.sync()

    def get_protocol_phases(self) -> List[str]:
        """Return the currently configured protocol phase labels."""
        phases = getattr(self, "_protocol_phases", None)
        if not phases:
            return list(self._PROTOCOL_MARKER_PRESETS)
        return list(phases)

    def set_protocol_phases(
        self, phases: List[str], persist: bool = True
    ) -> List[str]:
        """Update configured protocol phases, rebuild menu & shortcuts, and optionally persist."""
        cleaned: List[str] = []
        seen = set()
        for label in phases or []:
            text = str(label).strip()
            if text and text not in seen:
                seen.add(text)
                cleaned.append(text)
        if not cleaned:
            cleaned = list(self._PROTOCOL_MARKER_PRESETS)
        self._protocol_phases = cleaned
        if persist:
            self._save_protocol_phases()
        self._rebuild_protocol_marker_menu()
        self._rebuild_protocol_marker_shortcuts()
        return list(self._protocol_phases)

    def _rebuild_protocol_marker_menu(self) -> None:
        menu = getattr(self, "_marker_menu", None)
        if menu is None:
            return
        menu.clear()
        phases = self.get_protocol_phases()
        for idx, preset_label in enumerate(phases, start=1):
            act = menu.addAction(
                preset_label,
                lambda _checked=False, lbl=preset_label: self.add_quick_protocol_marker(lbl),
            )
            if idx <= 9:
                act.setToolTip(f"Quick shortcut: Ctrl+{idx}")
        menu.addSeparator()
        menu.addAction("Custom Marker (M)...", self.prompt_add_protocol_marker)
        menu.addAction("⚙ Configure Phases...", self.open_protocol_phases_dialog)
        menu.addSeparator()
        self.marker_jump_menu = menu.addMenu("Jump to Marker")
        self.marker_jump_menu.aboutToShow.connect(self._populate_marker_jump_menu)
        if hasattr(self, "btn_add_marker"):
            n_hotkeys = min(len(phases), 9)
            hotkey_hint = f" / Ctrl+1..{n_hotkeys}" if n_hotkeys > 0 else ""
            self.btn_add_marker.setToolTip(
                f"Add a protocol marker at the current stimulus sweep (M{hotkey_hint})"
            )

    def _rebuild_protocol_marker_shortcuts(self) -> None:
        for sc in getattr(self, "shortcut_protocol_markers", []) or []:
            try:
                sc.setEnabled(False)
                sc.setParent(None)
                sc.deleteLater()
            except RuntimeError:
                pass
        self.shortcut_protocol_markers = []
        for idx, preset_label in enumerate(self.get_protocol_phases()[:9], start=1):
            sc = QShortcut(
                QKeySequence(f"Ctrl+{idx}"), self, context=Qt.ApplicationShortcut
            )
            sc.activated.connect(
                lambda lbl=preset_label: self.add_quick_protocol_marker(lbl)
            )
            self.shortcut_protocol_markers.append(sc)

    def _load_protocol_phase_actions(self) -> Dict[str, Dict[str, Any]]:
        raw = None
        if hasattr(self, "settings_file") and self.settings_file is not None:
            raw = self.settings_file.value("protocol_phase_actions", None)
        if isinstance(raw, str) and raw.strip():
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return {
                        str(k): dict(v)
                        for k, v in data.items()
                        if isinstance(v, dict)
                    }
            except Exception:
                return {}
        elif isinstance(raw, dict):
            return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
        return {}

    def _save_protocol_phase_actions(self) -> None:
        if hasattr(self, "settings_file") and self.settings_file is not None:
            self.settings_file.setValue(
                "protocol_phase_actions",
                json.dumps(dict(getattr(self, "_protocol_phase_actions", {}) or {})),
            )
            self.settings_file.sync()

    def get_protocol_phase_actions(self) -> Dict[str, Dict[str, Any]]:
        return {
            str(k): dict(v)
            for k, v in (getattr(self, "_protocol_phase_actions", None) or {}).items()
            if isinstance(v, dict)
        }

    def set_protocol_phase_actions(
        self, actions: Dict[str, Dict[str, Any]], persist: bool = True
    ) -> Dict[str, Dict[str, Any]]:
        cleaned: Dict[str, Dict[str, Any]] = {}
        for phase, cfg in (actions or {}).items():
            key = str(phase).strip()
            if not key or not isinstance(cfg, dict):
                continue
            entry = {
                "layout": str(cfg.get("layout", "") or "").strip(),
                "auto_scan": str(cfg.get("auto_scan", "") or "").strip().lower(),
                "checkpoint": bool(cfg.get("checkpoint", False)),
            }
            if entry["auto_scan"] not in ("on", "off"):
                entry["auto_scan"] = ""
            if entry["layout"] or entry["auto_scan"] or entry["checkpoint"]:
                cleaned[key] = entry
        self._protocol_phase_actions = cleaned
        if persist:
            self._save_protocol_phase_actions()
        return self.get_protocol_phase_actions()

    def _execute_protocol_phase_actions(self, label: str) -> List[str]:
        """Run any configured automation actions for the triggered protocol phase."""
        cfg = (getattr(self, "_protocol_phase_actions", None) or {}).get(
            str(label).strip()
        )
        if not isinstance(cfg, dict):
            return []
        executed: List[str] = []
        layout_name = str(cfg.get("layout", "") or "").strip()
        if layout_name and hasattr(self, "load_perspective"):
            try:
                if self.load_perspective(layout_name):
                    executed.append(f"layout={layout_name}")
            except Exception as exc:
                logging.warning("Phase layout switch failed (%s): %s", layout_name, exc)

        auto_scan = str(cfg.get("auto_scan", "") or "").strip().lower()
        if auto_scan in ("on", "off") and self.state is not None and hasattr(self.state, "set_auto_scan_live"):
            enabled = auto_scan == "on"
            try:
                self.state.set_auto_scan_live(enabled)
                executed.append(f"auto-scan={'on' if enabled else 'off'}")
            except Exception as exc:
                logging.warning("Phase auto-scan toggle failed: %s", exc)

        if bool(cfg.get("checkpoint", False)) and self.state is not None and hasattr(self.state, "save_live_checkpoint"):
            try:
                self.state.save_live_checkpoint()
                executed.append("checkpoint")
            except Exception as exc:
                logging.warning("Phase checkpoint save failed: %s", exc)
        return executed

    def open_protocol_phases_dialog(self) -> bool:
        """Open the Configure Protocol Phases dialog and apply changes if accepted."""
        dialog = ProtocolPhasesDialog(
            phases=self.get_protocol_phases(),
            defaults=list(self._PROTOCOL_MARKER_PRESETS),
            parent=self,
            phase_actions=self.get_protocol_phase_actions(),
            available_layouts=self.get_saved_perspectives()
            if hasattr(self, "get_saved_perspectives")
            else [],
        )
        if dialog.exec() == QDialog.Accepted:
            self.set_protocol_phases(dialog.get_phases(), persist=True)
            self.set_protocol_phase_actions(dialog.get_phase_actions(), persist=True)
            sb = self.statusBar()
            if sb is not None:
                sb.showMessage(
                    f"Updated {len(self._protocol_phases)} protocol phase(s)", 2500
                )
            return True
        return False

    def _is_text_input_focused(self) -> bool:
        w = QApplication.focusWidget()
        return isinstance(
            w,
            (QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox),
        )

    def _handle_triage_shortcut(self, fn) -> None:
        if self._is_text_input_focused():
            return
        fn()

    def cycle_active_candidate(self, delta: int = 1) -> Optional[int]:
        """Cycle the active candidate proposal forward/backward."""
        if self.state is None or not hasattr(self.state, "get_visible_candidates"):
            return None
        visible = list(self.state.get_visible_candidates())
        if not visible:
            return None
        ids = [int(c.candidate_id) for c in visible]
        cur = getattr(self.state, "active_candidate_id", None)
        if cur is None or int(cur) not in ids:
            target = ids[0] if delta >= 0 else ids[-1]
        else:
            idx = (ids.index(int(cur)) + int(delta)) % len(ids)
            target = ids[idx]
        self.state.set_active_candidate(target)
        return target

    def accept_active_candidate(self) -> int:
        """Accept the currently active candidate proposal."""
        if self.state is None:
            return -1
        cid = getattr(self.state, "active_candidate_id", None)
        if cid is None:
            return -1
        return int(self.state.accept_candidate(int(cid)))

    def discard_active_candidate(self) -> bool:
        """Discard the currently active candidate and auto-advance to the next."""
        if self.state is None:
            return False
        cid = getattr(self.state, "active_candidate_id", None)
        if cid is None:
            return False
        visible_before = [int(c.candidate_id) for c in self.state.get_visible_candidates()]
        prev_idx = visible_before.index(int(cid)) if int(cid) in visible_before else 0
        ok = bool(self.state.discard_candidate(int(cid)))
        if ok:
            remaining = [int(c.candidate_id) for c in self.state.get_visible_candidates()]
            if remaining:
                self.state.set_active_candidate(
                    remaining[min(prev_idx, len(remaining) - 1)]
                )
        return ok

    def _active_viewer_state(self):
        """State backing the focused view (a container's local overlay if any)."""
        panel = getattr(self, "settings_panel", None)
        view = getattr(panel, "active_view", None) if panel is not None else None
        if view is not None:
            state = getattr(view, "view_state", None) or getattr(view, "state", None)
            if state is not None:
                return state
        return self.state

    def set_mouse_mode(self, mode: str):
        """Set the global mouse interaction mode ('', 'pan', 'zoom') across all views."""
        if self.state is not None and hasattr(self.state, "set_nav_mode"):
            self.state.set_nav_mode(mode, force=True)
            self._sync_mouse_mode_toolbar(self.state.get_nav_mode())
        else:
            self._sync_mouse_mode_toolbar(mode)

    def _sync_mouse_mode_toolbar(self, mode: str):
        """Synchronize the top app bar mouse mode buttons with the current global mode."""
        normalized = (
            self.state.normalize_nav_mode(mode)
            if self.state is not None and hasattr(self.state, "normalize_nav_mode")
            else (mode or "").lower().strip()
        )
        mapping = (
            (getattr(self, "btn_mouse_select", None), normalized == ""),
            (getattr(self, "btn_mouse_pan", None), normalized == "pan"),
            (getattr(self, "btn_mouse_zoom", None), normalized == "zoom"),
        )
        for btn, checked in mapping:
            if btn is not None:
                btn.blockSignals(True)
                btn.setChecked(checked)
                btn.blockSignals(False)

    def reset_active_view_range(self):
        """Reset zoom/view range on the currently active view."""
        panel = getattr(self, "settings_panel", None)
        view = getattr(panel, "active_view", None) if panel is not None else None
        if view is None and hasattr(self, "mdi"):
            sub = self.mdi.activeSubWindow()
            if sub is not None:
                view = sub.widget()
        if view is None:
            return
        if hasattr(view, "reset_view") and callable(getattr(view, "reset_view")):
            view.reset_view()
        elif hasattr(view, "matplotlib_toolbar") and hasattr(
            view.matplotlib_toolbar, "home"
        ):
            view.matplotlib_toolbar.home()
        elif hasattr(view, "toolbar") and hasattr(view.toolbar, "home"):
            view.toolbar.home()

    def _navigate_stim(self, delta: int):
        state = self._active_viewer_state()
        if state is not None:
            state.setStimNo(state.stimno + delta)

    def _toggle_follow_live(self):
        state = self._active_viewer_state()
        if state is not None:
            if bool(getattr(state, "offline_mode", False)):
                return False
            state.set_follow_live(not bool(getattr(state, "follow_live", True)))
            self._update_live_cockpit_bar()
            return True
        return False

    def _on_space_pressed(self):
        state = self._active_viewer_state()
        if state is None:
            return
        is_offline = bool(getattr(state, "offline_mode", False))
        is_live = (not is_offline) and (
            bool(getattr(state, "is_streaming", False))
            or (hasattr(state, "has_live_session") and bool(state.has_live_session()))
        )
        if is_live:
            self._toggle_follow_live()
        else:
            state.setUnit(-1)

    def _on_backspace_pressed(self):
        s = self._active_viewer_state()
        if s is None:
            return
        if (
            not bool(getattr(s, "offline_mode", False))
            and getattr(s, "is_streaming", False)
            and getattr(s, "follow_live", True)
        ):
            sb = self.statusBar()
            if sb is not None:
                sb.showMessage("Pause Follow Live (Space) to delete spikes", 3000)
            return
        s.setUnit(None)

    def add_quick_protocol_marker(self, label: str, category: str = "protocol"):
        if self.state is not None and hasattr(self.state, "add_protocol_marker"):
            marker = self.state.add_protocol_marker(
                label, stimno=self.state.stimno, category=category
            )
            executed = self._execute_protocol_phase_actions(label)
            if marker is not None:
                stimno = int(marker.get("stimno", getattr(self.state, "stimno", 0) or 0))
                sb = self.statusBar()
                if sb is not None:
                    extra = f" [{', '.join(executed)}]" if executed else ""
                    sb.showMessage(
                        f"Marker added at Sweep #{stimno}: {label}{extra}", 3000
                    )
            return marker
        return None

    def prompt_add_protocol_marker(self):
        presets = self.get_protocol_phases()
        app = QApplication.instance()
        if app is not None and app.platformName() == "offscreen":
            return self.add_quick_protocol_marker("Marker")
        text, ok = QInputDialog.getItem(
            self,
            "Add Protocol Marker",
            f"Marker at Sweep #{int(getattr(self.state, 'stimno', 0) or 0)}:",
            presets,
            0,
            True,
        )
        if ok and text and text.strip():
            return self.add_quick_protocol_marker(text.strip())
        return None

    def _populate_marker_jump_menu(self):
        menu = getattr(self, "marker_jump_menu", None)
        if menu is None:
            return
        menu.clear()
        markers = (
            self.state.get_protocol_markers()
            if self.state is not None and hasattr(self.state, "get_protocol_markers")
            else []
        )
        if not markers:
            act = menu.addAction("(No markers)")
            act.setEnabled(False)
            return
        for m in markers:
            stimno = int(m.get("stimno", 0) or 0)
            label = str(m.get("label", "Marker"))
            menu.addAction(
                f"Sweep #{stimno}: {label}",
                lambda _checked=False, sw=stimno: (
                    self.state.setStimNo(sw, user_set=True)
                    if self.state is not None
                    else None
                ),
            )

    def _get_or_open_live_view(self):
        dock = getattr(self, "_open_ephys_live_dock", None)
        if dock is not None:
            try:
                w = dock.widget()
                if isinstance(w, OpenEphysLiveView):
                    return w
            except RuntimeError:
                self._open_ephys_live_dock = None
        if hasattr(self, "dock_manager") and self.dock_manager is not None:
            for dw in self.dock_manager.dockWidgets():
                try:
                    w = dw.widget()
                    if isinstance(w, OpenEphysLiveView):
                        return w
                except RuntimeError:
                    pass
        return self.newWindow("OpenEphysLive", pos=QtAds.LeftDockWidgetArea)

    def _on_cockpit_stream_clicked(self):
        live_view = self._get_or_open_live_view()
        if live_view is not None and hasattr(live_view, "toggle_stream"):
            live_view.toggle_stream()
        self._update_live_cockpit_bar()

    def _on_cockpit_oe_record_clicked(self):
        live_view = self._get_or_open_live_view()
        if live_view is None:
            return
        if hasattr(live_view, "toggle_oe_recording") and callable(
            live_view.toggle_oe_recording
        ):
            live_view.toggle_oe_recording()
        else:
            ctrl = getattr(live_view, "controller", None)
            if ctrl is not None:
                if hasattr(ctrl, "set_status_async"):
                    ctrl.set_status_async("RECORD")
                elif hasattr(ctrl, "set_status"):
                    ctrl.set_status("RECORD")

    def _on_live_cockpit_tick(self):
        state = self.state
        if state is None or not bool(getattr(state, "is_streaming", False)):
            timer = getattr(self, "_live_cockpit_timer", None)
            if timer is not None and timer.isActive():
                timer.stop()
            self._live_checkpoint_tick_count = 0
            return
        self._live_checkpoint_tick_count = (
            getattr(self, "_live_checkpoint_tick_count", 0) + 1
        )
        self._update_live_cockpit_bar()
        if self._live_checkpoint_tick_count >= 30:
            self._live_checkpoint_tick_count = 0
            if hasattr(state, "save_live_checkpoint"):
                try:
                    state.save_live_checkpoint()
                except Exception as exc:
                    logging.warning(f"Periodic live checkpoint failed: {exc}")

    def _confirm_discard_unsaved_live_session(self, action_label: str = "close") -> bool:
        state = getattr(self, "state", None)
        if (
            state is None
            or not hasattr(state, "has_unsaved_live_data")
            or not state.has_unsaved_live_data()
        ):
            return True
        app = QApplication.instance()
        if (
            app is not None
            and app.platformName() == "offscreen"
            and not getattr(self, "_force_unsaved_prompt_in_tests", False)
        ):
            return True
        reply = QMessageBox.warning(
            self,
            "Unsaved Live Session",
            f"You have unsaved live recording data.\n\n"
            f"Do you want to save before you {action_label}?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if reply == QMessageBox.Cancel:
            return False
        if reply == QMessageBox.Save:
            return bool(self.save_as(blocking=True))
        if reply == QMessageBox.Discard:
            return True
        return False

    @Slot(str, bool, str)
    def _on_save_completed(self, fname: str, ok: bool, err: str):
        name = Path(fname).name if fname else "session"
        sb = self.statusBar()
        if ok:
            if self.state is not None and hasattr(self.state, "mark_session_saved"):
                self.state.mark_session_saved()
            if sb is not None:
                sb.showMessage(f"Saved {name}", 4000)
        else:
            logging.error(f"Failed to save session to {fname}: {err}")
            if sb is not None:
                sb.showMessage(f"Save failed ({name}): {err}", 6000)

    @Slot()
    @Slot(bool)
    @Slot(int)
    @Slot(dict)
    def _update_live_cockpit_bar(self, *args):
        if not hasattr(self, "lbl_live_status_pill") or not hasattr(self, "btn_follow_live_pill"):
            return
        state = self.state
        offline_mode = bool(getattr(state, "offline_mode", False)) if state is not None else False
        is_streaming = bool(getattr(state, "is_streaming", False)) if state is not None else False
        follow_live = bool(getattr(state, "follow_live", True)) if state is not None else True
        ev_sig = getattr(state, "event_signal", None) if state is not None else None
        n_sweeps = len(ev_sig) if ev_sig is not None else 0
        stimno = int(getattr(state, "stimno", 0) or 0) if state is not None else 0

        if hasattr(self, "btn_offline_mode"):
            self.btn_offline_mode.blockSignals(True)
            self.btn_offline_mode.setChecked(offline_mode)
            if offline_mode:
                self.btn_offline_mode.setText("📁 Offline Mode")
                self.btn_offline_mode.setToolTip(
                    "Offline Mode active (live streaming controls hidden). Click to switch to Live Mode."
                )
                self.btn_offline_mode.setStyleSheet(
                    "background: #e2e8f0; color: #1e293b; border: 1px solid #94a3b8; "
                    "border-radius: 6px; padding: 2px 8px; font-weight: bold;"
                )
            else:
                self.btn_offline_mode.setText("📡 Live Mode")
                self.btn_offline_mode.setToolTip(
                    "Live Mode active. Click to switch to Offline Mode and hide live streaming UI."
                )
                self.btn_offline_mode.setStyleSheet(
                    "background: #f0fdf4; color: #166534; border: 1px solid #86efac; "
                    "border-radius: 6px; padding: 2px 8px; font-weight: bold;"
                )
            self.btn_offline_mode.blockSignals(False)

        if offline_mode:
            for attr_name in (
                "_act_cockpit_stream",
                "_act_cockpit_oe_record",
                "_act_live_status_pill",
                "_act_live_telemetry",
                "_act_stim_watchdog",
                "_act_electrode_diag",
                "_act_follow_live_pill",
                "btn_cockpit_stream",
                "btn_cockpit_oe_record",
                "lbl_live_status_pill",
                "lbl_live_telemetry",
                "lbl_stim_watchdog",
                "lbl_electrode_diag",
                "btn_follow_live_pill",
            ):
                obj = getattr(self, attr_name, None)
                if obj is not None:
                    obj.setVisible(False)
            timer = getattr(self, "_live_cockpit_timer", None)
            if timer is not None and timer.isActive():
                timer.stop()
            self._live_checkpoint_tick_count = 0
            self._update_live_ux_strip()
            return

        for attr_name in (
            "_act_cockpit_stream",
            "_act_cockpit_oe_record",
            "_act_live_status_pill",
            "_act_follow_live_pill",
            "btn_cockpit_stream",
            "btn_cockpit_oe_record",
            "lbl_live_status_pill",
            "btn_follow_live_pill",
        ):
            obj = getattr(self, attr_name, None)
            if obj is not None:
                obj.setVisible(True)

        if not is_streaming and n_sweeps == 0:
            self.lbl_live_status_pill.setText("○ Offline | Sweep #0")
            self.lbl_live_status_pill.setStyleSheet(
                "background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; "
                "border-radius: 10px; padding: 2px 8px; font-weight: bold;"
            )
        elif not follow_live:
            total_idx = max(0, n_sweeps - 1)
            backlog = (
                int(state.get_sweeps_since_pause())
                if state is not None and hasattr(state, "get_sweeps_since_pause")
                else 0
            )
            backlog_suffix = f" (+{backlog} new)" if backlog > 0 else ""
            self.lbl_live_status_pill.setText(
                f"⏸ PAUSED (#{stimno} / #{total_idx}){backlog_suffix}"
            )
            self.lbl_live_status_pill.setStyleSheet(
                "background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; "
                "border-radius: 10px; padding: 2px 8px; font-weight: bold;"
            )
        elif is_streaming:
            self.lbl_live_status_pill.setText(f"● LIVE | Sweep #{stimno}")
            self.lbl_live_status_pill.setStyleSheet(
                "background: #dcfce7; color: #166534; border: 1px solid #86efac; "
                "border-radius: 10px; padding: 2px 8px; font-weight: bold;"
            )
        else:
            total_idx = max(0, n_sweeps - 1)
            self.lbl_live_status_pill.setText(f"○ Offline | Sweep #{stimno} / #{total_idx}")
            self.lbl_live_status_pill.setStyleSheet(
                "background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; "
                "border-radius: 10px; padding: 2px 8px; font-weight: bold;"
            )

        if hasattr(self, "btn_cockpit_stream"):
            if is_streaming:
                self.btn_cockpit_stream.setText("■ Stop")
                self.btn_cockpit_stream.setStyleSheet(
                    "background: #fee2e2; color: #991b1b; border: 1px solid #f87171; "
                    "border-radius: 6px; padding: 2px 8px; font-weight: bold;"
                )
            else:
                self.btn_cockpit_stream.setText("▶ Live")
                self.btn_cockpit_stream.setStyleSheet(
                    "background: #f0fdf4; color: #166534; border: 1px solid #86efac; "
                    "border-radius: 6px; padding: 2px 8px; font-weight: bold;"
                )

        if hasattr(self, "lbl_live_telemetry"):
            telemetry = (
                getattr(state, "live_telemetry", None) if state is not None else None
            ) or {}
            if is_streaming or bool(telemetry):
                elapsed_s = (
                    float(state.get_live_elapsed_s())
                    if state is not None and hasattr(state, "get_live_elapsed_s")
                    else 0.0
                )
                if elapsed_s <= 0.0 and telemetry.get("elapsed_s"):
                    elapsed_s = float(telemetry.get("elapsed_s") or 0.0)
                total_sec = max(0, int(elapsed_s))
                mm, ss = divmod(total_sec, 60)
                parts = [f"{mm:02d}:{ss:02d}"]

                freq = float(telemetry.get("last_stim_freq_hz", 0.0) or 0.0)
                if freq > 0.0:
                    parts.append(f"{freq:.1f} Hz")

                raw_health = str(telemetry.get("stream_health", "") or "")
                health_map = {
                    "no_data": "No Data",
                    "data_no_triggers": "Waiting for Triggers",
                    "receiving_sweeps": "OK",
                }
                if raw_health in health_map:
                    health_text = health_map[raw_health]
                elif raw_health:
                    health_text = raw_health
                else:
                    health_text = "OK" if n_sweeps > 0 else "No Data"
                parts.append(health_text)

                dropped = int(telemetry.get("dropped_sweeps", 0) or 0)
                if dropped > 0:
                    parts.append(f"⚠ Drop: {dropped}")

                self.lbl_live_telemetry.setText(" | ".join(parts))
                if dropped > 0:
                    self.lbl_live_telemetry.setStyleSheet(
                        "background: #fef2f2; color: #991b1b; border: 1px solid #fca5a5; "
                        "border-radius: 8px; padding: 2px 8px; font-size: 11px;"
                    )
                elif health_text == "No Data":
                    self.lbl_live_telemetry.setStyleSheet(
                        "background: #fefce8; color: #854d0e; border: 1px solid #fde047; "
                        "border-radius: 8px; padding: 2px 8px; font-size: 11px;"
                    )
                else:
                    self.lbl_live_telemetry.setStyleSheet(
                        "background: #f8fafc; color: #334155; border: 1px solid #cbd5e1; "
                        "border-radius: 8px; padding: 2px 8px; font-size: 11px;"
                    )
                self.lbl_live_telemetry.setVisible(True)
                if hasattr(self, "_act_live_telemetry"):
                    self._act_live_telemetry.setVisible(True)
            else:
                self.lbl_live_telemetry.setText("")
                self.lbl_live_telemetry.setVisible(False)
                if hasattr(self, "_act_live_telemetry"):
                    self._act_live_telemetry.setVisible(False)

        timer = getattr(self, "_live_cockpit_timer", None)
        if timer is not None:
            if is_streaming:
                if not timer.isActive():
                    timer.start()
            else:
                if timer.isActive():
                    timer.stop()
                self._live_checkpoint_tick_count = 0

        self.btn_follow_live_pill.blockSignals(True)
        self.btn_follow_live_pill.setChecked(follow_live)
        if not follow_live and n_sweeps > 0:
            self.btn_follow_live_pill.setText("⏸ History (Click to Follow Live)")
            self.btn_follow_live_pill.setStyleSheet(
                "background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; "
                "border-radius: 6px; padding: 2px 8px; font-weight: bold;"
            )
        elif follow_live:
            self.btn_follow_live_pill.setText("📡 Following Live")
            self.btn_follow_live_pill.setStyleSheet("")
        else:
            self.btn_follow_live_pill.setText("📡 Follow Live")
            self.btn_follow_live_pill.setStyleSheet("")
        self.btn_follow_live_pill.blockSignals(False)
        self._update_live_ux_strip()

    def _jump_to_unit_health(self, unit_idx: int, channel: str) -> None:
        if self.state is None:
            return
        if channel and hasattr(self.state, "set_active_channel"):
            avail = self.state.get_available_channels()
            if not avail or channel in avail:
                self.state.set_active_channel(channel)
        if 0 <= int(unit_idx) < len(getattr(self.state, "spike_groups", []) or []):
            self.state.setUnitGroup(int(unit_idx))

    def _update_live_ux_strip(self) -> None:
        state = getattr(self, "state", None)
        if state is None:
            return
        offline_mode = bool(getattr(state, "offline_mode", False))
        is_streaming = bool(getattr(state, "is_streaming", False))
        has_live = (
            hasattr(state, "has_live_session") and bool(state.has_live_session())
        )
        follow_live = bool(getattr(state, "follow_live", True))
        ev = getattr(state, "event_signal", None)
        n_sweeps = len(ev) if ev is not None else 0

        # 1. Global Live Paused / Jump-to-Live Banner
        show_paused = (not offline_mode) and is_streaming and not follow_live
        if hasattr(self, "global_live_paused_bar"):
            if show_paused:
                behind = (
                    int(state.get_live_behind_count())
                    if hasattr(state, "get_live_behind_count")
                    else 0
                )
                active_cand = (
                    state.get_active_candidate()
                    if hasattr(state, "get_active_candidate")
                    else None
                )
                reason_tag = (
                    f"Inspecting {active_cand.name}"
                    if active_cand is not None
                    else "History"
                )
                behind_txt = f" (+{behind} new sweeps)" if behind > 0 else ""
                self.lbl_global_live_paused.setText(
                    f"⏸ Live paused{behind_txt} — {reason_tag}"
                )
            self.global_live_paused_bar.setVisible(show_paused)
            if hasattr(self, "_act_global_live_paused"):
                self._act_global_live_paused.setVisible(show_paused)

        # 2. Candidate Triage Strip
        visible_cands = (
            list(state.get_visible_candidates())
            if hasattr(state, "get_visible_candidates")
            else []
        )
        show_triage = len(visible_cands) > 0
        if hasattr(self, "candidate_triage_bar"):
            if show_triage:
                active_cand = (
                    state.get_active_candidate()
                    if hasattr(state, "get_active_candidate")
                    else None
                )
                if active_cand is not None:
                    reason = str(getattr(active_cand, "proposal_reason", "") or "").strip()
                    short_reason = (
                        f" | {reason[:70]}…" if len(reason) > 70 else (f" | {reason}" if reason else "")
                    )
                    self.lbl_triage_summary.setText(
                        f"🔬 {len(visible_cands)} Pending — {active_cand.name} "
                        f"({active_cand.channel}, score={float(active_cand.score):.2f}){short_reason}"
                    )
                    self.lbl_triage_summary.setToolTip(reason or active_cand.name)
                else:
                    self.lbl_triage_summary.setText(
                        f"🔬 {len(visible_cands)} Pending — press ] to inspect"
                    )
                    self.lbl_triage_summary.setToolTip("Use [ / ] to cycle candidates, A to accept, X to discard")
                has_active = active_cand is not None
                self.btn_triage_accept.setEnabled(has_active)
                self.btn_triage_discard.setEnabled(has_active)
            self.candidate_triage_bar.setVisible(show_triage)
            if hasattr(self, "_act_candidate_triage"):
                self._act_candidate_triage.setVisible(show_triage)

        # 3. Per-Unit Live Health & Drift Strip
        show_health = False
        if hasattr(self, "unit_health_bar"):
            fs_hz = (
                float(state._candidate_sampling_rate())
                if hasattr(state, "_candidate_sampling_rate")
                else 30000.0
            )
            health_list = (
                compute_units_live_health(
                    getattr(state, "spike_groups", []) or [],
                    n_sweeps,
                    fs_hz,
                )
                if (not offline_mode) and (is_streaming or has_live) and n_sweeps > 0
                else []
            )
            show_health = len(health_list) > 0
            # Rebuild pill buttons cleanly
            for btn in self._unit_health_buttons:
                self._unit_health_layout.removeWidget(btn)
                btn.deleteLater()
            self._unit_health_buttons.clear()

            style_map = {
                "locked": "background: #dcfce7; color: #166534; border: 1px solid #86efac; border-radius: 8px; padding: 1px 6px; font-size: 11px;",
                "drifting": "background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; border-radius: 8px; padding: 1px 6px; font-size: 11px; font-weight: bold;",
                "lost": "background: #fee2e2; color: #991b1b; border: 1px solid #ef4444; border-radius: 8px; padding: 1px 6px; font-size: 11px; font-weight: bold;",
                "idle": "background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; border-radius: 8px; padding: 1px 6px; font-size: 11px;",
            }
            icon_map = {"locked": "●", "drifting": "▲", "lost": "✕", "idle": "○"}
            for h in health_list:
                btn = QPushButton(f"{icon_map.get(h.status, '●')} {h.summary}", self.unit_health_bar)
                btn.setStyleSheet(style_map.get(h.status, style_map["idle"]))
                btn.setToolTip(
                    f"{h.name} ({h.channel or 'active ch'})\n"
                    f"Status: {h.status}\n"
                    f"Recent hit rate: {h.recent_hit_rate:.0%}\n"
                    f"Latency drift: {h.latency_drift_ms:+.2f} ms\n"
                    f"Consecutive misses: {h.consecutive_misses}\n"
                    "Click to jump to unit & channel"
                )
                btn.clicked.connect(
                    lambda _c=False, uidx=h.unit_index, ch=h.channel: self._jump_to_unit_health(
                        uidx, ch
                    )
                )
                self._unit_health_layout.addWidget(btn)
                self._unit_health_buttons.append(btn)

            self.unit_health_bar.setVisible(show_health)
            if hasattr(self, "_act_unit_health"):
                self._act_unit_health.setVisible(show_health)

        if hasattr(self, "live_ux_toolbar"):
            self.live_ux_toolbar.setVisible(show_paused or show_triage or show_health)

        # 4. Stimulus Watchdog Pill
        if hasattr(self, "lbl_stim_watchdog"):
            show_watchdog = False
            if (not offline_mode) and (is_streaming or has_live) and ev is not None and n_sweeps > 0:
                times_s = getattr(ev, "times", None)
                if times_s is not None:
                    now_s = None
                    if is_streaming and hasattr(state, "get_live_session_elapsed_s"):
                        elapsed = float(state.get_live_session_elapsed_s() or 0.0)
                        if elapsed > 0 and len(times_s) > 0:
                            # Use elapsed time only if comparable to event times
                            t_last = float(getattr(times_s[-1], "magnitude", times_s[-1]))
                            if elapsed >= t_last:
                                now_s = elapsed
                    wd = compute_stim_watchdog(times_s, now_elapsed_s=now_s)
                    self.lbl_stim_watchdog.setText(wd.label)
                    if wd.status in ("stalled", "double_trigger"):
                        self.lbl_stim_watchdog.setStyleSheet(
                            "background: #fee2e2; color: #991b1b; border: 1px solid #ef4444; "
                            "border-radius: 8px; padding: 2px 7px; font-weight: bold; font-size: 11px;"
                        )
                    elif wd.status == "irregular":
                        self.lbl_stim_watchdog.setStyleSheet(
                            "background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; "
                            "border-radius: 8px; padding: 2px 7px; font-size: 11px;"
                        )
                    else:
                        self.lbl_stim_watchdog.setStyleSheet(
                            "background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; "
                            "border-radius: 8px; padding: 2px 7px; font-size: 11px;"
                        )
                    show_watchdog = True
            self.lbl_stim_watchdog.setVisible(show_watchdog)
            if hasattr(self, "_act_stim_watchdog"):
                self._act_stim_watchdog.setVisible(show_watchdog)

        # 5. Live Electrode Signal Diagnostics Pill
        if hasattr(self, "lbl_electrode_diag"):
            show_diag = False
            if (not offline_mode) and (is_streaming or has_live) and n_sweeps > 0:
                chans = (
                    state._candidate_scan_channels()
                    if hasattr(state, "_candidate_scan_channels")
                    else []
                )
                traces: Dict[str, Any] = {}
                for ch in chans[:8]:
                    erp = state.get_channel_erp(ch) if hasattr(state, "get_channel_erp") else None
                    if erp is not None and len(erp) > 0:
                        traces[ch] = erp
                fs_hz = (
                    float(state._candidate_sampling_rate())
                    if hasattr(state, "_candidate_sampling_rate")
                    else 30000.0
                )
                diags = compute_channel_diagnostics(traces, fs_hz)
                if diags:
                    clipping = [d for d in diags if d.status == "clipping"]
                    humming = [d for d in diags if d.status == "hum"]
                    if clipping:
                        self.lbl_electrode_diag.setText(
                            f"⚡ CLIP ({', '.join(d.channel for d in clipping[:2])})"
                        )
                        self.lbl_electrode_diag.setStyleSheet(
                            "background: #fee2e2; color: #991b1b; border: 1px solid #ef4444; "
                            "border-radius: 8px; padding: 2px 7px; font-weight: bold; font-size: 11px;"
                        )
                    elif humming:
                        self.lbl_electrode_diag.setText(
                            f"〰 50/60Hz ({', '.join(d.channel for d in humming[:2])})"
                        )
                        self.lbl_electrode_diag.setStyleSheet(
                            "background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; "
                            "border-radius: 8px; padding: 2px 7px; font-size: 11px;"
                        )
                    else:
                        d0 = diags[0]
                        self.lbl_electrode_diag.setText(
                            f"📶 {d0.channel} σ={d0.mad_sigma:.3g}"
                        )
                        self.lbl_electrode_diag.setStyleSheet(
                            "background: #f0fdf4; color: #166534; border: 1px solid #86efac; "
                            "border-radius: 8px; padding: 2px 7px; font-size: 11px;"
                        )
                    self.lbl_electrode_diag.setToolTip(
                        "\n".join(d.summary for d in diags)
                    )
                    show_diag = True
            self.lbl_electrode_diag.setVisible(show_diag)
            if hasattr(self, "_act_electrode_diag"):
                self._act_electrode_diag.setVisible(show_diag)

    def export_csv(self):
        save_filename = QFileDialog.getSaveFileName(self, "Export")[0]
        if not save_filename:
            return
        export_units_csv(save_filename, unit_evts=self.state.spike_groups, stim_evt=self.state.event_signal)

    def updateRecents(self, filename, type):

        if filename is not None:
            to_save = [(filename, type)]
            for i in range(self.settings_file.beginReadArray("Recent")):
                self.settings_file.setArrayIndex(i)
                prevVal = self.settings_file.value("filename")
                if prevVal == filename:
                    continue
                to_save.append((prevVal, self.settings_file.value("type", "h5")))
            self.settings_file.endArray()

            self.settings_file.beginWriteArray("Recent")
            for i, (fname, ftype) in enumerate(to_save):
                self.settings_file.setArrayIndex(i)
                self.settings_file.setValue("filename", fname)
                self.settings_file.setValue("type", ftype)
            self.settings_file.endArray()

        self.recent_menu.clear()
        for i in range(self.settings_file.beginReadArray("Recent")):
            self.settings_file.setArrayIndex(i)
            fname = self.settings_file.value("filename")
            ftype = self.settings_file.value("type", "h5")
            self.recent_menu.addAction(
                QAction(
                    Path(fname).name,
                    self,
                    triggered=lambda n, fname=fname, ftype=ftype: self.loadFile.emit(
                        fname, ftype
                    ),
                )
            )

    def export_npz(self):
        save_filename = QFileDialog.getSaveFileName(self, "Export NPZ", filter="*.npz")[0]
        if not save_filename:
            return
        export_units_npz(save_filename, self.state)

    def import_csv(self):
        open_filename = QFileDialog.getOpenFileName(self, "csv import")[0]
        if not open_filename:
            return
        imported_units = import_units_csv(open_filename)
        if imported_units:
            self.state.set_data(spike_groups=(self.state.spike_groups or []) + imported_units)

    def newWindow(
        self,
        k,
        pos=QtAds.TopDockWidgetArea,
        name=None,
        target_unit=None,
        channels=None,
        shared_set=None,
        wrap_in_channel_group=None,
    ):
        # 1. Singleton OpenEphysLive view: reuse existing instance without re-instantiating
        if k == "OpenEphysLive" and getattr(self, "_open_ephys_live_dock", None) is not None:
            dock = self._open_ephys_live_dock
            if dock.isClosed() or not dock.isVisible():
                dock.toggleView(True)
                if pos is not None and pos != QtAds.NoDockWidgetArea:
                    self.dock_manager.addDockWidget(pos, dock)
            dock.show()
            dock.raise_()
            return dock.widget()

        # 2. Channel group container wrapping:
        # If requested or if component is channel/unit specific, wrap into a ChannelGroupContainer
        channel_specific_views = (
            "MultiTrace",
            "MultiTraceFixedView",
            "UnitView",
            "UnitFootprintView",
            "SingleTraceView",
            "MultiTrace (PyQtGraph)",
            "MultiTraceFixed (PyQtGraph)",
            "SingleTrace (PyQtGraph)",
            "UnitView (PyQtGraph)",
            "UnitFootprint (PyQtGraph)",
        )
        should_wrap = wrap_in_channel_group or (
            wrap_in_channel_group is None and (target_unit is not None or channels is not None)
        )

        if should_wrap and k in channel_specific_views and k in self.window_options:
            container = ChannelGroupContainerView(parent=self, state=self.state)
            inner_w = self.window_options[k](parent=container, state=self.state)
            container.add_view(inner_w, title=k)
            if shared_set is not None:
                container.channel_bar.bind_to_shared_set(shared_set)
            if target_unit is not None:
                container.channel_bar.bind_to_unit(target_unit)
                if channels is not None:
                    container.channel_bar.bind_to_channels(channels)
                elif shared_set is None and hasattr(container.channel_bar, "set_channel_mode_unit"):
                    container.channel_bar.set_channel_mode_unit()
            elif channels is not None:
                container.channel_bar.bind_to_channels(channels)
            w = container
        else:
            w = self.window_options[k](parent=self, state=self.state)

            # Apply target unit, channels, or shared set binding if component supports it
            if hasattr(w, "channel_bar") and w.channel_bar is not None:
                # By default, hide the top channel bar on individual views so the simplified selector
                # lives in the View Settings side panel and ChannelGroupContainer headers.
                if not isinstance(w, ChannelGroupContainerView):
                    w.channel_bar.setVisible(False)
                if shared_set is not None:
                    w.channel_bar.bind_to_shared_set(shared_set)
                if target_unit is not None:
                    w.channel_bar.bind_to_unit(target_unit)
                    if channels is not None:
                        w.channel_bar.bind_to_channels(channels)
                    elif shared_set is None and hasattr(w.channel_bar, "set_channel_mode_unit"):
                        w.channel_bar.set_channel_mode_unit()
                elif channels is not None:
                    w.channel_bar.bind_to_channels(channels)

        window_no = len(
            [
                x
                for x in self.dock_manager.dockWidgets()
                if isinstance(x.widget(), self.window_options[k])
            ]
        )

        if name is None:
            if isinstance(w, ChannelGroupContainerView):
                prefix = f"Channel Group [{k}]"
                if target_unit is not None:
                    prefix += f" (Unit {target_unit})"
                name = prefix
            elif shared_set is not None:
                name = f"{k} [{shared_set}]"
            elif target_unit is not None and self.state and 0 <= target_unit < len(self.state.spike_groups):
                u_name = getattr(self.state.spike_groups[target_unit].event, "name", f"unit_{target_unit}")
                name = f"{k} [Unit {target_unit}: {u_name}]"
            else:
                name = k + (f" {window_no}" if window_no > 0 else "")

        w2 = QtAds.CDockWidget(name)
        w2.setWidget(w)
        if k == "OpenEphysLive":
            w2.setFeature(QtAds.CDockWidget.DockWidgetDeleteOnClose, False)
            self._open_ephys_live_dock = w2
        else:
            w2.setFeature(QtAds.CDockWidget.DockWidgetDeleteOnClose, True)
        w2.setFeature(QtAds.CDockWidget.DockWidgetForceCloseWithArea, True)
        if pos is not None and pos != QtAds.NoDockWidgetArea:
            target_pos = pos
            if pos == QtAds.LeftDockWidgetArea and not self.is_sidebar_collapsed():
                has_workspace_docks = any(
                    not self._is_permanent_sidebar_dock(dw)
                    for dw in self.dock_manager.dockWidgets()
                )
                if not has_workspace_docks:
                    target_pos = QtAds.RightDockWidgetArea
            self.dock_manager.addDockWidget(target_pos, w2)
        else:
            self.dock_manager.addDockWidget(QtAds.NoDockWidgetArea, w2)
        self.cur_windows.append(w2)
        w2.show()
        area = w2.dockAreaWidget()
        if area is not None and not getattr(area, "_spikespy_current_changed_connected", False):
            area.currentChanged.connect(self._on_dock_area_current_changed)
            area._spikespy_current_changed_connected = True
        if getattr(self.state, "hide_view_top_bars", False):
            apply_top_bars_visibility(w, True)
        if hasattr(self, "settings_panel") and self.settings_panel is not None:
            notify_view_selected(w)
        self._refresh_all_settings_panel_targets()
        return w

    def open_dual_unit_view(self):
        """Convenience action to open comparison windows for Unit 0 and Unit 1 side-by-side."""
        if not self.state or len(self.state.spike_groups) < 1:
            QMessageBox.information(self, "No Units", "No tracked units available in state.")
            return
        w1 = self.newWindow("MultiTrace", target_unit=0)
        if len(self.state.spike_groups) >= 2:
            w2 = self.newWindow("MultiTrace", target_unit=1)

    @Slot()
    def open(self, type=None):
        """
        triggered on file->open
        """
        if not self._confirm_discard_unsaved_live_session("open a new file"):
            return
        fname, type = prompt_for_neo_file(type)
        if not fname:
            return
        self.loadFile.emit(fname, type)

    @Slot()
    def open_folder(self):
        """File -> Open Folder... for folder-based formats (Open Ephys, APTrack, MATLAB)."""
        if not self._confirm_discard_unsaved_live_session("open a new file"):
            return
        fname, type = prompt_for_neo_folder(self)
        if not fname:
            return
        self.loadFile.emit(fname, type)

    @Slot(str, str)
    def _dispatch_load_file(self, fname, type):
        """Route file loads through the state's non-blocking loader."""
        self.state.loadFile(fname, type, blocking=False)

    @Slot()
    @Slot(bool)
    def save_as(self, blocking: bool = False):  # TODO: move out
        """
        triggered on file->save
        """
        fname = QFileDialog.getSaveFileName(self, "Save as", filter="*.h5 *.nwb")[0]
        if not fname:
            return False

        if self.state.segment is None:
            s = neo.Segment()
            if self.state.event_signal is not None:
                s.events.append(self.state.event_signal)
            if self.state.analog_signal is not None:
                s.analogsignals.append(self.state.analog_signal)
        else:
            s = self.state.segment

        spike_groups_snap = list(self.state.spike_groups or [])
        candidates_snap = self.state.export_candidate_store()
        algo_lib_snap = dict(getattr(self.state, "algorithm_library", None) or {})

        app = QApplication.instance()
        is_offscreen = app is not None and app.platformName() == "offscreen"
        if blocking or is_offscreen:
            save_file(
                fname,
                spike_groups_snap,
                s,
                candidates=candidates_snap,
                algorithm_library=algo_lib_snap,
            )
            if hasattr(self.state, "mark_session_saved"):
                self.state.mark_session_saved()
            sb = self.statusBar()
            if sb is not None:
                sb.showMessage(f"Saved {Path(fname).name}", 4000)
            return True

        sb = self.statusBar()
        if sb is not None:
            sb.showMessage(f"Saving session to {Path(fname).name}...")

        def _bg_save():
            try:
                save_file(
                    fname,
                    spike_groups_snap,
                    s,
                    candidates=candidates_snap,
                    algorithm_library=algo_lib_snap,
                )
            except Exception as exc:
                self._saveCompleted.emit(fname, False, str(exc))
            else:
                self._saveCompleted.emit(fname, True, "")

        self._save_thread = threading.Thread(
            target=_bg_save, name="SpikeSpySaveThread", daemon=True
        )
        self._save_thread.start()
        return True


save_file = save_state_to_nix


def align_spikegroup(spikegroup, erp_arr, event_signal=None, sampling_rate=10000):
    """given a spike group attempt to align using convolution - note this should go outside of the UI component"""
    window = 200
    arr = []
    if event_signal is not None and hasattr(spikegroup, "get_latencies"):
        lats = spikegroup.get_latencies(event_signal)
        sr = float(sampling_rate.rescale(pq.Hz).magnitude) if hasattr(sampling_rate, "magnitude") else float(sampling_rate)
        for i, lat in enumerate(lats):
            if not np.isnan(lat) and i < erp_arr.shape[0]:
                c_s = int(round(float((lat.rescale(pq.s) * sr).magnitude)))
                if c_s - window >= 0 and c_s + window <= erp_arr.shape[1]:
                    arr.append(erp_arr[i, c_s - window : c_s + window])
    elif getattr(spikegroup, "idx_arr", None) is not None:
        for i, x in enumerate(spikegroup.idx_arr):
            if x is not None and i < erp_arr.shape[0]:
                c_s = x[0]
                if c_s - window >= 0 and c_s + window <= erp_arr.shape[1]:
                    arr.append(erp_arr[i, c_s - window : c_s + window])

    if len(arr) > 0:
        np.convolve(arr, arr, axis=-1)
    pass


def run(filename=None):
    app = QApplication.instance() or QApplication(sys.argv)
    icon_path = Path(sys.modules[__name__].__file__).parent.joinpath("ui/icon.svg")
    app.setWindowIcon(QIcon(QPixmap(str(icon_path))))
    # data, signal_chan, event_signal, spike_groups = load_file(
    # )
    # w = TraceView(
    #     analog_signal=signal_chan, event_signal=event_signal, spike_groups=spike_groups
    # )
    w = MdiView()
    if filename is not None:
        w.state.loadFile(filename, blocking=False)
    elif len(sys.argv) > 1:
        w.state.loadFile(sys.argv[1], blocking=False)

    # w = SpikeGroupView()
    w.showMaximized()
    print(app)
    sys.exit(app.exec())


from importlib.metadata import version, metadata, packages_distributions


def run_spikespy(viewerState):
    app = QApplication.instance() or QApplication(sys.argv)
    icon_path = Path(sys.modules[__name__].__file__).parent.joinpath("ui/icon.svg")
    app.setWindowIcon(QIcon(QPixmap(str(icon_path))))
    # data, signal_chan, event_signal, spike_groups = load_file(
    # )
    # w = TraceView(
    #     analog_signal=signal_chan, event_signal=event_signal, spike_groups=spike_groups
    # )
    w = MdiView(state=viewerState)
    w.showMaximized()
    app.exec()

    # w = SpikeGroupView()


class InfoDialog(QDialog):
    # show license info and about

    def __init__(self):
        super().__init__()
        # self.textwidget = QScrollArea()
        self.textarea = QTextEdit()

        self.license_text = self.buid_licence_text()
        self.textarea.setText(self.license_text)
        # self.textwidget.setWidget(self.textarea)
        lo = QVBoxLayout()
        self.setLayout(lo)

        lo.addWidget(QLabel("SpikeSpy"))
        lo.addWidget(QLabel("Open source packages & licenses"))
        lo.addWidget(self.textarea)

    def buid_licence_text(self):
        out = ""
        packages = sorted(list(set(sum(packages_distributions().values(), []))))
        for x in packages:
            md = metadata(x)
            out += f"""## {md.get("name")}
            """
            for k in ["version", "author", "license", "Project-URL"]:
                if k not in md:
                    continue
                out += f"\n{k}: {md.get(k)}"

            out += "\n\n"
        return out


export_csv = export_units_csv


def register_plugin(plugin_name, plugin_class):
    is_suggestor = isinstance(plugin_class, UnitSuggestor) or (
        isinstance(plugin_class, type) and issubclass(plugin_class, UnitSuggestor)
    )
    if is_suggestor:
        suggestors[plugin_name] = plugin_class
    else:
        window_options[plugin_name] = plugin_class


if __name__ == "__main__":
    run()
