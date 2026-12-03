import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import PySide6
from PySide6.QtCore import QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QAction, QColor, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .ViewerState import ViewerState, tracked_neuron_unit
from .live_orchestrator import LiveFrameConsumerMixin


class ChannelGroupDialog(QDialog):
    """
    Dialog to quickly view, select, modify, shift, and save groups of recording channels.
    Allows selecting a block of channels (e.g. 4 channels for a tetrode / unit), shifting
    them together as a group across recording channels, and assigning them to a unit.
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        state: Optional[ViewerState] = None,
        initial_channels: Optional[List[str]] = None,
        unit_idx: Optional[int] = None,
    ):
        super().__init__(parent)
        self.state = state
        self.unit_idx = unit_idx
        self.setWindowTitle("Channel Group Manager")
        self.resize(420, 500)

        layout = QVBoxLayout(self)

        # Unit context header if applicable
        if self.unit_idx is not None and self.state and 0 <= self.unit_idx < len(self.state.spike_groups):
            u_name = getattr(self.state.spike_groups[self.unit_idx].event, "name", f"unit_{self.unit_idx}")
            lbl_header = QLabel(f"<b>Configuring Channels for Unit {self.unit_idx}: {u_name}</b>", self)
            layout.addWidget(lbl_header)

        # Search / filter box
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("Filter:", self))
        self.txt_filter = QLineEdit(self)
        self.txt_filter.setPlaceholderText("Filter channel names...")
        self.txt_filter.textChanged.connect(self._filter_channels)
        filter_layout.addWidget(self.txt_filter)
        layout.addLayout(filter_layout)

        # Channel checklist
        self.list_widget = QListWidget(self)
        self.list_widget.setSelectionMode(QListWidget.ExtendedSelection)
        layout.addWidget(self.list_widget)

        # Populate channels
        avail_channels = self.state.get_available_channels() if self.state else []
        selected_set = set(initial_channels or [])
        if not selected_set and self.unit_idx is not None and self.state:
            selected_set = set(self.state.get_unit_channels(self.unit_idx))

        for ch in avail_channels:
            item = QListWidgetItem(ch, self.list_widget)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if ch in selected_set else Qt.Unchecked)

        self.list_widget.itemChanged.connect(lambda item: self._update_count_label())

        # Count summary label
        self.lbl_count = QLabel(self)
        layout.addWidget(self.lbl_count)
        self._update_count_label()

        # Shift & Quick Select Buttons
        btn_layout = QHBoxLayout()
        self.btn_tetrode = QPushButton("Select 4-Ch (Tetrode)", self)
        self.btn_tetrode.setToolTip("Select 4 consecutive channels starting from selected item")
        self.btn_tetrode.clicked.connect(self._select_tetrode)
        btn_layout.addWidget(self.btn_tetrode)

        self.btn_shift_prev4 = QPushButton("<< -4", self)
        self.btn_shift_prev4.setToolTip("Shift channel selection by -4 channels")
        self.btn_shift_prev4.clicked.connect(lambda: self._shift_selection(-4))
        btn_layout.addWidget(self.btn_shift_prev4)

        self.btn_shift_prev1 = QPushButton("< -1", self)
        self.btn_shift_prev1.setToolTip("Shift channel selection by -1 channel")
        self.btn_shift_prev1.clicked.connect(lambda: self._shift_selection(-1))
        btn_layout.addWidget(self.btn_shift_prev1)

        self.btn_shift_next1 = QPushButton("+1 >", self)
        self.btn_shift_next1.setToolTip("Shift channel selection by +1 channel")
        self.btn_shift_next1.clicked.connect(lambda: self._shift_selection(1))
        btn_layout.addWidget(self.btn_shift_next1)

        self.btn_shift_next4 = QPushButton("+4 >>", self)
        self.btn_shift_next4.setToolTip("Shift channel selection by +4 channels")
        self.btn_shift_next4.clicked.connect(lambda: self._shift_selection(4))
        btn_layout.addWidget(self.btn_shift_next4)

        layout.addLayout(btn_layout)

        # Action buttons row: Select All, Clear, Save as Group Preset
        action_layout = QHBoxLayout()
        btn_all = QPushButton("All", self)
        btn_all.clicked.connect(lambda: self._set_all_checked(True))
        action_layout.addWidget(btn_all)

        btn_none = QPushButton("Clear", self)
        btn_none.clicked.connect(lambda: self._set_all_checked(False))
        action_layout.addWidget(btn_none)

        self.btn_save_preset = QPushButton("Save Group Preset...", self)
        self.btn_save_preset.clicked.connect(self._save_group_preset)
        action_layout.addWidget(self.btn_save_preset)

        if self.unit_idx is not None and self.state:
            self.btn_assign_unit = QPushButton("Apply to Unit", self)
            self.btn_assign_unit.clicked.connect(self._apply_to_unit)
            action_layout.addWidget(self.btn_assign_unit)

        layout.addLayout(action_layout)

        # Standard dialog button box
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _filter_channels(self, text: str):
        query = text.lower().strip()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setHidden(query not in item.text().lower() if query else False)

    def _update_count_label(self):
        checked = self.get_selected_channels()
        count = len(checked)
        channels_str = ", ".join(checked[:6]) + ("..." if count > 6 else "")
        self.lbl_count.setText(f"<b>{count} channels selected:</b> {channels_str if count else '(none)'}")

    def _set_all_checked(self, checked: bool):
        state = Qt.Checked if checked else Qt.Unchecked
        for i in range(self.list_widget.count()):
            self.list_widget.item(i).setCheckState(state)
        self._update_count_label()

    def get_selected_channels(self) -> List[str]:
        selected = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.checkState() == Qt.Checked:
                selected.append(item.text())
        return selected

    def set_selected_channels(self, channels: List[str]):
        ch_set = set(channels)
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setCheckState(Qt.Checked if item.text() in ch_set else Qt.Unchecked)
        self._update_count_label()

    def _select_tetrode(self):
        curr_row = self.list_widget.currentRow()
        if curr_row < 0:
            curr_row = 0
        self._set_all_checked(False)
        for r in range(curr_row, min(curr_row + 4, self.list_widget.count())):
            self.list_widget.item(r).setCheckState(Qt.Checked)
        self._update_count_label()

    def _shift_selection(self, step: int):
        current = self.get_selected_channels()
        if not current or not self.state:
            return
        shifted = self.state.shift_channels(current, step=step)
        self.set_selected_channels(shifted)

    def _save_group_preset(self):
        selected = self.get_selected_channels()
        if not selected:
            if QApplication.instance() and QApplication.instance().platformName() != "offscreen":
                QMessageBox.warning(self, "No Channels", "Please select at least one channel first.")
            return
        default_name = f"Group ({len(selected)} ch: {selected[0]}..{selected[-1]})"
        if QApplication.instance() and QApplication.instance().platformName() == "offscreen":
            name, ok = default_name, True
        else:
            name, ok = QInputDialog.getText(self, "Save Channel Group", "Group Name:", text=default_name)
        if ok and name.strip():
            if self.state:
                self.state.add_channel_group(name.strip(), selected)
            if QApplication.instance() and QApplication.instance().platformName() != "offscreen":
                QMessageBox.information(self, "Saved", f"Channel group '{name.strip()}' saved successfully.")

    def _apply_to_unit(self):
        if self.unit_idx is not None and self.state:
            selected = self.get_selected_channels()
            if selected:
                self.state.set_unit_channels(self.unit_idx, selected)
                if QApplication.instance() and QApplication.instance().platformName() != "offscreen":
                    QMessageBox.information(
                        self, "Applied", f"Channels applied to Unit {self.unit_idx}: {', '.join(selected)}"
                    )


class ChannelGroupEditorPane(QWidget):
    """
    Standard pane to edit available channel groups and unit channel assignments.
    Can be embedded in the ViewSettingsPanel or docked independently.
    """

    groupsChanged = Signal()

    def __init__(self, parent: Optional[QWidget] = None, state: Optional[ViewerState] = None):
        super().__init__(parent)
        self.state: Optional[ViewerState] = state
        self._state_connections: List[tuple] = []
        self._active_bar: Optional["ChannelGroupBar"] = None

        self.setWindowTitle("Channel Groups Editor")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # 1. Saved Channel Groups list & actions
        grp_presets = QGroupBox("Available Channel Groups", self)
        presets_layout = QVBoxLayout(grp_presets)
        presets_layout.setContentsMargins(6, 6, 6, 6)
        presets_layout.setSpacing(4)

        self.list_groups = QListWidget(grp_presets)
        self.list_groups.setMaximumHeight(110)
        self.list_groups.currentItemChanged.connect(self._on_group_item_selected)
        presets_layout.addWidget(self.list_groups)

        grp_btn_row = QHBoxLayout()
        self.txt_group_name = QLineEdit(grp_presets)
        self.txt_group_name.setPlaceholderText("Group name (e.g. Tetrode 1)...")
        grp_btn_row.addWidget(self.txt_group_name, 1)

        self.btn_save_group = QPushButton("Save Group", grp_presets)
        self.btn_save_group.setToolTip("Save checked channels under the given group name")
        self.btn_save_group.clicked.connect(self.save_checked_as_group)
        grp_btn_row.addWidget(self.btn_save_group)

        self.btn_delete_group = QPushButton("Delete", grp_presets)
        self.btn_delete_group.setToolTip("Delete selected saved channel group")
        self.btn_delete_group.clicked.connect(self.delete_selected_group)
        grp_btn_row.addWidget(self.btn_delete_group)
        presets_layout.addLayout(grp_btn_row)

        # Quick Auto-Split row
        split_row = QHBoxLayout()
        split_row.addWidget(QLabel("Auto-split by:", grp_presets))
        self.spin_split_size = QSpinBox(grp_presets)
        self.spin_split_size.setRange(1, 64)
        self.spin_split_size.setValue(4)
        split_row.addWidget(self.spin_split_size)
        self.btn_auto_split = QPushButton("Create Groups", grp_presets)
        self.btn_auto_split.setToolTip("Automatically split recording channels into groups of N")
        self.btn_auto_split.clicked.connect(self._on_auto_split)
        split_row.addWidget(self.btn_auto_split)
        split_row.addStretch()
        presets_layout.addLayout(split_row)

        layout.addWidget(grp_presets)

        # 2. Channels Checklist & Unit Assignment
        grp_chans = QGroupBox("Edit Channels in Group / Unit", self)
        chans_layout = QVBoxLayout(grp_chans)
        chans_layout.setContentsMargins(6, 6, 6, 6)
        chans_layout.setSpacing(4)

        filter_row = QHBoxLayout()
        self.txt_filter = QLineEdit(grp_chans)
        self.txt_filter.setPlaceholderText("Filter channels...")
        self.txt_filter.textChanged.connect(self._filter_channels)
        filter_row.addWidget(self.txt_filter, 1)

        btn_all = QPushButton("All", grp_chans)
        btn_all.setFixedWidth(36)
        btn_all.clicked.connect(lambda: self._set_all_checked(True))
        filter_row.addWidget(btn_all)

        btn_none = QPushButton("None", grp_chans)
        btn_none.setFixedWidth(44)
        btn_none.clicked.connect(lambda: self._set_all_checked(False))
        filter_row.addWidget(btn_none)
        chans_layout.addLayout(filter_row)

        self.list_channels = QListWidget(grp_chans)
        self.list_channels.setMinimumHeight(110)
        self.list_channels.itemChanged.connect(lambda _: self._update_summary_label())
        chans_layout.addWidget(self.list_channels)

        self.lbl_summary = QLabel("0 channels selected", grp_chans)
        self.lbl_summary.setStyleSheet("color: #555; font-size: 11px;")
        chans_layout.addWidget(self.lbl_summary)

        # Quick Tetrode & Shift Row
        shift_row = QHBoxLayout()
        self.btn_tetrode = QPushButton("4-Ch", grp_chans)
        self.btn_tetrode.setToolTip("Select 4 consecutive channels")
        self.btn_tetrode.clicked.connect(self._select_tetrode)
        shift_row.addWidget(self.btn_tetrode)

        self.btn_shift_m4 = QPushButton("-4", grp_chans)
        self.btn_shift_m4.setFixedWidth(32)
        self.btn_shift_m4.clicked.connect(lambda: self.shift_checked(-4))
        shift_row.addWidget(self.btn_shift_m4)

        self.btn_shift_m1 = QPushButton("-1", grp_chans)
        self.btn_shift_m1.setFixedWidth(32)
        self.btn_shift_m1.clicked.connect(lambda: self.shift_checked(-1))
        shift_row.addWidget(self.btn_shift_m1)

        self.btn_shift_p1 = QPushButton("+1", grp_chans)
        self.btn_shift_p1.setFixedWidth(32)
        self.btn_shift_p1.clicked.connect(lambda: self.shift_checked(1))
        shift_row.addWidget(self.btn_shift_p1)

        self.btn_shift_p4 = QPushButton("+4", grp_chans)
        self.btn_shift_p4.setFixedWidth(32)
        self.btn_shift_p4.clicked.connect(lambda: self.shift_checked(4))
        shift_row.addWidget(self.btn_shift_p4)
        chans_layout.addLayout(shift_row)

        # Apply to View or Unit Row
        apply_row = QHBoxLayout()
        self.btn_apply_view = QPushButton("Apply to View", grp_chans)
        self.btn_apply_view.setToolTip("Set the checked channels on the active view")
        self.btn_apply_view.clicked.connect(self.apply_checked_to_active_bar)
        apply_row.addWidget(self.btn_apply_view)

        self.btn_assign_unit = QPushButton("Assign to Unit", grp_chans)
        self.btn_assign_unit.setToolTip("Save checked channels as the target unit's assigned channels")
        self.btn_assign_unit.clicked.connect(self.assign_checked_to_unit)
        apply_row.addWidget(self.btn_assign_unit)

        self.btn_detect_unit = QPushButton("Detect Unit Footprint", grp_chans)
        self.btn_detect_unit.setToolTip("Auto-detect channels from the unit's waveform footprint")
        self.btn_detect_unit.clicked.connect(self.detect_and_check_unit_channels)
        apply_row.addWidget(self.btn_detect_unit)
        chans_layout.addLayout(apply_row)

        layout.addWidget(grp_chans)

        if state is not None:
            self.setState(state)

    def unset_connections(self):
        for sig, slot in self._state_connections:
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._state_connections.clear()

    def setState(self, state: Optional[ViewerState]):
        self.unset_connections()
        self.state = state
        if self.state is not None:
            for sig_name in ("onChannelGroupsChanged", "onLoadNewFile", "onUnitGroupChange"):
                sig = getattr(self.state, sig_name, None)
                if sig is not None:
                    sig.connect(self.refresh)
                    self._state_connections.append((sig, self.refresh))
        self.refresh()

    def set_active_bar(self, bar: Optional["ChannelGroupBar"]):
        self._active_bar = bar
        if bar is not None:
            self.set_checked_channels(bar.get_selected_channels())

    def refresh(self):
        if not self.state:
            return
        # Refresh saved groups list
        curr_group = self.list_groups.currentItem().data(Qt.UserRole) if self.list_groups.currentItem() else None
        with QSignalBlocker(self.list_groups):
            self.list_groups.clear()
            all_groups = self.state.get_all_channel_groups() if hasattr(self.state, "get_all_channel_groups") else {}
            for g_name, g_chans in all_groups.items():
                item = QListWidgetItem(f"{g_name} ({len(g_chans)} ch: {', '.join(g_chans[:4])}{'...' if len(g_chans) > 4 else ''})")
                item.setData(Qt.UserRole, g_name)
                self.list_groups.addItem(item)
                if g_name == curr_group:
                    self.list_groups.setCurrentItem(item)

        # Refresh channels checklist
        checked = set(self.get_checked_channels())
        if not checked and self._active_bar is not None:
            checked = set(self._active_bar.get_selected_channels())
        avail = self.state.get_available_channels() if hasattr(self.state, "get_available_channels") else []
        with QSignalBlocker(self.list_channels):
            self.list_channels.clear()
            for ch in avail:
                item = QListWidgetItem(ch, self.list_channels)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if ch in checked else Qt.Unchecked)
        self._update_summary_label()

    def _filter_channels(self, text: str):
        q = text.lower().strip()
        for i in range(self.list_channels.count()):
            item = self.list_channels.item(i)
            item.setHidden(q not in item.text().lower() if q else False)

    def _set_all_checked(self, checked: bool):
        st = Qt.Checked if checked else Qt.Unchecked
        with QSignalBlocker(self.list_channels):
            for i in range(self.list_channels.count()):
                self.list_channels.item(i).setCheckState(st)
        self._update_summary_label()

    def get_checked_channels(self) -> List[str]:
        res = []
        for i in range(self.list_channels.count()):
            item = self.list_channels.item(i)
            if item.checkState() == Qt.Checked:
                res.append(item.text())
        return res

    def set_checked_channels(self, channels: List[str]):
        ch_set = set(channels or [])
        with QSignalBlocker(self.list_channels):
            for i in range(self.list_channels.count()):
                item = self.list_channels.item(i)
                item.setCheckState(Qt.Checked if item.text() in ch_set else Qt.Unchecked)
        self._update_summary_label()

    def _update_summary_label(self):
        chans = self.get_checked_channels()
        if chans:
            preview = ", ".join(chans[:5]) + ("..." if len(chans) > 5 else "")
            self.lbl_summary.setText(f"<b>{len(chans)} ch:</b> {preview}")
        else:
            self.lbl_summary.setText("0 channels selected")

    def _on_group_item_selected(self, current: Optional[QListWidgetItem], previous: Optional[QListWidgetItem]):
        if current is None or not self.state:
            return
        g_name = current.data(Qt.UserRole)
        if not g_name:
            return
        all_groups = self.state.get_all_channel_groups() if hasattr(self.state, "get_all_channel_groups") else {}
        chans = all_groups.get(g_name, [])
        if chans:
            self.set_checked_channels(chans)
        if g_name in getattr(self.state, "channel_groups", {}):
            self.txt_group_name.setText(g_name)

    def _select_tetrode(self):
        curr_row = self.list_channels.currentRow()
        if curr_row < 0:
            curr_row = 0
        self._set_all_checked(False)
        with QSignalBlocker(self.list_channels):
            for r in range(curr_row, min(curr_row + 4, self.list_channels.count())):
                self.list_channels.item(r).setCheckState(Qt.Checked)
        self._update_summary_label()

    def shift_checked(self, step: int):
        if not self.state:
            return
        curr = self.get_checked_channels()
        if not curr:
            return
        shifted = self.state.shift_channels(curr, step=step)
        self.set_checked_channels(shifted)
        if self._active_bar is not None:
            self._active_bar.shift_group(step)

    def save_checked_as_group(self):
        if not self.state:
            return
        chans = self.get_checked_channels()
        if not chans:
            return
        name = self.txt_group_name.text().strip()
        if not name:
            name = f"Group ({len(chans)} ch: {chans[0]}..{chans[-1]})"
            self.txt_group_name.setText(name)
        self.state.add_channel_group(name, chans)
        self.refresh()
        if self._active_bar is not None:
            self._active_bar.bind_to_group(name)
        self.groupsChanged.emit()

    def delete_selected_group(self):
        if not self.state:
            return
        item = self.list_groups.currentItem()
        if item is None:
            return
        g_name = item.data(Qt.UserRole)
        if g_name and hasattr(self.state, "remove_channel_group"):
            self.state.remove_channel_group(g_name)
            self.refresh()
            self.groupsChanged.emit()

    def _on_auto_split(self):
        if not self.state or not hasattr(self.state, "auto_create_channel_groups"):
            return
        self.state.auto_create_channel_groups(group_size=self.spin_split_size.value())
        self.refresh()
        self.groupsChanged.emit()

    def apply_checked_to_active_bar(self):
        chans = self.get_checked_channels()
        if not chans or self._active_bar is None:
            return
        if len(chans) == 1:
            self._active_bar.bind_to_channel(chans[0])
        else:
            name = self.txt_group_name.text().strip() or f"Custom ({len(chans)} ch: {chans[0]}..{chans[-1]})"
            if self.state:
                self.state.add_channel_group(name, chans)
            self._active_bar.bind_to_group(name)
        self.groupsChanged.emit()

    def assign_checked_to_unit(self):
        if not self.state:
            return
        chans = self.get_checked_channels()
        if not chans:
            return
        u_idx = self._active_bar.get_target_unit_idx() if self._active_bar is not None else getattr(self.state, "cur_spike_group", 0)
        self.state.set_unit_channels(u_idx, chans)
        if self._active_bar is not None:
            self._active_bar.set_channel_mode_unit()
        self.refresh()
        self.groupsChanged.emit()

    def detect_and_check_unit_channels(self):
        if not self.state:
            return
        u_idx = self._active_bar.get_target_unit_idx() if self._active_bar is not None else getattr(self.state, "cur_spike_group", 0)
        if hasattr(self.state, "get_unit_detected_channels"):
            detected = self.state.get_unit_detected_channels(u_idx)
        else:
            detected = self.state.get_unit_channels(u_idx)
        if detected:
            self.set_checked_channels(detected)
            if self._active_bar is not None:
                self._active_bar.set_channel_mode_unit_detected()
        self.groupsChanged.emit()


class ChannelGroupBar(LiveFrameConsumerMixin, QToolBar):
    """
    A clean, standard toolbar component for selecting a channel or channel group
    with a settings button to open the Channel Groups editor pane.

    Supports:
    - Auto / General selection (follows global active channel or live input)
    - Unit Assigned Channels (explicitly configured primary + neighbor channels for the unit)
    - Unit Detected Channels (dynamically computed from the unit's waveform footprint)
    - Predefined / Saved Channel Groups & Shared Groups
    - Individual Channels
    """

    bindingChanged = Signal()
    settingsRequested = Signal()

    MODE_AUTO = "__global__"
    MODE_FOLLOW_GLOBAL = "__global__"
    MODE_FOLLOW_LIVE = "__live__"
    MODE_FOLLOW_UNIT = "__unit__"
    MODE_UNIT_ASSIGNED = "__unit__"
    MODE_UNIT_DETECTED = "__unit_detected__"
    MODE_GROUP = "__group__"
    MODE_SINGLE = "__single__"
    MODE_SHARED_SET = "__shared__"

    def __init__(self, parent: Optional[QWidget] = None, state: Optional[ViewerState] = None):
        super().__init__("Channel Selector", parent)
        self.state: Optional[ViewerState] = state
        self._block_updates = False
        self._state_connections: list[tuple] = []

        # Compact Unit Selector (can be shown in containers or synced from View Settings)
        self.lbl_unit = QLabel(" Unit: ", self)
        self.act_lbl_unit = self.addWidget(self.lbl_unit)

        self.combo_unit = QComboBox(self)
        self.combo_unit.setToolTip(
            "Select target unit. Choose '(Follow Active Unit)' to follow global selection,\n"
            "or lock this window to a specific unit."
        )
        self.combo_unit.currentIndexChanged.connect(self._on_unit_selection_changed)
        self.act_combo_unit = self.addWidget(self.combo_unit)

        # Channel / Group Selector (primary simple selector)
        self.lbl_chan = QLabel(" Channel: ", self)
        self.addWidget(self.lbl_chan)

        self.combo_channel = QComboBox(self)
        self.combo_channel.setMinimumWidth(160)
        self.combo_channel.setToolTip(
            "Select channel or channel group:\n"
            "- Auto (Active / General): follow global active channel or live stream\n"
            "- Unit Assigned Channels: primary & neighbor channels configured for the unit\n"
            "- Unit Detected Channels: channels dynamically detected from the unit's footprint\n"
            "- [Group] ...: predefined or saved channel group\n"
            "- Individual Channel: single recording channel"
        )
        self.combo_channel.currentIndexChanged.connect(self._on_channel_selection_changed)
        self.addWidget(self.combo_channel)

        # Settings button to open the Channel Groups Editor pane
        self.btn_settings = QToolButton(self)
        self.btn_settings.setText("⚙")
        self.btn_settings.setToolTip("Open Channel Groups editor pane to configure groups and unit channels")
        self.btn_settings.clicked.connect(self.open_channel_group_settings_pane)
        self.addWidget(self.btn_settings)

        # Hidden / programmatic compatibility controls (kept as attributes so existing views & tests continue to work)
        self.chk_multichannel = QCheckBox("Multi-Ch", self)
        self.chk_multichannel.setToolTip("Display or integrate all channels in the selected group/unit")
        self.chk_multichannel.toggled.connect(self._on_multichannel_toggled)
        self.act_multichannel = self.addWidget(self.chk_multichannel)
        self.act_multichannel.setVisible(False)

        self.btn_shift_prev = QPushButton("<", self)
        self.btn_shift_prev.setFixedWidth(24)
        self.btn_shift_prev.clicked.connect(lambda: self.shift_group(-1))
        self.act_shift_prev = self.addWidget(self.btn_shift_prev)
        self.act_shift_prev.setVisible(False)

        self.btn_shift_next = QPushButton(">", self)
        self.btn_shift_next.setFixedWidth(24)
        self.btn_shift_next.clicked.connect(lambda: self.shift_group(1))
        self.act_shift_next = self.addWidget(self.btn_shift_next)
        self.act_shift_next.setVisible(False)

        self.btn_group_menu = QToolButton(self)
        self.btn_group_menu.setText("Group ▾")
        self.btn_group_menu.setPopupMode(QToolButton.InstantPopup)
        self._build_group_menu()
        self.act_group_menu = self.addWidget(self.btn_group_menu)
        self.act_group_menu.setVisible(False)

        self.chk_follow_events = QCheckBox("Follow Events", self)
        self.chk_follow_events.toggled.connect(self._on_follow_events_toggled)
        self.act_follow_events = self.addWidget(self.chk_follow_events)
        self.act_follow_events.setVisible(False)

        # Hide redundant unit selector on the compact bar by default (controlled via ViewSettingsPanel or bind_to_unit)
        self.act_lbl_unit.setVisible(False)
        self.act_combo_unit.setVisible(False)

        if state is not None:
            self.setState(state)

    def open_channel_group_settings_pane(self):
        """
        Opens or focuses the Channel Groups editor pane in the View Settings side panel
        (or opens a standalone pane/dialog if no MdiView settings panel is present).
        """
        self.settingsRequested.emit()
        from .helpers import notify_view_selected

        target_widget = self.parentWidget() or self
        notify_view_selected(target_widget, ensure_panel_visible=True)

        # Look for MdiView's settings_panel
        curr = self.parentWidget()
        mdi = None
        while curr is not None:
            if hasattr(curr, "settings_panel") and hasattr(curr, "open_or_show_view_settings_panel"):
                mdi = curr
                break
            curr = curr.parentWidget() if hasattr(curr, "parentWidget") else None
        if mdi is None:
            win = self.window()
            if win is not None and hasattr(win, "open_or_show_view_settings_panel"):
                mdi = win
            else:
                app = QApplication.instance()
                if app is not None:
                    for top_w in app.topLevelWidgets():
                        if hasattr(top_w, "open_or_show_view_settings_panel"):
                            mdi = top_w
                            break

        if mdi is not None:
            panel = mdi.open_or_show_view_settings_panel()
            if panel is not None and hasattr(panel, "show_channel_groups_editor"):
                panel.show_channel_groups_editor(open_pane=True, target_bar=self)
                return panel

        # Fallback when used standalone outside MdiView
        self.open_channel_group_dialog()
        return None

    def find_channel_data_index(self, mode: str, val: Any = None) -> int:
        """Finds index in combo_channel matching (mode, val) without relying on C++ QVariant equality."""
        for i in range(self.combo_channel.count()):
            d = self.combo_channel.itemData(i)
            if isinstance(d, (tuple, list)) and len(d) == 2:
                if d[0] == mode and (val is None or d[1] == val):
                    return i
        return -1

    def find_unit_data_index(self, unit_idx: Optional[int]) -> int:
        """Finds index in combo_unit matching unit_idx."""
        for i in range(self.combo_unit.count()):
            if self.combo_unit.itemData(i) == unit_idx:
                return i
        return -1

    def unset_connections(self):
        """Disconnect all tracked state signal connections cleanly."""
        for sig, slot in self._state_connections:
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._state_connections.clear()
        self._unregister_live_frames()

    def closeEvent(self, event):
        self.unset_connections()
        super().closeEvent(event)

    def _on_state_unit_changed(self, *args):
        self.refresh_units()
        mode, _ = self.get_channel_mode()
        if mode in (self.MODE_FOLLOW_UNIT, self.MODE_UNIT_DETECTED):
            self.refresh_channels()
            self.bindingChanged.emit()

    def _on_state_candidate_changed(self, *args):
        if self.is_unit_locked():
            return
        mode, _ = self.get_channel_mode()
        if mode in (self.MODE_FOLLOW_UNIT, self.MODE_UNIT_DETECTED) or (
            mode == self.MODE_FOLLOW_GLOBAL and self.is_multichannel()
        ):
            self.refresh_channels()
        self.bindingChanged.emit()

    def setState(self, state: ViewerState):
        self.unset_connections()
        self.state = state
        if self.state is not None:
            self._state_connections.append((self.state.onUnitGroupChange, self._on_state_unit_changed))
            self.state.onUnitGroupChange.connect(self._on_state_unit_changed)

            if hasattr(self.state, "onActiveUnitChanged"):
                self._state_connections.append((self.state.onActiveUnitChanged, self._on_state_unit_changed))
                self.state.onActiveUnitChanged.connect(self._on_state_unit_changed)
            if hasattr(self.state, "onUnitListChanged"):
                self._state_connections.append((self.state.onUnitListChanged, self._on_state_unit_changed))
                self.state.onUnitListChanged.connect(self._on_state_unit_changed)
            if hasattr(self.state, "onCandidateSelectionChanged"):
                self._state_connections.append(
                    (self.state.onCandidateSelectionChanged, self._on_state_candidate_changed)
                )
                self.state.onCandidateSelectionChanged.connect(self._on_state_candidate_changed)
            if hasattr(self.state, "onCandidatesChanged"):
                self._state_connections.append(
                    (self.state.onCandidatesChanged, self._on_state_candidate_changed)
                )
                self.state.onCandidatesChanged.connect(self._on_state_candidate_changed)

            if hasattr(self.state, "onLoadNewFile"):
                self._register_data_reload(
                    self.state,
                    lambda: self.refresh_all(),
                )
            if hasattr(self.state, "onChannelGroupsChanged"):
                self._state_connections.append((self.state.onChannelGroupsChanged, self.refresh_channels))
                self.state.onChannelGroupsChanged.connect(self.refresh_channels)
            if hasattr(self.state, "onChannelChange"):
                self._state_connections.append((self.state.onChannelChange, self._on_global_channel_changed))
                self.state.onChannelChange.connect(self._on_global_channel_changed)
            if hasattr(self.state, "onSharedChannelSetChanged"):
                self._state_connections.append((self.state.onSharedChannelSetChanged, self._on_shared_set_changed))
                self.state.onSharedChannelSetChanged.connect(self._on_shared_set_changed)
            if hasattr(self.state, "onFollowLiveChanged"):
                self._state_connections.append((self.state.onFollowLiveChanged, self._sync_follow_events_checkbox))
                self.state.onFollowLiveChanged.connect(self._sync_follow_events_checkbox)
            if hasattr(self.state, "onOfflineModeChanged"):
                self._state_connections.append((self.state.onOfflineModeChanged, self._on_offline_mode_changed))
                self.state.onOfflineModeChanged.connect(self._on_offline_mode_changed)
            if hasattr(self.state, "onStimNoChange"):
                self._state_connections.append((self.state.onStimNoChange, self._sync_follow_events_checkbox))
                self.state.onStimNoChange.connect(self._sync_follow_events_checkbox)
            if hasattr(self.state, "onNewSweep"):
                self._register_live_frames(
                    self.state,
                    lambda stimno: self._on_new_sweep(stimno),
                )
        self.refresh_all()
        self._update_offline_mode_ui()

    def _build_group_menu(self):
        menu = QMenu(self)
        act_edit = menu.addAction("Edit Channels in Group...")
        act_edit.triggered.connect(self.open_channel_group_dialog)

        act_tetrode = menu.addAction("Quick 4-Ch Tetrode Group")
        act_tetrode.triggered.connect(self.quick_select_tetrode)

        menu.addSeparator()
        act_shift_m4 = menu.addAction("Shift Group -4 Channels")
        act_shift_m4.triggered.connect(lambda: self.shift_group(-4))

        act_shift_p4 = menu.addAction("Shift Group +4 Channels")
        act_shift_p4.triggered.connect(lambda: self.shift_group(4))

        act_shift_span_m = menu.addAction("Shift by Group Span (-N)")
        act_shift_span_m.triggered.connect(lambda: self.shift_group_by_span(-1))

        act_shift_span_p = menu.addAction("Shift by Group Span (+N)")
        act_shift_span_p.triggered.connect(lambda: self.shift_group_by_span(1))

        menu.addSeparator()
        act_assign = menu.addAction("Assign Group to Bound Unit")
        act_assign.triggered.connect(self.assign_group_to_unit)

        act_save = menu.addAction("Save Current Group as Named Preset...")
        act_save.triggered.connect(self.save_group_preset)

        act_detect = menu.addAction("Auto-Detect Unit Channels (Footprint)")
        act_detect.triggered.connect(self.auto_detect_unit_channels)

        self.btn_group_menu.setMenu(menu)

    def refresh_all(self):
        self._block_updates = True
        self.refresh_units()
        self.refresh_channels()
        self._sync_follow_events_checkbox()
        self._block_updates = False
        self.bindingChanged.emit()

    def _on_offline_mode_changed(self, *args):
        self._update_offline_mode_ui()
        self.refresh_channels()

    def _update_offline_mode_ui(self, *args):
        offline = (
            bool(getattr(self.state, "offline_mode", False))
            if self.state is not None
            else False
        )
        show_live = not offline
        if hasattr(self, "act_follow_events") and self.act_follow_events is not None:
            self.act_follow_events.setVisible(show_live)
        if hasattr(self, "chk_follow_events") and self.chk_follow_events is not None:
            self.chk_follow_events.setVisible(show_live)

    def refresh_units(self):
        curr_data = self.combo_unit.currentData()
        with QSignalBlocker(self.combo_unit):
            self.combo_unit.clear()

            # Follow active unit option
            self.combo_unit.addItem("(Follow Active Unit)", userData=None)

            if self.state and self.state.spike_groups:
                for i, sg in enumerate(self.state.spike_groups):
                    u_name = getattr(sg.event, "name", f"unit_{i}") or f"unit_{i}"
                    ch = getattr(sg, "channel", "")
                    ch_info = f" [{ch}]" if ch else ""
                    self.combo_unit.addItem(f"Unit {i}: {u_name}{ch_info}", userData=i)

            # Restore previous selection if possible
            restored = False
            if curr_data is not None:
                idx = self.find_unit_data_index(curr_data)
                if idx >= 0:
                    self.combo_unit.setCurrentIndex(idx)
                    restored = True
            if not restored:
                self.combo_unit.setCurrentIndex(0)

    def refresh_channels(self):
        curr_data = self.combo_channel.currentData()
        with QSignalBlocker(self.combo_channel):
            self.combo_channel.clear()

            # 1. Automatic & Unit-Linked Channel Selection Modes
            self.combo_channel.addItem("Auto (Active Channel)", userData=(self.MODE_FOLLOW_GLOBAL, None))
            self.combo_channel.addItem("Unit Assigned Channels", userData=(self.MODE_FOLLOW_UNIT, None))
            self.combo_channel.addItem("Unit Detected Channels", userData=(self.MODE_UNIT_DETECTED, None))
            is_offline = bool(getattr(self.state, "offline_mode", False)) if self.state is not None else False
            curr_is_live = isinstance(curr_data, (tuple, list)) and len(curr_data) == 2 and curr_data[0] == self.MODE_FOLLOW_LIVE
            if not is_offline or curr_is_live:
                self.combo_channel.addItem("Auto (Live Stream Input)", userData=(self.MODE_FOLLOW_LIVE, None))

            # 2. Predefined / Saved Channel Groups & Shared Sets
            if self.state:
                avail = self.state.get_available_channels()
                all_groups = self.state.get_all_channel_groups() if hasattr(self.state, "get_all_channel_groups") else {}

                if all_groups:
                    self.combo_channel.insertSeparator(self.combo_channel.count())
                    for g_name, g_chans in all_groups.items():
                        preview = f" ({len(g_chans)} ch: {', '.join(g_chans[:3])}{'...' if len(g_chans)>3 else ''})"
                        self.combo_channel.addItem(f"[Group] {g_name}{preview}", userData=(self.MODE_GROUP, g_name))

                self.combo_channel.insertSeparator(self.combo_channel.count())
                self.combo_channel.addItem("Shared Group A", userData=(self.MODE_SHARED_SET, "Shared Group A"))
                self.combo_channel.addItem("Shared Group B", userData=(self.MODE_SHARED_SET, "Shared Group B"))

                # 3. Individual Recording Channels
                if avail:
                    self.combo_channel.insertSeparator(self.combo_channel.count())
                    for ch in avail:
                        self.combo_channel.addItem(ch, userData=(self.MODE_SINGLE, ch))

            # Restore previous selection if possible
            restored = False
            if curr_data is not None and isinstance(curr_data, (tuple, list)) and len(curr_data) == 2:
                idx = self.find_channel_data_index(curr_data[0], curr_data[1])
                if idx >= 0:
                    self.combo_channel.setCurrentIndex(idx)
                    restored = True
            if not restored:
                self.combo_channel.setCurrentIndex(0)

    def _on_unit_selection_changed(self, index: int):
        if not self._block_updates:
            self.bindingChanged.emit()

    def _on_channel_selection_changed(self, index: int):
        if not self._block_updates:
            mode, val = self.get_channel_mode()
            if mode in (
                self.MODE_FOLLOW_UNIT,
                self.MODE_UNIT_DETECTED,
                self.MODE_GROUP,
                self.MODE_SHARED_SET,
            ):
                with QSignalBlocker(self.chk_multichannel):
                    self.chk_multichannel.setChecked(True)
            elif mode == self.MODE_SINGLE:
                with QSignalBlocker(self.chk_multichannel):
                    self.chk_multichannel.setChecked(False)
            self.bindingChanged.emit()

    def _on_shared_set_changed(self, set_name: str):
        mode, val = self.get_channel_mode()
        if mode == self.MODE_SHARED_SET and val == set_name:
            self.bindingChanged.emit()

    def _on_multichannel_toggled(self, checked: bool):
        if not self._block_updates:
            self.bindingChanged.emit()

    def _on_global_channel_changed(self, channel_name: str):
        mode, val = self.get_channel_mode()
        if mode == self.MODE_FOLLOW_GLOBAL:
            self.bindingChanged.emit()

    def _on_new_sweep(self, stimno=None):
        mode, val = self.get_channel_mode()
        if mode == self.MODE_FOLLOW_LIVE:
            curr_channels = getattr(self, "_last_live_channels", None)
            new_channels = self.get_selected_channels()
            if curr_channels != new_channels:
                self._last_live_channels = new_channels
                self.bindingChanged.emit()
        self._sync_follow_events_checkbox()

    def is_following_live_events(self) -> bool:
        """Determines if following live new events (i.e. is the idx being kept in sync with latest)."""
        if self.state is not None and hasattr(self.state, "is_following_live_events"):
            return self.state.is_following_live_events()
        return self.chk_follow_events.isChecked()

    def set_follow_live_events(self, enable: bool = True):
        """Enables or disables following live new events."""
        if self.state is not None and hasattr(self.state, "set_follow_live"):
            self.state.set_follow_live(enable)
        else:
            with QSignalBlocker(self.chk_follow_events):
                self.chk_follow_events.setChecked(enable)

    def toggle_follow_live_events(self):
        """Toggles following live new events."""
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

    # Public Getters & Binding API

    def get_target_unit_idx(self) -> int:
        """Returns the index of the bound unit, or state.cur_spike_group if following active."""
        data = self.combo_unit.currentData()
        if data is not None and isinstance(data, int):
            return data
        return getattr(self.state, "cur_spike_group", 0) if self.state else 0

    def _get_active_candidate(self):
        """Return the active CandidateUnit when following the active unit (not unit-locked)."""
        if self.is_unit_locked() or self.state is None:
            return None
        if hasattr(self.state, "get_active_candidate"):
            return self.state.get_active_candidate()
        return None

    def _get_target_unit_channels(self) -> List[str]:
        cand = self._get_active_candidate()
        if cand is not None:
            chans: List[str] = []
            primary = str(getattr(cand, "channel", "") or "")
            if primary:
                chans.append(primary)
            for c in getattr(cand, "neighbor_channels", None) or []:
                s = str(c or "")
                if s and s not in chans:
                    chans.append(s)
            return chans
        u_idx = self.get_target_unit_idx()
        return (
            self.state.get_unit_channels(u_idx)
            if self.state is not None and hasattr(self.state, "get_unit_channels")
            else []
        )

    def get_target_unit(self) -> Optional[tracked_neuron_unit]:
        """Returns the bound unit object (or the active candidate's unit when following active)."""
        if not self.state:
            return None
        cand = self._get_active_candidate()
        if cand is not None and getattr(cand, "unit", None) is not None:
            return cand.unit
        if not self.state.spike_groups:
            return None
        u_idx = self.get_target_unit_idx()
        if 0 <= u_idx < len(self.state.spike_groups):
            return self.state.spike_groups[u_idx]
        return None

    def is_unit_locked(self) -> bool:
        """Returns True if the view is locked to a specific unit (not following active)."""
        return self.combo_unit.currentData() is not None

    def get_bound_unit(self) -> Optional[int]:
        """Returns the unit index if locked to a unit, else None."""
        data = self.combo_unit.currentData()
        return data if isinstance(data, int) else None

    def get_bound_shared_set(self) -> Optional[str]:
        """Returns the shared channel group name if bound to one, else None."""
        mode, val = self.get_channel_mode()
        return val if mode == self.MODE_SHARED_SET else None

    def get_channel_mode(self) -> Tuple[str, Any]:
        """Returns (mode, value) tuple for the current channel dropdown selection."""
        data = self.combo_channel.currentData()
        if data is not None and isinstance(data, tuple) and len(data) == 2:
            return data
        return (self.MODE_FOLLOW_GLOBAL, None)

    def is_multichannel(self) -> bool:
        """Returns True if multi-channel display / integration is enabled."""
        return self.chk_multichannel.isChecked()

    def get_selected_channels(self) -> List[str]:
        """
        Returns the resolved list of channels selected for this component.
        Handles Auto/Global, Unit Assigned, Unit Detected, Predefined Channel Groups, and Single Channels.
        """
        if not self.state:
            return []

        mode, val = self.get_channel_mode()
        avail = self.state.get_available_channels()

        if mode == self.MODE_FOLLOW_GLOBAL:
            global_name = (
                getattr(self.state.analog_signal, "name", "")
                if self.state.analog_signal is not None
                else (avail[0] if avail else "")
            )
            if self.is_multichannel():
                # Include bound unit's (or active candidate's) neighbors or nearby channels
                u_chans = self._get_target_unit_channels()
                res = [global_name] if global_name else []
                for c in u_chans:
                    if c and c not in res:
                        res.append(c)
                return res or avail[:4]
            return [global_name] if global_name else (avail[:1] if avail else [])

        elif mode == self.MODE_FOLLOW_LIVE:
            live_primary = (
                getattr(self.state.analog_signal, "name", "")
                if self.state.analog_signal is not None
                else ""
            )
            live_aux = list(getattr(self.state, "_live_aux_erp_buffers", {}).keys())
            if not live_primary and live_aux:
                live_primary = live_aux[0]
            if not live_primary and avail:
                live_primary = avail[0]

            if self.is_multichannel():
                res = [live_primary] if live_primary else []
                for c in live_aux:
                    if c and c not in res:
                        res.append(c)
                return res or avail[:4]
            return [live_primary] if live_primary else (avail[:1] if avail else [])

        elif mode == self.MODE_FOLLOW_UNIT:
            u_chans = self._get_target_unit_channels()
            if not u_chans and avail:
                u_chans = [avail[0]]
            return u_chans if self.is_multichannel() else u_chans[:1]

        elif mode == self.MODE_UNIT_DETECTED:
            cand = self._get_active_candidate()
            if cand is not None:
                det_chans = self._get_target_unit_channels()
            else:
                u_idx = self.get_target_unit_idx()
                det_chans = (
                    self.state.get_unit_detected_channels(u_idx)
                    if hasattr(self.state, "get_unit_detected_channels")
                    else (self.state.get_unit_channels(u_idx) if hasattr(self.state, "get_unit_channels") else [])
                )
            if not det_chans and avail:
                det_chans = [avail[0]]
            return det_chans if self.is_multichannel() else det_chans[:1]

        elif mode == self.MODE_GROUP:
            g_chans = self.state.get_channel_group(val) if hasattr(self.state, "get_channel_group") else []
            if not g_chans and hasattr(self.state, "get_all_channel_groups"):
                all_g = self.state.get_all_channel_groups()
                g_chans = all_g.get(val, [])
            return g_chans if self.is_multichannel() else g_chans[:1]

        elif mode == self.MODE_SHARED_SET:
            s = self.state.get_shared_channel_set(val) if hasattr(self.state, "get_shared_channel_set") else {}
            chans = s.get("channels", [])
            if not chans and avail:
                chans = avail[:4] if len(avail) >= 4 else avail
            return chans if self.is_multichannel() else chans[:1]

        elif mode == self.MODE_SINGLE:
            ch = str(val)
            if self.is_multichannel():
                # If multi-ch is checked on a single channel, include unit neighbors
                u_chans = self._get_target_unit_channels()
                res = [ch]
                for c in u_chans:
                    if c != ch and c not in res:
                        res.append(c)
                return res
            return [ch]

        return avail[:1] if avail else []

    def get_primary_channel(self) -> str:
        """Returns the primary active channel name for this component."""
        chans = self.get_selected_channels()
        if chans:
            return chans[0]
        if self.state and self.state.analog_signal is not None and getattr(self.state.analog_signal, "name", ""):
            return self.state.analog_signal.name
        avail = self.state.get_available_channels() if self.state else []
        return avail[0] if avail else ""

    def get_title_summary(self) -> str:
        """Returns a concise summary string suitable for window / dock titles."""
        cand = self._get_active_candidate()
        if cand is not None:
            unit_str = f"Candidate: {cand.name}"
        else:
            u_idx = self.get_target_unit_idx()
            unit_str = f"Unit {u_idx}"
            if self.state and 0 <= u_idx < len(self.state.spike_groups):
                u_name = getattr(self.state.spike_groups[u_idx].event, "name", "")
                if u_name:
                    unit_str = f"Unit {u_idx}: {u_name}"
            if not self.is_unit_locked():
                unit_str = "(Active Unit)"

        chans = self.get_selected_channels()
        if not chans:
            chan_str = "no chan"
        elif len(chans) == 1:
            chan_str = chans[0]
        elif len(chans) <= 4:
            chan_str = ", ".join(chans)
        else:
            chan_str = f"{len(chans)} ch: {chans[0]}..{chans[-1]}"

        return f"[{unit_str}] ({chan_str})"

    def bind_to_unit(self, unit_idx: Optional[int]):
        """Programmatically locks this component to the specified unit (or None for active unit)."""
        if self.get_bound_unit() == unit_idx:
            return
        idx = self.find_unit_data_index(unit_idx)
        if idx >= 0 and self.combo_unit.currentIndex() != idx:
            self.combo_unit.setCurrentIndex(idx)

    def bind_to_channels(self, channels: List[str]):
        """Programmatically sets the channel list or assigns it to the bound unit."""
        if not channels or not self.state:
            return
        if len(channels) == 1:
            idx = self.find_channel_data_index(self.MODE_SINGLE, channels[0])
            if idx >= 0:
                self.combo_channel.setCurrentIndex(idx)
        else:
            # Set on bound unit or create temporary group
            u_idx = self.get_target_unit_idx()
            self.state.set_unit_channels(u_idx, channels)
            self.set_channel_mode_unit()

    def bind_to_channel(self, channel: str):
        """Programmatically select a single channel."""
        self.bind_to_channels([str(channel)])

    def bind_to_group(self, group_name: str):
        """Programmatically select a saved channel group."""
        idx = self.find_channel_data_index(self.MODE_GROUP, group_name)
        if idx >= 0:
            self.combo_channel.setCurrentIndex(idx)

    def bind_to_shared_set(self, set_name: str = "Shared Group A"):
        """Locks channel selection to a shared channel set and enables multi-channel display."""
        idx = self.find_channel_data_index(self.MODE_SHARED_SET, set_name)
        if idx >= 0:
            self.combo_channel.setCurrentIndex(idx)
        self.chk_multichannel.setChecked(True)
        self.bindingChanged.emit()

    def set_channel_mode_unit(self):
        """Sets channel selection to 'Unit Assigned Channels'."""
        idx = self.find_channel_data_index(self.MODE_FOLLOW_UNIT)
        if idx >= 0:
            self.combo_channel.setCurrentIndex(idx)
            self.chk_multichannel.setChecked(True)

    def set_channel_mode_unit_detected(self):
        """Sets channel selection to 'Unit Detected Channels'."""
        idx = self.find_channel_data_index(self.MODE_UNIT_DETECTED)
        if idx >= 0:
            self.combo_channel.setCurrentIndex(idx)
            self.chk_multichannel.setChecked(True)

    def set_channel_mode_global(self):
        """Sets channel selection to 'Auto (Active Channel)'."""
        idx = self.find_channel_data_index(self.MODE_FOLLOW_GLOBAL)
        if idx >= 0:
            self.combo_channel.setCurrentIndex(idx)

    def set_channel_mode_live(self):
        """Sets channel selection to 'Auto (Live Stream Input)'."""
        idx = self.find_channel_data_index(self.MODE_FOLLOW_LIVE)
        if idx >= 0:
            self.combo_channel.setCurrentIndex(idx)

    def shift_group_by_span(self, direction: int = 1):
        """Shifts channel selection by the span (number of selected channels) in the given direction (+1 or -1)."""
        chans = self.get_selected_channels()
        span = len(chans) if chans else 1
        self.shift_group(span * direction)

    def shift_group(self, step: int):
        """Shifts the current channel group or bound unit's channels along recording channels."""
        if not self.state:
            return
        mode, val = self.get_channel_mode()
        if mode == self.MODE_SHARED_SET:
            if hasattr(self.state, "shift_shared_channels"):
                self.state.shift_shared_channels(val, step=step)
            return

        current = self.get_selected_channels()
        if not current:
            return
        shifted = self.state.shift_channels(current, step=step)
        if not shifted:
            return

        # If bound to unit or in unit channel mode, update unit's channels
        u_idx = self.get_target_unit_idx()
        if mode == self.MODE_FOLLOW_UNIT or self.is_unit_locked():
            self.state.set_unit_channels(u_idx, shifted)
        elif len(shifted) == 1:
            idx = self.find_channel_data_index(self.MODE_SINGLE, shifted[0])
            if idx >= 0:
                self.combo_channel.setCurrentIndex(idx)
        else:
            group_name = f"Shifted ({len(shifted)} ch: {shifted[0]}..{shifted[-1]})"
            self.state.add_channel_group(group_name, shifted)
            idx = self.find_channel_data_index(self.MODE_GROUP, group_name)
            if idx >= 0:
                self.combo_channel.setCurrentIndex(idx)

        self.bindingChanged.emit()

    def open_channel_group_dialog(self):
        """Opens the interactive Channel Group Manager dialog."""
        u_idx = self.get_target_unit_idx() if self.is_unit_locked() else None
        dlg = ChannelGroupDialog(
            parent=self,
            state=self.state,
            initial_channels=self.get_selected_channels(),
            unit_idx=u_idx,
        )
        if dlg.exec() == QDialog.Accepted:
            selected = dlg.get_selected_channels()
            if selected:
                if self.is_unit_locked():
                    self.state.set_unit_channels(self.get_target_unit_idx(), selected)
                    self.set_channel_mode_unit()
                elif len(selected) == 1:
                    idx = self.find_channel_data_index(self.MODE_SINGLE, selected[0])
                    if idx >= 0:
                        self.combo_channel.setCurrentIndex(idx)
                else:
                    g_name = f"Custom ({len(selected)} ch: {selected[0]}..{selected[-1]})"
                    self.state.add_channel_group(g_name, selected)
                    idx = self.find_channel_data_index(self.MODE_GROUP, g_name)
                    if idx >= 0:
                        self.combo_channel.setCurrentIndex(idx)
                self.bindingChanged.emit()

    def quick_select_tetrode(self):
        """Selects 4 consecutive channels starting from current primary channel."""
        avail = self.state.get_available_channels() if self.state else []
        if not avail:
            return
        primary = self.get_primary_channel()
        start_i = avail.index(primary) if primary in avail else 0
        tetrode = avail[start_i : min(start_i + 4, len(avail))]
        if len(tetrode) < 4 and len(avail) >= 4:
            tetrode = avail[max(0, len(avail) - 4) :]
        if self.is_unit_locked():
            self.state.set_unit_channels(self.get_target_unit_idx(), tetrode)
            self.set_channel_mode_unit()
        else:
            g_name = f"Tetrode ({len(tetrode)} ch: {tetrode[0]}..{tetrode[-1]})"
            self.state.add_channel_group(g_name, tetrode)
            self.refresh_channels()
            idx = self.find_channel_data_index(self.MODE_GROUP, g_name)
            if idx >= 0:
                self.combo_channel.setCurrentIndex(idx)
            self.chk_multichannel.setChecked(True)
        self.bindingChanged.emit()

    def assign_group_to_unit(self):
        """Assigns the currently selected channels to the bound unit."""
        if not self.state:
            return
        u_idx = self.get_target_unit_idx()
        chans = self.get_selected_channels()
        if chans:
            self.state.set_unit_channels(u_idx, chans)
            self.set_channel_mode_unit()
            self.bindingChanged.emit()

    def save_group_preset(self):
        """Prompts for a name and saves the current channel group."""
        chans = self.get_selected_channels()
        if not chans or not self.state:
            return
        default_name = f"Preset ({len(chans)} ch: {chans[0]}..{chans[-1]})"
        if QApplication.instance() and QApplication.instance().platformName() == "offscreen":
            name, ok = default_name, True
        else:
            name, ok = QInputDialog.getText(self, "Save Preset", "Channel Group Name:", text=default_name)
        if ok and name.strip():
            self.state.add_channel_group(name.strip(), chans)
            self.refresh_channels()
            idx = self.find_channel_data_index(self.MODE_GROUP, name.strip())
            if idx >= 0:
                self.combo_channel.setCurrentIndex(idx)

    def auto_detect_unit_channels(self):
        """Auto-detects the best channels for the bound unit based on waveform footprint."""
        u_idx = self.get_target_unit_idx()
        if not self.state or u_idx >= len(self.state.spike_groups):
            return
        if hasattr(self.state, "auto_assign_unit_detected_channels"):
            self.state.auto_assign_unit_detected_channels(u_idx)
        else:
            sg = self.state.spike_groups[u_idx]
            from .UnitFootprintView import UnitFootprintView

            temp_view = UnitFootprintView(state=self.state)
            temp_view.auto_detect_unit_channels(sg=sg)
        self.refresh_units()
        self.set_channel_mode_unit()
        self.bindingChanged.emit()

    # Settings persistence

    def get_settings(self) -> dict:
        return {
            "unit_binding": self.combo_unit.currentData(),
            "channel_mode": self.combo_channel.currentData(),
            "multichannel": self.chk_multichannel.isChecked(),
            "follow_live_events": self.is_following_live_events(),
        }

    def set_settings(self, settings: dict):
        if not settings:
            return
        self._block_updates = True
        if "unit_binding" in settings:
            idx = self.find_unit_data_index(settings["unit_binding"])
            if idx >= 0:
                self.combo_unit.setCurrentIndex(idx)
        if "channel_mode" in settings:
            m = settings["channel_mode"]
            if isinstance(m, (tuple, list)) and len(m) == 2:
                idx = self.find_channel_data_index(m[0], m[1])
                if idx >= 0:
                    self.combo_channel.setCurrentIndex(idx)
        if "multichannel" in settings:
            self.chk_multichannel.setChecked(bool(settings["multichannel"]))
        if "follow_live_events" in settings:
            self.set_follow_live_events(bool(settings["follow_live_events"]))
        self._block_updates = False
        self.bindingChanged.emit()
