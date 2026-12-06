from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QSignalBlocker, Qt, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .AlgorithmEditorDialog import AlgorithmEditorDialog
from .candidate_detection import CandidateScanConfig
from .dsp.pipeline import (
    DetectionAlgorithm,
    ProposalAssignment,
    default_algorithms,
)
from .ViewerState import ViewerState

PROPOSAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "Balanced (Default)": {
        "proposal_assignments": [
            {
                "algorithm_id": "balanced_zscore_template",
                "channel_scope": "active",
                "channels": [],
                "enabled": True,
            }
        ],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "max_candidates": 8,
        "max_per_channel": 3,
        "merge_tolerance_ms": 1.0,
        "accepted_overlap_suppress": 0.6,
        "reactivation_score_margin": 0.15,
        "live_scan_window_sweeps": 40,
        "recency_window_sweeps": 10,
        "scan_interval_ms": 2000,
        "review_quiet_ms": 2000,
        "max_scan_sweeps": 20000,
    },
    "ADS / Drift Tracking (C-Fibre)": {
        "proposal_assignments": [
            {
                "algorithm_id": "ads_c_fibre",
                "channel_scope": "active",
                "channels": [],
                "enabled": True,
            }
        ],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "max_candidates": 10,
        "max_per_channel": 4,
        "merge_tolerance_ms": 1.25,
        "accepted_overlap_suppress": 0.6,
        "reactivation_score_margin": 0.12,
    },
    "Fast Peak Only (High-SNR)": {
        "proposal_assignments": [
            {
                "algorithm_id": "fast_peak_latency",
                "channel_scope": "active",
                "channels": [],
                "enabled": True,
            }
        ],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "max_candidates": 6,
        "max_per_channel": 2,
        "merge_tolerance_ms": 0.75,
        "accepted_overlap_suppress": 0.5,
        "reactivation_score_margin": 0.20,
    },
    "Wavelet Denoised": {
        "proposal_assignments": [
            {
                "algorithm_id": "wavelet_template",
                "channel_scope": "active",
                "channels": [],
                "enabled": True,
            }
        ],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "max_candidates": 8,
        "max_per_channel": 3,
        "merge_tolerance_ms": 1.0,
    },
    "Multi-Algorithm Ensemble (Z-Score + Wavelet)": {
        "proposal_assignments": [
            {
                "algorithm_id": "balanced_zscore_template",
                "channel_scope": "active",
                "channels": [],
                "enabled": True,
            },
            {
                "algorithm_id": "wavelet_template",
                "channel_scope": "active",
                "channels": [],
                "enabled": True,
            },
        ],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "max_candidates": 10,
        "max_per_channel": 4,
        "merge_tolerance_ms": 1.2,
    },
    "Template Matched Filter": {
        "proposal_assignments": [
            {
                "algorithm_id": "template_matched_filter",
                "channel_scope": "active",
                "channels": [],
                "enabled": True,
            }
        ],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "max_candidates": 8,
        "max_per_channel": 3,
        "merge_tolerance_ms": 1.0,
    },
}


class _CollapsibleSection(QWidget):
    """Compact disclosure section that stays collapsed until clicked."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        parent: Optional[QWidget] = None,
        expanded: bool = False,
    ) -> None:
        super().__init__(parent)
        self._base_title = str(title)
        self._subtitle = str(subtitle)
        self._badge = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(4)

        self.toggle_button = QPushButton(self)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(bool(expanded))
        self.toggle_button.setFlat(True)
        self.toggle_button.setCursor(Qt.PointingHandCursor)
        self.toggle_button.setStyleSheet(
            "QPushButton { text-align: left; font-weight: 600; color: #1e293b; "
            "background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 4px; "
            "padding: 5px 8px; } "
            "QPushButton:hover { background: #e2e8f0; }"
        )
        self.toggle_button.toggled.connect(self._on_toggled)
        outer.addWidget(self.toggle_button)

        self.content = QWidget(self)
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(6, 4, 2, 4)
        self.content_layout.setSpacing(6)
        self.content.setVisible(bool(expanded))
        outer.addWidget(self.content)

        self._update_header_text()

    def set_badge(self, badge: str) -> None:
        self._badge = str(badge or "")
        self._update_header_text()

    def set_expanded(self, expanded: bool) -> None:
        self.toggle_button.setChecked(bool(expanded))

    def is_expanded(self) -> bool:
        return bool(self.toggle_button.isChecked())

    def _on_toggled(self, checked: bool) -> None:
        self.content.setVisible(bool(checked))
        self._update_header_text()

    def _update_header_text(self) -> None:
        arrow = "▾" if self.toggle_button.isChecked() else "▸"
        parts = [f"{arrow} {self._base_title}"]
        if self._badge:
            parts.append(self._badge)
        elif self._subtitle and not self.toggle_button.isChecked():
            parts.append(f"— {self._subtitle}")
        self.toggle_button.setText(" ".join(parts))


class SpikeProposalConfigView(QWidget):
    """Focused panel for running and configuring automatic spike proposals.

    Proposals are driven by assigning one or more reusable
    :class:`~spikespy.dsp.pipeline.DetectionAlgorithm` pipelines (including
    duplicates) to active channels, all channels, channel groups, or individual
    channels.  Individual algorithm steps and parameters are configured in
    :class:`~spikespy.AlgorithmEditorDialog.AlgorithmEditorDialog`.
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        state: Optional[ViewerState] = None,
    ) -> None:
        super().__init__(parent)
        self.state: Optional[ViewerState] = None
        self._syncing: bool = False
        self._scanning: bool = False
        self._state_connections: List[tuple] = []
        self._proposal_assignments: List[ProposalAssignment] = []

        self.setWindowTitle("Spike Proposal Config")

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        # ------------------------------------------------------------------
        # Top Preset & Action Bar
        # ------------------------------------------------------------------
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(QLabel("Profile:", self))
        self.combo_preset = QComboBox(self)
        for name in PROPOSAL_PRESETS:
            self.combo_preset.addItem(name, name)
        self.combo_preset.currentTextChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self.combo_preset, 1)

        self.btn_save_preset = QPushButton("Save…", self)
        self.btn_save_preset.setToolTip(
            "Save the current algorithm assignments and proposal settings as a reusable profile"
        )
        self.btn_save_preset.clicked.connect(self._on_save_preset_clicked)
        preset_row.addWidget(self.btn_save_preset)

        self.btn_delete_preset = QPushButton("Delete", self)
        self.btn_delete_preset.setToolTip("Delete the selected user-saved profile")
        self.btn_delete_preset.setEnabled(False)
        self.btn_delete_preset.clicked.connect(self._on_delete_preset_clicked)
        preset_row.addWidget(self.btn_delete_preset)
        root_layout.addLayout(preset_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.btn_scan_now = QPushButton("🔍 Scan Now", self)
        self.btn_scan_now.setToolTip("Run a candidate spike proposal scan now")
        self.btn_scan_now.clicked.connect(lambda: self.trigger_scan())
        action_row.addWidget(self.btn_scan_now)

        self.chk_auto_scan = QCheckBox("📡 Live Auto-Scan", self)
        self.chk_auto_scan.setToolTip(
            "Periodically run candidate search on recent sweeps while streaming"
        )
        self.chk_auto_scan.toggled.connect(self._on_auto_scan_toggled)
        action_row.addWidget(self.chk_auto_scan)

        self.btn_rescan_discarded = QPushButton("↺ Rescan Discarded", self)
        self.btn_rescan_discarded.setToolTip(
            "Re-evaluate previously discarded candidates in the next scan"
        )
        self.btn_rescan_discarded.clicked.connect(self._on_rescan_discarded_clicked)
        action_row.addWidget(self.btn_rescan_discarded)

        self.btn_clear_candidates = QPushButton("✕ Clear", self)
        self.btn_clear_candidates.setToolTip("Clear all candidate proposals")
        self.btn_clear_candidates.clicked.connect(self._on_clear_candidates_clicked)
        action_row.addWidget(self.btn_clear_candidates)
        action_row.addStretch(1)
        root_layout.addLayout(action_row)

        self.lbl_scan_status = QLabel("Pending: 0 | Dormant: 0 | Discarded: 0", self)
        self.lbl_scan_status.setStyleSheet("color: #334155; font-size: 11px;")
        root_layout.addWidget(self.lbl_scan_status)

        # ------------------------------------------------------------------
        # Proposed Candidates Triage List
        # ------------------------------------------------------------------
        self.grp_candidates_preview = QGroupBox(
            "Proposed Candidates (Click to Inspect as Current Unit)", self
        )
        cand_layout = QVBoxLayout(self.grp_candidates_preview)
        cand_layout.setContentsMargins(8, 8, 8, 8)
        cand_layout.setSpacing(6)

        self.list_candidates = QListWidget(self.grp_candidates_preview)
        self.list_candidates.setMinimumHeight(90)
        self.list_candidates.setMaximumHeight(170)
        self.list_candidates.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        self.list_candidates.setToolTip(
            "Click a candidate to display it as the current unit across all views. Press Delete to discard."
        )
        self.list_candidates.currentItemChanged.connect(
            self._on_candidate_item_selected
        )
        self.list_candidates.itemClicked.connect(self._on_candidate_item_clicked)
        cand_layout.addWidget(self.list_candidates)

        self.lbl_candidate_reason = QLabel("", self.grp_candidates_preview)
        self.lbl_candidate_reason.setWordWrap(True)
        self.lbl_candidate_reason.setStyleSheet(
            "color: #334155; background: #fffbeb; border: 1px solid #fde68a; "
            "border-radius: 4px; padding: 4px 6px; font-size: 11px;"
        )
        self.lbl_candidate_reason.setVisible(False)
        cand_layout.addWidget(self.lbl_candidate_reason)

        self._shortcut_delete_candidate = QShortcut(
            QKeySequence(Qt.Key_Delete), self.list_candidates
        )
        self._shortcut_delete_candidate.setContext(Qt.WidgetWithChildrenShortcut)
        self._shortcut_delete_candidate.activated.connect(
            self._on_discard_selected_clicked
        )
        self._shortcut_backspace_candidate = QShortcut(
            QKeySequence(Qt.Key_Backspace), self.list_candidates
        )
        self._shortcut_backspace_candidate.setContext(Qt.WidgetWithChildrenShortcut)
        self._shortcut_backspace_candidate.activated.connect(
            self._on_discard_selected_clicked
        )

        triage_row = QHBoxLayout()
        triage_row.setSpacing(6)
        self.btn_accept_candidate = QPushButton(
            "✓ Accept", self.grp_candidates_preview
        )
        self.btn_accept_candidate.setToolTip("Promote the selected proposal into a tracked unit")
        self.btn_accept_candidate.clicked.connect(self._on_accept_selected_clicked)
        self.btn_accept_and_curate = QPushButton(
            "✓ Accept && Curate", self.grp_candidates_preview
        )
        self.btn_accept_and_curate.setToolTip(
            "Accept the selected proposal as a live unit and open Unit Curation to review outliers and missed spikes"
        )
        self.btn_accept_and_curate.clicked.connect(self._on_accept_and_curate_clicked)
        self.btn_discard_candidate = QPushButton(
            "✕ Discard", self.grp_candidates_preview
        )
        self.btn_discard_candidate.clicked.connect(self._on_discard_selected_clicked)
        self.btn_tweak_algorithm = QPushButton(
            "⚙ Tweak && Rescan", self.grp_candidates_preview
        )
        self.btn_tweak_algorithm.setToolTip(
            "Edit the algorithm behind the selected proposal (or active assignment) and re-run the scan"
        )
        self.btn_tweak_algorithm.clicked.connect(self._on_tweak_algorithm_clicked)
        triage_row.addWidget(self.btn_accept_candidate)
        triage_row.addWidget(self.btn_accept_and_curate)
        triage_row.addWidget(self.btn_discard_candidate)
        triage_row.addWidget(self.btn_tweak_algorithm)
        triage_row.addStretch(1)
        self.chk_show_existing_overlaps = QCheckBox(
            "Show existing matches", self.grp_candidates_preview
        )
        self.chk_show_existing_overlaps.setToolTip(
            "Keep proposals that overlap existing tracked units visible (useful for validating algorithms)"
        )
        self.chk_show_existing_overlaps.toggled.connect(
            self._on_config_control_changed
        )
        triage_row.addWidget(self.chk_show_existing_overlaps)
        cand_layout.addLayout(triage_row)
        root_layout.addWidget(self.grp_candidates_preview)

        # ------------------------------------------------------------------
        # Scrollable Body: Algorithms Table + Ensemble/Limits + Live Timing
        # ------------------------------------------------------------------
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll_content = QWidget(scroll)
        body_layout = QVBoxLayout(scroll_content)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(6)

        # 1. Detection Algorithms & Channel Scopes (Primary Configuration)
        self.grp_algorithms = QGroupBox("Detection Algorithms", scroll_content)
        algo_layout = QVBoxLayout(self.grp_algorithms)
        algo_layout.setContentsMargins(8, 8, 8, 8)
        algo_layout.setSpacing(6)

        algo_btn_row = QHBoxLayout()
        algo_btn_row.setSpacing(6)
        self.btn_add_assignment = QPushButton("+ Add", self.grp_algorithms)
        self.btn_add_assignment.setToolTip(
            "Assign a configured detection algorithm to a channel or channel group"
        )
        self.btn_add_assignment.clicked.connect(self._on_add_assignment_clicked)
        algo_btn_row.addWidget(self.btn_add_assignment)

        self.btn_dup_assignment = QPushButton("Duplicate", self.grp_algorithms)
        self.btn_dup_assignment.setToolTip(
            "Duplicate the selected row (e.g. to run the same algorithm on another channel or group)"
        )
        self.btn_dup_assignment.clicked.connect(self._on_dup_assignment_clicked)
        algo_btn_row.addWidget(self.btn_dup_assignment)

        self.btn_remove_assignment = QPushButton("Remove", self.grp_algorithms)
        self.btn_remove_assignment.setToolTip("Remove the selected algorithm assignment")
        self.btn_remove_assignment.clicked.connect(self._on_remove_assignment_clicked)
        algo_btn_row.addWidget(self.btn_remove_assignment)

        algo_btn_row.addStretch(1)

        self.btn_manage_algorithms = QPushButton(
            "⚙ Manage Algorithms…", self.grp_algorithms
        )
        self.btn_manage_algorithms.setToolTip(
            "Create, edit, import/export, or reorder steps in spike detection algorithms"
        )
        self.btn_manage_algorithms.clicked.connect(self._on_manage_algorithms_clicked)
        algo_btn_row.addWidget(self.btn_manage_algorithms)
        algo_layout.addLayout(algo_btn_row)

        self.table_assignments = QTableWidget(0, 4, self.grp_algorithms)
        self.table_assignments.setHorizontalHeaderLabels(
            ["On", "Algorithm", "Scope", "Pipeline"]
        )
        self.table_assignments.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_assignments.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table_assignments.verticalHeader().setVisible(False)
        self.table_assignments.setMinimumHeight(100)
        self.table_assignments.setMaximumHeight(220)
        hdr = self.table_assignments.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table_assignments.setColumnWidth(1, 185)
        self.table_assignments.setColumnWidth(2, 130)
        algo_layout.addWidget(self.table_assignments)

        body_layout.addWidget(self.grp_algorithms)

        # 2. Ensemble & Limits (Collapsed by default)
        self.sec_limits = _CollapsibleSection(
            "Ensemble & Candidate Limits",
            subtitle="agreement, cross-channel merge & caps",
            parent=scroll_content,
            expanded=False,
        )
        lim_w = self.sec_limits.content
        lim_form = QFormLayout()
        lim_form.setContentsMargins(0, 0, 0, 0)
        lim_form.setSpacing(4)

        self.spin_min_rule_agreement = QSpinBox(lim_w)
        self.spin_min_rule_agreement.setRange(1, 20)
        self.spin_min_rule_agreement.setValue(1)
        self.spin_min_rule_agreement.setToolTip(
            "Minimum number of active algorithm assignments that must agree to propose a unit."
        )
        self.spin_min_rule_agreement.valueChanged.connect(self._on_config_control_changed)
        lim_form.addRow("Min Algorithm Agreement:", self.spin_min_rule_agreement)

        self.chk_harmonize_across_channels = QCheckBox(
            "Harmonize across channels", lim_w
        )
        self.chk_harmonize_across_channels.setToolTip(
            "Merge simultaneous detections across channels into one multi-channel proposal."
        )
        self.chk_harmonize_across_channels.toggled.connect(self._on_config_control_changed)
        lim_form.addRow(self.chk_harmonize_across_channels)

        self.spin_max_candidates = QSpinBox(lim_w)
        self.spin_max_candidates.setRange(1, 100)
        self.spin_max_candidates.setValue(8)
        self.spin_max_candidates.valueChanged.connect(self._on_config_control_changed)
        lim_form.addRow("Max Pending Candidates:", self.spin_max_candidates)

        self.spin_max_per_channel = QSpinBox(lim_w)
        self.spin_max_per_channel.setRange(1, 50)
        self.spin_max_per_channel.setValue(3)
        self.spin_max_per_channel.valueChanged.connect(self._on_config_control_changed)
        lim_form.addRow("Max Per Channel:", self.spin_max_per_channel)

        self.spin_merge_tolerance_ms = QDoubleSpinBox(lim_w)
        self.spin_merge_tolerance_ms.setRange(0.1, 50.0)
        self.spin_merge_tolerance_ms.setDecimals(2)
        self.spin_merge_tolerance_ms.setSingleStep(0.25)
        self.spin_merge_tolerance_ms.setSuffix(" ms")
        self.spin_merge_tolerance_ms.setValue(1.0)
        self.spin_merge_tolerance_ms.valueChanged.connect(self._on_config_control_changed)
        lim_form.addRow("Merge Tolerance:", self.spin_merge_tolerance_ms)

        self.spin_overlap_suppress = QDoubleSpinBox(lim_w)
        self.spin_overlap_suppress.setRange(0.05, 1.0)
        self.spin_overlap_suppress.setDecimals(2)
        self.spin_overlap_suppress.setSingleStep(0.05)
        self.spin_overlap_suppress.setValue(0.6)
        self.spin_overlap_suppress.valueChanged.connect(self._on_config_control_changed)
        lim_form.addRow("Accepted Overlap Suppress:", self.spin_overlap_suppress)

        self.spin_reactivation_margin = QDoubleSpinBox(lim_w)
        self.spin_reactivation_margin.setRange(0.0, 1.0)
        self.spin_reactivation_margin.setDecimals(2)
        self.spin_reactivation_margin.setSingleStep(0.05)
        self.spin_reactivation_margin.setValue(0.15)
        self.spin_reactivation_margin.valueChanged.connect(self._on_config_control_changed)
        lim_form.addRow("Reactivation Score Margin:", self.spin_reactivation_margin)

        self.spin_recency_sweeps = QSpinBox(lim_w)
        self.spin_recency_sweeps.setRange(1, 500)
        self.spin_recency_sweeps.setValue(10)
        self.spin_recency_sweeps.valueChanged.connect(self._on_config_control_changed)
        lim_form.addRow("Recency Window (sweeps):", self.spin_recency_sweeps)

        self.spin_max_scan_sweeps = QSpinBox(lim_w)
        self.spin_max_scan_sweeps.setRange(50, 200000)
        self.spin_max_scan_sweeps.setSingleStep(1000)
        self.spin_max_scan_sweeps.setValue(20000)
        self.spin_max_scan_sweeps.valueChanged.connect(self._on_config_control_changed)
        lim_form.addRow("Max Offline Sweeps:", self.spin_max_scan_sweeps)

        self.sec_limits.content_layout.addLayout(lim_form)
        body_layout.addWidget(self.sec_limits)

        # 3. Live Scan Timing (Collapsed by default; hidden in offline mode)
        self.sec_live_timing = _CollapsibleSection(
            "Live Scan Timing",
            subtitle="live window & scan cadence",
            parent=scroll_content,
            expanded=False,
        )
        self.grp_live_cadence = self.sec_live_timing
        live_w = self.sec_live_timing.content
        live_form = QFormLayout()
        live_form.setContentsMargins(0, 0, 0, 0)
        live_form.setSpacing(4)

        self.spin_live_window_sweeps = QSpinBox(live_w)
        self.spin_live_window_sweeps.setRange(5, 5000)
        self.spin_live_window_sweeps.setValue(40)
        self.spin_live_window_sweeps.valueChanged.connect(self._on_config_control_changed)
        live_form.addRow("Live Scan Window (sweeps):", self.spin_live_window_sweeps)

        self.spin_scan_interval_ms = QSpinBox(live_w)
        self.spin_scan_interval_ms.setRange(200, 60000)
        self.spin_scan_interval_ms.setSingleStep(250)
        self.spin_scan_interval_ms.setSuffix(" ms")
        self.spin_scan_interval_ms.setValue(2000)
        self.spin_scan_interval_ms.valueChanged.connect(self._on_config_control_changed)
        live_form.addRow("Live Scan Interval:", self.spin_scan_interval_ms)

        self.spin_review_quiet_ms = QSpinBox(live_w)
        self.spin_review_quiet_ms.setRange(0, 30000)
        self.spin_review_quiet_ms.setSingleStep(250)
        self.spin_review_quiet_ms.setSuffix(" ms")
        self.spin_review_quiet_ms.setValue(2000)
        self.spin_review_quiet_ms.valueChanged.connect(self._on_config_control_changed)
        live_form.addRow("Review Quiet Delay:", self.spin_review_quiet_ms)

        self.sec_live_timing.content_layout.addLayout(live_form)
        body_layout.addWidget(self.sec_live_timing)

        body_layout.addStretch(1)
        scroll.setWidget(scroll_content)
        root_layout.addWidget(scroll, 1)

        if state is not None:
            self.set_state(state)
        else:
            self.sync_from_state()

    # ------------------------------------------------------------------
    # State lifecycle
    # ------------------------------------------------------------------
    def unset_connections(self) -> None:
        for sig, slot in list(getattr(self, "_state_connections", [])):
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._state_connections.clear()

    def closeEvent(self, event) -> None:
        self.unset_connections()
        super().closeEvent(event)

    def set_state(self, state: Optional[ViewerState]) -> None:
        self.unset_connections()
        self.state = state
        if self.state is not None:
            # Ensure a default assignment is present on fresh state so Scan Now
            # immediately uses the composable DetectionAlgorithm pipeline.
            if not getattr(self.state.candidate_config, "proposal_assignments", None):
                algos = self._available_algorithms()
                default_id = algos[0].id if algos else "balanced_zscore_template"
                self.state.candidate_config.proposal_assignments = [
                    ProposalAssignment(algorithm_id=default_id, channel_scope="active")
                ]

            mappings = [
                ("onCandidateConfigChanged", self._on_state_config_changed),
                ("onCandidatesChanged", self._on_candidates_changed),
                ("onCandidateSelectionChanged", self._on_candidate_selection_changed),
                ("onCandidateScanStateChanged", self._on_scan_state_changed),
                ("onStreamStateChanged", self._on_stream_state_changed),
                ("onOfflineModeChanged", self._update_offline_mode_ui),
                ("onLoadNewFile", self._on_channels_changed),
                ("onChannelChange", self._on_channels_changed),
                ("onChannelGroupsChanged", self._on_channels_changed),
                ("onAlgorithmLibraryChanged", self._on_algorithm_library_changed),
            ]
            for sig_name, slot in mappings:
                sig = getattr(self.state, sig_name, None)
                if sig is not None and hasattr(sig, "connect"):
                    try:
                        sig.connect(slot)
                        self._state_connections.append((sig, slot))
                    except (TypeError, RuntimeError):
                        pass
        self._refresh_preset_combo()
        self._update_offline_mode_ui()
        self.sync_from_state()

    def _update_offline_mode_ui(self, *args) -> None:
        offline = (
            bool(getattr(self.state, "offline_mode", False))
            if self.state is not None
            else False
        )
        show_live = not offline
        self.chk_auto_scan.setVisible(show_live)
        self.sec_live_timing.setVisible(show_live)

    # ------------------------------------------------------------------
    # State <-> UI Synchronization
    # ------------------------------------------------------------------
    def sync_from_state(self) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            cfg = (
                self.state.candidate_config
                if self.state is not None
                else CandidateScanConfig()
            )
            with QSignalBlocker(self.chk_auto_scan):
                self.chk_auto_scan.setChecked(
                    bool(getattr(self.state, "auto_scan_live", False))
                    if self.state is not None
                    else False
                )

            with QSignalBlocker(self.spin_min_rule_agreement):
                self.spin_min_rule_agreement.setValue(
                    max(1, int(getattr(cfg, "min_rule_agreement", 1) or 1))
                )
            with QSignalBlocker(self.chk_harmonize_across_channels):
                self.chk_harmonize_across_channels.setChecked(
                    bool(getattr(cfg, "harmonize_across_channels", False))
                )
            with QSignalBlocker(self.spin_max_candidates):
                self.spin_max_candidates.setValue(int(cfg.max_candidates))
            with QSignalBlocker(self.spin_max_per_channel):
                self.spin_max_per_channel.setValue(int(cfg.max_per_channel))
            with QSignalBlocker(self.spin_merge_tolerance_ms):
                self.spin_merge_tolerance_ms.setValue(float(cfg.merge_tolerance_ms))
            with QSignalBlocker(self.spin_overlap_suppress):
                self.spin_overlap_suppress.setValue(float(cfg.accepted_overlap_suppress))
            with QSignalBlocker(self.chk_show_existing_overlaps):
                self.chk_show_existing_overlaps.setChecked(
                    bool(getattr(cfg, "show_existing_overlaps", False))
                )
            with QSignalBlocker(self.spin_reactivation_margin):
                self.spin_reactivation_margin.setValue(
                    float(cfg.reactivation_score_margin)
                )
            with QSignalBlocker(self.spin_recency_sweeps):
                self.spin_recency_sweeps.setValue(int(cfg.recency_window_sweeps))
            with QSignalBlocker(self.spin_max_scan_sweeps):
                self.spin_max_scan_sweeps.setValue(int(cfg.max_scan_sweeps))
            with QSignalBlocker(self.spin_live_window_sweeps):
                self.spin_live_window_sweeps.setValue(int(cfg.live_scan_window_sweeps))
            with QSignalBlocker(self.spin_scan_interval_ms):
                self.spin_scan_interval_ms.setValue(int(cfg.scan_interval_ms))
            with QSignalBlocker(self.spin_review_quiet_ms):
                self.spin_review_quiet_ms.setValue(int(cfg.review_quiet_ms))

            self._proposal_assignments = [
                ProposalAssignment.from_dict(a)
                for a in (getattr(cfg, "proposal_assignments", None) or [])
            ]
            self._refresh_assignments_table()
            self._refresh_candidates_list()
            self._update_status_label()
        finally:
            self._syncing = False

    def _collect_config_kwargs(self) -> Dict[str, Any]:
        return {
            "proposal_assignments": [a.to_dict() for a in self._proposal_assignments],
            "min_rule_agreement": int(self.spin_min_rule_agreement.value()),
            "harmonize_across_channels": bool(
                self.chk_harmonize_across_channels.isChecked()
            ),
            "max_candidates": int(self.spin_max_candidates.value()),
            "max_per_channel": int(self.spin_max_per_channel.value()),
            "merge_tolerance_ms": float(self.spin_merge_tolerance_ms.value()),
            "accepted_overlap_suppress": float(self.spin_overlap_suppress.value()),
            "show_existing_overlaps": bool(
                self.chk_show_existing_overlaps.isChecked()
            ),
            "reactivation_score_margin": float(self.spin_reactivation_margin.value()),
            "recency_window_sweeps": int(self.spin_recency_sweeps.value()),
            "max_scan_sweeps": int(self.spin_max_scan_sweeps.value()),
            "live_scan_window_sweeps": int(self.spin_live_window_sweeps.value()),
            "scan_interval_ms": int(self.spin_scan_interval_ms.value()),
            "review_quiet_ms": int(self.spin_review_quiet_ms.value()),
        }

    def _push_config_to_state(self) -> None:
        if self.state is None:
            return
        kwargs = self._collect_config_kwargs()
        self._syncing = True
        try:
            self.state.update_candidate_config(**kwargs)
        finally:
            self._syncing = False

    # ------------------------------------------------------------------
    # Profiles / Presets (Built-in + User-Saved)
    # ------------------------------------------------------------------
    def _user_presets(self) -> Dict[str, Dict[str, Any]]:
        if self.state is not None and hasattr(self.state, "load_user_proposal_presets"):
            return self.state.load_user_proposal_presets()
        return {}

    def _refresh_preset_combo(self, select_name: Optional[str] = None) -> None:
        current = select_name or self.combo_preset.currentText()
        user_presets = self._user_presets()
        with QSignalBlocker(self.combo_preset):
            self.combo_preset.clear()
            for name in PROPOSAL_PRESETS:
                self.combo_preset.addItem(name, name)
            if user_presets:
                self.combo_preset.insertSeparator(self.combo_preset.count())
                for name in sorted(user_presets.keys()):
                    if name not in PROPOSAL_PRESETS:
                        self.combo_preset.addItem(name, name)
            idx = self.combo_preset.findText(current)
            if idx >= 0:
                self.combo_preset.setCurrentIndex(idx)
        self._update_delete_preset_button()

    def _update_delete_preset_button(self) -> None:
        name = self.combo_preset.currentText()
        is_user = name in self._user_presets() and name not in PROPOSAL_PRESETS
        self.btn_delete_preset.setEnabled(bool(is_user))

    def save_current_as_preset(self, name: str) -> bool:
        name = str(name or "").strip()
        if (
            not name
            or self.state is None
            or not hasattr(self.state, "save_user_proposal_preset")
        ):
            return False
        payload = self.get_settings()
        payload.pop("preset", None)
        ok = self.state.save_user_proposal_preset(name, payload)
        if ok:
            self._refresh_preset_combo(select_name=name)
        return ok

    def delete_user_preset(self, name: str) -> bool:
        name = str(name or "").strip()
        if (
            not name
            or self.state is None
            or not hasattr(self.state, "delete_user_proposal_preset")
        ):
            return False
        ok = self.state.delete_user_proposal_preset(name)
        if ok:
            self._refresh_preset_combo()
        return ok

    @Slot()
    def _on_save_preset_clicked(self) -> None:
        if self.state is None:
            return
        name, ok = QInputDialog.getText(self, "Save Proposal Profile", "Profile name:")
        if ok and name.strip():
            self.save_current_as_preset(name.strip())

    @Slot()
    def _on_delete_preset_clicked(self) -> None:
        name = self.combo_preset.currentText()
        if name and name not in PROPOSAL_PRESETS:
            self.delete_user_preset(name)

    def apply_preset(self, preset_name: str) -> None:
        preset = PROPOSAL_PRESETS.get(preset_name)
        is_user = False
        if preset is None:
            preset = self._user_presets().get(preset_name)
            is_user = preset is not None
        if preset is None:
            return
        with QSignalBlocker(self.combo_preset):
            idx = self.combo_preset.findText(preset_name)
            if idx >= 0:
                self.combo_preset.setCurrentIndex(idx)
        self._update_delete_preset_button()
        if self.state is not None:
            if is_user:
                self.set_settings({**preset, "preset": preset_name})
            else:
                self.state.update_candidate_config(**preset)
        else:
            self.sync_from_state()

    @Slot(str)
    def _on_preset_selected(self, preset_name: str) -> None:
        if not self._syncing:
            self.apply_preset(preset_name)

    # ------------------------------------------------------------------
    # Detection Algorithm Assignments Table
    # ------------------------------------------------------------------
    def _available_algorithms(self) -> List[DetectionAlgorithm]:
        if self.state is not None and hasattr(self.state, "list_detection_algorithms"):
            return self.state.list_detection_algorithms()
        return default_algorithms()

    def _build_scope_options(self) -> List[tuple[str, tuple[str, List[str]]]]:
        options: List[tuple[str, tuple[str, List[str]]]] = [
            ("Active Channels", ("active", [])),
            ("All Channels", ("all", [])),
        ]
        if self.state is not None and hasattr(self.state, "get_all_channel_groups"):
            for grp_name, chs in (self.state.get_all_channel_groups() or {}).items():
                if grp_name and chs:
                    options.append(
                        (f"Group: {grp_name} ({len(chs)})", (f"group:{grp_name}", []))
                    )
        avail_chs = (
            self.state.get_available_channels()
            if self.state is not None and hasattr(self.state, "get_available_channels")
            else []
        )
        for ch in avail_chs:
            options.append((f"Channel: {ch}", ("channels", [str(ch)])))
        return options

    def _refresh_assignments_table(self) -> None:
        algos = self._available_algorithms()
        algo_by_id = {a.id: a for a in algos}
        scope_options = self._build_scope_options()

        prev_row = self.table_assignments.currentRow()
        was_syncing = self._syncing
        self._syncing = True
        try:
            self.table_assignments.setRowCount(len(self._proposal_assignments))
            for row_idx, assign in enumerate(self._proposal_assignments):
                chk = QCheckBox(self.table_assignments)
                chk.setChecked(bool(assign.enabled))
                chk.toggled.connect(
                    lambda checked, r=row_idx: self._on_assignment_enabled_toggled(
                        r, checked
                    )
                )
                chk_wrap = QWidget(self.table_assignments)
                chk_lay = QHBoxLayout(chk_wrap)
                chk_lay.setContentsMargins(6, 0, 6, 0)
                chk_lay.setAlignment(Qt.AlignCenter)
                chk_lay.addWidget(chk)
                self.table_assignments.setCellWidget(row_idx, 0, chk_wrap)

                combo_algo = QComboBox(self.table_assignments)
                for a in algos:
                    combo_algo.addItem(a.name, a.id)
                a_idx = combo_algo.findData(assign.algorithm_id)
                if a_idx < 0 and combo_algo.count() > 0:
                    a_idx = 0
                if a_idx >= 0:
                    combo_algo.setCurrentIndex(a_idx)
                combo_algo.currentIndexChanged.connect(
                    lambda _i, r=row_idx, cb=combo_algo: self._on_assignment_algo_changed(
                        r, str(cb.currentData() or "")
                    )
                )
                self.table_assignments.setCellWidget(row_idx, 1, combo_algo)

                combo_scope = QComboBox(self.table_assignments)
                selected_scope_idx = -1
                for opt_idx, (label, payload) in enumerate(scope_options):
                    combo_scope.addItem(label, payload)
                    sc, chs = payload
                    if sc == assign.channel_scope and (
                        sc != "channels" or list(chs) == list(assign.channels)
                    ):
                        selected_scope_idx = opt_idx
                if selected_scope_idx < 0:
                    combo_scope.addItem(
                        assign.scope_label(),
                        (assign.channel_scope, list(assign.channels)),
                    )
                    selected_scope_idx = combo_scope.count() - 1
                combo_scope.setCurrentIndex(selected_scope_idx)
                combo_scope.currentIndexChanged.connect(
                    lambda _i, r=row_idx, cb=combo_scope: self._on_assignment_scope_changed(
                        r, cb.currentData()
                    )
                )
                self.table_assignments.setCellWidget(row_idx, 2, combo_scope)

                algo_obj = algo_by_id.get(assign.algorithm_id)
                summary_text = algo_obj.summary() if algo_obj else assign.algorithm_id
                item_sum = QTableWidgetItem(summary_text)
                item_sum.setFlags(item_sum.flags() & ~Qt.ItemIsEditable)
                item_sum.setToolTip(summary_text)
                self.table_assignments.setItem(row_idx, 3, item_sum)

            if 0 <= prev_row < self.table_assignments.rowCount():
                self.table_assignments.selectRow(prev_row)
            elif self.table_assignments.rowCount() > 0:
                self.table_assignments.selectRow(0)

            has_rows = self.table_assignments.rowCount() > 0
            self.btn_dup_assignment.setEnabled(has_rows)
            self.btn_remove_assignment.setEnabled(has_rows)
        finally:
            self._syncing = was_syncing

    def _on_add_assignment_clicked(self) -> None:
        algos = self._available_algorithms()
        default_id = algos[0].id if algos else "balanced_zscore_template"
        self._proposal_assignments.append(
            ProposalAssignment(algorithm_id=default_id, channel_scope="active")
        )
        self._refresh_assignments_table()
        self.table_assignments.selectRow(len(self._proposal_assignments) - 1)
        self._push_config_to_state()

    def _on_dup_assignment_clicked(self) -> None:
        row = self.table_assignments.currentRow()
        if not (0 <= row < len(self._proposal_assignments)):
            return
        cloned = self._proposal_assignments[row].clone()
        self._proposal_assignments.insert(row + 1, cloned)
        self._refresh_assignments_table()
        self.table_assignments.selectRow(row + 1)
        self._push_config_to_state()

    def _on_remove_assignment_clicked(self) -> None:
        row = self.table_assignments.currentRow()
        if not (0 <= row < len(self._proposal_assignments)):
            return
        self._proposal_assignments.pop(row)
        self._refresh_assignments_table()
        self._push_config_to_state()

    def _on_assignment_enabled_toggled(self, row: int, checked: bool) -> None:
        if self._syncing or not (0 <= row < len(self._proposal_assignments)):
            return
        self._proposal_assignments[row].enabled = bool(checked)
        self._push_config_to_state()

    def _on_assignment_algo_changed(self, row: int, algo_id: str) -> None:
        if (
            self._syncing
            or not (0 <= row < len(self._proposal_assignments))
            or not algo_id
        ):
            return
        self._proposal_assignments[row].algorithm_id = algo_id
        algo_obj = (
            self.state.get_detection_algorithm(algo_id)
            if self.state is not None and hasattr(self.state, "get_detection_algorithm")
            else None
        )
        item = self.table_assignments.item(row, 3)
        if item is not None and algo_obj is not None:
            item.setText(algo_obj.summary())
            item.setToolTip(algo_obj.summary())
        self._push_config_to_state()

    def _on_assignment_scope_changed(self, row: int, payload: Any) -> None:
        if self._syncing or not (0 <= row < len(self._proposal_assignments)):
            return
        if isinstance(payload, tuple) and len(payload) == 2:
            scope, channels = payload
            self._proposal_assignments[row].channel_scope = str(scope)
            self._proposal_assignments[row].channels = [
                str(c) for c in (channels or [])
            ]
            self._push_config_to_state()

    def _on_manage_algorithms_clicked(self) -> None:
        if self.state is None:
            return
        initial_id = None
        row = self.table_assignments.currentRow()
        if 0 <= row < len(self._proposal_assignments):
            initial_id = self._proposal_assignments[row].algorithm_id
        dlg = AlgorithmEditorDialog(
            state=self.state,
            parent=self,
            initial_algorithm_id=initial_id,
            show_rescan_button=True,
        )
        dlg.exec()
        self._refresh_assignments_table()
        if getattr(dlg, "rescan_requested", False):
            self.trigger_scan(synchronous=False)

    def _on_tweak_algorithm_clicked(self) -> None:
        """Open Algorithm Editor pre-loaded with the selected proposal's algorithm."""
        if self.state is None:
            return
        initial_id: Optional[str] = None
        cid = self._selected_candidate_id()
        if cid is not None:
            cand = self.state.candidate_units.get(int(cid))
            if cand is not None:
                cand_aid = str(getattr(cand, "algorithm_id", "") or "").strip()
                if cand_aid:
                    initial_id = cand_aid
        if not initial_id:
            for a in self._proposal_assignments:
                if a.enabled and a.algorithm_id:
                    initial_id = a.algorithm_id
                    break
        dlg = AlgorithmEditorDialog(
            state=self.state,
            parent=self,
            initial_algorithm_id=initial_id,
            show_rescan_button=True,
        )
        dlg.exec()
        self._refresh_assignments_table()
        if getattr(dlg, "rescan_requested", False):
            self.trigger_scan(synchronous=False)

    # ------------------------------------------------------------------
    # Scan Actions & Candidate Triage
    # ------------------------------------------------------------------
    def trigger_scan(self, synchronous: bool = False) -> bool:
        if self.state is None:
            return False
        scope = "live" if getattr(self.state, "is_streaming", False) else "offline"
        return bool(
            self.state.request_candidate_scan(synchronous=synchronous, scope=scope)
        )

    @Slot(bool)
    def _on_auto_scan_toggled(self, checked: bool) -> None:
        if self._syncing or self.state is None:
            return
        self.state.set_auto_scan_live(bool(checked))

    @Slot()
    def _on_rescan_discarded_clicked(self) -> None:
        if self.state is None:
            return
        self.state._candidate_rescan_discarded = True
        self.trigger_scan()

    @Slot()
    def _on_clear_candidates_clicked(self) -> None:
        if self.state is None:
            return
        self.state.clear_candidates()

    @Slot()
    def _on_config_control_changed(self, *args) -> None:
        if not self._syncing:
            self._push_config_to_state()

    @Slot()
    @Slot(str)
    def _on_channels_changed(self, *args) -> None:
        if not self._syncing:
            self._refresh_assignments_table()

    @Slot()
    def _on_algorithm_library_changed(self) -> None:
        if not self._syncing:
            self._refresh_assignments_table()

    def _refresh_candidates_list(self) -> None:
        with QSignalBlocker(self.list_candidates):
            self.list_candidates.clear()
            visible = (
                self.state.get_visible_candidates()
                if self.state is not None
                and hasattr(self.state, "get_visible_candidates")
                else []
            )
            active_cid = (
                getattr(self.state, "active_candidate_id", None)
                if self.state is not None
                else None
            )
            selected_row = -1
            for row_idx, cand in enumerate(visible):
                ev = getattr(cand, "evidence", None)
                hits = int(getattr(ev, "hit_count", 0) or 0)
                snr = float(getattr(ev, "median_snr", 0.0) or 0.0)
                algo_name = ""
                algo_id = str(getattr(cand, "algorithm_id", "") or "")
                if (
                    algo_id
                    and self.state is not None
                    and hasattr(self.state, "get_detection_algorithm")
                ):
                    algo_obj = self.state.get_detection_algorithm(algo_id)
                    if algo_obj is not None:
                        algo_name = algo_obj.name
                algo_tag = f" | {algo_name}" if algo_name else ""
                rules = getattr(cand, "matched_rules", None) or []
                rule_tag = f" [{len(rules)} rules]" if len(rules) > 1 else ""
                ov_name = str(getattr(cand, "overlap_unit_name", "") or "")
                ov_frac = float(getattr(cand, "overlap_fraction", 0.0) or 0.0)
                ov_tag = ""
                if ov_name and ov_frac >= 0.05:
                    pct = int(round(ov_frac * 100.0))
                    suppress_thr = float(
                        getattr(self.state.candidate_config, "accepted_overlap_suppress", 0.6)
                        if self.state is not None
                        else 0.6
                    )
                    if ov_frac >= suppress_thr:
                        ov_tag = f" · ✓ Matches {ov_name} ({pct}%)"
                    else:
                        ov_tag = f" · ⚠ {pct}% overlap w/ {ov_name}"
                label = (
                    f"{cand.name} ({cand.channel}) — score {float(cand.score):.2f}, "
                    f"{hits} hits, SNR {snr:.1f}{algo_tag}{rule_tag}{ov_tag}"
                )
                item = QListWidgetItem(label)
                item.setData(Qt.UserRole, int(cand.candidate_id))
                self.list_candidates.addItem(item)
                if active_cid is not None and int(cand.candidate_id) == int(active_cid):
                    selected_row = row_idx
            if selected_row >= 0:
                self.list_candidates.setCurrentRow(selected_row)

        has_sel = self._selected_candidate_id() is not None
        self.btn_accept_candidate.setEnabled(has_sel)
        self.btn_accept_and_curate.setEnabled(has_sel)
        self.btn_discard_candidate.setEnabled(has_sel)
        self._update_candidate_reason_label()

    def _update_candidate_reason_label(self) -> None:
        cid = self._selected_candidate_id()
        cand = (
            self.state.candidate_units.get(int(cid))
            if self.state is not None and cid is not None
            else None
        )
        parts: List[str] = []
        reason = str(getattr(cand, "proposal_reason", "") or "").strip()
        if reason:
            parts.append(reason)
        ov_name = str(getattr(cand, "overlap_unit_name", "") or "")
        ov_frac = float(getattr(cand, "overlap_fraction", 0.0) or 0.0)
        ov_cnt = int(getattr(cand, "overlap_count", 0) or 0)
        if ov_name and ov_frac >= 0.05:
            parts.append(
                f"Existing-unit overlap: {int(round(ov_frac * 100.0))}% ({ov_cnt} spikes) with {ov_name}"
            )
        text = " | ".join(parts)
        if text:
            self.lbl_candidate_reason.setText(text)
            self.lbl_candidate_reason.setVisible(True)
        else:
            self.lbl_candidate_reason.setText("")
            self.lbl_candidate_reason.setVisible(False)

    def _update_status_label(self) -> None:
        if self.state is None:
            self.lbl_scan_status.setText("Pending: 0 | Dormant: 0 | Discarded: 0")
            return
        cands = list(getattr(self.state, "candidate_units", {}).values())
        n_pending = sum(1 for c in cands if c.status == "pending")
        n_dormant = sum(1 for c in cands if c.status == "dormant")
        n_discarded = sum(1 for c in cands if c.status == "discarded")
        prefix = "Scanning…  " if self._scanning else ""
        self.lbl_scan_status.setText(
            f"{prefix}Pending: {n_pending} | Dormant: {n_dormant} | Discarded: {n_discarded}"
        )

    def _selected_candidate_id(self) -> Optional[int]:
        item = self.list_candidates.currentItem()
        if item is not None:
            data = item.data(Qt.UserRole)
            if data is not None:
                return int(data)
        if self.state is not None and self.state.active_candidate_id is not None:
            return int(self.state.active_candidate_id)
        return None

    def _activate_candidate_item(self, item: Optional[QListWidgetItem]) -> None:
        if self._syncing or self.state is None:
            return
        cid = item.data(Qt.UserRole) if item is not None else None
        self.state.set_active_candidate(int(cid) if cid is not None else None)
        has_sel = cid is not None
        self.btn_accept_candidate.setEnabled(has_sel)
        self.btn_accept_and_curate.setEnabled(has_sel)
        self.btn_discard_candidate.setEnabled(has_sel)
        self._update_candidate_reason_label()

    @Slot()
    def _on_candidate_item_selected(
        self, current: Optional[QListWidgetItem], _prev=None
    ) -> None:
        self._activate_candidate_item(current)

    @Slot(QListWidgetItem)
    def _on_candidate_item_clicked(self, item: Optional[QListWidgetItem]) -> None:
        self._activate_candidate_item(item)

    @Slot()
    def _on_accept_selected_clicked(self) -> None:
        if self.state is None:
            return
        cid = self._selected_candidate_id()
        if cid is not None:
            self.state.accept_candidate(cid)

    @Slot()
    def _on_accept_and_curate_clicked(self) -> None:
        if self.state is None:
            return
        cid = self._selected_candidate_id()
        if cid is None:
            return
        new_unit_idx = self.state.accept_candidate(cid)
        if new_unit_idx >= 0 and hasattr(self.state, "request_unit_curation"):
            self.state.request_unit_curation(new_unit_idx)

    @Slot()
    def _on_discard_selected_clicked(self) -> None:
        if self.state is None:
            return
        cid = self._selected_candidate_id()
        if cid is None:
            return
        prev_row = self.list_candidates.currentRow()
        self.state.discard_candidate(cid)
        remaining = self.list_candidates.count()
        if remaining > 0 and prev_row >= 0:
            self.list_candidates.setCurrentRow(min(prev_row, remaining - 1))

    @Slot()
    def _on_state_config_changed(self) -> None:
        if not self._syncing:
            self.sync_from_state()

    @Slot()
    def _on_candidates_changed(self) -> None:
        self._refresh_candidates_list()
        self._update_status_label()

    @Slot(int)
    def _on_candidate_selection_changed(self, candidate_id: int) -> None:
        with QSignalBlocker(self.list_candidates):
            if candidate_id is None or int(candidate_id) < 0:
                self.list_candidates.clearSelection()
                self.list_candidates.setCurrentRow(-1)
            else:
                for row in range(self.list_candidates.count()):
                    item = self.list_candidates.item(row)
                    if item is not None and int(item.data(Qt.UserRole)) == int(
                        candidate_id
                    ):
                        self.list_candidates.setCurrentRow(row)
                        break
        has_sel = self._selected_candidate_id() is not None
        self.btn_accept_candidate.setEnabled(has_sel)
        self.btn_accept_and_curate.setEnabled(has_sel)
        self.btn_discard_candidate.setEnabled(has_sel)
        self._update_candidate_reason_label()

    @Slot(bool)
    def _on_scan_state_changed(self, scanning: bool) -> None:
        self._scanning = bool(scanning)
        self.btn_scan_now.setEnabled(not self._scanning)
        self._update_status_label()

    @Slot(bool)
    def _on_stream_state_changed(self, _streaming: bool) -> None:
        with QSignalBlocker(self.chk_auto_scan):
            self.chk_auto_scan.setChecked(
                bool(getattr(self.state, "auto_scan_live", False))
                if self.state is not None
                else False
            )
        self._refresh_assignments_table()

    # ------------------------------------------------------------------
    # Perspective Settings Persistence
    # ------------------------------------------------------------------
    def get_settings(self) -> Dict[str, Any]:
        if self.state is not None:
            data = asdict(self.state.candidate_config)
            data["auto_scan_live"] = bool(getattr(self.state, "auto_scan_live", False))
            if hasattr(self.state, "algorithm_library"):
                data["algorithm_library"] = {
                    k: v.to_dict() for k, v in self.state.algorithm_library.items()
                }
        else:
            data = self._collect_config_kwargs()
            data["auto_scan_live"] = bool(self.chk_auto_scan.isChecked())
        data["preset"] = self.combo_preset.currentText()
        return data

    def set_settings(self, settings: Optional[Dict[str, Any]]) -> None:
        if not isinstance(settings, dict):
            return
        if (
            self.state is not None
            and isinstance(settings.get("algorithm_library"), dict)
            and hasattr(self.state, "set_detection_algorithm")
        ):
            for algo_dict in settings["algorithm_library"].values():
                self.state.set_detection_algorithm(
                    DetectionAlgorithm.from_dict(algo_dict), persist=False
                )

        preset_name = settings.get("preset")
        if isinstance(preset_name, str):
            with QSignalBlocker(self.combo_preset):
                idx = self.combo_preset.findText(preset_name)
                if idx >= 0:
                    self.combo_preset.setCurrentIndex(idx)

        config_fields = set(asdict(CandidateScanConfig()).keys())
        updates = {k: v for k, v in settings.items() if k in config_fields}
        if self.state is not None:
            if updates:
                self.state.update_candidate_config(**updates)
            if "auto_scan_live" in settings:
                self.state.set_auto_scan_live(bool(settings["auto_scan_live"]))
        self.sync_from_state()
