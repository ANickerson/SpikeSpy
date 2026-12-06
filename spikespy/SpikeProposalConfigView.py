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
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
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
from .candidate_detection import (
    TEMPLATE_SHAPE_LABELS,
    TEMPLATE_SHAPES,
    CandidateScanConfig,
    ProposalDetectorItem,
)
from .dsp.detectors import DetectorParamSpec, SpikeDetectorRegistry
from .dsp.pipeline import DetectionAlgorithm, ProposalAssignment
from .ViewerState import ViewerState

PROPOSAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "Balanced (Default)": {
        "algorithm": "zscore",
        "enabled_algorithms": [],
        "proposal_items": [],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "detector_params": {},
        "blank_ms": 10.0,
        "end_blank_ms": 5.0,
        "max_latency_ms": 0.0,
        "min_peak_distance_ms": 0.5,
        "min_peak_snr": 3.0,
        "tolerance_ms": 1.0,
        "merge_tolerance_ms": 1.0,
        "min_hits": 3,
        "max_jitter_ms": 2.0,
        "max_candidates": 8,
        "max_per_channel": 3,
        "accepted_overlap_suppress": 0.6,
        "reactivation_score_margin": 0.15,
        "live_scan_window_sweeps": 40,
        "recency_window_sweeps": 10,
        "scan_interval_ms": 2000,
        "review_quiet_ms": 2000,
        "max_scan_sweeps": 20000,
        "template_refine": True,
        "template_corr_threshold": 0.35,
        "max_template_refine_sweeps": 2000,
        "use_tracking": True,
        "tracking_window_ms": 4.0,
        "tracking_max_skips": 2,
        "adaptive_tracking": True,
    },
    "ADS / Drift Tracking (C-Fibre)": {
        "algorithm": "zscore",
        "enabled_algorithms": [],
        "proposal_items": [],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "detector_params": {
            "polarity": "both",
            "z_thresh": 3.25,
            "use_mad": True,
            "min_distance_ms": 0.5,
        },
        "blank_ms": 10.0,
        "end_blank_ms": 5.0,
        "max_latency_ms": 0.0,
        "min_peak_distance_ms": 0.5,
        "min_peak_snr": 3.25,
        "tolerance_ms": 1.25,
        "merge_tolerance_ms": 1.25,
        "min_hits": 4,
        "max_jitter_ms": 1.5,
        "max_candidates": 10,
        "max_per_channel": 4,
        "accepted_overlap_suppress": 0.6,
        "reactivation_score_margin": 0.12,
        "template_refine": True,
        "template_corr_threshold": 0.30,
        "max_template_refine_sweeps": 2000,
        "use_tracking": True,
        "tracking_window_ms": 4.5,
        "tracking_max_skips": 3,
        "adaptive_tracking": True,
    },
    "Sensitive (Low-SNR C-Fibre)": {
        "algorithm": "zscore",
        "enabled_algorithms": [],
        "proposal_items": [],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "detector_params": {
            "polarity": "both",
            "z_thresh": 2.25,
            "use_mad": True,
            "min_distance_ms": 0.5,
        },
        "blank_ms": 10.0,
        "end_blank_ms": 5.0,
        "max_latency_ms": 0.0,
        "min_peak_distance_ms": 0.5,
        "min_peak_snr": 2.25,
        "tolerance_ms": 1.5,
        "merge_tolerance_ms": 1.5,
        "min_hits": 3,
        "max_jitter_ms": 3.0,
        "max_candidates": 12,
        "max_per_channel": 4,
        "accepted_overlap_suppress": 0.6,
        "reactivation_score_margin": 0.10,
        "template_refine": True,
        "template_corr_threshold": 0.25,
        "max_template_refine_sweeps": 2000,
        "use_tracking": True,
        "tracking_window_ms": 5.0,
        "tracking_max_skips": 3,
        "adaptive_tracking": True,
    },
    "Strict (High-SNR Fast Search)": {
        "algorithm": "zscore",
        "enabled_algorithms": [],
        "proposal_items": [],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "detector_params": {
            "polarity": "both",
            "z_thresh": 4.5,
            "use_mad": True,
            "min_distance_ms": 1.0,
        },
        "blank_ms": 8.0,
        "end_blank_ms": 5.0,
        "max_latency_ms": 0.0,
        "min_peak_distance_ms": 1.0,
        "min_peak_snr": 4.5,
        "tolerance_ms": 0.75,
        "merge_tolerance_ms": 0.75,
        "min_hits": 5,
        "max_jitter_ms": 1.0,
        "max_candidates": 6,
        "max_per_channel": 2,
        "accepted_overlap_suppress": 0.5,
        "reactivation_score_margin": 0.20,
        "template_refine": False,
        "template_corr_threshold": 0.5,
        "max_template_refine_sweeps": 1000,
        "use_tracking": False,
        "tracking_window_ms": 3.0,
        "tracking_max_skips": 1,
        "adaptive_tracking": False,
    },
    "Wavelet Denoised Search": {
        "algorithm": "wavelet",
        "enabled_algorithms": [],
        "proposal_items": [],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "detector_params": {
            "threshold_sigma": 3.0,
            "wavelet": "sym7",
            "level": 5,
        },
        "blank_ms": 10.0,
        "end_blank_ms": 5.0,
        "max_latency_ms": 0.0,
        "min_peak_distance_ms": 0.5,
        "min_peak_snr": 3.0,
        "tolerance_ms": 1.0,
        "merge_tolerance_ms": 1.0,
        "min_hits": 3,
        "max_jitter_ms": 2.0,
        "template_refine": True,
        "template_corr_threshold": 0.35,
        "use_tracking": True,
        "tracking_window_ms": 4.0,
        "tracking_max_skips": 2,
        "adaptive_tracking": True,
    },
    "Multi-Detector Ensemble (Z-Score + Wavelet)": {
        "algorithm": "zscore",
        "enabled_algorithms": ["zscore", "wavelet"],
        "proposal_items": [],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "detector_params": {
            "polarity": "both",
            "z_thresh": 3.0,
            "threshold_sigma": 3.0,
            "use_mad": True,
            "min_distance_ms": 0.5,
        },
        "blank_ms": 10.0,
        "end_blank_ms": 5.0,
        "max_latency_ms": 0.0,
        "min_peak_distance_ms": 0.5,
        "min_peak_snr": 3.0,
        "tolerance_ms": 1.2,
        "merge_tolerance_ms": 1.2,
        "min_hits": 3,
        "max_jitter_ms": 2.5,
        "template_refine": True,
        "template_corr_threshold": 0.35,
        "use_tracking": True,
        "tracking_window_ms": 4.0,
        "tracking_max_skips": 2,
        "adaptive_tracking": True,
    },
    "Peak + Template Harmonized": {
        "algorithm": "zscore",
        "enabled_algorithms": [],
        "proposal_items": [
            {
                "algorithm": "peak_crossing",
                "channels": [],
                "threshold": 3.0,
                "threshold_unit": "std",
                "polarity": "both",
                "enabled": True,
                "weight": 1.0,
            },
            {
                "algorithm": "template",
                "channels": [],
                "threshold": 0.65,
                "threshold_unit": "corr",
                "template_shape": "biphasic_neg_pos",
                "template_width_ms": 2.0,
                "enabled": True,
                "weight": 1.0,
            },
        ],
        "min_rule_agreement": 1,
        "harmonize_across_channels": False,
        "detector_params": {},
        "blank_ms": 10.0,
        "end_blank_ms": 5.0,
        "max_latency_ms": 0.0,
        "min_peak_distance_ms": 0.5,
        "min_peak_snr": 3.0,
        "tolerance_ms": 1.0,
        "merge_tolerance_ms": 1.0,
        "min_hits": 3,
        "max_jitter_ms": 2.0,
        "template_refine": True,
        "template_corr_threshold": 0.35,
        "use_tracking": True,
        "tracking_window_ms": 4.0,
        "tracking_max_skips": 2,
        "adaptive_tracking": True,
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
    """Dedicated panel for configuring spike proposal and candidate search."""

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
        self.ensemble_checks: Dict[str, QCheckBox] = {}
        self.extra_param_controls: Dict[str, QWidget] = {}
        self._proposal_items: List[ProposalDetectorItem] = []
        self._proposal_assignments: List[ProposalAssignment] = []

        self.setWindowTitle("Spike Proposal Config")

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        # ------------------------------------------------------------------
        # Top Action & Preset Bar
        # ------------------------------------------------------------------
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(QLabel("Preset:", self))
        self.combo_preset = QComboBox(self)
        for name in PROPOSAL_PRESETS:
            self.combo_preset.addItem(name, name)
        self.combo_preset.currentTextChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self.combo_preset, 1)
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
        # Proposed Candidates Summary & Quick Triage (always visible)
        # ------------------------------------------------------------------
        self.grp_candidates_preview = QGroupBox(
            "Proposed Candidates (Click to Inspect as Current Unit)", self
        )
        cand_layout = QVBoxLayout(self.grp_candidates_preview)
        cand_layout.setContentsMargins(8, 8, 8, 8)
        cand_layout.setSpacing(6)

        self.list_candidates = QListWidget(self.grp_candidates_preview)
        self.list_candidates.setMinimumHeight(96)
        self.list_candidates.setMaximumHeight(180)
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
            "✓ Accept Selected", self.grp_candidates_preview
        )
        self.btn_accept_candidate.clicked.connect(self._on_accept_selected_clicked)
        self.btn_discard_candidate = QPushButton(
            "✕ Discard Selected", self.grp_candidates_preview
        )
        self.btn_discard_candidate.clicked.connect(self._on_discard_selected_clicked)
        triage_row.addWidget(self.btn_accept_candidate)
        triage_row.addWidget(self.btn_discard_candidate)
        triage_row.addStretch(1)
        cand_layout.addLayout(triage_row)
        root_layout.addWidget(self.grp_candidates_preview)

        # ------------------------------------------------------------------
        # Scrollable Configuration Body (4-Step Proposal Pipeline)
        # ------------------------------------------------------------------
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll_content = QWidget(scroll)
        body_layout = QVBoxLayout(scroll_content)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(6)

        # Live Pipeline Overview Banner
        self.lbl_pipeline_summary = QLabel("", scroll_content)
        self.lbl_pipeline_summary.setWordWrap(True)
        self.lbl_pipeline_summary.setStyleSheet(
            "color: #0f172a; background: #f8fafc; border: 1px solid #cbd5e1; "
            "border-radius: 5px; padding: 6px 8px; font-size: 11px;"
        )
        body_layout.addWidget(self.lbl_pipeline_summary)

        def _make_step_hint(text: str, parent_w: QWidget) -> QLabel:
            lbl = QLabel(text, parent_w)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(
                "color: #334155; background: #f8fafc; border-left: 3px solid #94a3b8; "
                "padding: 4px 7px; font-size: 11px;"
            )
            return lbl

        # ------------------------------------------------------------------
        # Detection Algorithms & Channel Scopes (Composable Pipelines)
        # ------------------------------------------------------------------
        self.sec_algorithms = _CollapsibleSection(
            "Detection Algorithms & Channel Scopes",
            subtitle="assign reusable multi-step algorithms to channels or groups",
            parent=scroll_content,
            expanded=True,
        )
        algo_sec_w = self.sec_algorithms.content
        algo_sec_layout = self.sec_algorithms.content_layout

        algo_sec_hint = _make_step_hint(
            "Add one or more configured detection algorithms (including duplicates) "
            "and scope each to active channels, a channel group, or a single channel. "
            "When empty, the classic settings below are used.",
            algo_sec_w,
        )
        algo_sec_layout.addWidget(algo_sec_hint)

        algo_btn_row = QHBoxLayout()
        algo_btn_row.setSpacing(6)
        self.btn_add_assignment = QPushButton("+ Add Algorithm", algo_sec_w)
        self.btn_add_assignment.setToolTip(
            "Assign a configured detection algorithm to a channel or channel group"
        )
        self.btn_add_assignment.clicked.connect(self._on_add_assignment_clicked)
        algo_btn_row.addWidget(self.btn_add_assignment)

        self.btn_dup_assignment = QPushButton("Duplicate", algo_sec_w)
        self.btn_dup_assignment.setToolTip(
            "Duplicate the selected algorithm assignment (e.g. to target another channel or group)"
        )
        self.btn_dup_assignment.clicked.connect(self._on_dup_assignment_clicked)
        algo_btn_row.addWidget(self.btn_dup_assignment)

        self.btn_remove_assignment = QPushButton("Remove", algo_sec_w)
        self.btn_remove_assignment.setToolTip("Remove the selected algorithm assignment")
        self.btn_remove_assignment.clicked.connect(self._on_remove_assignment_clicked)
        algo_btn_row.addWidget(self.btn_remove_assignment)

        algo_btn_row.addStretch(1)

        self.btn_manage_algorithms = QPushButton("⚙ Manage Algorithms…", algo_sec_w)
        self.btn_manage_algorithms.setToolTip(
            "Create, edit, or reorder steps in reusable spike detection algorithms"
        )
        self.btn_manage_algorithms.clicked.connect(self._on_manage_algorithms_clicked)
        algo_btn_row.addWidget(self.btn_manage_algorithms)
        algo_sec_layout.addLayout(algo_btn_row)

        self.table_assignments = QTableWidget(0, 4, algo_sec_w)
        self.table_assignments.setHorizontalHeaderLabels(
            ["On", "Algorithm", "Scope", "Pipeline"]
        )
        self.table_assignments.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_assignments.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table_assignments.verticalHeader().setVisible(False)
        self.table_assignments.setMinimumHeight(88)
        self.table_assignments.setMaximumHeight(200)
        hdr = self.table_assignments.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table_assignments.setColumnWidth(1, 180)
        self.table_assignments.setColumnWidth(2, 130)
        algo_sec_layout.addWidget(self.table_assignments)

        body_layout.addWidget(self.sec_algorithms)

        # ------------------------------------------------------------------
        # Step 1: Find Spikes on Each Sweep
        # ------------------------------------------------------------------
        self.sec_step1_detect = _CollapsibleSection(
            "Step 1: Find Spikes on Each Sweep",
            subtitle="channels, detector & threshold",
            parent=scroll_content,
            expanded=True,
        )
        step1_w = self.sec_step1_detect.content
        step1_layout = self.sec_step1_detect.content_layout

        self.lbl_step1_explain = _make_step_hint(
            "Scans each sweep on the selected channels and marks candidate spike peaks above threshold.",
            step1_w,
        )
        step1_layout.addWidget(self.lbl_step1_explain)

        # Channels row (compact when Auto is enabled; checklist expands when unchecked)
        self.grp_scan_channels = QWidget(step1_w)
        ch_layout = QVBoxLayout(self.grp_scan_channels)
        ch_layout.setContentsMargins(0, 0, 0, 0)
        ch_layout.setSpacing(4)

        ch_ctrl_row = QHBoxLayout()
        ch_ctrl_row.setContentsMargins(0, 0, 0, 0)
        ch_ctrl_row.setSpacing(6)
        self.chk_scan_use_active_channels = QCheckBox(
            "Use Active Channels (Auto)", self.grp_scan_channels
        )
        self.chk_scan_use_active_channels.setToolTip(
            "When checked, automatically scan the currently active channels. "
            "Uncheck to pick specific channels to scan."
        )
        self.chk_scan_use_active_channels.toggled.connect(
            self._on_scan_use_active_toggled
        )
        ch_ctrl_row.addWidget(self.chk_scan_use_active_channels)

        self.btn_scan_channels_all = QPushButton("All", self.grp_scan_channels)
        self.btn_scan_channels_all.setToolTip("Select all available channels to scan")
        self.btn_scan_channels_all.clicked.connect(self._on_scan_channels_all_clicked)
        ch_ctrl_row.addWidget(self.btn_scan_channels_all)

        self.btn_scan_channels_none = QPushButton("None", self.grp_scan_channels)
        self.btn_scan_channels_none.setToolTip("Uncheck all channels")
        self.btn_scan_channels_none.clicked.connect(self._on_scan_channels_none_clicked)
        ch_ctrl_row.addWidget(self.btn_scan_channels_none)
        ch_ctrl_row.addStretch(1)
        ch_layout.addLayout(ch_ctrl_row)

        self.lbl_scan_channels_summary = QLabel("Scanning: Auto", self.grp_scan_channels)
        self.lbl_scan_channels_summary.setStyleSheet("color: #475569; font-size: 11px;")
        ch_layout.addWidget(self.lbl_scan_channels_summary)

        self.list_scan_channels = QListWidget(self.grp_scan_channels)
        self.list_scan_channels.setMinimumHeight(64)
        self.list_scan_channels.setMaximumHeight(110)
        self.list_scan_channels.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        self.list_scan_channels.itemChanged.connect(self._on_scan_channel_item_changed)
        ch_layout.addWidget(self.list_scan_channels)
        step1_layout.addWidget(self.grp_scan_channels)

        # Single-detector controls & explanation
        step1_form = QFormLayout()
        step1_form.setContentsMargins(0, 2, 0, 0)
        step1_form.setSpacing(5)

        self.combo_algorithm = QComboBox(step1_w)
        self._populate_algorithm_combo()
        self.combo_algorithm.setToolTip(
            "Algorithm used to detect candidate spike peaks on each individual sweep"
        )
        self.combo_algorithm.currentIndexChanged.connect(self._on_algorithm_changed)
        step1_form.addRow("Detector Algorithm:", self.combo_algorithm)

        self.lbl_algo_description = QLabel("", step1_w)
        self.lbl_algo_description.setWordWrap(True)
        self.lbl_algo_description.setStyleSheet("color: #475569; font-size: 11px;")
        step1_form.addRow("", self.lbl_algo_description)

        self.lbl_custom_rules_notice = QLabel("", step1_w)
        self.lbl_custom_rules_notice.setWordWrap(True)
        self.lbl_custom_rules_notice.setStyleSheet(
            "color: #1e40af; background: #eff6ff; border: 1px solid #bfdbfe; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px;"
        )
        self.lbl_custom_rules_notice.setVisible(False)
        step1_form.addRow("", self.lbl_custom_rules_notice)

        self.spin_min_peak_snr = self._make_double_spin(
            step1_w, 0.5, 50.0, 2, 0.25, " σ"
        )
        self.spin_min_peak_snr.setToolTip(
            "Peak threshold in noise standard deviations (higher = stricter, lower = catches smaller spikes)"
        )
        self.spin_min_peak_snr.valueChanged.connect(self._on_snr_spin_changed)
        step1_form.addRow("Peak Threshold (SNR):", self.spin_min_peak_snr)

        self.spin_blank_ms = self._make_double_spin(
            step1_w, 0.0, 100.0, 2, 0.5, " ms"
        )
        self.spin_blank_ms.setToolTip(
            "Ignore the first N ms after each stimulus to skip stimulus artifacts"
        )
        step1_form.addRow("Artifact Blank:", self.spin_blank_ms)

        self.spin_end_blank_ms = self._make_double_spin(
            step1_w, 0.0, 100.0, 2, 0.5, " ms"
        )
        self.spin_end_blank_ms.setToolTip(
            "Ignore the last N ms of each sweep to skip next-stimulus boundary artifacts"
        )
        step1_form.addRow("End Blank:", self.spin_end_blank_ms)

        self.spin_max_latency_ms = self._make_double_spin(
            step1_w, 0.0, 5000.0, 1, 10.0, " ms"
        )
        self.spin_max_latency_ms.setSpecialValueText("Auto (Full Sweep)")
        self.spin_max_latency_ms.setToolTip(
            "Maximum latency (ms) to search for spikes (0 = full sweep minus End Blank)"
        )
        step1_form.addRow("Max Latency:", self.spin_max_latency_ms)

        self.spin_min_peak_distance_ms = self._make_double_spin(
            step1_w, 0.1, 100.0, 2, 0.1, " ms"
        )
        self.spin_min_peak_distance_ms.setToolTip(
            "Minimum spacing between two candidate peaks on the same sweep (refractory period)"
        )
        self.spin_min_peak_distance_ms.valueChanged.connect(
            self._on_distance_spin_changed
        )
        step1_form.addRow("Min Peak Spacing:", self.spin_min_peak_distance_ms)

        step1_layout.addLayout(step1_form)

        # Sub-section 1a: Detector-Specific Parameters & Ensemble (collapsed by default)
        self.sec_step1_extra = _CollapsibleSection(
            "Detector-Specific Parameters & Ensemble",
            subtitle="polarity, MAD/STD, wavelet basis, or combine detectors",
            parent=step1_w,
            expanded=False,
        )
        self.grp_algorithm = QWidget(self.sec_step1_extra.content)
        algo_layout = QVBoxLayout(self.grp_algorithm)
        algo_layout.setContentsMargins(0, 0, 0, 0)
        algo_layout.setSpacing(6)

        self.extra_params_widget = QWidget(self.grp_algorithm)
        self.extra_params_layout = QFormLayout(self.extra_params_widget)
        self.extra_params_layout.setContentsMargins(0, 0, 0, 0)
        self.extra_params_layout.setSpacing(4)
        algo_layout.addWidget(self.extra_params_widget)

        ensemble_row = QHBoxLayout()
        ensemble_row.setContentsMargins(0, 2, 0, 0)
        ensemble_row.setSpacing(8)
        ensemble_lbl = QLabel("Also Run (Ensemble):", self.grp_algorithm)
        ensemble_lbl.setToolTip(
            "Check multiple detectors to union their peaks on each sweep before Step 2"
        )
        ensemble_row.addWidget(ensemble_lbl)
        for plugin in SpikeDetectorRegistry.list_detectors():
            if plugin.name == "template":
                continue
            chk = QCheckBox(plugin.display_name, self.grp_algorithm)
            chk.setProperty("detector_key", plugin.name)
            chk.toggled.connect(self._on_ensemble_toggled)
            self.ensemble_checks[plugin.name] = chk
            ensemble_row.addWidget(chk)
        ensemble_row.addStretch(1)
        algo_layout.addLayout(ensemble_row)

        self.sec_step1_extra.content_layout.addWidget(self.grp_algorithm)
        step1_layout.addWidget(self.sec_step1_extra)

        # Sub-section 1b: Custom Per-Channel / Multi-Rule Override (collapsed by default)
        self.sec_custom_rules = _CollapsibleSection(
            "Multi-Rule / Per-Channel Override",
            subtitle="optional: combine peak, template-shape, or wavelet rules",
            parent=step1_w,
            expanded=False,
        )
        self.grp_proposal_items = QWidget(self.sec_custom_rules.content)
        items_layout = QVBoxLayout(self.grp_proposal_items)
        items_layout.setContentsMargins(0, 0, 0, 0)
        items_layout.setSpacing(6)

        items_hint = QLabel(
            "Optional: add per-channel Peak Crossing (std/mV), Template Shape, or Wavelet rules. "
            "When enabled rules exist here, they replace the single Detector above and harmonize results.",
            self.grp_proposal_items,
        )
        items_hint.setWordWrap(True)
        items_hint.setStyleSheet("color: #475569; font-size: 11px;")
        items_layout.addWidget(items_hint)

        items_btn_row = QHBoxLayout()
        items_btn_row.setSpacing(4)
        self.btn_add_peak_rule = QPushButton("+ Peak Crossing", self.grp_proposal_items)
        self.btn_add_peak_rule.setToolTip("Add a peak-crossing detector rule (std or mV)")
        self.btn_add_peak_rule.clicked.connect(
            lambda: self.add_proposal_item("peak_crossing")
        )
        items_btn_row.addWidget(self.btn_add_peak_rule)

        self.btn_add_template_rule = QPushButton("+ Template Match", self.grp_proposal_items)
        self.btn_add_template_rule.setToolTip("Add a template-matching detector rule with shape")
        self.btn_add_template_rule.clicked.connect(
            lambda: self.add_proposal_item("template")
        )
        items_btn_row.addWidget(self.btn_add_template_rule)

        self.btn_add_wavelet_rule = QPushButton("+ Wavelet", self.grp_proposal_items)
        self.btn_add_wavelet_rule.setToolTip("Add a wavelet-denoised peak detector rule")
        self.btn_add_wavelet_rule.clicked.connect(
            lambda: self.add_proposal_item("wavelet")
        )
        items_btn_row.addWidget(self.btn_add_wavelet_rule)

        self.btn_duplicate_rule = QPushButton("Duplicate", self.grp_proposal_items)
        self.btn_duplicate_rule.clicked.connect(self._on_duplicate_rule_clicked)
        items_btn_row.addWidget(self.btn_duplicate_rule)

        self.btn_remove_rule = QPushButton("Remove", self.grp_proposal_items)
        self.btn_remove_rule.clicked.connect(self._on_remove_rule_clicked)
        items_btn_row.addWidget(self.btn_remove_rule)
        items_btn_row.addStretch(1)
        items_layout.addLayout(items_btn_row)

        self.list_proposal_items = QListWidget(self.grp_proposal_items)
        self.list_proposal_items.setMinimumHeight(70)
        self.list_proposal_items.setMaximumHeight(130)
        self.list_proposal_items.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        self.list_proposal_items.currentRowChanged.connect(
            self._on_proposal_item_selected
        )
        self.list_proposal_items.itemChanged.connect(
            self._on_proposal_item_check_changed
        )
        items_layout.addWidget(self.list_proposal_items)

        # Inline Rule Editor
        self.rule_editor_widget = QGroupBox("Selected Rule Settings", self.grp_proposal_items)
        rule_form = QFormLayout(self.rule_editor_widget)
        rule_form.setContentsMargins(6, 6, 6, 6)
        rule_form.setSpacing(4)

        self.edit_rule_name = QLineEdit(self.rule_editor_widget)
        self.edit_rule_name.setPlaceholderText("Auto-generated from settings")
        self.edit_rule_name.textEdited.connect(self._on_rule_editor_changed)
        rule_form.addRow("Label:", self.edit_rule_name)

        self.combo_rule_algo = QComboBox(self.rule_editor_widget)
        self._populate_rule_algo_combo()
        self.combo_rule_algo.currentIndexChanged.connect(self._on_rule_algo_changed)
        rule_form.addRow("Algorithm:", self.combo_rule_algo)

        rule_ch_widget = QWidget(self.rule_editor_widget)
        rule_ch_layout = QVBoxLayout(rule_ch_widget)
        rule_ch_layout.setContentsMargins(0, 0, 0, 0)
        rule_ch_layout.setSpacing(3)

        rule_ch_ctrl = QHBoxLayout()
        rule_ch_ctrl.setContentsMargins(0, 0, 0, 0)
        rule_ch_ctrl.setSpacing(4)
        self.chk_rule_use_global_channels = QCheckBox(
            "Use Global Scan Channels", rule_ch_widget
        )
        self.chk_rule_use_global_channels.setToolTip(
            "When checked, this rule monitors all channels selected in Step 1. "
            "Uncheck to monitor a custom subset."
        )
        self.chk_rule_use_global_channels.toggled.connect(
            self._on_rule_use_global_channels_toggled
        )
        rule_ch_ctrl.addWidget(self.chk_rule_use_global_channels)

        self.btn_rule_channels_all = QPushButton("All", rule_ch_widget)
        self.btn_rule_channels_all.setToolTip("Monitor all available channels in this rule")
        self.btn_rule_channels_all.clicked.connect(self._on_rule_channels_all_clicked)
        rule_ch_ctrl.addWidget(self.btn_rule_channels_all)

        self.btn_rule_channels_none = QPushButton("None", rule_ch_widget)
        self.btn_rule_channels_none.setToolTip("Uncheck all channels in this rule")
        self.btn_rule_channels_none.clicked.connect(self._on_rule_channels_none_clicked)
        rule_ch_ctrl.addWidget(self.btn_rule_channels_none)
        rule_ch_ctrl.addStretch(1)
        rule_ch_layout.addLayout(rule_ch_ctrl)

        self.list_rule_channels = QListWidget(rule_ch_widget)
        self.list_rule_channels.setMinimumHeight(56)
        self.list_rule_channels.setMaximumHeight(96)
        self.list_rule_channels.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        self.list_rule_channels.itemChanged.connect(self._on_rule_channel_item_changed)
        rule_ch_layout.addWidget(self.list_rule_channels)
        rule_form.addRow("Channels:", rule_ch_widget)

        thresh_row = QHBoxLayout()
        thresh_row.setContentsMargins(0, 0, 0, 0)
        thresh_row.setSpacing(4)
        self.spin_rule_threshold = QDoubleSpinBox(self.rule_editor_widget)
        self.spin_rule_threshold.setRange(0.0001, 10000.0)
        self.spin_rule_threshold.setDecimals(3)
        self.spin_rule_threshold.setSingleStep(0.1)
        self.spin_rule_threshold.valueChanged.connect(self._on_rule_editor_changed)
        thresh_row.addWidget(self.spin_rule_threshold, 1)

        self.combo_rule_unit = QComboBox(self.rule_editor_widget)
        self.combo_rule_unit.currentIndexChanged.connect(self._on_rule_unit_changed)
        thresh_row.addWidget(self.combo_rule_unit)
        rule_form.addRow("Threshold:", thresh_row)

        self.combo_rule_polarity = QComboBox(self.rule_editor_widget)
        for pol in ("both", "positive", "negative", "auto"):
            self.combo_rule_polarity.addItem(pol, pol)
        self.combo_rule_polarity.currentIndexChanged.connect(self._on_rule_editor_changed)
        self.lbl_rule_polarity = QLabel("Polarity:", self.rule_editor_widget)
        rule_form.addRow(self.lbl_rule_polarity, self.combo_rule_polarity)

        self.chk_rule_use_mad = QCheckBox(
            "Use Robust MAD Sigma", self.rule_editor_widget
        )
        self.chk_rule_use_mad.setChecked(True)
        self.chk_rule_use_mad.toggled.connect(self._on_rule_editor_changed)
        rule_form.addRow(self.chk_rule_use_mad)

        self.combo_rule_shape = QComboBox(self.rule_editor_widget)
        self.combo_rule_shape.currentIndexChanged.connect(self._on_rule_editor_changed)
        self.lbl_rule_shape = QLabel("Template Shape:", self.rule_editor_widget)
        rule_form.addRow(self.lbl_rule_shape, self.combo_rule_shape)

        self.spin_rule_width_ms = self._make_double_spin(
            self.rule_editor_widget, 0.2, 20.0, 2, 0.2, " ms"
        )
        self.spin_rule_width_ms.setValue(2.0)
        self.spin_rule_width_ms.valueChanged.connect(self._on_rule_editor_changed)
        self.lbl_rule_width_ms = QLabel("Template Width:", self.rule_editor_widget)
        rule_form.addRow(self.lbl_rule_width_ms, self.spin_rule_width_ms)

        self.combo_rule_wavelet = QComboBox(self.rule_editor_widget)
        for wav in ("sym7", "db4", "haar"):
            self.combo_rule_wavelet.addItem(wav, wav)
        self.combo_rule_wavelet.currentIndexChanged.connect(self._on_rule_editor_changed)
        self.lbl_rule_wavelet = QLabel("Wavelet Basis:", self.rule_editor_widget)
        rule_form.addRow(self.lbl_rule_wavelet, self.combo_rule_wavelet)

        self.spin_rule_level = self._make_int_spin(
            self.rule_editor_widget, 1, 10, 1, ""
        )
        self.spin_rule_level.setValue(5)
        self.spin_rule_level.valueChanged.connect(self._on_rule_editor_changed)
        self.lbl_rule_level = QLabel("Wavelet Level:", self.rule_editor_widget)
        rule_form.addRow(self.lbl_rule_level, self.spin_rule_level)

        self.spin_rule_weight = self._make_double_spin(
            self.rule_editor_widget, 0.1, 5.0, 2, 0.1, ""
        )
        self.spin_rule_weight.setValue(1.0)
        self.spin_rule_weight.valueChanged.connect(self._on_rule_editor_changed)
        rule_form.addRow("Rule Weight:", self.spin_rule_weight)

        self.rule_editor_widget.setVisible(False)
        items_layout.addWidget(self.rule_editor_widget)

        harm_form = QFormLayout()
        harm_form.setContentsMargins(0, 0, 0, 0)
        harm_form.setSpacing(4)
        self.spin_min_rule_agreement = self._make_int_spin(
            self.grp_proposal_items, 1, 20, 1, ""
        )
        self.spin_min_rule_agreement.setValue(1)
        self.spin_min_rule_agreement.setToolTip(
            "Minimum number of distinct rules that must agree on a proposal "
            "(1 = any rule; 2+ = consensus)."
        )
        self.spin_min_rule_agreement.valueChanged.connect(
            self._on_config_control_changed
        )
        harm_form.addRow("Min Rules Agreeing:", self.spin_min_rule_agreement)

        self.chk_harmonize_across_channels = QCheckBox(
            "Harmonize Across Channels (merge simultaneous multi-channel hits)",
            self.grp_proposal_items,
        )
        self.chk_harmonize_across_channels.toggled.connect(
            self._on_config_control_changed
        )
        harm_form.addRow(self.chk_harmonize_across_channels)
        items_layout.addLayout(harm_form)

        self.sec_custom_rules.content_layout.addWidget(self.grp_proposal_items)
        step1_layout.addWidget(self.sec_custom_rules)

        body_layout.addWidget(self.sec_step1_detect)

        # ------------------------------------------------------------------
        # Step 2: Link Spikes Across Sweeps (ADS Tracking vs. Fixed Band)
        # ------------------------------------------------------------------
        self.sec_step2_link = _CollapsibleSection(
            "Step 2: Link Spikes Across Sweeps",
            subtitle="ADS drift tracking vs. fixed latency band",
            parent=scroll_content,
            expanded=True,
        )
        step2_w = self.sec_step2_link.content
        step2_layout = self.sec_step2_link.content_layout

        self.chk_use_tracking = QCheckBox(
            "Follow Latency Drift (ADS Tracking)", step2_w
        )
        self.chk_use_tracking.setToolTip(
            "Checked: trace sweep-by-sweep using the existing tracking algorithm so latency "
            "drift (activity-dependent slowing & recovery) stays linked as one unit.\n"
            "Unchecked: group spikes only within a fixed latency band."
        )
        self.chk_use_tracking.toggled.connect(self._on_use_tracking_toggled)
        step2_layout.addWidget(self.chk_use_tracking)

        self.lbl_step2_explain = _make_step_hint("", step2_w)
        step2_layout.addWidget(self.lbl_step2_explain)

        # ADS Tracking parameters
        self.tracking_params_row_widget = QWidget(step2_w)
        track_form = QFormLayout(self.tracking_params_row_widget)
        track_form.setContentsMargins(0, 0, 0, 0)
        track_form.setSpacing(4)

        self.spin_tracking_window_ms = self._make_double_spin(
            self.tracking_params_row_widget, 0.2, 50.0, 1, 0.5, " ms"
        )
        self.spin_tracking_window_ms.setToolTip(
            "Total search window (±half) around the previous sweep's spike latency "
            "when tracing forward/backward"
        )
        self.spin_tracking_window_ms.valueChanged.connect(self._on_config_control_changed)
        track_form.addRow("Step Search Window:", self.spin_tracking_window_ms)

        self.spin_tracking_max_skips = self._make_int_spin(
            self.tracking_params_row_widget, 0, 20, 1, " sweeps"
        )
        self.spin_tracking_max_skips.setToolTip(
            "Consecutive missed sweeps allowed before tracing stops"
        )
        self.spin_tracking_max_skips.valueChanged.connect(self._on_config_control_changed)
        track_form.addRow("Max Consecutive Skips:", self.spin_tracking_max_skips)

        self.chk_adaptive_tracking = QCheckBox(
            "Adaptive Drift Window (predict ADS/recovery velocity)",
            self.tracking_params_row_widget,
        )
        self.chk_adaptive_tracking.setToolTip(
            "Predict sweep-to-sweep latency drift velocity and widen the search window "
            "during rapid slowing/recovery or missed sweeps"
        )
        self.chk_adaptive_tracking.toggled.connect(self._on_config_control_changed)
        track_form.addRow(self.chk_adaptive_tracking)
        step2_layout.addWidget(self.tracking_params_row_widget)

        self.chk_use_ads_discovery = QCheckBox(
            "ADS Fibre-Model Discovery (match 2 Hz slowing & infer fibre type)",
            step2_w,
        )
        self.chk_use_ads_discovery.setToolTip(
            "Run an ADS-warped Hough search over candidate peaks to discover fibres "
            "that slow during high-frequency stimulation (e.g., 2 Hz) and pre-fill fibre type"
        )
        self.chk_use_ads_discovery.toggled.connect(self._on_use_ads_discovery_toggled)
        step2_layout.addWidget(self.chk_use_ads_discovery)

        self.ads_lib_row_widget = QWidget(step2_w)
        ads_lib_row = QHBoxLayout(self.ads_lib_row_widget)
        ads_lib_row.setContentsMargins(18, 0, 0, 0)
        ads_lib_row.setSpacing(4)
        ads_lib_row.addWidget(QLabel("ADS Library JSON:", self.ads_lib_row_widget))
        self.edit_ads_library_path = QLineEdit(self.ads_lib_row_widget)
        self.edit_ads_library_path.setPlaceholderText("Built-in default prototypes")
        self.edit_ads_library_path.setToolTip(
            "Optional JSON library created by scripts/build_ads_library.py. "
            "Leave blank to use built-in starter prototypes."
        )
        self.edit_ads_library_path.editingFinished.connect(self._on_config_control_changed)
        ads_lib_row.addWidget(self.edit_ads_library_path, 1)
        self.btn_browse_ads_library = QPushButton("Browse...", self.ads_lib_row_widget)
        self.btn_browse_ads_library.clicked.connect(self._on_browse_ads_library)
        ads_lib_row.addWidget(self.btn_browse_ads_library)
        step2_layout.addWidget(self.ads_lib_row_widget)

        # Band & merge tolerances
        band_form = QFormLayout()
        band_form.setContentsMargins(0, 0, 0, 0)
        band_form.setSpacing(4)

        self.spin_tolerance_ms = self._make_double_spin(
            step2_w, 0.1, 50.0, 2, 0.1, " ms"
        )
        self.spin_tolerance_ms.setToolTip(
            "Fixed-band latency tolerance (±ms) and template refinement search radius"
        )
        band_form.addRow("Band Latency Tolerance:", self.spin_tolerance_ms)

        self.spin_merge_tolerance_ms = self._make_double_spin(
            step2_w, 0.1, 50.0, 2, 0.1, " ms"
        )
        self.spin_merge_tolerance_ms.setToolTip(
            "Tracks closer than this tolerance are merged as duplicates"
        )
        band_form.addRow("Duplicate Merge Tolerance:", self.spin_merge_tolerance_ms)
        step2_layout.addLayout(band_form)

        body_layout.addWidget(self.sec_step2_link)

        # ------------------------------------------------------------------
        # Step 3: Refine & Recover Missed Sweeps (Template Pass)
        # ------------------------------------------------------------------
        self.sec_step3_refine = _CollapsibleSection(
            "Step 3: Refine & Recover Missed Sweeps",
            subtitle="optional multi-channel template pass",
            parent=scroll_content,
            expanded=False,
        )
        self.grp_template_refine = QWidget(self.sec_step3_refine.content)
        tr_vbox = QVBoxLayout(self.grp_template_refine)
        tr_vbox.setContentsMargins(0, 0, 0, 0)
        tr_vbox.setSpacing(6)

        tr_vbox.addWidget(
            _make_step_hint(
                "Builds a multi-channel average spike template from Step 2's hits and "
                "re-scans along the track (interpolating across skips) to recover weaker sweeps.",
                self.grp_template_refine,
            )
        )

        tr_form = QFormLayout()
        tr_form.setContentsMargins(0, 0, 0, 0)
        tr_form.setSpacing(4)

        self.chk_template_refine = QCheckBox(
            "Enable Multi-Channel Template Refinement", self.grp_template_refine
        )
        self.chk_template_refine.setToolTip(
            "Build a waveform template from detected hits to recover weaker sweeps along the track"
        )
        self.chk_template_refine.toggled.connect(self._on_config_control_changed)
        tr_form.addRow(self.chk_template_refine)

        self.spin_template_corr = QDoubleSpinBox(self.grp_template_refine)
        self.spin_template_corr.setRange(0.05, 1.0)
        self.spin_template_corr.setDecimals(2)
        self.spin_template_corr.setSingleStep(0.05)
        self.spin_template_corr.setToolTip(
            "Minimum normalized template correlation (0–1) to accept a recovered sweep"
        )
        self.spin_template_corr.valueChanged.connect(self._on_config_control_changed)
        tr_form.addRow("Correlation Threshold:", self.spin_template_corr)

        self.spin_max_template_sweeps = QSpinBox(self.grp_template_refine)
        self.spin_max_template_sweeps.setRange(10, 100000)
        self.spin_max_template_sweeps.setSingleStep(100)
        self.spin_max_template_sweeps.setToolTip(
            "Maximum number of recent sweeps to scan during template refinement"
        )
        self.spin_max_template_sweeps.valueChanged.connect(
            self._on_config_control_changed
        )
        tr_form.addRow("Max Refine Sweeps:", self.spin_max_template_sweeps)
        tr_vbox.addLayout(tr_form)

        self.sec_step3_refine.content_layout.addWidget(self.grp_template_refine)
        body_layout.addWidget(self.sec_step3_refine)

        # ------------------------------------------------------------------
        # Step 4: Filter, Deduplicate & Rank Proposals
        # ------------------------------------------------------------------
        self.sec_step4_filter = _CollapsibleSection(
            "Step 4: Filter & Rank Proposals",
            subtitle="min sweeps, max jitter & candidate limits",
            parent=scroll_content,
            expanded=False,
        )
        # Backward-compatible alias
        self.sec_advanced = self.sec_step4_filter

        self.grp_clustering = QWidget(self.sec_step4_filter.content)
        cl_vbox = QVBoxLayout(self.grp_clustering)
        cl_vbox.setContentsMargins(0, 0, 0, 0)
        cl_vbox.setSpacing(6)

        cl_vbox.addWidget(
            _make_step_hint(
                "Keeps tracks that have enough sweeps and low random jitter (smooth ADS drift "
                "is allowed when tracking is on), suppresses overlap with accepted units, and "
                "ranks the strongest candidates.",
                self.grp_clustering,
            )
        )

        cl_form = QFormLayout()
        cl_form.setContentsMargins(0, 0, 0, 0)
        cl_form.setSpacing(4)

        self.spin_min_hits = self._make_int_spin(
            self.grp_clustering, 1, 1000, 1, " sweeps"
        )
        self.spin_min_hits.setToolTip(
            "Minimum number of sweeps a unit must appear on to be proposed"
        )
        cl_form.addRow("Min Sweeps (Hits):", self.spin_min_hits)

        self.spin_max_jitter_ms = self._make_double_spin(
            self.grp_clustering, 0.05, 50.0, 2, 0.1, " ms"
        )
        self.spin_max_jitter_ms.setToolTip(
            "Maximum random latency jitter allowed (smooth ADS drift is excluded when drift tracking is on)"
        )
        cl_form.addRow("Max Random Jitter:", self.spin_max_jitter_ms)

        self.spin_max_candidates = self._make_int_spin(
            self.grp_clustering, 1, 100, 1, ""
        )
        self.spin_max_candidates.setToolTip("Maximum total proposals kept per scan")
        cl_form.addRow("Max Total Candidates:", self.spin_max_candidates)

        self.spin_max_per_channel = self._make_int_spin(
            self.grp_clustering, 1, 50, 1, ""
        )
        self.spin_max_per_channel.setToolTip("Maximum proposals kept per channel")
        cl_form.addRow("Max Per Channel:", self.spin_max_per_channel)

        self.spin_overlap_suppress = self._make_double_spin(
            self.grp_clustering, 0.05, 1.0, 2, 0.05, ""
        )
        self.spin_overlap_suppress.setToolTip(
            "Suppress a proposal if more than this fraction of its sweeps already belong to an accepted unit"
        )
        cl_form.addRow("Accepted Overlap Suppress:", self.spin_overlap_suppress)

        self.spin_reactivation_margin = self._make_double_spin(
            self.grp_clustering, 0.0, 1.0, 2, 0.05, ""
        )
        self.spin_reactivation_margin.setToolTip(
            "Score increase required to revive a previously discarded candidate on rescan"
        )
        cl_form.addRow("Reactivation Score Margin:", self.spin_reactivation_margin)

        for spin in (
            self.spin_blank_ms,
            self.spin_end_blank_ms,
            self.spin_max_latency_ms,
            self.spin_tolerance_ms,
            self.spin_merge_tolerance_ms,
            self.spin_min_hits,
            self.spin_max_jitter_ms,
            self.spin_max_candidates,
            self.spin_max_per_channel,
            self.spin_overlap_suppress,
            self.spin_reactivation_margin,
        ):
            spin.valueChanged.connect(self._on_config_control_changed)

        cl_vbox.addLayout(cl_form)
        self.sec_step4_filter.content_layout.addWidget(self.grp_clustering)
        body_layout.addWidget(self.sec_step4_filter)

        # ------------------------------------------------------------------
        # Live Auto-Scan Schedule
        # ------------------------------------------------------------------
        self.sec_live_timing = _CollapsibleSection(
            "Live Auto-Scan Schedule",
            subtitle="sweep window, recency & scan interval",
            parent=scroll_content,
            expanded=False,
        )
        self.grp_live_cadence = QWidget(self.sec_live_timing.content)
        live_vbox = QVBoxLayout(self.grp_live_cadence)
        live_vbox.setContentsMargins(0, 0, 0, 0)
        live_vbox.setSpacing(6)

        live_vbox.addWidget(
            _make_step_hint(
                "Controls how often and how many recent sweeps are scanned automatically "
                "while streaming live data.",
                self.grp_live_cadence,
            )
        )

        live_form = QFormLayout()
        live_form.setContentsMargins(0, 0, 0, 0)
        live_form.setSpacing(4)

        self.spin_live_window_sweeps = self._make_int_spin(
            self.grp_live_cadence, 5, 5000, 5, ""
        )
        live_form.addRow("Live Scan Window (sweeps):", self.spin_live_window_sweeps)

        self.spin_recency_sweeps = self._make_int_spin(
            self.grp_live_cadence, 1, 1000, 1, ""
        )
        live_form.addRow("Recency Window (sweeps):", self.spin_recency_sweeps)

        self.spin_scan_interval_ms = self._make_int_spin(
            self.grp_live_cadence, 100, 60000, 100, " ms"
        )
        live_form.addRow("Scan Interval:", self.spin_scan_interval_ms)

        self.spin_review_quiet_ms = self._make_int_spin(
            self.grp_live_cadence, 0, 60000, 100, " ms"
        )
        live_form.addRow("Review Quiet Period:", self.spin_review_quiet_ms)

        self.spin_max_scan_sweeps = self._make_int_spin(
            self.grp_live_cadence, 100, 500000, 500, ""
        )
        live_form.addRow("Max Scan Sweeps (Offline):", self.spin_max_scan_sweeps)

        for spin in (
            self.spin_live_window_sweeps,
            self.spin_recency_sweeps,
            self.spin_scan_interval_ms,
            self.spin_review_quiet_ms,
            self.spin_max_scan_sweeps,
        ):
            spin.valueChanged.connect(self._on_config_control_changed)

        live_vbox.addLayout(live_form)
        self.sec_live_timing.content_layout.addWidget(self.grp_live_cadence)
        body_layout.addWidget(self.sec_live_timing)

        body_layout.addStretch(1)

        scroll.setWidget(scroll_content)
        root_layout.addWidget(scroll, 1)

        self._rebuild_extra_param_controls(self._selected_algorithm())
        if state is not None:
            self.set_state(state)
        else:
            self.sync_from_state()

    # ------------------------------------------------------------------
    # Widget construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _make_double_spin(
        parent: QWidget,
        min_val: float,
        max_val: float,
        decimals: int,
        step: float,
        suffix: str,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(parent)
        spin.setRange(float(min_val), float(max_val))
        spin.setDecimals(int(decimals))
        spin.setSingleStep(float(step))
        if suffix:
            spin.setSuffix(suffix)
        return spin

    @staticmethod
    def _make_int_spin(
        parent: QWidget,
        min_val: int,
        max_val: int,
        step: int,
        suffix: str,
    ) -> QSpinBox:
        spin = QSpinBox(parent)
        spin.setRange(int(min_val), int(max_val))
        spin.setSingleStep(int(step))
        if suffix:
            spin.setSuffix(suffix)
        return spin

    def _populate_algorithm_combo(self) -> None:
        with QSignalBlocker(self.combo_algorithm):
            self.combo_algorithm.clear()
            for plugin in SpikeDetectorRegistry.list_detectors():
                self.combo_algorithm.addItem(plugin.display_name, plugin.name)

    def _populate_rule_algo_combo(self) -> None:
        with QSignalBlocker(self.combo_rule_algo):
            self.combo_rule_algo.clear()
            self.combo_rule_algo.addItem("Peak Crossing (std / mV)", "peak_crossing")
            self.combo_rule_algo.addItem("Template Matching (Shape)", "template")
            self.combo_rule_algo.addItem("Wavelet Denoised Peak", "wavelet")
            builtin = {"basic", "zscore", "template", "wavelet"}
            for plugin in SpikeDetectorRegistry.list_detectors():
                if plugin.name not in builtin:
                    self.combo_rule_algo.addItem(plugin.display_name, plugin.name)

    def _selected_algorithm(self) -> str:
        if self.combo_algorithm.count() > 0:
            val = self.combo_algorithm.currentData()
            if val:
                return str(val)
        return "zscore"

    # ------------------------------------------------------------------
    # State lifecycle
    # ------------------------------------------------------------------
    def unset_connections(self) -> None:
        for sig, slot in list(self._state_connections):
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._state_connections.clear()

    def closeEvent(self, event) -> None:
        self.unset_connections()
        super().closeEvent(event)

    def setState(self, state: Optional[ViewerState]) -> None:
        self.set_state(state)

    def set_state(self, state: Optional[ViewerState]) -> None:
        self.unset_connections()
        self.state = state
        if self.state is not None:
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
                ("onUnitListChanged", self._on_units_changed),
            ]
            for sig_name, slot in mappings:
                sig = getattr(self.state, sig_name, None)
                if sig is not None and hasattr(sig, "connect"):
                    try:
                        sig.connect(slot)
                        self._state_connections.append((sig, slot))
                    except (TypeError, RuntimeError):
                        pass
        self._update_offline_mode_ui()
        self.sync_from_state()

    def _update_offline_mode_ui(self, *args) -> None:
        offline = (
            bool(getattr(self.state, "offline_mode", False))
            if self.state is not None
            else False
        )
        show_live = not offline
        if hasattr(self, "chk_auto_scan"):
            self.chk_auto_scan.setVisible(show_live)
        if hasattr(self, "grp_live_cadence"):
            self.grp_live_cadence.setVisible(show_live)

    # ------------------------------------------------------------------
    # Dynamic detector parameter schema controls
    # ------------------------------------------------------------------
    def _rebuild_extra_param_controls(
        self,
        algorithm: str,
        initial_values: Optional[Dict[str, Any]] = None,
    ) -> None:
        while self.extra_params_layout.rowCount() > 0:
            self.extra_params_layout.removeRow(0)
        self.extra_param_controls.clear()

        detector = SpikeDetectorRegistry.get(algorithm)
        self.lbl_algo_description.setText(str(getattr(detector, "description", "") or ""))
        for spec in detector.param_schema():
            ctrl = self._create_param_widget(spec)
            self.extra_param_controls[spec.name] = ctrl
            self.extra_params_layout.addRow(f"{spec.label}:", ctrl)
        self.extra_params_widget.setVisible(len(self.extra_param_controls) > 0)

        if initial_values is not None:
            self._write_extra_params(initial_values)

    def _create_param_widget(self, spec: DetectorParamSpec) -> QWidget:
        if spec.param_type == "bool":
            w = QCheckBox(self.extra_params_widget)
            w.setChecked(bool(spec.default))
            w.toggled.connect(lambda _v, n=spec.name: self._on_extra_param_changed(n))
            return w
        if spec.param_type == "choice":
            w = QComboBox(self.extra_params_widget)
            for ch in spec.choices or []:
                w.addItem(str(ch), ch)
            idx = w.findData(spec.default)
            if idx >= 0:
                w.setCurrentIndex(idx)
            w.currentIndexChanged.connect(
                lambda _v, n=spec.name: self._on_extra_param_changed(n)
            )
            return w
        if spec.param_type == "int":
            w = QSpinBox(self.extra_params_widget)
            w.setRange(int(spec.min_val), int(spec.max_val))
            w.setSingleStep(max(1, int(spec.step)))
            w.setValue(int(spec.default))
            w.valueChanged.connect(
                lambda _v, n=spec.name: self._on_extra_param_changed(n)
            )
            return w
        w = QDoubleSpinBox(self.extra_params_widget)
        w.setDecimals(int(spec.decimals))
        w.setRange(float(spec.min_val), float(spec.max_val))
        w.setSingleStep(float(spec.step))
        w.setValue(float(spec.default))
        w.valueChanged.connect(
            lambda _v, n=spec.name: self._on_extra_param_changed(n)
        )
        return w

    def _read_extra_params(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name, w in self.extra_param_controls.items():
            if isinstance(w, QCheckBox):
                out[name] = bool(w.isChecked())
            elif isinstance(w, QComboBox):
                out[name] = (
                    w.currentData() if w.currentData() is not None else w.currentText()
                )
            elif isinstance(w, QSpinBox):
                out[name] = int(w.value())
            elif isinstance(w, QDoubleSpinBox):
                out[name] = float(w.value())
        return out

    def _write_extra_params(self, params: Dict[str, Any]) -> None:
        for name, w in self.extra_param_controls.items():
            if name not in params:
                continue
            val = params[name]
            with QSignalBlocker(w):
                if isinstance(w, QCheckBox):
                    w.setChecked(bool(val))
                elif isinstance(w, QComboBox):
                    idx = w.findData(val)
                    if idx < 0:
                        idx = w.findText(str(val))
                    if idx >= 0:
                        w.setCurrentIndex(idx)
                elif isinstance(w, QSpinBox):
                    w.setValue(int(val))
                elif isinstance(w, QDoubleSpinBox):
                    w.setValue(float(val))

    def _effective_extra_values(self, cfg: CandidateScanConfig) -> Dict[str, Any]:
        algo = str(cfg.algorithm or "zscore")
        merged: Dict[str, Any] = {}
        if algo == "zscore":
            merged["polarity"] = "both"
            merged["z_thresh"] = float(cfg.min_peak_snr)
            merged["use_mad"] = True
            merged["min_distance_ms"] = float(cfg.min_peak_distance_ms)
        elif algo == "wavelet":
            merged["threshold_sigma"] = float(cfg.min_peak_snr)
        merged.update(dict(cfg.detector_params or {}))
        return merged

    # ------------------------------------------------------------------
    # State -> UI Sync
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
            algo = str(cfg.algorithm or "zscore")
            with QSignalBlocker(self.combo_algorithm):
                idx = self.combo_algorithm.findData(algo)
                if idx < 0:
                    self._populate_algorithm_combo()
                    idx = self.combo_algorithm.findData(algo)
                if idx >= 0:
                    self.combo_algorithm.setCurrentIndex(idx)

            effective_extra = self._effective_extra_values(cfg)
            self._rebuild_extra_param_controls(algo, initial_values=effective_extra)

            enabled_set = set(str(a) for a in (cfg.enabled_algorithms or []))
            for key, chk in self.ensemble_checks.items():
                with QSignalBlocker(chk):
                    chk.setChecked(key in enabled_set)

            with QSignalBlocker(self.chk_auto_scan):
                self.chk_auto_scan.setChecked(
                    bool(getattr(self.state, "auto_scan_live", False))
                    if self.state is not None
                    else False
                )

            with QSignalBlocker(self.chk_template_refine):
                self.chk_template_refine.setChecked(bool(cfg.template_refine))
            with QSignalBlocker(self.spin_template_corr):
                self.spin_template_corr.setValue(float(cfg.template_corr_threshold))
            with QSignalBlocker(self.spin_max_template_sweeps):
                self.spin_max_template_sweeps.setValue(
                    int(cfg.max_template_refine_sweeps)
                )

            with QSignalBlocker(self.spin_blank_ms):
                self.spin_blank_ms.setValue(float(cfg.blank_ms))
            with QSignalBlocker(self.spin_end_blank_ms):
                self.spin_end_blank_ms.setValue(
                    float(getattr(cfg, "end_blank_ms", 5.0) or 0.0)
                )
            with QSignalBlocker(self.spin_max_latency_ms):
                self.spin_max_latency_ms.setValue(
                    float(getattr(cfg, "max_latency_ms", 0.0) or 0.0)
                )
            with QSignalBlocker(self.spin_min_peak_snr):
                self.spin_min_peak_snr.setValue(float(cfg.min_peak_snr))
            with QSignalBlocker(self.spin_min_peak_distance_ms):
                self.spin_min_peak_distance_ms.setValue(
                    float(cfg.min_peak_distance_ms)
                )
            with QSignalBlocker(self.spin_tolerance_ms):
                self.spin_tolerance_ms.setValue(float(cfg.tolerance_ms))
            with QSignalBlocker(self.spin_merge_tolerance_ms):
                self.spin_merge_tolerance_ms.setValue(float(cfg.merge_tolerance_ms))
            with QSignalBlocker(self.spin_min_hits):
                self.spin_min_hits.setValue(int(cfg.min_hits))
            with QSignalBlocker(self.spin_max_jitter_ms):
                self.spin_max_jitter_ms.setValue(float(cfg.max_jitter_ms))
            with QSignalBlocker(self.spin_max_candidates):
                self.spin_max_candidates.setValue(int(cfg.max_candidates))
            with QSignalBlocker(self.spin_max_per_channel):
                self.spin_max_per_channel.setValue(int(cfg.max_per_channel))
            with QSignalBlocker(self.spin_overlap_suppress):
                self.spin_overlap_suppress.setValue(
                    float(cfg.accepted_overlap_suppress)
                )
            with QSignalBlocker(self.spin_reactivation_margin):
                self.spin_reactivation_margin.setValue(
                    float(cfg.reactivation_score_margin)
                )

            with QSignalBlocker(self.spin_live_window_sweeps):
                self.spin_live_window_sweeps.setValue(
                    int(cfg.live_scan_window_sweeps)
                )
            with QSignalBlocker(self.spin_recency_sweeps):
                self.spin_recency_sweeps.setValue(int(cfg.recency_window_sweeps))
            with QSignalBlocker(self.spin_scan_interval_ms):
                self.spin_scan_interval_ms.setValue(int(cfg.scan_interval_ms))
            with QSignalBlocker(self.spin_review_quiet_ms):
                self.spin_review_quiet_ms.setValue(int(cfg.review_quiet_ms))
            with QSignalBlocker(self.spin_max_scan_sweeps):
                self.spin_max_scan_sweeps.setValue(int(cfg.max_scan_sweeps))

            use_tracking = bool(getattr(cfg, "use_tracking", True))
            with QSignalBlocker(self.chk_use_tracking):
                self.chk_use_tracking.setChecked(use_tracking)
            with QSignalBlocker(self.spin_tracking_window_ms):
                self.spin_tracking_window_ms.setValue(
                    float(getattr(cfg, "tracking_window_ms", 4.0) or 4.0)
                )
            with QSignalBlocker(self.spin_tracking_max_skips):
                self.spin_tracking_max_skips.setValue(
                    max(0, int(getattr(cfg, "tracking_max_skips", 2)))
                )
            with QSignalBlocker(self.chk_adaptive_tracking):
                self.chk_adaptive_tracking.setChecked(
                    bool(getattr(cfg, "adaptive_tracking", True))
                )
            use_ads = bool(getattr(cfg, "use_ads_discovery", False))
            with QSignalBlocker(self.chk_use_ads_discovery):
                self.chk_use_ads_discovery.setChecked(use_ads)
            with QSignalBlocker(self.edit_ads_library_path):
                self.edit_ads_library_path.setText(
                    str(getattr(cfg, "ads_library_path", "") or "")
                )
            self.ads_lib_row_widget.setEnabled(use_ads)
            self.tracking_params_row_widget.setEnabled(use_tracking)

            with QSignalBlocker(self.spin_min_rule_agreement):
                self.spin_min_rule_agreement.setValue(
                    max(1, int(getattr(cfg, "min_rule_agreement", 1) or 1))
                )
            with QSignalBlocker(self.chk_harmonize_across_channels):
                self.chk_harmonize_across_channels.setChecked(
                    bool(getattr(cfg, "harmonize_across_channels", False))
                )
            self._proposal_items = [
                ProposalDetectorItem.from_dict(it)
                for it in (getattr(cfg, "proposal_items", None) or [])
            ]
            self._proposal_assignments = [
                ProposalAssignment.from_dict(a)
                for a in (getattr(cfg, "proposal_assignments", None) or [])
            ]

            self._refresh_scan_channels_list()
            self._update_scan_channels_visibility()
            self._refresh_rule_channel_and_shape_combos()
            self._refresh_proposal_items_list()
            self._refresh_assignments_table()
            self._update_custom_rules_ui_state(auto_expand=bool(self._proposal_items))
            self._update_pipeline_explanations()
            self._refresh_candidates_list()
            self._update_status_label()
        finally:
            self._syncing = False

    def _update_scan_channels_visibility(self) -> None:
        show_picker = not self.chk_scan_use_active_channels.isChecked()
        self.list_scan_channels.setVisible(show_picker)
        self.btn_scan_channels_all.setVisible(show_picker)
        self.btn_scan_channels_none.setVisible(show_picker)

    def _update_custom_rules_ui_state(self, *, auto_expand: bool = False) -> None:
        enabled_count = sum(1 for r in self._proposal_items if r.enabled)
        total_count = len(self._proposal_items)
        if total_count > 0:
            self.sec_custom_rules.set_badge(f"({enabled_count}/{total_count} active)")
        else:
            self.sec_custom_rules.set_badge("")
        if auto_expand and total_count > 0:
            self.sec_custom_rules.set_expanded(True)

        has_active_rules = enabled_count > 0
        self.lbl_custom_rules_notice.setVisible(has_active_rules)
        if has_active_rules:
            self.lbl_custom_rules_notice.setText(
                f"Step 1 is using {enabled_count} custom rule(s) below (overrides single Detector above)."
            )
        self.combo_algorithm.setEnabled(not has_active_rules)
        self.spin_min_peak_snr.setEnabled(not has_active_rules)
        self._update_pipeline_explanations()

    def _update_pipeline_explanations(self) -> None:
        """Keep the 4-step pipeline summary, step explanations, and badges synced."""
        enabled_rules = [r for r in self._proposal_items if r.enabled]
        ensemble = [
            key for key, chk in self.ensemble_checks.items() if chk.isChecked()
        ]
        if enabled_rules:
            agree = int(self.spin_min_rule_agreement.value())
            step1_short = f"{len(enabled_rules)} custom rule(s)" + (
                f", ≥{agree} agree" if agree > 1 else ""
            )
        elif len(ensemble) > 1:
            step1_short = f"Ensemble ({' + '.join(ensemble)}, ≥{self.spin_min_peak_snr.value():.2g}σ)"
        else:
            algo_label = self.combo_algorithm.currentText() or self._selected_algorithm()
            step1_short = (
                f"{algo_label} (≥{self.spin_min_peak_snr.value():.2g}σ, "
                f"blank {self.spin_blank_ms.value():.1f} ms)"
            )
        self.sec_step1_detect.set_badge(f"— {step1_short}")

        use_track = bool(self.chk_use_tracking.isChecked())
        win_ms = float(self.spin_tracking_window_ms.value())
        half_ms = win_ms / 2.0
        skips = int(self.spin_tracking_max_skips.value())
        tol_ms = float(self.spin_tolerance_ms.value())
        if use_track:
            step2_short = f"ADS Trace (±{half_ms:.1f} ms/sweep, ≤{skips} skips)"
            self.lbl_step2_explain.setText(
                f"Traces forward & backward sweep-by-sweep using the existing tracking algorithm. "
                f"Each detected spike updates the next sweep's search window (±{half_ms:.1f} ms/sweep, "
                f"up to {skips} missed sweep{'s' if skips != 1 else ''}), so activity-dependent slowing "
                f"(ADS) and recovery stay linked as one unit."
            )
        else:
            step2_short = f"Fixed Band (±{tol_ms:.2f} ms)"
            self.lbl_step2_explain.setText(
                f"Groups peaks that recur within a fixed ±{tol_ms:.2f} ms latency window across sweeps. "
                f"Does not follow latency drift — enable ADS Tracking above if units slow down across sweeps."
            )
        self.sec_step2_link.set_badge(f"— {step2_short}")

        refine_on = bool(self.chk_template_refine.isChecked())
        corr = float(self.spin_template_corr.value())
        step3_short = f"Template (corr ≥ {corr:.2f})" if refine_on else "Off"
        self.sec_step3_refine.set_badge(f"— {step3_short}")
        self.spin_template_corr.setEnabled(refine_on)
        self.spin_max_template_sweeps.setEnabled(refine_on)

        min_hits = int(self.spin_min_hits.value())
        max_jit = float(self.spin_max_jitter_ms.value())
        max_cand = int(self.spin_max_candidates.value())
        step4_short = f"≥{min_hits} sweeps, ≤{max_jit:.1f} ms jitter, max {max_cand}"
        self.sec_step4_filter.set_badge(f"— {step4_short}")

        iv_s = float(self.spin_scan_interval_ms.value()) / 1000.0
        live_win = int(self.spin_live_window_sweeps.value())
        self.sec_live_timing.set_badge(f"— every {iv_s:.1f} s, last {live_win} sweeps")

        self.lbl_pipeline_summary.setText(
            f"<b>Pipeline:</b> "
            f"<b>1. Detect:</b> {step1_short} &rarr; "
            f"<b>2. Link:</b> {step2_short} &rarr; "
            f"<b>3. Refine:</b> {step3_short} &rarr; "
            f"<b>4. Filter:</b> {step4_short}"
        )

    def _selected_scan_channels(self) -> List[str]:
        if self.chk_scan_use_active_channels.isChecked():
            return []
        selected: List[str] = []
        for row in range(self.list_scan_channels.count()):
            item = self.list_scan_channels.item(row)
            if item is not None and item.checkState() == Qt.Checked:
                ch = str(item.data(Qt.UserRole) or item.text() or "").strip()
                if ch:
                    selected.append(ch)
        return selected

    def _update_scan_channels_summary(self) -> None:
        if self.chk_scan_use_active_channels.isChecked():
            active = (
                list(self.state._candidate_scan_channels())
                if self.state is not None and hasattr(self.state, "_candidate_scan_channels")
                else []
            )
            if active:
                preview = ", ".join(active[:4])
                if len(active) > 4:
                    preview += f", +{len(active) - 4} more"
                self.lbl_scan_channels_summary.setText(f"Scanning: Auto ({preview})")
            else:
                self.lbl_scan_channels_summary.setText("Scanning: Auto (Active Channels)")
        else:
            sel = self._selected_scan_channels()
            total = self.list_scan_channels.count()
            if sel:
                preview = ", ".join(sel[:4])
                if len(sel) > 4:
                    preview += f", +{len(sel) - 4} more"
                self.lbl_scan_channels_summary.setText(
                    f"Scanning: {len(sel)} of {total} channels ({preview})"
                )
            else:
                self.lbl_scan_channels_summary.setText(
                    "Scanning: None selected (check channels below or enable Auto)"
                )

    def _refresh_scan_channels_list(self) -> None:
        avail: List[str] = []
        configured: List[str] = []
        active_default: List[str] = []
        if self.state is not None:
            if hasattr(self.state, "get_available_channels"):
                try:
                    avail = [str(c) for c in (self.state.get_available_channels() or []) if str(c).strip()]
                except Exception:
                    avail = []
            configured = [
                str(c).strip()
                for c in (getattr(self.state.candidate_config, "scan_channels", None) or [])
                if str(c).strip()
            ]
            if hasattr(self.state, "_candidate_scan_channels"):
                try:
                    active_default = list(self.state._candidate_scan_channels())
                except Exception:
                    active_default = []

        use_auto = len(configured) == 0
        checked_set = set(active_default if use_auto else configured)
        all_channels = list(avail)
        for ch in configured:
            if ch not in all_channels:
                all_channels.append(ch)

        with QSignalBlocker(self.chk_scan_use_active_channels):
            self.chk_scan_use_active_channels.setChecked(use_auto)

        with QSignalBlocker(self.list_scan_channels):
            self.list_scan_channels.clear()
            for ch in all_channels:
                item = QListWidgetItem(ch)
                item.setData(Qt.UserRole, ch)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if ch in checked_set else Qt.Unchecked)
                self.list_scan_channels.addItem(item)

        self._update_scan_channels_summary()

    # ------------------------------------------------------------------
    # Proposal Detector Items & Rule Editor
    # ------------------------------------------------------------------
    def _refresh_rule_channel_and_shape_combos(self) -> None:
        avail: List[str] = []
        unit_names: List[str] = []
        if self.state is not None:
            if hasattr(self.state, "get_available_channels"):
                try:
                    avail = [
                        str(c).strip()
                        for c in (self.state.get_available_channels() or [])
                        if str(c).strip()
                    ]
                except Exception:
                    avail = []
            for sg in getattr(self.state, "spike_groups", None) or []:
                ev = getattr(sg, "event", None)
                uname = str(getattr(ev, "name", "") or "").strip()
                if uname and uname not in unit_names:
                    # Only include units that have at least one spike
                    idx_arr = getattr(sg, "idx_arr", None) or []
                    if any(x is not None for x in idx_arr):
                        unit_names.append(uname)

        self._refresh_rule_channels_list()

        prev_shape = self.combo_rule_shape.currentData()
        with QSignalBlocker(self.combo_rule_shape):
            self.combo_rule_shape.clear()
            for key in TEMPLATE_SHAPES:
                label = TEMPLATE_SHAPE_LABELS.get(key, key).strip()
                self.combo_rule_shape.addItem(label, key)
            for uname in unit_names:
                self.combo_rule_shape.addItem(f"Unit: {uname}", f"unit:{uname}")
            if prev_shape:
                idx = self.combo_rule_shape.findData(prev_shape)
                if idx >= 0:
                    self.combo_rule_shape.setCurrentIndex(idx)

    def _refresh_rule_channels_list(
        self, rule_channels: Optional[List[str]] = None
    ) -> None:
        avail: List[str] = []
        if self.state is not None and hasattr(self.state, "get_available_channels"):
            try:
                avail = [
                    str(c).strip()
                    for c in (self.state.get_available_channels() or [])
                    if str(c).strip()
                ]
            except Exception:
                avail = []
        if rule_channels is None:
            row = self.list_proposal_items.currentRow()
            if 0 <= row < len(self._proposal_items):
                rule_channels = list(self._proposal_items[row].channels)
            else:
                rule_channels = []
        selected = [str(c).strip() for c in rule_channels if str(c).strip()]
        all_channels = list(avail)
        for ch in selected:
            if ch not in all_channels:
                all_channels.append(ch)
        use_global = len(selected) == 0
        checked_set = set(selected)
        with (
            QSignalBlocker(self.chk_rule_use_global_channels),
            QSignalBlocker(self.list_rule_channels),
        ):
            self.chk_rule_use_global_channels.setChecked(use_global)
            self.list_rule_channels.clear()
            for ch in all_channels:
                item = QListWidgetItem(ch)
                item.setData(Qt.UserRole, ch)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if ch in checked_set else Qt.Unchecked)
                self.list_rule_channels.addItem(item)

    def _selected_rule_channels(self) -> List[str]:
        if self.chk_rule_use_global_channels.isChecked():
            return []
        selected: List[str] = []
        for row in range(self.list_rule_channels.count()):
            item = self.list_rule_channels.item(row)
            if item is not None and item.checkState() == Qt.Checked:
                ch = str(item.data(Qt.UserRole) or item.text() or "").strip()
                if ch:
                    selected.append(ch)
        return selected

    def _populate_rule_unit_combo(self, algo: str, current_unit: str = "") -> None:
        algo_l = str(algo or "peak_crossing").strip().lower()
        with QSignalBlocker(self.combo_rule_unit):
            self.combo_rule_unit.clear()
            if algo_l == "template":
                self.combo_rule_unit.addItem("corr", "corr")
            elif algo_l in ("peak_crossing", "zscore", "basic"):
                self.combo_rule_unit.addItem("std", "std")
                self.combo_rule_unit.addItem("mV", "mV")
                self.combo_rule_unit.addItem("uV", "uV")
            else:
                self.combo_rule_unit.addItem("std", "std")
            if current_unit:
                idx = self.combo_rule_unit.findData(current_unit)
                if idx >= 0:
                    self.combo_rule_unit.setCurrentIndex(idx)

    def _update_rule_editor_visibility(self, algo: str, unit: str) -> None:
        algo_l = str(algo or "peak_crossing").strip().lower()
        unit_l = str(unit or "std").strip().lower()
        is_peak = algo_l in ("peak_crossing", "zscore", "basic")
        is_tpl = algo_l == "template"
        is_wav = algo_l == "wavelet"

        self.lbl_rule_polarity.setVisible(is_peak)
        self.combo_rule_polarity.setVisible(is_peak)
        self.chk_rule_use_mad.setVisible(is_peak and unit_l == "std")

        self.lbl_rule_shape.setVisible(is_tpl)
        self.combo_rule_shape.setVisible(is_tpl)
        self.lbl_rule_width_ms.setVisible(is_tpl)
        self.spin_rule_width_ms.setVisible(is_tpl)

        self.lbl_rule_wavelet.setVisible(is_wav)
        self.combo_rule_wavelet.setVisible(is_wav)
        self.lbl_rule_level.setVisible(is_wav)
        self.spin_rule_level.setVisible(is_wav)

        with QSignalBlocker(self.spin_rule_threshold):
            if is_tpl:
                self.spin_rule_threshold.setRange(0.05, 1.0)
                self.spin_rule_threshold.setDecimals(2)
                self.spin_rule_threshold.setSingleStep(0.05)
            elif is_peak and unit_l in ("mv", "uv"):
                self.spin_rule_threshold.setRange(0.0001, 100000.0)
                self.spin_rule_threshold.setDecimals(4 if unit_l == "mv" else 2)
                self.spin_rule_threshold.setSingleStep(0.05 if unit_l == "mv" else 10.0)
            else:
                self.spin_rule_threshold.setRange(0.5, 50.0)
                self.spin_rule_threshold.setDecimals(2)
                self.spin_rule_threshold.setSingleStep(0.25)

    def _refresh_proposal_items_list(
        self, selected_row: Optional[int] = None
    ) -> None:
        if selected_row is None:
            selected_row = self.list_proposal_items.currentRow()
        with QSignalBlocker(self.list_proposal_items):
            self.list_proposal_items.clear()
            for idx, rule in enumerate(self._proposal_items):
                item = QListWidgetItem(rule.display_label())
                item.setData(Qt.UserRole, idx)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if rule.enabled else Qt.Unchecked)
                self.list_proposal_items.addItem(item)
            if self._proposal_items:
                if selected_row is None or selected_row < 0:
                    selected_row = 0
                selected_row = min(selected_row, len(self._proposal_items) - 1)
                self.list_proposal_items.setCurrentRow(selected_row)
            else:
                selected_row = -1

        has_sel = 0 <= selected_row < len(self._proposal_items)
        self.btn_duplicate_rule.setEnabled(has_sel)
        self.btn_remove_rule.setEnabled(has_sel)
        self._load_rule_into_editor(selected_row if has_sel else -1)
        self._update_custom_rules_ui_state()

    def _load_rule_into_editor(self, row: int) -> None:
        if not (0 <= row < len(self._proposal_items)):
            self.rule_editor_widget.setVisible(False)
            return
        rule = self._proposal_items[row]
        self.rule_editor_widget.setVisible(True)
        algo_key = (
            "peak_crossing"
            if rule.algorithm in ("peak_crossing", "zscore", "basic")
            else rule.algorithm
        )
        with (
            QSignalBlocker(self.edit_rule_name),
            QSignalBlocker(self.combo_rule_algo),
            QSignalBlocker(self.spin_rule_threshold),
            QSignalBlocker(self.combo_rule_unit),
            QSignalBlocker(self.combo_rule_polarity),
            QSignalBlocker(self.chk_rule_use_mad),
            QSignalBlocker(self.combo_rule_shape),
            QSignalBlocker(self.spin_rule_width_ms),
            QSignalBlocker(self.combo_rule_wavelet),
            QSignalBlocker(self.spin_rule_level),
            QSignalBlocker(self.spin_rule_weight),
        ):
            self.edit_rule_name.setText(rule.name)
            aidx = self.combo_rule_algo.findData(algo_key)
            if aidx < 0:
                self._populate_rule_algo_combo()
                aidx = self.combo_rule_algo.findData(algo_key)
            if aidx >= 0:
                self.combo_rule_algo.setCurrentIndex(aidx)

            self._refresh_rule_channels_list(list(rule.channels))

            self._populate_rule_unit_combo(algo_key, rule.threshold_unit)
            self._update_rule_editor_visibility(algo_key, rule.threshold_unit)
            self.spin_rule_threshold.setValue(float(rule.threshold))

            pidx = self.combo_rule_polarity.findData(rule.polarity)
            if pidx >= 0:
                self.combo_rule_polarity.setCurrentIndex(pidx)
            self.chk_rule_use_mad.setChecked(bool(rule.params.get("use_mad", True)))

            if rule.template_shape and self.combo_rule_shape.findData(rule.template_shape) < 0:
                self.combo_rule_shape.addItem(rule.template_shape, rule.template_shape)
            sidx = self.combo_rule_shape.findData(rule.template_shape)
            if sidx >= 0:
                self.combo_rule_shape.setCurrentIndex(sidx)
            self.spin_rule_width_ms.setValue(float(rule.template_width_ms))

            wav = str(rule.params.get("wavelet", "sym7"))
            widx = self.combo_rule_wavelet.findData(wav)
            if widx >= 0:
                self.combo_rule_wavelet.setCurrentIndex(widx)
            self.spin_rule_level.setValue(int(rule.params.get("level", 5)))
            self.spin_rule_weight.setValue(float(rule.weight))

    def add_proposal_item(
        self, algorithm: str = "peak_crossing", **kwargs: Any
    ) -> ProposalDetectorItem:
        """Add a new ProposalDetectorItem to the list and push to state."""
        algo_l = str(algorithm or "peak_crossing").strip().lower()
        defaults: Dict[str, Any] = {"algorithm": algo_l, "enabled": True}
        if algo_l == "template":
            defaults.update(
                {
                    "threshold": 0.65,
                    "threshold_unit": "corr",
                    "template_shape": "biphasic_neg_pos",
                    "template_width_ms": 2.0,
                }
            )
        elif algo_l == "wavelet":
            defaults.update(
                {
                    "threshold": float(self.spin_min_peak_snr.value()),
                    "threshold_unit": "std",
                    "params": {"wavelet": "sym7", "level": 5},
                }
            )
        else:
            defaults.update(
                {
                    "threshold": float(self.spin_min_peak_snr.value()),
                    "threshold_unit": "std",
                    "polarity": "both",
                }
            )
        defaults.update(kwargs)
        item = ProposalDetectorItem.from_dict(defaults)
        self._proposal_items.append(item)
        self.sec_custom_rules.set_expanded(True)
        self._refresh_proposal_items_list(selected_row=len(self._proposal_items) - 1)
        self._push_config_to_state()
        return item

    @Slot()
    def _on_duplicate_rule_clicked(self) -> None:
        row = self.list_proposal_items.currentRow()
        if not (0 <= row < len(self._proposal_items)):
            return
        cloned = ProposalDetectorItem.from_dict(self._proposal_items[row].to_dict())
        self._proposal_items.insert(row + 1, cloned)
        self._refresh_proposal_items_list(selected_row=row + 1)
        self._push_config_to_state()

    @Slot()
    def _on_remove_rule_clicked(self) -> None:
        row = self.list_proposal_items.currentRow()
        if not (0 <= row < len(self._proposal_items)):
            return
        self._proposal_items.pop(row)
        next_row = min(row, len(self._proposal_items) - 1) if self._proposal_items else -1
        self._refresh_proposal_items_list(selected_row=next_row)
        self._push_config_to_state()

    @Slot(int)
    def _on_proposal_item_selected(self, row: int) -> None:
        if self._syncing:
            return
        has_sel = 0 <= row < len(self._proposal_items)
        self.btn_duplicate_rule.setEnabled(has_sel)
        self.btn_remove_rule.setEnabled(has_sel)
        self._load_rule_into_editor(row if has_sel else -1)

    @Slot(QListWidgetItem)
    def _on_proposal_item_check_changed(
        self, list_item: Optional[QListWidgetItem] = None
    ) -> None:
        if self._syncing or list_item is None:
            return
        row = self.list_proposal_items.row(list_item)
        if 0 <= row < len(self._proposal_items):
            self._proposal_items[row].enabled = list_item.checkState() == Qt.Checked
            self._update_custom_rules_ui_state()
            self._push_config_to_state()

    @Slot(int)
    def _on_rule_algo_changed(self, *_args) -> None:
        if self._syncing:
            return
        row = self.list_proposal_items.currentRow()
        if not (0 <= row < len(self._proposal_items)):
            return
        algo = str(self.combo_rule_algo.currentData() or "peak_crossing")
        rule = self._proposal_items[row]
        rule.algorithm = algo
        if algo == "template":
            rule.threshold_unit = "corr"
            if rule.threshold > 1.0 or rule.threshold < 0.05:
                rule.threshold = 0.65
        elif algo == "wavelet":
            rule.threshold_unit = "std"
            if rule.threshold < 0.5:
                rule.threshold = 3.0
        else:
            if rule.threshold_unit not in ("std", "mV", "uV"):
                rule.threshold_unit = "std"
            if rule.threshold_unit == "std" and rule.threshold < 0.5:
                rule.threshold = 3.0
        self._load_rule_into_editor(row)
        self._update_proposal_list_row_text(row)
        self._push_config_to_state()

    @Slot(int)
    def _on_rule_unit_changed(self, *_args) -> None:
        if self._syncing:
            return
        row = self.list_proposal_items.currentRow()
        if not (0 <= row < len(self._proposal_items)):
            return
        rule = self._proposal_items[row]
        unit = str(self.combo_rule_unit.currentData() or "std")
        rule.threshold_unit = unit
        if unit == "mV" and rule.threshold > 10.0:
            rule.threshold = 0.2
        elif unit == "std" and rule.threshold < 0.5:
            rule.threshold = 3.0
        self._update_rule_editor_visibility(rule.algorithm, unit)
        with QSignalBlocker(self.spin_rule_threshold):
            self.spin_rule_threshold.setValue(float(rule.threshold))
        self._update_proposal_list_row_text(row)
        self._push_config_to_state()

    @Slot(bool)
    def _on_rule_use_global_channels_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        if checked:
            with QSignalBlocker(self.list_rule_channels):
                for r in range(self.list_rule_channels.count()):
                    it = self.list_rule_channels.item(r)
                    if it is not None:
                        it.setCheckState(Qt.Unchecked)
        self._on_rule_editor_changed()

    @Slot()
    def _on_rule_channels_all_clicked(self) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            with QSignalBlocker(self.chk_rule_use_global_channels):
                self.chk_rule_use_global_channels.setChecked(False)
            with QSignalBlocker(self.list_rule_channels):
                for r in range(self.list_rule_channels.count()):
                    it = self.list_rule_channels.item(r)
                    if it is not None:
                        it.setCheckState(Qt.Checked)
        finally:
            self._syncing = False
        self._on_rule_editor_changed()

    @Slot()
    def _on_rule_channels_none_clicked(self) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            with QSignalBlocker(self.chk_rule_use_global_channels):
                self.chk_rule_use_global_channels.setChecked(False)
            with QSignalBlocker(self.list_rule_channels):
                for r in range(self.list_rule_channels.count()):
                    it = self.list_rule_channels.item(r)
                    if it is not None:
                        it.setCheckState(Qt.Unchecked)
        finally:
            self._syncing = False
        self._on_rule_editor_changed()

    @Slot(QListWidgetItem)
    def _on_rule_channel_item_changed(
        self, _item: Optional[QListWidgetItem] = None
    ) -> None:
        if self._syncing:
            return
        with QSignalBlocker(self.chk_rule_use_global_channels):
            self.chk_rule_use_global_channels.setChecked(False)
        self._on_rule_editor_changed()

    def _on_rule_editor_changed(self, *_args) -> None:
        if self._syncing:
            return
        row = self.list_proposal_items.currentRow()
        if not (0 <= row < len(self._proposal_items)):
            return
        rule = self._proposal_items[row]
        rule.name = str(self.edit_rule_name.text() or "").strip()
        rule.algorithm = str(self.combo_rule_algo.currentData() or "peak_crossing")
        rule.channels = self._selected_rule_channels()
        rule.threshold = float(self.spin_rule_threshold.value())
        rule.threshold_unit = str(self.combo_rule_unit.currentData() or "std")
        rule.polarity = str(self.combo_rule_polarity.currentData() or "both")
        rule.template_shape = str(
            self.combo_rule_shape.currentData() or "biphasic_neg_pos"
        )
        rule.template_width_ms = float(self.spin_rule_width_ms.value())
        rule.weight = float(self.spin_rule_weight.value())
        if rule.algorithm in ("peak_crossing", "zscore", "basic"):
            rule.params["use_mad"] = bool(self.chk_rule_use_mad.isChecked())
        elif rule.algorithm == "wavelet":
            rule.params["wavelet"] = str(self.combo_rule_wavelet.currentData() or "sym7")
            rule.params["level"] = int(self.spin_rule_level.value())
        self._update_proposal_list_row_text(row)
        self._push_config_to_state()

    def _update_proposal_list_row_text(self, row: int) -> None:
        if not (0 <= row < len(self._proposal_items)):
            return
        list_item = self.list_proposal_items.item(row)
        if list_item is not None:
            with QSignalBlocker(self.list_proposal_items):
                list_item.setText(self._proposal_items[row].display_label())

    def _update_candidate_reason_label(self) -> None:
        if self.state is None:
            self.lbl_candidate_reason.setText("")
            self.lbl_candidate_reason.setVisible(False)
            return
        cid = self._selected_candidate_id()
        cand = self.state.candidate_units.get(int(cid)) if cid is not None else None
        reason = str(getattr(cand, "proposal_reason", "") or "").strip() if cand is not None else ""
        if reason:
            self.lbl_candidate_reason.setText(f"<b>Why proposed:</b> {reason}")
            self.lbl_candidate_reason.setVisible(True)
        else:
            self.lbl_candidate_reason.setText("")
            self.lbl_candidate_reason.setVisible(False)

    def _refresh_candidates_list(self) -> None:
        if self.state is None:
            with QSignalBlocker(self.list_candidates):
                self.list_candidates.clear()
            self.btn_accept_candidate.setEnabled(False)
            self.btn_discard_candidate.setEnabled(False)
            self._update_candidate_reason_label()
            return

        sr = 30000.0
        if hasattr(self.state, "_candidate_sampling_rate"):
            try:
                sr = float(self.state._candidate_sampling_rate()) or 30000.0
            except Exception:
                sr = 30000.0
        visible = list(self.state.get_visible_candidates())
        active_id = getattr(self.state, "active_candidate_id", None)

        with QSignalBlocker(self.list_candidates):
            self.list_candidates.clear()
            selected_row = -1
            for idx, cand in enumerate(visible):
                cid = int(cand.candidate_id)
                lat_ms = (float(cand.latency_center_samples) / sr) * 1000.0
                ev = getattr(cand, "evidence", None)
                snr = float(getattr(ev, "median_snr", 0.0) or 0.0)
                jitter = float(getattr(ev, "jitter_ms", 0.0) or 0.0)
                matched = getattr(cand, "matched_rules", None) or []
                rules_badge = f" [{len(matched)} rules]" if len(matched) > 1 else ""
                text = (
                    f"{cand.name} | {cand.channel} | {lat_ms:.2f} ms | "
                    f"score={float(cand.score):.2f} | hits={int(cand.hit_count)} | "
                    f"SNR={snr:.1f} | jitter={jitter:.2f} ms | {cand.algorithm}{rules_badge}"
                )
                item = QListWidgetItem(text)
                item.setData(Qt.UserRole, cid)
                reason = str(getattr(cand, "proposal_reason", "") or "").strip()
                if reason:
                    item.setToolTip(f"Why proposed: {reason}")
                self.list_candidates.addItem(item)
                if active_id is not None and cid == int(active_id):
                    selected_row = idx
            if selected_row >= 0:
                self.list_candidates.setCurrentRow(selected_row)

        has_sel = self._selected_candidate_id() is not None
        self.btn_accept_candidate.setEnabled(has_sel)
        self.btn_discard_candidate.setEnabled(has_sel)
        self._update_candidate_reason_label()

    def _update_status_label(self) -> None:
        if self._scanning:
            self.lbl_scan_status.setText("Scanning...")
            return
        if self.state is None:
            self.lbl_scan_status.setText("Pending: 0 | Dormant: 0 | Discarded: 0")
            return
        units = list(getattr(self.state, "candidate_units", {}).values())
        pending = sum(1 for c in units if getattr(c, "status", "") == "pending")
        dormant = sum(1 for c in units if getattr(c, "status", "") == "dormant")
        discarded = sum(1 for c in units if getattr(c, "status", "") == "discarded")
        self.lbl_scan_status.setText(
            f"Pending: {pending} | Dormant: {dormant} | Discarded: {discarded}"
        )

    # ------------------------------------------------------------------
    # UI -> State push
    # ------------------------------------------------------------------
    def _collect_config_kwargs(self) -> Dict[str, Any]:
        existing_params: Dict[str, Any] = {}
        if self.state is not None:
            existing_params = dict(
                getattr(self.state.candidate_config, "detector_params", {}) or {}
            )
        existing_params.update(self._read_extra_params())
        enabled = [
            key for key, chk in self.ensemble_checks.items() if chk.isChecked()
        ]
        return {
            "algorithm": self._selected_algorithm(),
            "enabled_algorithms": enabled,
            "scan_channels": self._selected_scan_channels(),
            "proposal_items": [item.to_dict() for item in self._proposal_items],
            "proposal_assignments": [a.to_dict() for a in self._proposal_assignments],
            "min_rule_agreement": int(self.spin_min_rule_agreement.value()),
            "harmonize_across_channels": bool(
                self.chk_harmonize_across_channels.isChecked()
            ),
            "detector_params": existing_params,
            "template_refine": bool(self.chk_template_refine.isChecked()),
            "template_corr_threshold": float(self.spin_template_corr.value()),
            "max_template_refine_sweeps": int(self.spin_max_template_sweeps.value()),
            "use_tracking": bool(self.chk_use_tracking.isChecked()),
            "tracking_window_ms": float(self.spin_tracking_window_ms.value()),
            "tracking_max_skips": int(self.spin_tracking_max_skips.value()),
            "adaptive_tracking": bool(self.chk_adaptive_tracking.isChecked()),
            "use_ads_discovery": bool(self.chk_use_ads_discovery.isChecked()),
            "ads_library_path": str(self.edit_ads_library_path.text() or "").strip(),
            "blank_ms": float(self.spin_blank_ms.value()),
            "end_blank_ms": float(self.spin_end_blank_ms.value()),
            "max_latency_ms": float(self.spin_max_latency_ms.value()),
            "min_peak_snr": float(self.spin_min_peak_snr.value()),
            "min_peak_distance_ms": float(self.spin_min_peak_distance_ms.value()),
            "tolerance_ms": float(self.spin_tolerance_ms.value()),
            "merge_tolerance_ms": float(self.spin_merge_tolerance_ms.value()),
            "min_hits": int(self.spin_min_hits.value()),
            "max_jitter_ms": float(self.spin_max_jitter_ms.value()),
            "max_candidates": int(self.spin_max_candidates.value()),
            "max_per_channel": int(self.spin_max_per_channel.value()),
            "accepted_overlap_suppress": float(self.spin_overlap_suppress.value()),
            "reactivation_score_margin": float(self.spin_reactivation_margin.value()),
            "live_scan_window_sweeps": int(self.spin_live_window_sweeps.value()),
            "recency_window_sweeps": int(self.spin_recency_sweeps.value()),
            "scan_interval_ms": int(self.spin_scan_interval_ms.value()),
            "review_quiet_ms": int(self.spin_review_quiet_ms.value()),
            "max_scan_sweeps": int(self.spin_max_scan_sweeps.value()),
        }

    def _push_config_to_state(self) -> None:
        self._update_pipeline_explanations()
        if self.state is None:
            return
        kwargs = self._collect_config_kwargs()
        self._syncing = True
        try:
            self.state.update_candidate_config(**kwargs)
        finally:
            self._syncing = False

    # ------------------------------------------------------------------
    # Slots & Public Actions
    # ------------------------------------------------------------------
    def apply_preset(self, preset_name: str) -> None:
        preset = PROPOSAL_PRESETS.get(preset_name)
        if preset is None:
            return
        with QSignalBlocker(self.combo_preset):
            idx = self.combo_preset.findText(preset_name)
            if idx >= 0:
                self.combo_preset.setCurrentIndex(idx)
        if self.state is not None:
            self.state.update_candidate_config(**preset)
        else:
            self.sync_from_state()

    @Slot(str)
    def _on_preset_selected(self, preset_name: str) -> None:
        if self._syncing:
            return
        self.apply_preset(preset_name)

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

    @Slot(int)
    def _on_algorithm_changed(self, *args) -> None:
        if self._syncing:
            return
        algo = self._selected_algorithm()
        existing = (
            dict(getattr(self.state.candidate_config, "detector_params", {}) or {})
            if self.state is not None
            else {}
        )
        if algo == "zscore":
            existing.setdefault("polarity", "both")
            existing["z_thresh"] = float(self.spin_min_peak_snr.value())
            existing["min_distance_ms"] = float(self.spin_min_peak_distance_ms.value())
        elif algo == "wavelet":
            existing["threshold_sigma"] = float(self.spin_min_peak_snr.value())
        self._rebuild_extra_param_controls(algo, initial_values=existing)
        self._push_config_to_state()

    @Slot(bool)
    def _on_ensemble_toggled(self, _checked: bool) -> None:
        if self._syncing:
            return
        self._push_config_to_state()

    def _on_extra_param_changed(self, param_name: str) -> None:
        if self._syncing:
            return
        ctrl = self.extra_param_controls.get(param_name)
        if ctrl is not None:
            if param_name in ("z_thresh", "threshold_sigma") and isinstance(
                ctrl, (QDoubleSpinBox, QSpinBox)
            ):
                with QSignalBlocker(self.spin_min_peak_snr):
                    self.spin_min_peak_snr.setValue(float(ctrl.value()))
            elif param_name == "min_distance_ms" and isinstance(
                ctrl, (QDoubleSpinBox, QSpinBox)
            ):
                with QSignalBlocker(self.spin_min_peak_distance_ms):
                    self.spin_min_peak_distance_ms.setValue(float(ctrl.value()))
        self._push_config_to_state()

    @Slot(float)
    def _on_snr_spin_changed(self, value: float) -> None:
        if self._syncing:
            return
        for param_name in ("z_thresh", "threshold_sigma"):
            ctrl = self.extra_param_controls.get(param_name)
            if isinstance(ctrl, QDoubleSpinBox):
                with QSignalBlocker(ctrl):
                    ctrl.setValue(float(value))
        self._push_config_to_state()

    @Slot(float)
    def _on_distance_spin_changed(self, value: float) -> None:
        if self._syncing:
            return
        ctrl = self.extra_param_controls.get("min_distance_ms")
        if isinstance(ctrl, QDoubleSpinBox):
            with QSignalBlocker(ctrl):
                ctrl.setValue(float(value))
        self._push_config_to_state()

    @Slot()
    def _on_config_control_changed(self, *args) -> None:
        if self._syncing:
            return
        self._push_config_to_state()

    @Slot(bool)
    def _on_use_tracking_toggled(self, checked: bool) -> None:
        self.tracking_params_row_widget.setEnabled(bool(checked))
        if self._syncing:
            return
        self._push_config_to_state()

    @Slot(bool)
    def _on_use_ads_discovery_toggled(self, checked: bool) -> None:
        self.ads_lib_row_widget.setEnabled(bool(checked))
        if self._syncing:
            return
        self._push_config_to_state()

    @Slot()
    def _on_browse_ads_library(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select ADS Fibre Class Library",
            self.edit_ads_library_path.text() or "",
            "JSON Files (*.json);;All Files (*)",
        )
        if path:
            self.edit_ads_library_path.setText(path)
            self._on_config_control_changed()

    @Slot(bool)
    def _on_scan_use_active_toggled(self, checked: bool) -> None:
        self._update_scan_channels_visibility()
        if self._syncing:
            return
        if checked:
            self._push_config_to_state()
            self._refresh_scan_channels_list()
        else:
            self._push_config_to_state()
            self._update_scan_channels_summary()

    @Slot()
    def _on_scan_channels_all_clicked(self) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            with QSignalBlocker(self.chk_scan_use_active_channels):
                self.chk_scan_use_active_channels.setChecked(False)
            with QSignalBlocker(self.list_scan_channels):
                for row in range(self.list_scan_channels.count()):
                    item = self.list_scan_channels.item(row)
                    if item is not None:
                        item.setCheckState(Qt.Checked)
        finally:
            self._syncing = False
        self._update_scan_channels_visibility()
        self._push_config_to_state()
        self._update_scan_channels_summary()

    @Slot()
    def _on_scan_channels_none_clicked(self) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            with QSignalBlocker(self.chk_scan_use_active_channels):
                self.chk_scan_use_active_channels.setChecked(False)
            with QSignalBlocker(self.list_scan_channels):
                for row in range(self.list_scan_channels.count()):
                    item = self.list_scan_channels.item(row)
                    if item is not None:
                        item.setCheckState(Qt.Unchecked)
        finally:
            self._syncing = False
        self._update_scan_channels_visibility()
        self._push_config_to_state()
        self._update_scan_channels_summary()

    @Slot(QListWidgetItem)
    def _on_scan_channel_item_changed(self, _item: Optional[QListWidgetItem] = None) -> None:
        if self._syncing:
            return
        with QSignalBlocker(self.chk_scan_use_active_channels):
            self.chk_scan_use_active_channels.setChecked(False)
        self._update_scan_channels_visibility()
        self._push_config_to_state()
        self._update_scan_channels_summary()

    @Slot()
    @Slot(str)
    def _on_channels_changed(self, *args) -> None:
        if not self._syncing:
            self._refresh_scan_channels_list()
            self._refresh_rule_channel_and_shape_combos()
            self._refresh_assignments_table()

    # ------------------------------------------------------------------
    # Detection Algorithm Assignments Table (Simplified Pipeline Workflow)
    # ------------------------------------------------------------------
    def _available_algorithms(self) -> List[DetectionAlgorithm]:
        if self.state is not None and hasattr(self.state, "list_detection_algorithms"):
            return self.state.list_detection_algorithms()
        from .dsp.pipeline import default_algorithms

        return default_algorithms()

    def _build_scope_options(self) -> List[tuple[str, tuple[str, List[str]]]]:
        """Return ``[(label, (channel_scope, channels)), ...]`` for the scope combo."""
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
        if not hasattr(self, "table_assignments"):
            return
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
                    custom_label = assign.scope_label()
                    combo_scope.addItem(
                        custom_label, (assign.channel_scope, list(assign.channels))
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

            enabled_n = sum(1 for a in self._proposal_assignments if a.enabled)
            total_n = len(self._proposal_assignments)
            self.sec_algorithms.set_badge(
                f"({enabled_n}/{total_n} active)" if total_n > 0 else ""
            )
            has_sel = self.table_assignments.rowCount() > 0
            self.btn_dup_assignment.setEnabled(has_sel)
            self.btn_remove_assignment.setEnabled(has_sel)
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
        enabled_n = sum(1 for a in self._proposal_assignments if a.enabled)
        self.sec_algorithms.set_badge(
            f"({enabled_n}/{len(self._proposal_assignments)} active)"
        )
        self._push_config_to_state()

    def _on_assignment_algo_changed(self, row: int, algo_id: str) -> None:
        if self._syncing or not (0 <= row < len(self._proposal_assignments)) or not algo_id:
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
            self._proposal_assignments[row].channels = [str(c) for c in (channels or [])]
            self._push_config_to_state()

    def _on_manage_algorithms_clicked(self) -> None:
        if self.state is None:
            return
        initial_id = None
        row = self.table_assignments.currentRow()
        if 0 <= row < len(self._proposal_assignments):
            initial_id = self._proposal_assignments[row].algorithm_id
        dlg = AlgorithmEditorDialog(
            state=self.state, parent=self, initial_algorithm_id=initial_id
        )
        dlg.exec()
        self._refresh_assignments_table()

    @Slot()
    def _on_algorithm_library_changed(self) -> None:
        if not self._syncing:
            self._refresh_assignments_table()

    @Slot()
    def _on_units_changed(self, *args) -> None:
        if not self._syncing:
            self._refresh_rule_channel_and_shape_combos()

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
        self.btn_discard_candidate.setEnabled(has_sel)
        self._update_candidate_reason_label()

    @Slot()
    def _on_candidate_item_selected(self, current: Optional[QListWidgetItem], _prev=None) -> None:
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
    def _on_discard_selected_clicked(self) -> None:
        if self.state is None:
            return
        cid = self._selected_candidate_id()
        if cid is None:
            return
        prev_row = self.list_candidates.currentRow()
        self.state.discard_candidate(cid)
        # Auto-advance to the next candidate for rapid assessment & removal
        remaining = self.list_candidates.count()
        if remaining > 0 and prev_row >= 0:
            next_row = min(prev_row, remaining - 1)
            self.list_candidates.setCurrentRow(next_row)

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
        self._refresh_scan_channels_list()
        self._refresh_rule_channel_and_shape_combos()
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
                    DetectionAlgorithm.from_dict(algo_dict)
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
