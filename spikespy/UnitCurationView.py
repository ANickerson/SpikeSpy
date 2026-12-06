"""Active-unit curation panel: review least consistent spikes and likely missed gaps."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import quantities as pq
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .AlgorithmEditorDialog import AlgorithmEditorDialog
from .unit_curation import CurationItem, UnitCurationReport, analyze_unit_curation
from .ViewerState import ViewerState


class UnitCurationView(QWidget):
    """Focused review queue for curating the currently active tracked unit.

    Surfaces two prioritized queues for the active unit:
    1. **Inconsistent spikes** — ranked by waveform mismatch, local latency jump,
       and amplitude outlier score, with one-click Re-snap, Delete, or Mark OK.
    2. **Likely missed spikes (gaps)** — sweeps missing a spike where template
       matching (optionally cross-checked by the unit's assigned
       :class:`~spikespy.dsp.pipeline.DetectionAlgorithm`) finds a strong peak,
       with one-click Accept or bulk Accept High-Confidence.
    """

    selectedItemChanged = Signal(object)
    reportUpdated = Signal(object)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        state: Optional[ViewerState] = None,
        unit_idx_provider: Optional[Callable[[], int]] = None,
    ) -> None:
        super().__init__(parent)
        self.state: Optional[ViewerState] = None
        self._unit_idx_provider = unit_idx_provider
        self._state_connections: List[Tuple[Any, Any]] = []
        self._report: Optional[UnitCurationReport] = None
        self._displayed_items: List[CurationItem] = []
        self._dismissed_by_unit: Dict[int, Set[Tuple[str, int]]] = {}
        self._updating_table: bool = False

        self.setWindowTitle("Unit Curation")

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(80)
        self._refresh_timer.timeout.connect(self.refresh)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # ------------------------------------------------------------------
        # Top header: active unit info + Refresh + Tune Algorithm
        # ------------------------------------------------------------------
        header_row = QHBoxLayout()
        header_row.setSpacing(6)

        self.lbl_unit_header = QLabel("No active unit selected", self)
        self.lbl_unit_header.setStyleSheet("font-weight: 600; color: #0f172a;")
        header_row.addWidget(self.lbl_unit_header, 1)

        self.btn_refresh = QPushButton("↻ Refresh", self)
        self.btn_refresh.setToolTip("Re-analyze the active unit for outliers and missed spikes")
        self.btn_refresh.clicked.connect(self.refresh)
        header_row.addWidget(self.btn_refresh)

        self.btn_tune_algorithm = QPushButton("⚙ Tune Algorithm…", self)
        self.btn_tune_algorithm.setToolTip(
            "Open Algorithm Editor with this unit's algorithm and Validation pre-selected"
        )
        self.btn_tune_algorithm.clicked.connect(self._on_tune_algorithm_clicked)
        header_row.addWidget(self.btn_tune_algorithm)
        root.addLayout(header_row)

        self.lbl_summary = QLabel("", self)
        self.lbl_summary.setStyleSheet("color: #475569; font-size: 11px;")
        self.lbl_summary.setWordWrap(True)
        root.addWidget(self.lbl_summary)

        # ------------------------------------------------------------------
        # Filter & sensitivity controls
        # ------------------------------------------------------------------
        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)

        filter_row.addWidget(QLabel("Show:", self))
        self.combo_filter = QComboBox(self)
        self.combo_filter.addItem("All Flagged", "all")
        self.combo_filter.addItem("Inconsistent Spikes", "inconsistent")
        self.combo_filter.addItem("Likely Missed (Gaps)", "missed")
        self.combo_filter.currentIndexChanged.connect(self._apply_filter_to_table)
        filter_row.addWidget(self.combo_filter)

        filter_row.addWidget(QLabel("Outlier ≥", self))
        self.spin_outlier_thresh = QDoubleSpinBox(self)
        self.spin_outlier_thresh.setRange(0.10, 0.95)
        self.spin_outlier_thresh.setSingleStep(0.05)
        self.spin_outlier_thresh.setDecimals(2)
        self.spin_outlier_thresh.setValue(0.35)
        self.spin_outlier_thresh.setToolTip("Minimum inconsistency score (0–1) to flag a spike")
        self.spin_outlier_thresh.valueChanged.connect(self._schedule_refresh)
        filter_row.addWidget(self.spin_outlier_thresh)

        filter_row.addWidget(QLabel("Gap ≥", self))
        self.spin_gap_thresh = QDoubleSpinBox(self)
        self.spin_gap_thresh.setRange(0.20, 0.95)
        self.spin_gap_thresh.setSingleStep(0.05)
        self.spin_gap_thresh.setDecimals(2)
        self.spin_gap_thresh.setValue(0.50)
        self.spin_gap_thresh.setToolTip("Minimum confidence (0–1) to suggest a missed spike")
        self.spin_gap_thresh.valueChanged.connect(self._schedule_refresh)
        filter_row.addWidget(self.spin_gap_thresh)

        filter_row.addWidget(QLabel("±ms:", self))
        self.spin_window_ms = QDoubleSpinBox(self)
        self.spin_window_ms.setRange(0.5, 20.0)
        self.spin_window_ms.setSingleStep(0.5)
        self.spin_window_ms.setDecimals(1)
        self.spin_window_ms.setValue(3.0)
        self.spin_window_ms.setToolTip("Local latency search half-window in ms")
        self.spin_window_ms.valueChanged.connect(self._schedule_refresh)
        filter_row.addWidget(self.spin_window_ms)

        filter_row.addStretch(1)
        root.addLayout(filter_row)

        # ------------------------------------------------------------------
        # Queue table
        # ------------------------------------------------------------------
        self.table_queue = QTableWidget(0, 5, self)
        self.table_queue.setHorizontalHeaderLabels(
            ["Sweep", "Type", "Score", "Latency", "Reason"]
        )
        self.table_queue.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_queue.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table_queue.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_queue.verticalHeader().setVisible(False)
        hdr = self.table_queue.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        self.table_queue.currentCellChanged.connect(self._on_current_row_changed)
        self.table_queue.cellClicked.connect(self._on_cell_clicked)
        root.addWidget(self.table_queue, 1)

        # ------------------------------------------------------------------
        # Action buttons
        # ------------------------------------------------------------------
        action_row = QHBoxLayout()
        action_row.setSpacing(6)

        self.btn_accept_or_resnap = QPushButton("✓ Accept / Re-snap (A)", self)
        self.btn_accept_or_resnap.setToolTip(
            "Insert suggested spike on a missed sweep, or re-snap an inconsistent spike to the best local peak"
        )
        self.btn_accept_or_resnap.clicked.connect(self.accept_or_resnap_selected)
        action_row.addWidget(self.btn_accept_or_resnap)

        self.btn_delete_spike = QPushButton("✕ Delete Spike (X)", self)
        self.btn_delete_spike.setToolTip("Remove the flagged spike from this sweep (with Undo)")
        self.btn_delete_spike.clicked.connect(self.delete_selected_spike)
        action_row.addWidget(self.btn_delete_spike)

        self.btn_dismiss = QPushButton("Mark OK (Space)", self)
        self.btn_dismiss.setToolTip("Dismiss this item from the curation queue for this session")
        self.btn_dismiss.clicked.connect(self.dismiss_selected)
        action_row.addWidget(self.btn_dismiss)

        action_row.addStretch(1)

        self.btn_accept_high_conf_gaps = QPushButton("✓ Accept High-Conf Gaps", self)
        self.btn_accept_high_conf_gaps.setToolTip(
            "Insert all likely missed spikes with confidence ≥ 0.70"
        )
        self.btn_accept_high_conf_gaps.clicked.connect(self.accept_high_confidence_gaps)
        action_row.addWidget(self.btn_accept_high_conf_gaps)

        self.btn_reset_dismissed = QPushButton("Reset OK", self)
        self.btn_reset_dismissed.setToolTip("Restore previously dismissed items for this unit")
        self.btn_reset_dismissed.clicked.connect(self._on_reset_dismissed)
        action_row.addWidget(self.btn_reset_dismissed)

        root.addLayout(action_row)

        # Keyboard shortcuts for rapid triage
        self._install_shortcuts()

        if state is not None:
            self.setState(state)
        else:
            self._update_action_buttons()

    def _install_shortcuts(self) -> None:
        def _bind(seq: Any, slot: Any) -> QShortcut:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
            return sc

        self._shortcuts = [
            _bind("A", self.accept_or_resnap_selected),
            _bind(Qt.Key_Return, self.accept_or_resnap_selected),
            _bind("X", self.delete_selected_spike),
            _bind(Qt.Key_Delete, self.delete_selected_spike),
            _bind(Qt.Key_Space, self.dismiss_selected),
            _bind("J", lambda: self._step_selection(1)),
            _bind("K", lambda: self._step_selection(-1)),
        ]

    # ------------------------------------------------------------------
    # State wiring
    # ------------------------------------------------------------------
    def _disconnect_state(self) -> None:
        for sig, slot in self._state_connections:
            try:
                sig.disconnect(slot)
            except Exception:
                pass
        self._state_connections.clear()

    def setState(self, state: Optional[ViewerState]) -> None:
        self._disconnect_state()
        self.state = state
        if self.state is None:
            self.refresh()
            return

        pairs = [
            ("onUnitGroupChange", self._schedule_refresh),
            ("onUnitChange", self._schedule_refresh),
            ("onNewSpikeEvents", self._schedule_refresh),
            ("onDataChange", self._schedule_refresh),
            ("onAlgorithmLibraryChanged", self._schedule_refresh),
        ]
        for sig_name, slot in pairs:
            sig = getattr(self.state, sig_name, None)
            if sig is not None:
                try:
                    sig.connect(slot)
                    self._state_connections.append((sig, slot))
                except Exception:
                    pass

        self.refresh()

    def closeEvent(self, event) -> None:
        self._refresh_timer.stop()
        self._disconnect_state()
        super().closeEvent(event)

    def _schedule_refresh(self, *_args) -> None:
        self._refresh_timer.start()

    # ------------------------------------------------------------------
    # Active unit helpers & analysis
    # ------------------------------------------------------------------
    def _active_unit_index(self) -> int:
        if self.state is None:
            return -1
        if self._unit_idx_provider is not None:
            try:
                idx = int(self._unit_idx_provider())
            except Exception:
                idx = int(getattr(self.state, "cur_spike_group", -1))
        else:
            idx = int(getattr(self.state, "cur_spike_group", -1))
        groups = getattr(self.state, "spike_groups", None) or []
        if 0 <= idx < len(groups):
            return idx
        return -1

    def _get_sampling_rate_hz(self) -> float:
        if self.state is None:
            return 30000.0
        sr = getattr(self.state, "sampling_rate", None)
        if sr is not None and hasattr(sr, "rescale"):
            try:
                return float(sr.rescale(pq.Hz).magnitude)
            except Exception:
                pass
        if sr is not None:
            try:
                val = float(sr)
                if val > 0:
                    return val
            except Exception:
                pass
        sig = getattr(self.state, "analog_signal", None)
        if sig is not None and hasattr(sig, "sampling_rate"):
            try:
                return float(sig.sampling_rate.rescale(pq.Hz).magnitude)
            except Exception:
                pass
        return 30000.0

    def refresh(self) -> Optional[UnitCurationReport]:
        """Re-run curation analysis for the currently active unit and update the queue."""
        self._refresh_timer.stop()
        unit_idx = self._active_unit_index()
        if unit_idx < 0 or self.state is None:
            self._report = None
            self._displayed_items = []
            self.lbl_unit_header.setText("No active unit selected")
            self.lbl_summary.setText(
                "Select a tracked unit (or accept a proposal) to inspect outliers and missed spikes."
            )
            self._populate_table([])
            self._update_action_buttons()
            return None

        sg = self.state.spike_groups[unit_idx]
        unit_name = getattr(getattr(sg, "event", None), "name", None) or f"unit_{unit_idx}"
        ch = (
            getattr(sg, "tracking_channel", "")
            or getattr(sg, "channel", "")
            or (
                getattr(self.state.analog_signal, "name", "")
                if self.state.analog_signal is not None
                else ""
            )
        )
        erp = self.state.get_channel_erp(ch) if ch else self.state.get_erp()
        if erp is None:
            erp = self.state.get_erp()
        if erp is None:
            self._report = None
            self._displayed_items = []
            self.lbl_unit_header.setText(f"{unit_name} ({ch or 'CH0'})")
            self.lbl_summary.setText("No ERP data loaded.")
            self._populate_table([])
            self._update_action_buttons()
            return None

        detections: Dict[int, int] = {}
        for s_idx, item in enumerate(getattr(sg, "idx_arr", None) or []):
            if item is None:
                continue
            sample = item[0] if isinstance(item, (tuple, list)) else item
            try:
                detections[int(s_idx)] = int(sample)
            except (TypeError, ValueError):
                continue

        algo_id = str(getattr(sg, "algorithm_id", "") or "").strip()
        algo = (
            self.state.get_detection_algorithm(algo_id)
            if algo_id and hasattr(self.state, "get_detection_algorithm")
            else None
        )
        dismissed = self._dismissed_by_unit.get(unit_idx, set())

        report = analyze_unit_curation(
            erp,
            detections,
            self._get_sampling_rate_hz(),
            unit_name=unit_name,
            algorithm=algo,
            pre_offset_s=float(getattr(self.state, "pre_offset_s", 0.0) or 0.0),
            inconsistency_threshold=float(self.spin_outlier_thresh.value()),
            gap_min_confidence=float(self.spin_gap_thresh.value()),
            window_ms=float(self.spin_window_ms.value()),
            dismissed_keys=dismissed,
        )
        self._report = report

        algo_label = f" · alg: {algo.name}" if algo is not None else ""
        self.lbl_unit_header.setText(
            f"{unit_name} ({ch or 'CH0'}) — {report.total_spikes}/{report.total_stims} sweeps{algo_label}"
        )
        self.lbl_summary.setText(
            f"Median latency: {report.median_latency_ms:.2f} ms · "
            f"Mean waveform r: {report.mean_template_corr:.2f} · "
            f"Flagged: {len(report.inconsistent_spikes)} inconsistent, "
            f"{len(report.missed_spikes)} likely missed"
        )
        self._apply_filter_to_table()
        self.reportUpdated.emit(report)
        return report

    def _apply_filter_to_table(self) -> None:
        if self._report is None:
            self._displayed_items = []
            self._populate_table([])
            self._update_action_buttons()
            self.selectedItemChanged.emit(None)
            return

        mode = str(self.combo_filter.currentData() or "all")
        if mode == "inconsistent":
            items = list(self._report.inconsistent_spikes)
        elif mode == "missed":
            items = list(self._report.missed_spikes)
        else:
            items = list(self._report.inconsistent_spikes) + list(
                self._report.missed_spikes
            )
            items.sort(key=lambda it: (-it.score, it.stim_idx))

        self._displayed_items = items
        self._populate_table(items)
        self._update_action_buttons()
        self.selectedItemChanged.emit(self.selected_item())

    def _populate_table(self, items: List[CurationItem]) -> None:
        prev_key = self.selected_item().key if self.selected_item() is not None else None
        self._updating_table = True
        try:
            with QSignalBlocker(self.table_queue):
                self.table_queue.setRowCount(len(items))
                restore_row = -1
                for row, it in enumerate(items):
                    if prev_key is not None and it.key == prev_key:
                        restore_row = row

                    sweep_item = QTableWidgetItem(str(it.stim_idx))
                    sweep_item.setTextAlignment(Qt.AlignCenter)

                    if it.kind == "inconsistent":
                        type_item = QTableWidgetItem("⚠ Outlier")
                        type_item.setForeground(QColor("#b45309"))
                    else:
                        type_item = QTableWidgetItem("+ Missed")
                        type_item.setForeground(QColor("#1d4ed8"))

                    score_item = QTableWidgetItem(f"{int(round(it.score * 100))}%")
                    score_item.setTextAlignment(Qt.AlignCenter)

                    if it.kind == "inconsistent":
                        cur_s = (
                            f"{it.current_latency_ms:.2f} ms"
                            if it.current_latency_ms is not None
                            else "—"
                        )
                        if it.suggested_latency_ms is not None:
                            lat_str = f"{cur_s} → {it.suggested_latency_ms:.2f} ms"
                        else:
                            lat_str = cur_s
                    else:
                        lat_str = (
                            f"{it.suggested_latency_ms:.2f} ms"
                            if it.suggested_latency_ms is not None
                            else "—"
                        )
                    lat_item = QTableWidgetItem(lat_str)
                    reason_item = QTableWidgetItem(it.reason)

                    self.table_queue.setItem(row, 0, sweep_item)
                    self.table_queue.setItem(row, 1, type_item)
                    self.table_queue.setItem(row, 2, score_item)
                    self.table_queue.setItem(row, 3, lat_item)
                    self.table_queue.setItem(row, 4, reason_item)

                if restore_row >= 0:
                    self.table_queue.setCurrentCell(restore_row, 0)
                elif items:
                    self.table_queue.setCurrentCell(0, 0)
        finally:
            self._updating_table = False

    # ------------------------------------------------------------------
    # Navigation & triage actions
    # ------------------------------------------------------------------
    def selected_item(self) -> Optional[CurationItem]:
        row = self.table_queue.currentRow()
        if 0 <= row < len(self._displayed_items):
            return self._displayed_items[row]
        return None

    def _step_selection(self, delta: int) -> None:
        n = len(self._displayed_items)
        if n <= 0:
            return
        cur = self.table_queue.currentRow()
        if cur < 0:
            nxt = 0
        else:
            nxt = max(0, min(n - 1, cur + int(delta)))
        self.table_queue.setCurrentCell(nxt, 0)
        self._jump_to_row(nxt)

    def _on_current_row_changed(
        self, current_row: int, _current_col: int, _prev_row: int, _prev_col: int
    ) -> None:
        if self._updating_table:
            return
        self._jump_to_row(current_row)
        self._update_action_buttons()
        self.selectedItemChanged.emit(self.selected_item())

    def _on_cell_clicked(self, row: int, _col: int) -> None:
        self._jump_to_row(row)
        self._update_action_buttons()
        self.selectedItemChanged.emit(self.selected_item())

    def _jump_to_row(self, row: int) -> None:
        if self.state is None or not (0 <= row < len(self._displayed_items)):
            return
        it = self._displayed_items[row]
        if hasattr(self.state, "setStimNo"):
            self.state.setStimNo(int(it.stim_idx), user_set=True)

    def _update_action_buttons(self) -> None:
        it = self.selected_item()
        has_unit = self._active_unit_index() >= 0
        self.btn_tune_algorithm.setEnabled(has_unit)

        if it is None:
            self.btn_accept_or_resnap.setEnabled(False)
            self.btn_accept_or_resnap.setText("✓ Accept / Re-snap (A)")
            self.btn_delete_spike.setEnabled(False)
            self.btn_dismiss.setEnabled(False)
        elif it.kind == "missed":
            self.btn_accept_or_resnap.setEnabled(it.suggested_sample is not None)
            self.btn_accept_or_resnap.setText("✓ Accept Spike (A)")
            self.btn_delete_spike.setEnabled(False)
            self.btn_dismiss.setEnabled(True)
        else:
            self.btn_accept_or_resnap.setEnabled(it.suggested_sample is not None)
            self.btn_accept_or_resnap.setText("⌖ Re-snap Peak (A)")
            self.btn_delete_spike.setEnabled(True)
            self.btn_dismiss.setEnabled(True)

        high_conf_gaps = (
            [m for m in self._report.missed_spikes if m.score >= 0.70 and m.suggested_sample is not None]
            if self._report is not None
            else []
        )
        self.btn_accept_high_conf_gaps.setEnabled(len(high_conf_gaps) > 0)
        self.btn_accept_high_conf_gaps.setText(
            f"✓ Accept High-Conf Gaps ({len(high_conf_gaps)})"
            if high_conf_gaps
            else "✓ Accept High-Conf Gaps"
        )

        unit_idx = self._active_unit_index()
        n_dismissed = len(self._dismissed_by_unit.get(unit_idx, set())) if unit_idx >= 0 else 0
        self.btn_reset_dismissed.setEnabled(n_dismissed > 0)

    def accept_or_resnap_selected(self) -> bool:
        """Accept a missed spike or re-snap an inconsistent spike to its suggested sample."""
        it = self.selected_item()
        unit_idx = self._active_unit_index()
        if it is None or unit_idx < 0 or self.state is None or it.suggested_sample is None:
            return False
        self.state.setUnit(
            int(it.suggested_sample),
            stimno=int(it.stim_idx),
            unitid=unit_idx,
        )
        self.refresh()
        return True

    def delete_selected_spike(self) -> bool:
        """Delete the currently flagged inconsistent spike (with Undo)."""
        it = self.selected_item()
        unit_idx = self._active_unit_index()
        if it is None or it.kind != "inconsistent" or unit_idx < 0 or self.state is None:
            return False
        self.state.setUnit(None, stimno=int(it.stim_idx), unitid=unit_idx)
        self.refresh()
        return True

    def dismiss_selected(self) -> bool:
        """Mark the selected item OK / dismissed for the current session."""
        it = self.selected_item()
        unit_idx = self._active_unit_index()
        if it is None or unit_idx < 0:
            return False
        self._dismissed_by_unit.setdefault(unit_idx, set()).add(it.key)
        self.refresh()
        return True

    def accept_high_confidence_gaps(self, min_confidence: float = 0.70) -> int:
        """Bulk-insert all missed spikes with score >= min_confidence as a single Undo step."""
        unit_idx = self._active_unit_index()
        if self._report is None or unit_idx < 0 or self.state is None:
            return 0
        targets = [
            m
            for m in self._report.missed_spikes
            if m.score >= float(min_confidence) and m.suggested_sample is not None
        ]
        if not targets:
            return 0

        # Save a single compound undo snapshot for the entire batch
        sg = self.state.spike_groups[unit_idx]
        if hasattr(self.state, "save_undo") and getattr(sg, "event", None) is not None:
            prev_evt = sg.event.copy()
            first_stim = int(targets[0].stim_idx)

            def _undo_bulk(
                u_idx=unit_idx,
                evt=prev_evt,
                stimno=first_stim,
                st=self.state,
            ):
                if 0 <= u_idx < len(st.spike_groups):
                    evt.sort()
                    st.spike_groups[u_idx].event = evt
                    st.update_idx_arrs()
                    st.onUnitChange.emit(stimno)
                    st.onNewSpikeEvents.emit(u_idx)

            self.state.save_undo(_undo_bulk)

        for m in targets:
            self.state.setUnit(
                int(m.suggested_sample),
                stimno=int(m.stim_idx),
                unitid=unit_idx,
                save_undo=False,
            )
        self.refresh()
        return len(targets)

    def _on_reset_dismissed(self) -> None:
        unit_idx = self._active_unit_index()
        if unit_idx >= 0:
            self._dismissed_by_unit.pop(unit_idx, None)
        self.refresh()

    def _on_tune_algorithm_clicked(self) -> None:
        unit_idx = self._active_unit_index()
        if unit_idx < 0 or self.state is None:
            return
        sg = self.state.spike_groups[unit_idx]
        algo_id = str(getattr(sg, "algorithm_id", "") or "").strip() or None
        dlg = AlgorithmEditorDialog(
            state=self.state,
            parent=self,
            initial_algorithm_id=algo_id,
            initial_validation_unit_idx=unit_idx,
        )
        dlg.exec()
        self.refresh()

    # ------------------------------------------------------------------
    # Settings persistence for layout perspectives
    # ------------------------------------------------------------------
    def get_settings(self) -> Dict[str, Any]:
        return {
            "filter": str(self.combo_filter.currentData() or "all"),
            "outlier_threshold": float(self.spin_outlier_thresh.value()),
            "gap_threshold": float(self.spin_gap_thresh.value()),
            "window_ms": float(self.spin_window_ms.value()),
        }

    def set_settings(self, settings: Dict[str, Any]) -> None:
        if not isinstance(settings, dict):
            return
        with QSignalBlocker(self.combo_filter):
            idx = self.combo_filter.findData(str(settings.get("filter", "all")))
            if idx >= 0:
                self.combo_filter.setCurrentIndex(idx)
        if "outlier_threshold" in settings:
            with QSignalBlocker(self.spin_outlier_thresh):
                self.spin_outlier_thresh.setValue(float(settings["outlier_threshold"]))
        if "gap_threshold" in settings:
            with QSignalBlocker(self.spin_gap_thresh):
                self.spin_gap_thresh.setValue(float(settings["gap_threshold"]))
        if "window_ms" in settings:
            with QSignalBlocker(self.spin_window_ms):
                self.spin_window_ms.setValue(float(settings["window_ms"]))
        self.refresh()
