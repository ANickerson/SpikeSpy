"""Reusable UI for defining and editing composable spike detection algorithms.

Users build named :class:`~spikespy.dsp.pipeline.DetectionAlgorithm` pipelines
out of ordered :class:`~spikespy.dsp.pipeline.PipelineStep` cards (Detect,
Refine, Link).  Each step's parameters are auto-generated from its
:class:`~spikespy.dsp.detectors.DetectorParamSpec` schema.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .dsp.detectors import DetectorParamSpec
from .dsp.pipeline import (
    AlgorithmStepConfig,
    DetectionAlgorithm,
    PipelineStepRegistry,
    export_algorithms_to_file,
    import_algorithms_from_file,
    validate_algorithm_on_unit,
)
from .ViewerState import ViewerState

_STAGE_STYLES = {
    "detect": ("DETECT", "#1d4ed8", "#dbeafe"),
    "refine": ("REFINE", "#7c2d12", "#ffedd5"),
    "link": ("LINK", "#166534", "#dcfce7"),
}


class AlgorithmStepCard(QFrame):
    """Collapsible/compact parameter card for one step in a DetectionAlgorithm."""

    changed = Signal()
    moveUpRequested = Signal(int)
    moveDownRequested = Signal(int)
    removeRequested = Signal(int)

    def __init__(
        self,
        index: int,
        step_config: AlgorithmStepConfig,
        total_steps: int,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.index = int(index)
        self.step_type = step_config.step_type
        self.param_controls: Dict[str, QWidget] = {}

        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(
            "AlgorithmStepCard { background: #ffffff; border: 1px solid #cbd5e1; "
            "border-radius: 6px; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(5)

        step_impl = (
            PipelineStepRegistry.get(self.step_type)
            if PipelineStepRegistry.has(self.step_type)
            else None
        )
        display_name = step_impl.display_name if step_impl else self.step_type
        stage = step_impl.stage if step_impl else "detect"
        badge_text, fg, bg = _STAGE_STYLES.get(stage, ("STEP", "#334155", "#f1f5f9"))

        header = QHBoxLayout()
        header.setSpacing(6)

        self.chk_enabled = QCheckBox(self)
        self.chk_enabled.setChecked(bool(step_config.enabled))
        self.chk_enabled.setToolTip("Enable or disable this step")
        self.chk_enabled.toggled.connect(self._on_changed)
        header.addWidget(self.chk_enabled)

        lbl_badge = QLabel(badge_text, self)
        lbl_badge.setStyleSheet(
            f"color: {fg}; background: {bg}; font-weight: 700; font-size: 10px; "
            "padding: 1px 6px; border-radius: 3px;"
        )
        header.addWidget(lbl_badge)

        lbl_title = QLabel(f"{self.index + 1}. {display_name}", self)
        lbl_title.setStyleSheet("font-weight: 600; color: #0f172a;")
        header.addWidget(lbl_title, 1)

        self.btn_up = QPushButton("↑", self)
        self.btn_up.setFixedWidth(24)
        self.btn_up.setEnabled(self.index > 0)
        self.btn_up.setToolTip("Move step up")
        self.btn_up.clicked.connect(lambda: self.moveUpRequested.emit(self.index))
        header.addWidget(self.btn_up)

        self.btn_down = QPushButton("↓", self)
        self.btn_down.setFixedWidth(24)
        self.btn_down.setEnabled(self.index < total_steps - 1)
        self.btn_down.setToolTip("Move step down")
        self.btn_down.clicked.connect(lambda: self.moveDownRequested.emit(self.index))
        header.addWidget(self.btn_down)

        self.btn_remove = QPushButton("✕", self)
        self.btn_remove.setFixedWidth(24)
        self.btn_remove.setToolTip("Remove step")
        self.btn_remove.clicked.connect(lambda: self.removeRequested.emit(self.index))
        header.addWidget(self.btn_remove)

        root.addLayout(header)

        if step_impl and step_impl.description:
            lbl_desc = QLabel(step_impl.description, self)
            lbl_desc.setWordWrap(True)
            lbl_desc.setStyleSheet("color: #64748b; font-size: 11px;")
            root.addWidget(lbl_desc)

        self.params_widget = QWidget(self)
        form = QFormLayout(self.params_widget)
        form.setContentsMargins(16, 2, 0, 2)
        form.setSpacing(4)

        merged = step_config.resolved_params()
        if step_impl is not None:
            for spec in step_impl.param_schema():
                ctrl = self._make_control(spec, merged.get(spec.name, spec.default))
                self.param_controls[spec.name] = ctrl
                form.addRow(spec.label, ctrl)

        self.params_widget.setVisible(bool(self.param_controls))
        self.params_widget.setEnabled(bool(step_config.enabled))
        root.addWidget(self.params_widget)

    def _make_control(self, spec: DetectorParamSpec, value: Any) -> QWidget:
        if spec.param_type == "bool":
            w = QCheckBox(self.params_widget)
            w.setChecked(bool(value))
            w.toggled.connect(self._on_changed)
        elif spec.param_type == "choice":
            w = QComboBox(self.params_widget)
            for ch in spec.choices or []:
                w.addItem(str(ch), ch)
            idx = w.findData(value)
            if idx < 0:
                idx = w.findText(str(value))
            if idx >= 0:
                w.setCurrentIndex(idx)
            w.currentIndexChanged.connect(self._on_changed)
        elif spec.param_type == "int":
            w = QSpinBox(self.params_widget)
            w.setRange(int(spec.min_val), int(spec.max_val))
            w.setSingleStep(max(1, int(spec.step)))
            w.setValue(int(value))
            w.valueChanged.connect(self._on_changed)
        else:
            w = QDoubleSpinBox(self.params_widget)
            w.setDecimals(int(spec.decimals))
            w.setRange(float(spec.min_val), float(spec.max_val))
            w.setSingleStep(float(spec.step))
            w.setValue(float(value))
            w.valueChanged.connect(self._on_changed)
        if spec.tooltip:
            w.setToolTip(spec.tooltip)
        return w

    def _on_changed(self, *_args) -> None:
        self.params_widget.setEnabled(self.chk_enabled.isChecked())
        self.changed.emit()

    def to_step_config(self) -> AlgorithmStepConfig:
        params: Dict[str, Any] = {}
        for name, w in self.param_controls.items():
            if isinstance(w, QCheckBox):
                params[name] = bool(w.isChecked())
            elif isinstance(w, QComboBox):
                params[name] = w.currentData() if w.currentData() is not None else w.currentText()
            elif isinstance(w, QSpinBox):
                params[name] = int(w.value())
            elif isinstance(w, QDoubleSpinBox):
                params[name] = float(w.value())
        return AlgorithmStepConfig(
            step_type=self.step_type,
            enabled=bool(self.chk_enabled.isChecked()),
            params=params,
        )


class AlgorithmEditorWidget(QWidget):
    """Master-detail widget for managing named DetectionAlgorithms and their steps."""

    algorithmChanged = Signal(str)

    def __init__(
        self,
        state: ViewerState,
        parent: Optional[QWidget] = None,
        initial_algorithm_id: Optional[str] = None,
        initial_validation_unit_idx: Optional[int] = None,
    ) -> None:
        super().__init__(parent)
        self.state = state
        self._syncing = False
        self._current_algo_id: Optional[str] = None
        self._step_cards: List[AlgorithmStepCard] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        splitter = QSplitter(Qt.Horizontal, self)
        root.addWidget(splitter, 1)

        # Left pane: Algorithm list + CRUD buttons
        left = QWidget(splitter)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)

        lbl_lib = QLabel("Configured Algorithms", left)
        lbl_lib.setStyleSheet("font-weight: 600; color: #0f172a;")
        left_layout.addWidget(lbl_lib)

        self.list_algorithms = QListWidget(left)
        self.list_algorithms.currentItemChanged.connect(self._on_algorithm_selected)
        left_layout.addWidget(self.list_algorithms, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.btn_new = QPushButton("+ New", left)
        self.btn_new.clicked.connect(self._on_new_clicked)
        self.btn_duplicate = QPushButton("Duplicate", left)
        self.btn_duplicate.clicked.connect(self._on_duplicate_clicked)
        self.btn_delete = QPushButton("Delete", left)
        self.btn_delete.clicked.connect(self._on_delete_clicked)
        btn_row.addWidget(self.btn_new)
        btn_row.addWidget(self.btn_duplicate)
        btn_row.addWidget(self.btn_delete)
        left_layout.addLayout(btn_row)

        io_row = QHBoxLayout()
        io_row.setSpacing(4)
        self.btn_import = QPushButton("Import JSON…", left)
        self.btn_import.setToolTip("Load saved detection algorithm(s) from a .json file")
        self.btn_import.clicked.connect(self._on_import_clicked)
        self.btn_export = QPushButton("Export JSON…", left)
        self.btn_export.setToolTip("Export configured detection algorithms to a .json file")
        self.btn_export.clicked.connect(self._on_export_clicked)
        io_row.addWidget(self.btn_import)
        io_row.addWidget(self.btn_export)
        left_layout.addLayout(io_row)

        # Right pane: Selected algorithm metadata + step pipeline cards
        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(6)

        meta_form = QFormLayout()
        meta_form.setContentsMargins(0, 0, 0, 0)
        meta_form.setSpacing(4)
        self.edit_name = QLineEdit(right)
        self.edit_name.setPlaceholderText("Algorithm name...")
        self.edit_name.textEdited.connect(self._on_meta_edited)
        meta_form.addRow("Name:", self.edit_name)

        self.edit_description = QLineEdit(right)
        self.edit_description.setPlaceholderText("Optional description...")
        self.edit_description.textEdited.connect(self._on_meta_edited)
        meta_form.addRow("Notes:", self.edit_description)
        right_layout.addLayout(meta_form)

        self.lbl_summary = QLabel("", right)
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setStyleSheet(
            "color: #0f172a; background: #f8fafc; border: 1px solid #cbd5e1; "
            "border-radius: 4px; padding: 5px 8px; font-size: 11px;"
        )
        right_layout.addWidget(self.lbl_summary)

        scroll = QScrollArea(right)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        self._steps_container = QWidget(scroll)
        self._steps_layout = QVBoxLayout(self._steps_container)
        self._steps_layout.setContentsMargins(0, 0, 0, 0)
        self._steps_layout.setSpacing(6)
        self._steps_layout.addStretch(1)
        scroll.setWidget(self._steps_container)
        right_layout.addWidget(scroll, 1)

        add_step_row = QHBoxLayout()
        add_step_row.setSpacing(6)
        self.combo_add_step = QComboBox(right)
        for stage, prefix in (
            ("detect", "Detect"),
            ("refine", "Refine"),
            ("link", "Link"),
        ):
            for step in PipelineStepRegistry.list_steps(stage=stage):
                self.combo_add_step.addItem(
                    f"[{prefix}] {step.display_name}", step.step_type
                )
        self.btn_add_step = QPushButton("+ Add Step", right)
        self.btn_add_step.clicked.connect(self._on_add_step_clicked)
        add_step_row.addWidget(self.combo_add_step, 1)
        add_step_row.addWidget(self.btn_add_step)
        right_layout.addLayout(add_step_row)

        # Validation strip: test current algorithm against an annotated unit
        val_frame = QFrame(right)
        val_frame.setFrameShape(QFrame.StyledPanel)
        val_frame.setStyleSheet(
            "QFrame { background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 5px; }"
        )
        val_vbox = QVBoxLayout(val_frame)
        val_vbox.setContentsMargins(6, 5, 6, 5)
        val_vbox.setSpacing(4)

        val_row = QHBoxLayout()
        val_row.setSpacing(6)
        lbl_val = QLabel("Validate on:", val_frame)
        lbl_val.setStyleSheet("border: none; font-weight: 600;")
        val_row.addWidget(lbl_val)

        self.combo_val_unit = QComboBox(val_frame)
        self.combo_val_unit.setToolTip("Select an annotated unit to validate this algorithm against")
        val_row.addWidget(self.combo_val_unit, 1)

        self.combo_val_mode = QComboBox(val_frame)
        self.combo_val_mode.addItem("Tracking", "tracking")
        self.combo_val_mode.addItem("Proposal", "proposal")
        val_row.addWidget(self.combo_val_mode)

        self.btn_run_validation = QPushButton("▶ Test", val_frame)
        self.btn_run_validation.setToolTip(
            "Run this algorithm on the selected unit and compute Recall, Precision, F1, and timing error"
        )
        self.btn_run_validation.clicked.connect(self.run_validation)
        val_row.addWidget(self.btn_run_validation)
        val_vbox.addLayout(val_row)

        self.lbl_val_result = QLabel(
            "Select an annotated unit and click ▶ Test to validate.", val_frame
        )
        self.lbl_val_result.setWordWrap(True)
        self.lbl_val_result.setStyleSheet(
            "border: none; color: #334155; font-size: 11px;"
        )
        val_vbox.addWidget(self.lbl_val_result)
        right_layout.addWidget(val_frame)

        splitter.setSizes([230, 470])
        self._refresh_validation_units(select_unit_idx=initial_validation_unit_idx)
        self.refresh_list(select_id=initial_algorithm_id)

    def _refresh_validation_units(
        self, select_unit_idx: Optional[int] = None
    ) -> None:
        with QSignalBlocker(self.combo_val_unit):
            self.combo_val_unit.clear()
            for idx, sg in enumerate(getattr(self.state, "spike_groups", None) or []):
                n_spikes = sum(
                    1 for x in (getattr(sg, "idx_arr", None) or []) if x is not None
                )
                if n_spikes <= 0:
                    continue
                name = getattr(getattr(sg, "event", None), "name", None) or f"unit_{idx}"
                ch = getattr(sg, "channel", "") or getattr(sg, "tracking_channel", "") or "CH0"
                self.combo_val_unit.addItem(f"{name} ({ch}, {n_spikes} spikes)", idx)
            if select_unit_idx is not None:
                cidx = self.combo_val_unit.findData(int(select_unit_idx))
                if cidx >= 0:
                    self.combo_val_unit.setCurrentIndex(cidx)
        has_units = self.combo_val_unit.count() > 0
        self.btn_run_validation.setEnabled(has_units)

    def select_validation_unit(self, unit_idx: int) -> bool:
        cidx = self.combo_val_unit.findData(int(unit_idx))
        if cidx >= 0:
            self.combo_val_unit.setCurrentIndex(cidx)
            return True
        return False

    def run_validation(self) -> Optional[Dict[str, Any]]:
        if not self._current_algo_id or self.combo_val_unit.count() == 0:
            return None
        algo = self.state.get_detection_algorithm(self._current_algo_id)
        if algo is None:
            return None
        unit_idx = self.combo_val_unit.currentData()
        if unit_idx is None or not (0 <= int(unit_idx) < len(self.state.spike_groups)):
            return None
        sg = self.state.spike_groups[int(unit_idx)]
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
            self.lbl_val_result.setText("No ERP data available for validation.")
            return None

        gt: Dict[int, int] = {}
        for s_idx, item in enumerate(getattr(sg, "idx_arr", None) or []):
            if item is None:
                continue
            samp = item[0] if isinstance(item, (tuple, list)) else item
            try:
                gt[int(s_idx)] = int(samp)
            except (TypeError, ValueError):
                continue

        sr = (
            float(self.state._candidate_sampling_rate())
            if hasattr(self.state, "_candidate_sampling_rate")
            else float(getattr(self.state, "sampling_rate", 10000.0) or 10000.0)
        )
        units = (
            getattr(self.state.analog_signal, "units", None)
            if self.state.analog_signal is not None
            else None
        )
        mode = str(self.combo_val_mode.currentData() or "tracking")
        res = validate_algorithm_on_unit(
            algo,
            erp,
            sr,
            gt,
            mode=mode,
            waveform_units=units,
        )
        rec_pct = int(round(res["recall"] * 100.0))
        prec_pct = int(round(res["precision"] * 100.0))
        extra = (
            f" · {res['n_proposals']} proposal(s)"
            if mode == "proposal"
            else ""
        )
        self.lbl_val_result.setText(
            f"Recall {rec_pct}% ({res['true_positives']}/{res['n_gt']}) · "
            f"Precision {prec_pct}% · F1 {res['f1']:.2f} · "
            f"Median Δt {res['median_error_ms']:.2f} ms{extra}"
        )
        return res

    def refresh_list(self, select_id: Optional[str] = None) -> None:
        target_id = select_id or self._current_algo_id
        algos = self.state.list_detection_algorithms()
        with QSignalBlocker(self.list_algorithms):
            self.list_algorithms.clear()
            selected_row = 0
            for idx, algo in enumerate(algos):
                item = QListWidgetItem(algo.name)
                item.setData(Qt.UserRole, algo.id)
                item.setToolTip(algo.summary())
                self.list_algorithms.addItem(item)
                if target_id and algo.id == target_id:
                    selected_row = idx
            if self.list_algorithms.count() > 0:
                self.list_algorithms.setCurrentRow(selected_row)
                self._current_algo_id = str(
                    self.list_algorithms.item(selected_row).data(Qt.UserRole)
                )
            else:
                self._current_algo_id = None
        self.btn_delete.setEnabled(len(algos) > 1)
        self._load_current_algorithm()

    def _on_algorithm_selected(
        self, current: Optional[QListWidgetItem], _prev: Optional[QListWidgetItem] = None
    ) -> None:
        if current is None:
            self._current_algo_id = None
            return
        self._current_algo_id = str(current.data(Qt.UserRole) or "")
        self._load_current_algorithm()

    def _load_current_algorithm(self) -> None:
        algo = (
            self.state.get_detection_algorithm(self._current_algo_id)
            if self._current_algo_id
            else None
        )
        self._syncing = True
        try:
            # Clear existing step cards
            for card in self._step_cards:
                card.setParent(None)
                card.deleteLater()
            self._step_cards.clear()

            if algo is None:
                self.edit_name.setText("")
                self.edit_description.setText("")
                self.lbl_summary.setText("No algorithm selected")
                return

            with QSignalBlocker(self.edit_name), QSignalBlocker(self.edit_description):
                self.edit_name.setText(algo.name)
                self.edit_description.setText(algo.description)
            self.lbl_summary.setText(f"Pipeline: {algo.summary()}")

            total = len(algo.steps)
            for idx, step_cfg in enumerate(algo.steps):
                card = AlgorithmStepCard(idx, step_cfg, total, self._steps_container)
                card.changed.connect(self._commit_current_algorithm)
                card.moveUpRequested.connect(self._on_move_step_up)
                card.moveDownRequested.connect(self._on_move_step_down)
                card.removeRequested.connect(self._on_remove_step)
                self._steps_layout.insertWidget(idx, card)
                self._step_cards.append(card)
        finally:
            self._syncing = False

    def _commit_current_algorithm(self) -> None:
        if self._syncing or not self._current_algo_id:
            return
        existing = self.state.get_detection_algorithm(self._current_algo_id)
        if existing is None:
            return
        updated = DetectionAlgorithm(
            id=existing.id,
            name=self.edit_name.text().strip() or existing.name,
            description=self.edit_description.text().strip(),
            steps=[card.to_step_config() for card in self._step_cards],
            builtin=existing.builtin,
        )
        self.state.set_detection_algorithm(updated)
        self.lbl_summary.setText(f"Pipeline: {updated.summary()}")
        cur_item = self.list_algorithms.currentItem()
        if cur_item is not None:
            cur_item.setText(updated.name)
            cur_item.setToolTip(updated.summary())
        self.algorithmChanged.emit(updated.id)

    def _on_meta_edited(self, *_args) -> None:
        self._commit_current_algorithm()

    def _on_new_clicked(self) -> None:
        algo = DetectionAlgorithm(
            id="",
            name=f"Custom Algorithm {len(self.state.list_detection_algorithms()) + 1}",
            description="Custom multi-step spike detection pipeline.",
            steps=[
                AlgorithmStepConfig("zscore_detect"),
                AlgorithmStepConfig("latency_continuity"),
            ],
        )
        created = self.state.set_detection_algorithm(algo)
        self.refresh_list(select_id=created.id)

    def _on_duplicate_clicked(self) -> None:
        if not self._current_algo_id:
            return
        cloned = self.state.duplicate_detection_algorithm(self._current_algo_id)
        if cloned is not None:
            self.refresh_list(select_id=cloned.id)

    def _on_delete_clicked(self) -> None:
        if not self._current_algo_id:
            return
        if self.state.delete_detection_algorithm(self._current_algo_id):
            self._current_algo_id = None
            self.refresh_list()

    def export_to_path(self, path: str, *, only_current: bool = False) -> int:
        if only_current and self._current_algo_id:
            algo = self.state.get_detection_algorithm(self._current_algo_id)
            algos = [algo] if algo is not None else []
        else:
            algos = self.state.list_detection_algorithms()
        if not algos:
            return 0
        export_algorithms_to_file(algos, path)
        return len(algos)

    def import_from_path(self, path: str) -> List[DetectionAlgorithm]:
        imported = import_algorithms_from_file(path)
        last_id = None
        for algo in imported:
            saved = self.state.set_detection_algorithm(algo)
            last_id = saved.id
        if last_id is not None:
            self.refresh_list(select_id=last_id)
        return imported

    def _on_export_clicked(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Detection Algorithms",
            "spikespy_algorithms.json",
            "JSON Files (*.json);;All Files (*)",
        )
        if path:
            self.export_to_path(path)

    def _on_import_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Detection Algorithms",
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if path:
            self.import_from_path(path)

    def _on_add_step_clicked(self) -> None:
        if not self._current_algo_id:
            return
        algo = self.state.get_detection_algorithm(self._current_algo_id)
        if algo is None:
            return
        step_type = str(self.combo_add_step.currentData() or "")
        if not step_type:
            return
        steps = [card.to_step_config() for card in self._step_cards]
        steps.append(AlgorithmStepConfig(step_type=step_type))
        updated = DetectionAlgorithm(
            id=algo.id,
            name=self.edit_name.text().strip() or algo.name,
            description=self.edit_description.text().strip(),
            steps=steps,
            builtin=algo.builtin,
        )
        self.state.set_detection_algorithm(updated)
        self._load_current_algorithm()
        self.algorithmChanged.emit(updated.id)

    def _on_move_step_up(self, index: int) -> None:
        if index <= 0 or index >= len(self._step_cards):
            return
        self._reorder_steps(index, index - 1)

    def _on_move_step_down(self, index: int) -> None:
        if index < 0 or index >= len(self._step_cards) - 1:
            return
        self._reorder_steps(index, index + 1)

    def _reorder_steps(self, old_idx: int, new_idx: int) -> None:
        if not self._current_algo_id:
            return
        algo = self.state.get_detection_algorithm(self._current_algo_id)
        if algo is None:
            return
        steps = [card.to_step_config() for card in self._step_cards]
        step = steps.pop(old_idx)
        steps.insert(new_idx, step)
        updated = DetectionAlgorithm(
            id=algo.id,
            name=self.edit_name.text().strip() or algo.name,
            description=self.edit_description.text().strip(),
            steps=steps,
            builtin=algo.builtin,
        )
        self.state.set_detection_algorithm(updated)
        self._load_current_algorithm()
        self.algorithmChanged.emit(updated.id)

    def _on_remove_step(self, index: int) -> None:
        if not self._current_algo_id or not (0 <= index < len(self._step_cards)):
            return
        algo = self.state.get_detection_algorithm(self._current_algo_id)
        if algo is None:
            return
        steps = [card.to_step_config() for card in self._step_cards]
        steps.pop(index)
        updated = DetectionAlgorithm(
            id=algo.id,
            name=self.edit_name.text().strip() or algo.name,
            description=self.edit_description.text().strip(),
            steps=steps,
            builtin=algo.builtin,
        )
        self.state.set_detection_algorithm(updated)
        self._load_current_algorithm()
        self.algorithmChanged.emit(updated.id)

    def current_algorithm_id(self) -> Optional[str]:
        return self._current_algo_id


class AlgorithmEditorDialog(QDialog):
    """Modal dialog wrapping :class:`AlgorithmEditorWidget`."""

    def __init__(
        self,
        state: ViewerState,
        parent: Optional[QWidget] = None,
        initial_algorithm_id: Optional[str] = None,
        initial_validation_unit_idx: Optional[int] = None,
        show_rescan_button: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Spike Detection Algorithms")
        self.resize(740, 520)
        self.rescan_requested: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.editor = AlgorithmEditorWidget(
            state=state,
            parent=self,
            initial_algorithm_id=initial_algorithm_id,
            initial_validation_unit_idx=initial_validation_unit_idx,
        )
        layout.addWidget(self.editor, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        if show_rescan_button:
            self.btn_apply_rescan = QPushButton("▶ Apply && Rescan", self)
            self.btn_apply_rescan.setToolTip(
                "Close editor and re-run proposal scan with the updated algorithm"
            )
            self.btn_apply_rescan.clicked.connect(self._on_apply_rescan)
            btn_row.addWidget(self.btn_apply_rescan)
        else:
            self.btn_apply_rescan = None

        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        buttons.rejected.connect(self.accept)
        buttons.accepted.connect(self.accept)
        btn_row.addWidget(buttons)
        layout.addLayout(btn_row)

    def _on_apply_rescan(self) -> None:
        self.rescan_requested = True
        self.accept()
