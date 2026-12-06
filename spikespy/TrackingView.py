import sys
from dataclasses import dataclass, field
from re import I
from typing import Any, Dict, List, Optional, Union

import numpy as np
import PySide6
from PySide6.QtCore import QSignalBlocker, Slot
import quantities as pq
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from .AlgorithmEditorDialog import AlgorithmEditorDialog
from .basic_tracking import track_basic
from .dsp.detectors import DetectorParamSpec, SpikeDetectorRegistry
from .ViewerState import ViewerState
from .helpers import qsignal_throttle
from neo import Event

_CORE_PARAM_NAMES = {"window_ms", "window_size", "threshold", "max_skip", "track_limit"}
_PIPELINE_PREFIX = "pipeline:"


class TrackingView(QMainWindow):
    def __init__(
        self,
        parent: Optional[PySide6.QtWidgets.QWidget] = None,
        state: ViewerState = None,
    ) -> None:
        super().__init__(parent)
        self.state = None
        self._syncing = False
        self._updating_ui = False
        self._state_connections: list[tuple] = []
        self.extra_param_controls: Dict[str, QWidget] = {}

        main_vbox = QVBoxLayout()
        header_layout = QHBoxLayout()
        self.lbl_active_unit = QLabel("Unit: unit_0")
        self.lbl_unit_channel = QLabel("Channel: CH0")
        header_layout.addWidget(self.lbl_active_unit)
        header_layout.addWidget(self.lbl_unit_channel)
        main_vbox.addLayout(header_layout)

        layout = QFormLayout()
        self.form_layout = layout

        algo_row = QHBoxLayout()
        self.qcb_algorithm = QComboBox(self)
        self.refresh_algorithms()
        algo_row.addWidget(self.qcb_algorithm, 1)
        self.qbut_edit_algorithms = QPushButton("Edit…", self)
        self.qbut_edit_algorithms.setToolTip(
            "Create or edit reusable multi-step spike detection algorithms"
        )
        self.qbut_edit_algorithms.clicked.connect(self._open_algorithm_editor)
        algo_row.addWidget(self.qbut_edit_algorithms)
        layout.addRow(self.tr("Algorithm"), algo_row)

        self.lbl_pipeline_summary = QLabel("", self)
        self.lbl_pipeline_summary.setWordWrap(True)
        self.lbl_pipeline_summary.setStyleSheet(
            "color: #334155; background: #f8fafc; border: 1px solid #cbd5e1; "
            "border-radius: 4px; padding: 3px 6px; font-size: 11px;"
        )
        self.lbl_pipeline_summary.setVisible(False)
        layout.addRow(self.lbl_pipeline_summary)

        qsb_window_size = QDoubleSpinBox(self)
        qsb_window_size.setMinimumWidth(100)
        qsb_window_size.setMaximum(100)
        qsb_window_size.setDecimals(1)
        qsb_window_size.setMinimum(0)
        qsb_window_size.setValue(5)
        qsb_window_size.setSingleStep(0.5)
        self.qsb_window_size = qsb_window_size
        layout.addRow(self.tr("window size (ms)"), qsb_window_size)

        qsb_threshold = QDoubleSpinBox(self)
        qsb_threshold.setMinimumWidth(100)
        qsb_threshold.setMaximum(1000000)
        qsb_threshold.setMinimum(-1000000)
        qsb_threshold.setDecimals(4)
        qsb_threshold.setValue(0.01)
        qsb_threshold.setSingleStep(0.01)
        self.qsb_threshold = qsb_threshold

        try:
            self.updateThresholdFromUnit()
        except Exception:
            pass
        ql = QHBoxLayout()
        ql.addWidget(qsb_threshold)
        qbut_threshold_update = QPushButton(
            icon=self.style().standardIcon(QStyle.SP_FileDialogContentsView)
        )
        qbut_threshold_update.clicked.connect(self.updateThresholdFromUnit)
        ql.addWidget(qbut_threshold_update)
        layout.addRow(self.tr("Threshold (mV)"), ql)

        qsb_max_skip = QSpinBox(self)
        qsb_max_skip.setMaximum(10)
        qsb_max_skip.setMinimum(0)
        qsb_max_skip.setValue(1)
        self.qsb_max_skip = qsb_max_skip
        layout.addRow(self.tr("Maximum skips"), qsb_max_skip)

        qsb_track_limit = QSpinBox(self)
        qsb_track_limit.setMaximum(1000)
        qsb_track_limit.setMinimum(0)
        qsb_track_limit.setValue(0)
        self.qsb_track_limit = qsb_track_limit
        layout.addRow(self.tr("Limit tracking"), qsb_track_limit)

        self.qcb_adaptive_window = QCheckBox(self.tr("Adaptive Drift Window"), self)
        self.qcb_adaptive_window.setToolTip(
            "Predict latency drift velocity and widen the search window on rapid ADS/recovery or missed sweeps."
        )
        layout.addRow(self.qcb_adaptive_window)

        # Dynamic container for algorithm-specific DetectorParamSpec parameters
        self.extra_params_widget = QWidget(self)
        self.extra_params_layout = QFormLayout(self.extra_params_widget)
        self.extra_params_layout.setContentsMargins(0, 0, 0, 0)
        layout.addRow(self.extra_params_widget)

        self.qcb_auto_track = QCheckBox(self.tr("Live Auto-Track"), self)
        layout.addRow(self.qcb_auto_track)

        qbut_go = QPushButton("Track")
        self.qbut_go = qbut_go
        self.qpb_track = qbut_go
        layout.addRow(qbut_go)
        qbut_go.clicked.connect(self.trackUnit)

        # Batch & unit helper buttons
        self.qbut_apply_all = QPushButton("Apply Params to All Units")
        self.qbut_apply_all.clicked.connect(self.apply_params_to_all_units)
        layout.addRow(self.qbut_apply_all)

        btn_row = QHBoxLayout()
        self.qbut_enable_all = QPushButton("Enable All Units")
        self.qbut_enable_all.clicked.connect(self.enable_all_units)
        self.qbut_disable_all = QPushButton("Disable All Units")
        self.qbut_disable_all.clicked.connect(self.disable_all_units)
        btn_row.addWidget(self.qbut_enable_all)
        btn_row.addWidget(self.qbut_disable_all)
        layout.addRow(btn_row)

        self.qbut_track_all = QPushButton("Track All Enabled Units")
        self.qbut_track_all.clicked.connect(self.track_all_enabled_units)
        layout.addRow(self.qbut_track_all)

        self.qbut_fill_missing = QPushButton("Fill Missing Spikes (This Unit)")
        self.qbut_fill_missing.setToolTip(
            "Run the selected algorithm between existing spikes to fill gaps; "
            "existing annotations are kept as anchors."
        )
        self.qbut_fill_missing.clicked.connect(self.fill_missing_spikes)
        layout.addRow(self.qbut_fill_missing)

        self.lbl_status = QLabel("")
        layout.addRow(self.lbl_status)

        main_vbox.addLayout(layout)
        w = QWidget()
        w.setLayout(main_vbox)
        self.setCentralWidget(w)

        # Build initial dynamic parameter controls
        self._rebuild_extra_param_controls(self.get_selected_algorithm())

        # Connect control changes to update active unit
        self.qcb_algorithm.currentIndexChanged.connect(self.on_algorithm_changed)
        self.qsb_window_size.valueChanged.connect(self._on_params_changed)
        self.qsb_threshold.valueChanged.connect(self._on_params_changed)
        self.qsb_max_skip.valueChanged.connect(self._on_params_changed)
        self.qsb_track_limit.valueChanged.connect(self._on_params_changed)
        self.qcb_adaptive_window.toggled.connect(self._on_params_changed)
        self.qcb_auto_track.toggled.connect(self._on_params_changed)

        self._sync_throttled = qsignal_throttle(self.sync_from_active_unit, 200, parent=self, weight="heavy")

        if state is not None:
            self.set_state(state)

    def unset_connections(self):
        """Disconnect all tracked state signal connections."""
        for sig, slot in getattr(self, "_state_connections", []):
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._state_connections = []

    @Slot()
    @Slot(int)
    @Slot(int, int)
    def _on_state_unit_sync(self, *args):
        if self.state is not None and getattr(self.state, "is_streaming", False):
            self._sync_throttled()
        else:
            self.sync_from_active_unit()

    def set_state(self, state: ViewerState):
        self.unset_connections()
        self.state = state
        if self.state is None:
            return

        for sig_name in (
            "onUnitGroupChange",
            "onActiveUnitChanged",
            "onUnitListChanged",
            "onUnitParamsChanged",
        ):
            if hasattr(self.state, sig_name):
                sig = getattr(self.state, sig_name)
                sig.connect(self._on_state_unit_sync)
                self._state_connections.append((sig, self._on_state_unit_sync))

        if hasattr(self.state, "onOfflineModeChanged"):
            self.state.onOfflineModeChanged.connect(self._update_offline_mode_ui)
            self._state_connections.append(
                (self.state.onOfflineModeChanged, self._update_offline_mode_ui)
            )
        if hasattr(self.state, "onAlgorithmLibraryChanged"):
            self.state.onAlgorithmLibraryChanged.connect(self._on_algorithm_library_changed)
            self._state_connections.append(
                (self.state.onAlgorithmLibraryChanged, self._on_algorithm_library_changed)
            )

        self.refresh_algorithms()
        self._update_offline_mode_ui()
        self.sync_from_active_unit()

    @Slot()
    def _on_algorithm_library_changed(self) -> None:
        self.refresh_algorithms()
        self.sync_from_active_unit()

    def _open_algorithm_editor(self) -> None:
        if self.state is None:
            return
        cur = self.get_selected_algorithm()
        initial_id = cur[len(_PIPELINE_PREFIX) :] if cur.startswith(_PIPELINE_PREFIX) else None
        dlg = AlgorithmEditorDialog(
            state=self.state, parent=self, initial_algorithm_id=initial_id
        )
        dlg.exec()
        self.refresh_algorithms()
        self.sync_from_active_unit()

    def _update_offline_mode_ui(self, *args) -> None:
        offline = (
            bool(getattr(self.state, "offline_mode", False))
            if self.state is not None
            else False
        )
        if hasattr(self, "qcb_auto_track"):
            self.qcb_auto_track.setVisible(not offline)

    def refresh_algorithms(self) -> None:
        """Populate algorithm combo box from SpikeDetectorRegistry and DetectionAlgorithm library."""
        current_algo = self.get_selected_algorithm()
        with QSignalBlocker(self.qcb_algorithm):
            self.qcb_algorithm.clear()
            for plugin in SpikeDetectorRegistry.list_detectors():
                self.qcb_algorithm.addItem(plugin.display_name, plugin.name)
            if self.state is not None and hasattr(self.state, "list_detection_algorithms"):
                algos = self.state.list_detection_algorithms()
                if algos:
                    self.qcb_algorithm.insertSeparator(self.qcb_algorithm.count())
                    for algo in algos:
                        self.qcb_algorithm.addItem(
                            f"Pipeline: {algo.name}", f"{_PIPELINE_PREFIX}{algo.id}"
                        )
            idx = self.qcb_algorithm.findData(current_algo)
            if idx >= 0:
                self.qcb_algorithm.setCurrentIndex(idx)

    def get_selected_algorithm(self) -> str:
        if hasattr(self, "qcb_algorithm") and self.qcb_algorithm.count() > 0:
            data = self.qcb_algorithm.currentData()
            if data:
                return str(data)
        return "basic"

    def _rebuild_extra_param_controls(self, algorithm: str) -> None:
        while self.extra_params_layout.rowCount() > 0:
            self.extra_params_layout.removeRow(0)
        self.extra_param_controls.clear()

        if str(algorithm).startswith(_PIPELINE_PREFIX):
            algo_id = str(algorithm)[len(_PIPELINE_PREFIX) :]
            algo_obj = (
                self.state.get_detection_algorithm(algo_id)
                if self.state is not None and hasattr(self.state, "get_detection_algorithm")
                else None
            )
            if algo_obj is not None:
                self.lbl_pipeline_summary.setText(f"Steps: {algo_obj.summary()}")
                self.lbl_pipeline_summary.setVisible(True)
            else:
                self.lbl_pipeline_summary.setVisible(False)
            self.extra_params_widget.setVisible(False)
            return

        self.lbl_pipeline_summary.setVisible(False)
        detector = SpikeDetectorRegistry.get(algorithm)
        for spec in detector.param_schema():
            if spec.name in _CORE_PARAM_NAMES:
                continue
            ctrl = self._create_param_widget(spec)
            self.extra_param_controls[spec.name] = ctrl
            self.extra_params_layout.addRow(spec.label, ctrl)

        self.extra_params_widget.setVisible(len(self.extra_param_controls) > 0)

    def _create_param_widget(self, spec: DetectorParamSpec) -> QWidget:
        if spec.param_type == "bool":
            w = QCheckBox(self.extra_params_widget)
            w.setChecked(bool(spec.default))
            w.toggled.connect(self._on_params_changed)
            return w
        if spec.param_type == "choice":
            w = QComboBox(self.extra_params_widget)
            for ch in spec.choices or []:
                w.addItem(str(ch), ch)
            idx = w.findData(spec.default)
            if idx >= 0:
                w.setCurrentIndex(idx)
            w.currentIndexChanged.connect(self._on_params_changed)
            return w
        if spec.param_type == "int":
            w = QSpinBox(self.extra_params_widget)
            w.setRange(int(spec.min_val), int(spec.max_val))
            w.setSingleStep(max(1, int(spec.step)))
            w.setValue(int(spec.default))
            w.valueChanged.connect(self._on_params_changed)
            return w
        w = QDoubleSpinBox(self.extra_params_widget)
        w.setDecimals(int(spec.decimals))
        w.setRange(float(spec.min_val), float(spec.max_val))
        w.setSingleStep(float(spec.step))
        w.setValue(float(spec.default))
        w.valueChanged.connect(self._on_params_changed)
        return w

    def _read_extra_params(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name, w in self.extra_param_controls.items():
            if isinstance(w, QCheckBox):
                out[name] = bool(w.isChecked())
            elif isinstance(w, QComboBox):
                out[name] = w.currentData() if w.currentData() is not None else w.currentText()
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

    def on_algorithm_changed(self, *args) -> None:
        if self._syncing:
            return
        algo = self.get_selected_algorithm()
        self._rebuild_extra_param_controls(algo)
        self._on_params_changed()

    def updateView(self):
        self.sync_from_active_unit()

    def _on_unit_updated(self, *args):
        if self.state is not None and getattr(self.state, "is_streaming", False):
            self._sync_throttled()
        else:
            self.sync_from_active_unit()

    def sync_from_active_unit(self):
        if self._updating_ui or self.state is None:
            return
        sg = None
        try:
            sg = self.state.getUnitGroup()
        except Exception:
            pass

        if sg is None and hasattr(self.state, "spike_groups") and len(self.state.spike_groups) > 0:
            if 0 <= self.state.cur_spike_group < len(self.state.spike_groups):
                sg = self.state.spike_groups[self.state.cur_spike_group]

        if sg is None:
            return

        self._syncing = True
        try:
            with (
                QSignalBlocker(self.qcb_algorithm),
                QSignalBlocker(self.qsb_window_size),
                QSignalBlocker(self.qsb_threshold),
                QSignalBlocker(self.qsb_max_skip),
                QSignalBlocker(self.qsb_track_limit),
                QSignalBlocker(self.qcb_adaptive_window),
                QSignalBlocker(self.qcb_auto_track),
            ):
                name = getattr(sg.event, "name", "") if (getattr(sg, "event", None) is not None and getattr(sg.event, "name", None)) else f"unit_{self.state.cur_spike_group}"
                ch = getattr(sg, "tracking_channel", "") or getattr(sg, "channel", "") or "default"
                self.lbl_active_unit.setText(f"Unit: {name}")
                self.lbl_unit_channel.setText(f"Channel: {ch}")

                algo_id = str(getattr(sg, "algorithm_id", "") or "").strip()
                algo = (
                    f"{_PIPELINE_PREFIX}{algo_id}"
                    if algo_id
                    and self.state is not None
                    and self.state.get_detection_algorithm(algo_id) is not None
                    else (getattr(sg, "tracking_algorithm", "basic") or "basic")
                )
                idx = self.qcb_algorithm.findData(algo)
                if idx < 0:
                    self.refresh_algorithms()
                    idx = self.qcb_algorithm.findData(algo)
                if idx >= 0 and self.qcb_algorithm.currentIndex() != idx:
                    self.qcb_algorithm.setCurrentIndex(idx)
                self._rebuild_extra_param_controls(algo)
                self._write_extra_params(getattr(sg, "tracking_params", {}) or {})

                self.qsb_window_size.setValue(float(getattr(sg, "tracking_window_ms", 5.0)))
                self.qsb_threshold.setValue(float(getattr(sg, "tracking_threshold_mv", 0.01)))
                self.qsb_max_skip.setValue(int(getattr(sg, "tracking_max_skips", 1)))
                self.qsb_track_limit.setValue(int(getattr(sg, "track_limit", 0)))
                self.qcb_adaptive_window.setChecked(
                    bool((getattr(sg, "tracking_params", None) or {}).get("adaptive_window", False))
                )
                self.qcb_auto_track.setChecked(bool(getattr(sg, "auto_track", False)))
        finally:
            self._syncing = False

    def _on_params_changed(self, *args):
        if self._syncing or self.state is None:
            return
        sg = None
        try:
            sg = self.state.getUnitGroup()
        except Exception:
            pass
        if sg is None and hasattr(self.state, "spike_groups") and 0 <= self.state.cur_spike_group < len(self.state.spike_groups):
            sg = self.state.spike_groups[self.state.cur_spike_group]
        if sg is None:
            return

        algo_sel = self.get_selected_algorithm()
        if algo_sel.startswith(_PIPELINE_PREFIX):
            pipeline_id = algo_sel[len(_PIPELINE_PREFIX) :]
            algo_val = str(getattr(sg, "tracking_algorithm", "basic") or "basic")
        else:
            pipeline_id = ""
            algo_val = algo_sel
        win_val = float(self.qsb_window_size.value())
        thresh_val = float(self.qsb_threshold.value())
        skip_val = int(self.qsb_max_skip.value())
        limit_val = int(self.qsb_track_limit.value())
        adaptive_val = bool(self.qcb_adaptive_window.isChecked())
        track_val = bool(self.qcb_auto_track.isChecked())
        extra_params = self._read_extra_params()
        extra_params["adaptive_window"] = adaptive_val

        self._updating_ui = True
        try:
            sg.tracking_algorithm = algo_val
            sg.algorithm_id = pipeline_id
            sg.tracking_window_ms = win_val
            sg.tracking_threshold_mv = thresh_val
            sg.tracking_max_skips = skip_val
            sg.track_limit = limit_val
            sg.auto_track = track_val
            if not hasattr(sg, "tracking_params") or sg.tracking_params is None:
                sg.tracking_params = {}
            sg.tracking_params.update(extra_params)
            sg._template_matcher = None
            if track_val and getattr(self.state, "is_streaming", False):
                try:
                    self.state.ensure_live_tracking_processor()
                except Exception:
                    pass

            if hasattr(sg, "event") and hasattr(sg.event, "annotations"):
                sg.event.annotations["tracking_algorithm"] = algo_val
                sg.event.annotations["algorithm_id"] = pipeline_id
                sg.event.annotations["tracking_window_ms"] = win_val
                sg.event.annotations["tracking_threshold_mv"] = thresh_val
                sg.event.annotations["tracking_max_skips"] = skip_val
                sg.event.annotations["track_limit"] = limit_val
                sg.event.annotations["auto_track"] = track_val
                sg.event.annotations["tracking_params"] = dict(sg.tracking_params)

            if hasattr(self.state, "onUnitParamsChanged"):
                self.state.onUnitParamsChanged.emit(self.state.cur_spike_group)
            elif hasattr(self.state, "onUnitGroupChange"):
                self.state.onUnitGroupChange.emit()
        finally:
            self._updating_ui = False

    def apply_params_to_all_units(self):
        if self.state is None or not hasattr(self.state, "spike_groups"):
            return
        algo_sel = self.get_selected_algorithm()
        if algo_sel.startswith(_PIPELINE_PREFIX):
            pipeline_id = algo_sel[len(_PIPELINE_PREFIX) :]
            algo_val = None
        else:
            pipeline_id = ""
            algo_val = algo_sel
        win_val = float(self.qsb_window_size.value())
        thresh_val = float(self.qsb_threshold.value())
        skip_val = int(self.qsb_max_skip.value())
        limit_val = int(self.qsb_track_limit.value())
        adaptive_val = bool(self.qcb_adaptive_window.isChecked())
        track_val = bool(self.qcb_auto_track.isChecked())
        extra_params = self._read_extra_params()
        extra_params["adaptive_window"] = adaptive_val
        self._updating_ui = True
        try:
            for sg in self.state.spike_groups:
                if algo_val is not None:
                    sg.tracking_algorithm = algo_val
                sg.algorithm_id = pipeline_id
                sg.tracking_window_ms = win_val
                sg.tracking_threshold_mv = thresh_val
                sg.tracking_max_skips = skip_val
                sg.track_limit = limit_val
                sg.auto_track = track_val
                if not hasattr(sg, "tracking_params") or sg.tracking_params is None:
                    sg.tracking_params = {}
                sg.tracking_params.update(extra_params)
                sg._template_matcher = None
                if hasattr(sg, "event") and hasattr(sg.event, "annotations"):
                    if algo_val is not None:
                        sg.event.annotations["tracking_algorithm"] = algo_val
                    sg.event.annotations["algorithm_id"] = pipeline_id
                    sg.event.annotations["tracking_window_ms"] = win_val
                    sg.event.annotations["tracking_threshold_mv"] = thresh_val
                    sg.event.annotations["tracking_max_skips"] = skip_val
                    sg.event.annotations["track_limit"] = limit_val
                    sg.event.annotations["auto_track"] = track_val
                    sg.event.annotations["tracking_params"] = dict(
                        sg.tracking_params
                    )

            if track_val and getattr(self.state, "is_streaming", False):
                try:
                    self.state.ensure_live_tracking_processor()
                except Exception:
                    pass

            if hasattr(self.state, "onUnitParamsChanged"):
                self.state.onUnitParamsChanged.emit(-1)
            elif hasattr(self.state, "onUnitGroupChange"):
                self.state.onUnitGroupChange.emit()
        finally:
            self._updating_ui = False


    def enable_all_units_tracking(self):
        """Enable auto-tracking for all units and notify views."""
        if self.state is None or not hasattr(self.state, "spike_groups"):
            return
        for sg in self.state.spike_groups:
            sg.auto_track = True
            if hasattr(sg, "event") and hasattr(sg.event, "annotations"):
                sg.event.annotations["auto_track"] = True
        self.sync_from_active_unit()
        if hasattr(self.state, "onUnitParamsChanged"):
            self.state.onUnitParamsChanged.emit(-1)
        elif hasattr(self.state, "onUnitGroupChange"):
            self.state.onUnitGroupChange.emit()

    def enable_all_units(self):
        return self.enable_all_units_tracking()

    def disable_all_units_tracking(self):
        """Disable auto-tracking for all units and notify views."""
        if self.state is None or not hasattr(self.state, "spike_groups"):
            return
        for sg in self.state.spike_groups:
            sg.auto_track = False
            if hasattr(sg, "event") and hasattr(sg.event, "annotations"):
                sg.event.annotations["auto_track"] = False
        self.sync_from_active_unit()
        if hasattr(self.state, "onUnitParamsChanged"):
            self.state.onUnitParamsChanged.emit(-1)
        elif hasattr(self.state, "onUnitGroupChange"):
            self.state.onUnitGroupChange.emit()

    def disable_all_units(self):
        return self.disable_all_units_tracking()

    def track_all_enabled_units(self):
        if self.state is None or self.state.event_signal is None:
            return
        n_sweeps = len(self.state.event_signal)
        for s in range(n_sweeps):
            self.state.track_stimulus_all_units(s)

    def on_new_sweep(self, stimno: int):
        if self.state is None:
            return
        # ViewerState.append_sweep already dispatches background tracking on QThreadPool.
        # Under UI strain, skip duplicate synchronous main-thread tracking.
        sched = getattr(self.state, "frame_scheduler", None)
        if sched is not None and sched.should_skip_nonessential_work():
            return
        self.state.track_stimulus_all_units(stimno)

    def fill_missing_spikes(self):
        """Fill gaps between existing annotations for the active unit."""
        if self.state is None:
            return
        unit_idx = getattr(self.state, "cur_spike_group", 0)
        added = self.state.track_unit_range(unit_idx, only_missing=True)
        self.lbl_status.setText(f"Filled {len(added)} missing spike(s)")
        self.sync_from_active_unit()

    def closeEvent(self, event):
        self.unset_connections()
        super().closeEvent(event)

    def updateThresholdFromUnit(self):
        if self.state is None:
            return
        unit_events = self.state.getUnitGroup().event.rescale(pq.s)
        last_event = unit_events.searchsorted(
            (self.state.event_signal[self.state.stimno] + (0.5 * pq.s)).rescale(pq.s)
        )

        starting_time = unit_events[max(last_event - 1, 0)]
        dat = self.state.analog_signal.time_slice(
            starting_time, starting_time + 0.1 * pq.ms
        )
        threshold = float(np.asarray((dat[0] * 0.8).rescale("mV").magnitude).flat[0])
        self.qsb_threshold.setValue(threshold)

    def trackUnit(self):
        algo = self.get_selected_algorithm()
        if algo.startswith(_PIPELINE_PREFIX) and self.state is not None:
            unit_idx = getattr(self.state, "cur_spike_group", 0)
            added = self.state.track_unit_range(unit_idx, only_missing=True)
            self.lbl_status.setText(f"Tracked {len(added)} spike(s)")
            self.sync_from_active_unit()
            return

        sg = self.state.getUnitGroup()
        unit_events = sg.event.rescale(pq.s)
        last_event = unit_events.searchsorted(
            (self.state.event_signal[self.state.stimno] + (0.5 * pq.s)).rescale(pq.s)
        )

        starting_time = unit_events[max(last_event - 1, 0)]
        window = self.qsb_window_size.value() * pq.ms
        threshold = self.qsb_threshold.value() * pq.mV
        extra_params = self._read_extra_params()

        evt2 = track_basic(
            self.state.analog_signal,
            self.state.event_signal,
            starting_time=starting_time,
            window=window,
            threshold=threshold,
            max_skip=self.qsb_max_skip.value(),
            track_limit=self.qsb_track_limit.value(),
            algorithm=algo,
            params=extra_params,
            adaptive_window=bool(self.qcb_adaptive_window.isChecked()),
        )

        self.state.updateUnit(
            event=evt2, merge=True
        )


if __name__ == "__main__":
    app = QApplication([])
    view = TrackingView()
    view.show()
    app.exec()
    sys.exit()
