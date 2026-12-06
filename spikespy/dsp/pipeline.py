"""Composable spike detection algorithm pipelines.

This module defines a Qt-free, step-based spike detection architecture that can
be shared across:

1. **Unit tracking** (single-unit offline/live tracking and gap filling)
2. **Automatic spike proposals** (multi-algorithm, multi-channel / channel-group
   candidate search)

Each :class:`DetectionAlgorithm` is an ordered list of
:class:`AlgorithmStepConfig` entries referencing registered
:class:`PipelineStep` implementations in :class:`PipelineStepRegistry`.
Different algorithms can combine different subsets of steps (for example,
``[zscore_detect, template_match, latency_continuity]`` vs.
``[wavelet_detect, latency_continuity]`` vs. ``[peak_threshold_detect]``).
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np
from scipy.signal import fftconvolve

from .detectors import (
    CandidatePeaks,
    DetectorParamSpec,
    SpikeDetectorRegistry,
    _convert_threshold_units,
)


# ---------------------------------------------------------------------------
# Step base class & registry
# ---------------------------------------------------------------------------


class PipelineStep:
    """Base class for a configurable step inside a :class:`DetectionAlgorithm`."""

    step_type: str = "base"
    display_name: str = "Base Step"
    stage: str = "detect"  # "detect", "refine", "link"
    description: str = ""

    def param_schema(self) -> List[DetectorParamSpec]:
        return []

    def default_params(self) -> Dict[str, Any]:
        return {spec.name: spec.default for spec in self.param_schema()}

    def merge_params(self, params: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        merged = self.default_params()
        if params:
            for k, v in params.items():
                if v is not None:
                    merged[k] = v
        return merged

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        return self.display_name


class ZScoreDetectStep(PipelineStep):
    step_type = "zscore_detect"
    display_name = "Z-Score Peak Detection"
    stage = "detect"
    description = (
        "Detects candidate peaks exceeding a Z-score (or MAD-normalized) threshold."
    )

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="z_thresh",
                label="Threshold (std)",
                param_type="float",
                default=3.0,
                min_val=0.5,
                max_val=30.0,
                step=0.25,
                decimals=2,
                tooltip="Minimum Z-score / MAD-SNR required to detect a peak.",
            ),
            DetectorParamSpec(
                name="polarity",
                label="Polarity",
                param_type="choice",
                default="both",
                choices=["both", "positive", "negative"],
                tooltip="Which peak polarity to detect.",
            ),
            DetectorParamSpec(
                name="use_mad",
                label="Robust MAD Noise",
                param_type="bool",
                default=True,
                tooltip="Estimate noise sigma via Median Absolute Deviation.",
            ),
            DetectorParamSpec(
                name="min_distance_ms",
                label="Min Peak Distance (ms)",
                param_type="float",
                default=0.5,
                min_val=0.05,
                max_val=50.0,
                step=0.1,
                decimals=2,
                tooltip="Minimum separation between adjacent detected peaks.",
            ),
            DetectorParamSpec(
                name="blank_ms",
                label="Stimulus Blanking (ms)",
                param_type="float",
                default=10.0,
                min_val=0.0,
                max_val=500.0,
                step=1.0,
                decimals=1,
                tooltip="Ignore stimulus artifact at the start of each sweep.",
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        pol = f", {p['polarity']}" if p.get("polarity", "both") != "both" else ""
        return f"Z-Score (≥{float(p['z_thresh']):.2g}σ{pol})"


class PeakThresholdDetectStep(PipelineStep):
    step_type = "peak_threshold_detect"
    display_name = "Amplitude Threshold Detection"
    stage = "detect"
    description = (
        "Detects peaks crossing an absolute physical amplitude threshold (mV or uV)."
    )

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="threshold",
                label="Threshold",
                param_type="float",
                default=0.05,
                min_val=0.0001,
                max_val=100000.0,
                step=0.01,
                decimals=4,
                tooltip="Amplitude threshold value in the selected unit.",
            ),
            DetectorParamSpec(
                name="threshold_unit",
                label="Unit",
                param_type="choice",
                default="mV",
                choices=["mV", "uV"],
                tooltip="Physical unit of the amplitude threshold.",
            ),
            DetectorParamSpec(
                name="polarity",
                label="Polarity",
                param_type="choice",
                default="both",
                choices=["both", "positive", "negative"],
                tooltip="Which peak polarity to detect.",
            ),
            DetectorParamSpec(
                name="min_distance_ms",
                label="Min Peak Distance (ms)",
                param_type="float",
                default=0.5,
                min_val=0.05,
                max_val=50.0,
                step=0.1,
                decimals=2,
            ),
            DetectorParamSpec(
                name="blank_ms",
                label="Stimulus Blanking (ms)",
                param_type="float",
                default=10.0,
                min_val=0.0,
                max_val=500.0,
                step=1.0,
                decimals=1,
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        return f"Threshold (≥{float(p['threshold']):.3g} {p['threshold_unit']})"


class WaveletDetectStep(PipelineStep):
    step_type = "wavelet_detect"
    display_name = "Wavelet Denoised Detection"
    stage = "detect"
    description = (
        "Denoises each sweep with a discrete wavelet transform before peak detection."
    )

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="threshold_sigma",
                label="Threshold (σ)",
                param_type="float",
                default=3.0,
                min_val=0.5,
                max_val=30.0,
                step=0.25,
                decimals=2,
            ),
            DetectorParamSpec(
                name="wavelet",
                label="Wavelet",
                param_type="choice",
                default="sym7",
                choices=["sym7", "db4", "db6", "coif3", "haar"],
            ),
            DetectorParamSpec(
                name="level",
                label="Decomposition Level",
                param_type="int",
                default=5,
                min_val=1,
                max_val=8,
                step=1,
            ),
            DetectorParamSpec(
                name="min_distance_ms",
                label="Min Peak Distance (ms)",
                param_type="float",
                default=0.5,
                min_val=0.05,
                max_val=50.0,
                step=0.1,
                decimals=2,
            ),
            DetectorParamSpec(
                name="blank_ms",
                label="Stimulus Blanking (ms)",
                param_type="float",
                default=10.0,
                min_val=0.0,
                max_val=500.0,
                step=1.0,
                decimals=1,
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        return f"Wavelet ({p['wavelet']}, ≥{float(p['threshold_sigma']):.2g}σ)"


class TemplateDetectStep(PipelineStep):
    step_type = "template_detect"
    display_name = "Template Matched-Filter Detection"
    stage = "detect"
    description = (
        "Convolves each sweep with a spike waveform template to find correlated peaks."
    )

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="template_shape",
                label="Template Shape",
                param_type="choice",
                default="biphasic_neg_pos",
                choices=[
                    "biphasic_neg_pos",
                    "biphasic_pos_neg",
                    "monophasic_neg",
                    "monophasic_pos",
                    "triphasic",
                ],
            ),
            DetectorParamSpec(
                name="template_width_ms",
                label="Template Width (ms)",
                param_type="float",
                default=2.0,
                min_val=0.3,
                max_val=20.0,
                step=0.25,
                decimals=2,
            ),
            DetectorParamSpec(
                name="corr_threshold",
                label="Min Correlation",
                param_type="float",
                default=0.6,
                min_val=0.05,
                max_val=0.99,
                step=0.05,
                decimals=2,
            ),
            DetectorParamSpec(
                name="blank_ms",
                label="Stimulus Blanking (ms)",
                param_type="float",
                default=10.0,
                min_val=0.0,
                max_val=500.0,
                step=1.0,
                decimals=1,
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        return f"Template Detect (r≥{float(p['corr_threshold']):.2f})"


class TemplateMatchStep(PipelineStep):
    step_type = "template_match"
    display_name = "Template Matching Filter"
    stage = "refine"
    description = (
        "Verifies and refines detected peaks by correlating waveform snippets "
        "against a unit/median or canonical spike template."
    )

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="template_source",
                label="Template Source",
                param_type="choice",
                default="auto",
                choices=[
                    "auto",
                    "biphasic_neg_pos",
                    "biphasic_pos_neg",
                    "monophasic_neg",
                    "monophasic_pos",
                    "triphasic",
                ],
                tooltip=(
                    "'auto' uses the unit's own mean waveform in tracking mode "
                    "or median cluster waveform in proposal mode."
                ),
            ),
            DetectorParamSpec(
                name="corr_threshold",
                label="Min Correlation",
                param_type="float",
                default=0.35,
                min_val=0.05,
                max_val=0.99,
                step=0.05,
                decimals=2,
            ),
            DetectorParamSpec(
                name="template_width_ms",
                label="Snippet Width (ms)",
                param_type="float",
                default=2.0,
                min_val=0.4,
                max_val=20.0,
                step=0.25,
                decimals=2,
            ),
            DetectorParamSpec(
                name="max_refine_sweeps",
                label="Max Refine Sweeps",
                param_type="int",
                default=2000,
                min_val=50,
                max_val=50000,
                step=100,
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        return f"Template Match (r≥{float(p['corr_threshold']):.2f})"


class LatencyWindowStep(PipelineStep):
    step_type = "latency_window"
    display_name = "Latency Window Filter"
    stage = "refine"
    description = (
        "Restricts detections to a specific post-stimulus latency range (ms)."
    )

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="min_latency_ms",
                label="Min Latency (ms)",
                param_type="float",
                default=10.0,
                min_val=0.0,
                max_val=2000.0,
                step=1.0,
                decimals=1,
            ),
            DetectorParamSpec(
                name="max_latency_ms",
                label="Max Latency (ms, 0=end)",
                param_type="float",
                default=0.0,
                min_val=0.0,
                max_val=5000.0,
                step=5.0,
                decimals=1,
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        lo = float(p["min_latency_ms"])
        hi = float(p["max_latency_ms"])
        return f"Latency ({lo:.0f}–{hi:.0f}ms)" if hi > 0 else f"Latency (≥{lo:.0f}ms)"


class SNRGateStep(PipelineStep):
    step_type = "snr_gate"
    display_name = "SNR & Polarity Gate"
    stage = "refine"
    description = "Drops candidate peaks below a minimum SNR or wrong polarity."

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="min_snr",
                label="Min SNR (σ)",
                param_type="float",
                default=3.0,
                min_val=0.5,
                max_val=30.0,
                step=0.25,
                decimals=2,
            ),
            DetectorParamSpec(
                name="polarity",
                label="Polarity",
                param_type="choice",
                default="both",
                choices=["both", "positive", "negative"],
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        return f"SNR Gate (≥{float(p['min_snr']):.2g}σ)"


class LatencyContinuityStep(PipelineStep):
    step_type = "latency_continuity"
    display_name = "Latency Continuity / Drift Check"
    stage = "link"
    description = (
        "Checks whether spikes follow a consistent (or smoothly drifting) "
        "latency across consecutive sweeps."
    )

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="window_ms",
                label="Search Window (ms)",
                param_type="float",
                default=4.0,
                min_val=0.2,
                max_val=100.0,
                step=0.5,
                decimals=2,
                tooltip="Maximum latency jump allowed between adjacent sweeps.",
            ),
            DetectorParamSpec(
                name="max_skips",
                label="Max Missed Sweeps",
                param_type="int",
                default=2,
                min_val=0,
                max_val=20,
                step=1,
            ),
            DetectorParamSpec(
                name="adaptive_drift",
                label="Adaptive Drift Tracking",
                param_type="bool",
                default=True,
                tooltip="Predict latency drift velocity (e.g., ADS / recovery).",
            ),
            DetectorParamSpec(
                name="min_hits",
                label="Min Recurring Sweeps",
                param_type="int",
                default=3,
                min_val=2,
                max_val=200,
                step=1,
            ),
            DetectorParamSpec(
                name="max_jitter_ms",
                label="Max Jitter (ms)",
                param_type="float",
                default=2.0,
                min_val=0.1,
                max_val=50.0,
                step=0.25,
                decimals=2,
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        mode = "drift" if p.get("adaptive_drift", True) else "fixed"
        return f"Latency Check (±{float(p['window_ms']):.2g}ms, {mode})"


class ADSDriftStep(PipelineStep):
    step_type = "ads_drift"
    display_name = "ADS Slowing Trajectory"
    stage = "link"
    description = (
        "Matches spikes against activity-dependent slowing (ADS) trajectories "
        "for C-fibre recordings."
    )

    def param_schema(self) -> List[DetectorParamSpec]:
        return [
            DetectorParamSpec(
                name="match_window_ms",
                label="ADS Match Window (ms)",
                param_type="float",
                default=4.0,
                min_val=0.5,
                max_val=50.0,
                step=0.5,
                decimals=2,
            ),
        ]

    def summarize(self, params: Optional[Mapping[str, Any]] = None) -> str:
        p = self.merge_params(params)
        return f"ADS Drift (±{float(p['match_window_ms']):.2g}ms)"


class PipelineStepRegistry:
    """Global registry of composable detection pipeline steps."""

    _steps: Dict[str, Type[PipelineStep]] = {}

    @classmethod
    def register(cls, step_cls: Type[PipelineStep]) -> Type[PipelineStep]:
        cls._steps[str(step_cls.step_type)] = step_cls
        return step_cls

    @classmethod
    def get(cls, step_type: str) -> PipelineStep:
        step_cls = cls._steps.get(str(step_type))
        if step_cls is None:
            raise KeyError(f"Unknown pipeline step type: {step_type!r}")
        return step_cls()

    @classmethod
    def has(cls, step_type: str) -> bool:
        return str(step_type) in cls._steps

    @classmethod
    def list_steps(cls, stage: Optional[str] = None) -> List[PipelineStep]:
        out = [c() for c in cls._steps.values()]
        if stage is not None:
            out = [s for s in out if s.stage == stage]
        return out

    @classmethod
    def step_types(cls) -> List[str]:
        return list(cls._steps.keys())


for _step_cls in (
    ZScoreDetectStep,
    PeakThresholdDetectStep,
    WaveletDetectStep,
    TemplateDetectStep,
    TemplateMatchStep,
    LatencyWindowStep,
    SNRGateStep,
    LatencyContinuityStep,
    ADSDriftStep,
):
    PipelineStepRegistry.register(_step_cls)


# ---------------------------------------------------------------------------
# Algorithm & Assignment data models
# ---------------------------------------------------------------------------


@dataclass
class AlgorithmStepConfig:
    """One configured step inside a :class:`DetectionAlgorithm`."""

    step_type: str
    enabled: bool = True
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.step_type = str(self.step_type or "").strip()
        self.enabled = bool(self.enabled)
        self.params = dict(self.params or {})

    def resolved_params(self) -> Dict[str, Any]:
        if PipelineStepRegistry.has(self.step_type):
            return PipelineStepRegistry.get(self.step_type).merge_params(self.params)
        return dict(self.params)

    def summarize(self) -> str:
        if PipelineStepRegistry.has(self.step_type):
            return PipelineStepRegistry.get(self.step_type).summarize(self.params)
        return self.step_type

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_type": self.step_type,
            "enabled": bool(self.enabled),
            "params": copy.deepcopy(self.params),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "AlgorithmStepConfig":
        if isinstance(data, cls):
            return cls(
                step_type=data.step_type,
                enabled=data.enabled,
                params=copy.deepcopy(data.params),
            )
        if not isinstance(data, Mapping):
            return cls(step_type="zscore_detect")
        return cls(
            step_type=str(data.get("step_type", "zscore_detect") or "zscore_detect"),
            enabled=bool(data.get("enabled", True)),
            params=dict(data.get("params") or {}),
        )


@dataclass
class DetectionAlgorithm:
    """Named, reusable spike detection pipeline composed of configurable steps."""

    id: str
    name: str
    description: str = ""
    steps: List[AlgorithmStepConfig] = field(default_factory=list)
    builtin: bool = False

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip() or f"algo_{uuid.uuid4().hex[:8]}"
        self.name = str(self.name or self.id).strip()
        self.description = str(self.description or "").strip()
        self.steps = [AlgorithmStepConfig.from_dict(s) for s in (self.steps or [])]
        self.builtin = bool(self.builtin)

    def enabled_steps(self, stage: Optional[str] = None) -> List[AlgorithmStepConfig]:
        out: List[AlgorithmStepConfig] = []
        for s in self.steps:
            if not s.enabled:
                continue
            if stage is not None and PipelineStepRegistry.has(s.step_type):
                if PipelineStepRegistry.get(s.step_type).stage != stage:
                    continue
            out.append(s)
        return out

    def first_step(self, step_type: str) -> Optional[AlgorithmStepConfig]:
        for s in self.steps:
            if s.enabled and s.step_type == step_type:
                return s
        return None

    def summary(self) -> str:
        active = [s.summarize() for s in self.steps if s.enabled]
        return " → ".join(active) if active else "No active steps"

    def clone(self, *, new_id: Optional[str] = None, new_name: Optional[str] = None) -> "DetectionAlgorithm":
        return DetectionAlgorithm(
            id=new_id or f"algo_{uuid.uuid4().hex[:8]}",
            name=new_name or f"{self.name} (Copy)",
            description=self.description,
            steps=[AlgorithmStepConfig.from_dict(s) for s in self.steps],
            builtin=False,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "steps": [s.to_dict() for s in self.steps],
            "builtin": bool(self.builtin),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "DetectionAlgorithm":
        if isinstance(data, cls):
            return cls(
                id=data.id,
                name=data.name,
                description=data.description,
                steps=[AlgorithmStepConfig.from_dict(s) for s in data.steps],
                builtin=data.builtin,
            )
        if not isinstance(data, Mapping):
            return default_algorithms()[0]
        return cls(
            id=str(data.get("id", "") or ""),
            name=str(data.get("name", "") or "Custom Algorithm"),
            description=str(data.get("description", "") or ""),
            steps=[AlgorithmStepConfig.from_dict(s) for s in (data.get("steps") or [])],
            builtin=bool(data.get("builtin", False)),
        )


@dataclass
class ProposalAssignment:
    """Applies one configured :class:`DetectionAlgorithm` to a channel or channel group.

    Multiple assignments can reference the same ``algorithm_id`` (duplicates)
    with different channel scopes or parameter overrides.
    """

    algorithm_id: str = "balanced_zscore_template"
    channel_scope: str = "active"  # "active", "all", "group:<name>", "channels"
    channels: List[str] = field(default_factory=list)
    enabled: bool = True
    name: str = ""
    weight: float = 1.0
    param_overrides: Dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip() or f"assign_{uuid.uuid4().hex[:8]}"
        self.algorithm_id = str(self.algorithm_id or "balanced_zscore_template").strip()
        self.channel_scope = str(self.channel_scope or "active").strip()
        self.channels = [
            str(c).strip() for c in (self.channels or []) if str(c).strip()
        ]
        self.enabled = bool(self.enabled)
        self.name = str(self.name or "").strip()
        self.weight = max(0.05, float(self.weight if self.weight is not None else 1.0))
        self.param_overrides = dict(self.param_overrides or {})

    def scope_label(self) -> str:
        if self.channel_scope == "active":
            return "Active Ch"
        if self.channel_scope == "all":
            return "All Ch"
        if self.channel_scope.startswith("group:"):
            return f"Group: {self.channel_scope[len('group:'):]}"
        if self.channels:
            if len(self.channels) == 1:
                return self.channels[0]
            if len(self.channels) <= 3:
                return ", ".join(self.channels)
            return f"{len(self.channels)} ch ({self.channels[0]}, …)"
        return "Active Ch"

    def resolve_channels(
        self,
        available_channels: Sequence[str],
        *,
        active_channels: Optional[Sequence[str]] = None,
        channel_groups: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> List[str]:
        avail_list = [str(c) for c in available_channels]
        avail_set = set(avail_list)
        if not avail_list:
            return []
        if self.channel_scope == "all":
            return list(avail_list)
        if self.channel_scope == "active":
            act = [str(c) for c in (active_channels or []) if str(c) in avail_set]
            return act if act else list(avail_list)
        if self.channel_scope.startswith("group:"):
            grp_name = self.channel_scope[len("group:") :]
            grp_chs = (channel_groups or {}).get(grp_name, [])
            resolved = [str(c) for c in grp_chs if str(c) in avail_set]
            return resolved
        if self.channels:
            return [c for c in self.channels if c in avail_set]
        act = [str(c) for c in (active_channels or []) if str(c) in avail_set]
        return act if act else list(avail_list)

    def clone(self) -> "ProposalAssignment":
        return ProposalAssignment(
            algorithm_id=self.algorithm_id,
            channel_scope=self.channel_scope,
            channels=list(self.channels),
            enabled=self.enabled,
            name=self.name,
            weight=self.weight,
            param_overrides=copy.deepcopy(self.param_overrides),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "algorithm_id": self.algorithm_id,
            "channel_scope": self.channel_scope,
            "channels": list(self.channels),
            "enabled": bool(self.enabled),
            "name": self.name,
            "weight": float(self.weight),
            "param_overrides": copy.deepcopy(self.param_overrides),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ProposalAssignment":
        if isinstance(data, cls):
            return cls(
                id=data.id,
                algorithm_id=data.algorithm_id,
                channel_scope=data.channel_scope,
                channels=list(data.channels),
                enabled=data.enabled,
                name=data.name,
                weight=data.weight,
                param_overrides=copy.deepcopy(data.param_overrides),
            )
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            id=str(data.get("id", "") or ""),
            algorithm_id=str(
                data.get("algorithm_id", "balanced_zscore_template")
                or "balanced_zscore_template"
            ),
            channel_scope=str(data.get("channel_scope", "active") or "active"),
            channels=list(data.get("channels") or []),
            enabled=bool(data.get("enabled", True)),
            name=str(data.get("name", "") or ""),
            weight=float(
                data.get("weight", 1.0) if data.get("weight") is not None else 1.0
            ),
            param_overrides=dict(data.get("param_overrides") or {}),
        )


def default_algorithms() -> List[DetectionAlgorithm]:
    """Built-in starter algorithms covering the most common workflows."""
    return [
        DetectionAlgorithm(
            id="balanced_zscore_template",
            name="Z-Score + Template + Latency",
            description="Initial Z-score peak detection, template matching, and latency continuity check.",
            builtin=True,
            steps=[
                AlgorithmStepConfig(
                    "zscore_detect",
                    params={
                        "z_thresh": 3.0,
                        "polarity": "both",
                        "use_mad": True,
                        "min_distance_ms": 0.5,
                        "blank_ms": 10.0,
                    },
                ),
                AlgorithmStepConfig(
                    "template_match",
                    params={
                        "template_source": "auto",
                        "corr_threshold": 0.35,
                        "template_width_ms": 2.0,
                    },
                ),
                AlgorithmStepConfig(
                    "latency_continuity",
                    params={
                        "window_ms": 4.0,
                        "max_skips": 2,
                        "adaptive_drift": True,
                        "min_hits": 3,
                        "max_jitter_ms": 2.0,
                    },
                ),
            ],
        ),
        DetectionAlgorithm(
            id="fast_peak_latency",
            name="Fast Peak + Latency (No Template)",
            description="High-SNR peak detection followed directly by latency continuity.",
            builtin=True,
            steps=[
                AlgorithmStepConfig(
                    "zscore_detect",
                    params={
                        "z_thresh": 4.0,
                        "polarity": "both",
                        "use_mad": True,
                        "min_distance_ms": 0.8,
                        "blank_ms": 8.0,
                    },
                ),
                AlgorithmStepConfig(
                    "latency_continuity",
                    params={
                        "window_ms": 3.0,
                        "max_skips": 1,
                        "adaptive_drift": False,
                        "min_hits": 4,
                        "max_jitter_ms": 1.2,
                    },
                ),
            ],
        ),
        DetectionAlgorithm(
            id="ads_c_fibre",
            name="ADS Drift Tracking (C-Fibre)",
            description="Adaptive drift tracking tuned for activity-dependent slowing.",
            builtin=True,
            steps=[
                AlgorithmStepConfig(
                    "zscore_detect",
                    params={
                        "z_thresh": 3.25,
                        "polarity": "both",
                        "use_mad": True,
                        "min_distance_ms": 0.5,
                        "blank_ms": 10.0,
                    },
                ),
                AlgorithmStepConfig(
                    "template_match",
                    params={
                        "template_source": "auto",
                        "corr_threshold": 0.30,
                        "template_width_ms": 2.0,
                    },
                ),
                AlgorithmStepConfig(
                    "latency_continuity",
                    params={
                        "window_ms": 4.5,
                        "max_skips": 3,
                        "adaptive_drift": True,
                        "min_hits": 4,
                        "max_jitter_ms": 1.5,
                    },
                ),
                AlgorithmStepConfig(
                    "ads_drift",
                    params={"match_window_ms": 4.0},
                ),
            ],
        ),
        DetectionAlgorithm(
            id="wavelet_template",
            name="Wavelet Denoise + Template",
            description="Wavelet denoising before peak extraction, template check, and tracking.",
            builtin=True,
            steps=[
                AlgorithmStepConfig(
                    "wavelet_detect",
                    params={
                        "threshold_sigma": 3.0,
                        "wavelet": "sym7",
                        "level": 5,
                        "min_distance_ms": 0.5,
                        "blank_ms": 10.0,
                    },
                ),
                AlgorithmStepConfig(
                    "template_match",
                    params={
                        "template_source": "auto",
                        "corr_threshold": 0.35,
                        "template_width_ms": 2.0,
                    },
                ),
                AlgorithmStepConfig(
                    "latency_continuity",
                    params={
                        "window_ms": 4.0,
                        "max_skips": 2,
                        "adaptive_drift": True,
                        "min_hits": 3,
                        "max_jitter_ms": 2.0,
                    },
                ),
            ],
        ),
        DetectionAlgorithm(
            id="template_matched_filter",
            name="Template Matched Filter",
            description="Direct template convolution followed by latency continuity.",
            builtin=True,
            steps=[
                AlgorithmStepConfig(
                    "template_detect",
                    params={
                        "template_shape": "biphasic_neg_pos",
                        "template_width_ms": 2.0,
                        "corr_threshold": 0.60,
                        "blank_ms": 10.0,
                    },
                ),
                AlgorithmStepConfig(
                    "latency_continuity",
                    params={
                        "window_ms": 4.0,
                        "max_skips": 2,
                        "adaptive_drift": True,
                        "min_hits": 3,
                        "max_jitter_ms": 2.0,
                    },
                ),
            ],
        ),
    ]


def default_algorithm_library() -> Dict[str, DetectionAlgorithm]:
    return {algo.id: algo for algo in default_algorithms()}


# ---------------------------------------------------------------------------
# Helpers for executing a DetectionAlgorithm on sweeps (Unit Tracking mode)
# ---------------------------------------------------------------------------


def _apply_step_overrides(
    step_idx: int,
    step_cfg: AlgorithmStepConfig,
    overrides: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    params = step_cfg.resolved_params()
    if not overrides:
        return params
    prefix = f"{step_idx}."
    for k, v in overrides.items():
        if v is None:
            continue
        if k.startswith(prefix):
            params[k[len(prefix) :]] = v
        elif "." not in k and k in params:
            params[k] = v
    return params


def _synthetic_template(shape: str, fs_hz: float, width_ms: float) -> np.ndarray:
    n = max(5, int(round(max(0.2, float(width_ms)) * float(fs_hz) / 1000.0)))
    if n % 2 == 0:
        n += 1
    t = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    env = np.exp(-3.5 * t * t)
    s = str(shape or "biphasic_neg_pos").strip().lower()
    if s == "biphasic_pos_neg":
        wf = -np.sin(np.pi * t) * env
    elif s == "monophasic_neg":
        wf = -env
    elif s == "monophasic_pos":
        wf = env
    elif s == "triphasic":
        wf = (1.0 - 4.0 * t * t) * env
    else:
        wf = np.sin(np.pi * t) * env
    wf = wf - np.mean(wf)
    norm = float(np.linalg.norm(wf))
    return wf / norm if norm > 1e-12 else wf


def _snippet_corr(
    arr: np.ndarray, idx: int, template: np.ndarray
) -> float:
    half = len(template) // 2
    lo = int(idx) - half
    hi = lo + len(template)
    if lo < 0 or hi > len(arr):
        return -1.0
    seg = arr[lo:hi].astype(np.float64, copy=False)
    seg = seg - np.mean(seg)
    norm = float(np.linalg.norm(seg))
    if norm <= 1e-12:
        return 0.0
    tpl = template - np.mean(template)
    tnorm = float(np.linalg.norm(tpl))
    if tnorm <= 1e-12:
        return 0.0
    return float(np.dot(seg, tpl) / (norm * tnorm))


def _estimate_noise_sigma(arr: np.ndarray, use_mad: bool = True) -> float:
    if arr.size == 0:
        return 1.0
    if use_mad:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        sigma = 1.4826 * mad
        if sigma > 1e-12:
            return sigma
    std = float(np.std(arr))
    return std if std > 1e-12 else 1.0


def _run_detect_step_on_trace(
    step_cfg: AlgorithmStepConfig,
    params: Dict[str, Any],
    arr: np.ndarray,
    fs_hz: float,
    min_idx: int,
    max_idx: int,
    waveform_units: Any = None,
) -> CandidatePeaks:
    st = step_cfg.step_type
    n = arr.shape[0]
    blank_samples = int(round(max(0.0, float(params.get("blank_ms", 0.0))) * fs_hz / 1000.0))
    lo = max(int(min_idx), blank_samples)
    hi = min(int(max_idx), n)
    if hi <= lo:
        return CandidatePeaks([], [])

    if st == "zscore_detect":
        return SpikeDetectorRegistry.find_candidates(
            "zscore",
            arr,
            fs_hz=fs_hz,
            params={
                "z_thresh": float(params.get("z_thresh", 3.0)),
                "polarity": str(params.get("polarity", "both")),
                "use_mad": bool(params.get("use_mad", True)),
                "min_distance_ms": float(params.get("min_distance_ms", 0.5)),
            },
            min_idx=lo,
            max_idx=hi,
        )

    if st == "peak_threshold_detect":
        thresh = float(params.get("threshold", 0.05))
        unit = str(params.get("threshold_unit", "mV")).lower()
        # Convert mV / uV to match waveform_units if known
        if waveform_units is not None:
            wf_u = str(waveform_units).lower()
            if unit == "mv" and ("uv" in wf_u or "µv" in wf_u or "μv" in wf_u):
                thresh *= 1000.0
            elif unit in ("uv", "µv", "μv") and "mv" in wf_u:
                thresh *= 0.001
            elif unit == "mv" and "v" in wf_u and "mv" not in wf_u and "uv" not in wf_u:
                thresh *= 0.001
        return SpikeDetectorRegistry.find_candidates(
            "basic",
            arr,
            fs_hz=fs_hz,
            params={
                "threshold": thresh,
                "polarity": str(params.get("polarity", "both")),
                "min_distance_ms": float(params.get("min_distance_ms", 0.5)),
            },
            min_idx=lo,
            max_idx=hi,
        )

    if st == "wavelet_detect":
        return SpikeDetectorRegistry.find_candidates(
            "wavelet",
            arr,
            fs_hz=fs_hz,
            params={
                "threshold_sigma": float(params.get("threshold_sigma", 3.0)),
                "wavelet": str(params.get("wavelet", "sym7")),
                "level": int(params.get("level", 5)),
                "min_distance_ms": float(params.get("min_distance_ms", 0.5)),
            },
            min_idx=lo,
            max_idx=hi,
        )

    if st == "template_detect":
        tpl = _synthetic_template(
            str(params.get("template_shape", "biphasic_neg_pos")),
            fs_hz,
            float(params.get("template_width_ms", 2.0)),
        )
        sub = arr[lo:hi]
        if sub.size < tpl.size:
            return CandidatePeaks([], [])
        sub_zero = sub - np.mean(sub)
        conv = fftconvolve(sub_zero, tpl[::-1], mode="same")
        # Local energy normalization
        win = np.ones(tpl.size, dtype=np.float64)
        local_energy = np.sqrt(np.maximum(1e-12, fftconvolve(sub_zero * sub_zero, win, mode="same")))
        corr = conv / local_energy
        min_corr = float(params.get("corr_threshold", 0.6))
        min_dist = max(1, int(round(float(params.get("min_distance_ms", 0.5)) * fs_hz / 1000.0)))
        from scipy.signal import find_peaks

        pks, _ = find_peaks(corr, height=min_corr, distance=min_dist)
        return CandidatePeaks(pks + lo, corr[pks])

    return CandidatePeaks([], [])


def detect_sweep_with_algorithm(
    algorithm: DetectionAlgorithm,
    trace_1d: Any,
    fs_hz: float,
    expected_idx: Optional[int] = None,
    *,
    template_waveform: Optional[np.ndarray] = None,
    template_matcher: Any = None,
    multi_channel_getter: Optional[Callable[[int], np.ndarray]] = None,
    param_overrides: Optional[Mapping[str, Any]] = None,
    waveform_units: Any = None,
) -> Optional[int]:
    """Run a :class:`DetectionAlgorithm` on a single sweep (unit tracking mode).

    Executes the algorithm's Detect step(s) around ``expected_idx`` (bounded by
    the Link step's ``window_ms`` if present), then applies every enabled
    Refine step (latency window, SNR gate, template match) in order, and
    returns the best surviving sample index (or ``None``).
    """
    arr_data = getattr(trace_1d, "magnitude", trace_1d)
    arr = np.asarray(arr_data, dtype=np.float64).ravel()
    if arr.size == 0 or fs_hz <= 0:
        return None
    if waveform_units is None and hasattr(trace_1d, "units"):
        waveform_units = trace_1d.units

    # Determine search window from latency_continuity step or overrides
    link_step = algorithm.first_step("latency_continuity")
    window_ms = 5.0
    if link_step is not None:
        link_idx = algorithm.steps.index(link_step)
        lp = _apply_step_overrides(link_idx, link_step, param_overrides)
        window_ms = float(lp.get("window_ms", 4.0))
    if param_overrides and "window_ms" in param_overrides and param_overrides["window_ms"] is not None:
        window_ms = float(param_overrides["window_ms"])

    if expected_idx is not None:
        half_win = max(1, int(round((window_ms / 1000.0) * float(fs_hz) / 2.0)))
        min_idx = max(0, int(expected_idx) - half_win)
        max_idx = min(arr.size, int(expected_idx) + half_win + 1)
    else:
        min_idx = 0
        max_idx = arr.size

    # 1. Run Detect steps (union of peaks)
    cand_indices: List[int] = []
    cand_scores: List[float] = []
    has_detect = False
    for idx, step_cfg in enumerate(algorithm.steps):
        if not step_cfg.enabled or not PipelineStepRegistry.has(step_cfg.step_type):
            continue
        if PipelineStepRegistry.get(step_cfg.step_type).stage != "detect":
            continue
        has_detect = True
        p = _apply_step_overrides(idx, step_cfg, param_overrides)
        # In tracking mode, don't let stimulus blanking override explicit expected_idx window
        if expected_idx is not None:
            p = dict(p)
            p["blank_ms"] = 0.0
        peaks = _run_detect_step_on_trace(
            step_cfg, p, arr, float(fs_hz), min_idx, max_idx, waveform_units=waveform_units
        )
        for s_idx, sc in zip(peaks.sample_indices, peaks.scores):
            cand_indices.append(int(s_idx))
            cand_scores.append(float(sc))

    if not has_detect:
        # Fallback: local extremum inside search window
        sub = arr[min_idx:max_idx]
        if sub.size == 0:
            return None
        best_local = int(np.argmax(np.abs(sub)))
        cand_indices = [min_idx + best_local]
        cand_scores = [float(abs(sub[best_local]))]

    if not cand_indices:
        return None

    # Deduplicate nearby indices keeping highest score
    paired = sorted(zip(cand_indices, cand_scores), key=lambda x: x[1], reverse=True)
    candidates: List[Tuple[int, float]] = []
    for s_idx, sc in paired:
        if all(abs(s_idx - kept) > 1 for kept, _ in candidates):
            candidates.append((s_idx, sc))

    # 2. Run Refine steps in order
    sigma = _estimate_noise_sigma(arr, use_mad=True)
    med = float(np.median(arr))
    for idx, step_cfg in enumerate(algorithm.steps):
        if not step_cfg.enabled or not PipelineStepRegistry.has(step_cfg.step_type):
            continue
        if PipelineStepRegistry.get(step_cfg.step_type).stage != "refine":
            continue
        p = _apply_step_overrides(idx, step_cfg, param_overrides)
        st = step_cfg.step_type

        if st == "latency_window":
            lo_ms = float(p.get("min_latency_ms", 0.0))
            hi_ms = float(p.get("max_latency_ms", 0.0))
            lo_s = int(round(lo_ms * fs_hz / 1000.0))
            hi_s = int(round(hi_ms * fs_hz / 1000.0)) if hi_ms > 0 else arr.size
            candidates = [(i, sc) for i, sc in candidates if lo_s <= i <= hi_s]

        elif st == "snr_gate":
            min_snr = float(p.get("min_snr", 3.0))
            pol = str(p.get("polarity", "both")).lower()
            kept: List[Tuple[int, float]] = []
            for i, sc in candidates:
                val = float(arr[i] - med)
                if pol == "positive" and val <= 0:
                    continue
                if pol == "negative" and val >= 0:
                    continue
                if abs(val) / sigma >= min_snr:
                    kept.append((i, sc))
            candidates = kept

        elif st == "template_match":
            min_corr = float(p.get("corr_threshold", 0.35))
            source = str(p.get("template_source", "auto"))
            width_ms = float(p.get("template_width_ms", 2.0))
            tpl: Optional[np.ndarray] = None
            if source == "auto" and template_waveform is not None and len(template_waveform) >= 3:
                tpl = np.asarray(template_waveform, dtype=np.float64).ravel()
            elif source != "auto":
                tpl = _synthetic_template(source, fs_hz, width_ms)

            if tpl is not None:
                kept_t: List[Tuple[int, float]] = []
                for i, sc in candidates:
                    r = _snippet_corr(arr, i, tpl)
                    if r >= min_corr:
                        kept_t.append((i, sc * (0.5 + 0.5 * r)))
                candidates = kept_t
            elif template_matcher is not None and hasattr(template_matcher, "score_snippet"):
                kept_m: List[Tuple[int, float]] = []
                for i, sc in candidates:
                    try:
                        snip = (
                            multi_channel_getter(i)
                            if multi_channel_getter is not None
                            else arr[max(0, i - 15) : min(arr.size, i + 16)]
                        )
                        r = float(template_matcher.score_snippet(snip))
                    except Exception:
                        r = 1.0
                    if r >= min_corr:
                        kept_m.append((i, sc * (0.5 + 0.5 * r)))
                candidates = kept_m

        if not candidates:
            return None

    # 3. Pick best candidate (prefer closest to expected_idx weighted by score)
    if expected_idx is not None:
        half_win = max(1.0, (window_ms / 1000.0) * float(fs_hz) / 2.0)
        best_idx = max(
            candidates,
            key=lambda x: x[1] * max(0.1, 1.0 - 0.5 * abs(x[0] - expected_idx) / half_win),
        )[0]
    else:
        best_idx = max(candidates, key=lambda x: x[1])[0]
    return int(best_idx)


def algorithm_tracking_settings(
    algorithm: DetectionAlgorithm,
    param_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract core tracking settings (window_ms, max_skip, adaptive_window) from an algorithm."""
    out = {
        "window_ms": 4.0,
        "max_skip": 2,
        "adaptive_window": True,
        "track_limit": 0,
    }
    link_step = algorithm.first_step("latency_continuity")
    if link_step is not None:
        idx = algorithm.steps.index(link_step)
        lp = _apply_step_overrides(idx, link_step, param_overrides)
        out["window_ms"] = float(lp.get("window_ms", 4.0))
        out["max_skip"] = int(lp.get("max_skips", 2))
        out["adaptive_window"] = bool(lp.get("adaptive_drift", True))
    if param_overrides:
        for k in ("window_ms", "max_skip", "adaptive_window", "track_limit"):
            if k in param_overrides and param_overrides[k] is not None:
                out[k] = param_overrides[k]
    return out


# ---------------------------------------------------------------------------
# Serialization & JSON file export / import
# ---------------------------------------------------------------------------


def serialize_algorithm_library(
    library: Mapping[str, DetectionAlgorithm],
) -> str:
    """Serialize a mapping of ``{id: DetectionAlgorithm}`` to a JSON string."""
    import json

    payload = {
        "version": 1,
        "algorithms": [
            DetectionAlgorithm.from_dict(algo).to_dict()
            for algo in (library or {}).values()
        ],
    }
    return json.dumps(payload, indent=2)


def deserialize_algorithm_library(raw_json: Any) -> Dict[str, DetectionAlgorithm]:
    """Parse a JSON string (or dict/list) into ``{id: DetectionAlgorithm}``."""
    import json

    if not raw_json:
        return {}
    data = raw_json
    if isinstance(raw_json, (bytes, bytearray)):
        raw_json = raw_json.decode("utf-8", errors="ignore")
    if isinstance(raw_json, str):
        text = raw_json.strip()
        if not text:
            return {}
        try:
            data = json.loads(text)
        except Exception:
            return {}

    items: List[Any] = []
    if isinstance(data, list):
        items = data
    elif isinstance(data, Mapping):
        if isinstance(data.get("algorithms"), list):
            items = list(data["algorithms"])
        elif isinstance(data.get("algorithm_library"), Mapping):
            items = list(data["algorithm_library"].values())
        elif "steps" in data and ("id" in data or "name" in data):
            items = [data]
        else:
            # Plain {id: algo_dict} mapping
            items = [v for v in data.values() if isinstance(v, Mapping)]

    out: Dict[str, DetectionAlgorithm] = {}
    for entry in items:
        try:
            algo = DetectionAlgorithm.from_dict(entry)
            if algo.id:
                out[algo.id] = algo
        except Exception:
            continue
    return out


def export_algorithms_to_file(
    algorithms: Sequence[DetectionAlgorithm], path: Any
) -> None:
    """Write one or more :class:`DetectionAlgorithm` definitions to a JSON file."""
    from pathlib import Path

    lib = {algo.id: DetectionAlgorithm.from_dict(algo) for algo in algorithms}
    Path(path).write_text(serialize_algorithm_library(lib), encoding="utf-8")


def import_algorithms_from_file(path: Any) -> List[DetectionAlgorithm]:
    """Load one or more :class:`DetectionAlgorithm` definitions from a JSON file."""
    from pathlib import Path

    raw = Path(path).read_text(encoding="utf-8")
    return list(deserialize_algorithm_library(raw).values())


# ---------------------------------------------------------------------------
# Unit Fingerprinting ("Find Similar Unit") & Algorithm Validation
# ---------------------------------------------------------------------------


def build_algorithm_from_unit(
    unit_name: str,
    erp_2d: Any,
    fs_hz: float,
    samples_by_sweep: Mapping[int, int],
    *,
    match_waveform: bool = True,
    match_latency: bool = False,
    match_drift: bool = True,
) -> DetectionAlgorithm:
    """Synthesize a tailored :class:`DetectionAlgorithm` from an annotated unit's statistics."""
    arr = np.asarray(getattr(erp_2d, "magnitude", erp_2d), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_sweeps, n_samples = arr.shape if arr.ndim == 2 else (0, 0)
    sr = max(1.0, float(fs_hz or 10000.0))

    snrs: List[float] = []
    signs: List[float] = []
    latencies_ms: List[float] = []
    ordered_stims = sorted(int(s) for s in (samples_by_sweep or {}).keys())

    for s in ordered_stims:
        idx = int(samples_by_sweep[s])
        if 0 <= s < n_sweeps and 0 <= idx < n_samples:
            row = arr[s]
            med = float(np.median(row))
            sigma = _estimate_noise_sigma(row, use_mad=True)
            val = float(row[idx] - med)
            snrs.append(abs(val) / sigma)
            signs.append(1.0 if val >= 0 else -1.0)
            latencies_ms.append((idx / sr) * 1000.0)

    median_snr = float(np.median(snrs)) if snrs else 4.0
    z_thresh = float(np.clip(round(median_snr * 0.72, 2), 2.0, 12.0))

    pos_frac = float(np.mean([1.0 if sg > 0 else 0.0 for sg in signs])) if signs else 0.5
    if pos_frac >= 0.85:
        polarity = "positive"
    elif pos_frac <= 0.15:
        polarity = "negative"
    else:
        polarity = "both"

    # Estimate sweep-to-sweep latency jump & jitter
    if len(latencies_ms) >= 2:
        diffs = np.abs(np.diff(np.asarray(latencies_ms, dtype=np.float64)))
        p90_jump = float(np.percentile(diffs, 90))
        win_ms = float(np.clip(round(max(2.0, p90_jump * 2.2), 2), 1.5, 15.0))
        jitter_ms = float(np.clip(round(max(1.0, float(np.std(diffs)) * 2.5), 2), 0.5, 10.0))
        total_span = float(max(latencies_ms) - min(latencies_ms))
        adaptive = bool(total_span > 2.5)
    else:
        win_ms = 4.0
        jitter_ms = 2.0
        adaptive = True

    steps: List[AlgorithmStepConfig] = [
        AlgorithmStepConfig(
            "zscore_detect",
            params={
                "z_thresh": z_thresh,
                "polarity": polarity,
                "use_mad": True,
                "min_distance_ms": 0.5,
                "blank_ms": 10.0,
            },
        )
    ]

    if match_latency and latencies_ms:
        lo_ms = max(0.0, round(min(latencies_ms) - win_ms, 1))
        hi_ms = round(max(latencies_ms) + win_ms, 1)
        steps.append(
            AlgorithmStepConfig(
                "latency_window",
                params={"min_latency_ms": lo_ms, "max_latency_ms": hi_ms},
            )
        )

    if match_waveform:
        steps.append(
            AlgorithmStepConfig(
                "template_match",
                params={
                    "template_source": "auto",
                    "corr_threshold": 0.35,
                    "template_width_ms": 2.0,
                },
            )
        )

    if match_drift:
        steps.append(
            AlgorithmStepConfig(
                "latency_continuity",
                params={
                    "window_ms": win_ms,
                    "max_skips": 2,
                    "adaptive_drift": adaptive,
                    "min_hits": max(3, min(5, len(latencies_ms) // 3 or 3)),
                    "max_jitter_ms": jitter_ms,
                },
            )
        )

    clean_name = str(unit_name or "unit").strip()
    return DetectionAlgorithm(
        id=f"similar_{clean_name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:6]}",
        name=f"Similar to {clean_name}",
        description=(
            f"Auto-configured from {clean_name} "
            f"(median SNR {median_snr:.1f}, {polarity}, win ±{win_ms:.1f} ms)."
        ),
        steps=steps,
        builtin=False,
    )


def validate_algorithm_on_unit(
    algorithm: DetectionAlgorithm,
    erp_2d: Any,
    fs_hz: float,
    ground_truth: Mapping[int, int],
    *,
    mode: str = "tracking",
    tolerance_ms: float = 1.0,
    template_waveform: Optional[np.ndarray] = None,
    waveform_units: Any = None,
) -> Dict[str, Any]:
    """Validate a :class:`DetectionAlgorithm` against an annotated unit's ground truth.

    ``mode`` is ``"tracking"`` (seeded from the unit's first spike) or
    ``"proposal"`` (unseeded candidate search).
    """
    arr = np.asarray(getattr(erp_2d, "magnitude", erp_2d), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    sr = max(1.0, float(fs_hz or 10000.0))
    tol_samples = max(1, int(round(float(tolerance_ms) * sr / 1000.0)))

    gt: Dict[int, int] = {
        int(k): int(v) for k, v in (ground_truth or {}).items() if v is not None
    }
    if not gt or arr.ndim != 2 or arr.shape[0] == 0:
        return {
            "mode": mode,
            "n_gt": len(gt),
            "n_detected": 0,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": len(gt),
            "recall": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "median_error_ms": 0.0,
            "n_proposals": 0,
        }

    detected: Dict[int, int] = {}
    n_proposals = 0

    if str(mode).lower() == "proposal":
        from ..candidate_detection import CandidateScanConfig, detect_candidates

        cfg = CandidateScanConfig(
            proposal_assignments=[
                ProposalAssignment(algorithm_id=algorithm.id, channel_scope="all")
            ],
            show_existing_overlaps=True,
        )
        props = detect_candidates(
            {"CH": arr},
            sr,
            0,
            arr.shape[0] - 1,
            config=cfg,
            waveform_units=waveform_units,
            algorithm_library={algorithm.id: algorithm},
        )
        n_proposals = len(props)
        # Pick the proposal with the highest true-positive count against gt
        best_tp = -1
        for p in props:
            tp_p = sum(
                1
                for s, idx in p.samples_by_sweep.items()
                if s in gt and abs(int(idx) - gt[s]) <= tol_samples
            )
            if tp_p > best_tp:
                best_tp = tp_p
                detected = dict(p.samples_by_sweep)
    else:
        from ..unit_tracking import AdaptiveTrackerState

        settings = algorithm_tracking_settings(algorithm)
        max_skip = max(0, int(settings.get("max_skip", 2)))
        adaptive = bool(settings.get("adaptive_window", True))
        base_win_ms = float(settings.get("window_ms", 4.0) or 4.0)
        base_half_win = max(1, int(round((base_win_ms / 1000.0) * sr / 2.0)))

        first_stim = min(gt.keys())
        prev_sample = gt[first_stim]
        detected[first_stim] = prev_sample
        adapt_state = AdaptiveTrackerState(base_half_win, enabled=adaptive)
        misses = 0
        for stim in range(first_stim + 1, arr.shape[0]):
            expected, radius = adapt_state.predict(prev_sample, misses, arr.shape[1])
            overrides = None
            if adaptive and radius != base_half_win:
                overrides = {"window_ms": (2.0 * float(radius) / sr) * 1000.0}
            hit = detect_sweep_with_algorithm(
                algorithm,
                arr[stim],
                sr,
                expected_idx=expected,
                template_waveform=template_waveform,
                param_overrides=overrides,
                waveform_units=waveform_units,
            )
            if hit is not None:
                detected[stim] = int(hit)
                adapt_state.update(prev_sample, int(hit), sweeps_elapsed=misses + 1)
                prev_sample = int(hit)
                misses = 0
            else:
                adapt_state.on_miss()
                misses += 1
                if misses > max_skip:
                    break

    tp = 0
    fp = 0
    errors_ms: List[float] = []
    for stim, pred_idx in detected.items():
        if stim in gt and abs(int(pred_idx) - gt[stim]) <= tol_samples:
            tp += 1
            errors_ms.append(abs(int(pred_idx) - gt[stim]) / sr * 1000.0)
        else:
            fp += 1
    fn = max(0, len(gt) - tp)
    recall = tp / float(len(gt)) if gt else 0.0
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    med_err = float(np.median(errors_ms)) if errors_ms else 0.0
    return {
        "mode": str(mode).lower(),
        "n_gt": len(gt),
        "n_detected": len(detected),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
        "median_error_ms": med_err,
        "n_proposals": n_proposals,
    }


