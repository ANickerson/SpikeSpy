"""SpikeSpy: stimulus-locked microneurography analysis library & desktop GUI.

Importing ``spikespy`` is lightweight and Qt-free. Headless library functions
and classes (``load``, ``Recording``, ``detect_candidates``, ``track_spikes``,
``analyze_unit_curation``, ``fit_ads_model``, ``default_algorithm_library``,
etc.) are available directly on the top-level package as well as via
``spikespy.api``.

GUI entry points (``spikespy.spikespy()``, ``export_csv``, ``register_plugin``,
and legacy Matplotlib view aliases) are loaded lazily on first access so
headless scripts never pay the cost of importing PySide6, Matplotlib, or
PyQtGraph.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from typing import Any

from .dsp.detectors import (
    DetectorParamSpec,
    SpikeDetectorPlugin,
    SpikeDetectorRegistry,
    register_spike_detector,
)

# Legacy Matplotlib modules moved to spikespy.legacy_mpl — resolved lazily so
# `import spikespy` never pulls in PySide6/Matplotlib unless actually used.
_LEGACY_MODULE_NAMES = (
    "MultiTraceView",
    "SingleTraceView",
    "MultiTraceFixedView",
    "UnitView",
    "UnitFootprintView",
    "EventView",
    "QMatplotlib",
    "CachedAxesImage",
)
_LEGACY_ALIAS_MAP = {
    f"{__name__}.{name}": f"{__name__}.legacy_mpl.{name}"
    for name in _LEGACY_MODULE_NAMES
}

_GUI_EXPORTS = {
    "spikespy": (".SpikeSpy", "run"),
    "export_csv": (".SpikeSpy", "export_csv"),
    "register_plugin": (".SpikeSpy", "register_plugin"),
}

_API_EXPORTS = (
    # High-level recording API
    "Recording",
    "UnitData",
    "load",
    "list_algorithms",
    "get_algorithm",
    "track_spikes",
    # Composable detection pipelines
    "PipelineStep",
    "PipelineStepRegistry",
    "AlgorithmStepConfig",
    "DetectionAlgorithm",
    "ProposalAssignment",
    "default_algorithms",
    "default_algorithm_library",
    "detect_sweep_with_algorithm",
    "build_algorithm_from_unit",
    "validate_algorithm_on_unit",
    "export_algorithms_to_file",
    "import_algorithms_from_file",
    # Candidate / proposal detection
    "CandidateScanConfig",
    "ProposalDetectorItem",
    "CandidateEvidence",
    "CandidateProposal",
    "detect_candidates",
    "generate_template_shape",
    # Unit tracking
    "AdaptiveTrackerState",
    "detect_sample",
    "track_range",
    "trace_bidirectional",
    # Unit curation
    "CurationItem",
    "UnitCurationReport",
    "analyze_unit_curation",
    # ADS modeling & fibre discovery
    "ADSParams",
    "ADSFitResult",
    "ActivationInferenceResult",
    "FibreClassPrototype",
    "MissingSpikeCandidate",
    "RecoveryTailResult",
    "DiscoveredFibre",
    "simulate_ads",
    "fit_ads_model",
    "infer_activation",
    "default_fibre_library",
    "build_class_library",
    "save_class_library",
    "load_class_library",
    "classify_unit",
    "predict_missing_spikes",
    "detect_post_fast_recovery",
    "fit_recovery_tail",
    "detect_prototype_spikes",
    "discover_fibres_from_spikes",
)
_API_EXPORT_SET = frozenset(_API_EXPORTS)


class _LegacyAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str, short_name: str) -> None:
        self._target_name = target_name
        self._short_name = short_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        mod = importlib.import_module(self._target_name)
        pkg = sys.modules.get(__name__)
        if pkg is not None:
            setattr(pkg, self._short_name, mod)
        return mod

    def exec_module(self, module: Any) -> None:
        # Target module was already executed by importlib.import_module.
        return None


class _LegacyMplAliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None):
        target_name = _LEGACY_ALIAS_MAP.get(fullname)
        if target_name is None:
            return None
        short_name = fullname.rsplit(".", 1)[-1]
        return importlib.machinery.ModuleSpec(
            fullname, _LegacyAliasLoader(target_name, short_name)
        )


if not any(isinstance(f, _LegacyMplAliasFinder) for f in sys.meta_path):
    sys.meta_path.append(_LegacyMplAliasFinder())


def __getattr__(name: str) -> Any:
    if name in _GUI_EXPORTS:
        rel_mod, attr = _GUI_EXPORTS[name]
        mod = importlib.import_module(rel_mod, package=__name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val

    if name in _LEGACY_MODULE_NAMES:
        mod = importlib.import_module(f".legacy_mpl.{name}", package=__name__)
        sys.modules[f"{__name__}.{name}"] = mod
        globals()[name] = mod
        return mod

    if name in _API_EXPORT_SET:
        api_mod = importlib.import_module(".api", package=__name__)
        val = getattr(api_mod, name)
        globals()[name] = val
        return val

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "spikespy",
    "export_csv",
    "register_plugin",
    "DetectorParamSpec",
    "SpikeDetectorPlugin",
    "SpikeDetectorRegistry",
    "register_spike_detector",
    *_LEGACY_MODULE_NAMES,
    *_API_EXPORTS,
]
