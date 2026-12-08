"""Headless, Qt-free Python library API for SpikeSpy.

This module provides a clean, batteries-included interface for using all of
SpikeSpy's signal-processing, spike-detection, candidate-proposal, unit-tracking,
unit-curation, and Activity-Dependent Slowing (ADS) algorithms from Python
scripts and notebooks without importing PySide6, Matplotlib, or PyQtGraph.

Quick start
-----------
From a saved recording (``.h5`` NIX, ``.nwb``, Open Ephys, MATLAB, APTrack)::

    import spikespy

    rec = spikespy.load("recording.h5")
    proposals = rec.detect_candidates()
    unit = rec.add_proposal(proposals[0], name="unit_0")
    new_spikes = rec.track_unit(unit, algorithm="balanced_zscore_template", update=True)
    report = rec.curate_unit(unit)
    ads_fit = rec.fit_ads(unit)
    fibre_probs = rec.classify_unit(unit)

Or directly from NumPy arrays::

    import spikespy

    rec = spikespy.Recording.from_arrays({"CH0": erp_2d}, sampling_rate_hz=20000.0)
    proposals = rec.detect_candidates()
    tracked = spikespy.track_spikes(
        erp_2d, 20000.0, existing={0: 200}, algorithm="balanced_zscore_template"
    )
    report = spikespy.analyze_unit_curation(erp_2d, tracked, 20000.0)
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import quantities as pq

from .ads_model import (
    ADSFitResult,
    ADSParams,
    ActivationInferenceResult,
    DiscoveredFibre,
    FibreClassPrototype,
    MissingSpikeCandidate,
    RecoveryTailResult,
    build_class_library,
    build_unit_template,
    classify_unit,
    default_fibre_library,
    detect_post_fast_recovery,
    detect_prototype_spikes,
    disambiguate_candidate_trace,
    discover_fibres_from_spikes,
    extract_unit_latencies,
    fit_ads_model,
    fit_recovery_tail,
    infer_activation,
    load_class_library,
    predict_missing_spikes,
    save_class_library,
    simulate_ads,
)
from .candidate_detection import (
    CandidateEvidence,
    CandidateProposal,
    CandidateScanConfig,
    ProposalDetectorItem,
    TEMPLATE_SHAPES,
    detect_candidates,
    generate_template_shape,
)
from .dsp.detectors import (
    BasicWindowThresholdDetector,
    CandidatePeaks,
    DetectorParamSpec,
    MultiChannelTemplateDetector,
    SpikeDetectorPlugin,
    SpikeDetectorRegistry,
    WaveletDenoiseDetector,
    ZScoreThresholdDetector,
    register_spike_detector,
    select_spikes_in_polygon,
)
from .dsp.erp_store import (
    BoundedERPCache,
    DiskRowStore,
    LiveERPBuffer,
    MultiAnalogSignal,
    create_erp,
    create_erp_signals,
    create_neo_multianalogsignal,
)
from .dsp.filters import (
    OnlineBandpassFilter,
    OnlineTTLDetector,
    TriggerEvent,
    calculate_wavelet_denoise_thresholds,
    wavelet_denoise,
    wavelet_denoise_prespecified,
)
from .dsp.latencies import (
    compute_isi_and_firing_rate,
    compute_latency_histogram,
)
from .dsp.pipeline import (
    ADSDriftStep,
    AlgorithmStepConfig,
    DetectionAlgorithm,
    LatencyContinuityStep,
    LatencyWindowStep,
    PeakThresholdDetectStep,
    PipelineStep,
    PipelineStepRegistry,
    ProposalAssignment,
    SNRGateStep,
    TemplateDetectStep,
    TemplateMatchStep,
    WaveletDetectStep,
    ZScoreDetectStep,
    algorithm_tracking_settings,
    build_algorithm_from_unit,
    default_algorithm_library,
    default_algorithms,
    deserialize_algorithm_library,
    detect_sweep_with_algorithm,
    export_algorithms_to_file,
    import_algorithms_from_file,
    serialize_algorithm_library,
    validate_algorithm_on_unit,
)
from .dsp.templates import (
    MultiChannelTemplateMatcher,
    compute_multi_channel_sweep_conv,
    compute_single_channel_template_conv,
    correlate_template_aligned,
    extract_conv_peaks,
)
from .unit_curation import (
    CurationItem,
    UnitCurationReport,
    analyze_unit_curation,
)
from .unit_tracking import (
    AdaptiveTrackerState,
    detect_sample,
    nearest_previous_sample,
    sample_map_from_sg,
    trace_bidirectional,
    track_range,
    tracking_params,
)


# ---------------------------------------------------------------------------
# Algorithm lookup & array-level convenience wrappers
# ---------------------------------------------------------------------------


def list_algorithms() -> List[str]:
    """Return the list of built-in composable detection algorithm IDs."""
    return list(default_algorithm_library().keys())


def get_algorithm(
    algorithm: Union[str, DetectionAlgorithm],
    *,
    library: Optional[Mapping[str, DetectionAlgorithm]] = None,
) -> DetectionAlgorithm:
    """Resolve an algorithm ID, display name, or :class:`DetectionAlgorithm`.

    Returns a fresh copy so callers can tweak step parameters safely without
    mutating shared defaults.
    """
    if isinstance(algorithm, DetectionAlgorithm):
        return copy.deepcopy(algorithm)
    if not isinstance(algorithm, str):
        raise TypeError(
            f"Expected algorithm ID/name or DetectionAlgorithm, got {type(algorithm).__name__}"
        )

    lib = dict(default_algorithm_library())
    if library:
        lib.update(library)

    key = algorithm.strip()
    if key in lib:
        return copy.deepcopy(lib[key])

    key_lower = key.lower()
    for algo in lib.values():
        if algo.id.lower() == key_lower or algo.name.lower() == key_lower:
            return copy.deepcopy(algo)

    available = ", ".join(sorted(lib.keys()))
    raise KeyError(f"Unknown algorithm {algorithm!r}. Available: {available}")


def track_spikes(
    erp_2d: Any,
    sampling_rate_hz: float,
    existing: Mapping[int, int],
    *,
    algorithm: Union[str, DetectionAlgorithm] = "balanced_zscore_template",
    start_stim: int = 0,
    end_stim: Optional[int] = None,
    only_missing: bool = True,
    seed_stim: Optional[int] = None,
    seed_sample: Optional[int] = None,
    params: Optional[Dict[str, Any]] = None,
    template_matcher: Any = None,
    multi_channel_getter: Any = None,
    waveform_units: Any = None,
    library: Optional[Mapping[str, DetectionAlgorithm]] = None,
) -> Dict[int, int]:
    """Track spikes across sweeps using a composable :class:`DetectionAlgorithm`.

    This is an array-first wrapper around :func:`track_range` that does not
    require a GUI ``tracked_neuron_unit`` object.

    Parameters
    ----------
    erp_2d:
        2D array of shape ``(n_sweeps, n_samples)``.
    sampling_rate_hz:
        Sampling rate in Hz.
    existing:
        Anchor detections mapping ``stim_idx -> sample_idx``.
    algorithm:
        Built-in algorithm ID/name (e.g. ``"balanced_zscore_template"``,
        ``"fast_peak_latency"``, ``"ads_c_fibre"``, ``"wavelet_template"``,
        ``"template_matched_filter"``) or a :class:`DetectionAlgorithm` instance.
    only_missing:
        If True (default), only fills sweeps not already in ``existing``.

    Returns
    -------
    dict[int, int]
        Newly detected ``{stim_idx: sample_idx}`` entries.
    """
    det_algo = get_algorithm(algorithm, library=library)
    return track_range(
        erp_2d,
        float(sampling_rate_hz),
        sg=None,
        start_stim=int(start_stim),
        end_stim=end_stim,
        existing={int(k): int(v) for k, v in (existing or {}).items()},
        only_missing=bool(only_missing),
        seed_stim=seed_stim,
        seed_sample=seed_sample,
        params=params,
        template_matcher=template_matcher,
        multi_channel_getter=multi_channel_getter,
        waveform_units=waveform_units,
        detection_algorithm=det_algo,
    )


# ---------------------------------------------------------------------------
# Headless data containers: UnitData & Recording
# ---------------------------------------------------------------------------


@dataclass
class UnitData:
    """Lightweight, Qt-free representation of a tracked unit."""

    name: str
    channel: str
    detections: Dict[int, int] = field(default_factory=dict)
    neighbor_channels: List[str] = field(default_factory=list)
    fibre_type: str = ""
    notes: str = ""
    algorithm: Optional[DetectionAlgorithm] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_spikes(self) -> int:
        return len(self.detections)

    @property
    def sweep_indices(self) -> List[int]:
        return sorted(int(k) for k in self.detections.keys())

    def latencies_ms(
        self,
        sampling_rate_hz: float,
        *,
        pre_offset_s: float = 0.0,
        n_sweeps: Optional[int] = None,
    ) -> np.ndarray:
        """Return a 1D latency array in ms (``np.nan`` where undetected)."""
        sr = float(sampling_rate_hz)
        if sr <= 0:
            raise ValueError("sampling_rate_hz must be positive")
        if n_sweeps is None:
            n_sweeps = (max(self.detections.keys()) + 1) if self.detections else 0
        out = np.full(int(n_sweeps), np.nan, dtype=np.float64)
        for stim_idx, sample_idx in self.detections.items():
            s = int(stim_idx)
            if 0 <= s < out.size:
                out[s] = (float(sample_idx) / sr - float(pre_offset_s)) * 1000.0
        return out

    def spike_times_s(
        self,
        stim_times_s: Sequence[float],
        sampling_rate_hz: float,
        *,
        pre_offset_s: float = 0.0,
    ) -> np.ndarray:
        """Return absolute spike timestamps in seconds for all detected sweeps."""
        stims = np.asarray(stim_times_s, dtype=np.float64)
        sr = float(sampling_rate_hz)
        times: List[float] = []
        for stim_idx in self.sweep_indices:
            if 0 <= stim_idx < stims.size:
                sample_idx = int(self.detections[stim_idx])
                lat_s = float(sample_idx) / sr - float(pre_offset_s)
                times.append(float(stims[stim_idx]) + lat_s)
        return np.asarray(times, dtype=np.float64)


# ---------------------------------------------------------------------------
# Qt-free file-loading helpers (mirroring io_manager conventions)
# ---------------------------------------------------------------------------


def _infer_file_type(path: Union[str, Path]) -> str:
    p = Path(path)
    if p.is_dir():
        if list(p.glob("*.continuous")):
            return "APTrack"
        if list(p.glob("*.mat")):
            return "matlab"
        return "openEphys"
    suffix = p.suffix.lower()
    if suffix in (".h5", ".hdf5", ".nix"):
        return "h5"
    if suffix == ".nwb":
        return "nwb"
    if suffix in (".smr", ".smrx"):
        return "spike2"
    raise ValueError(
        f"Cannot infer file type for {str(p)!r}. Pass file_type explicitly "
        "('h5', 'nwb', 'openEphys', 'matlab', 'APTrack', 'spike2')."
    )


def _expand_multichannel_segment(seg: Any) -> Any:
    import neo

    if seg is None or not hasattr(seg, "analogsignals"):
        return seg

    new_analogsignals = []
    for asig in seg.analogsignals:
        if (
            not isinstance(asig, MultiAnalogSignal)
            and getattr(asig, "ndim", 1) == 2
            and asig.shape[1] > 1
        ):
            ch_names: List[str] = []
            if (
                hasattr(asig, "array_annotations")
                and "channel_names" in asig.array_annotations
            ):
                ch_names = [str(n) for n in asig.array_annotations["channel_names"]]
            if len(ch_names) != asig.shape[1]:
                prefix = asig.name or "CH"
                ch_names = [f"{prefix}_{i}" for i in range(asig.shape[1])]
            for i in range(asig.shape[1]):
                ch_sig = neo.AnalogSignal(
                    asig[:, i],
                    units=asig.units,
                    sampling_rate=asig.sampling_rate,
                    t_start=asig.t_start,
                    name=ch_names[i],
                )
                if hasattr(asig, "annotations"):
                    ch_sig.annotations.update(asig.annotations)
                new_analogsignals.append(ch_sig)
        else:
            new_analogsignals.append(asig)
    seg.analogsignals = new_analogsignals
    return seg


def _select_primary_event(seg: Any) -> Any:
    import neo

    if seg is None or not getattr(seg, "events", None):
        return neo.Event()

    non_unit_events = [
        evt
        for evt in seg.events
        if not (getattr(evt, "name", "") or "").startswith("unit")
        and evt.annotations.get("type") != "unit"
        and getattr(evt, "name", None) != "protocol"
    ]
    for evt in non_unit_events:
        if getattr(evt, "name", "") == "env.stim" and len(evt) > 0:
            return evt
    for evt in non_unit_events:
        if len(evt) > 0:
            return evt
    return seg.events[0]


def _select_primary_channel_name(channel_names: Sequence[str]) -> str:
    if not channel_names:
        return ""
    for preferred in ("rd.0.bp", "rd.0"):
        if preferred in channel_names:
            return preferred
    return str(channel_names[0])


def _event_to_sample_map(
    evt_times_s: np.ndarray,
    stim_times_s: np.ndarray,
    sampling_rate_hz: float,
    window_s: float,
    pre_offset_s: float = 0.0,
) -> Dict[int, int]:
    """Map absolute unit event timestamps (s) to ``{stim_idx: sample_idx}``."""
    out: Dict[int, int] = {}
    if evt_times_s.size == 0 or stim_times_s.size == 0 or sampling_rate_hz <= 0:
        return out

    ev_s = np.sort(np.asarray(evt_times_s, dtype=np.float64))
    stim_s = np.asarray(stim_times_s, dtype=np.float64)
    n_samples = int(round(float(window_s) * float(sampling_rate_hz)))
    max_lat_s = float(window_s) - float(pre_offset_s)

    for stim_idx, st in enumerate(stim_s):
        pos = int(np.searchsorted(ev_s, st - float(pre_offset_s) - 1e-9))
        if pos < ev_s.size:
            dt = float(ev_s[pos] - st)
            if -float(pre_offset_s) - 1e-9 <= dt <= max_lat_s + 1e-9:
                sample = int(round((dt + float(pre_offset_s)) * float(sampling_rate_hz)))
                if 0 <= sample < max(1, n_samples):
                    out[int(stim_idx)] = sample
    return out


class Recording:
    """Headless container for a stimulus-locked recording and its tracked units.

    Wraps per-channel ERP arrays (``n_sweeps x n_samples``), optional raw
    continuous signals, stimulus timestamps, and tracked :class:`UnitData`
    instances, exposing one-line access to all SpikeSpy algorithms.
    """

    def __init__(
        self,
        erp_by_channel: Mapping[str, np.ndarray],
        sampling_rate_hz: float,
        *,
        stim_times_s: Optional[Sequence[float]] = None,
        pre_offset_s: float = 0.0,
        units: Optional[Mapping[str, UnitData]] = None,
        raw_signals: Optional[Mapping[str, np.ndarray]] = None,
        t_start_s: float = 0.0,
        primary_channel: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        algorithm_library: Optional[Mapping[str, DetectionAlgorithm]] = None,
    ) -> None:
        sr = float(sampling_rate_hz)
        if sr <= 0:
            raise ValueError("sampling_rate_hz must be positive")
        self.sampling_rate_hz: float = sr
        self.pre_offset_s: float = float(pre_offset_s)
        self.t_start_s: float = float(t_start_s)
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.algorithm_library: Dict[str, DetectionAlgorithm] = dict(
            default_algorithm_library()
        )
        if algorithm_library:
            self.algorithm_library.update(algorithm_library)

        self._erp_by_channel: Dict[str, np.ndarray] = {}
        for ch, arr in (erp_by_channel or {}).items():
            a = np.asarray(getattr(arr, "magnitude", arr), dtype=np.float64)
            if a.ndim == 1:
                a = a.reshape(1, -1)
            self._erp_by_channel[str(ch)] = a

        if not self._erp_by_channel:
            raise ValueError("Recording requires at least one channel ERP array")

        self._raw_signals: Dict[str, np.ndarray] = {}
        if raw_signals:
            for ch, sig in raw_signals.items():
                self._raw_signals[str(ch)] = np.asarray(
                    getattr(sig, "magnitude", sig), dtype=np.float64
                ).ravel()

        if primary_channel and str(primary_channel) in self._erp_by_channel:
            self.primary_channel: str = str(primary_channel)
        else:
            self.primary_channel = _select_primary_channel_name(
                list(self._erp_by_channel.keys())
            )

        n_sweeps = self.n_sweeps
        if stim_times_s is not None:
            self.stim_times_s: np.ndarray = np.asarray(stim_times_s, dtype=np.float64)
        else:
            # Default synthetic 0.25 Hz stimulus spacing if not provided
            self.stim_times_s = np.arange(n_sweeps, dtype=np.float64) * 4.0

        self.units: Dict[str, UnitData] = {}
        if units:
            for name, u in units.items():
                self.units[str(name)] = u

    # -- Constructors -------------------------------------------------------

    @classmethod
    def from_arrays(
        cls,
        erp_by_channel: Union[np.ndarray, Mapping[str, np.ndarray]],
        sampling_rate_hz: float,
        *,
        stim_times_s: Optional[Sequence[float]] = None,
        pre_offset_s: float = 0.0,
        units: Optional[Mapping[str, UnitData]] = None,
        raw_signals: Optional[Mapping[str, np.ndarray]] = None,
        t_start_s: float = 0.0,
        primary_channel: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "Recording":
        """Create a :class:`Recording` from NumPy arrays.

        ``erp_by_channel`` may be either a ``{channel_name: array_2d}`` dict or
        a single 2D array (stored under channel ``"CH0"``).
        """
        if not isinstance(erp_by_channel, Mapping):
            erp_map: Dict[str, np.ndarray] = {"CH0": np.asarray(erp_by_channel)}
        else:
            erp_map = dict(erp_by_channel)
        return cls(
            erp_map,
            sampling_rate_hz,
            stim_times_s=stim_times_s,
            pre_offset_s=pre_offset_s,
            units=units,
            raw_signals=raw_signals,
            t_start_s=t_start_s,
            primary_channel=primary_channel,
            metadata=metadata,
        )

    @classmethod
    def from_segment(
        cls,
        segment: Any,
        *,
        window_ms: float = 500.0,
        pre_offset_ms: float = 0.0,
        channels: Optional[Sequence[str]] = None,
        stim_event: Optional[Any] = None,
    ) -> "Recording":
        """Build a :class:`Recording` from a ``neo.Segment`` without Qt."""
        seg = _expand_multichannel_segment(segment)
        evt = stim_event if stim_event is not None else _select_primary_event(seg)

        stim_times_s = (
            np.asarray(evt.times.rescale(pq.s).magnitude, dtype=np.float64)
            if evt is not None and len(evt) > 0
            else np.array([], dtype=np.float64)
        )

        wanted = set(str(c) for c in channels) if channels else None
        erp_by_channel: Dict[str, np.ndarray] = {}
        raw_signals: Dict[str, np.ndarray] = {}
        fs_hz: Optional[float] = None
        t_start_s = 0.0

        pre_s = float(pre_offset_ms) / 1000.0
        win_s = float(window_ms) / 1000.0

        for idx, asig in enumerate(getattr(seg, "analogsignals", []) or []):
            ch_name = str(getattr(asig, "name", "") or f"CH{idx}")
            if wanted is not None and ch_name not in wanted:
                continue

            sig_sr = float(
                asig.sampling_rate.rescale(pq.Hz).magnitude
                if hasattr(asig.sampling_rate, "rescale")
                else asig.sampling_rate
            )
            if fs_hz is None and sig_sr > 0:
                fs_hz = sig_sr

            if isinstance(asig, MultiAnalogSignal):
                arr = np.asarray(asig.magnitude, dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                erp_by_channel[ch_name] = arr
            else:
                raw_arr = np.asarray(asig.magnitude, dtype=np.float64).ravel()
                raw_signals[ch_name] = raw_arr
                if hasattr(asig, "t_start"):
                    t_start_s = float(asig.t_start.rescale(pq.s).magnitude)
                if evt is not None and len(evt) > 0:
                    erp_sig = create_erp_signals(
                        asig,
                        evt,
                        offset=-float(pre_offset_ms) * pq.ms,
                        length=float(window_ms) * pq.ms,
                    )
                    erp_by_channel[ch_name] = np.asarray(
                        erp_sig.magnitude, dtype=np.float64
                    )
                else:
                    erp_by_channel[ch_name] = raw_arr.reshape(1, -1)

        if fs_hz is None or fs_hz <= 0:
            raise ValueError("Could not determine a positive sampling rate from segment")

        primary_ch = _select_primary_channel_name(list(erp_by_channel.keys()))

        # Extract tracked units from segment events
        units: Dict[str, UnitData] = {}
        actual_win_s = (
            erp_by_channel[primary_ch].shape[1] / fs_hz
            if primary_ch in erp_by_channel and erp_by_channel[primary_ch].ndim == 2
            else win_s
        )
        for ev in getattr(seg, "events", []) or []:
            ev_name = str(getattr(ev, "name", "") or "")
            if not ev_name.startswith("unit") and ev.annotations.get("type") != "unit":
                continue
            ev_s = (
                np.asarray(ev.times.rescale(pq.s).magnitude, dtype=np.float64)
                if len(ev) > 0
                else np.array([], dtype=np.float64)
            )
            detections = _event_to_sample_map(
                ev_s, stim_times_s, fs_hz, actual_win_s, pre_offset_s=pre_s
            )
            ch = str(ev.annotations.get("channel", "") or primary_ch)
            if ch not in erp_by_channel:
                ch = primary_ch
            units[ev_name] = UnitData(
                name=ev_name,
                channel=ch,
                detections=detections,
                neighbor_channels=list(ev.annotations.get("neighbor_channels", [])),
                fibre_type=str(ev.annotations.get("fibre_type", "")),
                notes=str(ev.annotations.get("notes", "")),
            )

        meta = dict(getattr(seg, "annotations", {}) or {})
        if getattr(seg, "file_origin", None):
            meta["file_origin"] = str(seg.file_origin)

        return cls(
            erp_by_channel,
            fs_hz,
            stim_times_s=stim_times_s,
            pre_offset_s=pre_s,
            units=units,
            raw_signals=raw_signals,
            t_start_s=t_start_s,
            primary_channel=primary_ch,
            metadata=meta,
        )

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        file_type: Optional[str] = None,
        *,
        window_ms: float = 500.0,
        pre_offset_ms: float = 0.0,
        channels: Optional[Sequence[str]] = None,
        aptrack_config: Optional[Dict[str, Any]] = None,
    ) -> "Recording":
        """Load a recording from disk without importing Qt.

        Supports NIX ``.h5``, ``.nwb``, Open Ephys binary folders, MATLAB
        folders, APTrack folders, and Spike2 files.
        """
        import neo
        from neo.core.objectlist import ObjectList

        p = Path(path)
        ftype = file_type or _infer_file_type(p)

        if ftype == "h5":
            from neo.io import NixIO

            with NixIO(str(p), mode="ro") as reader:
                data = reader.read_block(0).segments
        elif ftype == "nwb":
            data = neo.NWBIO(str(p)).read_block(block_index=0).segments[0]
        elif ftype == "openEphys":
            data = neo.OpenEphysBinaryIO(str(p)).read_block(0).segments[0]
        elif ftype == "matlab":
            from scipy.io import loadmat

            seg = neo.Segment()
            for m in sorted(p.glob("*.mat")):
                mf = loadmat(m)
                asig = neo.AnalogSignal(
                    mf["data"].T,
                    pq.V,
                    sampling_rate=mf["samplerate"][0, 0] * pq.Hz,
                    name=m.stem,
                )
                seg.analogsignals.append(asig)
            data = seg
        elif ftype == "APTrack":
            from .APTrack_experiment_import import (
                process_folder as open_aptrack,
            )

            cfg = dict(aptrack_config or {})
            rec_num = int(cfg.pop("record", 1))
            data = open_aptrack(str(p), rec_num, cfg, [])
        elif ftype == "spike2":
            data = neo.Spike2IO(str(p)).read_block(0).segments[0]
        else:
            raise ValueError(f"Unknown file_type: {ftype!r}")

        # Merge pre-saved ERP segments in NIX files (matches io_manager.load_file)
        if isinstance(data, (list, ObjectList)):
            final_seg = next(
                (
                    x
                    for x in data
                    if not getattr(x, "name", "").startswith("ERP")
                    and x.annotations.get("class_", "") != "multianalogsignal"
                ),
                None,
            )
            if final_seg is None and len(data) > 0:
                final_seg = data[-1]
            for seg in data:
                if seg is not final_seg and (
                    getattr(seg, "name", "").startswith("ERP")
                    or seg.annotations.get("class_", "") == "multianalogsignal"
                ):
                    erp = MultiAnalogSignal(seg.analogsignals)
                    ch_name = seg.annotations.get(
                        "channel",
                        seg.name.replace("ERP_", "")
                        if seg.name.startswith("ERP_")
                        else (
                            seg.analogsignals[0].name if seg.analogsignals else "CH0"
                        ),
                    )
                    erp.name = ch_name
                    final_seg.analogsignals.append(erp)
            data = final_seg

        data.file_origin = str(p)
        return cls.from_segment(
            data,
            window_ms=window_ms,
            pre_offset_ms=pre_offset_ms,
            channels=channels,
        )

    # -- Properties & data access -------------------------------------------

    @property
    def channels(self) -> List[str]:
        return list(self._erp_by_channel.keys())

    @property
    def n_sweeps(self) -> int:
        return int(self._erp_by_channel[self.primary_channel].shape[0])

    @property
    def n_samples(self) -> int:
        return int(self._erp_by_channel[self.primary_channel].shape[1])

    def erp(self, channel: Optional[str] = None) -> np.ndarray:
        """Return the ``(n_sweeps, n_samples)`` ERP array for ``channel``."""
        ch = str(channel) if channel is not None else self.primary_channel
        if ch not in self._erp_by_channel:
            raise KeyError(f"Channel {ch!r} not found. Available: {self.channels}")
        return self._erp_by_channel[ch]

    def raw_signal(self, channel: Optional[str] = None) -> Optional[np.ndarray]:
        """Return the continuous 1D signal for ``channel`` if available."""
        ch = str(channel) if channel is not None else self.primary_channel
        return self._raw_signals.get(ch)

    def get_unit(self, unit: Union[str, UnitData]) -> UnitData:
        if isinstance(unit, UnitData):
            return unit
        if str(unit) not in self.units:
            raise KeyError(
                f"Unit {unit!r} not found. Available: {list(self.units.keys())}"
            )
        return self.units[str(unit)]

    def add_unit(
        self,
        name: str,
        detections: Mapping[int, int],
        *,
        channel: Optional[str] = None,
        neighbor_channels: Optional[Sequence[str]] = None,
        fibre_type: str = "",
        notes: str = "",
        algorithm: Optional[Union[str, DetectionAlgorithm]] = None,
    ) -> UnitData:
        """Register a tracked unit on this recording."""
        ch = str(channel) if channel is not None else self.primary_channel
        algo_obj = (
            get_algorithm(algorithm, library=self.algorithm_library)
            if algorithm is not None
            else None
        )
        u = UnitData(
            name=str(name),
            channel=ch,
            detections={int(k): int(v) for k, v in (detections or {}).items()},
            neighbor_channels=list(neighbor_channels or []),
            fibre_type=str(fibre_type or ""),
            notes=str(notes or ""),
            algorithm=algo_obj,
        )
        self.units[u.name] = u
        return u

    def add_proposal(
        self,
        proposal: CandidateProposal,
        *,
        name: Optional[str] = None,
    ) -> UnitData:
        """Convert a :class:`CandidateProposal` into a registered :class:`UnitData`."""
        unit_name = name or f"unit_{len(self.units)}"
        algo = None
        if proposal.algorithm_id and proposal.algorithm_id in self.algorithm_library:
            algo = copy.deepcopy(self.algorithm_library[proposal.algorithm_id])
        return self.add_unit(
            unit_name,
            proposal.samples_by_sweep,
            channel=proposal.channel or self.primary_channel,
            neighbor_channels=list(proposal.neighbor_channels or []),
            fibre_type=str(proposal.fibre_type or ""),
            algorithm=algo,
        )

    # -- High-level algorithm methods ---------------------------------------

    def detect_candidates(
        self,
        *,
        channels: Optional[Sequence[str]] = None,
        algorithms: Optional[Sequence[Union[str, DetectionAlgorithm]]] = None,
        config: Optional[CandidateScanConfig] = None,
        start_stim: int = 0,
        end_stim: Optional[int] = None,
        exclude_existing: bool = True,
        **kwargs: Any,
    ) -> List[CandidateProposal]:
        """Run automatic candidate-unit detection across channels."""
        target_channels = (
            [str(c) for c in channels] if channels is not None else self.channels
        )
        erp_sub = {ch: self.erp(ch) for ch in target_channels}

        lib = dict(self.algorithm_library)
        cfg = copy.deepcopy(config) if config is not None else CandidateScanConfig()

        if algorithms is not None:
            assignments: List[ProposalAssignment] = []
            for item in algorithms:
                algo = get_algorithm(item, library=lib)
                lib[algo.id] = algo
                assignments.append(
                    ProposalAssignment(
                        algorithm_id=algo.id,
                        channel_scope="all" if channels is None else "channels",
                        channels=list(target_channels),
                        enabled=True,
                    )
                )
            cfg.proposal_assignments = assignments

        existing_units: Optional[Dict[str, List[Dict[int, int]]]] = None
        if exclude_existing and self.units:
            existing_units = {}
            for u in self.units.values():
                existing_units.setdefault(u.channel, []).append(dict(u.detections))

        return detect_candidates(
            erp_sub,
            sampling_rate_hz=self.sampling_rate_hz,
            scan_start_stim=int(start_stim),
            scan_end_stim=self.n_sweeps if end_stim is None else int(end_stim),
            existing_units=existing_units,
            config=cfg,
            stim_times_s=self.stim_times_s,
            algorithm_library=lib,
            active_channels=target_channels,
            **kwargs,
        )

    def track_unit(
        self,
        unit: Union[str, UnitData],
        *,
        algorithm: Optional[Union[str, DetectionAlgorithm]] = None,
        start_stim: int = 0,
        end_stim: Optional[int] = None,
        only_missing: bool = True,
        update: bool = False,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[int, int]:
        """Track / gap-fill a unit using a composable detection algorithm.

        Parameters
        ----------
        unit:
            Unit name or :class:`UnitData`.
        algorithm:
            Algorithm ID/name or :class:`DetectionAlgorithm`. Defaults to the
            unit's attached algorithm or ``"balanced_zscore_template"``.
        update:
            If True, merges the newly detected spikes into ``unit.detections``.

        Returns
        -------
        dict[int, int]
            Newly detected ``{stim_idx: sample_idx}`` entries.
        """
        u = self.get_unit(unit)
        algo_spec = (
            algorithm
            if algorithm is not None
            else (u.algorithm or "balanced_zscore_template")
        )
        new_spikes = track_spikes(
            self.erp(u.channel),
            self.sampling_rate_hz,
            u.detections,
            algorithm=algo_spec,
            start_stim=start_stim,
            end_stim=end_stim,
            only_missing=only_missing,
            params=params,
            library=self.algorithm_library,
            **kwargs,
        )
        if update and new_spikes:
            u.detections.update(new_spikes)
        return new_spikes

    def curate_unit(
        self,
        unit: Union[str, UnitData],
        *,
        algorithm: Optional[Union[str, DetectionAlgorithm]] = None,
        **kwargs: Any,
    ) -> UnitCurationReport:
        """Analyze a unit for inconsistent outlier spikes and likely missed gaps."""
        u = self.get_unit(unit)
        algo_obj = None
        if algorithm is not None:
            algo_obj = get_algorithm(algorithm, library=self.algorithm_library)
        elif u.algorithm is not None:
            algo_obj = u.algorithm
        return analyze_unit_curation(
            self.erp(u.channel),
            u.detections,
            self.sampling_rate_hz,
            unit_name=u.name,
            algorithm=algo_obj,
            pre_offset_s=self.pre_offset_s,
            **kwargs,
        )

    def build_algorithm(
        self,
        unit: Union[str, UnitData],
        *,
        match_waveform: bool = True,
        match_latency: bool = False,
        match_drift: bool = True,
    ) -> DetectionAlgorithm:
        """Synthesize a tailored :class:`DetectionAlgorithm` from an annotated unit."""
        u = self.get_unit(unit)
        return build_algorithm_from_unit(
            u.name,
            self.erp(u.channel),
            self.sampling_rate_hz,
            u.detections,
            match_waveform=match_waveform,
            match_latency=match_latency,
            match_drift=match_drift,
        )

    def validate_algorithm(
        self,
        algorithm: Union[str, DetectionAlgorithm],
        unit: Union[str, UnitData],
        *,
        mode: str = "tracking",
        tolerance_ms: float = 1.0,
        template_waveform: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Validate an algorithm against an annotated unit's ground-truth spikes."""
        u = self.get_unit(unit)
        algo = get_algorithm(algorithm, library=self.algorithm_library)
        erp = self.erp(u.channel)
        if template_waveform is None and u.detections:
            tpl_step = algo.first_step("template_match")
            width_ms = (
                float(tpl_step.params.get("template_width_ms", 2.0))
                if tpl_step is not None
                else 2.0
            )
            half_w = max(2, int(round((width_ms / 1000.0) * self.sampling_rate_hz / 2.0)))
            snippets = []
            n_sweeps, n_samples = erp.shape
            for s_idx, sample_idx in u.detections.items():
                if 0 <= s_idx < n_sweeps and half_w <= sample_idx < n_samples - half_w:
                    snippets.append(erp[s_idx, sample_idx - half_w : sample_idx + half_w + 1])
            if snippets:
                template_waveform = np.mean(np.asarray(snippets, dtype=np.float64), axis=0)
        return validate_algorithm_on_unit(
            algo,
            erp,
            self.sampling_rate_hz,
            u.detections,
            mode=mode,
            tolerance_ms=tolerance_ms,
            template_waveform=template_waveform,
            **kwargs,
        )

    def fit_ads(
        self,
        unit: Union[str, UnitData],
        **kwargs: Any,
    ) -> ADSFitResult:
        """Fit the 2-exponential Activity-Dependent Slowing model to a unit."""
        u = self.get_unit(unit)
        lats = u.latencies_ms(
            self.sampling_rate_hz,
            pre_offset_s=self.pre_offset_s,
            n_sweeps=self.n_sweeps,
        )
        return fit_ads_model(self.stim_times_s, lats, **kwargs)

    def classify_unit(
        self,
        unit: Union[str, UnitData],
        *,
        library: Optional[Sequence[FibreClassPrototype]] = None,
        **kwargs: Any,
    ) -> List[Tuple[str, float, float]]:
        """Classify a unit's fibre type against a prototype library."""
        u = self.get_unit(unit)
        lats = u.latencies_ms(
            self.sampling_rate_hz,
            pre_offset_s=self.pre_offset_s,
            n_sweeps=self.n_sweeps,
        )
        lib = default_fibre_library() if library is None else library
        return classify_unit(self.stim_times_s, lats, lib, **kwargs)

    def infer_activation(
        self,
        unit: Union[str, UnitData],
        *,
        params: Optional[ADSParams] = None,
        **kwargs: Any,
    ) -> ActivationInferenceResult:
        """Invert the ADS model to infer extra (unobserved) spikes between stimuli."""
        u = self.get_unit(unit)
        lats = u.latencies_ms(
            self.sampling_rate_hz,
            pre_offset_s=self.pre_offset_s,
            n_sweeps=self.n_sweeps,
        )
        ads_params = params if params is not None else self.fit_ads(u).params
        return infer_activation(self.stim_times_s, lats, ads_params, **kwargs)

    def predict_missing_spikes(
        self,
        unit: Union[str, UnitData],
        *,
        params: Optional[ADSParams] = None,
        **kwargs: Any,
    ) -> List[MissingSpikeCandidate]:
        """Predict missing spikes using ADS latency predictions + waveform matching."""
        u = self.get_unit(unit)
        sig = self.raw_signal(u.channel)
        if sig is None:
            raise ValueError(
                f"Channel {u.channel!r} has no continuous raw signal attached. "
                "Load from a recording file or pass raw_signals=... to Recording.from_arrays()."
            )
        lats = u.latencies_ms(
            self.sampling_rate_hz,
            pre_offset_s=self.pre_offset_s,
            n_sweeps=self.n_sweeps,
        )
        ads_params = params if params is not None else self.fit_ads(u).params
        return predict_missing_spikes(
            sig,
            self.sampling_rate_hz,
            self.t_start_s,
            self.stim_times_s,
            lats,
            ads_params,
            **kwargs,
        )

    def fit_recovery_tail(
        self,
        unit: Union[str, UnitData],
        **kwargs: Any,
    ) -> Optional[RecoveryTailResult]:
        """Fit a 2-exponential recovery curve to the post-fast-train tail."""
        u = self.get_unit(unit)
        lats = u.latencies_ms(
            self.sampling_rate_hz,
            pre_offset_s=self.pre_offset_s,
            n_sweeps=self.n_sweeps,
        )
        return fit_recovery_tail(self.stim_times_s, lats, **kwargs)

    def discover_fibres(
        self,
        *,
        channel: Optional[str] = None,
        library: Optional[Sequence[FibreClassPrototype]] = None,
        threshold_std: float = 4.0,
        min_latency_ms: float = 10.0,
        max_latency_ms: float = 450.0,
        **kwargs: Any,
    ) -> List[DiscoveredFibre]:
        """Discover probable fibres via ADS-warped Hough transform.

        Uses the continuous raw signal if available; otherwise extracts
        prototype peaks directly from the channel's 2D ERP matrix.
        """
        ch = str(channel) if channel is not None else self.primary_channel
        sig = self.raw_signal(ch)
        if sig is not None:
            sweeps, lats_ms, _ = detect_prototype_spikes(
                sig,
                self.sampling_rate_hz,
                self.t_start_s,
                self.stim_times_s,
                min_latency_ms=min_latency_ms,
                max_latency_ms=max_latency_ms,
                threshold_std=threshold_std,
            )
        else:
            from scipy.signal import find_peaks

            erp = self.erp(ch)
            sr = self.sampling_rate_hz
            lo = max(0, int(round((min_latency_ms / 1000.0 + self.pre_offset_s) * sr)))
            hi = min(
                erp.shape[1],
                int(round((max_latency_ms / 1000.0 + self.pre_offset_s) * sr)),
            )
            min_dist = max(1, int(round(0.0015 * sr)))
            sw_list: List[int] = []
            lat_list: List[float] = []
            for s_idx in range(erp.shape[0]):
                row = erp[s_idx]
                med = float(np.median(row))
                sigma = max(1.4826 * float(np.median(np.abs(row - med))), 1e-12)
                seg = np.abs(row[lo:hi] - med)
                peaks, _ = find_peaks(
                    seg, height=float(threshold_std) * sigma, distance=min_dist
                )
                for p in peaks:
                    sample = lo + int(p)
                    sw_list.append(s_idx)
                    lat_list.append((sample / sr - self.pre_offset_s) * 1000.0)
            sweeps = np.asarray(sw_list, dtype=int)
            lats_ms = np.asarray(lat_list, dtype=np.float64)

        return discover_fibres_from_spikes(
            self.stim_times_s,
            sweeps,
            lats_ms,
            library=library,
            signal=sig,
            fs_hz=self.sampling_rate_hz if sig is not None else None,
            t_start_s=self.t_start_s,
            **kwargs,
        )

    def export_units_csv(self, path: Union[str, Path]) -> Path:
        """Export all units on this recording to a SpikeSpy-compatible CSV."""
        out_path = Path(path)
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "SpikeID",
                    "Stimulus_number",
                    "Timestamp_ms",
                    "Latency_ms",
                    "Channel",
                    "Neighbor_channels",
                    "Fibre_type",
                ]
            )
            for u in self.units.values():
                neigh = ";".join(u.neighbor_channels)
                for stim_idx in u.sweep_indices:
                    sample_idx = int(u.detections[stim_idx])
                    lat_ms = (
                        float(sample_idx) / self.sampling_rate_hz - self.pre_offset_s
                    ) * 1000.0
                    stim_ms = (
                        float(self.stim_times_s[stim_idx]) * 1000.0
                        if 0 <= stim_idx < self.stim_times_s.size
                        else 0.0
                    )
                    w.writerow(
                        [
                            u.name,
                            stim_idx,
                            f"{stim_ms + lat_ms:.4f}",
                            f"{lat_ms:.4f}",
                            u.channel,
                            neigh,
                            u.fibre_type,
                        ]
                    )
        return out_path


def load(
    path: Union[str, Path],
    file_type: Optional[str] = None,
    *,
    window_ms: float = 500.0,
    pre_offset_ms: float = 0.0,
    channels: Optional[Sequence[str]] = None,
    aptrack_config: Optional[Dict[str, Any]] = None,
) -> Recording:
    """Load a recording file into a Qt-free :class:`Recording`."""
    return Recording.load(
        path,
        file_type=file_type,
        window_ms=window_ms,
        pre_offset_ms=pre_offset_ms,
        channels=channels,
        aptrack_config=aptrack_config,
    )


__all__ = [
    # High-level recording API
    "Recording",
    "UnitData",
    "load",
    "list_algorithms",
    "get_algorithm",
    "track_spikes",
    # Composable detection pipelines
    "PipelineStep",
    "ZScoreDetectStep",
    "PeakThresholdDetectStep",
    "WaveletDetectStep",
    "TemplateDetectStep",
    "TemplateMatchStep",
    "LatencyWindowStep",
    "SNRGateStep",
    "LatencyContinuityStep",
    "ADSDriftStep",
    "PipelineStepRegistry",
    "AlgorithmStepConfig",
    "DetectionAlgorithm",
    "ProposalAssignment",
    "default_algorithms",
    "default_algorithm_library",
    "detect_sweep_with_algorithm",
    "algorithm_tracking_settings",
    "serialize_algorithm_library",
    "deserialize_algorithm_library",
    "export_algorithms_to_file",
    "import_algorithms_from_file",
    "build_algorithm_from_unit",
    "validate_algorithm_on_unit",
    # Candidate / proposal detection
    "CandidateScanConfig",
    "ProposalDetectorItem",
    "CandidateEvidence",
    "CandidateProposal",
    "TEMPLATE_SHAPES",
    "generate_template_shape",
    "detect_candidates",
    # Unit tracking
    "AdaptiveTrackerState",
    "tracking_params",
    "detect_sample",
    "sample_map_from_sg",
    "nearest_previous_sample",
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
    "extract_unit_latencies",
    "simulate_ads",
    "fit_ads_model",
    "infer_activation",
    "default_fibre_library",
    "build_class_library",
    "save_class_library",
    "load_class_library",
    "classify_unit",
    "disambiguate_candidate_trace",
    "build_unit_template",
    "predict_missing_spikes",
    "detect_post_fast_recovery",
    "fit_recovery_tail",
    "detect_prototype_spikes",
    "discover_fibres_from_spikes",
    # DSP primitives
    "DetectorParamSpec",
    "CandidatePeaks",
    "SpikeDetectorPlugin",
    "BasicWindowThresholdDetector",
    "MultiChannelTemplateDetector",
    "ZScoreThresholdDetector",
    "WaveletDenoiseDetector",
    "SpikeDetectorRegistry",
    "register_spike_detector",
    "select_spikes_in_polygon",
    "TriggerEvent",
    "OnlineBandpassFilter",
    "OnlineTTLDetector",
    "wavelet_denoise",
    "calculate_wavelet_denoise_thresholds",
    "wavelet_denoise_prespecified",
    "DiskRowStore",
    "LiveERPBuffer",
    "BoundedERPCache",
    "MultiAnalogSignal",
    "create_erp",
    "create_erp_signals",
    "create_neo_multianalogsignal",
    "MultiChannelTemplateMatcher",
    "compute_single_channel_template_conv",
    "compute_multi_channel_sweep_conv",
    "correlate_template_aligned",
    "extract_conv_peaks",
    "compute_latency_histogram",
    "compute_isi_and_firing_rate",
]
