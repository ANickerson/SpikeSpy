"""Tests for SpikeSpy's headless, Qt-free Python library API."""

from __future__ import annotations

import csv
import subprocess
import sys

import numpy as np
import pytest


def _make_biphasic_spike(width_samples: int = 21, amp: float = 10.0) -> np.ndarray:
    t = np.linspace(-1.0, 1.0, width_samples)
    wf = -np.cos(1.5 * np.pi * t) * np.exp(-3.0 * t**2)
    return amp * wf / max(float(np.max(np.abs(wf))), 1e-12)


def _make_synthetic_recording_data(
    n_sweeps: int = 35,
    fs_hz: float = 10000.0,
    window_ms: float = 100.0,
    seed: int = 42,
):
    """Build a clean synthetic 2-channel ERP matrix + raw continuous trace with an ADS-drifting spike."""
    from spikespy.ads_model import ADSParams, simulate_ads

    rng = np.random.default_rng(seed)
    n_samples = int(round((window_ms / 1000.0) * fs_hz))
    # 0.25 Hz baseline -> 2 Hz fast train -> 0.25 Hz recovery
    dts = [4.0] * 10 + [0.5] * 15 + [4.0] * (n_sweeps - 25)
    stim_times_s = np.cumsum([1.0] + dts[:-1])

    true_params = ADSParams(L0_ms=40.0, w1=0.015, tau1_s=8.0, w2=0.004, tau2_s=60.0)
    true_lats_ms, _ = simulate_ads(stim_times_s, true_params)

    spike_wf = _make_biphasic_spike(width_samples=21, amp=12.0)
    half_w = len(spike_wf) // 2

    erp0 = rng.normal(0.0, 0.8, size=(n_sweeps, n_samples))
    erp1 = rng.normal(0.0, 0.8, size=(n_sweeps, n_samples))
    true_samples = {}
    for i, lat_ms in enumerate(true_lats_ms):
        s_idx = int(round((lat_ms / 1000.0) * fs_hz))
        if half_w <= s_idx < n_samples - half_w:
            erp0[i, s_idx - half_w : s_idx + half_w + 1] += spike_wf
            erp1[i, s_idx - half_w : s_idx + half_w + 1] += 0.5 * spike_wf
            true_samples[i] = s_idx

    # Also build a matching 1D continuous raw signal for raw-signal ADS tests
    total_dur_s = float(stim_times_s[-1]) + 1.0
    raw = rng.normal(0.0, 0.8, size=int(round(total_dur_s * fs_hz)))
    for i, s_idx in true_samples.items():
        abs_idx = int(round(stim_times_s[i] * fs_hz)) + s_idx
        if half_w <= abs_idx < raw.size - half_w:
            raw[abs_idx - half_w : abs_idx + half_w + 1] += spike_wf

    return {
        "erp_by_channel": {"CH0": erp0, "CH1": erp1},
        "raw_signals": {"CH0": raw},
        "fs_hz": fs_hz,
        "stim_times_s": stim_times_s,
        "true_samples": true_samples,
        "true_params": true_params,
    }


def test_import_spikespy_is_qt_free():
    """Importing spikespy and spikespy.api must not import PySide6, matplotlib, or pyqtgraph."""
    code = (
        "import sys, spikespy, spikespy.api; "
        "from spikespy import Recording, load, list_algorithms, get_algorithm, "
        "detect_candidates, track_spikes, analyze_unit_curation, fit_ads_model, "
        "classify_unit, default_algorithm_library; "
        "bad = [m for m in ('PySide6', 'matplotlib', 'pyqtgraph') if m in sys.modules]; "
        "assert not bad, f'Unexpected GUI imports: {bad}'; "
        "assert len(list_algorithms()) >= 3"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_algorithm_lookup_and_dsp_pipeline_exports():
    import spikespy
    import spikespy.dsp as dsp

    algos = spikespy.list_algorithms()
    assert "balanced_zscore_template" in algos
    assert hasattr(dsp, "DetectionAlgorithm")
    assert hasattr(dsp, "default_algorithm_library")

    a1 = spikespy.get_algorithm("balanced_zscore_template")
    a2 = spikespy.get_algorithm(a1.name)
    assert a1.id == a2.id == "balanced_zscore_template"
    # Fresh copy returned each time
    assert a1 is not a2

    with pytest.raises(KeyError):
        spikespy.get_algorithm("does_not_exist")


def test_recording_end_to_end_algorithms(tmp_path):
    import spikespy

    synth = _make_synthetic_recording_data()
    rec = spikespy.Recording.from_arrays(
        synth["erp_by_channel"],
        sampling_rate_hz=synth["fs_hz"],
        stim_times_s=synth["stim_times_s"],
        raw_signals=synth["raw_signals"],
    )

    assert rec.channels == ["CH0", "CH1"]
    assert rec.primary_channel == "CH0"
    assert rec.n_sweeps == 35

    # 1. Candidate detection (default and explicit algorithm list)
    proposals = rec.detect_candidates(channels=["CH0"])
    assert len(proposals) >= 1
    proposals_fast = rec.detect_candidates(
        channels=["CH0"], algorithms=["fast_peak_latency"]
    )
    assert len(proposals_fast) >= 1

    # 2. Register proposal as unit
    unit = rec.add_proposal(proposals[0], name="unit_0")
    assert unit.name in rec.units
    assert unit.n_spikes > 0

    # 3. Array-level track_spikes & Recording.track_unit gap filling
    partial = {k: v for k, v in synth["true_samples"].items() if k % 3 == 0}
    tracked_direct = spikespy.track_spikes(
        rec.erp("CH0"),
        rec.sampling_rate_hz,
        existing=partial,
        algorithm="balanced_zscore_template",
    )
    assert len(tracked_direct) > 0

    u_partial = rec.add_unit("unit_partial", partial, channel="CH0")
    before_n = u_partial.n_spikes
    filled = rec.track_unit("unit_partial", algorithm="balanced_zscore_template", update=True)
    assert len(filled) > 0
    assert u_partial.n_spikes == before_n + len(filled)

    # 4. Curation (drop one sweep and corrupt one sweep)
    curated_dets = dict(synth["true_samples"])
    curated_dets.pop(10)
    curated_dets[5] = 50  # wrong latency outlier
    rec.add_unit("unit_curate", curated_dets, channel="CH0")
    report = rec.curate_unit("unit_curate", algorithm="balanced_zscore_template")
    assert report.unit_name == "unit_curate"
    assert any(item.stim_idx == 5 for item in report.inconsistent_spikes)
    assert any(item.stim_idx == 10 for item in report.missed_spikes)

    # 5. Build tailored algorithm & validate algorithms
    rec.add_unit("unit_gt", synth["true_samples"], channel="CH0")
    custom_algo = rec.build_algorithm("unit_gt")
    assert isinstance(custom_algo, spikespy.DetectionAlgorithm)
    assert len(custom_algo.steps) >= 2
    metrics = rec.validate_algorithm("ads_c_fibre", "unit_gt", mode="tracking")
    assert metrics["precision"] >= 0.9
    assert metrics["f1"] >= 0.8

    # 6. ADS fit, classification, activation inference, recovery tail
    fit = rec.fit_ads("unit_gt")
    assert fit.success
    assert fit.rmse_ms < 2.0

    probs = rec.classify_unit("unit_gt")
    assert len(probs) >= 1
    assert abs(sum(p for _, p, _ in probs) - 1.0) < 1e-6

    act = rec.infer_activation("unit_gt", params=fit.params)
    assert act.delta_n.shape == (rec.n_sweeps,)

    tail = rec.fit_recovery_tail("unit_gt", start_idx=24, end_idx=35)
    assert tail is not None

    # 7. Predict missing spikes (with raw_signals attached)
    missing_dets = dict(synth["true_samples"])
    missing_dets.pop(12)
    rec.add_unit("unit_missing", missing_dets, channel="CH0")
    preds = rec.predict_missing_spikes("unit_missing", params=fit.params)
    assert isinstance(preds, list)

    # 8. Discover fibres from raw signal
    fibres = rec.discover_fibres(channel="CH0", min_sweeps=10)
    assert isinstance(fibres, list)

    # 9. CSV export (Qt-free)
    csv_path = rec.export_units_csv(tmp_path / "units.csv")
    assert csv_path.exists()
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0
    assert {"SpikeID", "Stimulus_number", "Latency_ms", "Channel"}.issubset(
        rows[0].keys()
    )


def test_recording_without_raw_signals_predict_missing_raises():
    import spikespy

    erp = np.zeros((10, 500), dtype=np.float64)
    rec = spikespy.Recording.from_arrays(erp, sampling_rate_hz=10000.0)
    rec.add_unit("u0", {0: 100, 1: 100})
    with pytest.raises(ValueError, match="raw signal"):
        rec.predict_missing_spikes(
            "u0", params=spikespy.ADSParams(L0_ms=10.0)
        )


def test_load_nix_h5_without_qt(tmp_path):
    """Write a minimal NIX .h5 file and load it via spikespy.load() without Qt."""
    import neo
    from neo.io import NixIO
    import quantities as pq
    import spikespy

    fs_hz = 10000.0
    n_sweeps = 12
    stim_times_s = np.arange(1, n_sweeps + 1, dtype=np.float64) * 1.0
    total_samples = int((stim_times_s[-1] + 1.0) * fs_hz)

    rng = np.random.default_rng(7)
    sig = rng.normal(0.0, 0.5, size=(total_samples, 1))
    spike_wf = _make_biphasic_spike(width_samples=21, amp=10.0)
    half_w = len(spike_wf) // 2

    unit_times_s = []
    for st in stim_times_s:
        lat_s = 0.030  # 30 ms
        idx = int(round((st + lat_s) * fs_hz))
        sig[idx - half_w : idx + half_w + 1, 0] += spike_wf
        unit_times_s.append(st + lat_s)

    blk = neo.Block(name="test_block")
    seg = neo.Segment(name="seg0")
    asig = neo.AnalogSignal(
        sig,
        units=pq.mV,
        sampling_rate=fs_hz * pq.Hz,
        t_start=0.0 * pq.s,
        name="rd.0.bp",
    )
    stim_evt = neo.Event(stim_times_s * pq.s, name="env.stim")
    unit_evt = neo.Event(np.asarray(unit_times_s) * pq.s, name="unit_0")
    unit_evt.annotations["type"] = "unit"
    unit_evt.annotations["channel"] = "rd.0.bp"

    seg.analogsignals.append(asig)
    seg.events.append(stim_evt)
    seg.events.append(unit_evt)
    blk.segments.append(seg)

    h5_path = tmp_path / "sample.h5"
    with NixIO(str(h5_path), mode="ow") as writer:
        writer.write_block(blk)

    rec = spikespy.load(h5_path, window_ms=100.0)
    assert rec.primary_channel == "rd.0.bp"
    assert rec.n_sweeps == n_sweeps
    assert "unit_0" in rec.units
    assert rec.units["unit_0"].n_spikes == n_sweeps
    lats = rec.units["unit_0"].latencies_ms(rec.sampling_rate_hz, n_sweeps=rec.n_sweeps)
    assert np.allclose(lats, 30.0, atol=0.2)

    report = rec.curate_unit("unit_0")
    assert report.total_spikes == n_sweeps
