from pathlib import Path

import numpy as np
import pytest

from spikespy.ads_model import (
    ADSParams,
    build_class_library,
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
    predict_missing_spikes,
    simulate_ads,
)


def _make_standard_protocol() -> np.ndarray:
    """Build a realistic ELID + 2 Hz + 0.25 Hz recovery stimulus schedule (s)."""
    dt_parts = [
        np.full(15, 8.0),   # 0.125 Hz
        np.full(15, 4.0),   # 0.25 Hz
        np.full(15, 2.0),   # 0.50 Hz
        np.array([120.0]),  # 2 min pause
        np.full(120, 0.5),  # 2.0 Hz (60 s)
        np.full(60, 4.0),   # 0.25 Hz recovery (240 s)
    ]
    dts = np.concatenate(dt_parts)
    return np.concatenate([[0.0], np.cumsum(dts)])


def test_simulate_and_fit_afibre_flat():
    stim = _make_standard_protocol()
    true_p = ADSParams(L0_ms=35.0, w1=0.0, tau1_s=5.0, w2=0.0, tau2_s=60.0, sat_k=0.0)
    rng = np.random.default_rng(42)
    lat, _ = simulate_ads(stim, true_p)
    lat_noisy = lat + rng.normal(0.0, 0.05, size=len(lat))

    fit = fit_ads_model(stim, lat_noisy, use_saturation=False)
    assert fit.success
    assert abs(fit.params.L0_ms - 35.0) < 0.2
    assert fit.max_slowing_pct < 0.5
    assert fit.rmse_ms < 0.1


def test_simulate_and_fit_cmi_with_outliers():
    stim = _make_standard_protocol()
    true_p = ADSParams(L0_ms=185.0, w1=0.0045, tau1_s=8.0, w2=0.0025, tau2_s=95.0, sat_k=1.0)
    rng = np.random.default_rng(7)
    lat, _ = simulate_ads(stim, true_p)
    lat_obs = lat + rng.normal(0.0, 0.25, size=len(lat))
    # Inject a few tracking glitches
    lat_obs[50] -= 30.0
    lat_obs[100] += 25.0

    fit = fit_ads_model(stim, lat_obs, use_saturation=True, robust=True)
    assert fit.success
    assert abs(fit.params.L0_ms - 185.0) < 1.5
    assert fit.mae_ms < 0.8
    assert fit.r2 > 0.95


def test_infer_activation_recovers_injected_burst():
    # 0.25 Hz baseline (4 s intervals), 60 sweeps
    stim = np.arange(60, dtype=float) * 4.0
    params = ADSParams(L0_ms=200.0, w1=0.006, tau1_s=10.0, w2=0.002, tau2_s=80.0, sat_k=0.5)

    true_delta = np.zeros(len(stim), dtype=float)
    true_delta[20] = 10.0  # 10 extra spikes between sweep 19 and 20
    lat_obs, _ = simulate_ads(stim, params, delta_n=true_delta)

    res = infer_activation(stim, lat_obs, params, l1_reg=0.05)
    assert res.success
    assert res.rmse_ms < 0.5
    # Peak extra activation should land at sweep 20 and total should be close to 10
    assert int(np.argmax(res.delta_n)) == 20
    assert 8.0 <= res.total_extra_spikes <= 12.0


def test_disambiguate_hyperactive_unit1_vs_baseline_unit2():
    # 0.25 Hz sweeps over a 10-sweep lookahead window
    stim = np.arange(10, dtype=float) * 4.0
    unit1 = ADSParams(L0_ms=180.0, w1=0.012, tau1_s=10.0, w2=0.003, tau2_s=80.0, sat_k=0.0)
    unit2 = ADSParams(L0_ms=220.0, w1=0.012, tau1_s=10.0, w2=0.003, tau2_s=80.0, sat_k=0.0)
    units = {"unit_1": unit1, "unit_2": unit2}

    # Case A: Unit 1 has a burst of ~15 extra spikes at sweep 0, jumping to ~220 ms
    # and then decaying back toward 180 ms.
    burst = np.zeros(len(stim))
    burst[0] = 15.0
    lat_hyper_u1, _ = simulate_ads(stim, unit1, delta_n=burst)
    ranked_a = disambiguate_candidate_trace(stim, lat_hyper_u1, units, l1_reg=0.1, sigma_ms=1.5)
    assert ranked_a[0][0] == "unit_1"
    assert ranked_a[0][1] > 0.7

    # Case B: Baseline Unit 2 sits steady near ~220 ms (slight 0.25 Hz baseline slowing).
    lat_base_u2, _ = simulate_ads(stim, unit2)
    ranked_b = disambiguate_candidate_trace(stim, lat_base_u2, units, l1_reg=0.1, sigma_ms=1.5)
    assert ranked_b[0][0] == "unit_2"
    assert ranked_b[0][1] > 0.7


def test_classify_unit_from_library():
    stim = _make_standard_protocol()
    lib = default_fibre_library()

    # Generate a synthetic CMi trace with a different resting latency (240 ms)
    cmi_proto = [p for p in lib if "CMi" in p.name][0]
    lat_cmi, _ = simulate_ads(stim, cmi_proto.to_params(L0_ms=240.0))
    ranked = classify_unit(stim, lat_cmi, lib)
    assert ranked[0][0] == cmi_proto.name
    assert ranked[0][1] > 0.8

    # Build a library from fitted params round-trip
    custom_lib = build_class_library({"A": [ADSParams(L0_ms=30.0)], "C": [cmi_proto.to_params(200.0)]})
    assert len(custom_lib) == 2


def test_real_data_test3_h5_fit():
    h5_path = Path("data/test3.h5")
    if not h5_path.exists():
        pytest.skip("data/test3.h5 not present")

    from neo.io import NixIO

    with NixIO(str(h5_path), mode="ro") as io:
        seg = io.read_block().segments[0]
    evs = {e.name: e for e in seg.events}
    stim = evs["all_channels"].times.rescale("s").magnitude
    u2 = evs["unit_2"].times.rescale("s").magnitude

    stim_s, lat_ms, valid = extract_unit_latencies(stim, u2, max_latency_ms=400.0, outlier_mad_k=6.0)
    fit = fit_ads_model(stim_s, lat_ms, valid_mask=valid, use_saturation=True, use_hill=True, robust=True)
    assert fit.success
    assert fit.r2 > 0.90
    assert fit.mae_ms < 2.5


def test_hill_inverse_activation_recovers_burst():
    stim = np.arange(50, dtype=float) * 4.0
    params = ADSParams(L0_ms=190.0, w1=0.015, tau1_s=10.0, w2=0.005, tau2_s=70.0, sat_k=1.2, hill_p=1.8)
    true_delta = np.zeros(len(stim), dtype=float)
    true_delta[18] = 12.0
    lat_obs, _ = simulate_ads(stim, params, delta_n=true_delta)

    res = infer_activation(stim, lat_obs, params, l1_reg=0.05)
    assert res.success
    assert res.rmse_ms < 0.5
    assert int(np.argmax(res.delta_n)) == 18
    assert 9.5 <= res.total_extra_spikes <= 14.5


def test_predict_missing_spikes_synthetic_recovery():
    fs_hz = 10000.0
    stim = np.arange(30, dtype=float) * 1.0  # 1 Hz for 30 s
    params = ADSParams(L0_ms=150.0, w1=0.01, tau1_s=8.0, w2=0.003, tau2_s=60.0, sat_k=0.5, hill_p=1.5)
    true_lat_ms, _ = simulate_ads(stim, params)

    # Synthesize 32 s noisy recording with a realistic biphasic action potential at each sweep
    rng = np.random.default_rng(123)
    n_samples = int(32.0 * fs_hz)
    sig = rng.normal(0.0, 0.05, size=n_samples)
    t_wf = np.linspace(-2.0, 2.0, int(0.004 * fs_hz) + 1)
    wf = -1.2 * np.exp(-0.5 * ((t_wf + 0.3) / 0.25) ** 2) + 0.9 * np.exp(-0.5 * ((t_wf - 0.35) / 0.3) ** 2)
    half_w = len(wf) // 2

    for st, lat in zip(stim, true_lat_ms):
        center = int(round((st + lat * 1e-3) * fs_hz))
        sig[center - half_w : center + half_w + 1] += wf

    # Drop 8 sweeps as "missing"
    missing_idx = [5, 6, 12, 13, 14, 20, 25, 26]
    obs_lat = true_lat_ms.copy()
    valid = np.ones(len(stim), dtype=bool)
    valid[missing_idx] = False
    obs_lat[missing_idx] = np.nan

    cands = predict_missing_spikes(
        sig,
        fs_hz,
        0.0,
        stim,
        obs_lat,
        params,
        valid_mask=valid,
        search_window_ms=5.0,
        min_corr=0.7,
    )
    assert len(cands) == len(missing_idx)
    for c in cands:
        err_ms = abs(c.candidate_lat_ms - true_lat_ms[c.sweep_idx])
        assert err_ms < 0.25
        assert c.template_corr > 0.9


def test_detect_and_fit_recovery_tail():
    stim = _make_standard_protocol()
    detected = detect_post_fast_recovery(stim)
    assert detected is not None
    s_idx, e_idx = detected
    # Fast block ends after 15+15+15+1+120 = 166 intervals -> recovery starts at 167
    assert s_idx == 167
    assert e_idx == len(stim)

    # Synthesize a known 2-exponential recovery curve after the fast block
    t0 = stim[s_idx - 1]
    t_rec = np.maximum(stim - t0, 0.0)
    lat = 185.0 + 30.0 * np.exp(-t_rec / 15.0) + 25.0 * np.exp(-t_rec / 100.0)
    rec = fit_recovery_tail(stim, lat)
    assert rec is not None and rec.success
    assert abs(rec.L_inf_ms - 185.0) < 0.5
    assert abs(rec.total_drop_ms - 55.0) < 1.0
    assert 20.0 < rec.t50_s < 45.0
    assert rec.r2 > 0.999
    assert rec.pct_recovered_30s < rec.pct_recovered_60s < rec.pct_recovered_120s


def test_discover_fibres_from_noisy_prototype_cloud():
    stim = _make_standard_protocol()
    lib = default_fibre_library()
    rng = np.random.default_rng(99)

    a_proto = [p for p in lib if "A-fibre" in p.name][0]
    cm_proto = [p for p in lib if "CM (" in p.name][0]
    cmi_proto = [p for p in lib if "CMi" in p.name][0]

    true_fibres = [
        (a_proto.name, a_proto.to_params(L0_ms=42.0)),
        (cm_proto.name, cm_proto.to_params(L0_ms=145.0)),
        (cmi_proto.name, cmi_proto.to_params(L0_ms=210.0)),
    ]

    sw_list = []
    lat_list = []
    for _, params in true_fibres:
        lat, _ = simulate_ads(stim, params)
        # Drop 15% of sweeps randomly and add jitter
        keep = rng.random(len(stim)) > 0.15
        sw_list.append(np.where(keep)[0])
        lat_list.append(lat[keep] + rng.normal(0.0, 0.35, size=int(np.count_nonzero(keep))))

    # Add 2000 uniform random background noise spikes across [10, 350] ms
    sw_list.append(rng.integers(0, len(stim), size=2000))
    lat_list.append(rng.uniform(10.0, 350.0, size=2000))

    discovered = discover_fibres_from_spikes(
        stim,
        np.concatenate(sw_list),
        np.concatenate(lat_list),
        library=lib,
        max_fibres=5,
        min_sweep_fraction=0.4,
    )
    assert len(discovered) == 3
    found_l0s = sorted(f.params.L0_ms for f in discovered)
    assert abs(found_l0s[0] - 42.0) < 2.0
    assert abs(found_l0s[1] - 145.0) < 4.0
    assert abs(found_l0s[2] - 210.0) < 5.0
    found_types = {f.fibre_type for f in discovered}
    assert {a_proto.name, cm_proto.name, cmi_proto.name} == found_types


def test_detect_candidates_with_ads_discovery_end_to_end():
    from spikespy.candidate_detection import CandidateScanConfig, detect_candidates

    fs_hz = 2000.0
    stim = _make_standard_protocol()
    n_sweeps = len(stim)
    n_samples = int(0.40 * fs_hz)  # 400 ms window

    lib = default_fibre_library()
    cmi_proto = [p for p in lib if "CMi" in p.name][0]
    true_lat_ms, _ = simulate_ads(stim, cmi_proto.to_params(L0_ms=180.0))

    rng = np.random.default_rng(321)
    erp = rng.normal(0.0, 0.05, size=(n_sweeps, n_samples)).astype(np.float32)
    t_wf = np.linspace(-2.0, 2.0, 9)
    wf = (-1.2 * np.exp(-0.5 * (t_wf / 0.6) ** 2)).astype(np.float32)
    hw = len(wf) // 2
    for i, lat in enumerate(true_lat_ms):
        c = int(round(lat * fs_hz / 1000.0))
        if hw <= c < n_samples - hw:
            erp[i, c - hw : c + hw + 1] += wf

    cfg = CandidateScanConfig(
        use_tracking=False,
        use_ads_discovery=True,
        template_refine=False,
        min_peak_snr=3.5,
        max_candidates=4,
    )
    proposals = detect_candidates(
        {"CH1": erp},
        sampling_rate_hz=fs_hz,
        scan_start_stim=0,
        scan_end_stim=n_sweeps - 1,
        config=cfg,
        stim_times_s=stim,
    )
    ads_props = [p for p in proposals if p.fibre_type]
    assert len(ads_props) >= 1
    top = ads_props[0]
    assert top.fibre_type == cmi_proto.name
    assert top.hits >= int(0.75 * n_sweeps)
    assert "ADS" in top.reason


def test_detect_candidates_loads_custom_ads_library_path(tmp_path):
    from spikespy.ads_model import FibreClassPrototype, save_class_library
    from spikespy.candidate_detection import CandidateScanConfig, detect_candidates

    lib_path = tmp_path / "custom_lib.json"
    custom = [
        FibreClassPrototype(name="FlatA", w1=0.0, tau1_s=5.0, w2=0.0, tau2_s=60.0, sat_k=0.0),
        FibreClassPrototype(name="MyCustomCMi", w1=0.0055, tau1_s=10.0, w2=0.0040, tau2_s=110.0, sat_k=1.2),
    ]
    save_class_library(custom, lib_path)

    fs_hz = 2000.0
    stim = _make_standard_protocol()
    n_sweeps = len(stim)
    n_samples = int(0.40 * fs_hz)
    true_lat_ms, _ = simulate_ads(stim, custom[1].to_params(L0_ms=175.0))

    rng = np.random.default_rng(77)
    erp = rng.normal(0.0, 0.05, size=(n_sweeps, n_samples)).astype(np.float32)
    t_wf = np.linspace(-2.0, 2.0, 9)
    wf = (-1.2 * np.exp(-0.5 * (t_wf / 0.6) ** 2)).astype(np.float32)
    hw = len(wf) // 2
    for i, lat in enumerate(true_lat_ms):
        c = int(round(lat * fs_hz / 1000.0))
        if hw <= c < n_samples - hw:
            erp[i, c - hw : c + hw + 1] += wf

    cfg = CandidateScanConfig(
        use_tracking=False,
        use_ads_discovery=True,
        ads_library_path=str(lib_path),
        template_refine=False,
        min_peak_snr=3.5,
    )
    proposals = detect_candidates(
        {"CH1": erp},
        sampling_rate_hz=fs_hz,
        scan_start_stim=0,
        scan_end_stim=n_sweeps - 1,
        config=cfg,
        stim_times_s=stim,
    )
    ads_props = [p for p in proposals if p.fibre_type]
    assert len(ads_props) >= 1
    assert ads_props[0].fibre_type == "MyCustomCMi"





