"""Activity-Dependent Slowing (ADS) forward model, inverse activation inference,
and fibre-type classification for microneurography recordings.

This module has no Qt dependencies so it can be used both offline (scripts,
batch analysis) and inside SpikeSpy's GUI / worker threads.

Model
-----
A 2-exponential leaky integrator tracks fast and slow activity states driven by
action potential counts ``n_i`` at stimulus times ``t_i`` (seconds):

    s1[i] = s1[i-1] * exp(-dt_i / tau1) + n_i
    s2[i] = s2[i-1] * exp(-dt_i / tau2) + n_i
    z[i]  = w1 * s1[i] + w2 * s2[i]

Normalized latency slowing ``y[i] = (L[i] - L0) / L0`` is then:

    y[i]  = z[i] / (1 + sat_k * z[i])      (reduces to linear ``y = z`` when sat_k == 0)
    L[i]  = L0 * (1 + y[i])

Note that ``s_k[i]`` is updated *before* the spike at ``t_i`` is recorded or
*after* the previous spike's interval. We evaluate latency at stimulus ``i``
using the state accumulated from all *previous* spikes decayed across
``dt_i = t_i - t_{i-1}`` (plus any extra unobserved spikes ``delta_n[i]`` that
occurred in the interval ``(t_{i-1}, t_i)``), and then add the electrically
evoked spike ``n_elec[i]`` (typically 1) after sweep ``i`` fires. This keeps
the first sweep after a long rest strictly at ``L0``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, least_squares, minimize
from scipy.signal import find_peaks


@dataclass
class ADSParams:
    """Parameters of the 2-exponential ADS model."""

    L0_ms: float
    w1: float = 0.0
    tau1_s: float = 8.0
    w2: float = 0.0
    tau2_s: float = 80.0
    sat_k: float = 0.0
    hill_p: float = 1.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "ADSParams":
        return cls(**{k: float(v) for k, v in data.items()})


@dataclass
class ADSFitResult:
    """Result of fitting :class:`ADSParams` to a unit's latency trace."""

    params: ADSParams
    L_pred_ms: np.ndarray
    residuals_ms: np.ndarray
    rmse_ms: float
    mae_ms: float
    r2: float
    max_slowing_pct: float
    n_valid: int
    success: bool
    message: str


@dataclass
class ActivationInferenceResult:
    """Result of inverting an ADS model to infer extra (unobserved) spikes."""

    delta_n: np.ndarray
    L_pred_baseline_ms: np.ndarray
    L_pred_with_activity_ms: np.ndarray
    total_extra_spikes: float
    rmse_ms: float
    success: bool


@dataclass
class FibreClassPrototype:
    """Distribution of dynamics parameters (excluding L0) for a fibre class."""

    name: str
    w1: float
    tau1_s: float
    w2: float
    tau2_s: float
    sat_k: float = 0.0
    hill_p: float = 1.0
    # Optional per-unit uncertainty scale (ms) used for likelihood weighting
    sigma_ms: float = 2.0

    def to_params(self, L0_ms: float) -> ADSParams:
        return ADSParams(
            L0_ms=float(L0_ms),
            w1=float(self.w1),
            tau1_s=float(self.tau1_s),
            w2=float(self.w2),
            tau2_s=float(self.tau2_s),
            sat_k=float(self.sat_k),
            hill_p=float(self.hill_p),
        )


@dataclass
class MissingSpikeCandidate:
    """A candidate spike predicted on a missing/untracked sweep."""

    sweep_idx: int
    stim_time_s: float
    predicted_lat_ms: float
    candidate_lat_ms: float
    candidate_time_s: float
    delta_ms: float
    template_corr: float
    amplitude_ratio: float
    confidence: float


@dataclass
class RecoveryTailResult:
    """Result of fitting a 2-exponential free-decay curve to a post-2Hz recovery tail."""

    start_idx: int
    end_idx: int
    t0_s: float
    L_inf_ms: float
    A_fast_ms: float
    tau_fast_s: float
    A_slow_ms: float
    tau_slow_s: float
    total_drop_ms: float
    peak_slowing_pct: float
    t50_s: float
    pct_recovered_30s: float
    pct_recovered_60s: float
    pct_recovered_120s: float
    initial_rate_ms_per_s: float
    r2: float
    mae_ms: float
    rmse_ms: float
    n_valid: int
    t_rec_s: np.ndarray
    L_pred_ms: np.ndarray
    success: bool


@dataclass
class DiscoveredFibre:
    """A probable nerve fibre discovered directly from prototype candidate spikes."""

    fibre_id: int
    params: ADSParams
    fit: ADSFitResult
    fibre_type: str
    class_probs: List[Tuple[str, float, float]]
    matched_sweeps: np.ndarray
    matched_latencies_ms: np.ndarray
    coverage_fraction: float
    mean_template_corr: Optional[float]
    recovery_tail: Optional[RecoveryTailResult]
    score: float


def extract_unit_latencies(
    stim_times_s: Sequence[float],
    spike_times_s: Sequence[float],
    *,
    max_latency_ms: float = 1000.0,
    min_latency_ms: float = 0.0,
    outlier_mad_k: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map unit spike timestamps onto the stimulus sweep grid.

    For each stimulus pulse ``i``, finds the first unit spike occurring in
    ``[stim_times_s[i] + min_latency_ms/1000, stim_times_s[i] + max_latency_ms/1000]``
    before the next stimulus pulse.

    Returns ``(stim_times_sorted_s, latencies_ms, valid_mask)`` where missing
    sweeps have ``NaN`` in ``latencies_ms`` and ``False`` in ``valid_mask``.
    """
    stim = np.sort(np.asarray(stim_times_s, dtype=float))
    spikes = np.sort(np.asarray(spike_times_s, dtype=float))
    n_sweeps = len(stim)
    latencies_ms = np.full(n_sweeps, np.nan, dtype=float)
    valid = np.zeros(n_sweeps, dtype=bool)

    if n_sweeps == 0 or len(spikes) == 0:
        return stim, latencies_ms, valid

    idx = np.searchsorted(stim, spikes, side="right") - 1
    in_bounds = idx >= 0
    for sp_t, sw_i in zip(spikes[in_bounds], idx[in_bounds]):
        lat_ms = (sp_t - stim[sw_i]) * 1000.0
        if min_latency_ms <= lat_ms <= max_latency_ms:
            # Keep the first valid spike in the sweep if multiple exist
            if not valid[sw_i]:
                latencies_ms[sw_i] = lat_ms
                valid[sw_i] = True

    if outlier_mad_k is not None and np.count_nonzero(valid) >= 5:
        v_vals = latencies_ms[valid]
        med = float(np.median(v_vals))
        mad = float(np.median(np.abs(v_vals - med)))
        scale = max(1.4826 * mad, 1e-6)
        outliers = valid & (np.abs(latencies_ms - med) > outlier_mad_k * scale)
        valid[outliers] = False
        latencies_ms[outliers] = np.nan

    return stim, latencies_ms, valid


def simulate_ads(
    stim_times_s: Sequence[float],
    params: ADSParams,
    *,
    n_elec: Optional[Sequence[float]] = None,
    delta_n: Optional[Sequence[float]] = None,
    s0: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the 2-exponential ADS forward model.

    Parameters
    ----------
    stim_times_s:
        Monotonically increasing stimulus timestamps in seconds.
    params:
        :class:`ADSParams` describing the axon's resting latency and slowing.
    n_elec:
        Number of electrically evoked spikes per sweep (default: 1.0 on every
        sweep). Added *after* sweep ``i``'s latency is evaluated so it slows
        subsequent sweeps.
    delta_n:
        Extra (unobserved / spontaneous / mechanically evoked) spikes occurring
        in the interval ``(t_{i-1}, t_i)`` *before* sweep ``i`` is evaluated.
    s0:
        Initial ``(s1, s2)`` state prior to sweep 0.

    Returns
    -------
    ``(L_pred_ms, y_pred)`` where ``y_pred = (L_pred_ms - L0_ms) / L0_ms``.
    """
    t = np.asarray(stim_times_s, dtype=float)
    n = len(t)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    elec = np.ones(n, dtype=float) if n_elec is None else np.asarray(n_elec, dtype=float)
    extra = np.zeros(n, dtype=float) if delta_n is None else np.asarray(delta_n, dtype=float)

    tau1 = max(float(params.tau1_s), 1e-6)
    tau2 = max(float(params.tau2_s), 1e-6)
    w1 = float(params.w1)
    w2 = float(params.w2)
    sat_k = max(float(params.sat_k), 0.0)
    hill_p = max(float(params.hill_p), 0.5)
    L0 = float(params.L0_ms)

    dt = np.empty(n, dtype=float)
    dt[0] = 0.0
    if n > 1:
        dt[1:] = np.maximum(np.diff(t), 0.0)

    dec1 = np.exp(-dt / tau1)
    dec2 = np.exp(-dt / tau2)

    s1 = float(s0[0])
    s2 = float(s0[1])
    y = np.empty(n, dtype=float)

    for i in range(n):
        if i > 0:
            s1 = s1 * dec1[i]
            s2 = s2 * dec2[i]
        # Extra activity occurring in the interval leading into sweep i
        ex = extra[i]
        if ex != 0.0:
            s1 += ex
            s2 += ex

        z = w1 * s1 + w2 * s2
        if z > 0.0:
            zp = z if hill_p == 1.0 else (z ** hill_p)
            y[i] = zp / (1.0 + sat_k * zp) if sat_k > 0.0 else zp
        else:
            y[i] = 0.0

        # Electrically evoked spike at sweep i drives slowing on subsequent sweeps
        el = elec[i]
        if el != 0.0:
            s1 += el
            s2 += el

    L_pred = L0 * (1.0 + y)
    return L_pred, y


def fit_ads_model(
    stim_times_s: Sequence[float],
    latencies_ms: Sequence[float],
    *,
    valid_mask: Optional[Sequence[bool]] = None,
    n_elec: Optional[Sequence[float]] = None,
    use_saturation: bool = True,
    use_hill: bool = True,
    robust: bool = True,
    f_scale_ms: float = 2.0,
) -> ADSFitResult:
    """Fit 2-exponential ADS parameters to a tracked unit's latency trace.

    Uses ``scipy.optimize.least_squares`` with ``soft_l1`` robust loss by
    default so occasional tracking glitches do not bias the fitted curve.
    """
    t = np.asarray(stim_times_s, dtype=float)
    lat = np.asarray(latencies_ms, dtype=float)
    if valid_mask is None:
        valid = np.isfinite(lat)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(lat)

    n_valid = int(np.count_nonzero(valid))
    if n_valid < 5:
        L0_fallback = float(np.nanmedian(lat[valid])) if n_valid > 0 else 0.0
        params = ADSParams(L0_ms=L0_fallback)
        L_pred, _ = simulate_ads(t, params, n_elec=n_elec)
        res = lat - L_pred
        return ADSFitResult(
            params=params,
            L_pred_ms=L_pred,
            residuals_ms=res,
            rmse_ms=float(np.sqrt(np.mean(res[valid] ** 2))) if n_valid > 0 else np.nan,
            mae_ms=float(np.mean(np.abs(res[valid]))) if n_valid > 0 else np.nan,
            r2=np.nan,
            max_slowing_pct=0.0,
            n_valid=n_valid,
            success=False,
            message="Fewer than 5 valid sweeps available for ADS fitting.",
        )

    v_lat = lat[valid]
    # Estimate resting baseline from the lower 5th percentile of valid latencies
    L0_init = float(np.percentile(v_lat, 5))
    L0_lo = max(1e-3, float(np.min(v_lat)) * 0.7)
    L0_hi = float(np.max(v_lat)) * 1.1
    slow_span = max(0.0, (float(np.percentile(v_lat, 98)) - L0_init) / max(L0_init, 1e-6))

    # Parameter vector: [L0_ms, w1, log_tau1, w2, log_tau2, (sat_k), (hill_p)]
    # Enforce tau1 < tau2 via bounds: tau1 in [0.5, 40]s, tau2 in [20, 600]s
    w_init = max(1e-4, slow_span / 40.0)
    x0_list = [L0_init, w_init, np.log(8.0), w_init * 0.5, np.log(90.0)]
    lb_list = [L0_lo, 0.0, np.log(0.5), 0.0, np.log(20.0)]
    ub_list = [L0_hi, 0.5, np.log(40.0), 0.5, np.log(600.0)]
    if use_saturation:
        x0_list.append(0.5)
        lb_list.append(0.0)
        ub_list.append(25.0)
    if use_hill:
        x0_list.append(1.2)
        lb_list.append(1.0)
        ub_list.append(4.0)

    x0 = np.clip(np.array(x0_list, dtype=float), np.array(lb_list) + 1e-9, np.array(ub_list) - 1e-9)
    lb = np.array(lb_list, dtype=float)
    ub = np.array(ub_list, dtype=float)

    def _unpack(x: np.ndarray) -> ADSParams:
        idx = 5
        sat_k = 0.0
        if use_saturation:
            sat_k = float(x[idx])
            idx += 1
        hill_p = 1.0
        if use_hill:
            hill_p = float(x[idx])
        return ADSParams(
            L0_ms=float(x[0]),
            w1=float(x[1]),
            tau1_s=float(np.exp(x[2])),
            w2=float(x[3]),
            tau2_s=float(np.exp(x[4])),
            sat_k=sat_k,
            hill_p=hill_p,
        )

    def _residuals(x: np.ndarray) -> np.ndarray:
        p = _unpack(x)
        L_pred, _ = simulate_ads(t, p, n_elec=n_elec)
        return L_pred[valid] - v_lat

    opt = least_squares(
        _residuals,
        x0,
        bounds=(lb, ub),
        loss="soft_l1" if robust else "linear",
        f_scale=f_scale_ms,
        max_nfev=400,
    )

    params = _unpack(opt.x)
    L_pred, y_pred = simulate_ads(t, params, n_elec=n_elec)
    residuals = lat - L_pred
    v_res = residuals[valid]
    rmse = float(np.sqrt(np.mean(v_res ** 2)))
    mae = float(np.mean(np.abs(v_res)))
    ss_tot = float(np.sum((v_lat - np.mean(v_lat)) ** 2))
    ss_res = float(np.sum(v_res ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    max_slow_pct = float(np.max(y_pred) * 100.0) if len(y_pred) else 0.0

    return ADSFitResult(
        params=params,
        L_pred_ms=L_pred,
        residuals_ms=residuals,
        rmse_ms=rmse,
        mae_ms=mae,
        r2=r2,
        max_slowing_pct=max_slow_pct,
        n_valid=n_valid,
        success=bool(opt.success),
        message=str(opt.message),
    )


def infer_activation(
    stim_times_s: Sequence[float],
    latencies_ms: Sequence[float],
    params: ADSParams,
    *,
    valid_mask: Optional[Sequence[bool]] = None,
    n_elec: Optional[Sequence[float]] = None,
    l1_reg: float = 0.25,
    max_extra_per_sweep: float = 50.0,
    s0: Tuple[float, float] = (0.0, 0.0),
) -> ActivationInferenceResult:
    """Invert a calibrated ADS model to infer extra spikes ``delta_n >= 0``.

    Minimizes:

        0.5 * sum_{i in valid} ((L_pred[i] - L_obs[i]) / sigma)^2 + l1_reg * sum(delta_n)

    subject to ``0 <= delta_n[i] <= max_extra_per_sweep``.
    """
    t = np.asarray(stim_times_s, dtype=float)
    lat = np.asarray(latencies_ms, dtype=float)
    n = len(t)
    if valid_mask is None:
        valid = np.isfinite(lat)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(lat)

    L_base, _ = simulate_ads(t, params, n_elec=n_elec, s0=s0)
    if n == 0 or not np.any(valid):
        return ActivationInferenceResult(
            delta_n=np.zeros(n, dtype=float),
            L_pred_baseline_ms=L_base,
            L_pred_with_activity_ms=L_base.copy(),
            total_extra_spikes=0.0,
            rmse_ms=np.nan,
            success=False,
        )

    v_lat = lat[valid]
    elec = np.ones(n, dtype=float) if n_elec is None else np.asarray(n_elec, dtype=float)

    # Precompute decay factors and Jacobian-friendly linear response when sat_k == 0,
    # or run fast simulation + finite-diff / exact gradient for general sat_k >= 0.
    tau1 = max(float(params.tau1_s), 1e-6)
    tau2 = max(float(params.tau2_s), 1e-6)
    w1 = float(params.w1)
    w2 = float(params.w2)
    sat_k = max(float(params.sat_k), 0.0)
    hill_p = max(float(params.hill_p), 0.5)
    L0 = float(params.L0_ms)

    dt = np.empty(n, dtype=float)
    dt[0] = 0.0
    if n > 1:
        dt[1:] = np.maximum(np.diff(t), 0.0)
    dec1 = np.exp(-dt / tau1)
    dec2 = np.exp(-dt / tau2)

    # Exact forward + reverse-mode adjoint gradient for speed and accuracy
    def _obj_and_grad(dn: np.ndarray) -> Tuple[float, np.ndarray]:
        s1_arr = np.empty(n, dtype=float)
        s2_arr = np.empty(n, dtype=float)
        z_arr = np.empty(n, dtype=float)
        L_arr = np.empty(n, dtype=float)

        s1 = float(s0[0])
        s2 = float(s0[1])
        for i in range(n):
            if i > 0:
                s1 = s1 * dec1[i]
                s2 = s2 * dec2[i]
            s1 += dn[i]
            s2 += dn[i]
            s1_arr[i] = s1
            s2_arr[i] = s2
            z = w1 * s1 + w2 * s2
            z_arr[i] = z
            if z > 0.0:
                zp = z if hill_p == 1.0 else (z ** hill_p)
                y = zp / (1.0 + sat_k * zp) if sat_k > 0.0 else zp
            else:
                y = 0.0
            L_arr[i] = L0 * (1.0 + y)
            s1 += elec[i]
            s2 += elec[i]

        diff = np.zeros(n, dtype=float)
        diff[valid] = L_arr[valid] - v_lat
        loss = 0.5 * float(np.sum(diff ** 2)) + l1_reg * float(np.sum(dn))

        # Adjoint pass for exact d(loss)/d(dn)
        grad = np.full(n, l1_reg, dtype=float)
        adj_s1 = 0.0
        adj_s2 = 0.0
        for i in range(n - 1, -1, -1):
            if valid[i]:
                z = z_arr[i]
                if z > 0.0:
                    zp = z if hill_p == 1.0 else (z ** hill_p)
                    dzp_dz = 1.0 if hill_p == 1.0 else (hill_p * (z ** (hill_p - 1.0)))
                    denom = (1.0 + sat_k * zp) if sat_k > 0.0 else 1.0
                    dydz = dzp_dz / (denom * denom)
                else:
                    dydz = 1.0 if hill_p == 1.0 else 0.0
                dloss_dz = diff[i] * L0 * dydz
                adj_s1 += dloss_dz * w1
                adj_s2 += dloss_dz * w2
            grad[i] += adj_s1 + adj_s2
            if i > 0:
                adj_s1 *= dec1[i]
                adj_s2 *= dec2[i]

        return loss, grad

    bounds = [(0.0, float(max_extra_per_sweep))] * n
    opt = minimize(
        _obj_and_grad,
        np.zeros(n, dtype=float),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 300},
    )

    dn_est = np.maximum(opt.x, 0.0)
    # Zero out tiny numerical dust
    dn_est[dn_est < 1e-3] = 0.0
    L_act, _ = simulate_ads(t, params, n_elec=elec, delta_n=dn_est, s0=s0)
    rmse = float(np.sqrt(np.mean((L_act[valid] - v_lat) ** 2)))

    return ActivationInferenceResult(
        delta_n=dn_est,
        L_pred_baseline_ms=L_base,
        L_pred_with_activity_ms=L_act,
        total_extra_spikes=float(np.sum(dn_est)),
        rmse_ms=rmse,
        success=bool(opt.success),
    )


def default_fibre_library() -> List[FibreClassPrototype]:
    """Illustrative starter library of fibre-class ADS prototypes.

    Replace or update these with data-driven prototypes fitted from your own
    labeled recordings via :func:`build_class_library`.
    """
    return [
        FibreClassPrototype(name="A-fibre", w1=0.0, tau1_s=5.0, w2=0.0, tau2_s=60.0, sat_k=0.0, sigma_ms=1.5),
        FibreClassPrototype(name="CM (Type 1A)", w1=0.0025, tau1_s=6.0, w2=0.0012, tau2_s=70.0, sat_k=1.5, sigma_ms=2.0),
        FibreClassPrototype(name="CMi (Type 1B)", w1=0.0055, tau1_s=10.0, w2=0.0040, tau2_s=110.0, sat_k=1.2, sigma_ms=2.5),
        FibreClassPrototype(name="Sympathetic (Type 4)", w1=0.0040, tau1_s=4.0, w2=0.0008, tau2_s=45.0, sat_k=4.0, sigma_ms=2.0),
    ]


def build_class_library(
    fitted_by_class: Dict[str, Sequence[ADSParams]],
) -> List[FibreClassPrototype]:
    """Build a data-driven class library by pooling per-unit fitted ADSParams."""
    library: List[FibreClassPrototype] = []
    for name, param_list in fitted_by_class.items():
        if not param_list:
            continue
        library.append(
            FibreClassPrototype(
                name=name,
                w1=float(np.median([p.w1 for p in param_list])),
                tau1_s=float(np.median([p.tau1_s for p in param_list])),
                w2=float(np.median([p.w2 for p in param_list])),
                tau2_s=float(np.median([p.tau2_s for p in param_list])),
                sat_k=float(np.median([p.sat_k for p in param_list])),
                hill_p=float(np.median([p.hill_p for p in param_list])),
            )
        )
    return library


def save_class_library(library: Sequence[FibreClassPrototype], path: str | Path) -> None:
    Path(path).write_text(
        json.dumps([asdict(p) for p in library], indent=2),
        encoding="utf-8",
    )


def load_class_library(path: str | Path) -> List[FibreClassPrototype]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [FibreClassPrototype(**item) for item in raw]


def classify_unit(
    stim_times_s: Sequence[float],
    latencies_ms: Sequence[float],
    library: Sequence[FibreClassPrototype],
    *,
    valid_mask: Optional[Sequence[bool]] = None,
    n_elec: Optional[Sequence[float]] = None,
) -> List[Tuple[str, float, float]]:
    """Classify a unit against a library of :class:`FibreClassPrototype`s.

    For each class, fits only the unit's resting latency ``L0_ms`` (holding the
    class's ADS dynamics fixed) and converts the Gaussian log-likelihood of the
    residuals into normalized class probabilities.

    Returns a list of ``(class_name, probability, rmse_ms)`` sorted by
    descending probability.
    """
    t = np.asarray(stim_times_s, dtype=float)
    lat = np.asarray(latencies_ms, dtype=float)
    valid = np.isfinite(lat) if valid_mask is None else (np.asarray(valid_mask, dtype=bool) & np.isfinite(lat))
    v_lat = lat[valid]
    if len(v_lat) == 0 or not library:
        return []

    log_scores: List[float] = []
    rmses: List[float] = []
    names: List[str] = []

    for proto in library:
        # Since L_pred = L0 * (1 + y), optimal L0 in least squares is closed-form!
        _, y_unit = simulate_ads(t, proto.to_params(L0_ms=1.0), n_elec=n_elec)
        factor = 1.0 + y_unit[valid]
        L0_opt = float(np.dot(v_lat, factor) / max(float(np.dot(factor, factor)), 1e-12))
        L_pred = L0_opt * factor
        res = v_lat - L_pred
        rmse = float(np.sqrt(np.mean(res ** 2)))
        sigma = max(float(proto.sigma_ms), 1e-3)
        # Mean negative log-likelihood per sweep (avoids overconfident softmax on long traces)
        log_lik = -0.5 * float(np.mean((res / sigma) ** 2)) - np.log(sigma)
        names.append(proto.name)
        rmses.append(rmse)
        log_scores.append(log_lik)

    arr = np.asarray(log_scores, dtype=float)
    arr -= np.max(arr)
    probs = np.exp(arr)
    probs /= np.sum(probs)

    ranked = sorted(
        zip(names, probs.tolist(), rmses),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked


def disambiguate_candidate_trace(
    stim_times_s: Sequence[float],
    observed_latencies_ms: Sequence[float],
    unit_params: Dict[str, ADSParams],
    *,
    s0_by_unit: Optional[Dict[str, Tuple[float, float]]] = None,
    n_elec: Optional[Sequence[float]] = None,
    l1_reg: float = 0.25,
    sigma_ms: float = 2.0,
    extra_spike_penalty: float = 0.5,
) -> List[Tuple[str, float, float, float]]:
    """Disambiguate which unit produced an observed short latency trajectory.

    Example use case: a spike appears at latency ``L*`` — is it a hyperactive
    Unit 1 (which jumped up from ``L1 < L*`` and will exponentially decay back
    toward ``L1``) or a baseline Unit 2 (sitting flat near ``L*``)?

    For each candidate unit, runs :func:`infer_activation` (which enforces
    one-sided non-negative jumps ``delta_n >= 0`` and the unit's calibrated
    recovery dynamics) and scores the joint fit + parsimony (fewer unexplained
    extra spikes preferred when latencies match equally well).

    Returns ``(unit_name, probability, rmse_ms, total_extra_spikes)`` sorted by
    descending probability.
    """
    t = np.asarray(stim_times_s, dtype=float)
    lat = np.asarray(observed_latencies_ms, dtype=float)
    valid = np.isfinite(lat)
    if not np.any(valid) or not unit_params:
        return []

    names: List[str] = []
    rmses: List[float] = []
    extras: List[float] = []
    log_scores: List[float] = []

    for uname, params in unit_params.items():
        s0 = (0.0, 0.0) if s0_by_unit is None else s0_by_unit.get(uname, (0.0, 0.0))
        res = infer_activation(
            t,
            lat,
            params,
            valid_mask=valid,
            n_elec=n_elec,
            l1_reg=l1_reg,
            s0=s0,
        )
        # Penalize both residual error and unnecessary extra spikes
        n_val = max(1, int(np.count_nonzero(valid)))
        fit_term = -0.5 * ((res.rmse_ms / max(sigma_ms, 1e-3)) ** 2)
        parsimony_term = -float(extra_spike_penalty) * (res.total_extra_spikes / n_val)
        names.append(uname)
        rmses.append(res.rmse_ms)
        extras.append(res.total_extra_spikes)
        log_scores.append(fit_term + parsimony_term)

    arr = np.asarray(log_scores, dtype=float)
    arr -= np.max(arr)
    probs = np.exp(arr)
    probs /= np.sum(probs)

    return sorted(
        zip(names, probs.tolist(), rmses, extras),
        key=lambda item: item[1],
        reverse=True,
    )


def build_unit_template(
    signal: np.ndarray,
    fs_hz: float,
    t_start_s: float,
    spike_times_s: Sequence[float],
    *,
    half_width_ms: float = 2.0,
) -> Tuple[np.ndarray, float]:
    """Extract a robust (median) 1D waveform template around known spike times.

    Returns ``(template, peak_abs_amp)`` where ``template`` has length
    ``2 * half_win + 1`` and is zero-mean.
    """
    sig = np.asarray(signal, dtype=float).ravel()
    half_win = max(2, int(round(half_width_ms * 1e-3 * fs_hz)))
    win_len = 2 * half_win + 1
    n_sig = len(sig)
    snippets: List[np.ndarray] = []

    for st in spike_times_s:
        if not np.isfinite(st):
            continue
        center = int(round((float(st) - float(t_start_s)) * fs_hz))
        lo = center - half_win
        hi = center + half_win + 1
        if lo >= 0 and hi <= n_sig:
            snippets.append(sig[lo:hi])

    if not snippets:
        return np.zeros(win_len, dtype=float), 0.0

    tpl = np.median(np.vstack(snippets), axis=0)
    tpl = tpl - float(np.mean(tpl))
    peak = float(np.max(np.abs(tpl)))
    return tpl, peak


def predict_missing_spikes(
    signal: np.ndarray,
    fs_hz: float,
    t_start_s: float,
    stim_times_s: Sequence[float],
    observed_latencies_ms: Sequence[float],
    params: ADSParams,
    *,
    valid_mask: Optional[Sequence[bool]] = None,
    n_elec: Optional[Sequence[float]] = None,
    search_window_ms: float = 8.0,
    template_half_width_ms: float = 2.0,
    min_corr: float = 0.65,
    min_amp_ratio: float = 0.4,
    max_amp_ratio: float = 2.5,
    latency_sigma_ms: Optional[float] = None,
    target_sweeps: Optional[Sequence[int]] = None,
) -> List[MissingSpikeCandidate]:
    """Predict missing candidate spikes using ADS latency predictions + waveform template matching.

    For each sweep in ``target_sweeps`` (default: all sweeps where ``valid_mask``
    is False), searches the raw signal within ``[L_pred - search_window_ms,
    L_pred + search_window_ms]`` for the waveform snippet best matching the
    unit's median template (normalized cross-correlation, amplitude ratio, and
    proximity to the ADS-predicted latency).
    """
    sig = np.asarray(signal, dtype=float).ravel()
    n_sig = len(sig)
    stim = np.asarray(stim_times_s, dtype=float)
    lat = np.asarray(observed_latencies_ms, dtype=float)
    n_sweeps = len(stim)

    if valid_mask is None:
        valid = np.isfinite(lat)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(lat)

    known_spike_times = stim[valid] + lat[valid] * 1e-3
    tpl, _ = build_unit_template(
        sig,
        fs_hz,
        t_start_s,
        known_spike_times,
        half_width_ms=template_half_width_ms,
    )
    tpl_energy = float(np.dot(tpl, tpl))
    if tpl_energy <= 1e-18:
        return []
    tpl_norm = float(np.sqrt(tpl_energy))
    win_len = len(tpl)
    half_win = win_len // 2

    L_pred_ms, _ = simulate_ads(stim, params, n_elec=n_elec)
    search_half = max(1, int(round(search_window_ms * 1e-3 * fs_hz)))
    lat_sigma = float(latency_sigma_ms) if latency_sigma_ms is not None else max(1.0, search_window_ms * 0.5)

    if target_sweeps is None:
        sweeps_to_check = np.where(~valid)[0]
    else:
        sweeps_to_check = np.asarray(list(target_sweeps), dtype=int)

    candidates: List[MissingSpikeCandidate] = []
    for sw in sweeps_to_check:
        if sw < 0 or sw >= n_sweeps:
            continue
        pred_lat = float(L_pred_ms[sw])
        pred_t = float(stim[sw]) + pred_lat * 1e-3
        pred_idx = int(round((pred_t - float(t_start_s)) * fs_hz))

        # Need [pred_idx - search_half - half_win, pred_idx + search_half + half_win + 1]
        lo = pred_idx - search_half - half_win
        hi = pred_idx + search_half + half_win + 1
        if lo < 0 or hi > n_sig or (hi - lo) < win_len:
            continue

        seg = sig[lo:hi]
        # Sliding dot product with zero-mean template (valid mode -> length 2*search_half + 1)
        dots = np.correlate(seg, tpl, mode="valid")
        # Sliding window mean & energy via cumulative sums
        cs = np.concatenate([[0.0], np.cumsum(seg)])
        cs2 = np.concatenate([[0.0], np.cumsum(seg * seg)])
        win_sum = cs[win_len:] - cs[:-win_len]
        win_sum2 = cs2[win_len:] - cs2[:-win_len]
        win_var = np.maximum(win_sum2 - (win_sum * win_sum) / win_len, 1e-18)
        corrs = dots / (np.sqrt(win_var) * tpl_norm)
        amp_ratios = dots / tpl_energy

        offsets_samples = np.arange(-search_half, search_half + 1, dtype=float)
        offsets_ms = (offsets_samples / fs_hz) * 1000.0
        prox = np.exp(-0.5 * (offsets_ms / lat_sigma) ** 2)

        # Amplitude closeness factor in [0, 1]
        amp_ok = (amp_ratios >= min_amp_ratio) & (amp_ratios <= max_amp_ratio)
        amp_score = np.exp(-0.5 * (np.log(np.maximum(amp_ratios, 1e-6)) / 0.5) ** 2)
        joint_score = np.where(amp_ok & (corrs >= min_corr), corrs * prox * (0.5 + 0.5 * amp_score), -1.0)

        best_k = int(np.argmax(joint_score))
        best_score = float(joint_score[best_k])
        if best_score < 0.0:
            continue

        delta_ms = float(offsets_ms[best_k])
        cand_lat = pred_lat + delta_ms
        cand_time = float(stim[sw]) + cand_lat * 1e-3
        candidates.append(
            MissingSpikeCandidate(
                sweep_idx=int(sw),
                stim_time_s=float(stim[sw]),
                predicted_lat_ms=pred_lat,
                candidate_lat_ms=cand_lat,
                candidate_time_s=cand_time,
                delta_ms=delta_ms,
                template_corr=float(corrs[best_k]),
                amplitude_ratio=float(amp_ratios[best_k]),
                confidence=best_score,
            )
        )

    candidates.sort(key=lambda c: c.sweep_idx)
    return candidates


def detect_post_fast_recovery(
    stim_times_s: Sequence[float],
    *,
    fast_dt_max_s: float = 0.65,
    min_fast_sweeps: int = 20,
    slow_dt_min_s: float = 1.5,
) -> Optional[Tuple[int, int]]:
    """Auto-detect the slow recovery segment following a fast (e.g., 2 Hz) block.

    Returns ``(start_idx, end_idx)`` (inclusive start, exclusive end) of the
    slow recovery sweeps, where ``stim_times_s[start_idx - 1]`` is the last
    fast-train pulse. Returns ``None`` if no fast-to-slow transition exists.
    """
    t = np.asarray(stim_times_s, dtype=float)
    n = len(t)
    if n < min_fast_sweeps + 5:
        return None
    dts = np.diff(t)

    # Find contiguous runs where dt <= fast_dt_max_s
    fast_runs: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    for i, d in enumerate(dts):
        if d <= fast_dt_max_s:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and (i - run_start) >= min_fast_sweeps:
                fast_runs.append((run_start, i))
            run_start = None
    if run_start is not None and (len(dts) - run_start) >= min_fast_sweeps:
        fast_runs.append((run_start, len(dts)))

    if not fast_runs:
        return None

    # Take the last fast block; last fast sweep index is fast_end
    _, fast_end = fast_runs[-1]
    rec_start = fast_end + 1
    if rec_start >= n - 3:
        return None

    # Extend through slow sweeps (stop if a new multi-sweep fast block starts)
    rec_end = n
    consec_fast = 0
    for i in range(rec_start, len(dts)):
        if dts[i] < slow_dt_min_s:
            consec_fast += 1
            if consec_fast >= 2 or i == len(dts) - 1:
                rec_end = i - consec_fast + 1
                break
        else:
            consec_fast = 0

    if rec_end - rec_start < 5:
        return None
    return rec_start, rec_end


def fit_recovery_tail(
    stim_times_s: Sequence[float],
    latencies_ms: Sequence[float],
    *,
    valid_mask: Optional[Sequence[bool]] = None,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    robust: bool = True,
    f_scale_ms: float = 1.5,
) -> Optional[RecoveryTailResult]:
    """Fit a 2-exponential free-decay curve to the post-fast-train recovery tail.

    Model: ``L(t) = L_inf + A_fast * exp(-t / tau_fast) + A_slow * exp(-t / tau_slow)``
    where ``t = 0`` is the timestamp of the last fast-train pulse.
    """
    t = np.asarray(stim_times_s, dtype=float)
    lat = np.asarray(latencies_ms, dtype=float)
    valid = np.isfinite(lat) if valid_mask is None else (np.asarray(valid_mask, dtype=bool) & np.isfinite(lat))

    if start_idx is None or end_idx is None:
        detected = detect_post_fast_recovery(t)
        if detected is None:
            return None
        s_idx, e_idx = detected
        if start_idx is not None:
            s_idx = int(start_idx)
        if end_idx is not None:
            e_idx = int(end_idx)
    else:
        s_idx, e_idx = int(start_idx), int(end_idx)

    if e_idx <= s_idx or s_idx < 0 or e_idx > len(t):
        return None

    t0_s = float(t[s_idx - 1]) if s_idx > 0 else float(t[s_idx])
    t_seg = t[s_idx:e_idx] - t0_s
    lat_seg = lat[s_idx:e_idx]
    val_seg = valid[s_idx:e_idx]

    # Include the last fast-train sweep at t=0 if valid, to anchor peak latency
    if s_idx > 0 and valid[s_idx - 1]:
        t_fit_all = np.concatenate([[0.0], t_seg])
        lat_fit_all = np.concatenate([[lat[s_idx - 1]], lat_seg])
        val_fit_all = np.concatenate([[True], val_seg])
    else:
        t_fit_all = t_seg
        lat_fit_all = lat_seg
        val_fit_all = val_seg

    n_valid = int(np.count_nonzero(val_fit_all))
    if n_valid < 6:
        return None

    t_v = t_fit_all[val_fit_all]
    y_v = lat_fit_all[val_fit_all]

    L_inf_init = float(np.percentile(y_v, 10))
    drop_init = max(0.5, float(np.percentile(y_v, 98)) - L_inf_init)

    # x = [L_inf, A_fast, log_tau_fast, A_slow, log_tau_slow]
    x0 = np.array([L_inf_init, 0.5 * drop_init, np.log(15.0), 0.5 * drop_init, np.log(90.0)], dtype=float)
    lb = np.array([max(1e-3, float(np.min(y_v)) * 0.7), 0.0, np.log(1.0), 0.0, np.log(30.0)], dtype=float)
    ub = np.array([float(np.max(y_v)), drop_init * 3.0 + 10.0, np.log(60.0), drop_init * 3.0 + 10.0, np.log(600.0)], dtype=float)
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)

    def _eval(x: np.ndarray, tt: np.ndarray) -> np.ndarray:
        return x[0] + x[1] * np.exp(-tt / np.exp(x[2])) + x[3] * np.exp(-tt / np.exp(x[4]))

    opt = least_squares(
        lambda x: _eval(x, t_v) - y_v,
        x0,
        bounds=(lb, ub),
        loss="soft_l1" if robust else "linear",
        f_scale=f_scale_ms,
        max_nfev=400,
    )

    L_inf = float(opt.x[0])
    A_fast = float(opt.x[1])
    tau_fast = float(np.exp(opt.x[2]))
    A_slow = float(opt.x[3])
    tau_slow = float(np.exp(opt.x[4]))
    total_drop = A_fast + A_slow
    peak_pct = (100.0 * total_drop / L_inf) if L_inf > 1e-9 else 0.0

    def _remaining_frac(tt: float) -> float:
        if total_drop <= 1e-9:
            return 0.0
        return (A_fast * np.exp(-tt / tau_fast) + A_slow * np.exp(-tt / tau_slow)) / total_drop

    # Exact half-recovery time t50 via root finding
    if total_drop <= 1e-6:
        t50 = 0.0
    else:
        hi_t = max(tau_slow * 5.0, 600.0)
        if _remaining_frac(hi_t) < 0.5:
            t50 = float(brentq(lambda tt: _remaining_frac(tt) - 0.5, 0.0, hi_t))
        else:
            t50 = float(hi_t)

    pct_30 = 100.0 * (1.0 - _remaining_frac(30.0))
    pct_60 = 100.0 * (1.0 - _remaining_frac(60.0))
    pct_120 = 100.0 * (1.0 - _remaining_frac(120.0))
    init_rate = (A_fast / tau_fast) + (A_slow / tau_slow)

    L_pred_v = _eval(opt.x, t_v)
    res_v = y_v - L_pred_v
    mae = float(np.mean(np.abs(res_v)))
    rmse = float(np.sqrt(np.mean(res_v ** 2)))
    ss_tot = float(np.sum((y_v - np.mean(y_v)) ** 2))
    r2 = 1.0 - float(np.sum(res_v ** 2)) / ss_tot if ss_tot > 1e-12 else 1.0

    return RecoveryTailResult(
        start_idx=s_idx,
        end_idx=e_idx,
        t0_s=t0_s,
        L_inf_ms=L_inf,
        A_fast_ms=A_fast,
        tau_fast_s=tau_fast,
        A_slow_ms=A_slow,
        tau_slow_s=tau_slow,
        total_drop_ms=total_drop,
        peak_slowing_pct=peak_pct,
        t50_s=t50,
        pct_recovered_30s=pct_30,
        pct_recovered_60s=pct_60,
        pct_recovered_120s=pct_120,
        initial_rate_ms_per_s=init_rate,
        r2=r2,
        mae_ms=mae,
        rmse_ms=rmse,
        n_valid=n_valid,
        t_rec_s=t_fit_all,
        L_pred_ms=_eval(opt.x, t_fit_all),
        success=bool(opt.success),
    )


def detect_prototype_spikes(
    signal: np.ndarray,
    fs_hz: float,
    t_start_s: float,
    stim_times_s: Sequence[float],
    *,
    min_latency_ms: float = 10.0,
    max_latency_ms: float = 450.0,
    next_stim_guard_ms: float = 5.0,
    threshold_std: float = 4.0,
    min_distance_ms: float = 1.5,
    max_peaks_per_sweep: int = 40,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect all prototype candidate spikes across sweeps in a raw signal.

    Uses robust MAD noise estimation and ``scipy.signal.find_peaks`` on ``|x|``
    inside ``[min_latency_ms, max_latency_ms]`` after each stimulus pulse.

    Returns ``(sweep_indices, latencies_ms, amplitudes)`` as 1D arrays.
    """
    sig = np.asarray(signal, dtype=float).ravel()
    stim = np.sort(np.asarray(stim_times_s, dtype=float))
    n_sig = len(sig)
    if n_sig == 0 or len(stim) == 0:
        return np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float)

    # Fast robust noise estimate on strided subsample
    stride = max(1, n_sig // 500_000)
    sub = sig[::stride]
    med = float(np.median(sub))
    mad = float(np.median(np.abs(sub - med)))
    sigma = max(1.4826 * mad, 1e-12)
    height = float(threshold_std) * sigma
    dist_samples = max(1, int(round(min_distance_ms * 1e-3 * fs_hz)))

    lo_off = int(round(min_latency_ms * 1e-3 * fs_hz))
    hi_off = int(round(max_latency_ms * 1e-3 * fs_hz))
    guard_samples = max(1, int(round(next_stim_guard_ms * 1e-3 * fs_hz)))

    all_sw: List[np.ndarray] = []
    all_lat: List[np.ndarray] = []
    all_amp: List[np.ndarray] = []

    for sw_i, st in enumerate(stim):
        base = int(round((float(st) - float(t_start_s)) * fs_hz))
        # Do not cross into the next stimulus pulse (or its pre-stim artifact)
        if sw_i + 1 < len(stim):
            next_base = int(round((float(stim[sw_i + 1]) - float(t_start_s)) * fs_hz))
            max_end = min(base + hi_off, next_base - guard_samples)
        else:
            max_end = base + hi_off

        lo = max(0, base + lo_off)
        hi = min(n_sig, max_end)
        if hi <= lo + dist_samples:
            continue

        seg = np.abs(sig[lo:hi] - med)
        peaks, props = find_peaks(seg, height=height, distance=dist_samples)
        if len(peaks) == 0:
            continue

        heights = props["peak_heights"]
        if len(peaks) > max_peaks_per_sweep:
            top_k = np.argpartition(heights, -max_peaks_per_sweep)[-max_peaks_per_sweep:]
            peaks = peaks[top_k]
            heights = heights[top_k]

        lats = ((lo + peaks - base) / fs_hz) * 1000.0
        all_sw.append(np.full(len(peaks), sw_i, dtype=int))
        all_lat.append(lats)
        all_amp.append(heights)

    if not all_sw:
        return np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float)

    return np.concatenate(all_sw), np.concatenate(all_lat), np.concatenate(all_amp)


def _match_spikes_to_curve(
    spike_sweeps: np.ndarray,
    spike_lats: np.ndarray,
    active_mask: np.ndarray,
    curve_ms: np.ndarray,
    window_ms: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select the single nearest active prototype spike per sweep within ``±window_ms``.

    Returns ``(latencies_per_sweep, valid_per_sweep, matched_spike_indices)``.
    """
    n_sweeps = len(curve_ms)
    lat_grid = np.full(n_sweeps, np.nan, dtype=float)
    valid_grid = np.zeros(n_sweeps, dtype=bool)
    best_dist = np.full(n_sweeps, np.inf, dtype=float)
    best_idx = np.full(n_sweeps, -1, dtype=int)

    act_indices = np.where(active_mask)[0]
    if len(act_indices) == 0:
        return lat_grid, valid_grid, np.array([], dtype=int)

    sw_a = spike_sweeps[act_indices]
    lat_a = spike_lats[act_indices]
    dist_a = np.abs(lat_a - curve_ms[sw_a])
    within = dist_a <= window_ms

    for idx_orig, sw, lv, dv in zip(
        act_indices[within], sw_a[within], lat_a[within], dist_a[within]
    ):
        if dv < best_dist[sw]:
            best_dist[sw] = dv
            lat_grid[sw] = lv
            valid_grid[sw] = True
            best_idx[sw] = idx_orig

    matched_indices = best_idx[valid_grid]
    return lat_grid, valid_grid, matched_indices


def _score_spikes_against_template(
    signal: np.ndarray,
    fs_hz: float,
    t_start_s: float,
    stim_times_s: np.ndarray,
    lat_grid: np.ndarray,
    valid_grid: np.ndarray,
    *,
    half_width_ms: float = 2.0,
) -> Tuple[np.ndarray, float]:
    """Compute per-sweep template correlation for matched spikes."""
    sig = np.asarray(signal, dtype=float).ravel()
    n_sig = len(sig)
    known_times = stim_times_s[valid_grid] + lat_grid[valid_grid] * 1e-3
    tpl, _ = build_unit_template(sig, fs_hz, t_start_s, known_times, half_width_ms=half_width_ms)
    tpl_norm = float(np.linalg.norm(tpl))
    corrs = np.full(len(stim_times_s), np.nan, dtype=float)
    if tpl_norm <= 1e-12:
        return corrs, 0.0

    half_win = len(tpl) // 2
    for sw in np.where(valid_grid)[0]:
        st = float(stim_times_s[sw]) + float(lat_grid[sw]) * 1e-3
        center = int(round((st - float(t_start_s)) * fs_hz))
        lo = center - half_win
        hi = center + half_win + 1
        if lo >= 0 and hi <= n_sig:
            snip = sig[lo:hi]
            snip = snip - float(np.mean(snip))
            snorm = float(np.linalg.norm(snip))
            if snorm > 1e-12:
                corrs[sw] = float(np.dot(snip, tpl) / (snorm * tpl_norm))

    fin = corrs[np.isfinite(corrs)]
    return corrs, float(np.mean(fin)) if len(fin) else 0.0


def discover_fibres_from_spikes(
    stim_times_s: Sequence[float],
    spike_sweeps: Sequence[int],
    spike_latencies_ms: Sequence[float],
    *,
    library: Optional[Sequence[FibreClassPrototype]] = None,
    signal: Optional[np.ndarray] = None,
    fs_hz: Optional[float] = None,
    t_start_s: float = 0.0,
    max_fibres: int = 8,
    bin_width_ms: float = 1.5,
    match_window_ms: float = 4.0,
    peel_window_ms: Optional[float] = None,
    min_sweep_fraction: float = 0.15,
    min_sweeps: int = 25,
    min_template_corr: float = 0.55,
    use_hill: bool = True,
) -> List[DiscoveredFibre]:
    """Discover probable fibres directly from a raw cloud of prototype spikes.

    Uses an ADS-warped Hough transform + iterative matching pursuit:
    1. For each prototype ADS curve ``y_c(t)``, warps every remaining candidate
       spike to its implied resting latency ``L0_hat = L / (1 + y_c(t))``.
    2. Finds the sharpest unique-sweep peak ``(c, L0*)`` across all prototypes.
    3. Collects spikes along ``L0* (1 + y_c(t))``, refines free :class:`ADSParams`
       via :func:`fit_ads_model`, optionally filters by waveform template
       correlation, classifies the fibre, and peels its spikes from the pool.
    """
    stim = np.sort(np.asarray(stim_times_s, dtype=float))
    sw_arr = np.asarray(spike_sweeps, dtype=int)
    lat_arr = np.asarray(spike_latencies_ms, dtype=float)
    n_sweeps = len(stim)
    if n_sweeps < 10 or len(sw_arr) == 0:
        return []

    base_lib = list(default_fibre_library() if library is None else library)
    # Build prototype curve bank: include base prototypes + scaled gain variants
    # so fibres whose slowing sits between class prototypes still collapse cleanly.
    curve_bank: List[Tuple[str, np.ndarray]] = []
    for proto in base_lib:
        scales = (1.0,) if (proto.w1 == 0.0 and proto.w2 == 0.0) else (0.5, 1.0, 1.5)
        for sc in scales:
            p_scaled = ADSParams(
                L0_ms=1.0,
                w1=proto.w1 * sc,
                tau1_s=proto.tau1_s,
                w2=proto.w2 * sc,
                tau2_s=proto.tau2_s,
                sat_k=proto.sat_k,
                hill_p=proto.hill_p,
            )
            _, y_c = simulate_ads(stim, p_scaled)
            curve_bank.append((proto.name, 1.0 + y_c))

    active = np.ones(len(sw_arr), dtype=bool)
    min_required = max(int(min_sweeps), int(round(min_sweep_fraction * n_sweeps)))
    peel_win = float(match_window_ms * 1.25) if peel_window_ms is None else float(peel_window_ms)

    lat_max = float(np.max(lat_arr)) + bin_width_ms * 2.0
    n_bins = max(4, int(np.ceil(lat_max / bin_width_ms)) + 1)
    discovered: List[DiscoveredFibre] = []

    for fibre_idx in range(max_fibres):
        act_idx = np.where(active)[0]
        if len(act_idx) < min_required:
            break

        sw_a = sw_arr[act_idx]
        lat_a = lat_arr[act_idx]

        # ADS-warped Hough search: count unique sweeps in smoothed L0 bins
        best_count = 0.0
        best_L0 = 0.0
        best_factor: Optional[np.ndarray] = None

        for _, factor in curve_bank:
            l0_hat = lat_a / factor[sw_a]
            bins = np.floor(l0_hat / bin_width_ms).astype(int)
            in_range = (bins >= 0) & (bins < n_bins)
            if not np.any(in_range):
                continue
            b_in = bins[in_range]
            s_in = sw_a[in_range]
            # Count unique (bin, sweep) pairs via 1D key
            keys = b_in.astype(np.int64) * n_sweeps + s_in.astype(np.int64)
            uniq_bins = np.unique(keys) // n_sweeps
            counts = np.bincount(uniq_bins, minlength=n_bins).astype(float)
            # 3-bin triangular smoothing handles peaks straddling bin edges
            smooth = counts.copy()
            smooth[1:-1] = 0.5 * counts[:-2] + counts[1:-1] + 0.5 * counts[2:]
            pk_bin = int(np.argmax(smooth))
            # Exact unique-sweep count within [pk_bin-1, pk_bin+1]
            near = (b_in >= pk_bin - 1) & (b_in <= pk_bin + 1)
            uniq_sw_count = float(len(np.unique(s_in[near])))
            if uniq_sw_count > best_count:
                best_count = uniq_sw_count
                best_L0 = float(np.median(l0_hat[in_range][near]))
                best_factor = factor

        if best_factor is None or best_count < min_required:
            break

        seed_curve = best_L0 * best_factor
        lat_grid, valid_grid, _ = _match_spikes_to_curve(
            sw_arr, lat_arr, active, seed_curve, match_window_ms * 1.5
        )
        if int(np.count_nonzero(valid_grid)) < min_required:
            break

        # Refine free ADS parameters on the matched prototype spikes
        fit = fit_ads_model(
            stim,
            lat_grid,
            valid_mask=valid_grid,
            use_saturation=True,
            use_hill=use_hill,
            robust=True,
        )
        lat_grid, valid_grid, _ = _match_spikes_to_curve(
            sw_arr, lat_arr, active, fit.L_pred_ms, match_window_ms
        )

        # Optional waveform template consistency filtering + refit
        mean_corr: Optional[float] = None
        if signal is not None and fs_hz is not None and int(np.count_nonzero(valid_grid)) >= 10:
            corrs, mean_corr = _score_spikes_against_template(
                signal, fs_hz, t_start_s, stim, lat_grid, valid_grid
            )
            tpl_keep = valid_grid & np.isfinite(corrs) & (corrs >= min_template_corr)
            if int(np.count_nonzero(tpl_keep)) >= min_required:
                valid_grid = tpl_keep
                lat_grid = np.where(valid_grid, lat_grid, np.nan)
                fit = fit_ads_model(
                    stim,
                    lat_grid,
                    valid_mask=valid_grid,
                    use_saturation=True,
                    use_hill=use_hill,
                    robust=True,
                )
                _, mean_corr = _score_spikes_against_template(
                    signal, fs_hz, t_start_s, stim, lat_grid, valid_grid
                )

        n_matched = int(np.count_nonzero(valid_grid))
        # Always peel spikes near this curve so we don't spin on a weak/duplicate peak
        peel_mask = active & (np.abs(lat_arr - fit.L_pred_ms[sw_arr]) <= peel_win)
        active[peel_mask] = False

        if n_matched < min_required:
            continue

        ranked = classify_unit(stim, lat_grid, base_lib, valid_mask=valid_grid)
        best_type = ranked[0][0] if ranked else "Unknown"
        rec = fit_recovery_tail(stim, lat_grid, valid_mask=valid_grid, robust=True)
        coverage = float(n_matched) / float(n_sweeps)
        corr_factor = 1.0 if mean_corr is None else max(0.0, mean_corr)
        r2_factor = max(0.0, fit.r2) if np.isfinite(fit.r2) else 0.5
        score = coverage * corr_factor * (0.5 + 0.5 * r2_factor)

        discovered.append(
            DiscoveredFibre(
                fibre_id=len(discovered) + 1,
                params=fit.params,
                fit=fit,
                fibre_type=best_type,
                class_probs=ranked,
                matched_sweeps=np.where(valid_grid)[0],
                matched_latencies_ms=lat_grid[valid_grid],
                coverage_fraction=coverage,
                mean_template_corr=mean_corr,
                recovery_tail=rec,
                score=score,
            )
        )

    discovered.sort(key=lambda f: f.score, reverse=True)
    for i, f in enumerate(discovered, start=1):
        f.fibre_id = i
    return discovered


def _find_stim_and_units(
    h5_path: str | Path,
    *,
    load_signal: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Optional[Tuple[np.ndarray, float, float]]]:
    """Load stimulation event, unit spike events, and optionally primary analog signal."""
    from neo.io import NixIO

    with NixIO(str(h5_path), mode="ro") as io:
        seg = io.read_block().segments[0]

    stim_ev = None
    units: Dict[str, np.ndarray] = {}
    for ev in seg.events:
        name = ev.name or ""
        type_id = str(ev.annotations.get("type_id", ""))
        if type_id == "es" or name == "all_channels":
            stim_ev = ev
        elif name.startswith("unit_") or "fibre_type" in ev.annotations:
            units[name] = np.asarray(ev.times.rescale("s").magnitude, dtype=float)

    if stim_ev is None:
        if not seg.events:
            raise ValueError(f"No events found in {h5_path}")
        stim_ev = max(seg.events, key=lambda e: len(e.times))
        units.pop(stim_ev.name or "", None)

    stim_s = np.asarray(stim_ev.times.rescale("s").magnitude, dtype=float)
    sig_tuple: Optional[Tuple[np.ndarray, float, float]] = None
    if load_signal and seg.analogsignals:
        asig = seg.analogsignals[0]
        sig_tuple = (
            np.asarray(asig.magnitude, dtype=float).ravel(),
            float(asig.sampling_rate.rescale("Hz").magnitude),
            float(asig.t_start.rescale("s").magnitude),
        )
    return stim_s, units, sig_tuple


def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Fit 2-exponential ADS model and infer activity on a SpikeSpy .h5 file."
    )
    parser.add_argument("h5_path", help="Path to NIX .h5 recording")
    parser.add_argument("--unit", default=None, help="Specific unit name (default: all units)")
    parser.add_argument("--max-latency-ms", type=float, default=500.0)
    parser.add_argument("--no-saturation", action="store_true")
    parser.add_argument("--no-hill", action="store_true")
    parser.add_argument("--find-missing", action="store_true", help="Search raw waveform for missing candidate spikes")
    parser.add_argument("--discover", action="store_true", help="Blindly discover probable fibres from all prototype spikes in the raw signal")
    parser.add_argument("--threshold-std", type=float, default=4.0, help="Spike detection threshold (in MAD sigmas) for --discover")
    parser.add_argument("--max-fibres", type=int, default=8, help="Max fibres to discover with --discover")
    parser.add_argument("--search-window-ms", type=float, default=8.0)
    parser.add_argument("--min-corr", type=float, default=0.65)
    parser.add_argument("--plot", default=None, help="Optional path to save diagnostic PNG plot")
    args = parser.parse_args(argv)

    stim_raw, units, sig_tuple = _find_stim_and_units(
        args.h5_path, load_signal=(args.find_missing or args.discover)
    )
    library = default_fibre_library()

    if args.discover:
        if sig_tuple is None:
            raise SystemExit("No analog signal found in recording for --discover.")
        sig_arr, fs_hz, t_start_s = sig_tuple
        stim_s = np.sort(stim_raw)
        sw_idx, sp_lats, _ = detect_prototype_spikes(
            sig_arr,
            fs_hz,
            t_start_s,
            stim_s,
            max_latency_ms=args.max_latency_ms,
            threshold_std=args.threshold_std,
        )
        print(
            f"Detected {len(sw_idx)} prototype spikes across {len(stim_s)} sweeps "
            f"(threshold={args.threshold_std:.1f} MAD)"
        )
        fibres = discover_fibres_from_spikes(
            stim_s,
            sw_idx,
            sp_lats,
            library=library,
            signal=sig_arr,
            fs_hz=fs_hz,
            t_start_s=t_start_s,
            max_fibres=args.max_fibres,
            min_template_corr=args.min_corr,
            use_hill=not args.no_hill,
        )
        print(f"\nDiscovered {len(fibres)} probable fibre(s):")
        for f in fibres:
            p = f.params
            corr_s = f"{f.mean_template_corr:.2f}" if f.mean_template_corr is not None else "n/a"
            rec_s = (
                f", t50={f.recovery_tail.t50_s:.1f}s"
                if (f.recovery_tail is not None and f.recovery_tail.success)
                else ""
            )
            print(
                f"  Fibre #{f.fibre_id} [{f.fibre_type}]: "
                f"L0={p.L0_ms:.2f} ms, sweeps={len(f.matched_sweeps)}/{len(stim_s)} "
                f"({f.coverage_fraction*100:.0f}%), max_slow={f.fit.max_slowing_pct:.1f}%, "
                f"R2={f.fit.r2:.3f}, MAE={f.fit.mae_ms:.2f} ms, corr={corr_s}{rec_s}, score={f.score:.3f}"
            )
        if args.plot:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            t_rel = stim_s - stim_s[0]
            fig, ax = plt.subplots(figsize=(12, 5.5))
            ax.scatter(t_rel[sw_idx], sp_lats, s=3, color="lightgray", alpha=0.5, label="All prototype spikes")
            cmap = plt.get_cmap("tab10")
            for k, f in enumerate(fibres):
                col = cmap(k % 10)
                ax.scatter(
                    t_rel[f.matched_sweeps],
                    f.matched_latencies_ms,
                    s=10,
                    color=col,
                    alpha=0.8,
                    label=f"Fibre #{f.fibre_id}: {f.fibre_type} (L0={f.params.L0_ms:.1f}ms, n={len(f.matched_sweeps)})",
                )
                ax.plot(t_rel, f.fit.L_pred_ms, color=col, lw=1.6)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Latency (ms)")
            ax.set_title(f"Blind ADS Fibre Discovery ({len(fibres)} fibres from {len(sw_idx)} prototype spikes)")
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(args.plot, dpi=150)
            print(f"\nSaved discovery plot to {args.plot}")
        return 0

    if args.unit:
        if args.unit not in units:
            raise SystemExit(f"Unit {args.unit!r} not found. Available: {sorted(units)}")
        units = {args.unit: units[args.unit]}

    plot_records = []

    for uname, sp_times in sorted(units.items()):
        stim_s, lat_ms, valid = extract_unit_latencies(
            stim_raw,
            sp_times,
            max_latency_ms=args.max_latency_ms,
            outlier_mad_k=6.0,
        )
        n_val = int(np.count_nonzero(valid))
        print(f"\n=== {uname} ({n_val}/{len(stim_s)} valid sweeps) ===")
        if n_val < 10:
            print("  Too few valid sweeps to fit.")
            continue

        fit = fit_ads_model(
            stim_s,
            lat_ms,
            valid_mask=valid,
            use_saturation=not args.no_saturation,
            use_hill=not args.no_hill,
            robust=True,
        )
        p = fit.params
        print(
            f"  Fit: L0={p.L0_ms:.2f} ms | w1={p.w1:.5f}, tau1={p.tau1_s:.1f} s | "
            f"w2={p.w2:.5f}, tau2={p.tau2_s:.1f} s | sat_k={p.sat_k:.3f}, hill_p={p.hill_p:.2f}"
        )
        print(
            f"  Metrics: R2={fit.r2:.4f}, MAE={fit.mae_ms:.2f} ms, RMSE={fit.rmse_ms:.2f} ms, "
            f"max_slowing={fit.max_slowing_pct:.1f}%"
        )

        # Held-out test if a 2 Hz block exists (dt <= 0.6 s): fit on 2 Hz+recovery, predict pre-2 Hz
        dts = np.diff(stim_s)
        fast_idx = np.where(dts <= 0.6)[0]
        if len(fast_idx) >= 20 and fast_idx[0] >= 15:
            split = int(fast_idx[0])
            train_mask = valid.copy()
            train_mask[:split] = False
            test_mask = valid.copy()
            test_mask[split:] = False
            if np.count_nonzero(train_mask) >= 20 and np.count_nonzero(test_mask) >= 10:
                cal_fit = fit_ads_model(
                    stim_s,
                    lat_ms,
                    valid_mask=train_mask,
                    use_saturation=not args.no_saturation,
                    use_hill=not args.no_hill,
                    robust=True,
                )
                pred_all, _ = simulate_ads(stim_s, cal_fit.params)
                ho_res = lat_ms[test_mask] - pred_all[test_mask]
                ho_mae = float(np.mean(np.abs(ho_res)))
                ho_rmse = float(np.sqrt(np.mean(ho_res ** 2)))
                print(
                    f"  Held-out (calibrated on 2Hz+recovery -> predicted pre-2Hz ramp): "
                    f"MAE={ho_mae:.2f} ms, RMSE={ho_rmse:.2f} ms"
                )

        ranked = classify_unit(stim_s, lat_ms, library, valid_mask=valid)
        top_str = ", ".join(f"{name}: {prob*100:.0f}% (RMSE {rmse:.1f}ms)" for name, prob, rmse in ranked[:3])
        print(f"  Starter-library class match: {top_str}")

        act = infer_activation(stim_s, lat_ms, fit.params, valid_mask=valid, l1_reg=1.0)
        active_sweeps = np.where(act.delta_n >= 0.5)[0]
        print(
            f"  Inverse activation (l1=1.0): total_extra={act.total_extra_spikes:.1f} spikes "
            f"across {len(active_sweeps)} sweeps (RMSE {act.rmse_ms:.2f} ms)"
        )

        rec = fit_recovery_tail(stim_s, lat_ms, valid_mask=valid, robust=True)
        if rec is not None and rec.success:
            print(
                f"  Post-2Hz recovery tail (n={rec.n_valid}): L_inf={rec.L_inf_ms:.2f} ms, "
                f"drop={rec.total_drop_ms:.1f} ms ({rec.peak_slowing_pct:.1f}%), "
                f"t50={rec.t50_s:.1f} s, tau_fast={rec.tau_fast_s:.1f} s (A={rec.A_fast_ms:.1f} ms), "
                f"tau_slow={rec.tau_slow_s:.1f} s (A={rec.A_slow_ms:.1f} ms)"
            )
            print(
                f"    Recovered: 30s={rec.pct_recovered_30s:.0f}%, 60s={rec.pct_recovered_60s:.0f}%, "
                f"120s={rec.pct_recovered_120s:.0f}% | init_rate={rec.initial_rate_ms_per_s:.2f} ms/s | "
                f"R2={rec.r2:.4f}, MAE={rec.mae_ms:.2f} ms"
            )

        missing_cands: List[MissingSpikeCandidate] = []
        if args.find_missing and sig_tuple is not None:
            sig_arr, fs_hz, t_start_s = sig_tuple
            missing_cands = predict_missing_spikes(
                sig_arr,
                fs_hz,
                t_start_s,
                stim_s,
                lat_ms,
                fit.params,
                valid_mask=valid,
                search_window_ms=args.search_window_ms,
                min_corr=args.min_corr,
            )
            n_missing = int(np.count_nonzero(~valid))
            if missing_cands:
                mean_corr = float(np.mean([c.template_corr for c in missing_cands]))
                print(
                    f"  Missing-spike candidates: found {len(missing_cands)}/{n_missing} "
                    f"(mean template corr={mean_corr:.2f}, window=+/-{args.search_window_ms:.1f} ms)"
                )
            else:
                print(f"  Missing-spike candidates: found 0/{n_missing}")

        plot_records.append((uname, stim_s, lat_ms, valid, fit, act, missing_cands))

    if args.plot and plot_records:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_u = len(plot_records)
        fig, axes = plt.subplots(n_u, 2, figsize=(13, 3.8 * n_u), squeeze=False)
        for row, (uname, stim_s, lat_ms, valid, fit, act, missing_cands) in enumerate(plot_records):
            t_rel = stim_s - stim_s[0]
            ax0, ax1 = axes[row]
            ax0.scatter(t_rel[valid], lat_ms[valid], s=8, alpha=0.6, label="Observed")
            ax0.plot(t_rel, fit.L_pred_ms, color="crimson", lw=1.6, label="ADS forward fit")
            if missing_cands:
                mc_t = np.array([c.stim_time_s - stim_s[0] for c in missing_cands])
                mc_l = np.array([c.candidate_lat_ms for c in missing_cands])
                ax0.scatter(mc_t, mc_l, s=16, marker="^", color="forestgreen", alpha=0.85, label=f"Predicted missing ({len(missing_cands)})")
            ax0.set_title(f"{uname}: R2={fit.r2:.3f}, MAE={fit.mae_ms:.2f} ms (hill_p={fit.params.hill_p:.2f})")
            ax0.set_xlabel("Time (s)")
            ax0.set_ylabel("Latency (ms)")
            ax0.legend(loc="best", fontsize=8)

            ax1.bar(t_rel, act.delta_n, width=max(1.0, (t_rel[-1] - t_rel[0]) / 250.0), color="teal", alpha=0.8)
            ax1.set_title(f"{uname}: Inferred extra spikes (total={act.total_extra_spikes:.1f})")
            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel("Extra spikes (delta_n)")

        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"\nSaved diagnostic plot to {args.plot}")

    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

