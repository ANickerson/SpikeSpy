"""Build a data-driven ADS fibre-class library from a collection of SpikeSpy .h5 files.

Supports both:
- **Supervised mode** (default): groups units by their ``fibre_type`` annotation
  in the NIX .h5 file (or from an optional ``--labels labels.csv`` override).
- **Unsupervised clustering mode** (``--cluster K``): fits every unit, projects
  each unit onto a canonical 0.25 Hz -> 2 Hz -> 0.25 Hz slowing curve, and uses
  Ward hierarchical clustering to discover ``K`` data-driven fibre classes.

Usage examples
--------------
Supervised (reads ``fibre_type`` annotations from all .h5 files in a folder):
    uv run python scripts/build_ads_library.py path/to/h5_folder -o fibre_library.json --plot library.png

Supervised with an external CSV (columns: ``file,unit,fibre_type``):
    uv run python scripts/build_ads_library.py path/to/h5_folder --labels labels.csv -o fibre_library.json

Unsupervised discovery of 4 fibre classes from unlabeled .h5 files:
    uv run python scripts/build_ads_library.py path/to/h5_folder --cluster 4 -o fibre_library.json --plot library.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from spikespy.ads_model import (
    ADSParams,
    FibreClassPrototype,
    build_class_library,
    extract_unit_latencies,
    fit_ads_model,
    fit_recovery_tail,
    save_class_library,
    simulate_ads,
)


@dataclass
class UnitFitRecord:
    file_name: str
    unit_name: str
    fibre_type: str
    n_valid: int
    n_total: int
    params: ADSParams
    r2: float
    mae_ms: float
    rmse_ms: float
    max_slowing_pct: float
    t50_s: Optional[float]
    included: bool
    exclude_reason: str = ""


def _canonical_protocol() -> np.ndarray:
    """Standard 0.25 Hz -> 2 Hz (3 min) -> 0.25 Hz (4 min) schedule for comparing curves."""
    dts = np.concatenate(
        [
            np.full(15, 4.0),   # 0.25 Hz baseline (60 s)
            np.full(360, 0.5),  # 2.0 Hz train (180 s)
            np.full(60, 4.0),   # 0.25 Hz recovery (240 s)
        ]
    )
    return np.concatenate([[0.0], np.cumsum(dts)])


def _collect_h5_files(inputs: Sequence[str], recursive: bool = True) -> List[Path]:
    files: List[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file() and p.suffix.lower() == ".h5":
            files.append(p)
        elif p.is_dir():
            pattern = "**/*.h5" if recursive else "*.h5"
            files.extend(sorted(p.glob(pattern)))
    # Deduplicate preserving order
    seen = set()
    unique: List[Path] = []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            unique.append(f)
    return unique


def _load_labels_csv(path: Optional[str]) -> Dict[Tuple[str, str], str]:
    """Load optional CSV mapping ``(filename_or_stem, unit_name) -> fibre_type``."""
    if not path:
        return {}
    mapping: Dict[Tuple[str, str], str] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            fname = (row.get("file") or row.get("filename") or "").strip()
            uname = (row.get("unit") or row.get("unit_name") or "").strip()
            ftype = (row.get("fibre_type") or row.get("fiber_type") or row.get("class") or "").strip()
            if fname and uname and ftype:
                mapping[(fname, uname)] = ftype
                mapping[(Path(fname).name, uname)] = ftype
                mapping[(Path(fname).stem, uname)] = ftype
    return mapping


def _extract_h5_units(h5_path: Path) -> Tuple[np.ndarray, List[Tuple[str, np.ndarray, str]]]:
    """Read stimulus times and all tracked units + fibre_type annotations from a NIX .h5 file."""
    from neo.io import NixIO

    with NixIO(str(h5_path), mode="ro") as io:
        blk = io.read_block()
        if not blk.segments:
            return np.array([], dtype=float), []
        seg = blk.segments[0]

    stim_ev = None
    unit_evs = []
    for ev in seg.events:
        name = ev.name or ""
        type_id = str(ev.annotations.get("type_id", ""))
        ev_type = str(ev.annotations.get("type", ""))
        if type_id == "es" or name == "all_channels":
            stim_ev = ev
        elif ev_type == "unit" or name.startswith("unit_") or "fibre_type" in ev.annotations:
            unit_evs.append(ev)

    if stim_ev is None:
        if not seg.events:
            return np.array([], dtype=float), []
        stim_ev = max(seg.events, key=lambda e: len(e.times))
        unit_evs = [e for e in unit_evs if e is not stim_ev]

    stim_s = np.asarray(stim_ev.times.rescale("s").magnitude, dtype=float)
    units: List[Tuple[str, np.ndarray, str]] = []
    for ev in unit_evs:
        uname = str(ev.name or "unit")
        ft = str(ev.annotations.get("fibre_type", "") or "").strip()
        times = np.asarray(ev.times.rescale("s").magnitude, dtype=float)
        units.append((uname, times, ft))
    return stim_s, units


def fit_dataset(
    h5_files: Sequence[Path],
    *,
    label_overrides: Optional[Dict[Tuple[str, str], str]] = None,
    min_sweeps: int = 30,
    min_r2: float = 0.70,
    max_mae_ms: float = 5.0,
    max_latency_ms: float = 500.0,
    use_hill: bool = True,
) -> List[UnitFitRecord]:
    """Fit ADS models to every unit across ``h5_files``."""
    overrides = label_overrides or {}
    records: List[UnitFitRecord] = []

    for h5_path in h5_files:
        try:
            stim_raw, units = _extract_h5_units(h5_path)
        except Exception as exc:
            print(f"[WARN] Could not read {h5_path}: {exc}", file=sys.stderr)
            continue

        if len(stim_raw) < min_sweeps or not units:
            continue

        for uname, sp_times, ann_ft in units:
            ftype = (
                overrides.get((h5_path.name, uname))
                or overrides.get((h5_path.stem, uname))
                or ann_ft
            )
            stim_s, lat_ms, valid = extract_unit_latencies(
                stim_raw,
                sp_times,
                max_latency_ms=max_latency_ms,
                outlier_mad_k=6.0,
            )
            n_val = int(np.count_nonzero(valid))
            if n_val < min_sweeps:
                records.append(
                    UnitFitRecord(
                        file_name=h5_path.name,
                        unit_name=uname,
                        fibre_type=ftype,
                        n_valid=n_val,
                        n_total=len(stim_s),
                        params=ADSParams(L0_ms=float(np.nanmedian(lat_ms[valid])) if n_val else 0.0),
                        r2=np.nan,
                        mae_ms=np.nan,
                        rmse_ms=np.nan,
                        max_slowing_pct=0.0,
                        t50_s=None,
                        included=False,
                        exclude_reason=f"n_valid<{min_sweeps}",
                    )
                )
                continue

            fit = fit_ads_model(
                stim_s,
                lat_ms,
                valid_mask=valid,
                use_saturation=True,
                use_hill=use_hill,
                robust=True,
            )
            rec = fit_recovery_tail(stim_s, lat_ms, valid_mask=valid, robust=True)
            t50 = rec.t50_s if (rec is not None and rec.success) else None

            # Flat (A-fibre-like) traces have low variance so R2 is uninformative;
            # accept them if MAE is very small.
            is_flat_good = (fit.max_slowing_pct < 1.5) and (fit.mae_ms <= 1.0)
            passes_quality = fit.success and (fit.mae_ms <= max_mae_ms) and (
                is_flat_good or (np.isfinite(fit.r2) and fit.r2 >= min_r2)
            )
            reason = ""
            if not fit.success:
                reason = "optimizer_failed"
            elif fit.mae_ms > max_mae_ms:
                reason = f"mae>{max_mae_ms:.1f}ms"
            elif not is_flat_good and (not np.isfinite(fit.r2) or fit.r2 < min_r2):
                reason = f"r2<{min_r2:.2f}"

            records.append(
                UnitFitRecord(
                    file_name=h5_path.name,
                    unit_name=uname,
                    fibre_type=ftype,
                    n_valid=n_val,
                    n_total=len(stim_s),
                    params=fit.params,
                    r2=fit.r2,
                    mae_ms=fit.mae_ms,
                    rmse_ms=fit.rmse_ms,
                    max_slowing_pct=fit.max_slowing_pct,
                    t50_s=t50,
                    included=passes_quality,
                    exclude_reason=reason,
                )
            )

    return records


def build_library_from_records(
    records: Sequence[UnitFitRecord],
    *,
    n_clusters: Optional[int] = None,
) -> Tuple[List[FibreClassPrototype], Dict[str, List[UnitFitRecord]]]:
    """Build class prototypes from fitted records (supervised or Ward clustering)."""
    good = [r for r in records if r.included]
    if not good:
        return [], {}

    grouped: Dict[str, List[UnitFitRecord]] = {}

    if n_clusters is not None and n_clusters >= 1:
        k = min(int(n_clusters), len(good))
        if k == 1 or len(good) == 1:
            grouped["Class_1"] = list(good)
        else:
            canon_t = _canonical_protocol()
            curves = np.vstack(
                [simulate_ads(canon_t, r.params)[1] * 100.0 for r in good]
            )
            Z = linkage(curves, method="ward")
            labels = fcluster(Z, t=k, criterion="maxclust")
            # Order clusters by ascending median peak slowing so Class_1 is flattest
            tmp: Dict[int, List[UnitFitRecord]] = {}
            for rec, lbl in zip(good, labels):
                tmp.setdefault(int(lbl), []).append(rec)
            ordered = sorted(
                tmp.values(),
                key=lambda recs: float(np.median([r.max_slowing_pct for r in recs])),
            )
            for idx, recs in enumerate(ordered, start=1):
                cname = f"Class_{idx}"
                for r in recs:
                    if not r.fibre_type:
                        r.fibre_type = cname
                grouped[cname] = recs
    else:
        for r in good:
            if not r.fibre_type:
                continue
            grouped.setdefault(r.fibre_type, []).append(r)

    params_by_class = {c: [r.params for r in recs] for c, recs in grouped.items()}
    library = build_class_library(params_by_class)
    # Set each class's sigma_ms from empirical median RMSE (clamped to [1.0, 5.0] ms)
    for proto in library:
        recs = grouped.get(proto.name, [])
        if recs:
            med_rmse = float(np.median([r.rmse_ms for r in recs if np.isfinite(r.rmse_ms)]))
            proto.sigma_ms = float(np.clip(med_rmse, 1.0, 5.0))
    return library, grouped


def _write_summary_csv(records: Sequence[UnitFitRecord], csv_path: Path) -> None:
    fields = [
        "file_name",
        "unit_name",
        "fibre_type",
        "included",
        "exclude_reason",
        "n_valid",
        "n_total",
        "L0_ms",
        "w1",
        "tau1_s",
        "w2",
        "tau2_s",
        "sat_k",
        "hill_p",
        "max_slowing_pct",
        "t50_s",
        "r2",
        "mae_ms",
        "rmse_ms",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            p = r.params
            w.writerow(
                {
                    "file_name": r.file_name,
                    "unit_name": r.unit_name,
                    "fibre_type": r.fibre_type,
                    "included": r.included,
                    "exclude_reason": r.exclude_reason,
                    "n_valid": r.n_valid,
                    "n_total": r.n_total,
                    "L0_ms": f"{p.L0_ms:.3f}",
                    "w1": f"{p.w1:.6f}",
                    "tau1_s": f"{p.tau1_s:.2f}",
                    "w2": f"{p.w2:.6f}",
                    "tau2_s": f"{p.tau2_s:.2f}",
                    "sat_k": f"{p.sat_k:.4f}",
                    "hill_p": f"{p.hill_p:.3f}",
                    "max_slowing_pct": f"{r.max_slowing_pct:.2f}",
                    "t50_s": f"{r.t50_s:.2f}" if r.t50_s is not None else "",
                    "r2": f"{r.r2:.4f}" if np.isfinite(r.r2) else "",
                    "mae_ms": f"{r.mae_ms:.3f}" if np.isfinite(r.mae_ms) else "",
                    "rmse_ms": f"{r.rmse_ms:.3f}" if np.isfinite(r.rmse_ms) else "",
                }
            )


def _plot_library(
    library: Sequence[FibreClassPrototype],
    grouped: Dict[str, List[UnitFitRecord]],
    plot_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    canon_t = _canonical_protocol()
    fig, ax = plt.subplots(figsize=(10, 5))
    cmap = plt.get_cmap("tab10")

    for idx, proto in enumerate(library):
        col = cmap(idx % 10)
        recs = grouped.get(proto.name, [])
        for r in recs:
            _, y = simulate_ads(canon_t, r.params)
            ax.plot(canon_t, y * 100.0, color=col, alpha=0.22, lw=1.0)
        _, y_proto = simulate_ads(canon_t, proto.to_params(L0_ms=1.0))
        ax.plot(
            canon_t,
            y_proto * 100.0,
            color=col,
            lw=2.5,
            label=f"{proto.name} (n={len(recs)}, peak={np.max(y_proto)*100:.1f}%)",
        )

    ax.axvspan(60.0, 240.0, color="gray", alpha=0.10, label="2 Hz train")
    ax.set_xlabel("Time (s) — canonical 0.25 Hz -> 2 Hz -> 0.25 Hz")
    ax.set_ylabel("Latency Slowing (%)")
    ax.set_title("Data-Driven ADS Fibre Class Prototypes")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a data-driven ADS fibre-class library from SpikeSpy .h5 files."
    )
    parser.add_argument("inputs", nargs="+", help="One or more .h5 files or directories")
    parser.add_argument("-o", "--output", default="fibre_library.json", help="Output JSON library path")
    parser.add_argument("--labels", default=None, help="Optional CSV (file,unit,fibre_type) overriding annotations")
    parser.add_argument("--cluster", type=int, default=None, help="Unsupervised Ward clustering into K classes")
    parser.add_argument("--csv", default=None, help="Optional per-unit fit summary CSV path")
    parser.add_argument("--plot", default=None, help="Optional canonical response-curve plot PNG path")
    parser.add_argument("--min-sweeps", type=int, default=30, help="Minimum valid sweeps per unit")
    parser.add_argument("--min-r2", type=float, default=0.70, help="Minimum R2 for non-flat units")
    parser.add_argument("--max-mae-ms", type=float, default=5.0, help="Maximum MAE (ms) to include a unit")
    parser.add_argument("--max-latency-ms", type=float, default=500.0)
    parser.add_argument("--no-hill", action="store_true")
    parser.add_argument("--no-recursive", action="store_true")
    args = parser.parse_args(argv)

    h5_files = _collect_h5_files(args.inputs, recursive=not args.no_recursive)
    if not h5_files:
        raise SystemExit("No .h5 files found in the provided inputs.")

    print(f"Scanning {len(h5_files)} .h5 file(s)...")
    label_overrides = _load_labels_csv(args.labels)
    records = fit_dataset(
        h5_files,
        label_overrides=label_overrides,
        min_sweeps=args.min_sweeps,
        min_r2=args.min_r2,
        max_mae_ms=args.max_mae_ms,
        max_latency_ms=args.max_latency_ms,
        use_hill=not args.no_hill,
    )

    n_inc = sum(1 for r in records if r.included)
    print(f"Fitted {len(records)} unit(s) total; {n_inc} passed quality filters.")

    library, grouped = build_library_from_records(records, n_clusters=args.cluster)
    if not library:
        if args.cluster is None:
            print(
                "No labeled units passed filters. Either populate `fibre_type` / pass `--labels labels.csv`, "
                "or run with `--cluster K` for unsupervised class discovery."
            )
        else:
            print("No units passed quality filters to build a library.")
        if args.csv:
            _write_summary_csv(records, Path(args.csv))
            print(f"Wrote per-unit summary to {args.csv}")
        return 1

    out_path = Path(args.output)
    save_class_library(library, out_path)
    print(f"\nSaved {len(library)} fibre class prototype(s) to {out_path}:")
    for proto in library:
        recs = grouped.get(proto.name, [])
        t50s = [r.t50_s for r in recs if r.t50_s is not None]
        t50_str = f", med_t50={np.median(t50s):.1f}s" if t50s else ""
        print(
            f"  {proto.name:20s} (n={len(recs):2d}): "
            f"w1={proto.w1:.5f}, tau1={proto.tau1_s:.1f}s, "
            f"w2={proto.w2:.5f}, tau2={proto.tau2_s:.1f}s, "
            f"sat_k={proto.sat_k:.2f}, hill_p={proto.hill_p:.2f}, "
            f"sigma={proto.sigma_ms:.2f}ms{t50_str}"
        )

    if args.csv:
        _write_summary_csv(records, Path(args.csv))
        print(f"Wrote per-unit summary CSV to {args.csv}")
    if args.plot:
        _plot_library(library, grouped, Path(args.plot))
        print(f"Saved prototype curve plot to {args.plot}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
