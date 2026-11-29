"""Independent patient-clustered bootstrap verification (numpy + scipy.stats.rankdata only).

Zero imports from src/pneumoshift/analysis.
Recomputes the three-seed-mean Delta AUROC (NIH test minus CheXpert) for each architecture
using seed=777 and B=2000 independent patient-cluster resamples per cohort, replaying identical
cluster resample indices across all seeds (42, 1337, 2024). Reports point estimates, percentile
95% CIs, and Section 5.4 two-sided p-values, comparing against primary_endpoints.csv
(point tolerance 1e-9, CI limit tolerance 0.005).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata


ARCHITECTURES: Tuple[str, ...] = ("densenet121", "efficientnet_b0")
SEEDS: Tuple[int, ...] = (42, 1337, 2024)
PNEU_COL_IDX: int = 5
DEFAULT_SEED: int = 777
DEFAULT_B: int = 2000
TOL_POINT: float = 1e-9
TOL_CI: float = 0.005


def _scalar_str(arr: Any) -> str:
    if isinstance(arr, np.ndarray):
        arr = arr.item() if arr.ndim == 0 else arr.flat[0]
    if isinstance(arr, bytes):
        return arr.decode("utf-8", "replace").strip()
    return str(arr).strip()


def _scalar_int(arr: Any) -> int:
    if isinstance(arr, np.ndarray):
        return int(arr.item() if arr.ndim == 0 else arr.flat[0])
    return int(arr)


def _extract_logits_1d(zf: Any, fname: str) -> np.ndarray:
    key = "y_logits" if "y_logits" in zf.files else ("logits" if "logits" in zf.files else None)
    if key is None:
        raise ValueError(f"{fname}: missing 'y_logits' or 'logits'")
    raw = np.asarray(zf[key], dtype=np.float64)
    pidx = _scalar_int(zf["pneumonia_col_idx"]) if "pneumonia_col_idx" in zf.files else PNEU_COL_IDX
    if raw.ndim == 2:
        z = raw[:, pidx].copy()
    elif raw.ndim == 1:
        z = raw.copy()
    else:
        raise ValueError(f"{fname}: unsupported logits ndim={raw.ndim}")
    if not np.isfinite(z).all():
        raise ValueError(f"{fname}: non-finite logits detected")
    return z


def _extract_patient_ids(zf: Any, fname: str) -> np.ndarray:
    if "patient_ids" not in zf.files:
        raise ValueError(f"{fname}: missing 'patient_ids'")
    pids = np.asarray(zf["patient_ids"])
    if pids.dtype.kind == "S":
        pids = pids.astype(str)
    return pids


def _extract_binary_y(zf: Any, fname: str) -> np.ndarray:
    for rkey in ("raw_pneumonia", "raw_pneumonia_label"):
        if rkey in zf.files:
            raw = np.asarray(zf[rkey], dtype=np.float64)
            return np.where(raw == 1.0, 1.0, 0.0)
    for ykey in ("y_true", "ground_truth", "y_true_u_zeros"):
        if ykey in zf.files:
            yt = np.asarray(zf[ykey], dtype=np.float64)
            return (yt[:, PNEU_COL_IDX] if yt.ndim == 2 else yt).copy()
    raise ValueError(f"{fname}: missing ground truth / raw_pneumonia")


def _load_cohort_npz(path: Path, allow_synthetic: bool = False) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as zf:
        if "data_source" in zf.files and not allow_synthetic:
            ds = _scalar_str(zf["data_source"])
            if ds != "real_inference":
                raise ValueError(f"{path.name}: unexpected data_source={ds!r}")
        return {
            "logits": _extract_logits_1d(zf, path.name),
            "y_true": _extract_binary_y(zf, path.name),
            "patient_ids": _extract_patient_ids(zf, path.name),
        }


def auroc_rankdata(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Computes AUROC using scipy.stats.rankdata average midranks."""
    y = np.asarray(y_true, dtype=np.float64)
    z = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1.0))
    n_neg = int(np.sum(y == 0.0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(z, method="average")
    sum_pos_ranks = float(np.sum(ranks[y == 1.0]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def two_sided_pvalue_sec54(boot_diffs: np.ndarray) -> float:
    """Section 5.4 two-sided continuity-corrected bootstrap p-value."""
    arr = np.asarray(boot_diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    b = len(arr)
    if b == 0:
        return float("nan")
    p_le = (1.0 + float(np.sum(arr <= 0.0))) / (b + 1.0)
    p_ge = (1.0 + float(np.sum(arr >= 0.0))) / (b + 1.0)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def _align_cohort_records(
    seed_dicts: Dict[int, Dict[str, Any]],
    cohort_name: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
    """Checks y_true and patient_ids alignment across seeds and maps patients to 0..G-1."""
    ref_seed = SEEDS[0]
    y_ref = seed_dicts[ref_seed]["y_true"]
    p_ref = seed_dicts[ref_seed]["patient_ids"]
    logits_by_seed: Dict[int, np.ndarray] = {}
    for s in SEEDS:
        sd = seed_dicts[s]
        if len(sd["y_true"]) != len(y_ref) or not np.array_equal(sd["y_true"], y_ref):
            raise ValueError(f"{cohort_name} seed {s}: y_true mismatch across seeds")
        if len(sd["patient_ids"]) != len(p_ref) or not np.array_equal(sd["patient_ids"], p_ref):
            raise ValueError(f"{cohort_name} seed {s}: patient_ids mismatch across seeds")
        logits_by_seed[s] = sd["logits"]
    _, pat_inv = np.unique(p_ref, return_inverse=True)
    return y_ref, pat_inv, logits_by_seed


def run_bootstrap_crosscheck(
    preds_dir: Path,
    out_dir: Path,
    seed: int = DEFAULT_SEED,
    n_resamples: int = DEFAULT_B,
    allow_synthetic: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Runs independent patient-clustered bootstrap and checks primary_endpoints.csv."""
    pdir = Path(preds_dir)
    odir = Path(out_dir)

    with open(odir / "primary_endpoints.csv", "r", encoding="utf-8", newline="") as f:
        pe_rows = {
            (r["endpoint_id"], r["architecture"]): r
            for r in csv.DictReader(f)
        }

    ss = np.random.SeedSequence(seed)
    ss_nih, ss_chx = ss.spawn(2)

    checks: List[Dict[str, Any]] = []
    results_by_arch: Dict[str, Dict[str, Any]] = {}

    for arch in ARCHITECTURES:
        nih_raw = {
            s: _load_cohort_npz(pdir / f"predictions_nih_test_{arch}_{s}.npz", allow_synthetic=allow_synthetic)
            for s in SEEDS
        }
        chx_raw = {
            s: _load_cohort_npz(pdir / f"predictions_chexpert_frontal_{arch}_{s}.npz", allow_synthetic=allow_synthetic)
            for s in SEEDS
        }
        y_nih, pat_inv_nih, z_nih_by_seed = _align_cohort_records(nih_raw, f"nih_test/{arch}")
        y_chx, pat_inv_chx, z_chx_by_seed = _align_cohort_records(chx_raw, f"chexpert/{arch}")

        g_nih = int(pat_inv_nih.max()) + 1
        g_chx = int(pat_inv_chx.max()) + 1
        n_img_nih = len(y_nih)
        n_img_chx = len(y_chx)
        idx_all_nih = np.arange(n_img_nih, dtype=np.int32)
        idx_all_chx = np.arange(n_img_chx, dtype=np.int32)

        # Point estimates (three-seed mean Delta AUROC)
        point_deltas = [
            auroc_rankdata(z_nih_by_seed[s], y_nih) - auroc_rankdata(z_chx_by_seed[s], y_chx)
            for s in SEEDS
        ]
        point_mean = float(np.mean(point_deltas))

        # Replay identical independent cohort patient-cluster resamples across the 3 seeds
        rng_nih = np.random.default_rng(ss_nih)
        rng_chx = np.random.default_rng(ss_chx)
        boot_mean_deltas = np.full(n_resamples, np.nan, dtype=np.float64)

        t0 = time.perf_counter()
        for b in range(n_resamples):
            cw_nih = np.bincount(rng_nih.integers(0, g_nih, size=g_nih), minlength=g_nih)
            cw_chx = np.bincount(rng_chx.integers(0, g_chx, size=g_chx), minlength=g_chx)

            boot_idx_nih = np.repeat(idx_all_nih, cw_nih[pat_inv_nih])
            boot_idx_chx = np.repeat(idx_all_chx, cw_chx[pat_inv_chx])

            yb_nih = y_nih[boot_idx_nih]
            yb_chx = y_chx[boot_idx_chx]

            seed_deltas_b = []
            for s in SEEDS:
                auc_a = auroc_rankdata(z_nih_by_seed[s][boot_idx_nih], yb_nih)
                auc_b = auroc_rankdata(z_chx_by_seed[s][boot_idx_chx], yb_chx)
                seed_deltas_b.append(auc_a - auc_b)
            boot_mean_deltas[b] = float(np.mean(seed_deltas_b))

            if verbose and ((b + 1) % 250 == 0 or (b + 1) == n_resamples):
                elapsed = time.perf_counter() - t0
                print(
                    f"[{arch}] bootstrap {b + 1}/{n_resamples} ({elapsed:.1f}s elapsed)",
                    flush=True,
                )

        valid = boot_mean_deltas[np.isfinite(boot_mean_deltas)]
        if len(valid) == 0:
            ci_lo, ci_hi, p_val = float("nan"), float("nan"), float("nan")
        else:
            ci_lo, ci_hi = [float(x) for x in np.percentile(valid, [2.5, 97.5])]
            p_val = two_sided_pvalue_sec54(valid)

        expected = pe_rows[("Endpoint_1_Delta_AUROC", arch)]
        exp_point = float(expected["delta_mean"])
        exp_lo = float(expected["delta_ci_lower"])
        exp_hi = float(expected["delta_ci_upper"])
        exp_p = float(expected["p_value_two_sided"])

        for metric_name, comp, exp, tol in (
            ("delta_auroc_point", point_mean, exp_point, TOL_POINT),
            ("delta_auroc_ci_lower", ci_lo, exp_lo, TOL_CI),
            ("delta_auroc_ci_upper", ci_hi, exp_hi, TOL_CI),
        ):
            diff = abs(comp - exp)
            ok = bool(np.isfinite(diff) and diff <= tol)
            checks.append({
                "name": f"{arch}.{metric_name}",
                "computed": comp,
                "expected": exp,
                "abs_diff": diff,
                "tolerance": tol,
                "status": "PASS" if ok else "FAIL",
            })

        results_by_arch[arch] = {
            "point_estimate": point_mean,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "p_value_two_sided": p_val,
            "n_valid": int(len(valid)),
            "expected_point": exp_point,
            "expected_ci_lower": exp_lo,
            "expected_ci_upper": exp_hi,
            "expected_p_value": exp_p,
        }

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    verdict = "PASS" if n_fail == 0 and len(checks) > 0 else "FAIL"
    return {
        "verdict": verdict,
        "seed": seed,
        "n_resamples": n_resamples,
        "total_checks": len(checks),
        "n_pass": len(checks) - n_fail,
        "n_fail": n_fail,
        "checks": checks,
        "by_architecture": results_by_arch,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent patient-clustered bootstrap verification (numpy + scipy.stats.rankdata only)."
    )
    parser.add_argument("--preds-dir", required=True, help="Directory with prediction .npz files.")
    parser.add_argument("--out-dir", default="outputs/transfer_oldckpt_real_v1", help="Pipeline CSV directory.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Bootstrap RNG seed (default: 777).")
    parser.add_argument("--B", type=int, default=DEFAULT_B, help="Bootstrap replicates (default: 2000).")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic .npz test fixtures.")
    parser.add_argument("--quiet", action="store_true", help="Suppress iteration progress output.")
    args = parser.parse_args(argv)

    res = run_bootstrap_crosscheck(
        Path(args.preds_dir),
        Path(args.out_dir),
        seed=args.seed,
        n_resamples=args.B,
        allow_synthetic=args.allow_synthetic,
        verbose=not args.quiet,
    )

    print("=" * 76)
    print(f"INDEPENDENT BOOTSTRAP CROSS-CHECK (seed={res['seed']}, B={res['n_resamples']})")
    print("-" * 76)
    for arch, vals in res["by_architecture"].items():
        print(
            f"[{arch}] delta_auroc={vals['point_estimate']:.9f} "
            f"(95% CI [{vals['ci_lower']:.6f}, {vals['ci_upper']:.6f}]), "
            f"p_two_sided={vals['p_value_two_sided']:.6g} "
            f"| expected={vals['expected_point']:.9f} "
            f"[{vals['expected_ci_lower']:.6f}, {vals['expected_ci_upper']:.6f}], "
            f"p={vals['expected_p_value']:.6g}"
        )
    print("-" * 76)
    for chk in res["checks"]:
        print(
            f"[{chk['status']}] {chk['name']}: computed={chk['computed']:.12f} "
            f"expected={chk['expected']:.12f} diff={chk['abs_diff']:.2e} (tol={chk['tolerance']:.0e})"
        )
    print("=" * 76)
    print(f"OVERALL VERDICT: {res['verdict']} ({res['n_pass']}/{res['total_checks']} passed, {res['n_fail']} failed)")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
