"""Independent patient-clustered bootstrap verification across Endpoints 1, 2, 3 and BH FDR.

Uses ONLY Python stdlib + numpy + scipy.stats.rankdata (zero imports from
src/pneumoshift/analysis). Recomputes per architecture (densenet121, efficientnet_b0)
using seed=777 and identical patient-cluster resamples across seeds (42, 1337, 2024):
  - Endpoint 1 (Delta AUROC, B=2000): point tol=1e-9, 95% CI tol=0.005
  - Endpoint 2 (Delta Calibration Slope via independent damped Newton-Raphson, B_slope=500):
      point tol=1e-6, 95% CI tol=0.02
  - Endpoint 3 (Delta Sensitivity at NIH-validation tau_sens90, fixed in bootstrap, B=2000):
      point tol=1e-6, 95% CI tol=0.005
Also independently recomputes Benjamini-Hochberg adjusted q-values and alpha=0.05
significance flags across all six p-values read from primary_endpoints.csv (tol=1e-9).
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
DEFAULT_B_SLOPE: int = 500
TOL_POINT_AUROC: float = 1e-9
TOL_POINT_SECONDARY_EP: float = 1e-6
TOL_CI_2000: float = 0.005
TOL_CI_SLOPE: float = 0.02
TOL_BH_Q: float = 1e-9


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


def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically overflow-safe sigmoid in float64 using numpy only."""
    x = np.asarray(z, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(x[pos], 0.0, 500.0)))
    neg = ~pos
    ex = np.exp(np.clip(x[neg], -500.0, 0.0))
    out[neg] = ex / (1.0 + ex)
    return out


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


def select_tau_sens90(y_val: np.ndarray, logits_val: np.ndarray) -> float:
    """Selects max threshold p = sigmoid(z) achieving NIH validation sensitivity >= 0.90."""
    y = np.asarray(y_val, dtype=np.float64)
    p = stable_sigmoid(logits_val)
    p_tot = int(np.sum(y == 1.0))
    if p_tot == 0:
        raise ValueError("Validation split contains zero positives.")
    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    change_idx = np.where(np.diff(p_sorted) != 0.0)[0]
    tier_ends = np.append(change_idx, len(p_sorted) - 1)
    tier_probs = p_sorted[tier_ends]
    cum_tp = np.cumsum(y_sorted)[tier_ends].astype(np.int64)
    elig = np.where(cum_tp * 10 >= 9 * p_tot)[0]
    if len(elig) == 0:
        return float(tier_probs[-1])
    return float(np.max(tier_probs[elig]))


def fit_logistic_slope_nr(
    logits: np.ndarray,
    y_true: np.ndarray,
    weights: Optional[np.ndarray] = None,
    init: Optional[Tuple[float, float]] = None,
    max_iter: int = 50,
    tol: float = 1e-11,
) -> Tuple[float, float]:
    """Independent damped Newton-Raphson solver for logit(P(Y=1)) = a + b*z; returns (a, b)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    w = np.ones_like(z, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    nz = w > 0.0
    if not np.any(nz):
        return float("nan"), float("nan")
    z = z[nz]
    y = y[nz]
    w = w[nz]

    y_pos = float(np.dot(w, y))
    w_tot = float(np.sum(w))
    if y_pos <= 0.0 or y_pos >= w_tot:
        return float("nan"), float("nan")

    z2 = z * z
    if init is None or not (np.isfinite(init[0]) and np.isfinite(init[1])):
        prev = np.clip(y_pos / w_tot, 1e-6, 1.0 - 1e-6)
        a = float(np.log(prev / (1.0 - prev)))
        b = 1.0
    else:
        a, b = float(init[0]), float(init[1])

    def _obj(ca: float, cb: float) -> float:
        u = ca + cb * z
        loss = np.where(u > 0.0, (1.0 - y) * u, -y * u) + np.logaddexp(0.0, -np.abs(u))
        return float(np.dot(w, loss))

    cur_obj = _obj(a, b)
    for _ in range(max_iter):
        u = a + b * z
        p = stable_sigmoid(u)
        r = w * (p - y)
        g0 = float(np.sum(r))
        g1 = float(np.dot(r, z))
        v = w * p * (1.0 - p)
        h00 = float(np.sum(v))
        h01 = float(np.dot(v, z))
        h11 = float(np.dot(v, z2))
        det = h00 * h11 - h01 * h01
        if det <= 1e-18 or not np.isfinite(det):
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        if not (np.isfinite(da) and np.isfinite(db)):
            break
        if abs(da) < tol and abs(db) < tol:
            break

        max_step = max(abs(da), abs(db))
        if max_step > 10.0:
            scale = 10.0 / max_step
            da *= scale
            db *= scale

        step = 1.0
        accepted = False
        while step >= 1e-5:
            na = a - step * da
            nb = b - step * db
            nobj = _obj(na, nb)
            if np.isfinite(nobj) and nobj <= cur_obj + 1e-12 * max(1.0, abs(cur_obj)):
                a, b, cur_obj = na, nb, nobj
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    return float(a), float(b)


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


def recompute_benjamini_hochberg(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> Tuple[List[float], List[bool]]:
    """Independent Benjamini-Hochberg step-up FDR q-values over raw p-values."""
    m = len(p_values)
    if m == 0:
        return [], []
    p_arr = np.clip(np.asarray(p_values, dtype=np.float64), 0.0, 1.0)
    order = np.argsort(p_arr, kind="mergesort")
    sorted_p = p_arr[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = sorted_p * (m / ranks)
    adj_sorted = np.clip(np.minimum.accumulate(raw_q[::-1])[::-1], 0.0, 1.0)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    sig = [bool(q <= alpha) for q in adj]
    return adj.tolist(), sig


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


def _parse_bool(val: str) -> bool:
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"Cannot parse boolean value {val!r}")


def run_bootstrap_crosscheck(
    preds_dir: Path,
    out_dir: Path,
    seed: int = DEFAULT_SEED,
    n_resamples: int = DEFAULT_B,
    n_resamples_slope: int = DEFAULT_B_SLOPE,
    allow_synthetic: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Runs independent bootstrap for Endpoints 1, 2, 3 and BH over primary_endpoints.csv."""
    pdir = Path(preds_dir)
    odir = Path(out_dir)

    with open(odir / "primary_endpoints.csv", "r", encoding="utf-8", newline="") as f:
        pe_list = list(csv.DictReader(f))
    pe_rows = {(r["endpoint_id"], r["architecture"]): r for r in pe_list}

    thresh_csv_path = odir / "thresholds_per_seed.csv"
    thresh_rows: Dict[Tuple[str, int], Dict[str, str]] = {}
    if thresh_csv_path.is_file():
        with open(thresh_csv_path, "r", encoding="utf-8", newline="") as f:
            thresh_rows = {(r["architecture"], int(r["seed"])): r for r in csv.DictReader(f)}

    b_slope = min(int(n_resamples), int(n_resamples_slope))
    if b_slope <= 0:
        raise ValueError(f"n_resamples_slope must be positive, got {n_resamples_slope}")

    ss = np.random.SeedSequence(seed)
    ss_nih, ss_chx = ss.spawn(2)

    checks: List[Dict[str, Any]] = []
    results_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}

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

        # Fixed NIH validation tau_sens90 per seed (computed independently from NIH val .npz if present)
        need_ep3 = ("Endpoint_3_Delta_Sens_tau90", arch) in pe_rows
        tau90_by_seed: Dict[int, float] = {}
        for s in SEEDS:
            val_path = pdir / f"predictions_nih_val_{arch}_{s}.npz"
            if val_path.is_file():
                val_d = _load_cohort_npz(val_path, allow_synthetic=allow_synthetic)
                tau_val = select_tau_sens90(val_d["y_true"], val_d["logits"])
                if (arch, s) in thresh_rows:
                    diff_tau = abs(tau_val - float(thresh_rows[(arch, s)]["tau_sens90"]))
                    checks.append({
                        "name": f"{arch}_{s}.tau_sens90_from_val",
                        "computed": tau_val,
                        "expected": float(thresh_rows[(arch, s)]["tau_sens90"]),
                        "abs_diff": diff_tau,
                        "tolerance": TOL_POINT_SECONDARY_EP,
                        "status": "PASS" if diff_tau <= TOL_POINT_SECONDARY_EP else "FAIL",
                    })
                tau90_by_seed[s] = tau_val
            elif (arch, s) in thresh_rows:
                tau90_by_seed[s] = float(thresh_rows[(arch, s)]["tau_sens90"])
            elif need_ep3:
                raise FileNotFoundError(
                    f"Missing NIH val file {val_path} and no thresholds_per_seed.csv fallback for {arch}_{s}"
                )

        g_nih = int(pat_inv_nih.max()) + 1
        g_chx = int(pat_inv_chx.max()) + 1
        n_img_nih = len(y_nih)
        n_img_chx = len(y_chx)
        idx_all_nih = np.arange(n_img_nih, dtype=np.int32)
        idx_all_chx = np.arange(n_img_chx, dtype=np.int32)

        # Point estimates + precomputed masks/init for Endpoints 1, 2, 3
        need_ep2 = ("Endpoint_2_Delta_Slope", arch) in pe_rows
        ep1_seed_pts: List[float] = []
        ep2_seed_pts: List[float] = []
        ep3_seed_pts: List[float] = []

        nr_init_nih: Dict[int, Tuple[float, float]] = {}
        nr_init_chx: Dict[int, Tuple[float, float]] = {}
        tp_pat_nih: Dict[int, np.ndarray] = {}
        fn_pat_nih: Dict[int, np.ndarray] = {}
        tp_pat_chx: Dict[int, np.ndarray] = {}
        fn_pat_chx: Dict[int, np.ndarray] = {}

        is_pos_nih = y_nih == 1.0
        is_pos_chx = y_chx == 1.0
        n_pos_nih_tot = float(np.sum(is_pos_nih))
        n_pos_chx_tot = float(np.sum(is_pos_chx))

        for s in SEEDS:
            zn = z_nih_by_seed[s]
            zc = z_chx_by_seed[s]

            # Endpoint 1: AUROC
            ep1_seed_pts.append(auroc_rankdata(zn, y_nih) - auroc_rankdata(zc, y_chx))

            # Endpoint 2: Calibration slope (raw logits) via independent Newton-Raphson
            if need_ep2:
                a0_n, b0_n = fit_logistic_slope_nr(zn, y_nih)
                a0_c, b0_c = fit_logistic_slope_nr(zc, y_chx)
                nr_init_nih[s] = (a0_n, b0_n)
                nr_init_chx[s] = (a0_c, b0_c)
                ep2_seed_pts.append(b0_n - b0_c)

            # Endpoint 3: Sensitivity at fixed NIH-val tau_sens90 (patient-aggregated TP/FN counts)
            if need_ep3:
                tau = tau90_by_seed[s]
                pred_n = stable_sigmoid(zn) >= tau
                hit_n = pred_n & is_pos_nih
                miss_n = (~pred_n) & is_pos_nih
                sens_n = float(np.sum(hit_n)) / n_pos_nih_tot

                pred_c = stable_sigmoid(zc) >= tau
                hit_c = pred_c & is_pos_chx
                miss_c = (~pred_c) & is_pos_chx
                sens_c = float(np.sum(hit_c)) / n_pos_chx_tot
                ep3_seed_pts.append(sens_n - sens_c)

                tp_pat_nih[s] = np.bincount(pat_inv_nih[hit_n], minlength=g_nih).astype(np.float64)
                fn_pat_nih[s] = np.bincount(pat_inv_nih[miss_n], minlength=g_nih).astype(np.float64)
                tp_pat_chx[s] = np.bincount(pat_inv_chx[hit_c], minlength=g_chx).astype(np.float64)
                fn_pat_chx[s] = np.bincount(pat_inv_chx[miss_c], minlength=g_chx).astype(np.float64)

        pt_ep1 = float(np.mean(ep1_seed_pts))
        pt_ep2 = float(np.mean(ep2_seed_pts)) if need_ep2 else float("nan")
        pt_ep3 = float(np.mean(ep3_seed_pts)) if need_ep3 else float("nan")

        rng_nih = np.random.default_rng(ss_nih)
        rng_chx = np.random.default_rng(ss_chx)

        boot_ep1 = np.full(n_resamples, np.nan, dtype=np.float64)
        boot_ep2 = np.full(b_slope, np.nan, dtype=np.float64)
        boot_ep3 = np.full(n_resamples, np.nan, dtype=np.float64)

        t0 = time.perf_counter()
        for b in range(n_resamples):
            cw_nih = np.bincount(rng_nih.integers(0, g_nih, size=g_nih), minlength=g_nih)
            cw_chx = np.bincount(rng_chx.integers(0, g_chx, size=g_chx), minlength=g_chx)

            boot_idx_nih = np.repeat(idx_all_nih, cw_nih[pat_inv_nih])
            boot_idx_chx = np.repeat(idx_all_chx, cw_chx[pat_inv_chx])

            yb_nih = y_nih[boot_idx_nih]
            yb_chx = y_chx[boot_idx_chx]

            cw_nih_f = cw_nih.astype(np.float64)
            cw_chx_f = cw_chx.astype(np.float64)

            if need_ep2 and b < b_slope:
                w_img_nih = cw_nih_f[pat_inv_nih]
                w_img_chx = cw_chx_f[pat_inv_chx]

            ep1_b: List[float] = []
            ep2_b: List[float] = []
            ep3_b: List[float] = []

            for s in SEEDS:
                auc_a = auroc_rankdata(z_nih_by_seed[s][boot_idx_nih], yb_nih)
                auc_b = auroc_rankdata(z_chx_by_seed[s][boot_idx_chx], yb_chx)
                ep1_b.append(auc_a - auc_b)

                if need_ep3:
                    tp_n = float(np.dot(cw_nih_f, tp_pat_nih[s]))
                    fn_n = float(np.dot(cw_nih_f, fn_pat_nih[s]))
                    tp_c = float(np.dot(cw_chx_f, tp_pat_chx[s]))
                    fn_c = float(np.dot(cw_chx_f, fn_pat_chx[s]))
                    if (tp_n + fn_n) > 0.0 and (tp_c + fn_c) > 0.0:
                        ep3_b.append((tp_n / (tp_n + fn_n)) - (tp_c / (tp_c + fn_c)))
                    else:
                        ep3_b.append(float("nan"))

                if need_ep2 and b < b_slope:
                    _, sl_n = fit_logistic_slope_nr(z_nih_by_seed[s], y_nih, weights=w_img_nih, init=nr_init_nih[s])
                    _, sl_c = fit_logistic_slope_nr(z_chx_by_seed[s], y_chx, weights=w_img_chx, init=nr_init_chx[s])
                    ep2_b.append(sl_n - sl_c)

            boot_ep1[b] = float(np.mean(ep1_b))
            if need_ep3:
                boot_ep3[b] = float(np.mean(ep3_b))
            if need_ep2 and b < b_slope:
                boot_ep2[b] = float(np.mean(ep2_b))

            if verbose and ((b + 1) % 250 == 0 or (b + 1) == n_resamples):
                elapsed = time.perf_counter() - t0
                slope_tag = f" (slope {min(b + 1, b_slope)}/{b_slope})" if b < b_slope else " (slope done)"
                print(
                    f"[{arch}] bootstrap {b + 1}/{n_resamples}{slope_tag} ({elapsed:.1f}s elapsed)",
                    flush=True,
                )

        endpoint_runs = (
            ("Endpoint_1_Delta_AUROC", pt_ep1, boot_ep1, TOL_POINT_AUROC, TOL_CI_2000),
            ("Endpoint_2_Delta_Slope", pt_ep2, boot_ep2, TOL_POINT_SECONDARY_EP, TOL_CI_SLOPE),
            ("Endpoint_3_Delta_Sens_tau90", pt_ep3, boot_ep3, TOL_POINT_SECONDARY_EP, TOL_CI_2000),
        )
        for ep_id, pt_est, reps, tol_pt, tol_ci in endpoint_runs:
            if (ep_id, arch) not in pe_rows:
                continue
            valid = reps[np.isfinite(reps)]
            ci_lo, ci_hi = (
                [float(x) for x in np.percentile(valid, [2.5, 97.5])]
                if len(valid) > 0
                else [float("nan"), float("nan")]
            )
            p_val = two_sided_pvalue_sec54(valid)

            expected = pe_rows[(ep_id, arch)]
            exp_pt = float(expected["delta_mean"])
            exp_lo = float(expected["delta_ci_lower"])
            exp_hi = float(expected["delta_ci_upper"])
            exp_p = float(expected["p_value_two_sided"])

            for suffix, comp, exp, tol in (
                ("point", pt_est, exp_pt, tol_pt),
                ("ci_lower", ci_lo, exp_lo, tol_ci),
                ("ci_upper", ci_hi, exp_hi, tol_ci),
            ):
                diff = abs(comp - exp)
                checks.append({
                    "name": f"{arch}.{ep_id}.{suffix}",
                    "computed": comp,
                    "expected": exp,
                    "abs_diff": diff,
                    "tolerance": tol,
                    "status": "PASS" if (np.isfinite(diff) and diff <= tol) else "FAIL",
                })

            results_by_key[(ep_id, arch)] = {
                "endpoint_id": ep_id,
                "architecture": arch,
                "n_resamples": int(len(reps)),
                "n_valid": int(len(valid)),
                "point_estimate": pt_est,
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "p_value_two_sided": p_val,
                "expected_point": exp_pt,
                "expected_ci_lower": exp_lo,
                "expected_ci_upper": exp_hi,
                "expected_p_value": exp_p,
            }

    # Independent BH recomputation over all 6 raw primary p-values read from primary_endpoints.csv
    bh_summary: List[Dict[str, Any]] = []
    if pe_list:
        csv_pvals = [float(r["p_value_two_sided"]) for r in pe_list]
        recomp_q, recomp_sig = recompute_benjamini_hochberg(csv_pvals, alpha=0.05)
        for row, rq, rsig in zip(pe_list, recomp_q, recomp_sig):
            ep_id = row["endpoint_id"]
            arch = row["architecture"]
            has_q = "bh_q_value" in row and row["bh_q_value"] != ""
            if has_q:
                exp_q = float(row["bh_q_value"])
                diff_q = abs(rq - exp_q)
                checks.append({
                    "name": f"BH.{arch}.{ep_id}.q_value",
                    "computed": rq,
                    "expected": exp_q,
                    "abs_diff": diff_q,
                    "tolerance": TOL_BH_Q,
                    "status": "PASS" if (np.isfinite(diff_q) and diff_q <= TOL_BH_Q) else "FAIL",
                })
            has_sig = "bh_significant_0_05" in row and row["bh_significant_0_05"] != ""
            if has_sig:
                exp_sig = _parse_bool(row["bh_significant_0_05"])
                checks.append({
                    "name": f"BH.{arch}.{ep_id}.sig_0_05",
                    "computed": float(rsig),
                    "expected": float(exp_sig),
                    "abs_diff": float(rsig != exp_sig),
                    "tolerance": 0.0,
                    "status": "PASS" if rsig == exp_sig else "FAIL",
                })
            bh_summary.append({
                "endpoint_id": ep_id,
                "architecture": arch,
                "csv_p_value": float(row["p_value_two_sided"]),
                "recomputed_bh_q": rq,
                "csv_bh_q": float(row["bh_q_value"]) if has_q else float("nan"),
                "recomputed_sig_0_05": rsig,
            })

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    verdict = "PASS" if n_fail == 0 and len(checks) > 0 else "FAIL"
    return {
        "verdict": verdict,
        "seed": seed,
        "n_resamples": n_resamples,
        "n_resamples_slope": b_slope,
        "total_checks": len(checks),
        "n_pass": len(checks) - n_fail,
        "n_fail": n_fail,
        "checks": checks,
        "by_endpoint": results_by_key,
        "bh_summary": bh_summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent patient-clustered bootstrap verification (Endpoints 1, 2, 3 & BH FDR)."
    )
    parser.add_argument("--preds-dir", required=True, help="Directory with prediction .npz files.")
    parser.add_argument("--out-dir", default="outputs/transfer_oldckpt_real_v1", help="Pipeline CSV directory.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Bootstrap RNG seed (default: 777).")
    parser.add_argument("--B", type=int, default=DEFAULT_B, help="Bootstrap replicates for AUROC/Sens (default: 2000).")
    parser.add_argument("--B-slope", type=int, default=DEFAULT_B_SLOPE, help="Bootstrap replicates for Slope NR fit (default: 500).")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic .npz test fixtures.")
    parser.add_argument("--quiet", action="store_true", help="Suppress iteration progress output.")
    args = parser.parse_args(argv)

    res = run_bootstrap_crosscheck(
        Path(args.preds_dir),
        Path(args.out_dir),
        seed=args.seed,
        n_resamples=args.B,
        n_resamples_slope=args.B_slope,
        allow_synthetic=args.allow_synthetic,
        verbose=not args.quiet,
    )

    print("=" * 84)
    print(f"INDEPENDENT BOOTSTRAP CROSS-CHECK (seed={res['seed']}, B={res['n_resamples']}, B_slope={res['n_resamples_slope']})")
    print("-" * 84)
    for (ep_id, arch), vals in res["by_endpoint"].items():
        print(
            f"[{arch} | {ep_id}] B={vals['n_resamples']}: delta={vals['point_estimate']:.8f} "
            f"(95% CI [{vals['ci_lower']:.6f}, {vals['ci_upper']:.6f}]), p={vals['p_value_two_sided']:.6g} "
            f"| expected={vals['expected_point']:.8f} [{vals['expected_ci_lower']:.6f}, {vals['expected_ci_upper']:.6f}], p={vals['expected_p_value']:.6g}"
        )
    print("-" * 84)
    print("BH RECOMPUTATION OVER 6 p-VALUES FROM primary_endpoints.csv:")
    for bh in res["bh_summary"]:
        print(
            f"  [{bh['architecture']} | {bh['endpoint_id']}] csv_p={bh['csv_p_value']:.8g} -> "
            f"recomputed_q={bh['recomputed_bh_q']:.8g} (csv_q={bh['csv_bh_q']:.8g}, sig_0_05={bh['recomputed_sig_0_05']})"
        )
    print("-" * 84)
    for chk in res["checks"]:
        print(
            f"[{chk['status']}] {chk['name']}: computed={chk['computed']:.10f} "
            f"expected={chk['expected']:.10f} diff={chk['abs_diff']:.2e} (tol={chk['tolerance']:.0e})"
        )
    print("=" * 84)
    print(f"OVERALL VERDICT: {res['verdict']} ({res['n_pass']}/{res['total_checks']} passed, {res['n_fail']} failed)")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
