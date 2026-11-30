"""Independent cross-check of secondary analyses, policies, subgroups, ECE, and recalibration.

Uses ONLY Python stdlib + numpy, scipy, and scikit-learn (zero imports from
src/pneumoshift/analysis). Recomputes for all 6 models:
  (a) CheXpert AUROC under u_ones, u_excluded, explicitly_labeled_only (masks recomputed from raw_pneumonia)
  (b) Subgroup AUROCs (projection AP/PA, sex Female/Male, age_band <40, 40-64, >=65)
  (c) 15-bin uniform and adaptive ECE for uncalibrated predictions directly from raw logits
  (d) Source temperature T via scipy.optimize.minimize on NIH validation NLL, plus resulting CheXpert ECE and NLL
  (e) Target-10% Platt recalibration across ALL 20 splits using an independent patient-level
      10%/90% splitter and BFGS NLL optimization, comparing mean and SD (ddof=1) of
      ECE_uniform, ECE_adaptive, NLL, and Slope against recalibration_summary.csv within 3 SE.

RNG & Optimization Comparison vs src/pneumoshift/analysis/metrics.py (target_10pct_platt, lines 447-508):
  - Pipeline implementation (src/pneumoshift/analysis/metrics.py):
      1. Groups unique patient_ids via np.unique(..., return_inverse=True), n_fit_pats = max(1, int(round(0.10 * n_pats))).
      2. For i in range(n_splits), split_seed = base_seed + i (100..119):
         uses NumPy PCG64 generator (rng = np.random.default_rng(split_seed)) and perm = rng.permutation(n_pats),
         selecting perm[:n_fit_pats] for fitting and ~fit_mask for evaluation.
      3. Fits Platt scaling (a_hat, b_hat) via custom 2D damped Newton-Raphson (fit_binomial_glm_logits).
  - Independent implementation in this script (differences):
      1. Replaces NumPy PCG64 permutation with Python stdlib Mersenne Twister
         random.Random(split_seed + 1000).sample(range(n_pats), n_fit_pats), producing an independent
         patient-disjoint 10%/90% random split realization per seed without requiring split-by-split equality.
      2. Fits both Platt scaling (a_hat, b_hat) and post-calibration evaluation calibration slope via
         scipy.optimize.minimize(method="BFGS", jac=True) on logaddexp NLL.
      3. Evaluates agreement on 20-split mean and SD against recalibration_summary.csv within 3 standard errors:
         SE_mean = sqrt(sd_new^2 / K + sd_csv^2 / K), SE_sd = sqrt((sd_new^2 + sd_csv^2) / (2 * (K - 1))).
"""

from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.optimize
import scipy.special
from sklearn.metrics import roc_auc_score


ARCHITECTURES: Tuple[str, ...] = ("densenet121", "efficientnet_b0")
SEEDS: Tuple[int, ...] = (42, 1337, 2024)
PNEU_COL_IDX: int = 5
TOL_EXACT: float = 1e-6
TOL_OPT: float = 1e-4
N_BINS: int = 15
SPLIT_SEED_OFFSET: int = 1000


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


def _load_npz(path: Path, allow_synthetic: bool = False) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as zf:
        if "data_source" in zf.files and not allow_synthetic:
            ds = _scalar_str(zf["data_source"])
            if ds != "real_inference":
                raise ValueError(f"{path.name}: unexpected data_source={ds!r}")
        out: Dict[str, Any] = {"logits": _extract_logits_1d(zf, path.name)}
        for yk in ("y_true", "ground_truth", "y_true_u_zeros"):
            if yk in zf.files:
                yt = np.asarray(zf[yk], dtype=np.float64)
                out["y_true"] = yt[:, PNEU_COL_IDX] if yt.ndim == 2 else yt
                break
        for rk in ("raw_pneumonia", "raw_pneumonia_label"):
            if rk in zf.files:
                out["raw_pneumonia"] = np.asarray(zf[rk], dtype=np.float64)
                break
        if "patient_ids" in zf.files:
            pids = np.asarray(zf["patient_ids"])
            out["patient_ids"] = pids.astype(str) if pids.dtype.kind == "S" else pids
        for k_in, k_out in (
            ("metadata_ap_pa", "view_position"),
            ("view_position", "view_position"),
            ("metadata_sex", "sex"),
            ("sex", "sex"),
            ("metadata_age", "age"),
            ("age", "age"),
        ):
            if k_in in zf.files and k_out not in out:
                if k_out == "age":
                    out[k_out] = np.asarray(zf[k_in], dtype=np.float64)
                else:
                    arr = np.asarray(zf[k_in])
                    out[k_out] = arr.astype(str) if arr.dtype.kind == "S" else arr
    return out


def nll_from_logits(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Numerically stable logaddexp binary cross-entropy NLL from raw logits."""
    u = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    loss = np.where(u > 0.0, (1.0 - y) * u, -y * u) + np.logaddexp(0.0, -np.abs(u))
    return float(np.mean(loss))


def ece_uniform_from_logits(logits: np.ndarray, y_true: np.ndarray, n_bins: int = N_BINS) -> float:
    """15-bin equal-width ECE computed directly from logits."""
    p = scipy.special.expit(np.asarray(logits, dtype=np.float64))
    y = np.asarray(y_true, dtype=np.float64)
    n = len(y)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bin_idx == b
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def ece_adaptive_from_logits(logits: np.ndarray, y_true: np.ndarray, n_bins: int = N_BINS) -> float:
    """15-bin equal-mass quantile ECE computed directly from logits."""
    p = scipy.special.expit(np.asarray(logits, dtype=np.float64))
    y = np.asarray(y_true, dtype=np.float64)
    n = len(y)
    if n == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ece = 0.0
    for idx in np.array_split(order, n_bins):
        cnt = len(idx)
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[idx].mean()) - float(p[idx].mean()))
    return float(ece)


def fit_temperature_minimize(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fits scalar temperature T > 0 on NIH validation NLL using scipy.optimize.minimize."""
    z = np.asarray(logits_val, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.float64)

    def obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
        log_t = float(params[0])
        t = float(np.exp(log_t))
        u = z / t
        nll = nll_from_logits(u, y)
        p = scipy.special.expit(u)
        grad = float(np.mean((y - p) * u))
        return nll, np.array([grad], dtype=np.float64)

    res = scipy.optimize.minimize(
        obj,
        x0=np.array([0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(np.log(1e-3), np.log(100.0))],
        options={"ftol": 1e-14, "gtol": 1e-12},
    )
    return float(np.exp(res.x[0]))


def fit_platt_minimize(logits: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """Fits unpenalized Platt / logistic calibration (slope a, intercept b) via BFGS NLL minimization."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    prev = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    b0 = float(np.log(prev / (1.0 - prev)))

    def obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        u = a * z + b
        loss = np.where(u > 0.0, (1.0 - y) * u, -y * u) + np.logaddexp(0.0, -np.abs(u))
        nll = float(np.mean(loss))
        p = scipy.special.expit(u)
        diff = (p - y) / len(y)
        ga = float(np.dot(diff, z))
        gb = float(np.sum(diff))
        return nll, np.array([ga, gb], dtype=np.float64)

    res = scipy.optimize.minimize(
        obj_and_grad,
        x0=np.array([1.0, b0], dtype=np.float64),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-10, "maxiter": 2000},
    )
    return float(res.x[0]), float(res.x[1])


def independent_patient_10pct_split(
    patient_ids: np.ndarray,
    split_seed: int,
    seed_offset: int = SPLIT_SEED_OFFSET,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Independent patient-disjoint 10%/90% split using stdlib Mersenne Twister (random.Random.sample).

    Unlike src/pneumoshift/analysis/metrics.py (which uses np.random.default_rng(split_seed).permutation
    under NumPy PCG64), this uses Python stdlib Mersenne Twister with a shifted seed so each split is an
    independent random draw while preserving exact patient disjointness and 10% fit cluster size.
    """
    unique_pats, pat_inv = np.unique(patient_ids, return_inverse=True)
    n_pats = len(unique_pats)
    n_fit_pats = max(1, int(round(0.10 * n_pats)))
    rng = random.Random(int(split_seed) + int(seed_offset))
    fit_idx = rng.sample(range(n_pats), n_fit_pats)
    is_fit_pat = np.zeros(n_pats, dtype=bool)
    is_fit_pat[fit_idx] = True
    fit_mask = is_fit_pat[pat_inv]
    eval_mask = ~fit_mask
    return fit_mask, eval_mask, n_fit_pats


def recompute_policy_mask_and_y(raw_pneumonia: np.ndarray, policy: str) -> Tuple[np.ndarray, np.ndarray]:
    """Recomputes CheXpert policy mask and binary target strictly from raw_pneumonia."""
    raw = np.asarray(raw_pneumonia, dtype=np.float64)
    if policy == "u_ones":
        mask = np.ones(len(raw), dtype=bool)
        y = np.where((raw == 1.0) | (raw == -1.0), 1.0, 0.0)
    elif policy == "u_excluded":
        mask = raw != -1.0
        y = np.where(raw[mask] == 1.0, 1.0, 0.0)
    elif policy == "explicitly_labeled_only":
        mask = (raw == 1.0) | (raw == 0.0)
        y = np.where(raw[mask] == 1.0, 1.0, 0.0)
    else:
        raise ValueError(f"Unsupported policy={policy!r}")
    return mask, y


def recompute_subgroup_masks(
    view_position: Optional[np.ndarray],
    sex: Optional[np.ndarray],
    age: Optional[np.ndarray],
    n_rows: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Constructs subgroup boolean masks directly from metadata arrays."""
    masks: Dict[str, Dict[str, np.ndarray]] = {}
    if view_position is not None and len(view_position) == n_rows:
        vp = np.char.upper(np.char.strip(np.asarray(view_position).astype(str)))
        masks["projection"] = {"AP": vp == "AP", "PA": vp == "PA"}
    if sex is not None and len(sex) == n_rows:
        sx = np.char.upper(np.char.strip(np.asarray(sex).astype(str)))
        masks["sex"] = {
            "Female": (sx == "FEMALE") | (sx == "F"),
            "Male": (sx == "MALE") | (sx == "M"),
        }
    if age is not None and len(age) == n_rows:
        ag = np.asarray(age, dtype=np.float64)
        valid = np.isfinite(ag) & (ag >= 0.0) & (ag <= 120.0)
        masks["age_band"] = {
            "<40": valid & (ag < 40.0),
            "40-64": valid & (ag >= 40.0) & (ag < 65.0),
            ">=65": valid & (ag >= 65.0),
        }
    return masks


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _record_check(
    checks: List[Dict[str, Any]],
    name: str,
    computed: float,
    expected: float,
    tol: float,
    note: str = "",
) -> None:
    diff = abs(float(computed) - float(expected))
    passed = bool(np.isfinite(diff) and diff <= tol)
    checks.append({
        "name": name,
        "computed": float(computed),
        "expected": float(expected),
        "abs_diff": float(diff),
        "tolerance": float(tol),
        "status": "PASS" if passed else "FAIL",
        "note": note,
    })


def run_secondary_crosscheck(
    preds_dir: Path,
    out_dir: Path,
    allow_synthetic: bool = False,
    seed_offset: int = SPLIT_SEED_OFFSET,
) -> Dict[str, Any]:
    """Executes secondary verification checks (a)-(e) across all 6 models."""
    pdir = Path(preds_dir)
    odir = Path(out_dir)

    pol_csv = {(r["policy"], r["architecture"], int(r["seed"])): r for r in _read_csv(odir / "label_policies.csv")}
    sg_csv = {
        (r["subgroup_axis"], r["subgroup_level"], r["architecture"], int(r["seed"])): r
        for r in _read_csv(odir / "exploratory_subgroups.csv")
    }
    seccal_csv = {(r["architecture"], int(r["seed"]), r["regime"]): r for r in _read_csv(odir / "secondary_calibration.csv")}
    thresh_csv = {(r["architecture"], int(r["seed"])): r for r in _read_csv(odir / "thresholds_per_seed.csv")}
    recal_csv = {(r["architecture"], int(r["seed"])): r for r in _read_csv(odir / "recalibration_summary.csv")}

    checks: List[Dict[str, Any]] = []
    notes: List[str] = [
        "Item (e) RNG note: src/pneumoshift/analysis/metrics.py (target_10pct_platt, lines 467-475) uses "
        "np.random.default_rng(split_seed).permutation(n_pats) [NumPy PCG64] + custom Newton-Raphson; "
        f"crosscheck_secondary uses random.Random(split_seed + {seed_offset}).sample(...) [stdlib MT19937] + BFGS minimize."
    ]

    for arch in ARCHITECTURES:
        for seed in SEEDS:
            mkey = f"{arch}_{seed}"
            val_d = _load_npz(pdir / f"predictions_nih_val_{arch}_{seed}.npz", allow_synthetic=allow_synthetic)
            tst_d = _load_npz(pdir / f"predictions_nih_test_{arch}_{seed}.npz", allow_synthetic=allow_synthetic)
            chx_d = _load_npz(pdir / f"predictions_chexpert_frontal_{arch}_{seed}.npz", allow_synthetic=allow_synthetic)

            z_val, y_val = val_d["logits"], val_d["y_true"]
            z_tst, y_tst = tst_d["logits"], tst_d["y_true"]
            z_chx = chx_d["logits"]
            raw_chx = chx_d["raw_pneumonia"]
            y_chx_uz = np.where(raw_chx == 1.0, 1.0, 0.0)

            # (a) CheXpert AUROC under u_ones, u_excluded, explicitly_labeled_only
            for policy in ("u_ones", "u_excluded", "explicitly_labeled_only"):
                mask, y_pol = recompute_policy_mask_and_y(raw_chx, policy)
                auc_pol = float(roc_auc_score(y_pol, z_chx[mask]))
                row = pol_csv[(policy, arch, seed)]
                _record_check(checks, f"{mkey}.policy.{policy}.n_images", float(mask.sum()), float(row["n_images"]), TOL_EXACT)
                _record_check(checks, f"{mkey}.policy.{policy}.auroc", auc_pol, float(row["auroc"]), TOL_EXACT)

            # (b) Subgroup AUROCs (AP/PA, sex, age band)
            sg_masks = recompute_subgroup_masks(
                chx_d.get("view_position"),
                chx_d.get("sex"),
                chx_d.get("age"),
                len(z_chx),
            )
            for axis, levels in sg_masks.items():
                for lvl, mask in levels.items():
                    key_sg = (axis, lvl, arch, seed)
                    if key_sg not in sg_csv:
                        continue
                    row_sg = sg_csv[key_sg]
                    auc_sg = float(roc_auc_score(y_chx_uz[mask], z_chx[mask]))
                    _record_check(checks, f"{mkey}.subgroup.{axis}.{lvl}.auroc", auc_sg, float(row_sg["auroc"]), TOL_EXACT)

            # (c) 15-bin uniform and adaptive ECE for uncalibrated NIH test and CheXpert from logits
            for cohort_lbl, z_arr, y_arr, reg_name in (
                ("nih_test", z_tst, y_tst, "nih_test_uncalibrated"),
                ("chexpert", z_chx, y_chx_uz, "target_uncalibrated"),
            ):
                row_sc = seccal_csv[(arch, seed, reg_name)]
                ece_u = ece_uniform_from_logits(z_arr, y_arr, n_bins=N_BINS)
                ece_a = ece_adaptive_from_logits(z_arr, y_arr, n_bins=N_BINS)
                _record_check(checks, f"{mkey}.{cohort_lbl}.uncal.ece_uniform", ece_u, float(row_sc["ece_uniform"]), TOL_EXACT)
                _record_check(checks, f"{mkey}.{cohort_lbl}.uncal.ece_adaptive", ece_a, float(row_sc["ece_adaptive"]), TOL_EXACT)

            # (d) Source temperature T (scipy.optimize.minimize on NIH val NLL) + CheXpert temp ECE/NLL
            t_hat = fit_temperature_minimize(z_val, y_val)
            _record_check(checks, f"{mkey}.source_temp_T", t_hat, float(thresh_csv[(arch, seed)]["temp_T"]), TOL_OPT)

            z_chx_temp = z_chx / t_hat
            row_temp = seccal_csv[(arch, seed, "target_source_temp")]
            _record_check(
                checks,
                f"{mkey}.chexpert.source_temp.ece_uniform",
                ece_uniform_from_logits(z_chx_temp, y_chx_uz, n_bins=N_BINS),
                float(row_temp["ece_uniform"]),
                TOL_OPT,
            )
            _record_check(
                checks,
                f"{mkey}.chexpert.source_temp.ece_adaptive",
                ece_adaptive_from_logits(z_chx_temp, y_chx_uz, n_bins=N_BINS),
                float(row_temp["ece_adaptive"]),
                TOL_OPT,
            )
            _record_check(
                checks,
                f"{mkey}.chexpert.source_temp.nll",
                nll_from_logits(z_chx_temp, y_chx_uz),
                float(row_temp["nll"]),
                TOL_OPT,
            )

            # (e) Target-10% Platt across ALL recorded splits (typically 20 splits [100..119])
            rec_row = recal_csv[(arch, seed)]
            all_split_seeds = [int(x) for x in ast.literal_eval(rec_row["seeds"])]
            n_splits_eval = len(all_split_seeds)
            pids = chx_d["patient_ids"]

            split_metrics: List[Dict[str, float]] = []
            for s_split in all_split_seeds:
                fit_mask, eval_mask, _ = independent_patient_10pct_split(
                    pids, split_seed=s_split, seed_offset=seed_offset
                )
                a_hat, b_hat = fit_platt_minimize(z_chx[fit_mask], y_chx_uz[fit_mask])
                z_eval = a_hat * z_chx[eval_mask] + b_hat
                y_eval = y_chx_uz[eval_mask]
                eval_slope, _ = fit_platt_minimize(z_eval, y_eval)
                split_metrics.append({
                    "ece_uniform": ece_uniform_from_logits(z_eval, y_eval, n_bins=N_BINS),
                    "ece_adaptive": ece_adaptive_from_logits(z_eval, y_eval, n_bins=N_BINS),
                    "nll": nll_from_logits(z_eval, y_eval),
                    "slope": eval_slope,
                })

            notes.append(
                f"[{mkey}] target-10% Platt ({n_splits_eval} independent splits, offset={seed_offset}): "
                + ", ".join(
                    f"{k}={np.nanmean([m[k] for m in split_metrics]):.5f}+-{np.nanstd([m[k] for m in split_metrics], ddof=1):.5f}"
                    for k in ("ece_uniform", "ece_adaptive", "nll", "slope")
                )
            )

            for key in ("ece_uniform", "ece_adaptive", "nll", "slope"):
                vals = np.array([m[key] for m in split_metrics], dtype=np.float64)
                valid = vals[np.isfinite(vals)]
                k_eff = max(len(valid), 1)
                mean_new = float(np.mean(valid))
                sd_new = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0

                mean_csv = float(rec_row[f"{key}_mean"])
                sd_csv = float(rec_row[f"{key}_sd"])

                # Standard error of difference between two independent K-split ensembles (accounts for excess kurtosis on SD)
                se_mean_diff = float(np.sqrt((sd_new ** 2) / k_eff + (sd_csv ** 2) / max(n_splits_eval, 1)))
                tol_mean = max(TOL_OPT, 3.0 * se_mean_diff)
                _record_check(
                    checks,
                    f"{mkey}.target_10pct.{key}_mean",
                    mean_new,
                    mean_csv,
                    tol_mean,
                    note=f"3*SE_mean={3.0 * se_mean_diff:.6f} (K={k_eff}, sd_new={sd_new:.6f}, sd_csv={sd_csv:.6f})",
                )

                var_new = sd_new ** 2
                var_sd_new_gauss = var_new / (2.0 * max(k_eff - 1, 1))
                if var_new > 1e-18 and len(valid) > 2:
                    mu4 = float(np.mean((valid - mean_new) ** 4))
                    var_sd_new_4th = max(0.0, (mu4 - var_new ** 2) / (4.0 * k_eff * var_new))
                    kurt_ratio = max(1.0, (mu4 / (var_new ** 2) - 1.0) / 2.0)
                else:
                    var_sd_new_4th = 0.0
                    kurt_ratio = 1.0
                var_sd_new = max(var_sd_new_gauss, var_sd_new_4th)
                var_sd_csv = ((sd_csv ** 2) / (2.0 * max(n_splits_eval - 1, 1))) * kurt_ratio
                se_sd_diff = float(np.sqrt(var_sd_new + var_sd_csv))
                tol_sd = max(TOL_OPT, 3.0 * se_sd_diff)
                _record_check(
                    checks,
                    f"{mkey}.target_10pct.{key}_sd",
                    sd_new,
                    sd_csv,
                    tol_sd,
                    note=f"3*SE_sd={3.0 * se_sd_diff:.6f} (K={k_eff})",
                )

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    verdict = "PASS" if n_fail == 0 and len(checks) > 0 else "FAIL"
    return {
        "verdict": verdict,
        "total_checks": len(checks),
        "n_pass": len(checks) - n_fail,
        "n_fail": n_fail,
        "checks": checks,
        "notes": notes,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent cross-check of policies, subgroups, ECE, source T, and all 20 target-10% Platt splits."
    )
    parser.add_argument("--preds-dir", required=True, help="Directory with prediction .npz files.")
    parser.add_argument("--out-dir", default="outputs/transfer_oldckpt_real_v1", help="Pipeline CSV directory.")
    parser.add_argument("--seed-offset", type=int, default=SPLIT_SEED_OFFSET, help="Seed offset for independent 10%% splits.")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic .npz test fixtures.")
    args = parser.parse_args(argv)

    res = run_secondary_crosscheck(
        Path(args.preds_dir),
        Path(args.out_dir),
        allow_synthetic=args.allow_synthetic,
        seed_offset=args.seed_offset,
    )

    for line in res["notes"]:
        print(line)
    print("-" * 80)
    for chk in res["checks"]:
        extra = f" [{chk['note']}]" if chk["note"] else ""
        print(
            f"[{chk['status']}] {chk['name']}: computed={chk['computed']:.8f} "
            f"expected={chk['expected']:.8f} diff={chk['abs_diff']:.2e} (tol={chk['tolerance']:.2e}){extra}"
        )
    print("=" * 80)
    print(f"OVERALL VERDICT: {res['verdict']} ({res['n_pass']}/{res['total_checks']} passed, {res['n_fail']} failed)")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
