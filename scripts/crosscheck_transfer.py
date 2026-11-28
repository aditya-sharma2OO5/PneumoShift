"""Independent minimal cross-check of oldckpt_real_v1 transfer outputs.

Uses ONLY numpy, scipy, scikit-learn, and Python stdlib (zero imports from
src/pneumoshift/analysis, no bootstrap). Verifies counts, AUROC, validation-derived
tau_sens90 thresholds, sensitivity, specificity, flagged-positive rate, PPV,
LogisticRegression(C=np.inf) calibration slope/intercept, logaddexp NLL/Brier/BSS
(uncalibrated, source-Platt, and constant-prevalence predictor), and subgroup counts
with an explicit 'unknown' bin against pipeline CSVs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.special
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


ARCHITECTURES: Tuple[str, ...] = ("densenet121", "efficientnet_b0")
SEEDS: Tuple[int, ...] = (42, 1337, 2024)
PNEU_COL_IDX: int = 5
TOL_EXACT: float = 1e-9
TOL_CONT: float = 1e-6


def _scalar_str(arr: Any) -> str:
    if isinstance(arr, np.ndarray):
        arr = arr.item() if arr.ndim == 0 else str(arr.flat[0])
    if isinstance(arr, bytes):
        return arr.decode("utf-8", "replace").strip()
    return str(arr).strip()


def _scalar_int(arr: Any) -> int:
    if isinstance(arr, np.ndarray):
        return int(arr.item() if arr.ndim == 0 else arr.flat[0])
    return int(arr)


def _extract_logits_1d(npz: Any, fname: str) -> np.ndarray:
    key = "y_logits" if "y_logits" in npz.files else ("logits" if "logits" in npz.files else None)
    if key is None:
        raise ValueError(f"{fname}: missing 'y_logits' or 'logits'")
    raw = np.asarray(npz[key], dtype=np.float64)
    pidx = _scalar_int(npz["pneumonia_col_idx"]) if "pneumonia_col_idx" in npz.files else PNEU_COL_IDX
    if raw.ndim == 2:
        z = raw[:, pidx].copy()
    elif raw.ndim == 1:
        z = raw.copy()
    else:
        raise ValueError(f"{fname}: unsupported logits ndim={raw.ndim}")
    if not np.isfinite(z).all():
        raise ValueError(f"{fname}: non-finite logits detected")
    return z


def _load_npz(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as zf:
        if "data_source" not in zf.files:
            raise ValueError(f"{path.name}: missing data_source")
        ds = _scalar_str(zf["data_source"])
        if ds != "real_inference":
            raise ValueError(f"{path.name}: unexpected data_source={ds!r}")
        out: Dict[str, Any] = {
            "logits": _extract_logits_1d(zf, path.name),
            "run_id": _scalar_str(zf["run_id"]) if "run_id" in zf.files else "",
        }
        if "y_true" in zf.files or "ground_truth" in zf.files:
            yk = "y_true" if "y_true" in zf.files else "ground_truth"
            yt = np.asarray(zf[yk], dtype=np.float64)
            out["y_true"] = yt[:, PNEU_COL_IDX] if yt.ndim == 2 else yt
        for k_in, k_out in (
            ("raw_pneumonia", "raw_pneumonia"),
            ("raw_pneumonia_label", "raw_pneumonia"),
            ("metadata_ap_pa", "view_position"),
            ("metadata_sex", "sex"),
            ("metadata_age", "age"),
        ):
            if k_in in zf.files and k_out not in out:
                if k_in == "metadata_age":
                    out[k_out] = np.asarray(zf[k_in], dtype=np.float64)
                elif k_in in ("raw_pneumonia", "raw_pneumonia_label"):
                    out[k_out] = np.asarray(zf[k_in], dtype=np.float64)
                else:
                    out[k_out] = np.array([_scalar_str(x) for x in zf[k_in]], dtype=object)
    return out


def _nll_from_logits(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Exact logaddexp binary cross-entropy NLL from raw logits."""
    u = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    loss = np.where(u > 0.0, (1.0 - y) * u, -y * u) + np.logaddexp(0.0, -np.abs(u))
    return float(np.mean(loss))


def _fit_logistic_logits(logits: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """Fits unpenalized logistic regression logit(p) = a + b*z via LogisticRegression(C=np.inf)."""
    x = np.asarray(logits, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(y_true, dtype=np.int64)
    clf = LogisticRegression(C=np.inf, tol=1e-12, max_iter=2000)
    clf.fit(x, y)
    return float(clf.intercept_[0]), float(clf.coef_[0][0])


def _select_tau_sens90(y_val: np.ndarray, logits_val: np.ndarray) -> float:
    """Selects largest probability threshold p = expit(z) where validation sensitivity >= 0.90."""
    y = np.asarray(y_val, dtype=np.float64)
    p = scipy.special.expit(np.asarray(logits_val, dtype=np.float64))
    p_tot = int((y == 1.0).sum())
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


def _eval_operating_and_calibration(
    y_true: np.ndarray,
    logits: np.ndarray,
    tau: float,
    platt_a: float,
    platt_b: float,
) -> Dict[str, float]:
    """Computes AUROC, operating metrics at tau, slope/intercept, and NLL/Brier/BSS suites."""
    y = np.asarray(y_true, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    p_uncal = scipy.special.expit(z)
    n = int(len(y))
    n_pos = int((y == 1.0).sum())
    prev = float(n_pos / n)
    brier_const = prev * (1.0 - prev)

    pred = p_uncal >= tau
    pos = y == 1.0
    neg = y == 0.0
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & neg))
    tn = int(np.sum((~pred) & neg))
    fn = int(np.sum((~pred) & pos))

    sens = float(tp / (tp + fn))
    spec = float(tn / (tn + fp))
    flag_rate = float((tp + fp) / n)
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")

    auroc = float(roc_auc_score(y, p_uncal))
    intercept, slope = _fit_logistic_logits(z, y)

    # Uncalibrated NLL, Brier, BSS
    nll_uncal = _nll_from_logits(z, y)
    brier_uncal = float(np.mean((p_uncal - y) ** 2))
    bss_uncal = float(1.0 - brier_uncal / brier_const)

    # Source Platt scaled
    z_platt = platt_a * z + platt_b
    p_platt = scipy.special.expit(z_platt)
    nll_platt = _nll_from_logits(z_platt, y)
    brier_platt = float(np.mean((p_platt - y) ** 2))
    bss_platt = float(1.0 - brier_platt / brier_const)

    # Constant-prevalence predictor from logit log(prev / (1 - prev)) via logaddexp
    logit_const = float(np.log(prev / (1.0 - prev))) if 0.0 < prev < 1.0 else 0.0
    z_const = np.full(n, logit_const, dtype=np.float64)
    p_const = scipy.special.expit(z_const)
    nll_const = _nll_from_logits(z_const, y)
    brier_const_chk = float(np.mean((p_const - y) ** 2))
    bss_const = float(1.0 - brier_const_chk / brier_const)

    return {
        "n_images": n,
        "n_pos_images": n_pos,
        "prevalence": prev,
        "auroc": auroc,
        "sens": sens,
        "spec": spec,
        "flagged_positive_rate": flag_rate,
        "ppv": ppv,
        "slope": slope,
        "intercept": intercept,
        "nll_uncal": nll_uncal,
        "brier_uncal": brier_uncal,
        "bss_uncal": bss_uncal,
        "nll_platt": nll_platt,
        "brier_platt": brier_platt,
        "bss_platt": bss_platt,
        "nll_const": nll_const,
        "brier_const": brier_const_chk,
        "bss_const": bss_const,
    }


def _subgroup_counts(
    y_u_zeros: np.ndarray,
    view_position: Optional[np.ndarray],
    sex: Optional[np.ndarray],
    age: Optional[np.ndarray],
) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """Counts (n_images, n_pos) across projection, sex, and age_band including explicit 'unknown'."""
    n = len(y_u_zeros)
    out: Dict[str, Dict[str, Tuple[int, int]]] = {}

    if view_position is not None and len(view_position) == n:
        vp = np.char.upper(np.char.strip(view_position.astype(str)))
        ap = vp == "AP"
        pa = vp == "PA"
        unk = ~(ap | pa)
        out["projection"] = {
            "AP": (int(ap.sum()), int(y_u_zeros[ap].sum())),
            "PA": (int(pa.sum()), int(y_u_zeros[pa].sum())),
            "unknown": (int(unk.sum()), int(y_u_zeros[unk].sum())),
        }

    if sex is not None and len(sex) == n:
        sx = np.char.upper(np.char.strip(sex.astype(str)))
        fem = (sx == "FEMALE") | (sx == "F")
        mal = (sx == "MALE") | (sx == "M")
        unk = ~(fem | mal)
        out["sex"] = {
            "Female": (int(fem.sum()), int(y_u_zeros[fem].sum())),
            "Male": (int(mal.sum()), int(y_u_zeros[mal].sum())),
            "unknown": (int(unk.sum()), int(y_u_zeros[unk].sum())),
        }

    if age is not None and len(age) == n:
        ag = np.asarray(age, dtype=np.float64)
        valid = np.isfinite(ag) & (ag >= 0.0) & (ag <= 120.0)
        b1 = valid & (ag < 40.0)
        b2 = valid & (ag >= 40.0) & (ag < 65.0)
        b3 = valid & (ag >= 65.0)
        unk = ~valid
        out["age_band"] = {
            "<40": (int(b1.sum()), int(y_u_zeros[b1].sum())),
            "40-64": (int(b2.sum()), int(y_u_zeros[b2].sum())),
            ">=65": (int(b3.sum()), int(y_u_zeros[b3].sum())),
            "unknown": (int(unk.sum()), int(y_u_zeros[unk].sum())),
        }

    return out


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _check_item(
    checks: List[Dict[str, Any]],
    name: str,
    computed: float,
    expected: float,
    tol: float,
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
    })


def run_crosscheck(preds_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Executes full independent verification of all 6 models against pipeline CSVs."""
    pdir = Path(preds_dir)
    odir = Path(out_dir)

    thresh_csv = {(r["architecture"], int(r["seed"])): r for r in _read_csv_rows(odir / "thresholds_per_seed.csv")}
    pse_csv = {(r["architecture"], int(r["seed"]), r["metric"]): r for r in _read_csv_rows(odir / "per_seed_endpoints.csv")}
    seccal_csv = {(r["architecture"], int(r["seed"]), r["regime"]): r for r in _read_csv_rows(odir / "secondary_calibration.csv")}
    pol_csv = {(r["policy"], r["architecture"], int(r["seed"])): r for r in _read_csv_rows(odir / "label_policies.csv")}
    sg_csv = {(r["subgroup_axis"], r["subgroup_level"], r["architecture"], int(r["seed"])): r for r in _read_csv_rows(odir / "exploratory_subgroups.csv")}

    checks: List[Dict[str, Any]] = []
    report_lines: List[str] = []
    subgroups_checked = False

    for arch in ARCHITECTURES:
        for seed in SEEDS:
            mkey = f"{arch}_{seed}"
            val_d = _load_npz(pdir / f"predictions_nih_val_{arch}_{seed}.npz")
            tst_d = _load_npz(pdir / f"predictions_nih_test_{arch}_{seed}.npz")
            chx_d = _load_npz(pdir / f"predictions_chexpert_frontal_{arch}_{seed}.npz")

            y_val = val_d["y_true"]
            y_test = tst_d["y_true"]
            raw_chx = chx_d["raw_pneumonia"]
            y_chx = np.where(raw_chx == 1.0, 1.0, 0.0)

            tau90 = _select_tau_sens90(y_val, val_d["logits"])
            platt_b, platt_a = _fit_logistic_logits(val_d["logits"], y_val)

            t_row = thresh_csv[(arch, seed)]
            _check_item(checks, f"{mkey}.tau_sens90", tau90, float(t_row["tau_sens90"]), TOL_CONT)
            _check_item(checks, f"{mkey}.source_platt_a", platt_a, float(t_row["platt_a"]), TOL_CONT)
            _check_item(checks, f"{mkey}.source_platt_b", platt_b, float(t_row["platt_b"]), TOL_CONT)

            nih_m = _eval_operating_and_calibration(y_test, tst_d["logits"], tau90, platt_a, platt_b)
            chx_m = _eval_operating_and_calibration(y_chx, chx_d["logits"], tau90, platt_a, platt_b)

            # Compare vs label_policies (u_zeros) & secondary_calibration
            pr = pol_csv[("u_zeros", arch, seed)]
            _check_item(checks, f"{mkey}.chx.n_images", chx_m["n_images"], float(pr["n_images"]), TOL_EXACT)
            _check_item(checks, f"{mkey}.chx.n_pos", chx_m["n_pos_images"], float(pr["n_pos_images"]), TOL_EXACT)
            _check_item(checks, f"{mkey}.chx.prevalence", chx_m["prevalence"], float(pr["image_prevalence"]), TOL_EXACT)

            for cohort_lbl, m_dict, reg_uncal, reg_platt, pse_prefix in (
                ("nih_test", nih_m, "nih_test_uncalibrated", "nih_test_source_platt", "nih_test"),
                ("chexpert", chx_m, "target_uncalibrated", "target_source_platt", "target"),
            ):
                sc_u = seccal_csv[(arch, seed, reg_uncal)]
                sc_p = seccal_csv[(arch, seed, reg_platt)]
                _check_item(checks, f"{mkey}.{cohort_lbl}.auroc", m_dict["auroc"], float(sc_u["auroc"]), TOL_EXACT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.prevalence", m_dict["prevalence"], float(sc_u["prevalence"]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.slope", m_dict["slope"], float(sc_u["slope"]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.intercept", m_dict["intercept"], float(sc_u["intercept"]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.uncal.nll", m_dict["nll_uncal"], float(sc_u["nll"]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.uncal.brier", m_dict["brier_uncal"], float(sc_u["brier"]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.uncal.bss", m_dict["bss_uncal"], float(sc_u["bss"]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.platt.nll", m_dict["nll_platt"], float(sc_p["nll"]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.platt.brier", m_dict["brier_platt"], float(sc_p["brier"]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.platt.bss", m_dict["bss_platt"], float(sc_p["bss"]), TOL_CONT)

                _check_item(checks, f"{mkey}.{cohort_lbl}.sens_tau90", m_dict["sens"], float(pse_csv[(arch, seed, "sens_tau_sens90")][pse_prefix]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.spec_tau90", m_dict["spec"], float(pse_csv[(arch, seed, "spec_tau_sens90")][pse_prefix]), TOL_CONT)
                _check_item(checks, f"{mkey}.{cohort_lbl}.ppv_tau90", m_dict["ppv"], float(pse_csv[(arch, seed, "ppv_tau_sens90")][pse_prefix]), TOL_CONT)
                expected_flag = m_dict["prevalence"] * m_dict["sens"] + (1.0 - m_dict["prevalence"]) * (1.0 - m_dict["spec"])
                _check_item(checks, f"{mkey}.{cohort_lbl}.flagged_pos_identity", m_dict["flagged_positive_rate"], expected_flag, TOL_EXACT)

            report_lines.append(
                f"[{mkey}] NIH(N={nih_m['n_images']}, pos={nih_m['n_pos_images']}, prev={nih_m['prevalence']:.6f}, "
                f"AUROC={nih_m['auroc']:.6f}, tau90={tau90:.6f}, sens={nih_m['sens']:.6f}, spec={nih_m['spec']:.6f}, "
                f"flag={nih_m['flagged_positive_rate']:.6f}, PPV={nih_m['ppv']:.6f}) | "
                f"CHX(N={chx_m['n_images']}, pos={chx_m['n_pos_images']}, prev={chx_m['prevalence']:.6f}, "
                f"AUROC={chx_m['auroc']:.6f}, sens={chx_m['sens']:.6f}, spec={chx_m['spec']:.6f}, "
                f"flag={chx_m['flagged_positive_rate']:.6f}, PPV={chx_m['ppv']:.6f})"
            )
            report_lines.append(
                f"  Uncal/Platt/Const NLL,Brier,BSS: "
                f"NIH uncal=({nih_m['nll_uncal']:.6f}, {nih_m['brier_uncal']:.6f}, {nih_m['bss_uncal']:.6f}) "
                f"platt=({nih_m['nll_platt']:.6f}, {nih_m['brier_platt']:.6f}, {nih_m['bss_platt']:.6f}) "
                f"const=({nih_m['nll_const']:.6f}, {nih_m['brier_const']:.6f}, {nih_m['bss_const']:.6f}) | "
                f"CHX uncal=({chx_m['nll_uncal']:.6f}, {chx_m['brier_uncal']:.6f}, {chx_m['bss_uncal']:.6f}) "
                f"platt=({chx_m['nll_platt']:.6f}, {chx_m['brier_platt']:.6f}, {chx_m['bss_platt']:.6f}) "
                f"const=({chx_m['nll_const']:.6f}, {chx_m['brier_const']:.6f}, {chx_m['bss_const']:.6f})"
            )

            if not subgroups_checked:
                subgroups_checked = True
                sg_counts = _subgroup_counts(
                    y_chx,
                    chx_d.get("view_position"),
                    chx_d.get("sex"),
                    chx_d.get("age"),
                )
                for axis, lvls in sg_counts.items():
                    tot_n = sum(v[0] for v in lvls.values())
                    tot_pos = sum(v[1] for v in lvls.values())
                    _check_item(checks, f"subgroups.{axis}.total_n", tot_n, chx_m["n_images"], TOL_EXACT)
                    _check_item(checks, f"subgroups.{axis}.total_pos", tot_pos, chx_m["n_pos_images"], TOL_EXACT)
                    for lvl, (cnt_n, cnt_pos) in lvls.items():
                        report_lines.append(f"  Subgroup {axis}={lvl}: N={cnt_n}, n_pos={cnt_pos}")
                        if lvl != "unknown" and (axis, lvl, arch, seed) in sg_csv:
                            row_sg = sg_csv[(axis, lvl, arch, seed)]
                            _check_item(checks, f"subgroups.{axis}.{lvl}.n_images", cnt_n, float(row_sg["n_images"]), TOL_EXACT)
                            _check_item(checks, f"subgroups.{axis}.{lvl}.n_pos", cnt_pos, float(row_sg["n_pos_images"]), TOL_EXACT)

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    verdict = "PASS" if n_fail == 0 and len(checks) > 0 else "FAIL"
    return {
        "verdict": verdict,
        "total_checks": len(checks),
        "n_pass": len(checks) - n_fail,
        "n_fail": n_fail,
        "checks": checks,
        "summary_lines": report_lines,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Independent minimal cross-check of transfer CSVs.")
    parser.add_argument("--preds-dir", required=True, help="Directory holding stamped .npz prediction files.")
    parser.add_argument("--out-dir", default="outputs/transfer_oldckpt_real_v1", help="Directory holding pipeline CSVs.")
    args = parser.parse_args(argv)

    res = run_crosscheck(Path(args.preds_dir), Path(args.out_dir))
    for line in res["summary_lines"]:
        print(line)
    print("-" * 72)
    for chk in res["checks"]:
        print(
            f"[{chk['status']}] {chk['name']}: computed={chk['computed']:.6f} "
            f"expected={chk['expected']:.6f} diff={chk['abs_diff']:.2e} (tol={chk['tolerance']:.0e})"
        )
    print("=" * 72)
    print(f"OVERALL VERDICT: {res['verdict']} ({res['n_pass']}/{res['total_checks']} passed, {res['n_fail']} failed)")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
