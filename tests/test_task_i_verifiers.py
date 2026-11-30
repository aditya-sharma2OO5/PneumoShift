"""Unit tests for Task I independent verification extensions (synthetic fixtures only)."""

from __future__ import annotations

import ast
import csv
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.crosscheck_bootstrap import (
    ARCHITECTURES,
    SEEDS,
    fit_logistic_slope_nr,
    recompute_benjamini_hochberg,
    run_bootstrap_crosscheck,
    select_tau_sens90,
    stable_sigmoid,
)
from scripts.crosscheck_secondary import (
    ece_adaptive_from_logits,
    ece_uniform_from_logits,
    fit_platt_minimize,
    fit_temperature_minimize,
    independent_patient_10pct_split,
    nll_from_logits,
    recompute_policy_mask_and_y,
    recompute_subgroup_masks,
    run_secondary_crosscheck,
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _assert_no_pneumoshift_imports(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pneumoshift")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("pneumoshift")


def test_task_i_scripts_remain_independent_of_pneumoshift_analysis() -> None:
    """Confirms extended bootstrap and secondary scripts still do not import src/pneumoshift."""
    _assert_no_pneumoshift_imports(PROJECT_ROOT / "scripts" / "crosscheck_bootstrap.py")
    _assert_no_pneumoshift_imports(PROJECT_ROOT / "scripts" / "crosscheck_secondary.py")


def test_newton_raphson_slope_matches_sklearn_unpenalized_and_weighted() -> None:
    """Verifies fit_logistic_slope_nr matches sklearn LogisticRegression(C=np.inf) on unweighted and weighted data."""
    rng = np.random.default_rng(42)
    n = 300
    y = (rng.random(n) < 0.25).astype(np.float64)
    z = rng.normal(-0.8, 1.3, size=n) + 1.4 * y
    weights = rng.integers(0, 4, size=n).astype(np.float64)

    a_nr, b_nr = fit_logistic_slope_nr(z, y)
    clf = LogisticRegression(C=np.inf, tol=1e-12, max_iter=2000).fit(z.reshape(-1, 1), y.astype(int))
    assert b_nr == pytest.approx(float(clf.coef_[0][0]), abs=1e-8)
    assert a_nr == pytest.approx(float(clf.intercept_[0]), abs=1e-8)

    aw_nr, bw_nr = fit_logistic_slope_nr(z, y, weights=weights)
    clf_w = LogisticRegression(C=np.inf, tol=1e-12, max_iter=2000).fit(
        z.reshape(-1, 1), y.astype(int), sample_weight=weights
    )
    assert bw_nr == pytest.approx(float(clf_w.coef_[0][0]), abs=1e-8)
    assert aw_nr == pytest.approx(float(clf_w.intercept_[0]), abs=1e-8)


def test_independent_bh_step_up_computation() -> None:
    """Checks Benjamini-Hochberg recomputation with tied/non-monotone raw p-values."""
    raw_p = [0.02, 0.001, 0.68, 0.001, 0.03, 0.001]
    q_vals, sig = recompute_benjamini_hochberg(raw_p, alpha=0.05)
    # Ranks: three 0.001 at ranks 1,2,3 -> max raw q at rank 3 = 0.001*6/3 = 0.002 -> cumulative min gives 0.002 for all three!
    assert q_vals[1] == pytest.approx(0.002)
    assert q_vals[3] == pytest.approx(0.002)
    assert q_vals[5] == pytest.approx(0.002)
    assert q_vals[0] == pytest.approx(0.02 * 6.0 / 4.0)  # 0.03
    assert q_vals[4] == pytest.approx(0.03 * 6.0 / 5.0)  # 0.036
    assert q_vals[2] == pytest.approx(0.68)
    assert sig == [True, True, False, True, True, True]


def test_crosscheck_bootstrap_all_three_endpoints_and_bh(tmp_path: Path) -> None:
    """Tests Endpoints 1, 2 (NR slope B_slope), 3 (fixed NIH val tau_sens90), and BH over 6 CSV p-values."""
    preds_dir = tmp_path / "preds"
    out_dir = tmp_path / "out"
    preds_dir.mkdir()
    out_dir.mkdir()

    rng = np.random.default_rng(55)
    n_val, n_nih, n_chx = 120, 140, 180
    y_val = (rng.random(n_val) < 0.25).astype(np.float64)
    y_nih = (rng.random(n_nih) < 0.28).astype(np.float64)
    y_chx = (rng.random(n_chx) < 0.28).astype(np.float64)
    raw_chx = np.where(y_chx == 1.0, 1.0, rng.choice([0.0, -1.0, np.nan], size=n_chx))
    pids_nih = np.array([f"np{i // 2}" for i in range(n_nih)])
    pids_chx = np.array([f"cp{i // 2}" for i in range(n_chx)])

    thresh_rows = []
    for a_i, arch in enumerate(ARCHITECTURES):
        for seed in SEEDS:
            r = np.random.default_rng(seed + 100 * a_i)
            z_val = r.normal(-0.5, 1.0, size=n_val) + 1.6 * y_val
            z_nih = r.normal(-0.4, 1.1, size=n_nih) + 1.5 * y_nih
            z_chx = r.normal(-0.3, 1.2, size=n_chx) + 0.5 * y_chx

            np.savez(preds_dir / f"predictions_nih_val_{arch}_{seed}.npz", y_logits=z_val, y_true=y_val, patient_ids=np.arange(n_val))
            np.savez(preds_dir / f"predictions_nih_test_{arch}_{seed}.npz", y_logits=z_nih, y_true=y_nih, patient_ids=pids_nih)
            np.savez(preds_dir / f"predictions_chexpert_frontal_{arch}_{seed}.npz", y_logits=z_chx, raw_pneumonia=raw_chx, patient_ids=pids_chx)

            tau90 = select_tau_sens90(y_val, z_val)
            thresh_rows.append({"architecture": arch, "seed": seed, "tau_sens90": tau90})

    _write_csv(out_dir / "thresholds_per_seed.csv", thresh_rows)

    ep_ids = ("Endpoint_1_Delta_AUROC", "Endpoint_2_Delta_Slope", "Endpoint_3_Delta_Sens_tau90")
    placeholder_pe = [
        {
            "endpoint_id": ep,
            "architecture": arch,
            "delta_mean": 0.0,
            "delta_ci_lower": 0.0,
            "delta_ci_upper": 0.0,
            "p_value_two_sided": 0.5,
            "bh_q_value": 0.5,
            "bh_significant_0_05": "False",
        }
        for arch in ARCHITECTURES
        for ep in ep_ids
    ]
    _write_csv(out_dir / "primary_endpoints.csv", placeholder_pe)

    # First run extracts exact point estimates, CIs, and raw p-values at seed=777, B=40, B_slope=20
    res0 = run_bootstrap_crosscheck(
        preds_dir, out_dir, seed=777, n_resamples=40, n_resamples_slope=20, allow_synthetic=True, verbose=False
    )
    assert res0["verdict"] == "FAIL"

    ordered_keys = [(ep, arch) for arch in ARCHITECTURES for ep in ep_ids]
    pvals = [res0["by_endpoint"][k]["p_value_two_sided"] for k in ordered_keys]
    qvals, sigs = recompute_benjamini_hochberg(pvals, alpha=0.05)

    exact_pe = []
    for k, qv, sg in zip(ordered_keys, qvals, sigs):
        v = res0["by_endpoint"][k]
        exact_pe.append({
            "endpoint_id": k[0],
            "architecture": k[1],
            "delta_mean": v["point_estimate"],
            "delta_ci_lower": v["ci_lower"],
            "delta_ci_upper": v["ci_upper"],
            "p_value_two_sided": v["p_value_two_sided"],
            "bh_q_value": qv,
            "bh_significant_0_05": str(sg),
        })
    _write_csv(out_dir / "primary_endpoints.csv", exact_pe)

    res_pass = run_bootstrap_crosscheck(
        preds_dir, out_dir, seed=777, n_resamples=40, n_resamples_slope=20, allow_synthetic=True, verbose=False
    )
    assert res_pass["verdict"] == "PASS", [c for c in res_pass["checks"] if c["status"] == "FAIL"]
    assert res_pass["n_fail"] == 0

    # Verify perturbation detection on Endpoint 2 point/CI, Endpoint 3 CI, and BH q-value
    bad_pe = [dict(r) for r in exact_pe]
    bad_pe[1]["delta_mean"] = float(bad_pe[1]["delta_mean"]) + 5e-5       # Endpoint 2 > 1e-6 tol
    bad_pe[1]["delta_ci_upper"] = float(bad_pe[1]["delta_ci_upper"]) + 0.05  # Endpoint 2 > 0.02 tol
    bad_pe[2]["delta_ci_lower"] = float(bad_pe[2]["delta_ci_lower"]) - 0.02  # Endpoint 3 > 0.005 tol
    bad_pe[0]["bh_q_value"] = float(bad_pe[0]["bh_q_value"]) + 1e-4          # BH q > 1e-9 tol
    _write_csv(out_dir / "primary_endpoints.csv", bad_pe)

    res_fail = run_bootstrap_crosscheck(
        preds_dir, out_dir, seed=777, n_resamples=40, n_resamples_slope=20, allow_synthetic=True, verbose=False
    )
    assert res_fail["verdict"] == "FAIL"
    failed_names = {c["name"] for c in res_fail["checks"] if c["status"] == "FAIL"}
    assert "densenet121.Endpoint_2_Delta_Slope.point" in failed_names
    assert "densenet121.Endpoint_2_Delta_Slope.ci_upper" in failed_names
    assert "densenet121.Endpoint_3_Delta_Sens_tau90.ci_lower" in failed_names
    assert "BH.densenet121.Endpoint_1_Delta_AUROC.q_value" in failed_names


def test_crosscheck_secondary_all_20_splits_independent_rng_and_3se(tmp_path: Path) -> None:
    """Tests item (e): all 20 independent splits (MT19937 vs PCG64) pass within 3 SE and fail on perturbation."""
    from sklearn.metrics import roc_auc_score

    preds_dir = tmp_path / "preds"
    out_dir = tmp_path / "out"
    preds_dir.mkdir()
    out_dir.mkdir()

    rng = np.random.default_rng(314)
    n_val, n_tst, n_chx = 150, 160, 1600
    y_val = (rng.random(n_val) < 0.30).astype(np.float64)
    y_tst = (rng.random(n_tst) < 0.30).astype(np.float64)
    raw_chx = rng.choice([1.0, 0.0, -1.0, np.nan], size=n_chx, p=[0.28, 0.17, 0.15, 0.40])
    y_chx_uz = np.where(raw_chx == 1.0, 1.0, 0.0)
    pids_chx = np.array([f"pat_{i // 2}" for i in range(n_chx)])
    vp = rng.choice(["AP", "PA", ""], size=n_chx, p=[0.6, 0.35, 0.05])
    sx = rng.choice(["Female", "Male", ""], size=n_chx, p=[0.45, 0.50, 0.05])
    ag = rng.choice([25.0, 50.0, 72.0, np.nan], size=n_chx, p=[0.25, 0.35, 0.35, 0.05])

    # Confirm independent_patient_10pct_split differs from pipeline's np.random.default_rng(seed).permutation
    upats, pat_inv = np.unique(pids_chx, return_inverse=True)
    n_pats = len(upats)
    n_fit = max(1, int(round(0.10 * n_pats)))
    pipe_perm = np.random.default_rng(100).permutation(n_pats)[:n_fit]
    pipe_mask = np.zeros(n_pats, dtype=bool)
    pipe_mask[pipe_perm] = True
    ind_fit_mask, ind_eval_mask, ind_n_fit = independent_patient_10pct_split(pids_chx, split_seed=100)
    assert ind_n_fit == n_fit
    assert not np.array_equal(ind_fit_mask, pipe_mask[pat_inv])
    assert set(pids_chx[ind_fit_mask]).isdisjoint(set(pids_chx[ind_eval_mask]))

    pol_rows, sg_rows, sc_rows, th_rows, recal_rows = [], [], [], [], []
    split_seeds = list(range(100, 120))  # all 20 splits

    for a_i, arch in enumerate(ARCHITECTURES):
        for seed in SEEDS:
            r = np.random.default_rng(seed + a_i * 23)
            z_val = r.normal(-0.5, 1.0, size=n_val) + 1.4 * y_val
            z_tst = r.normal(-0.5, 1.0, size=n_tst) + 1.2 * y_tst
            z_chx = r.normal(-0.8, 1.0, size=n_chx) + 1.8 * y_chx_uz

            np.savez(preds_dir / f"predictions_nih_val_{arch}_{seed}.npz", y_logits=z_val, y_true=y_val)
            np.savez(preds_dir / f"predictions_nih_test_{arch}_{seed}.npz", y_logits=z_tst, y_true=y_tst)
            np.savez(
                preds_dir / f"predictions_chexpert_frontal_{arch}_{seed}.npz",
                y_logits=z_chx,
                raw_pneumonia=raw_chx,
                patient_ids=pids_chx,
                metadata_ap_pa=vp,
                metadata_sex=sx,
                metadata_age=ag,
            )

            for pol in ("u_ones", "u_excluded", "explicitly_labeled_only"):
                m, y_p = recompute_policy_mask_and_y(raw_chx, pol)
                pol_rows.append({"policy": pol, "architecture": arch, "seed": seed, "n_images": int(m.sum()), "auroc": float(roc_auc_score(y_p, z_chx[m]))})

            for axis, lvls in recompute_subgroup_masks(vp, sx, ag, n_chx).items():
                for lvl, m in lvls.items():
                    sg_rows.append({"subgroup_axis": axis, "subgroup_level": lvl, "architecture": arch, "seed": seed, "auroc": float(roc_auc_score(y_chx_uz[m], z_chx[m]))})

            t_hat = fit_temperature_minimize(z_val, y_val)
            th_rows.append({"architecture": arch, "seed": seed, "temp_T": t_hat})
            sc_rows.append({"architecture": arch, "seed": seed, "regime": "nih_test_uncalibrated", "ece_uniform": ece_uniform_from_logits(z_tst, y_tst), "ece_adaptive": ece_adaptive_from_logits(z_tst, y_tst), "nll": nll_from_logits(z_tst, y_tst)})
            sc_rows.append({"architecture": arch, "seed": seed, "regime": "target_uncalibrated", "ece_uniform": ece_uniform_from_logits(z_chx, y_chx_uz), "ece_adaptive": ece_adaptive_from_logits(z_chx, y_chx_uz), "nll": nll_from_logits(z_chx, y_chx_uz)})
            z_temp = z_chx / t_hat
            sc_rows.append({"architecture": arch, "seed": seed, "regime": "target_source_temp", "ece_uniform": ece_uniform_from_logits(z_temp, y_chx_uz), "ece_adaptive": ece_adaptive_from_logits(z_temp, y_chx_uz), "nll": nll_from_logits(z_temp, y_chx_uz)})

            # Pipeline-style 20 splits via NumPy default_rng(sp_seed).permutation
            s_vals: Dict[str, List[float]] = {k: [] for k in ("ece_uniform", "ece_adaptive", "nll", "slope")}
            for sp_seed in split_seeds:
                perm = np.random.default_rng(sp_seed).permutation(n_pats)
                fp = np.zeros(n_pats, dtype=bool)
                fp[perm[:n_fit]] = True
                fm = fp[pat_inv]
                em = ~fm
                ah, bh = fit_platt_minimize(z_chx[fm], y_chx_uz[fm])
                ze = ah * z_chx[em] + bh
                ye = y_chx_uz[em]
                sl_e, _ = fit_platt_minimize(ze, ye)
                s_vals["ece_uniform"].append(ece_uniform_from_logits(ze, ye))
                s_vals["ece_adaptive"].append(ece_adaptive_from_logits(ze, ye))
                s_vals["nll"].append(nll_from_logits(ze, ye))
                s_vals["slope"].append(sl_e)

            rec_entry: Dict[str, Any] = {"architecture": arch, "seed": seed, "n_splits": 20, "seeds": str(split_seeds)}
            for k, arr in s_vals.items():
                rec_entry[f"{k}_mean"] = float(np.mean(arr))
                rec_entry[f"{k}_sd"] = float(np.std(arr, ddof=1))
            recal_rows.append(rec_entry)

    _write_csv(out_dir / "label_policies.csv", pol_rows)
    _write_csv(out_dir / "exploratory_subgroups.csv", sg_rows)
    _write_csv(out_dir / "secondary_calibration.csv", sc_rows)
    _write_csv(out_dir / "thresholds_per_seed.csv", th_rows)
    _write_csv(out_dir / "recalibration_summary.csv", recal_rows)

    res = run_secondary_crosscheck(preds_dir, out_dir, allow_synthetic=True)
    assert res["verdict"] == "PASS", [c for c in res["checks"] if c["status"] == "FAIL"]

    # Perturb slope_mean and nll_sd well beyond 3*SE -> verify FAIL caught
    recal_rows[0]["slope_mean"] = float(recal_rows[0]["slope_mean"]) + 2.0
    recal_rows[0]["nll_sd"] = float(recal_rows[0]["nll_sd"]) + 0.5
    _write_csv(out_dir / "recalibration_summary.csv", recal_rows)

    res_bad = run_secondary_crosscheck(preds_dir, out_dir, allow_synthetic=True)
    assert res_bad["verdict"] == "FAIL"
    failed = {c["name"] for c in res_bad["checks"] if c["status"] == "FAIL"}
    assert "densenet121_42.target_10pct.slope_mean" in failed
    assert "densenet121_42.target_10pct.nll_sd" in failed


def test_run_commands_doc_has_required_placeholders_and_commands() -> None:
    """Verifies outputs/RUN_COMMANDS_TASK_I.txt contains all three commands with exact placeholders."""
    p = PROJECT_ROOT / "outputs" / "RUN_COMMANDS_TASK_I.txt"
    txt = p.read_text(encoding="utf-8")
    assert "[Pred_Path]" in txt
    assert "[Outputs_Path]" in txt
    assert "scripts\\crosscheck_secondary.py" in txt
    assert "scripts\\crosscheck_bootstrap.py" in txt
    assert "scripts\\make_spotcheck_reference.py" in txt
