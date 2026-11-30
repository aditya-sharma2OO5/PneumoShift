"""Unit tests for Task H verification scripts, spot-check logic, and strict number audit."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_manuscript_numbers import (
    audit_markdown_file,
    count_significant_digits,
    main as audit_main,
)
from scripts.crosscheck_bootstrap import (
    ARCHITECTURES,
    SEEDS,
    auroc_rankdata,
    run_bootstrap_crosscheck,
    two_sided_pvalue_sec54,
)
from scripts.crosscheck_secondary import (
    ece_adaptive_from_logits,
    ece_uniform_from_logits,
    fit_platt_minimize,
    fit_temperature_minimize,
    nll_from_logits,
    recompute_policy_mask_and_y,
    recompute_subgroup_masks,
    run_secondary_crosscheck,
)
from scripts.make_spotcheck_reference import (
    MODEL_KEYS,
    build_spotcheck_reference,
    compare_spotcheck_logits,
    load_spotcheck_reference,
    main as make_spotcheck_main,
    verify_spotcheck_bundle,
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _assert_no_pneumoshift_imports(script_path: Path) -> None:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pneumoshift"), f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("pneumoshift"), f"Forbidden import {node.module}"


def test_independent_scripts_do_not_import_pneumoshift_analysis() -> None:
    """Confirms bootstrap and secondary crosschecks are strictly independent of src/pneumoshift/analysis."""
    _assert_no_pneumoshift_imports(PROJECT_ROOT / "scripts" / "crosscheck_bootstrap.py")
    _assert_no_pneumoshift_imports(PROJECT_ROOT / "scripts" / "crosscheck_secondary.py")


# ------------------------------------------------------------------------------
# 1. crosscheck_bootstrap.py tests
# ------------------------------------------------------------------------------
def test_crosscheck_bootstrap_pass_and_perturbation_fail(tmp_path: Path) -> None:
    """Verifies clustered rankdata bootstrap passes exact match and fails on point/CI perturbation."""
    preds_dir = tmp_path / "preds"
    out_dir = tmp_path / "out"
    preds_dir.mkdir()
    out_dir.mkdir()

    rng = np.random.default_rng(11)
    n_nih, n_chx = 90, 120
    pids_nih = np.array([f"nih_p{i // 3}" for i in range(n_nih)])
    pids_chx = np.array([f"chx_p{i // 3}" for i in range(n_chx)])
    y_nih = (rng.random(n_nih) < 0.30).astype(np.float64)
    y_chx = (rng.random(n_chx) < 0.30).astype(np.float64)
    raw_chx = np.where(y_chx == 1.0, 1.0, rng.choice([0.0, -1.0, np.nan], size=n_chx))

    for a_i, arch in enumerate(ARCHITECTURES):
        for seed in SEEDS:
            r = np.random.default_rng(seed + 100 * a_i)
            z_nih = r.normal(0.0, 1.0, size=n_nih) + 1.5 * y_nih
            z_chx = r.normal(0.0, 1.0, size=n_chx) + 0.4 * y_chx
            np.savez(preds_dir / f"predictions_nih_test_{arch}_{seed}.npz", y_logits=z_nih, y_true=y_nih, patient_ids=pids_nih)
            np.savez(preds_dir / f"predictions_chexpert_frontal_{arch}_{seed}.npz", y_logits=z_chx, raw_pneumonia=raw_chx, patient_ids=pids_chx)

    # First write placeholder primary_endpoints.csv, compute exact expected from bootstrap, then save
    pe_path = out_dir / "primary_endpoints.csv"
    placeholder = [
        {
            "endpoint_id": "Endpoint_1_Delta_AUROC",
            "architecture": arch,
            "delta_mean": 0.0,
            "delta_ci_lower": 0.0,
            "delta_ci_upper": 0.0,
            "p_value_two_sided": 1.0,
        }
        for arch in ARCHITECTURES
    ]
    _write_csv(pe_path, placeholder)
    res0 = run_bootstrap_crosscheck(preds_dir, out_dir, seed=777, n_resamples=30, allow_synthetic=True, verbose=False)
    assert res0["verdict"] == "FAIL"

    exact_rows = [
        {
            "endpoint_id": "Endpoint_1_Delta_AUROC",
            "architecture": arch,
            "delta_mean": vals["point_estimate"],
            "delta_ci_lower": vals["ci_lower"],
            "delta_ci_upper": vals["ci_upper"],
            "p_value_two_sided": vals["p_value_two_sided"],
        }
        for (ep_id, arch), vals in res0["by_endpoint"].items()
        if ep_id == "Endpoint_1_Delta_AUROC"
    ]
    _write_csv(pe_path, exact_rows)

    res_pass = run_bootstrap_crosscheck(preds_dir, out_dir, seed=777, n_resamples=30, allow_synthetic=True, verbose=False)
    assert res_pass["verdict"] == "PASS"
    assert res_pass["n_pass"] == 6

    # Perturb point estimate by 1e-7 (> 1e-9 tol) and CI lower by 0.01 (> 0.005 tol)
    bad_rows = [dict(r) for r in exact_rows]
    bad_rows[0]["delta_mean"] = float(bad_rows[0]["delta_mean"]) + 1e-7
    bad_rows[1]["delta_ci_lower"] = float(bad_rows[1]["delta_ci_lower"]) - 0.01
    _write_csv(pe_path, bad_rows)

    res_fail = run_bootstrap_crosscheck(preds_dir, out_dir, seed=777, n_resamples=30, allow_synthetic=True, verbose=False)
    assert res_fail["verdict"] == "FAIL"
    assert res_fail["n_fail"] == 2


def test_sec54_pvalue_and_rankdata_ties() -> None:
    """Checks Section 5.4 continuity-corrected p-value and rankdata AUROC ties."""
    assert two_sided_pvalue_sec54(np.ones(99)) == pytest.approx(2.0 / 100.0)
    assert two_sided_pvalue_sec54(np.concatenate([np.ones(50), -np.ones(50)])) == pytest.approx(1.0)
    # Exact tie handling: 2 pos at 1.0/0.0 and 2 neg at 0.0/-1.0 -> concordant (2 + 1.5)/4 = 0.875
    auc = auroc_rankdata(np.array([1.0, 0.0, 0.0, -1.0]), np.array([1.0, 1.0, 0.0, 0.0]))
    assert auc == pytest.approx(0.875)


# ------------------------------------------------------------------------------
# 2. crosscheck_secondary.py tests
# ------------------------------------------------------------------------------
def test_crosscheck_secondary_all_subchecks_and_perturbation(tmp_path: Path) -> None:
    """Verifies subchecks (a)-(e) pass from raw logits/labels even if stored masks differ, and detect perturbations."""
    preds_dir = tmp_path / "preds"
    out_dir = tmp_path / "out"
    preds_dir.mkdir()
    out_dir.mkdir()

    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(77)
    n_val, n_tst, n_chx = 120, 130, 1600
    y_val = (rng.random(n_val) < 0.25).astype(np.float64)
    y_tst = (rng.random(n_tst) < 0.25).astype(np.float64)
    raw_chx = rng.choice([1.0, 0.0, -1.0, np.nan], size=n_chx, p=[0.28, 0.17, 0.20, 0.35])
    y_chx_uz = np.where(raw_chx == 1.0, 1.0, 0.0)
    pids_chx = np.array([f"pat_{i // 2}" for i in range(n_chx)])
    vp = rng.choice(["AP", "PA", ""], size=n_chx, p=[0.6, 0.35, 0.05])
    sx = rng.choice(["Female", "Male", ""], size=n_chx, p=[0.45, 0.50, 0.05])
    ag = rng.choice([25.0, 50.0, 72.0, np.nan], size=n_chx, p=[0.25, 0.35, 0.35, 0.05])

    pol_rows, sg_rows, sc_rows, th_rows, recal_rows = [], [], [], [], []
    split_seeds = list(range(100, 120))

    for a_i, arch in enumerate(ARCHITECTURES):
        for seed in SEEDS:
            r = np.random.default_rng(seed + a_i * 17)
            z_val = r.normal(-0.5, 1.1, size=n_val) + 1.5 * y_val
            z_tst = r.normal(-0.5, 1.1, size=n_tst) + 1.3 * y_tst
            z_chx = r.normal(-0.8, 1.0, size=n_chx) + 1.8 * y_chx_uz

            np.savez(preds_dir / f"predictions_nih_val_{arch}_{seed}.npz", y_logits=z_val, y_true=y_val)
            np.savez(preds_dir / f"predictions_nih_test_{arch}_{seed}.npz", y_logits=z_tst, y_true=y_tst)
            # Deliberately put wrong stored mask_u_excluded to prove script recomputes from raw_pneumonia
            np.savez(
                preds_dir / f"predictions_chexpert_frontal_{arch}_{seed}.npz",
                y_logits=z_chx,
                raw_pneumonia=raw_chx,
                mask_u_excluded=np.zeros(n_chx, dtype=bool),
                patient_ids=pids_chx,
                metadata_ap_pa=vp,
                metadata_sex=sx,
                metadata_age=ag,
            )

            for pol in ("u_ones", "u_excluded", "explicitly_labeled_only"):
                m, y_p = recompute_policy_mask_and_y(raw_chx, pol)
                pol_rows.append({"policy": pol, "architecture": arch, "seed": seed, "n_images": int(m.sum()), "auroc": float(roc_auc_score(y_p, z_chx[m]))})

            sg_masks = recompute_subgroup_masks(vp, sx, ag, n_chx)
            for axis, lvls in sg_masks.items():
                for lvl, m in lvls.items():
                    sg_rows.append({"subgroup_axis": axis, "subgroup_level": lvl, "architecture": arch, "seed": seed, "auroc": float(roc_auc_score(y_chx_uz[m], z_chx[m]))})

            t_hat = fit_temperature_minimize(z_val, y_val)
            th_rows.append({"architecture": arch, "seed": seed, "temp_T": t_hat})

            sc_rows.append({"architecture": arch, "seed": seed, "regime": "nih_test_uncalibrated", "ece_uniform": ece_uniform_from_logits(z_tst, y_tst), "ece_adaptive": ece_adaptive_from_logits(z_tst, y_tst), "nll": nll_from_logits(z_tst, y_tst)})
            sc_rows.append({"architecture": arch, "seed": seed, "regime": "target_uncalibrated", "ece_uniform": ece_uniform_from_logits(z_chx, y_chx_uz), "ece_adaptive": ece_adaptive_from_logits(z_chx, y_chx_uz), "nll": nll_from_logits(z_chx, y_chx_uz)})
            z_temp = z_chx / t_hat
            sc_rows.append({"architecture": arch, "seed": seed, "regime": "target_source_temp", "ece_uniform": ece_uniform_from_logits(z_temp, y_chx_uz), "ece_adaptive": ece_adaptive_from_logits(z_temp, y_chx_uz), "nll": nll_from_logits(z_temp, y_chx_uz)})

            upats, pat_inv = np.unique(pids_chx, return_inverse=True)
            n_pats = len(upats)
            n_fit = max(1, int(round(0.10 * n_pats)))
            s_vals: Dict[str, List[float]] = {k: [] for k in ("ece_uniform", "ece_adaptive", "nll", "slope")}
            for sp_seed in split_seeds:
                perm = np.random.default_rng(sp_seed).permutation(n_pats)
                fit_p = np.zeros(n_pats, dtype=bool)
                fit_p[perm[:n_fit]] = True
                fm = fit_p[pat_inv]
                em = ~fm
                ah, bh = fit_platt_minimize(z_chx[fm], y_chx_uz[fm])
                ze = ah * z_chx[em] + bh
                ye = y_chx_uz[em]
                sl_e, _ = fit_platt_minimize(ze, ye)
                s_vals["ece_uniform"].append(ece_uniform_from_logits(ze, ye))
                s_vals["ece_adaptive"].append(ece_adaptive_from_logits(ze, ye))
                s_vals["nll"].append(nll_from_logits(ze, ye))
                s_vals["slope"].append(sl_e)
            rec_entry: Dict[str, Any] = {"architecture": arch, "seed": seed, "n_splits": len(split_seeds), "seeds": str(split_seeds)}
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

    # Perturb temp_T beyond 1e-4 -> verify FAIL caught accurately
    th_rows[0]["temp_T"] = float(th_rows[0]["temp_T"]) + 5e-3
    _write_csv(out_dir / "thresholds_per_seed.csv", th_rows)
    res_bad = run_secondary_crosscheck(preds_dir, out_dir, allow_synthetic=True)
    assert res_bad["verdict"] == "FAIL"
    assert any(c["status"] == "FAIL" and "source_temp_T" in c["name"] for c in res_bad["checks"])


# ------------------------------------------------------------------------------
# 3. make_spotcheck_reference.py & notebook tests
# ------------------------------------------------------------------------------
def test_spotcheck_reference_and_comparison_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Tests 500/N spot-check sampling (no metrics printed), NaN-aware label join, and comparison fail gates."""
    preds_dir = tmp_path / "preds"
    preds_dir.mkdir()
    rng = np.random.default_rng(99)
    n_tot = 60
    paths = np.array([f"CheXpert-v1.0-small/train/patient{10000 + i:05d}/study1/view1_frontal.jpg" for i in range(n_tot)])
    pids = np.array([f"patient{10000 + i:05d}" for i in range(n_tot)])
    raw_lbls = rng.choice([1.0, 0.0, -1.0, np.nan], size=n_tot, p=[0.2, 0.1, 0.2, 0.5])

    # Write synthetic full train.csv with 80 rows (including extra un-sampled rows)
    train_csv = tmp_path / "train.csv"
    with open(train_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Path", "Pneumonia"])
        for p, v in zip(paths, raw_lbls):
            w.writerow([p, "" if np.isnan(v) else f"{v:.1f}"])
        for j in range(20):
            w.writerow([f"CheXpert-v1.0-small/train/patient99{j:03d}/study1/view1_frontal.jpg", "0.0"])

    base_logits: Dict[str, np.ndarray] = {}
    for mkey in MODEL_KEYS:
        arch, seed_s = mkey.rsplit("_", 1)
        mat = rng.normal(-1.0, 2.0, size=(n_tot, 8)).astype(np.float32)
        base_logits[mkey] = mat
        np.savez(
            preds_dir / f"predictions_chexpert_frontal_{arch}_{seed_s}.npz",
            y_logits=mat,
            metadata_path=paths,
            raw_pneumonia=raw_lbls,
            patient_ids=pids,
        )

    out_npz = tmp_path / "spotcheck_reference.npz"
    rc = make_spotcheck_main(["--preds-dir", str(preds_dir), "--out", str(out_npz), "--n-samples", "20", "--seed", "2026", "--allow-synthetic"])
    assert rc == 0
    captured = capsys.readouterr().out.lower()
    assert "auroc" not in captured and "ece" not in captured and "nll" not in captured

    ref = load_spotcheck_reference(out_npz)
    assert ref["n_samples"] == 20
    assert len(ref["row_indices"]) == 20
    assert all(ref["logits"][k].shape == (20, 8) for k in MODEL_KEYS)

    # Exact tiny fp16-like jitter -> PASS
    jitter = np.random.default_rng(5)
    fresh_pass = {
        k: ref["logits"][k].astype(np.float64) + jitter.uniform(-0.002, 0.002, size=(20, 8))
        for k in MODEL_KEYS
    }
    rep_ok = verify_spotcheck_bundle(ref, fresh_pass, train_csv)
    assert rep_ok["verdict"] == "PASS"
    assert rep_ok["label_join"]["n_matched"] == 20

    # Max |diff| > 0.05 -> FAIL and records exceeding row & logit details
    fresh_diff_bad = {k: np.array(v, copy=True) for k, v in fresh_pass.items()}
    fresh_diff_bad["densenet121_42"][0, 5] += 0.06
    rep_diff_bad = verify_spotcheck_bundle(ref, fresh_diff_bad, train_csv)
    assert rep_diff_bad["verdict"] == "FAIL"
    bad_m = rep_diff_bad["per_model"]["densenet121_42"]
    assert not bad_m["passed"]
    assert bad_m["n_exceeding_rows"] == 1
    assert bad_m["n_exceeding_elements"] == 1
    assert bad_m["exceeding_rows"][0]["sampled_pos"] == 0
    assert bad_m["exceeding_rows"][0]["class_name"] == "Pneumonia"
    assert bad_m["exceeding_rows"][0]["abs_diff"] > 0.05

    # Pearson r < 0.9999 (sign-flip / scaled noise) -> FAIL even if abs diff check were tested
    comp_r_bad = compare_spotcheck_logits(
        np.linspace(0.0, 0.04, 80).reshape(10, 8),
        np.linspace(0.04, 0.0, 80).reshape(10, 8),
        max_abs_tol=0.05,
        min_r=0.9999,
    )
    assert not comp_r_bad["passed"] and comp_r_bad["pearson_r"] < 0.0

    # Label join mismatch (change a sampled row in train.csv from NaN or value to flipped value) -> FAIL
    bad_csv = tmp_path / "train_bad.csv"
    rows = list(csv.DictReader(open(train_csv, encoding="utf-8")))
    first_sampled = str(ref["metadata_path"][0])
    for r in rows:
        if r["Path"] == first_sampled:
            r["Pneumonia"] = "0.0" if r["Pneumonia"] in ("", "1.0", "-1.0") else "1.0"
    with open(bad_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Path", "Pneumonia"])
        w.writeheader()
        w.writerows(rows)
    rep_lbl_bad = verify_spotcheck_bundle(ref, fresh_pass, bad_csv)
    assert rep_lbl_bad["verdict"] == "FAIL"
    assert not rep_lbl_bad["label_join"]["passed"]


def test_kaggle_spotcheck_notebook_structure_and_ast() -> None:
    """Validates notebooks/kaggle_spotcheck_chexpert.ipynb cells, AST syntax, tag check, and batch_size=1."""
    nb_path = PROJECT_ROOT / "notebooks" / "kaggle_spotcheck_chexpert.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    full_text = "".join("".join(c["source"]) for c in nb["cells"])

    for src in code_sources:
        ast.parse(src)

    assert 'TAG = "spotcheck-v2"' in full_text
    assert "class PneumoShiftModel" in full_text
    assert "self.linear = nn.Linear" in full_text
    assert "git" in full_text and "--exact-match" in full_text
    assert "checkpoint_manifest.json" in full_text
    assert "BATCH_SIZE = 1" in full_text
    assert "exceeding_rows" in full_text
    assert "SMOKE_TEST" in full_text
    assert "torch.amp.autocast" in full_text and "float16" in full_text
    assert "kaggle_infer_old_checkpoints.ipynb" in full_text


# ------------------------------------------------------------------------------
# 4. strict number audit tests
# ------------------------------------------------------------------------------
def test_audit_strict_mode_and_outputs(tmp_path: Path) -> None:
    """Tests sig-digit counting, half-ULP strict results-key requirement, and report outputs."""
    assert count_significant_digits("0.675") == 3
    assert count_significant_digits("0.0837") == 3
    assert count_significant_digits("0.001") == 1
    assert count_significant_digits("2,000") == 1
    assert count_significant_digits("191,027") == 6
    assert count_significant_digits("2.45%") == 3

    res_json = tmp_path / "results.json"
    res_json.write_text(json.dumps({
        "cohort_summary": {"source_test": {"n_images": 22744, "n_pos_images": 491, "image_prevalence": 0.02158811115, "n_patients": 2518}},
        "auroc": 0.67514,
    }), encoding="utf-8")
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    allow = tmp_path / "allow.json"
    allow.write_text(json.dumps({"entries": [
        {"token": "8", "category": "proto", "source": "classes"},
        {"token": "2018", "category": "year", "source": "Zech 2018"},
    ]}), encoding="utf-8")

    # Good doc: 0.675 within half-ULP of 0.67514; 22,744 exact; 2.16% matches 0.021588; '8' < 3 sig allowlist
    good_md = tmp_path / "good.md"
    good_md.write_text("Classes 8 on 22,744 scans (2.16%), AUROC 0.675.", encoding="utf-8")
    out_good = audit_markdown_file(good_md, res_json, csv_dir, allow, strict=True)
    assert out_good["gt3_strict_failures_count"] == 0

    # Rounding violation (0.676 vs 0.67514) AND allowlist-only >=3 sig token ('2018')
    bad_md = tmp_path / "bad.md"
    bad_md.write_text("See Zech 2018; wrong AUROC 0.676 vs 0.675 across 22,744 scans.", encoding="utf-8")
    out_bad = audit_markdown_file(bad_md, res_json, csv_dir, allow, strict=True)
    assert out_bad["gt3_strict_failures_count"] == 2
    bad_tokens = {r["token"]: r["strict_status"] for r in out_bad["strict_failures"]}
    assert bad_tokens["2018"] == "FAIL_ALLOWLIST_ONLY"
    assert bad_tokens["0.676"] == "FAIL_UNMATCHED"

    strict_out = tmp_path / "strict.txt"
    rand_out = tmp_path / "rand25.txt"
    rc = audit_main([
        "--doc", str(good_md),
        "--results-json", str(res_json),
        "--csv-dir", str(csv_dir),
        "--allowlist", str(allow),
        "--strict",
        "--strict-out", str(strict_out),
        "--random-out", str(rand_out),
        "--report-out", str(tmp_path / "rep.txt"),
    ])
    assert rc == 0
    assert strict_out.is_file() and "cohort_summary.source_test.n_images" in strict_out.read_text(encoding="utf-8")
    assert rand_out.is_file() and "Line " in rand_out.read_text(encoding="utf-8")
