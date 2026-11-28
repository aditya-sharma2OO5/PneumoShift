"""Unit tests for independent cross-check (Part A) and manuscript number audit (Part A/B)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pytest
import scipy.special
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_manuscript_numbers import audit_markdown_file
from scripts.crosscheck_transfer import (
    ARCHITECTURES,
    SEEDS,
    _nll_from_logits,
    _select_tau_sens90,
    run_crosscheck,
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _build_synthetic_crosscheck_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Builds matching stamped synthetic .npz predictions and expected pipeline CSVs."""
    preds_dir = tmp_path / "preds"
    out_dir = tmp_path / "out"
    preds_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    n_val, n_test, n_chx = 120, 140, 200
    y_val = (rng.random(n_val) < 0.25).astype(np.float64)
    y_test = (rng.random(n_test) < 0.25).astype(np.float64)
    raw_chx = rng.choice([1.0, 0.0, -1.0, np.nan], size=n_chx, p=[0.20, 0.05, 0.15, 0.60])
    y_chx = np.where(raw_chx == 1.0, 1.0, 0.0)

    vp = rng.choice(["AP", "PA", ""], size=n_chx, p=[0.7, 0.25, 0.05])
    sx = rng.choice(["Female", "Male", "Unknown"], size=n_chx, p=[0.45, 0.50, 0.05])
    ag = rng.choice([25.0, 52.0, 74.0, np.nan], size=n_chx, p=[0.2, 0.4, 0.35, 0.05])

    thresh_rows: List[Dict[str, Any]] = []
    pse_rows: List[Dict[str, Any]] = []
    seccal_rows: List[Dict[str, Any]] = []
    pol_rows: List[Dict[str, Any]] = []
    sg_rows: List[Dict[str, Any]] = []

    for a_i, arch in enumerate(ARCHITECTURES):
        for s_i, seed in enumerate(SEEDS):
            r = np.random.default_rng(seed + a_i * 10)
            z_val = r.normal(-0.5, 1.2, size=n_val) + 1.1 * y_val
            z_test = r.normal(-0.5, 1.2, size=n_test) + 1.0 * y_test
            z_chx = r.normal(-0.4, 1.1, size=n_chx) + 0.7 * y_chx

            np.savez(
                preds_dir / f"predictions_nih_val_{arch}_{seed}.npz",
                data_source="real_inference",
                run_id="mock_v1",
                y_logits=z_val,
                y_true=y_val,
            )
            np.savez(
                preds_dir / f"predictions_nih_test_{arch}_{seed}.npz",
                data_source="real_inference",
                run_id="mock_v1",
                y_logits=z_test,
                y_true=y_test,
            )
            np.savez(
                preds_dir / f"predictions_chexpert_frontal_{arch}_{seed}.npz",
                data_source="real_inference",
                run_id="mock_v1",
                y_logits=z_chx,
                raw_pneumonia=raw_chx,
                metadata_ap_pa=vp,
                metadata_sex=sx,
                metadata_age=ag,
            )

            tau90 = _select_tau_sens90(y_val, z_val)
            lr_val = LogisticRegression(C=np.inf, tol=1e-12, max_iter=2000).fit(z_val.reshape(-1, 1), y_val.astype(int))
            pa, pb = float(lr_val.coef_[0][0]), float(lr_val.intercept_[0])
            thresh_rows.append({"architecture": arch, "seed": seed, "tau_sens90": tau90, "platt_a": pa, "platt_b": pb})

            def _stats(y_vec: np.ndarray, z_vec: np.ndarray) -> Dict[str, float]:
                p = scipy.special.expit(z_vec)
                pred = p >= tau90
                tp = int(np.sum(pred & (y_vec == 1.0)))
                fp = int(np.sum(pred & (y_vec == 0.0)))
                tn = int(np.sum((~pred) & (y_vec == 0.0)))
                fn = int(np.sum((~pred) & (y_vec == 1.0)))
                prev = float(y_vec.mean())
                brier = float(np.mean((p - y_vec) ** 2))
                lr = LogisticRegression(C=np.inf, tol=1e-12, max_iter=2000).fit(z_vec.reshape(-1, 1), y_vec.astype(int))
                return {
                    "auroc": float(roc_auc_score(y_vec, p)),
                    "prevalence": prev,
                    "nll": _nll_from_logits(z_vec, y_vec),
                    "brier": brier,
                    "bss": float(1.0 - brier / (prev * (1.0 - prev))),
                    "slope": float(lr.coef_[0][0]),
                    "intercept": float(lr.intercept_[0]),
                    "sens": float(tp / (tp + fn)),
                    "spec": float(tn / (tn + fp)),
                    "ppv": float(tp / (tp + fp)),
                }

            sn_u = _stats(y_test, z_test)
            sc_u = _stats(y_chx, z_chx)
            sn_p = _stats(y_test, pa * z_test + pb)
            sc_p = _stats(y_chx, pa * z_chx + pb)

            for reg, d in (
                ("nih_test_uncalibrated", sn_u),
                ("target_uncalibrated", sc_u),
                ("nih_test_source_platt", sn_p),
                ("target_source_platt", sc_p),
            ):
                seccal_rows.append({"architecture": arch, "seed": seed, "regime": reg, **d})

            for mk, k_s in (("sens_tau_sens90", "sens"), ("spec_tau_sens90", "spec"), ("ppv_tau_sens90", "ppv")):
                pse_rows.append({"architecture": arch, "seed": seed, "metric": mk, "nih_test": sn_u[k_s], "target": sc_u[k_s]})

            pol_rows.append({
                "policy": "u_zeros",
                "architecture": arch,
                "seed": seed,
                "n_images": n_chx,
                "n_pos_images": int(y_chx.sum()),
                "image_prevalence": float(y_chx.mean()),
            })

            for axis, masks in (
                ("projection", {"AP": vp == "AP", "PA": vp == "PA"}),
                ("sex", {"Female": sx == "Female", "Male": sx == "Male"}),
                ("age_band", {"<40": np.isfinite(ag) & (ag < 40), "40-64": np.isfinite(ag) & (ag >= 40) & (ag < 65), ">=65": np.isfinite(ag) & (ag >= 65)}),
            ):
                for lvl, m in masks.items():
                    sg_rows.append({
                        "subgroup_axis": axis,
                        "subgroup_level": lvl,
                        "architecture": arch,
                        "seed": seed,
                        "n_images": int(m.sum()),
                        "n_pos_images": int(y_chx[m].sum()),
                    })

    _write_csv(out_dir / "thresholds_per_seed.csv", thresh_rows)
    _write_csv(out_dir / "per_seed_endpoints.csv", pse_rows)
    _write_csv(out_dir / "secondary_calibration.csv", seccal_rows)
    _write_csv(out_dir / "label_policies.csv", pol_rows)
    _write_csv(out_dir / "exploratory_subgroups.csv", sg_rows)
    return preds_dir, out_dir


def test_crosscheck_passes_on_matching_synthetic_fixture(tmp_path: Path) -> None:
    """Verifies independent cross-check passes all assertions on an exact synthetic fixture."""
    preds_dir, out_dir = _build_synthetic_crosscheck_fixture(tmp_path)
    res = run_crosscheck(preds_dir, out_dir)
    assert res["verdict"] == "PASS", [c for c in res["checks"] if c["status"] == "FAIL"]
    assert res["n_fail"] == 0
    assert res["total_checks"] > 100


def test_crosscheck_detects_perturbed_auroc_and_count(tmp_path: Path) -> None:
    """Verifies cross-check fails cleanly when a CSV metric is deliberately perturbed."""
    preds_dir, out_dir = _build_synthetic_crosscheck_fixture(tmp_path)
    sec_path = out_dir / "secondary_calibration.csv"
    with open(sec_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    # Perturb AUROC on first row beyond 1e-9 tolerance
    rows[0]["auroc"] = str(float(rows[0]["auroc"]) + 5e-4)
    _write_csv(sec_path, rows)

    res = run_crosscheck(preds_dir, out_dir)
    assert res["verdict"] == "FAIL"
    assert any(c["status"] == "FAIL" and "auroc" in c["name"] for c in res["checks"])


def test_audit_manuscript_numbers_detects_unmatched(tmp_path: Path) -> None:
    """Verifies manuscript number audit catches untraceable numbers and passes verified ones."""
    res_json = tmp_path / "results.json"
    res_json.write_text(json.dumps({"cohort_summary": {"source_test": {"n_images": 100, "n_pos_images": 5, "image_prevalence": 0.05, "n_patients": 50}}}), encoding="utf-8")
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    allow = tmp_path / "allow.json"
    allow.write_text(json.dumps({"entries": [{"token": "2024", "category": "year", "source": "test"}]}), encoding="utf-8")

    md = tmp_path / "doc.md"
    md.write_text("Evaluated 100 images in 2024; bogus claim 99.99%.", encoding="utf-8")
    out = audit_markdown_file(md, res_json, csv_dir, allow)
    assert out["unmatched_count"] == 1
    assert out["unmatched"][0]["token"] == "99.99%"
    assert out["unmatched"][0]["line"] == 1
