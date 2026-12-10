"""Standalone read-only verification script for Task J paper claims and auxiliary counts.

VERIFICATION ONLY, NOT A NEW ANALYSIS:
- Reads frozen results.json, pipeline CSVs, NIH split CSVs, Downloads/train.csv, and
  provenance-verified oldckpt_real_v1 predictions.
- Never modifies results.json or any existing CSV.
- Every section prints sample counts so every number is independently reproducible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for p in (PROJECT_ROOT, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pneumoshift.analysis.metrics import (
    compute_operating_metrics,
    extract_subgroup_masks,
    select_thresholds,
)
from pneumoshift.analysis.provenance import (
    ARCHITECTURES,
    SEEDS,
    load_real_run_bundle,
)


EXPECTED_TAU_SENS90: Dict[str, float] = {
    "densenet121_42": 0.0560136121,
    "densenet121_1337": 0.1092017326,
    "densenet121_2024": 0.1399752854,
    "efficientnet_b0_42": 0.0365462902,
    "efficientnet_b0_1337": 0.1329529026,
    "efficientnet_b0_2024": 0.1121958613,
}

TABLE5_AGE_TARGETS: Dict[tuple[str, str], Dict[str, float]] = {
    ("densenet121", "<40"): {"sens": 0.919, "spec": 0.155},
    ("densenet121", ">=65"): {"sens": 0.982, "spec": 0.034},
    ("efficientnet_b0", "<40"): {"sens": 0.932, "spec": 0.122},
    ("efficientnet_b0", ">=65"): {"sens": 0.981, "spec": 0.042},
}

TABLE5_MARGINAL_TARGETS: Dict[str, int] = {
    "AP": 161590,
    "PA": 29420,
    "Female": 78875,
    "Male": 112151,
}

TABLE1_DELONG_MAX_TARGETS: Dict[str, float] = {
    "densenet121": 4.82e-11,
    "efficientnet_b0": 5.98e-06,
}


def verify_2a_nih_test_specificity_at_test_tau90(bundle: Dict[str, Any], out: List[str]) -> None:
    out.append("=" * 80)
    out.append("[2a] VERIFICATION ONLY, NOT A NEW ANALYSIS")
    out.append("NIH-test specificity at highest threshold with NIH-test sensitivity >= 0.90")
    out.append("IMPORTANT: Threshold chosen ON NIH TEST itself; NOT the pipeline's NIH-val tau_sens90.")
    out.append("-" * 80)

    y_test = np.asarray(bundle["source_test"]["y_true"], dtype=np.float64)
    n_total = int(len(y_test))
    n_pos = int((y_test == 1.0).sum())
    n_neg = int((y_test == 0.0).sum())
    out.append(f"Counts used (NIH test): N_total={n_total}, N_pos={n_pos}, N_neg={n_neg}")

    for arch in ARCHITECTURES:
        taus: List[float] = []
        sens_list: List[float] = []
        spec_list: List[float] = []
        for seed in SEEDS:
            mkey = f"{arch}_{seed}"
            z_test = np.asarray(bundle["models"][mkey]["nih_test_logits"], dtype=np.float64)
            tau_test = float(select_thresholds(y_test, z_test)["tau_sens90"])
            op = compute_operating_metrics(y_test, z_test, tau_test)
            taus.append(tau_test)
            sens_list.append(float(op["sensitivity"]))
            spec_list.append(float(op["specificity"]))
            out.append(
                f"  {mkey:22s}: tau_nih_test={tau_test:.10f} | "
                f"sens={op['sensitivity']:.6f} ({op['tp']}/{n_pos}) | "
                f"spec={op['specificity']:.6f} ({op['tn']}/{n_neg}) | "
                f"tp={op['tp']} fn={op['fn']} tn={op['tn']} fp={op['fp']}"
            )
        out.append(
            f"  {arch} 3-seed mean +- SD (ddof=1): "
            f"tau={np.mean(taus):.6f} +- {np.std(taus, ddof=1):.6f} | "
            f"sens={np.mean(sens_list):.6f} +- {np.std(sens_list, ddof=1):.6f} | "
            f"spec={np.mean(spec_list):.6f} +- {np.std(spec_list, ddof=1):.6f}"
        )


def verify_2b_nih_split_projections(nih_splits_dir: Path, out: List[str]) -> None:
    out.append("")
    out.append("=" * 80)
    out.append("[2b] VERIFICATION ONLY, NOT A NEW ANALYSIS")
    out.append("NIH ChestX-ray14 split projection counts and shares (from view_position column)")
    out.append("-" * 80)

    for split_name, fname in (("train", "nih_train.csv"), ("val", "nih_val.csv"), ("test", "nih_test.csv")):
        fpath = nih_splits_dir / fname
        df = pd.read_csv(fpath)
        n_total = int(len(df))
        vp = df["view_position"].fillna("MISSING").astype(str).str.strip().str.upper()
        n_ap = int((vp == "AP").sum())
        n_pa = int((vp == "PA").sum())
        other_mask = ~((vp == "AP") | (vp == "PA"))
        n_other = int(other_mask.sum())
        other_breakdown = vp[other_mask].value_counts().to_dict() if n_other > 0 else {}

        n_pos_str = ""
        if "Pneumonia" in df.columns:
            p_tot = int((df["Pneumonia"] == 1).sum())
            p_ap = int(((df["Pneumonia"] == 1) & (vp == "AP")).sum())
            p_pa = int(((df["Pneumonia"] == 1) & (vp == "PA")).sum())
            n_pos_str = f" | Pneumonia pos={p_tot} (AP={p_ap}, PA={p_pa})"

        out.append(
            f"  NIH {split_name:5s} ({fname}): N={n_total:,} | "
            f"AP={n_ap:,} ({100.0 * n_ap / n_total:.4f}%) | "
            f"PA={n_pa:,} ({100.0 * n_pa / n_total:.4f}%) | "
            f"other/missing={n_other:,} ({100.0 * n_other / n_total:.4f}%) "
            f"other_values={other_breakdown}{n_pos_str}"
        )


def verify_2c_chexpert_age_band_operating_points(
    bundle: Dict[str, Any],
    thresholds_csv: Path,
    out: List[str],
) -> None:
    out.append("")
    out.append("=" * 80)
    out.append("[2c] VERIFICATION ONLY, NOT A NEW ANALYSIS")
    out.append("CheXpert sensitivity & specificity at NIH-val tau_sens90 by age band and architecture")
    out.append("-" * 80)

    th_df = pd.read_csv(thresholds_csv)
    tau_map: Dict[str, float] = {}
    out.append(f"Thresholds from {thresholds_csv}:")
    for _, r in th_df.iterrows():
        mkey = f"{r['architecture']}_{int(r['seed'])}"
        tau_val = float(r["tau_sens90"])
        tau_map[mkey] = tau_val
        exp = EXPECTED_TAU_SENS90[mkey]
        diff = abs(tau_val - exp)
        status = "MATCH" if diff <= 1e-6 else "MISMATCH"
        out.append(
            f"  {mkey:22s}: csv={tau_val:.10f} vs expected={exp:.10f} | abs_diff={diff:.3e} -> {status} (tol 1e-6)"
        )

    raw_tgt = np.asarray(bundle["target"]["raw_pneumonia"], dtype=np.float64)
    y_chx = np.where(raw_tgt == 1.0, 1.0, 0.0)
    age_arr = bundle["target"]["age"]
    subgroups = extract_subgroup_masks(view_position=None, sex=None, age=age_arr, n_rows=len(y_chx))
    age_masks = subgroups["age_band"]

    n_total = int(len(y_chx))
    n_pos_total = int((y_chx == 1.0).sum())
    covered = np.zeros(n_total, dtype=bool)
    for m in age_masks.values():
        covered |= m
    n_missing_age = int((~covered).sum())
    out.append(
        f"Counts used (CheXpert u_zeros): N_total={n_total:,}, N_pos={n_pos_total:,}, "
        f"N_neg={n_total - n_pos_total:,}, missing/invalid_age={n_missing_age}"
    )

    for band in ("<40", "40-64", ">=65"):
        mask = age_masks[band]
        y_b = y_chx[mask]
        nb = int(len(y_b))
        nb_pos = int((y_b == 1.0).sum())
        nb_neg = nb - nb_pos
        out.append(f"  Age band {band:5s}: N={nb:,} (pos={nb_pos:,}, neg={nb_neg:,}, prev={100.0 * nb_pos / nb:.4f}%)")
        for arch in ARCHITECTURES:
            sens_vals: List[float] = []
            spec_vals: List[float] = []
            for seed in SEEDS:
                mkey = f"{arch}_{seed}"
                z_b = np.asarray(bundle["models"][mkey]["target_logits"][mask], dtype=np.float64)
                op = compute_operating_metrics(y_b, z_b, tau_map[mkey])
                sens_vals.append(float(op["sensitivity"]))
                spec_vals.append(float(op["specificity"]))
                out.append(
                    f"    {mkey:22s}: sens={op['sensitivity']:.6f} ({op['tp']}/{nb_pos}) | "
                    f"spec={op['specificity']:.6f} ({op['tn']}/{nb_neg}) | "
                    f"tp={op['tp']} fn={op['fn']} tn={op['tn']} fp={op['fp']}"
                )
            m_sens = float(np.mean(sens_vals))
            sd_sens = float(np.std(sens_vals, ddof=1))
            m_spec = float(np.mean(spec_vals))
            sd_spec = float(np.std(spec_vals, ddof=1))
            cmp_msg = ""
            if (arch, band) in TABLE5_AGE_TARGETS:
                tgt = TABLE5_AGE_TARGETS[(arch, band)]
                s_ok = "MATCH" if f"{m_sens:.3f}" == f"{tgt['sens']:.3f}" else "MISMATCH"
                p_ok = "MATCH" if f"{m_spec:.3f}" == f"{tgt['spec']:.3f}" else "MISMATCH"
                cmp_msg = (
                    f" | Table 5 compare (3 dec): "
                    f"sens={m_sens:.3f} vs {tgt['sens']:.3f} [{s_ok}], "
                    f"spec={m_spec:.3f} vs {tgt['spec']:.3f} [{p_ok}]"
                )
            out.append(
                f"    {arch:16s} 3-seed mean +- SD: sens={m_sens:.6f} +- {sd_sens:.6f} | "
                f"spec={m_spec:.6f} +- {sd_spec:.6f}{cmp_msg}"
            )


def verify_2d_chexpert_raw_csv(chexpert_csv: Path, out: List[str]) -> None:
    out.append("")
    out.append("=" * 80)
    out.append("[2d] VERIFICATION ONLY, NOT A NEW ANALYSIS")
    out.append(f"CheXpert train.csv frontal projection & sex counts + positives ({chexpert_csv})")
    out.append("-" * 80)

    df = pd.read_csv(chexpert_csv, usecols=["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", "Pneumonia"])
    n_raw = int(len(df))
    fl_clean = df["Frontal/Lateral"].fillna("MISSING").astype(str).str.strip()
    n_frontal = int((fl_clean == "Frontal").sum())
    n_not_lat = int((fl_clean.str.lower() != "lateral").sum())
    out.append(
        f"Counts used: raw_total={n_raw:,} | Frontal/Lateral=='Frontal': {n_frontal:,} | "
        f"!='Lateral': {n_not_lat:,} | Frontal/Lateral breakdown: {fl_clean.value_counts().to_dict()}"
    )

    fr = df[fl_clean != "Lateral"].copy()
    pneu_pos = fr["Pneumonia"] == 1.0
    pneu_unc = fr["Pneumonia"] == -1.0
    pneu_neg = fr["Pneumonia"] == 0.0
    pneu_nan = fr["Pneumonia"].isna()
    out.append(
        f"Frontal Pneumonia raw values (N={len(fr):,}): 1.0={int(pneu_pos.sum()):,}, "
        f"-1.0={int(pneu_unc.sum()):,}, 0.0={int(pneu_neg.sum()):,}, NaN={int(pneu_nan.sum()):,}"
    )

    # Projection breakdown
    ap_pa = fr["AP/PA"].fillna("MISSING").astype(str).str.strip()
    proj_groups = {
        "AP": ap_pa == "AP",
        "PA": ap_pa == "PA",
        "other/missing": ~((ap_pa == "AP") | (ap_pa == "PA")),
    }
    out.append("Frontal projection counts:")
    for lbl, m in proj_groups.items():
        cnt = int(m.sum())
        pos = int((m & pneu_pos).sum())
        extra = ""
        if lbl in TABLE5_MARGINAL_TARGETS:
            tval = TABLE5_MARGINAL_TARGETS[lbl]
            extra = f" | vs Table 5 ({tval:,}): {'MATCH' if cnt == tval else 'MISMATCH'}"
        if lbl == "other/missing" and cnt > 0:
            extra = f" | raw_values={ap_pa[m].value_counts().to_dict()}"
        out.append(
            f"  {lbl:15s}: N={cnt:,} ({100.0 * cnt / len(fr):.4f}%) | "
            f"positives(1.0)={pos:,} (prev={100.0 * pos / max(cnt, 1):.4f}%){extra}"
        )

    # Sex breakdown
    sex_clean = fr["Sex"].fillna("MISSING").astype(str).str.strip()
    sex_groups = {
        "Female": sex_clean.str.upper().isin(["FEMALE", "F"]),
        "Male": sex_clean.str.upper().isin(["MALE", "M"]),
        "other/missing": ~(sex_clean.str.upper().isin(["FEMALE", "F", "MALE", "M"])),
    }
    out.append("Frontal sex counts:")
    for lbl, m in sex_groups.items():
        cnt = int(m.sum())
        pos = int((m & pneu_pos).sum())
        extra = ""
        if lbl in TABLE5_MARGINAL_TARGETS:
            tval = TABLE5_MARGINAL_TARGETS[lbl]
            extra = f" | vs Table 5 ({tval:,}): {'MATCH' if cnt == tval else 'MISMATCH'}"
        if lbl == "other/missing" and cnt > 0:
            extra = f" | raw_values={sex_clean[m].value_counts().to_dict()}"
        out.append(
            f"  {lbl:15s}: N={cnt:,} ({100.0 * cnt / len(fr):.4f}%) | "
            f"positives(1.0)={pos:,} (prev={100.0 * pos / max(cnt, 1):.4f}%){extra}"
        )


def verify_2e_pre_e_001_stored(results_json: Path, out: List[str]) -> None:
    out.append("")
    out.append("=" * 80)
    out.append("[2e] VERIFICATION ONLY, NOT A NEW ANALYSIS")
    out.append(f"Check PRE-E-001 EfficientNet delta slope (H5) CI and p under exclusion in {results_json}")
    out.append("-" * 80)

    res = json.loads(results_json.read_text(encoding="utf-8"))
    rows = res.get("outlier_sensitivity_pre_e_001", [])
    out.append(f"outlier_sensitivity_pre_e_001 row count: {len(rows)}")
    for r in rows:
        out.append(
            f"  cohort={r.get('cohort')} | n_images={r.get('n_images')} | n_pos_images={r.get('n_pos_images')} | "
            f"eff_b0_joint_delta_auroc={r.get('eff_b0_joint_delta_auroc')} | "
            f"eff_b0_joint_delta_slope={r.get('eff_b0_joint_delta_slope')} | keys={sorted(r.keys())}"
        )
    ci_keys = [k for r in rows for k in r.keys() if "ci" in k.lower() or "p_val" in k.lower() or k.lower().startswith("p_")]
    if ci_keys:
        out.append(f"Found exclusion CI/p keys: {ci_keys}")
    else:
        out.append("EfficientNet delta slope (H5) CI under exclusion: NOT STORED in results.json (not computed).")
        out.append("EfficientNet delta slope (H5) p-value under exclusion: NOT STORED in results.json (not computed).")


def verify_2f_delong_largest_p(delong_csv: Path, out: List[str]) -> None:
    out.append("")
    out.append("=" * 80)
    out.append("[2f] VERIFICATION ONLY, NOT A NEW ANALYSIS")
    out.append(f"Largest per-seed DeLong p per architecture from {delong_csv}")
    out.append("-" * 80)

    df = pd.read_csv(delong_csv)
    out.append(f"Counts used (delong_sensitivity.csv): rows={len(df)}")
    for _, r in df.iterrows():
        out.append(
            f"  {r['architecture']}_{int(r['seed']):<4d}: "
            f"n_pos_a={int(r['n_pos_a'])} n_neg_a={int(r['n_neg_a'])} "
            f"n_pos_b={int(r['n_pos_b'])} n_neg_b={int(r['n_neg_b'])} | "
            f"delta={float(r['delta_auroc']):.6f} | p={float(r['p_value']):.6e}"
        )
    for arch in ARCHITECTURES:
        sub = df[df["architecture"] == arch]
        idx_max = sub["p_value"].astype(float).idxmax()
        row_max = sub.loc[idx_max]
        max_p = float(row_max["p_value"])
        tgt = TABLE1_DELONG_MAX_TARGETS[arch]
        status = "MATCH" if f"{max_p:.2e}" == f"{tgt:.2e}" else "MISMATCH"
        out.append(
            f"  {arch:16s} largest DeLong p: seed={int(row_max['seed'])} | "
            f"p={max_p:.6e} (2-dec sci: {max_p:.2e}) vs Table 1 ({tgt:.2e}) -> {status}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Task J verification-only claim checker.")
    parser.add_argument("--preds-dir", default=r"C:\Users\adity\Downloads\oldckpt_real_v1_predictions")
    parser.add_argument("--chexpert-csv", default=r"C:\Users\adity\Downloads\train.csv")
    parser.add_argument("--results-json", default="outputs/transfer_oldckpt_real_v1/results.json")
    parser.add_argument("--thresholds-csv", default="outputs/transfer_oldckpt_real_v1/thresholds_per_seed.csv")
    parser.add_argument("--delong-csv", default="outputs/transfer_oldckpt_real_v1/delong_sensitivity.csv")
    parser.add_argument("--nih-splits-dir", default="data/splits/nih")
    parser.add_argument("--plan-path", default="ANALYSIS_PLAN_TRANSFER.md")
    parser.add_argument("--manifest-path", default="configs/checkpoint_manifest.json")
    parser.add_argument("--ref-bundle-path", default="configs/nih_test_reference_logits.npz")
    parser.add_argument("--expected-commit", default="d79bc756ba9a60d628674f2af1a683bbc25e2e6e")
    parser.add_argument("--out", default="outputs/task_j/verify_paper_claims_output.txt")
    args = parser.parse_args()

    bundle = load_real_run_bundle(
        preds_dir=Path(args.preds_dir),
        plan_path=Path(args.plan_path),
        manifest_path=Path(args.manifest_path),
        ref_bundle_path=Path(args.ref_bundle_path),
        expected_git_commit=args.expected_commit,
    )

    out_lines: List[str] = [
        "PneumoShift Task J — Claim Verification Report (VERIFICATION ONLY, NOT A NEW ANALYSIS)",
        f"run_id={bundle['run_id']} | mode={bundle['mode']} | git_commit={bundle['git_commit']}",
        f"preds_dir={args.preds_dir} | chexpert_csv={args.chexpert_csv}",
    ]

    verify_2a_nih_test_specificity_at_test_tau90(bundle, out_lines)
    verify_2b_nih_split_projections(Path(args.nih_splits_dir), out_lines)
    verify_2c_chexpert_age_band_operating_points(bundle, Path(args.thresholds_csv), out_lines)
    verify_2d_chexpert_raw_csv(Path(args.chexpert_csv), out_lines)
    verify_2e_pre_e_001_stored(Path(args.results_json), out_lines)
    verify_2f_delong_largest_p(Path(args.delong_csv), out_lines)

    report = "\n".join(out_lines) + "\n"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote verification report to {out_path} ({len(out_lines)} lines)")


if __name__ == "__main__":
    main()
