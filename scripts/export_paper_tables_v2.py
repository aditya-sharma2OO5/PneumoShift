"""Export Task G Part C publication tables (v2) strictly from frozen results.json.

Writes to outputs/transfer_oldckpt_real_v1/paper_tables_v2/ without modifying
results.json, pipeline CSVs, or original v1 paper_tables/.
"""

from __future__ import annotations

import argparse
import json
import math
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

from pneumoshift.aggregation.tables import export_master_table
from pneumoshift.analysis.provenance import ARCHITECTURES, SEEDS
from scripts.export_paper_tables import ARCH_DISPLAY, _fmt_mean_sd, _sanitize_latex_file


def _fmt_p(p_val: float) -> str:
    """Formats p <= 0.001 as 'p < 0.001' per bootstrap floor 2/2001."""
    if p_val <= 0.001:
        return "p < 0.001"
    return f"{p_val:.3f}" if p_val >= 0.01 else f"{p_val:.4f}"


def _fmt_q(q_val: float) -> str:
    """Formats BH q-values consistently to 3 decimal places."""
    return f"{q_val:.3f}"


def _flagged_rate(prev: float, sens: float, spec: float) -> float:
    return prev * sens + (1.0 - prev) * (1.0 - spec)


def build_table1_v2(results: Dict[str, Any]) -> pd.DataFrame:
    """Table 1 v2: Confirmatory 6-test means with adjacent per-seed rows, ddof=1 SD, p < 0.001."""
    ep_specs = [
        ("Endpoint_1_Delta_AUROC", "auroc", "AUROC (NIH test vs CheXpert)"),
        ("Endpoint_2_Delta_Slope", "slope", "Calibration Slope (raw logits)"),
        ("Endpoint_3_Delta_Sens_tau90", "sens_tau_sens90", "Sensitivity at NIH-val tau_sens90"),
    ]
    pmap = {(str(r["architecture"]), str(r["endpoint_id"])): r for r in results["primary_endpoints_6test_bh_family"]}
    dl_map = {(str(r["architecture"]), int(r["seed"])): float(r["p_value"]) for r in results["delong_sensitivity"]}
    boot = results["bootstrap_by_architecture"]

    rows: List[Dict[str, Any]] = []
    for arch in ARCHITECTURES:
        for ep_id, mk, ep_lbl in ep_specs:
            entry = pmap[(arch, ep_id)]
            rows.append({
                "Architecture": ARCH_DISPLAY[arch],
                "Primary Endpoint": ep_lbl,
                "Seed / Summary": "3-Seed Mean",
                "NIH Test [95% CI]": f"{entry['nih_test_mean']:.3f} [{entry['nih_test_ci_lower']:.3f}, {entry['nih_test_ci_upper']:.3f}]",
                "CheXpert Frontal [95% CI]": f"{entry['target_mean']:.3f} [{entry['target_ci_lower']:.3f}, {entry['target_ci_upper']:.3f}]",
                "Delta (NIH - Chx) [95% CI]": f"{entry['delta_mean']:+.4f} [{entry['delta_ci_lower']:+.4f}, {entry['delta_ci_upper']:+.4f}]",
                "Delta Seed SD (ddof=1)": f"{entry['delta_between_seed_sd']:.4f}",
                "Bootstrap p (B=2,000)": _fmt_p(float(entry["p_value_two_sided"])),
                "BH q (3 dec)": _fmt_q(float(entry["bh_q_value"])),
                "Decision (alpha=0.05)": "Reject H0" if entry["bh_significant_0_05"] else "Fail to reject",
                "Per-Seed DeLong p": "-",
            })
            for seed in SEEDS:
                ps = boot[arch]["per_seed"][str(seed)]
                ca, cb, cd = ps["cohort_a"][mk], ps["cohort_b"][mk], ps["contrast"][mk]
                rows.append({
                    "Architecture": ARCH_DISPLAY[arch],
                    "Primary Endpoint": ep_lbl,
                    "Seed / Summary": f"Seed {seed}",
                    "NIH Test [95% CI]": f"{ca['estimate']:.3f} [{ca['ci_lower']:.3f}, {ca['ci_upper']:.3f}]",
                    "CheXpert Frontal [95% CI]": f"{cb['estimate']:.3f} [{cb['ci_lower']:.3f}, {cb['ci_upper']:.3f}]",
                    "Delta (NIH - Chx) [95% CI]": f"{cd['estimate']:+.4f} [{cd['ci_lower']:+.4f}, {cd['ci_upper']:+.4f}]",
                    "Delta Seed SD (ddof=1)": "-",
                    "Bootstrap p (B=2,000)": _fmt_p(float(cd["p_value"])),
                    "BH q (3 dec)": "- (mean family only)",
                    "Decision (alpha=0.05)": "Per-seed reference",
                    "Per-Seed DeLong p": f"{dl_map[(arch, seed)]:.2e}" if mk == "auroc" else "-",
                })
    return pd.DataFrame(rows)


def build_table2_v2(results: Dict[str, Any]) -> pd.DataFrame:
    """Table 2 v2: Calibration regimes with prevalence, mean prediction, BSS, NLL, and constant-prevalence reference."""
    sec_rows = results["secondary_calibration"]
    recal_rows = results["recalibration_target_10pct_platt"]
    coh_prev_nih = float(results["cohort_summary"]["source_test"]["image_prevalence"])
    coh_prev_chx = float(results["cohort_summary"]["target_primary_u_zeros"]["image_prevalence"])

    def _const_row(arch_lbl: str, cohort_lbl: str, prev: float) -> Dict[str, Any]:
        brier_c = prev * (1.0 - prev)
        nll_c = -(prev * math.log(prev) + (1.0 - prev) * math.log(1.0 - prev))
        return {
            "Architecture": arch_lbl,
            "Cohort": cohort_lbl,
            "Calibration Regime": "0. Constant-Prevalence Reference (Base Rate)",
            "Prevalence": f"{prev:.4f}",
            "Mean Pred": f"{prev:.4f}",
            "ECE_uniform (M=15)": "0.0000",
            "ECE_adaptive (M=15)": "0.0000",
            "BSS": "0.000",
            "NLL": f"{nll_c:.4f}",
            "Brier Score": f"{brier_c:.4f}",
            "Cal Slope": "-",
            "Cal Intercept": "-",
        }

    rows: List[Dict[str, Any]] = [
        _const_row("Reference", "NIH Test", coh_prev_nih),
        _const_row("Reference", "CheXpert Frontal", coh_prev_chx),
    ]

    regime_specs = [
        ("nih_test_uncalibrated", "NIH Test", "1. NIH Test Uncalibrated", False),
        ("nih_test_source_temp", "NIH Test", "2. NIH Test Source Temp Scaled", False),
        ("nih_test_source_platt", "NIH Test", "3. NIH Test Source Platt Scaled", False),
        ("target_uncalibrated", "CheXpert Frontal", "4. CheXpert Uncalibrated", False),
        ("target_source_temp", "CheXpert Frontal", "5. CheXpert Source Temp Scaled", False),
        ("target_source_platt", "CheXpert Frontal", "6. CheXpert Source Platt Scaled", False),
        ("target_10pct_platt", "CheXpert Frontal (90% eval)", "7. Target-10% Platt (20 patient splits)", True),
    ]

    for arch in ARCHITECTURES:
        for rk, coh_lbl, reg_lbl, is_t10 in regime_specs:
            if not is_t10:
                sub = [r for r in sec_rows if r["architecture"] == arch and r["regime"] == rk]
                rows.append({
                    "Architecture": ARCH_DISPLAY[arch],
                    "Cohort": coh_lbl,
                    "Calibration Regime": reg_lbl,
                    "Prevalence": f"{float(sub[0]['prevalence']):.4f}",
                    "Mean Pred": _fmt_mean_sd([r["mean_pred"] for r in sub], 4),
                    "ECE_uniform (M=15)": _fmt_mean_sd([r["ece_uniform"] for r in sub], 4),
                    "ECE_adaptive (M=15)": _fmt_mean_sd([r["ece_adaptive"] for r in sub], 4),
                    "BSS": _fmt_mean_sd([r["bss"] for r in sub], 3),
                    "NLL": _fmt_mean_sd([r["nll"] for r in sub], 4),
                    "Brier Score": _fmt_mean_sd([r["brier"] for r in sub], 4),
                    "Cal Slope": _fmt_mean_sd([r["slope"] for r in sub], 3),
                    "Cal Intercept": _fmt_mean_sd([r["intercept"] for r in sub], 3),
                })
            else:
                sub = [r for r in recal_rows if r["architecture"] == arch]
                rows.append({
                    "Architecture": ARCH_DISPLAY[arch],
                    "Cohort": coh_lbl,
                    "Calibration Regime": reg_lbl,
                    "Prevalence": f"{coh_prev_chx:.4f} (full u_zeros)",
                    "Mean Pred": "Not stored in results.json",
                    "ECE_uniform (M=15)": _fmt_mean_sd([r["ece_uniform_mean"] for r in sub], 4),
                    "ECE_adaptive (M=15)": _fmt_mean_sd([r["ece_adaptive_mean"] for r in sub], 4),
                    "BSS": _fmt_mean_sd([r["bss_mean"] for r in sub], 3),
                    "NLL": _fmt_mean_sd([r["nll_mean"] for r in sub], 4),
                    "Brier Score": _fmt_mean_sd([r["brier_mean"] for r in sub], 4),
                    "Cal Slope": _fmt_mean_sd([r["slope_mean"] for r in sub], 3),
                    "Cal Intercept": _fmt_mean_sd([r["intercept_mean"] for r in sub], 3),
                })
    return pd.DataFrame(rows)


def build_table3_v2(results: Dict[str, Any]) -> pd.DataFrame:
    """Table 3 v2: Threshold transfer with flagged-positive rate, PPV vs prevalence, and secondary labeling."""
    th = results["thresholds_per_seed"]
    boot = results["bootstrap_by_architecture"]
    prev_nih = float(results["cohort_summary"]["source_test"]["image_prevalence"])
    prev_chx = float(results["cohort_summary"]["target_primary_u_zeros"]["image_prevalence"])

    crit_specs = [
        ("tau_sens90", "Source Sens-90 (tau_sens90)", "sens90"),
        ("tau_youden", "Source Youden J (tau_Youden)", "youden"),
        ("tau_sens95", "Source Sens-95 (tau_sens95)", "sens95"),
    ]

    rows: List[Dict[str, Any]] = []
    for arch in ARCHITECTURES:
        jc_a = boot[arch]["joint"]["cohort_a"]
        jc_b = boot[arch]["joint"]["cohort_b"]
        jc_d = boot[arch]["joint"]["contrast"]
        ps_map = boot[arch]["per_seed"]
        for tk, clabel, sfx in crit_specs:
            t_vals = [float(th[f"{arch}_{s}"][tk]) for s in SEEDS]
            f_nih = [
                _flagged_rate(prev_nih, float(ps_map[str(s)]["cohort_a"][f"sens_tau_{sfx}"]["estimate"]), float(ps_map[str(s)]["cohort_a"][f"spec_tau_{sfx}"]["estimate"]))
                for s in SEEDS
            ]
            f_chx = [
                _flagged_rate(prev_chx, float(ps_map[str(s)]["cohort_b"][f"sens_tau_{sfx}"]["estimate"]), float(ps_map[str(s)]["cohort_b"][f"spec_tau_{sfx}"]["estimate"]))
                for s in SEEDS
            ]
            k_se, k_sp, k_pp = f"sens_tau_{sfx}", f"spec_tau_{sfx}", f"ppv_tau_{sfx}"
            rows.append({
                "Architecture": ARCH_DISPLAY[arch],
                "Threshold Rule": clabel,
                "NIH Val Cutoff (mean +- SD)": _fmt_mean_sd(t_vals, 4),
                "NIH Test Sens [95% CI]": f"{jc_a[k_se]['estimate']:.3f} [{jc_a[k_se]['ci_lower']:.3f}, {jc_a[k_se]['ci_upper']:.3f}]",
                "CheXpert Sens [95% CI]": f"{jc_b[k_se]['estimate']:.3f} [{jc_b[k_se]['ci_lower']:.3f}, {jc_b[k_se]['ci_upper']:.3f}]",
                "NIH Flagged Pos Rate": _fmt_mean_sd(f_nih, 3),
                "CheXpert Flagged Pos Rate": _fmt_mean_sd(f_chx, 3),
                "NIH Spec (Secondary) [95% CI]": f"{jc_a[k_sp]['estimate']:.3f} [{jc_a[k_sp]['ci_lower']:.3f}, {jc_a[k_sp]['ci_upper']:.3f}]",
                "CheXpert Spec (Secondary) [95% CI]": f"{jc_b[k_sp]['estimate']:.3f} [{jc_b[k_sp]['ci_lower']:.3f}, {jc_b[k_sp]['ci_upper']:.3f}]",
                "Delta Spec (Secondary, NIH - Chx)": f"{jc_d[k_sp]['estimate']:+.3f} [{jc_d[k_sp]['ci_lower']:+.3f}, {jc_d[k_sp]['ci_upper']:+.3f}]",
                "NIH PPV (Prev) [Secondary]": f"{jc_a[k_pp]['estimate']*100:.2f}% (Prev {prev_nih*100:.2f}%)",
                "CheXpert PPV (Prev) [Secondary]": f"{jc_b[k_pp]['estimate']*100:.2f}% (Prev {prev_chx*100:.2f}%)",
            })
    return pd.DataFrame(rows)


def build_table4_v2(results: Dict[str, Any]) -> pd.DataFrame:
    """Table 4 v2: CheXpert label uncertainty policies marking explicitly_labeled_only as a different cohort."""
    lp = results["label_policies"]
    pol_labels = [
        ("u_zeros", "u_zeros (Primary policy: unmentioned and uncertain = negative)", "Full frontal cohort"),
        ("u_ones", "u_ones (Uncertain mapped positive)", "Full frontal cohort"),
        ("u_excluded", "u_excluded (Uncertain dropped)", "Excludes 15,981 uncertain rows"),
        ("explicitly_labeled_only", "explicitly_labeled_only (Different cohort; not comparable)", "Selected cohort: explicit 0/1 only"),
    ]
    rows: List[Dict[str, Any]] = []
    for pk, plabel, cscope in pol_labels:
        for arch in ARCHITECTURES:
            sub = [r for r in lp if r["policy"] == pk and r["architecture"] == arch]
            r0 = sub[0]
            rows.append({
                "Label Policy": plabel,
                "Cohort Scope": cscope,
                "Architecture": ARCH_DISPLAY[arch],
                "Images (Positives)": f"{int(r0['n_images']):,} ({int(r0['n_pos_images']):,})",
                "Patients (Positives)": f"{int(r0['n_patients']):,} ({int(r0['n_pos_patients']):,})",
                "Image Prev": f"{float(r0['image_prevalence'])*100:.2f}%",
                "AUROC": _fmt_mean_sd([r["auroc"] for r in sub], 3),
                "AUPRC": _fmt_mean_sd([r["auprc"] for r in sub], 3),
                "Sens @ tau_sens90": _fmt_mean_sd([r["sens_tau_sens90"] for r in sub], 3),
                "Spec @ tau_sens90 (Secondary)": _fmt_mean_sd([r["spec_tau_sens90"] for r in sub], 3),
                "Uncal ECE_15": _fmt_mean_sd([r["ece_uniform"] for r in sub], 3),
                "Uncal NLL": _fmt_mean_sd([r["nll"] for r in sub], 3),
            })
    return pd.DataFrame(rows)


def build_table5_v2(results: Dict[str, Any]) -> pd.DataFrame:
    """Table 5 v2: Exploratory (descriptive) subgroup stratification without CIs."""
    sg = results["exploratory_subgroups"]
    order = [
        ("projection", "AP", "Projection: AP"),
        ("projection", "PA", "Projection: PA"),
        ("sex", "Female", "Sex: Female"),
        ("sex", "Male", "Sex: Male"),
        ("age_band", "<40", "Age: <40 yr"),
        ("age_band", "40-64", "Age: 40-64 yr"),
        ("age_band", ">=65", "Age: >=65 yr"),
    ]
    rows: List[Dict[str, Any]] = []
    for axis, lvl, display in order:
        for arch in ARCHITECTURES:
            sub = [r for r in sg if r["subgroup_axis"] == axis and r["subgroup_level"] == lvl and r["architecture"] == arch]
            r0 = sub[0]
            rows.append({
                "Subgroup Stratum": display,
                "Architecture": ARCH_DISPLAY[arch],
                "Images (Positives)": f"{int(r0['n_images']):,} ({int(r0['n_pos_images']):,})",
                "Image Prev": f"{float(r0['image_prevalence'])*100:.2f}%",
                "AUROC (3-Seed Mean +- SD)": _fmt_mean_sd([r["auroc"] for r in sub], 3),
                "AUROC Seeds (42 / 1337 / 2024)": " / ".join(f"{float(next(r['auroc'] for r in sub if int(r['seed']) == s)):.3f}" for s in SEEDS),
                "AUPRC (mean +- SD)": _fmt_mean_sd([r["auprc"] for r in sub], 3),
                "Sens @ tau_sens90": _fmt_mean_sd([r["sens_tau_sens90"] for r in sub], 3),
                "Spec @ tau_sens90 (Secondary)": _fmt_mean_sd([r["spec_tau_sens90"] for r in sub], 3),
                "Uncal ECE_15": _fmt_mean_sd([r["ece_uniform"] for r in sub], 3),
                "Cal Slope": _fmt_mean_sd([r["slope"] for r in sub], 3),
            })
    return pd.DataFrame(rows)


def build_table6_v2(results: Dict[str, Any]) -> pd.DataFrame:
    """Table 6 v2: Consolidated 6-test confirmatory BH FDR summary (p < 0.001, q 3 decimals)."""
    rows: List[Dict[str, Any]] = []
    for idx, entry in enumerate(results["primary_endpoints_6test_bh_family"], start=1):
        rows.append({
            "Test ID": f"H{idx} ({ARCH_DISPLAY[entry['architecture']]})",
            "Pre-Specified Hypothesis": entry["endpoint_label"],
            "Estimand (Delta = NIH test - CheXpert)": f"{entry['delta_mean']:+.4f} [{entry['delta_ci_lower']:+.4f}, {entry['delta_ci_upper']:+.4f}]",
            "Seed SD (ddof=1)": f"{entry['delta_between_seed_sd']:.4f}",
            "Bootstrap p (B=2,000)": _fmt_p(float(entry["p_value_two_sided"])),
            "BH q-value (3 dec)": _fmt_q(float(entry["bh_q_value"])),
            "Verdict (alpha=0.05)": "REJECT H0 (Significant)" if entry["bh_significant_0_05"] else "FAIL TO REJECT (NS)",
        })
    return pd.DataFrame(rows)


def build_table7_v2(results: Dict[str, Any]) -> pd.DataFrame:
    """Table 7 v2: Effect of excluding the two corrupted static-noise CheXpert scans (EfficientNet-B0 seed 2024)."""
    out_rows = results["outlier_sensitivity_pre_e_001"]
    all_r = next(r for r in out_rows if "all_rows" in r["cohort"])
    exc_r = next(r for r in out_rows if "excl_corrupted" in r["cohort"])

    def _row(label: str, r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "Analysis Cohort (EfficientNet-B0 seed 2024)": label,
            "Images (Positives)": f"{int(r['n_images']):,} ({int(r['n_pos_images']):,})",
            "AUROC": f"{float(r['auroc']):.4f}",
            "AUPRC": f"{float(r['auprc']):.4f}",
            "Uncal Slope": f"{float(r['uncal_slope']):.4f}",
            "Uncal Intercept": f"{float(r['uncal_intercept']):.4f}",
            "Uncal NLL": f"{float(r['uncal_nll']):.4f}",
            "Uncal ECE_15": f"{float(r['uncal_ece_uniform']):.4f}",
            "Source Platt NLL": f"{float(r['source_platt_nll']):.4f}",
            "Source Platt ECE_15": f"{float(r['source_platt_ece_uniform']):.4f}",
            "3-Seed EffNet Delta AUROC": f"{float(r['eff_b0_joint_delta_auroc']):.4f}",
            "3-Seed EffNet Delta Slope": f"{float(r['eff_b0_joint_delta_slope']):.4f}",
        }

    diff_row = {
        "Analysis Cohort (EfficientNet-B0 seed 2024)": "Difference (All - Excluded)",
        "Images (Positives)": f"{int(all_r['n_images']) - int(exc_r['n_images']):+d} ({int(all_r['n_pos_images']) - int(exc_r['n_pos_images']):+d})",
        "AUROC": f"{float(all_r['auroc']) - float(exc_r['auroc']):+.4f}",
        "AUPRC": f"{float(all_r['auprc']) - float(exc_r['auprc']):+.4f}",
        "Uncal Slope": f"{float(all_r['uncal_slope']) - float(exc_r['uncal_slope']):+.4f}",
        "Uncal Intercept": f"{float(all_r['uncal_intercept']) - float(exc_r['uncal_intercept']):+.4f}",
        "Uncal NLL": f"{float(all_r['uncal_nll']) - float(exc_r['uncal_nll']):+.4f}",
        "Uncal ECE_15": f"{float(all_r['uncal_ece_uniform']) - float(exc_r['uncal_ece_uniform']):+.4f}",
        "Source Platt NLL": f"{float(all_r['source_platt_nll']) - float(exc_r['source_platt_nll']):+.4f}",
        "Source Platt ECE_15": f"{float(all_r['source_platt_ece_uniform']) - float(exc_r['source_platt_ece_uniform']):+.4f}",
        "3-Seed EffNet Delta AUROC": f"{float(all_r['eff_b0_joint_delta_auroc']) - float(exc_r['eff_b0_joint_delta_auroc']):+.4f}",
        "3-Seed EffNet Delta Slope": f"{float(all_r['eff_b0_joint_delta_slope']) - float(exc_r['eff_b0_joint_delta_slope']):+.4f}",
    }
    return pd.DataFrame([
        _row("Primary: All frontal images (N=191,027)", all_r),
        _row("Sensitivity: Excluding 2 corrupted images (N=191,025)", exc_r),
        diff_row,
    ])


def export_paper_tables_v2(results: Dict[str, Any], out_dir: Path) -> Dict[str, Dict[str, Path]]:
    """Exports all 7 v2 publication tables strictly from results.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("table1", "table1_primary_confirmatory_endpoints", "Table 1: Confirmatory Primary Endpoints (3-Seed Means and Per-Seed Estimates)", build_table1_v2(results), "Delta = NIH test - CheXpert under primary u_zeros label policy; B = 2,000 patient-clustered bootstrap resamples (bootstrap floor p < 0.001 where p <= 0.001); seed SD uses ddof = 1; BH q-values across 6 primary tests."),
        ("table2", "table2_calibration_and_recalibration", "Table 2: 15-Bin Calibration and Post-Hoc Recalibration with Constant-Prevalence Reference", build_table2_v2(results), "Metrics computed from raw logits via expit/logaddexp across M = 15 bins; uncalibrated ECE equals mean prediction minus prevalence. Source Platt achieves ECE <= 0.014 per seed (BSS -0.003 to +0.002); Target-10% Platt across 20 patient splits achieves BSS 0.001 to 0.0055."),
        ("table3", "table3_threshold_transfer_breakdown", "Table 3: Clinical Operating Threshold Transfer Breakdown (Secondary Specificity and PPV)", build_table3_v2(results), "Thresholds fitted per seed on NIH validation (N = 13,500). Specificity, flagged-positive rate, and PPV contrasts are secondary/descriptive (no confirmatory p- or q-values claimed)."),
        ("table4", "table4_label_policies", "Table 4: CheXpert Label Uncertainty Policies (with Explicitly-Labeled Cohort Marked Separately)", build_table4_v2(results), "3-seed means +- SD (ddof = 1). Explicitly-labeled-only (N = 6,550; 71.37% prevalence) is a different selected cohort and not directly comparable to full-cohort policies."),
        ("table5", "table5_exploratory_subgroups", "Table 5: Exploratory (descriptive)", build_table5_v2(results), "Exploratory (descriptive) subgroup stratification under primary CheXpert u_zeros policy (3-seed mean +- SD, ddof = 1). Subgroup AUROC variations are smaller than overall between-seed SD (0.035 DenseNet-121; 0.016 EfficientNet-B0)."),
        ("table6", "table6_confirmatory_hypothesis_summary", "Table 6: Confirmatory 6-Test Benjamini-Hochberg Hypothesis Summary", build_table6_v2(results), "Delta = NIH test - CheXpert; B = 2,000 independent patient-clustered resamples for three fixed trained models per architecture."),
        ("table7", "table7_corrupted_scan_sensitivity", "Table 7: Sensitivity to Excluding Two Corrupted Static-Noise CheXpert Images (EfficientNet-B0 Seed 2024)", build_table7_v2(results), "Side-by-side comparison of N = 191,027 vs N = 191,025 excluding the two decoded static-noise scans documented under PRE-E-001; replaces Figure Panel 6B."),
    ]
    exported: Dict[str, Dict[str, Path]] = {}
    for tid, base_name, title, df, notes in specs:
        paths = export_master_table(df, title=title, base_name=base_name, output_dir=out_dir, notes=notes)
        _sanitize_latex_file(paths["tex"])
        exported[tid] = paths
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Export v2 paper tables strictly from frozen results.json.")
    parser.add_argument("--results-json", default="outputs/transfer_oldckpt_real_v1/results.json")
    parser.add_argument("--out-dir", default="outputs/transfer_oldckpt_real_v1/paper_tables_v2")
    args = parser.parse_args()

    results = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    if results.get("provenance", {}).get("mode") != "PRODUCTION":
        raise ValueError("Refusing to export tables from non-PRODUCTION results.")

    exported = export_paper_tables_v2(results, Path(args.out_dir))
    print(f"Exported {len(exported)} v2 tables to {args.out_dir}:")
    for tid, pmap in exported.items():
        print(f"  [OK] {tid}: {', '.join(sorted(pmap.keys()))}")


if __name__ == "__main__":
    main()
