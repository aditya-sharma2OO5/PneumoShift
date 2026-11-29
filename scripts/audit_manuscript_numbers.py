"""Audits every numeric token in docs/MANUSCRIPT.md against frozen pipeline outputs.

Matches extracted numeric tokens against:
  1. Direct leaf numbers in outputs/transfer_oldckpt_real_v1/results.json and CSVs
  2. Exact deterministic 3-seed means, SDs (ddof=1), min/max, complements (1 - x), and
     per-patient ratios computed strictly in-memory from results.json leaves
  3. docs/number_allowlist.json (citations, years, external dataset/config metadata with sources)

Supports --strict mode for tokens with >= 3 significant digits, requiring each such
token to match a specific results.json or pipeline CSV key within half-ULP rounding of
its printed precision, and writes outputs/number_audit_strict.txt and
outputs/number_audit_random25.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Match numbers including signed decimals, comma-grouped ints, percentages, scientific notation, and 10^{-4}
NUM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:10\^\{-?\d+\}|"
    r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?%?)"
)

MATCHING_RULES_TEXT = """=== EXACT MATCHING RULES ===
1. Line pre-cleaning (_clean_line_for_scan):
   - Strip markdown link targets: r"\\]\\([^)]+\\)" -> "]()"
   - Strip HTML superscript tags: r"<sup>[^<]+</sup>"
   - Strip 8..64-char hex hashes: r"\\b[0-9a-f]{8,64}\\b"
   - Strip CheXpert sample image paths: r"patient\\d+/study\\d+/view\\d+_[A-Za-z]+\\.jpg"
2. Tokenization regex (NUM_PATTERN):
   - Matches optional sign, comma-grouped or plain integers, decimals, optional scientific
     notation ([eE][+-]?d+), optional trailing '%', or LaTeX '10^{-k}' without a preceding word char.
3. Standard (non-strict) pool matching:
   - Comma separators stripped for lookup.
   - Numeric values from results.json (leaves + deterministic 3-seed derived aggregates) and
     pipeline CSVs formatted at 0..6 decimals, signed 1..6 decimals, *100 / *100%, 1..3e scientific
     notation, and abs() at 3..4 decimals; fallback to docs/number_allowlist.json.
4. Significant-digit counting (count_significant_digits):
   - Strip sign, commas, '%', and scientific exponent; remove decimal point.
   - Strip leading zeros.
   - If the token contains '.', all remaining digits (including trailing zeros) are significant.
   - If the token has no '.', trailing zeros are stripped (standard textbook integer rule: e.g.,
     '2,000' -> 1, '100' -> 1, '121' -> 3, '2024' -> 4, '191,027' -> 6).
5. Strict mode (--strict, enforced on tokens with >= 3 significant digits):
   - Token MUST match a concrete numeric key in results.json (direct leaf or deterministic 3-seed
     aggregate) or pipeline CSVs within half-ULP rounding of the token's printed precision:
       * Fixed decimal with d decimals: half_ulp = 0.5 * 10**(-d) + 1e-12
       * Percentage with d decimals ('%' present): compare val/100 against keys with
         |key_val| <= 1.0 using half_ulp = (0.5 * 10**(-d)) / 100.0 + 1e-12
       * Integer (d = 0, no '%'): exact match tolerance 1e-9 for integer results, or
         half_ulp = 0.5 + 1e-12 for fractional results
       * Scientific notation with d mantissa decimals and exponent e: half_ulp = 0.5 * 10**(e - d) + 1e-15
       * Negative results printed unsigned (magnitude of drop): allow matching abs(v) <= tol only
         when no exact signed match exists, annotated with '(abs)'.
   - Allowlist-only tokens with >= 3 significant digits (citations, dataset manifests,
     external configs, regulatory references) are flagged separately as ALLOWLIST_ONLY_STRICT_FAIL
     because they do not map to a results.json or pipeline CSV key.
"""


def _add_value_and_roundings(pool: Dict[str, str], val: float, source: str, is_unit_interval: bool = False) -> None:
    if not math.isfinite(val):
        return
    if float(val).is_integer() and abs(val) < 1e12:
        iv = int(round(val))
        pool.setdefault(str(iv), source)
        pool.setdefault(f"{iv:+d}", source)
        pool.setdefault(f"{iv:,}", source)
    for dec in range(0, 7):
        pool.setdefault(f"{val:.{dec}f}", source)
        if dec >= 1:
            pool.setdefault(f"{val:+.{dec}f}", source)
        if is_unit_interval or (-2.0 <= val <= 2.0):
            pct = val * 100.0
            pool.setdefault(f"{pct:.{dec}f}", f"{source} (*100%)")
            pool.setdefault(f"{pct:.{dec}f}%", f"{source} (*100%)")
    for sdec in (1, 2, 3):
        s_sci = f"{val:.{sdec}e}"
        pool.setdefault(s_sci, source)
        pool.setdefault(re.sub(r"e([+-])0+(\d)", r"e\1\2", s_sci), source)
    if val < 0.0:
        pool.setdefault(f"{abs(val):.3f}", f"{source} (abs)")
        pool.setdefault(f"{abs(val):.4f}", f"{source} (abs)")


def _walk_json_numbers(obj: Any, path: str, pool: Dict[str, str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        _add_value_and_roundings(pool, float(obj), f"results.json:{path}", is_unit_interval=(0.0 <= float(obj) <= 1.0))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_json_numbers(item, f"{path}[{i}]", pool)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _walk_json_numbers(v, f"{path}.{k}" if path else str(k), pool)


def _derive_results_aggregates(results: Dict[str, Any], pool: Dict[str, str]) -> None:
    """Adds exact 3-seed means, ddof=1 SDs, complements, and cohort ratios derived strictly from results.json."""
    for ck, coh in results.get("cohort_summary", {}).items():
        n_img = float(coh["n_images"])
        n_pos = float(coh["n_pos_images"])
        n_pat = float(coh["n_patients"])
        _add_value_and_roundings(pool, n_img - n_pos, f"results.json:cohort_summary.{ck}.n_neg")
        _add_value_and_roundings(pool, n_img / max(n_pat, 1.0), f"results.json:cohort_summary.{ck}.img_per_pat")

    for ck, coh in results.get("cohort_summary", {}).items():
        p = float(coh["image_prevalence"])
        b_ref = p * (1.0 - p)
        nll_ref = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
        _add_value_and_roundings(pool, b_ref, f"results.json:const_prev.{ck}.brier")
        _add_value_and_roundings(pool, nll_ref, f"results.json:const_prev.{ck}.nll")
        _add_value_and_roundings(pool, 0.0, f"results.json:const_prev.{ck}.bss")

    for arch, adict in results.get("bootstrap_by_architecture", {}).items():
        for coh_k in ("cohort_a", "cohort_b"):
            cblock = adict.get("joint", {}).get(coh_k, {})
            for tk in ("sens90", "youden", "sens95"):
                sp = cblock.get(f"spec_tau_{tk}")
                se = cblock.get(f"sens_tau_{tk}")
                prev = results["cohort_summary"]["source_test" if coh_k == "cohort_a" else "target_primary_u_zeros"]["image_prevalence"]
                if sp and se:
                    flag_r = prev * float(se["estimate"]) + (1.0 - prev) * (1.0 - float(sp["estimate"]))
                    _add_value_and_roundings(pool, 1.0 - float(sp["estimate"]), f"results.json:{arch}.{coh_k}.fpr_{tk}")
                    _add_value_and_roundings(pool, flag_r, f"results.json:{arch}.{coh_k}.flagged_{tk}", is_unit_interval=True)
                seed_flags = []
                for s in (42, 1337, 2024):
                    sc_s = adict.get("per_seed", {}).get(str(s), {}).get(coh_k, {})
                    if f"sens_tau_{tk}" in sc_s and f"spec_tau_{tk}" in sc_s:
                        fl = prev * float(sc_s[f"sens_tau_{tk}"]["estimate"]) + (1.0 - prev) * (1.0 - float(sc_s[f"spec_tau_{tk}"]["estimate"]))
                        seed_flags.append(fl)
                if len(seed_flags) > 1:
                    _add_value_and_roundings(pool, float(np.mean(seed_flags)), f"results.json:{arch}.{coh_k}.flagged_{tk}.mean", is_unit_interval=True)
                    _add_value_and_roundings(pool, float(np.std(seed_flags, ddof=1)), f"results.json:{arch}.{coh_k}.flagged_{tk}.sd")

        for tname in ("tau_youden", "tau_sens90", "tau_sens95"):
            vals = [float(results["thresholds_per_seed"][f"{arch}_{s}"][tname]) for s in (42, 1337, 2024)]
            _add_value_and_roundings(pool, float(np.mean(vals)), f"results.json:thresholds.{arch}.{tname}.mean")
            _add_value_and_roundings(pool, float(np.std(vals, ddof=1)), f"results.json:thresholds.{arch}.{tname}.sd")

        for sk in ("temp_T", "platt_a", "platt_b"):
            vals = [float(results["source_scalers"][f"{arch}_{s}"][sk]) for s in (42, 1337, 2024)]
            _add_value_and_roundings(pool, float(np.mean(vals)), f"results.json:scalers.{arch}.{sk}.mean")
            _add_value_and_roundings(pool, float(np.std(vals, ddof=1)), f"results.json:scalers.{arch}.{sk}.sd")

    list_specs = [
        ("secondary_calibration", ("architecture", "regime"), ("auroc", "auprc", "ece_uniform", "ece_adaptive", "brier", "bss", "nll", "slope", "intercept", "prevalence", "mean_pred")),
        ("recalibration_target_10pct_platt", ("architecture",), ("ece_uniform_mean", "ece_adaptive_mean", "brier_mean", "bss_mean", "nll_mean", "slope_mean", "intercept_mean")),
        ("label_policies", ("policy", "architecture"), ("n_images", "n_pos_images", "image_prevalence", "n_patients", "auroc", "auprc", "sens_tau_sens90", "spec_tau_sens90", "ppv_tau_sens90", "ece_uniform", "nll")),
        ("exploratory_subgroups", ("subgroup_axis", "subgroup_level", "architecture"), ("n_images", "n_pos_images", "image_prevalence", "auroc", "auprc", "sens_tau_sens90", "spec_tau_sens90", "ece_uniform", "slope")),
    ]
    n_tot_cx = float(results.get("cohort_summary", {}).get("target_primary_u_zeros", {}).get("n_images", 0))
    for sg_r in results.get("exploratory_subgroups", []):
        if n_tot_cx > 0:
            _add_value_and_roundings(pool, float(sg_r["n_images"]) / n_tot_cx, f"results.json:exploratory_subgroups.{sg_r['subgroup_axis']}.{sg_r['subgroup_level']}.share", is_unit_interval=True)
    for tbl_key, gcols, mcols in list_specs:
        groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for row in results.get(tbl_key, []):
            gk = tuple(row[c] for c in gcols)
            groups.setdefault(gk, []).append(row)
        for gk, rows in groups.items():
            for mk in mcols:
                vals = [float(r[mk]) for r in rows if r.get(mk) is not None]
                if not vals:
                    continue
                _add_value_and_roundings(pool, float(np.mean(vals)), f"results.json:{tbl_key}.{gk}.{mk}.mean")
                if len(vals) > 1:
                    _add_value_and_roundings(pool, float(np.std(vals, ddof=1)), f"results.json:{tbl_key}.{gk}.{mk}.sd")
                _add_value_and_roundings(pool, float(np.min(vals)), f"results.json:{tbl_key}.{gk}.{mk}.min")
                _add_value_and_roundings(pool, float(np.max(vals)), f"results.json:{tbl_key}.{gk}.{mk}.max")

    lp_rows = {r["policy"]: r for r in results.get("label_policies", []) if r.get("architecture") == "densenet121"}
    if {"u_zeros", "u_excluded", "explicitly_labeled_only"}.issubset(lp_rows.keys()):
        n_all = float(lp_rows["u_zeros"]["n_images"])
        n_pos = float(lp_rows["u_zeros"]["n_pos_images"])
        n_uexcl = float(lp_rows["u_excluded"]["n_images"])
        n_expl = float(lp_rows["explicitly_labeled_only"]["n_images"])
        n_unc = n_all - n_uexcl
        n_neg_expl = n_expl - n_pos
        n_blank = n_uexcl - n_expl
        _add_value_and_roundings(pool, n_all - n_expl, "results.json:label_policies.n_dropped_explicit")
        _add_value_and_roundings(pool, n_unc, "results.json:label_policies.n_uncertain")
        _add_value_and_roundings(pool, n_unc / n_all, "results.json:label_policies.uncertain_frac", is_unit_interval=True)
        _add_value_and_roundings(pool, n_neg_expl, "results.json:label_policies.n_explicit_neg")
        _add_value_and_roundings(pool, n_neg_expl / n_all, "results.json:label_policies.explicit_neg_frac", is_unit_interval=True)
        _add_value_and_roundings(pool, n_blank, "results.json:label_policies.n_blank")
        _add_value_and_roundings(pool, n_blank / n_all, "results.json:label_policies.blank_frac", is_unit_interval=True)

    out = results.get("outlier_sensitivity_pre_e_001", [])
    if len(out) == 2:
        for k in out[0]:
            if isinstance(out[0][k], (int, float)) and isinstance(out[1][k], (int, float)):
                _add_value_and_roundings(pool, float(out[0][k]) - float(out[1][k]), f"results.json:outlier.{k}.diff")


def count_significant_digits(tok: str) -> int:
    """Counts significant digits in a printed numeric token."""
    t = tok.strip().replace(",", "").rstrip("%")
    if t.startswith("10^{") and t.endswith("}"):
        return 1
    if t[0:1] in ("+", "-"):
        t = t[1:]
    if "e" in t.lower():
        mant, _ = t.lower().split("e", 1)
    else:
        mant = t
    has_dot = "." in mant
    digits = mant.replace(".", "").lstrip("0")
    if not digits:
        return 1
    if not has_dot:
        digits = digits.rstrip("0")
    return max(1, len(digits))


def parse_token_precision(tok: str) -> Tuple[float, bool, float, bool]:
    """Parses token into (raw_value, is_pct, half_ulp_tol, has_decimal)."""
    t = tok.strip().replace(",", "")
    if t.startswith("10^{") and t.endswith("}"):
        exp = int(t[4:-1])
        return 10.0 ** exp, False, 0.5 * (10.0 ** exp) + 1e-15, False
    is_pct = t.endswith("%")
    if is_pct:
        t = t[:-1]
    val = float(t)
    if "e" in t.lower():
        mant, exp_str = t.lower().split("e", 1)
        exp = int(exp_str)
        d_mant = len(mant.split(".")[1]) if "." in mant else 0
        tol = 0.5 * (10.0 ** (exp - d_mant)) + 1e-15
        if is_pct:
            return val / 100.0, True, tol / 100.0, True
        return val, False, tol, True

    has_dec = "." in t
    dec = len(t.split(".")[1]) if has_dec else 0
    tol = 0.5 * (10.0 ** (-dec)) + 1e-12
    if is_pct:
        return val / 100.0, True, tol / 100.0, True
    return val, False, tol, has_dec


def _collect_strict_entries(
    results_json_path: Path,
    csv_dir: Path,
) -> List[Dict[str, Any]]:
    """Collects typed numeric entries (tier, file, key, value, pct_eligible) for strict matching."""
    entries: List[Dict[str, Any]] = []
    results = json.loads(results_json_path.read_text(encoding="utf-8"))

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            fv = float(obj)
            if math.isfinite(fv):
                entries.append({
                    "tier": "results_leaf",
                    "file": results_json_path.name,
                    "key": path,
                    "value": fv,
                    "pct_eligible": abs(fv) <= 1.0,
                })
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _walk(item, f"{path}[{i}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}.{k}" if path else str(k))

    _walk(results, "")

    # Derived aggregates computed deterministically in-memory from results.json
    class _Recorder(dict):
        def setdefault(self, key, default=None):  # pragma: no cover - used only via _add
            return key

    derived_records: List[Dict[str, Any]] = []

    def _emit_derived(val: float, key: str, is_pct_elig: bool = False) -> None:
        if math.isfinite(val):
            derived_records.append({
                "tier": "results_derived",
                "file": results_json_path.name,
                "key": key,
                "value": float(val),
                "pct_eligible": bool(is_pct_elig or abs(val) <= 1.0),
            })

    # Re-run exact derived formulas cleanly
    for ck, coh in results.get("cohort_summary", {}).items():
        n_img = float(coh["n_images"])
        n_pos = float(coh["n_pos_images"])
        n_pat = float(coh["n_patients"])
        _emit_derived(n_img - n_pos, f"derived:cohort_summary.{ck}.n_neg")
        _emit_derived(n_img / max(n_pat, 1.0), f"derived:cohort_summary.{ck}.img_per_pat")
        p = float(coh["image_prevalence"])
        _emit_derived(p * (1.0 - p), f"derived:const_prev.{ck}.brier")
        _emit_derived(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)), f"derived:const_prev.{ck}.nll")
        _emit_derived(0.0, f"derived:const_prev.{ck}.bss")

    for arch, adict in results.get("bootstrap_by_architecture", {}).items():
        for coh_k in ("cohort_a", "cohort_b"):
            cblock = adict.get("joint", {}).get(coh_k, {})
            prev = results["cohort_summary"]["source_test" if coh_k == "cohort_a" else "target_primary_u_zeros"]["image_prevalence"]
            for tk in ("sens90", "youden", "sens95"):
                sp = cblock.get(f"spec_tau_{tk}")
                se = cblock.get(f"sens_tau_{tk}")
                if sp and se:
                    flag_r = prev * float(se["estimate"]) + (1.0 - prev) * (1.0 - float(sp["estimate"]))
                    _emit_derived(1.0 - float(sp["estimate"]), f"derived:{arch}.{coh_k}.fpr_{tk}", True)
                    _emit_derived(flag_r, f"derived:{arch}.{coh_k}.flagged_{tk}", True)
                seed_flags = []
                for s in (42, 1337, 2024):
                    sc_s = adict.get("per_seed", {}).get(str(s), {}).get(coh_k, {})
                    if f"sens_tau_{tk}" in sc_s and f"spec_tau_{tk}" in sc_s:
                        seed_flags.append(prev * float(sc_s[f"sens_tau_{tk}"]["estimate"]) + (1.0 - prev) * (1.0 - float(sc_s[f"spec_tau_{tk}"]["estimate"])))
                if len(seed_flags) > 1:
                    _emit_derived(float(np.mean(seed_flags)), f"derived:{arch}.{coh_k}.flagged_{tk}.mean", True)
                    _emit_derived(float(np.std(seed_flags, ddof=1)), f"derived:{arch}.{coh_k}.flagged_{tk}.sd")
        for tname in ("tau_youden", "tau_sens90", "tau_sens95"):
            vals = [float(results["thresholds_per_seed"][f"{arch}_{s}"][tname]) for s in (42, 1337, 2024)]
            _emit_derived(float(np.mean(vals)), f"derived:thresholds.{arch}.{tname}.mean")
            _emit_derived(float(np.std(vals, ddof=1)), f"derived:thresholds.{arch}.{tname}.sd")
        for sk in ("temp_T", "platt_a", "platt_b"):
            vals = [float(results["source_scalers"][f"{arch}_{s}"][sk]) for s in (42, 1337, 2024)]
            _emit_derived(float(np.mean(vals)), f"derived:scalers.{arch}.{sk}.mean")
            _emit_derived(float(np.std(vals, ddof=1)), f"derived:scalers.{arch}.{sk}.sd")

    list_specs = [
        ("secondary_calibration", ("architecture", "regime"), ("auroc", "auprc", "ece_uniform", "ece_adaptive", "brier", "bss", "nll", "slope", "intercept", "prevalence", "mean_pred")),
        ("recalibration_target_10pct_platt", ("architecture",), ("ece_uniform_mean", "ece_adaptive_mean", "brier_mean", "bss_mean", "nll_mean", "slope_mean", "intercept_mean")),
        ("label_policies", ("policy", "architecture"), ("n_images", "n_pos_images", "image_prevalence", "n_patients", "auroc", "auprc", "sens_tau_sens90", "spec_tau_sens90", "ppv_tau_sens90", "ece_uniform", "nll")),
        ("exploratory_subgroups", ("subgroup_axis", "subgroup_level", "architecture"), ("n_images", "n_pos_images", "image_prevalence", "auroc", "auprc", "sens_tau_sens90", "spec_tau_sens90", "ece_uniform", "slope")),
    ]
    n_tot_cx = float(results.get("cohort_summary", {}).get("target_primary_u_zeros", {}).get("n_images", 0))
    for sg_r in results.get("exploratory_subgroups", []):
        if n_tot_cx > 0:
            _emit_derived(float(sg_r["n_images"]) / n_tot_cx, f"derived:exploratory_subgroups.{sg_r['subgroup_axis']}.{sg_r['subgroup_level']}.share", True)
    for tbl_key, gcols, mcols in list_specs:
        groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for row in results.get(tbl_key, []):
            gk = tuple(row[c] for c in gcols)
            groups.setdefault(gk, []).append(row)
        for gk, rows in groups.items():
            for mk in mcols:
                vals = [float(r[mk]) for r in rows if r.get(mk) is not None]
                if not vals:
                    continue
                _emit_derived(float(np.mean(vals)), f"derived:{tbl_key}.{gk}.{mk}.mean")
                if len(vals) > 1:
                    _emit_derived(float(np.std(vals, ddof=1)), f"derived:{tbl_key}.{gk}.{mk}.sd")
                _emit_derived(float(np.min(vals)), f"derived:{tbl_key}.{gk}.{mk}.min")
                _emit_derived(float(np.max(vals)), f"derived:{tbl_key}.{gk}.{mk}.max")

    lp_rows = {r["policy"]: r for r in results.get("label_policies", []) if r.get("architecture") == "densenet121"}
    if {"u_zeros", "u_excluded", "explicitly_labeled_only"}.issubset(lp_rows.keys()):
        n_all = float(lp_rows["u_zeros"]["n_images"])
        n_pos = float(lp_rows["u_zeros"]["n_pos_images"])
        n_uexcl = float(lp_rows["u_excluded"]["n_images"])
        n_expl = float(lp_rows["explicitly_labeled_only"]["n_images"])
        n_unc = n_all - n_uexcl
        n_neg_expl = n_expl - n_pos
        n_blank = n_uexcl - n_expl
        _emit_derived(n_all - n_expl, "derived:label_policies.n_dropped_explicit")
        _emit_derived(n_unc, "derived:label_policies.n_uncertain")
        _emit_derived(n_unc / n_all, "derived:label_policies.uncertain_frac", True)
        _emit_derived(n_neg_expl, "derived:label_policies.n_explicit_neg")
        _emit_derived(n_neg_expl / n_all, "derived:label_policies.explicit_neg_frac", True)
        _emit_derived(n_blank, "derived:label_policies.n_blank")
        _emit_derived(n_blank / n_all, "derived:label_policies.blank_frac", True)

    out = results.get("outlier_sensitivity_pre_e_001", [])
    if len(out) == 2:
        for k in out[0]:
            if isinstance(out[0][k], (int, float)) and isinstance(out[1][k], (int, float)):
                _emit_derived(float(out[0][k]) - float(out[1][k]), f"derived:outlier.{k}.diff")

    entries.extend(derived_records)

    # Pipeline CSV cells with contextual row identifiers
    id_cols = ("endpoint_id", "policy", "subgroup_axis", "subgroup_level", "architecture", "seed", "regime", "metric")
    for csv_p in sorted(csv_dir.glob("*.csv")):
        with open(csv_p, "r", encoding="utf-8", newline="") as f:
            for r_idx, row in enumerate(csv.DictReader(f), start=1):
                ctx_parts = [f"{ic}={row[ic]}" for ic in id_cols if row.get(ic)]
                ctx = "/".join(ctx_parts) if ctx_parts else f"row{r_idx}"
                for col, raw_val in row.items():
                    try:
                        fv = float(raw_val)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        entries.append({
                            "tier": "csv_cell",
                            "file": csv_p.name,
                            "key": f"{ctx}:{col}",
                            "value": fv,
                            "pct_eligible": abs(fv) <= 1.0,
                        })

    return entries


def _context_score(line_context: str, key: str, file_name: str) -> int:
    """Computes keyword alignment score strictly among already precision-valid key candidates."""
    lc = line_context.lower()
    lk = key.lower()
    score = 0
    if "densenet" in lc and "densenet121" in lk:
        score += 4
    if "efficientnet" in lc and "efficientnet_b0" in lk:
        score += 4
    if "tau_sens90" in lc or "sens-90" in lc or "sens90" in lc:
        if "sens90" in lk:
            score += 4
    if "youden" in lc and "youden" in lk:
        score += 4
    if "sens-95" in lc or "tau_sens95" in lc or "sens95" in lc:
        if "sens95" in lk:
            score += 4
    if "explicitly_labeled_only" in lc and "explicitly_labeled_only" in lk:
        score += 6
    if "u_ones" in lc and "u_ones" in lk:
        score += 6
    if "u_excluded" in lc and "u_excluded" in lk:
        score += 6
    if "u_zeros" in lc and "u_zeros" in lk:
        score += 4
    if "constant-prevalence" in lc and ("const_prev" in lk or "prevalence" in lk):
        score += 6
    if "nih test" in lc and ("cohort_a" in lk or "nih_test" in lk or "source_test" in lk):
        score += 2
    if "chexpert" in lc and ("cohort_b" in lk or "target" in lk):
        score += 2
    if "target-10%" in lc and "recalibration_target_10pct_platt" in lk:
        score += 4
    if file_name == "results.json" and (lk.startswith("primary_endpoints") or lk.startswith("bootstrap_by_architecture.densenet121.joint") or lk.startswith("bootstrap_by_architecture.efficientnet_b0.joint") or lk.startswith("cohort_summary")):
        score += 2
    return score


def strict_match_token(
    tok: str,
    entries: Sequence[Dict[str, Any]],
    allow_map: Dict[str, str],
    line_context: str = "",
) -> Dict[str, Any]:
    """Finds best numeric key match for a token within half-ULP rounding of printed precision."""
    sig_digits = count_significant_digits(tok)
    raw_val, is_pct, half_ulp, has_dec = parse_token_precision(tok)

    tier_rank = {"results_leaf": 0, "csv_cell": 1, "results_derived": 2}
    best_direct: Optional[Tuple[int, int, float, Dict[str, Any], bool]] = None

    for ent in entries:
        ev = ent["value"]
        if is_pct and not ent["pct_eligible"]:
            continue
        if not has_dec and not is_pct and float(ev).is_integer() and float(raw_val).is_integer():
            diff = abs(ev - raw_val)
            matched_here = diff <= 1e-9
            used_abs = False
        else:
            diff = abs(ev - raw_val)
            matched_here = diff <= half_ulp
            used_abs = False
            if not matched_here and not is_pct and raw_val >= 0.0 and ev < 0.0 and has_dec:
                adiff = abs(abs(ev) - raw_val)
                if adiff <= half_ulp:
                    diff = adiff
                    matched_here = True
                    used_abs = True
        if matched_here:
            cscore = _context_score(line_context, ent["key"], ent["file"])
            cand = (-cscore, tier_rank.get(ent["tier"], 9), diff, ent, used_abs)
            if best_direct is None or (cand[0], cand[1], cand[2]) < (best_direct[0], best_direct[1], best_direct[2]):
                best_direct = cand

    if best_direct is not None:
        _, _, diff, ent, used_abs = best_direct
        suffix = " (abs)" if used_abs else (" (*100%)" if is_pct else "")
        return {
            "sig_digits": sig_digits,
            "strict_status": "PASS_RESULTS",
            "matched_file": ent["file"],
            "matched_key": f"{ent['key']}{suffix}",
            "stored_value": ent["value"],
            "abs_diff": diff,
            "tolerance": half_ulp,
        }

    norm = tok.replace(",", "")
    if tok in ("10^{-4}", "10^{-3}"):
        cand_a = "1e-4" if "-4" in tok else "1e-3"
        if cand_a in allow_map:
            return {
                "sig_digits": sig_digits,
                "strict_status": "PASS_LT3_ALLOWLIST" if sig_digits < 3 else "FAIL_ALLOWLIST_ONLY",
                "matched_file": "docs/number_allowlist.json",
                "matched_key": allow_map[cand_a],
                "stored_value": None,
                "abs_diff": None,
                "tolerance": half_ulp,
            }
    if tok in allow_map or norm in allow_map:
        src = allow_map.get(tok) or allow_map[norm]
        return {
            "sig_digits": sig_digits,
            "strict_status": "PASS_LT3_ALLOWLIST" if sig_digits < 3 else "FAIL_ALLOWLIST_ONLY",
            "matched_file": "docs/number_allowlist.json",
            "matched_key": src,
            "stored_value": None,
            "abs_diff": None,
            "tolerance": half_ulp,
        }

    return {
        "sig_digits": sig_digits,
        "strict_status": "FAIL_UNMATCHED",
        "matched_file": "NONE",
        "matched_key": "UNMATCHED",
        "stored_value": None,
        "abs_diff": None,
        "tolerance": half_ulp,
    }


def build_number_pool(
    results_json_path: Path,
    csv_dir: Path,
    allowlist_path: Optional[Path],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Builds exact lookup dictionary from results.json, pipeline CSVs, and allowlist."""
    pool: Dict[str, str] = {}
    results = json.loads(results_json_path.read_text(encoding="utf-8"))
    _walk_json_numbers(results, "", pool)
    _derive_results_aggregates(results, pool)

    for csv_p in sorted(csv_dir.glob("*.csv")):
        with open(csv_p, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for col, raw_val in row.items():
                    try:
                        fv = float(raw_val)
                    except (TypeError, ValueError):
                        continue
                    _add_value_and_roundings(pool, fv, f"csv:{csv_p.name}:{col}")

    allow_map: Dict[str, str] = {}
    if allowlist_path and allowlist_path.is_file():
        data = json.loads(allowlist_path.read_text(encoding="utf-8"))
        for entry in data.get("entries", []):
            tok = str(entry["token"])
            src = f"allowlist ({entry['category']}): {entry['source']}"
            allow_map[tok] = src
            allow_map[tok.replace(",", "")] = src

    return pool, allow_map


def _clean_line_for_scan(line: str) -> str:
    """Strips markdown URLs, file paths, HTML sup tags, and hex hashes before tokenizing numbers."""
    cleaned = re.sub(r"\]\([^)]+\)", "]()", line)
    cleaned = re.sub(r"<sup>[^<]+</sup>", " ", cleaned)
    cleaned = re.sub(r"\b[0-9a-f]{8,64}\b", " ", cleaned)
    cleaned = re.sub(r"patient\d+/study\d+/view\d+_[A-Za-z]+\.jpg", " ", cleaned)
    return cleaned


def audit_markdown_file(
    doc_path: Path,
    results_json_path: Path,
    csv_dir: Path,
    allowlist_path: Optional[Path] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """Extracts every numeric token from doc_path and checks against pool + allowlist (and strict precision matching)."""
    pool, allow_map = build_number_pool(results_json_path, csv_dir, allowlist_path)
    strict_entries = _collect_strict_entries(results_json_path, csv_dir)
    lines = doc_path.read_text(encoding="utf-8").splitlines()

    matched: List[Dict[str, Any]] = []
    unmatched: List[Dict[str, Any]] = []
    all_tokens: List[Dict[str, Any]] = []
    strict_failures: List[Dict[str, Any]] = []

    for lineno, raw_line in enumerate(lines, start=1):
        scan_line = _clean_line_for_scan(raw_line)
        for m in NUM_PATTERN.finditer(scan_line):
            tok = m.group(0)
            norm = tok.replace(",", "")

            sinfo = strict_match_token(tok, strict_entries, allow_map, line_context=raw_line)
            rec = {
                "line": lineno,
                "token": tok,
                "context": raw_line.strip()[:140],
                **sinfo,
            }
            all_tokens.append(rec)

            # Standard pool lookup
            std_src: Optional[str] = None
            if tok == "10^{-4}" or tok == "10^{-3}":
                cand = "1e-4" if "-4" in tok else "1e-3"
                if cand in allow_map:
                    std_src = allow_map[cand]
            elif norm in pool:
                std_src = pool[norm]
            elif tok in pool:
                std_src = pool[tok]
            elif norm.rstrip("%") in pool:
                std_src = pool[norm.rstrip("%")]
            elif tok in allow_map or norm in allow_map:
                std_src = allow_map.get(tok) or allow_map[norm]

            if std_src is not None:
                matched.append({"line": lineno, "token": tok, "source": std_src, **sinfo})
            else:
                unmatched.append({"line": lineno, "token": tok, "context": raw_line.strip()[:140], **sinfo})

            if sinfo["sig_digits"] >= 3 and sinfo["strict_status"] != "PASS_RESULTS":
                strict_failures.append(rec)

    gt3_tokens = [r for r in all_tokens if r["sig_digits"] >= 3]
    return {
        "file": str(doc_path),
        "strict": strict,
        "total_tokens": len(matched) + len(unmatched),
        "matched_count": len(matched),
        "unmatched_count": len(unmatched),
        "gt3_total": len(gt3_tokens),
        "gt3_results_matched": sum(1 for r in gt3_tokens if r["strict_status"] == "PASS_RESULTS"),
        "gt3_strict_failures_count": len(strict_failures),
        "matched": matched,
        "unmatched": unmatched,
        "all_tokens": all_tokens,
        "strict_failures": strict_failures,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit all numbers in docs/MANUSCRIPT.md against saved outputs.")
    parser.add_argument("--doc", default="docs/MANUSCRIPT.md")
    parser.add_argument("--results-json", default="outputs/transfer_oldckpt_real_v1/results.json")
    parser.add_argument("--csv-dir", default="outputs/transfer_oldckpt_real_v1")
    parser.add_argument("--allowlist", default="docs/number_allowlist.json")
    parser.add_argument("--report-out", default="outputs/manuscript_number_audit.txt")
    parser.add_argument("--strict", action="store_true", help="Enforce strict results-key matching for >=3 sig-digit tokens.")
    parser.add_argument("--strict-out", default="", help="Optional path to write full strict per-token audit table.")
    parser.add_argument("--random-out", default="", help="Optional path to write 25 random token audit sample.")
    parser.add_argument("--random-seed", type=int, default=2026, help="Seed for random-25 token sample.")
    args = parser.parse_args(argv)

    res = audit_markdown_file(
        Path(args.doc),
        Path(args.results_json),
        Path(args.csv_dir),
        Path(args.allowlist),
        strict=args.strict,
    )

    lines = [
        MATCHING_RULES_TEXT.strip(),
        "",
        f"Audit File           : {res['file']}",
        f"Mode                 : {'STRICT (>=3 sig digits -> results/CSV key required)' if args.strict else 'STANDARD'}",
        f"Total Numbers        : {res['total_tokens']}",
        f"Standard Matched     : {res['matched_count']}",
        f"Standard Unmatched   : {res['unmatched_count']}",
        f">=3 Sig-Digit Tokens : {res['gt3_total']}",
        f">=3 Results-Matched  : {res['gt3_results_matched']}",
        f">=3 Strict Failures  : {res['gt3_strict_failures_count']} (includes allowlist-only external metadata)",
        "",
        "=== STANDARD UNMATCHED NUMBERS ===",
    ]
    if not res["unmatched"]:
        lines.append("(None - all numeric tokens verified against results.json, CSVs, or docs/number_allowlist.json)")
    else:
        for item in res["unmatched"]:
            lines.append(f"Line {item['line']}: {item['token']!r} | {item['context']}")

    lines.extend(["", "=== STRICT >=3 SIG-DIGIT NON-RESULTS / UNMATCHED TOKENS ==="])
    if not res["strict_failures"]:
        lines.append("(None - every >=3 sig-digit token matched a concrete results.json or CSV key within half-ULP)")
    else:
        for item in res["strict_failures"]:
            lines.append(
                f"Line {item['line']:4d} | {item['token']:12s} | sig={item['sig_digits']} | "
                f"{item['strict_status']} | file={item['matched_file']} | key={item['matched_key']}"
            )

    text_out = "\n".join(lines) + "\n"
    if args.report_out:
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_out).write_text(text_out, encoding="utf-8")

    if args.strict_out:
        s_lines = [
            MATCHING_RULES_TEXT.strip(),
            "",
            f"Audit File          : {res['file']}",
            f"Total Tokens        : {res['total_tokens']}",
            f">=3 Sig-Digit Count : {res['gt3_total']} (results-matched={res['gt3_results_matched']}, non-results={res['gt3_strict_failures_count']})",
            "",
            "=== ALL >=3 SIGNIFICANT-DIGIT TOKENS (MATCHED KEY & HALF-ULP PRECISION CHECK) ===",
        ]
        for r in res["all_tokens"]:
            if r["sig_digits"] >= 3:
                sval = f"{r['stored_value']:.10g}" if r["stored_value"] is not None else "N/A"
                sdiff = f"{r['abs_diff']:.2e}" if r["abs_diff"] is not None else "N/A"
                s_lines.append(
                    f"Line {r['line']:4d} | {r['token']:14s} | sig={r['sig_digits']} | {r['strict_status']:20s} | "
                    f"file={r['matched_file']} | key={r['matched_key']} | raw={sval} | diff={sdiff} | tol={r['tolerance']:.2e}"
                )
        s_lines.extend(["", "=== REMAINING (<3 SIGNIFICANT-DIGIT) TOKENS ==="])
        for r in res["all_tokens"]:
            if r["sig_digits"] < 3:
                s_lines.append(
                    f"Line {r['line']:4d} | {r['token']:14s} | sig={r['sig_digits']} | {r['strict_status']:20s} | "
                    f"file={r['matched_file']} | key={r['matched_key']}"
                )
        p_strict = Path(args.strict_out)
        p_strict.parent.mkdir(parents=True, exist_ok=True)
        p_strict.write_text("\n".join(s_lines) + "\n", encoding="utf-8")

    if args.random_out:
        rng = random.Random(args.random_seed)
        pool_recs = res["all_tokens"]
        sample_recs = rng.sample(pool_recs, min(25, len(pool_recs)))
        r_lines = [
            f"Random-25 Token Audit Sample (seed={args.random_seed}, N={len(sample_recs)}/{len(pool_recs)} total tokens)",
            f"Source Document: {res['file']}",
            "=" * 100,
        ]
        for idx, r in enumerate(sample_recs, start=1):
            sval = f"{r['stored_value']:.10g}" if r["stored_value"] is not None else "N/A"
            r_lines.append(
                f"{idx:2d}. Line {r['line']:4d} | token={r['token']!r:14s} | sig={r['sig_digits']} | "
                f"status={r['strict_status']:20s} | file={r['matched_file']} | key={r['matched_key']} | raw={sval}"
            )
            r_lines.append(f"    context: {r['context']}")
        p_rand = Path(args.random_out)
        p_rand.parent.mkdir(parents=True, exist_ok=True)
        p_rand.write_text("\n".join(r_lines) + "\n", encoding="utf-8")

    print(text_out)
    if args.strict:
        return 0 if (res["unmatched_count"] == 0 and res["gt3_strict_failures_count"] == 0) else 1
    return 0 if res["unmatched_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
