"""Audits every numeric token in docs/MANUSCRIPT.md against frozen pipeline outputs.

Matches extracted numeric tokens against:
  1. Direct leaf numbers in outputs/transfer_oldckpt_real_v1/results.json and CSVs
  2. Exact deterministic 3-seed means, SDs (ddof=1), min/max, complements (1 - x), and
     per-patient ratios computed strictly in-memory from results.json leaves
  3. docs/number_allowlist.json (citations, years, external dataset/config metadata with sources)

Prints a detailed audit report listing any unmatched numbers with line numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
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
    # Cohort derived counts, negatives, flagged rates, images/patient
    for ck, coh in results.get("cohort_summary", {}).items():
        n_img = float(coh["n_images"])
        n_pos = float(coh["n_pos_images"])
        n_pat = float(coh["n_patients"])
        _add_value_and_roundings(pool, n_img - n_pos, f"results.json:cohort_summary.{ck}.n_neg")
        _add_value_and_roundings(pool, n_img / max(n_pat, 1.0), f"results.json:cohort_summary.{ck}.img_per_pat")

    # Constant-prevalence reference Brier & NLL from cohort prevalences
    for ck, coh in results.get("cohort_summary", {}).items():
        p = float(coh["image_prevalence"])
        b_ref = p * (1.0 - p)
        nll_ref = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
        _add_value_and_roundings(pool, b_ref, f"results.json:const_prev.{ck}.brier")
        _add_value_and_roundings(pool, nll_ref, f"results.json:const_prev.{ck}.nll")
        _add_value_and_roundings(pool, 0.0, f"results.json:const_prev.{ck}.bss")

    # Joint complements & flagged-positive rates from bootstrap_by_architecture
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

        # Thresholds per seed 3-seed mean & SD
        for tname in ("tau_youden", "tau_sens90", "tau_sens95"):
            vals = [float(results["thresholds_per_seed"][f"{arch}_{s}"][tname]) for s in (42, 1337, 2024)]
            _add_value_and_roundings(pool, float(np.mean(vals)), f"results.json:thresholds.{arch}.{tname}.mean")
            _add_value_and_roundings(pool, float(np.std(vals, ddof=1)), f"results.json:thresholds.{arch}.{tname}.sd")

        # Scalers 3-seed mean & SD
        for sk in ("temp_T", "platt_a", "platt_b"):
            vals = [float(results["source_scalers"][f"{arch}_{s}"][sk]) for s in (42, 1337, 2024)]
            _add_value_and_roundings(pool, float(np.mean(vals)), f"results.json:scalers.{arch}.{sk}.mean")
            _add_value_and_roundings(pool, float(np.std(vals, ddof=1)), f"results.json:scalers.{arch}.{sk}.sd")

    # 3-seed aggregates over list tables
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

    # Add derived CheXpert raw label partition counts from label_policies (191027 total)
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

    # Corrupted excluded differences (all numeric fields)
    out = results.get("outlier_sensitivity_pre_e_001", [])
    if len(out) == 2:
        for k in out[0]:
            if isinstance(out[0][k], (int, float)) and isinstance(out[1][k], (int, float)):
                _add_value_and_roundings(pool, float(out[0][k]) - float(out[1][k]), f"results.json:outlier.{k}.diff")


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
) -> Dict[str, Any]:
    """Extracts every numeric token from doc_path and checks against pool + allowlist."""
    pool, allow_map = build_number_pool(results_json_path, csv_dir, allowlist_path)
    lines = doc_path.read_text(encoding="utf-8").splitlines()

    matched: List[Dict[str, Any]] = []
    unmatched: List[Dict[str, Any]] = []

    for lineno, raw_line in enumerate(lines, start=1):
        # Skip mailto / pure HTML superscript tags formatting noise
        scan_line = _clean_line_for_scan(raw_line)
        for m in NUM_PATTERN.finditer(scan_line):
            tok = m.group(0)
            norm = tok.replace(",", "")
            if tok == "10^{-4}" or tok == "10^{-3}":
                cand = "1e-4" if "-4" in tok else "1e-3"
                if cand in allow_map:
                    matched.append({"line": lineno, "token": tok, "source": allow_map[cand]})
                    continue
            if norm in pool:
                matched.append({"line": lineno, "token": tok, "source": pool[norm]})
            elif tok in pool:
                matched.append({"line": lineno, "token": tok, "source": pool[tok]})
            elif norm.rstrip("%") in pool:
                matched.append({"line": lineno, "token": tok, "source": pool[norm.rstrip("%")]})
            elif tok in allow_map or norm in allow_map:
                src = allow_map.get(tok) or allow_map[norm]
                matched.append({"line": lineno, "token": tok, "source": src})
            else:
                unmatched.append({"line": lineno, "token": tok, "context": raw_line.strip()[:140]})

    return {
        "file": str(doc_path),
        "total_tokens": len(matched) + len(unmatched),
        "matched_count": len(matched),
        "unmatched_count": len(unmatched),
        "matched": matched,
        "unmatched": unmatched,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit all numbers in docs/MANUSCRIPT.md against saved outputs.")
    parser.add_argument("--doc", default="docs/MANUSCRIPT.md")
    parser.add_argument("--results-json", default="outputs/transfer_oldckpt_real_v1/results.json")
    parser.add_argument("--csv-dir", default="outputs/transfer_oldckpt_real_v1")
    parser.add_argument("--allowlist", default="docs/number_allowlist.json")
    parser.add_argument("--report-out", default="outputs/manuscript_number_audit.txt")
    args = parser.parse_args(argv)

    res = audit_markdown_file(
        Path(args.doc),
        Path(args.results_json),
        Path(args.csv_dir),
        Path(args.allowlist),
    )

    lines = [
        f"Audit File     : {res['file']}",
        f"Total Numbers  : {res['total_tokens']}",
        f"Matched        : {res['matched_count']}",
        f"Unmatched      : {res['unmatched_count']}",
        "",
        "=== UNMATCHED NUMBERS ===",
    ]
    if not res["unmatched"]:
        lines.append("(None - all numeric tokens verified against results.json, CSVs, or docs/number_allowlist.json)")
    else:
        for item in res["unmatched"]:
            lines.append(f"Line {item['line']}: {item['token']!r} | {item['context']}")

    text_out = "\n".join(lines) + "\n"
    if args.report_out:
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_out).write_text(text_out, encoding="utf-8")
    print(text_out)
    return 0 if res["unmatched_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
