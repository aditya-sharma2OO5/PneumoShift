"""Generates an audit manifest recording git commit, frozen script/plan hashes, and input/output SHA-256 digests."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path
from typing import List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARCHITECTURES = ("densenet121", "efficientnet_b0")
SEEDS = (42, 1337, 2024)


def sha256_bytes(path: Path, lf_normalize: bool = False) -> str:
    raw = path.read_bytes()
    if lf_normalize:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def get_git_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or "UNKNOWN"


def build_manifest_text(
    preds_dir: Optional[Path] = None,
    out_dir: Path = PROJECT_ROOT / "outputs" / "transfer_oldckpt_real_v1",
) -> str:
    lines: List[str] = [
        "# PneumoShift Transfer Run Manifest",
        f"git_commit_head: {get_git_commit()}",
        "",
        "## Frozen Protocol & Code SHA-256 (LF-normalized for text files)",
    ]

    frozen_specs = [
        ("ANALYSIS_PLAN_TRANSFER.md", True),
        ("DEVIATIONS.md", True),
        ("configs/checkpoint_manifest.json", True),
        ("configs/nih_test_reference_logits.npz", False),
        ("scripts/analyze_transfer.py", True),
        ("scripts/crosscheck_transfer.py", True),
        ("scripts/audit_manuscript_numbers.py", True),
    ]
    for rel, lf_norm in frozen_specs:
        fp = PROJECT_ROOT / rel
        digest = sha256_bytes(fp, lf_normalize=lf_norm) if fp.is_file() else "MISSING"
        lines.append(f"{digest}  {rel}")

    for py_path in sorted((PROJECT_ROOT / "src" / "pneumoshift" / "analysis").glob("*.py")):
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        lines.append(f"{sha256_bytes(py_path, lf_normalize=True)}  {rel}")

    lines.extend(["", "## Input Prediction Files"])
    input_names: List[str] = ["NIH_GATE_PASSED.json", "EXCLUSIONS.json"]
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            input_names.extend([
                f"predictions_nih_val_{arch}_{seed}.npz",
                f"predictions_nih_test_{arch}_{seed}.npz",
                f"predictions_chexpert_frontal_{arch}_{seed}.npz",
            ])

    for name in input_names:
        if preds_dir is not None and (preds_dir / name).is_file():
            digest = sha256_bytes(preds_dir / name, lf_normalize=False)
            lines.append(f"{digest}  <preds_dir>/{name}")
        else:
            lines.append(f"<SHA256_PENDING_PREDS_DIR>  <preds_dir>/{name}")

    out_resolved = out_dir.resolve()
    root_resolved = PROJECT_ROOT.resolve()
    lines.extend(["", "## Pipeline Output CSV / JSON Files"])
    for fp in sorted(out_resolved.glob("*")):
        if fp.is_file() and fp.suffix.lower() in (".csv", ".json"):
            rel = fp.relative_to(root_resolved).as_posix()
            lines.append(f"{sha256_bytes(fp, lf_normalize=False)}  {rel}")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write transfer run SHA-256 manifest or template.")
    parser.add_argument("--preds-dir", default=None, help="Optional directory containing prediction files to hash.")
    parser.add_argument("--out-dir", default="outputs/transfer_oldckpt_real_v1")
    parser.add_argument("--manifest-out", default="outputs/transfer_run_manifest_template.txt")
    args = parser.parse_args()

    preds_p = Path(args.preds_dir) if args.preds_dir else None
    text = build_manifest_text(preds_dir=preds_p, out_dir=Path(args.out_dir))
    out_p = Path(args.manifest_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(text, encoding="utf-8")
    print(f"Wrote manifest to {out_p} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
