"""Lint tests guarding against unsupported claims and forbidden phrases in manuscript, README, and reports."""

from __future__ import annotations

from pathlib import Path
import re

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TARGET_FILES = (
    PROJECT_ROOT / "docs" / "MANUSCRIPT.md",
    PROJECT_ROOT / "docs" / "TITLE_OPTIONS.md",
    PROJECT_ROOT / "docs" / "figure_captions.md",
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "reports" / "gallery.html",
)


def find_forbidden_claims(text: str) -> list[str]:
    """Scans text for forbidden overclaims specified in Task G Part B."""
    hits: list[str] = []

    simple_patterns = [
        ("explainab", re.compile(r"explainab", re.IGNORECASE)),
        ("shortcut", re.compile(r"shortcut", re.IGNORECASE)),
        ("bidirectional", re.compile(r"bidirectional", re.IGNORECASE)),
        ("across datasets", re.compile(r"across\s+datasets", re.IGNORECASE)),
        ("degrades under shift", re.compile(r"degrad\w*\s+under\s+(?:\w+\s+)*shift", re.IGNORECASE)),
        ("ICU (unsupported descriptor)", re.compile(r"\bICU\b", re.IGNORECASE)),
    ]
    for label, pat in simple_patterns:
        for m in pat.finditer(text):
            snippet = text[max(0, m.start() - 25) : min(len(text), m.end() + 25)].replace("\n", " ")
            hits.append(f"{label}: ...{snippet}...")

    # 'recovered' is forbidden unless 'BSS' appears within +/- 150 characters
    for m in re.finditer(r"\brecover(?:ed|y|s|ing)?\b", text, re.IGNORECASE):
        window = text[max(0, m.start() - 150) : min(len(text), m.end() + 150)]
        if "BSS" not in window:
            snippet = text[max(0, m.start() - 25) : min(len(text), m.end() + 25)].replace("\n", " ")
            hits.append(f"recovered without BSS nearby: ...{snippet}...")

    return hits


@pytest.mark.parametrize("fpath", TARGET_FILES, ids=lambda p: p.relative_to(PROJECT_ROOT).as_posix())
def test_no_forbidden_claims_in_deliverables(fpath: Path) -> None:
    """Asserts updated manuscript, captions, titles, README, and HTML gallery contain no forbidden phrases."""
    assert fpath.is_file(), f"Missing target deliverable: {fpath}"
    violations = find_forbidden_claims(fpath.read_text(encoding="utf-8"))
    assert not violations, f"{fpath.name} contains forbidden claims:\n" + "\n".join(violations[:10])


def test_lint_detector_catches_violations() -> None:
    """Self-test ensuring lint helper rejects every forbidden pattern."""
    samples = [
        "Our explainability study shows gains.",
        "Visual shortcut reliance escalated.",
        "We evaluated bidirectional transfer across datasets.",
        "Calibration degrades under shift on external hospitals.",
        "Platt scaling recovered calibration error completely.",
        "Patients came from an inpatient/ICU mix.",
    ]
    for s in samples:
        assert len(find_forbidden_claims(s)) >= 1, f"Lint detector failed to flag: {s!r}"
