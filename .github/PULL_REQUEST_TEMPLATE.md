## Summary & Motivation

<!-- Briefly explain what this PR changes, why it is needed, and link any related issue. -->
Closes #

## Type of Change

- [ ] Bug fix / engineering hardening
- [ ] Statistical analysis, calibration, or evaluation pipeline
- [ ] Documentation, manuscript, tables, figures, or HTML gallery (`reports/gallery.html`)
- [ ] Tests, CI, or developer tooling
- [ ] Future-work extension (isolated from frozen `oldckpt_real_v1` primary outputs)

---

## Verification Performed

<!-- List the exact commands you ran after your final edit and summarize observed results (do not report unrun checks). -->
- Command(s):
  ```bash
  # e.g., pytest -ra
  ```
- Environment (OS / Python / PyTorch):

---

## PneumoShift Engineering & Scientific Checklist

### Code Quality & Automated Tests
- [ ] Formatted with `black` (`line-length = 100`) and `isort` (`profile = "black"`).
- [ ] `flake8 src scripts tests` and `mypy src` pass with zero errors.
- [ ] `pytest -ra` passes (including `tests/test_smoke.py`, `tests/test_splits_leakage.py`, `tests/test_forbidden_claims_lint.py`, and `tests/test_transfer_deliverables.py`).

### Data Governance & Artifact Hygiene
- [ ] No datasets (`/data/*`), checkpoints (`*.pt`, `*.pth`, `*.ckpt`), credentials (`kaggle.json`, `.env*`), or patient metadata are included.
- [ ] No synthetic, placeholder, or quarantined (`results/quarantine/`) artifacts are written into `results/` (smoke/dry runs route to `outputs/`).

### Scientific, Provenance & Accessibility Invariants *(check if applicable)*
- [ ] Frozen `ANALYSIS_PLAN_TRANSFER.md` (`v2.2.3`) protocol is respected; any deviation or QC exception is logged in `DEVIATIONS.md`.
- [ ] Source-validation-only threshold/calibration selection preserved (zero target-domain leakage) and numerically stable raw `float64` logit math retained (`logaddexp` / `expit`).
- [ ] Publication curves remain strictly empirical (no smoothing/parametric curves), annotations read dynamically from `results.json`, and Okabe–Ito palettes / `run_figure_qa()` (`>= 7.0 pt`) pass.
- [ ] `python scripts/audit_manuscript_numbers.py` passes if `docs/MANUSCRIPT.md`, `docs/number_allowlist.json`, or `paper_tables_v2` changed.
- [ ] Accessibility preserved (`docs/figure_captions.md` updated for figure edits; `alt` text, semantic controls, and zero-CDN isolation preserved for `reports/gallery.html`).
