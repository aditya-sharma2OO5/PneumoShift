# Contributing to PneumoShift

Thank you for your interest in contributing to **PneumoShift**, an empirical benchmark for zero-shot external validation, probability calibration, and screening threshold transfer of pneumonia classifiers from **NIH ChestX-ray14** to **Stanford CheXpert**.

Because this repository supports peer-reviewed clinical machine learning research, contributions are held to strict **reproducibility, statistical integrity, and data-governance standards** alongside standard Python engineering practices.

> **Clinical Non-Device Notice:** PneumoShift is developed strictly for academic research and benchmark evaluation. It is **not** certified as a clinical medical device and must not be used or framed for primary patient diagnosis or clinical care.

---

## Table of Contents

1. [Code of Conduct, Security & Accessibility](#code-of-conduct-security--accessibility)
2. [Development Environment Setup](#development-environment-setup)
3. [Data Governance, Secrets & Artifact Hygiene](#data-governance-secrets--artifact-hygiene)
4. [Scientific & Statistical Integrity Standards](#scientific--statistical-integrity-standards)
5. [Code Quality & Verification Gates](#code-quality--verification-gates)
6. [Modifying Documentation, Tables, Figures & Manuscript](#modifying-documentation-tables-figures--manuscript)
7. [Submitting a Pull Request](#submitting-a-pull-request)

---

## Code of Conduct, Security & Accessibility

- Participation in this repository is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
- For accessibility commitments and reporting barriers in documentation, figures, or the HTML gallery, see [ACCESSIBILITY.md](ACCESSIBILITY.md).
- **Never report security vulnerabilities, exposed credentials, or dataset/PHI concerns in public issues or pull requests.** Follow [SECURITY.md](SECURITY.md) for private reporting.

---

## Development Environment Setup

### Prerequisites
- **Python:** `>= 3.10` (`pyproject.toml` targets `py310+`; project scripts are also tested on Python `3.12`).
- **Real Datasets Optional:** You do **not** need NIH ChestX-ray14 (~45 GB) or Stanford CheXpert (~11.5 GB) to develop, lint, or run the unit and deliverable test suites.

### Installation
```bash
git clone https://github.com/aditya-sharma2OO5/PneumoShift.git
cd PneumoShift

# Core + developer dependencies (pytest, pytest-cov, black, flake8, isort, mypy)
pip install -r requirements.txt
pip install -e ".[dev]"
```

If you are working on explainability modules (`src/pneumoshift/xai/`), install the optional extra:
```bash
pip install -e ".[dev,xai-extra]"
```

> **Windows Note:** `Makefile` targets (`install-dev`, `lint`, `format`, `test`, `test-smoke`) work via Git Bash or WSL, while `make clean` relies on POSIX `rm` and `find`. In Windows PowerShell or CMD, run `pytest`, `flake8`, `mypy`, `black`, and `isort` directly.

---

## Data Governance, Secrets & Artifact Hygiene

1. **Never Commit Datasets, Checkpoints, or Credentials:**
   - Raw datasets (`/data/*`, except `!/data/splits/`), model checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.h5`, `*.onnx`), archives, `outputs/`, `results/runs/`, and credentials (`kaggle.json`, `.env*`, `secrets.*`, `*.key`, `*.pem`) are excluded in `.gitignore`.
   - Never attach patient radiographs, raw clinical metadata rows, or Kaggle API credentials to issues or PRs.
2. **Never Write Non-Empirical Artifacts to `results/`:**
   - The `results/` hierarchy (`results/predictions/`, `results/tables/`, `results/figures/`) is reserved exclusively for verified empirical artifacts.
   - Rapid smoke tests and dry runs must route outputs to `outputs/smoke/<run_id>/` or `outputs/dry_run/`—never pollute `results/`.
   - Prediction-generating scripts (e.g., `scripts/train.py`) refuse to overwrite existing empirical files unless `--allow_overwrite` or a distinct `--run_id` / `--output_dir` is explicitly provided. Do not weaken these guards.
3. **Never Access Quarantined Data:**
   - Files under `results/quarantine/` or arrays lacking verified provenance stamps (`data_source == "real_inference"`) are strictly prohibited in evaluation, aggregation, or figure generation.

---

## Scientific & Statistical Integrity Standards

All contributors modifying modeling, data splitting, evaluation, calibration, threshold transfer, or plotting code must uphold the invariants in [`AGENTS.md`](AGENTS.md), [`ANALYSIS_PLAN_TRANSFER.md`](ANALYSIS_PLAN_TRANSFER.md) (`v2.2.3`), and [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md):

### 1. Frozen Protocol & Deviation Logging
- `ANALYSIS_PLAN_TRANSFER.md` (`v2.2.3`, tag `prov-hardening-v3`) is **frozen**. Do not silently modify pre-specified endpoints, the 6-test Benjamini–Hochberg FDR family, bootstrap parameters ($B = 2{,}000$, seed `42`), or threshold selection rules.
- Any post-hoc addition, analytical change, or label-blind QC exception must be recorded in [`DEVIATIONS.md`](DEVIATIONS.md) following Section 12.1 of `ANALYSIS_PLAN_TRANSFER.md` (**Date**, **Reason**, **Original Analysis**, **Changed Analysis**), with pre-specified and amended results reported side-by-side.

### 2. Zero Patient & Target-Domain Leakage
- Patient IDs must remain strictly disjoint across `train`, `val`, `test`, and target-calibration splits (`tests/test_splits_leakage.py`).
- Clinical operating thresholds ($\tau_{\text{Youden}}$, $\tau_{\text{sens90}}$) and source recalibrators ($T$, source Platt scaling) must be selected or fitted **strictly on source validation** (`val`) and transferred blindly to target test cohorts.
- Target-domain recalibration (~10% patient-disjoint target calibration split) may only be evaluated as an explicit **oracle recalibration benchmark** and must never be conflated with zero-shot transfer performance.

### 3. Provenance Lineage & Numerical Stability
- Empirical tables and figures must consume only `data_source == "real_inference"` prediction arrays verified against [`configs/checkpoint_manifest.json`](configs/checkpoint_manifest.json) and [`configs/nih_test_reference_logits.npz`](configs/nih_test_reference_logits.npz).
- Compute NLL, logistic calibration slope/intercept, Platt scaling, temperature scaling, and Brier skill scores directly from raw `float64` `y_logits` using numerically stable logit formulations (`logaddexp`, `log_sigmoid`, `scipy.special.expit`)—never from pre-computed probability arrays `y_score` that can underflow on extreme logits (see [`DEVIATIONS.md`](DEVIATIONS.md), `PRE-E-001`).

### 4. Empirical Curves, Dynamic Annotations & Multi-Seed Rigor
- **Zero synthetic curves or cosmetic smoothing:** All ROC and Precision–Recall curves must be computed directly from raw empirical `(y_true, y_score)` coordinates via `roc_curve()` and `precision_recall_curve()`. Operating-point markers must be indexed directly from the empirical curve coordinates.
- **Zero hardcoded metric annotations:** Never hardcode AUROC values, CIs, $p$-values, or error bars in plotting functions; read them dynamically from verified `results.json` or empirical arrays.
- **Multi-seed replication:** Comparative training benchmarks must replicate across at least 3 distinct seeds (default: `42, 1337, 2024` in `configs/default.yaml`) with early stopping on `val_pneumonia_auroc` and results reported as mean $\pm$ SD.
- **Study scope discipline:** Reverse-direction (`CheXpert -> NIH`) training/evaluation and empirical CheXpert visual saliency/attribution audits are outside the executed `oldckpt_real_v1` scope and must remain clearly separated as future work.

---

## Code Quality & Verification Gates

### Formatting & Static Analysis
Formatting and test settings are configured in [`pyproject.toml`](pyproject.toml) (`line-length = 100`, `target-version = ["py310"]`, `isort` `profile = "black"`):

```bash
# Format
black src scripts tests configs
isort src scripts tests

# Lint & type-check
flake8 src scripts tests
mypy src
```

### Required Local Checks Before Opening a PR

1. **Fast synthetic smoke test (zero external datasets required):**
   ```bash
   python scripts/prepare_splits.py --smoke_test
   pytest tests/test_smoke.py
   ```
2. **Full unit, leakage, lint & deliverable QA suite:**
   ```bash
   pytest -ra
   ```
3. **Dry-run transfer pipeline (when touching `src/pneumoshift/analysis/` or `scripts/analyze_transfer.py`):**
   ```bash
   python scripts/analyze_transfer.py --dry-run --out-dir outputs/dry_run
   ```
4. **Independent statistical cross-check (when touching metrics, thresholds, or calibration):**
   Verify numerical agreement against [`scripts/crosscheck_transfer.py`](scripts/crosscheck_transfer.py), which independently verifies outputs using only `numpy`, `scipy`, `scikit-learn`, and the Python stdlib without importing `src/pneumoshift/analysis/`.
5. **Checkpoint-to-logit consistency (when touching NIH predictions or model heads locally with checkpoints):**
   ```bash
   python scripts/verify_nih_predictions_against_checkpoints.py
   ```

---

## Modifying Documentation, Tables, Figures & Manuscript

PneumoShift enforces automated consistency checks between prose deliverables and frozen pipeline results:

- **Forbidden-Claims Lint:** [`tests/test_forbidden_claims_lint.py`](tests/test_forbidden_claims_lint.py) scans [`docs/MANUSCRIPT.md`](docs/MANUSCRIPT.md), [`docs/TITLE_OPTIONS.md`](docs/TITLE_OPTIONS.md), [`docs/figure_captions.md`](docs/figure_captions.md), [`README.md`](README.md), and [`reports/gallery.html`](reports/gallery.html) to reject unsupported scope claims (such as claiming empirical CheXpert explainability/shortcuts, bidirectional transfer, or calibration recovery without `BSS` context). Run `pytest tests/test_forbidden_claims_lint.py` after any prose or caption edit.
- **Manuscript Numeric Provenance Audit:** Whenever updating `docs/MANUSCRIPT.md`, `docs/number_allowlist.json`, or table exports, run:
  ```bash
  python scripts/audit_manuscript_numbers.py
  ```
  To inspect a full per-token precision table for $\ge 3$ significant-digit values, add `--strict-out outputs/number_audit_strict.txt` (note that passing `--strict` exits non-zero if any $\ge 3$ significant-digit token maps only to `docs/number_allowlist.json`, such as external citations or dataset counts).
- **Camera-Ready Tables & Figures:**
  - Regenerate v2 tables strictly from frozen `results.json` via `python scripts/export_paper_tables_v2.py` (tested by `tests/test_transfer_deliverables.py`).
  - Keep publication plots in [`scripts/generate_transfer_figures.py`](scripts/generate_transfer_figures.py) colorblind-safe (Okabe–Ito palette) and synchronized with [`docs/figure_captions.md`](docs/figure_captions.md).

---

## Submitting a Pull Request

1. **Branch from `main`** with a focused, single-purpose change (avoid mixing code refactors, frozen analysis edits, and manuscript edits in one PR).
2. **Write clear, imperative commit messages** (Conventional Commits recommended, e.g., `fix(analysis): stabilize logaddexp edge case` or `docs(audit): update number allowlist`).
3. **Reference any related issue** and clearly state what changed, why, and how it was verified.
4. **Pre-submission checklist:**
   - [ ] `flake8 src scripts tests` and `mypy src` pass cleanly.
   - [ ] `black` and `isort` formatting applied (`line-length = 100`).
   - [ ] `pytest -ra` passes (including `test_splits_leakage.py`, `test_forbidden_claims_lint.py`, and `test_transfer_deliverables.py`).
   - [ ] `python scripts/audit_manuscript_numbers.py` passes if manuscript prose, tables, or allowlists changed.
   - [ ] Any departure from `ANALYSIS_PLAN_TRANSFER.md` is logged in `DEVIATIONS.md`.
   - [ ] Zero datasets, model weights, credentials, or synthetic/quarantined artifacts under `results/`.
