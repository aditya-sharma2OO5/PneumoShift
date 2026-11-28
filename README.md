# PneumoShift

**External Validation, Probability Calibration, and Screening Threshold Transfer of NIH ChestX-ray14 Pneumonia Classifiers on Stanford CheXpert**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 1. Overview & Study Scope

PneumoShift is a reproducible empirical evaluation benchmark for zero-shot pneumonia transfer from **NIH ChestX-ray14** (source development institution, official patient-disjoint splits) to **Stanford CheXpert** (`191,027` frontal radiographs across `64,534` patients under the primary unmentioned/uncertain-as-negative policy). Six locked checkpoints (`DenseNet-121` and `EfficientNet-B0` across seeds `42`, `1337`, `2024`, trained with `pos_weight = 98.08`) are evaluated directly in `float64` logit space under [`ANALYSIS_PLAN_TRANSFER.md`](ANALYSIS_PLAN_TRANSFER.md) (`v2.2.3`) and [`DEVIATIONS.md`](DEVIATIONS.md) (`PRE-E-001`).

Reverse-direction (`CheXpert -> NIH`) training/evaluation and empirical CheXpert visual saliency attribution audits are outside the executed `oldckpt_real_v1` scope and are listed strictly as future work.

### Key Empirical Findings (`oldckpt_real_v1`, $B = 2,000$ Fixed-Model Patient Bootstrap)
- **Discrimination Gap ($\Delta = \text{NIH test} - \text{CheXpert}$)**: AUROC dropped `+0.0837` (`0.675 -> 0.591`, `p < 0.001`, BH `q = 0.001`) in DenseNet-121 and `+0.0741` (`0.683 -> 0.608`, `p < 0.001`, BH `q = 0.001`) in EfficientNet-B0, despite nearly identical baseline prevalences (`2.16%` NIH test vs `2.45%` CheXpert).
- **Training-Induced Overconfidence & Affine Recalibration**: Both cohorts exhibited strong uncalibrated overconfidence (`ECE_15 = 0.282–0.310`, `mean_pred 0.25–0.44`), with `ECE` equal to `mean_pred - prevalence`. Validation temperature scaling fitted $T < 1$ (`0.258–0.926`), leaving `ECE_15 = 0.233–0.235`. Source Platt scaling achieved `ECE_15 <= 0.014` per seed but Brier skill scores (BSS) of `-0.003` to `+0.002` (no meaningful skill beyond a constant base-rate predictor; Target-10% Platt reached BSS `0.001–0.0055`).
- **Clinical Operating Point Collapse**: Validation-derived $\tau_{\text{sens90}}$ flagged `~81%` of NIH test images and `~94%` of CheXpert images as positive, pushing CheXpert sensitivity upward (`0.946 -> 0.966`, `0.938 -> 0.970`) while collapsing secondary specificity (`19.4% -> 6.5%`, `20.1% -> 6.2%`, `PPV = 2.53%`) — making the cutoff unusable in both cohorts.

---

## 2. Repository Layout

```text
PneumoShift/
├── ANALYSIS_PLAN_TRANSFER.md         # Frozen primary statistical analysis protocol (v2.2.3)
├── DEVIATIONS.md                     # Pre-specified protocol deviation log (PRE-E-001)
├── README_KAGGLE_INFERENCE.md        # Step-by-step Kaggle real-checkpoint inference guide
├── configs/                          # Experiment configurations & checkpoint provenance assets
│   ├── default.yaml                  # Base experiment configuration
│   ├── smoke_test.yaml               # Fast end-to-end synthetic smoke-test config
│   ├── checkpoint_manifest.json      # Locked 6-checkpoint SHA-256 & NIH val AUROC manifest
│   ├── nih_test_reference_logits.npz # Reference NIH test raw logits for gate checks
│   ├── data/                         # Dataset configurations (NIH, CheXpert, Synthetic)
│   ├── model/                        # Model backbone configs (DenseNet-121, EfficientNet-B0)
│   ├── train/                        # Training & optimizer parameter configs
│   ├── eval/                         # Evaluation & calibration parameter configs
│   ├── aggregation/                  # Summary table aggregation configs
│   ├── figures/                      # Publication figure styling configs
│   └── xai/                          # Attribution/localization configs (not executed on CheXpert)
├── docs/                             # Documentation, manuscript, captions & allowlists
│   ├── MANUSCRIPT.md                 # Scope-aligned research manuscript (NIH -> CheXpert)
│   ├── TITLE_OPTIONS.md              # Three neutral single-direction title/abstract candidates
│   ├── figure_captions.md            # Camera-ready captions for Figures 1–6, 5b & S1
│   ├── number_allowlist.json         # Approved non-pipeline citations, splits & hyperparams
│   ├── DATA_GUIDE.md                 # Dataset acquisition & folder organization guide
│   ├── METHODS.md                    # Formal statistical & experimental methodology
│   ├── ASSUMPTIONS.md                # Methodological assumptions & label policy notes
│   └── PHASE2_REPORT.md .. PHASE6_REPORT.md # Phase-by-phase development & audit reports
├── notebooks/                        # Kaggle training, inference & inspection notebooks
│   ├── kaggle_train_densenet121.ipynb# NIH ChestX-ray14 DenseNet-121 training notebook
│   ├── kaggle_train_efficientnet_b0.ipynb # NIH ChestX-ray14 EfficientNet-B0 training notebook
│   ├── kaggle_infer_old_checkpoints.ipynb # Locked 6-checkpoint CheXpert inference (oldckpt_real_v1)
│   ├── 01_data_audit.ipynb           # Cohort & label-split exploratory audit notebook
│   ├── 02_results_overview.ipynb     # Results inspection notebook
│   └── 03_xai_gallery.ipynb          # Visualization gallery notebook
├── outputs/
│   ├── transfer_oldckpt_real_v1/     # Frozen primary evaluation artifacts & v2 deliverables
│   │   ├── results.json              # Canonical full statistical results payload
│   │   ├── *.csv                     # Pipeline endpoint, calibration, policy & subgroup CSVs
│   │   ├── paper_tables/             # Initial v1 camera-ready tables
│   │   ├── paper_tables_v2/          # Task G Tables 1–7 (.csv, .json, .md, .tex)
│   │   ├── figures/                  # Initial v1 figures
│   │   └── figures_v2/               # Single-column EAI Figures 1–6, 5b, S1 (.pdf, 600 DPI .png)
│   ├── manuscript_number_audit.txt   # Latest MANUSCRIPT.md numeric-token audit report
│   ├── figures_v2_qa.txt             # Automated typography/layout/overlap QA report
│   └── transfer_run_manifest_template.txt # Protocol, script & CSV/JSON checksum manifest template
├── reports/
│   └── gallery.html                  # Standalone interactive HTML summary dashboard (zero CDN)
├── scripts/                          # CLI entry points for analysis, verification & deliverables
│   ├── analyze_transfer.py           # Frozen primary raw-logit transfer analysis pipeline
│   ├── crosscheck_transfer.py        # Independent minimal numpy/scipy/sklearn verification script
│   ├── audit_manuscript_numbers.py   # Extracts & verifies every number in docs/MANUSCRIPT.md
│   ├── export_paper_tables_v2.py     # Builds paper_tables_v2/ Tables 1–7 from results.json
│   ├── generate_transfer_figures.py  # Builds figures_v2/ (4.7 in EAI spec) & contact sheet + QA
│   ├── generate_run_manifest.py      # Emits SHA-256 provenance manifest template
│   ├── create_checkpoint_manifest.py # Builds locked checkpoint SHA-256 manifest
│   ├── verify_nih_predictions_against_checkpoints.py # Recomputes NIH logits vs classifier heads
│   ├── verify_phase7_gate.py         # Automated Phase 7 manuscript/gallery gate checks
│   ├── prepare_splits.py             # Patient-stratified split generator
│   ├── train.py                      # Source-domain model training CLI
│   ├── setup_real_data.py            # Dataset ingestion & extraction CLI
│   └── reproduce_all.py              # Master end-to-end workflow CLI
├── src/pneumoshift/                  # Core Python library
│   ├── analysis/                     # Frozen statistical bootstrap, GLM, calibration & pipeline modules
│   ├── data/                         # Dataset loaders, label harmonization, splits & transforms
│   ├── models/                       # Backbone factory and classification heads
│   ├── training/                     # Weighted BCE training loop & callbacks
│   ├── evaluation/                   # Calibration, threshold transfer & discrimination utilities
│   ├── aggregation/                  # Table formatting and export helpers
│   ├── figures/                      # Plotting theme & figure export helpers
│   ├── xai/                          # Attribution modules (not executed in oldckpt_real_v1; future work)
│   ├── viz/                          # Visualization helpers
│   └── utils/                        # Deterministic seeding, logging & I/O helpers
├── tests/                            # Unit tests, leakage checks, lint & deliverable suites
├── Makefile                          # Standardized developer commands
├── pyproject.toml                    # Package metadata, Black (`line-length = 100`), isort & pytest settings
└── requirements.txt                  # Pinned project dependencies
```

---

## 3. Quickstart, Setup & Verification

### Environment Setup
```bash
# Clone the repository
git clone https://github.com/aditya-sharma2OO5/PneumoShift.git
cd PneumoShift

# Install package and dependencies (dev extras include black, isort, flake8, mypy, pytest)
pip install -r requirements.txt
pip install -e ".[dev]"
```

### Verification & Deliverable Checks (No Real CheXpert Data Required)
```bash
# Synthetic smoke test (generates dummy radiographs and verifies zero-leakage splits)
python scripts/prepare_splits.py --smoke_test
pytest tests/test_smoke.py

# Full unit test suite, forbidden-claims lint, and deliverables QA
pytest -ra

# Audit every numeric token in docs/MANUSCRIPT.md against frozen results
python scripts/audit_manuscript_numbers.py

# Regenerate v2 camera-ready tables and check formatting
python scripts/export_paper_tables_v2.py
```

---

## 4. Kaggle Checkpoints & Provenance Verification

External evaluation on the six historical NIH checkpoints was executed under [`notebooks/kaggle_infer_old_checkpoints.ipynb`](notebooks/kaggle_infer_old_checkpoints.ipynb) (`run_id = "oldckpt_real_v1"`). See [`README_KAGGLE_INFERENCE.md`](README_KAGGLE_INFERENCE.md) for instructions on attaching datasets, checking SHA-256 lineage against [`configs/checkpoint_manifest.json`](configs/checkpoint_manifest.json), and running the NIH Sanity Gate.

To verify checkpoint-to-logit consistency on NIH without re-reading CheXpert labels, [`scripts/verify_nih_predictions_against_checkpoints.py`](scripts/verify_nih_predictions_against_checkpoints.py) confirms stored penultimate features project linearly to saved NIH logits ($z = x W^T + b$) within `1e-4`.

---

## 5. Clinical Disclaimer

This software is developed strictly for academic machine learning research and reproducible benchmark evaluation. It is **not** certified as a clinical medical device and must not be used for primary patient diagnosis or clinical care.
