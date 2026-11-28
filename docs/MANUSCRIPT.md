# External Validation, Probability Calibration, and Screening Threshold Transfer of NIH ChestX-ray14 Pneumonia Classifiers on Stanford CheXpert

**Authors:** Aditya Sharma<sup>1</sup>, PneumoShift Research Collaborative  
**Affiliations:** <sup>1</sup>Department of Computer Science & Biomedical Machine Learning Laboratory  
**Correspondence:** aditya12005sharma@gmail.com  
**Target Venue:** *The Lancet Digital Health* / *Nature Machine Intelligence* (Format: Original Research Article)

> [!NOTE]
> **Clinical Research Disclaimer**: PneumoShift is developed strictly for reproducible academic machine learning benchmarking of NIH-to-CheXpert domain transfer. It is **not** certified as a clinical medical device (FDA 510(k), PMA, or CE-MDR) and must **not** be used for primary patient diagnosis or clinical triage.

---

## Abstract

### Background
Automated pneumonia classifiers developed on retrospective institutional chest radiograph archives often experience sharp performance drops when applied to external hospital populations. Evaluating Area Under the Receiver Operating Characteristic curve (AUROC) alone conceals training-induced overconfidence present even before external deployment, prevalence differences across internal splits, and catastrophic false-positive alarm inflation at source-derived clinical screening thresholds.

### Methods
We evaluated six locked, hash-verified NIH ChestX-ray14 classifiers—DenseNet-121 and EfficientNet-B0 trained across three random seeds (`42`, `1337`, `2024`) with inverse-frequency positive class weighting (`pos_weight = 98.08` for Pneumonia)—zero-shot on all frontal radiographs of Stanford CheXpert (`N = 191,027`, `64,534` patients) under a pre-specified, logit-space transfer protocol (`ANALYSIS_PLAN_TRANSFER.md` v2.2.3). Models were trained on patient-disjoint official NIH splits (`73,024` train images across `23,807` patients) and evaluated strictly on NIH validation (`N = 13,500`, `4,201` patients), NIH test (`N = 22,744`, `2,518` patients), and CheXpert frontal examinations under the primary policy mapping unmentioned and uncertain pneumonia labels to negative (`4,675` positives, prevalence `2.45%`). Primary confirmatory analysis evaluated three-seed mean contrasts (`Delta = NIH test - CheXpert`) for AUROC, raw-logit calibration slope, and sensitivity at NIH-validation $\tau_{\text{sens90}}$ using $B = 2,000$ independent patient-clustered bootstrap resamples conditioned on the three fixed trained models (`p < 0.001` where $p \le 0.001$, floor `2/2001`), with Benjamini-Hochberg false discovery rate (FDR) control across all six tests. Secondary analyses evaluated 15-bin calibration against a constant-prevalence base-rate reference, source-fitted temperature and Platt scaling, 20-split Target-10% Platt recalibration, threshold operating metrics (`specificity`, flagged-positive rate, `PPV` as secondary contrasts), label uncertainty policies, exploratory subgroups, and sensitivity to two corrupted static-noise CheXpert scans.

### Findings
External AUROC decreased significantly in both architectures: DenseNet-121 declined from `0.675` (`[0.652, 0.700]`) on NIH test to `0.591` (`[0.584, 0.599]`) on CheXpert (`Delta = +0.0837`, `p < 0.001`, $q = 0.001$, CheXpert between-seed SD `0.035`), and EfficientNet-B0 declined from `0.683` (`[0.658, 0.707]`) to `0.608` (`[0.601, 0.616]`, `Delta = +0.0741`, `p < 0.001`, $q = 0.001$, seed SD `0.016`). Calibration slope flattened for DenseNet-121 (`0.581 -> 0.406`, `Delta = +0.1755`, `p < 0.001`, $q = 0.001$)—driven by seeds `1337` (`+0.252`) and `2024` (`+0.219`) vs `+0.055` in seed `42`—whereas EfficientNet-B0 slope stayed flat (`0.519 -> 0.502`, `Delta = +0.0168`, $p = 0.686$, $q = 0.686$). Severe probability overconfidence was already present in-domain (`ECE_15 = 0.292` and `0.282` on NIH test vs `0.310` and `0.303` on CheXpert; per-seed mean predictions `0.25–0.44` against `2.16%–2.45%` prevalence; uncalibrated `ECE_15` equals `mean prediction - prevalence`). Source temperature scaling fitted `T < 1` (`0.258–0.926`), sharpening logits without fixing the intercept shift (`ECE_15 = 0.235 / 0.233`). Source Platt scaling achieved $\text{ECE}_{15} \le 0.014$ per seed (`0.0044–0.0138`) with Brier skill scores (BSS) of `-0.003` to `+0.002`—zero practical skill beyond a constant base-rate predictor—while Target-10% Platt reached BSS `0.001` to `0.0055`. At validation-selected $\tau_{\text{sens90}}$, CheXpert sensitivity was higher than NIH test (`0.946 -> 0.966`, `p = 0.020`, $q = 0.024$; `0.938 -> 0.970`, `p < 0.001`, $q = 0.001$) strictly because the cutoff flagged `80.9%–80.2%` (`~81%`) of NIH test and `93.6%–93.9%` (`~94%`) of CheXpert images as positive, driving secondary specificity from `19.4% -> 6.5%` (DenseNet-121) and `20.1% -> 6.2%` (EfficientNet-B0) with `PPV = 2.53%`. This sensitivity increase is not a performance gain, and the operating point is unusable in both cohorts.

### Interpretation
Zero-shot transfer from NIH ChestX-ray14 to Stanford CheXpert produces an approximately `0.07–0.08` AUROC drop even when target base rates closely match (`2.16%` vs `2.45%`). Because `pos_weight = 98.08` overconfidence originates during training and validation-to-test NIH prevalences themselves differ (`1.03%` vs `2.16%`), external miscalibration reflects training parameterization and split shifts rather than cross-site failure alone. Although affine Platt recalibration lowers ECE, negligible Brier skill relative to base-rate prediction and near-total positive flagging at source screening cutoffs confirm that these classifiers remain unsuitable for clinical triage without fundamentally stronger discriminative modeling.

**Keywords:** Chest Radiography, External Validation, NIH ChestX-ray14, Stanford CheXpert, Probability Calibration, Platt Scaling, Threshold Transfer, Pneumonia Detection.

---

## 1. Introduction

Automated interpretation of frontal chest radiographs using convolutional neural networks has achieved high retrospective discrimination on internal benchmarks [1, 2], yet multi-center external evaluations routinely demonstrate large generalization gaps and subgroup disparities [3–6]. Previous audits of public radiograph repositories also highlight how label noise, demographic stratification, and institutional acquisition artifacts can confound model evaluation [7, 8]. Evaluating models strictly on internal test splits obscures three coupled statistical failure modes: true ranking loss under differing acquisition projections and comorbidities (atelectasis, cardiomegaly, edema, pleural effusion), extreme baseline miscalibration induced by class-weighted loss objectives during training, and unviable screening operating points when validation-selected probability thresholds are applied to cohorts with mismatched prevalences or logit distributions.

In chest radiography between **NIH ChestX-ray14** (source development institution) [9] and **Stanford CheXpert** (external target evaluation cohort) [10], transfer behavior is governed by three observable structural asymmetries:
1. **Projection Geometry & Resolution Shift**: Native `1024 x 1024` NIH radiographs contrast with CheXpert frontal examinations dominated (`84.6%`) by anteroposterior (`AP`) portable studies with variable aspect ratios [9, 10].
2. **Patient Clustering & Split Heterogeneity**: NIH test scans average `9.03` images per patient vs `2.96` in CheXpert (and `3.21` in NIH validation), while NIH validation (`1.03%` pneumonia) already has less than half the image prevalence of NIH test (`2.16%`).
3. **NLP Labeling Ontology & Blank Mentions**: NIH provides binary labels extracted from radiology reports [9], whereas CheXpert explicitly encodes positive (`1.0`), uncertain (`-1.0`), negative (`0.0`), and unmentioned/blank (`NaN`, accounting for `88.21%` of frontal studies) pneumonia tags [10].

This study isolates zero-shot transfer strictly in one clinical direction—**NIH ChestX-ray14 to Stanford CheXpert**—under a pre-specified, SHA-256-locked protocol (`ANALYSIS_PLAN_TRANSFER.md` v2.2.3). Specifically, the work makes four bounded empirical contributions:
1. **Clustered Confirmatory Transfer Benchmark (`NIH -> CheXpert`)**: We evaluate six locked checkpoints (DenseNet-121 and EfficientNet-B0 across three training seeds) in `float64` logit space against all `191,027` frontal Stanford CheXpert radiographs with $B = 2,000$ paired patient-clustered bootstrap resampling and 6-test Benjamini-Hochberg multiplicity control.
2. **Mechanistic Separation of Training-Induced Overconfidence from Recalibration Skill**: We demonstrate that baseline probability overconfidence (`mean predicted probability 0.25–0.44` vs `2.16%–2.45%` prevalence) exists in-domain due to `pos_weight = 98.08`, explain why source temperature scaling fails (`T < 1` cannot alter intercept shifts), and compare Platt ECE against Brier Skill Score (BSS) relative to a constant-prevalence base-rate reference.
3. **Audit of Clinical Screening Threshold Collapse via Flagged-Positive Burden**: Rather than reporting sensitivity in isolation, we pair sensitivity with secondary specificity, flagged-positive rate (`~81%` NIH vs `~94%` CheXpert at $\tau_{\text{sens90}}$), and secondary `PPV`, showing why apparent target sensitivity increases reflect clinical unviability in both cohorts.
4. **Pre-Specified Sensitivity & Subgroup Bounds**: We characterize target-label ontology sensitivity across all four CheXpert mappings (separating `explicitly_labeled_only` as a non-comparable selected cohort), descriptive demographic/projection subgroups relative to seed variability, and numerical stability under two decoded static-noise outliers (`DEVIATIONS.md` `PRE-E-001`). Reverse-direction (`CheXpert -> NIH`) transfer and post-hoc visual saliency attribution analysis were not executed in this study and remain future work.

---

## 2. Clinical Problem Formulation & Study Design

Figure 1 summarizes the single-direction `NIH -> CheXpert` evaluation pipeline (`run_id = oldckpt_real_v1`), linking locked NIH training/validation/test splits to external CheXpert inference strictly in raw `float64` logit space (`results.json`).

![Figure 1: Study Design and Pre-Specified NIH-to-CheXpert Transfer Protocol](../outputs/transfer_oldckpt_real_v1/figures_v2/fig1_study_design.png)
*Figure 1: Single-column schematic (`4.7 in`) of the pre-specified NIH ChestX-ray14 to Stanford CheXpert transfer benchmark (`ANALYSIS_PLAN_TRANSFER.md` v2.2.3). Six fixed models trained on NIH ChestX-ray14 are calibrated/thresholded strictly on NIH validation (`N = 13,500`) and evaluated on NIH test (`N = 22,744`) and CheXpert frontal (`N = 191,027`). High-resolution vector file: [`fig1_study_design.pdf`](../outputs/transfer_oldckpt_real_v1/figures_v2/fig1_study_design.pdf).* (See [figure_captions.md](figure_captions.md) for complete captions.)

### 2.1 Official NIH Splits and Stanford CheXpert Cohort
We evaluated unidirectional zero-shot transfer from **NIH ChestX-ray14** (Source) [9] to **Stanford CheXpert** (`chexpert-v10-small`, Target) [10]:
1. **NIH ChestX-ray14 (`112,120` total images, `30,805` unique patients)** [9]: Derived from the official patient-level split lists recorded in `data/splits/nih/nih_manifest.json` with zero patient overlap across four splits:
   - *Training (`nih_train.csv`)*: `73,024` images across `23,807` patients (pneumonia image prevalence `1.01%`, yielding inverse-frequency positive weight `pos_weight = 98.08`).
   - *Validation (`nih_val.csv`)*: `13,500` images across `4,201` patients (`3.21` images/patient; `139` positive images / `1.03%` image prevalence; `110` positive patients / `2.62%` patient prevalence). Used strictly for checkpoint selection, threshold determination, and source scaler fitting.
   - *Test (`nih_test.csv`)*: `22,744` images across `2,518` patients (`9.03` images/patient; `491` positive images / `2.16%` image prevalence; `277` positive patients / `11.00%` patient prevalence).
   - *Unused Calibration Carve-Out (`nih_target_cal.csv`)*: `2,852` images across `279` patients (`10.22` images/patient, prevalence `2.24%`), retained untouched and unused in this transfer analysis.
   Note that NIH validation (`1.03%`) and NIH test (`2.16%`) already differ more than twofold in image prevalence and nearly threefold in scans per patient (`3.21` vs `9.03`), so in-domain intercept shifts between validation and test reflect within-institution split differences rather than external shift.
2. **Stanford CheXpert Frontal (`224,316` total raw images across `65,240` patients filtered strictly via `Frontal/Lateral != "Lateral"`)** [10]: Measured prior to inference (`CHEXPERT_COHORT_MEASURED.json`), yielding all **`N = 191,027` frontal radiographs across `64,534` unique patients** (`2.96` images/patient). All images passed decoding (`EXCLUSIONS.json`: `n_excluded = 0`). Projection metadata comprise `161,590` anteroposterior (`AP`, `84.6%`), `29,420` posteroanterior (`PA`, `15.4%`), and `17` missing projection tags; sex comprises `112,151` male, `78,875` female, and `1` unrecorded; age comprises `<40` yr (`N = 26,268`), `40–64` yr (`N = 79,586`), and `>=65` yr (`N = 85,173`).

### 2.2 Shared Multi-Label Head and Preprocessing
Models were trained jointly over `SHARED_CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion", "Pneumonia", "Pneumothorax", "No Finding"]` (`8` logits), with Pneumonia read strictly from logit column index `5` ($z_5$). In both cohorts, single-channel grayscale radiographs are converted to 3 identical RGB channels via PIL `.convert("RGB")`, resized on the shorter edge to `256` px, center-cropped to `224 x 224` (`Resize(256)` + `CenterCrop(224)`), and normalized with ImageNet statistics. Per `ANALYSIS_PLAN_TRANSFER.md` §10.3, whereas native square `1024 x 1024` NIH scans preserve their full central aspect under `CenterCrop(224)`, non-square CheXpert scans experience variable longer-edge border trimming.

### 2.3 CheXpert Label Uncertainty Policies
Across `191,027` frontal CheXpert records, pneumonia labels consist of `4,675` explicit positives (`1.0`), `15,981` uncertain (`-1.0`, `8.37%`), `1,875` explicit negatives (`0.0`, `0.98%`), and `168,496` unmentioned/blank entries (`NaN`, `88.21%`):
1. **Primary Label Policy (`u_zeros`)**: Maps `1.0 -> 1` and `-1.0 / NaN -> 0` (`N = 191,027`, `4,675` positives, image prevalence `2.45%`, patient prevalence `6.09%` across `3,927` positive patients). All primary confirmatory contrasts and calibration benchmarks use this policy.
2. **`u_ones` (Secondary Mapping)**: Maps `1.0 / -1.0 -> 1` (`N = 191,027`, `20,656` positives, image prevalence `10.81%`, patient prevalence `21.45%` across `13,841` positive patients).
3. **`u_excluded` (Secondary Mapping)**: Drops `-1.0` uncertain studies (`N = 175,046` across `61,490` patients, `4,675` positives, `2.67%`).
4. **`explicitly_labeled_only` (Separate Selected Cohort)**: Restricts evaluation solely to explicit `1.0` and `0.0` annotations (`N = 6,550` across `5,522` patients, `4,675` positives, `71.37%` prevalence). Because this drops all `184,477` unmentioned and uncertain scans, it defines a selected sub-cohort not comparable to the full-cohort policies.

---

## 3. Methods

### 3.1 Model Architectures, Training Weights, and Inference Environment
We evaluated ImageNet-initialized **DenseNet-121** (`D = 1024` pooled features, dropout `0.2`) [11] and **EfficientNet-B0** (`D = 1280` pooled features, dropout `0.2`) [12] trained across three deterministic random seeds (`42`, `1337`, `2024`) per `configs/train/nih_densenet121.yaml` and `configs/train/nih_efficientnet_b0.yaml` (maximum `10` epochs, AdamW `lr = 1e-4`, `weight_decay = 1e-5`, plateau `factor = 0.5`, patience `2`, gradient clip norm `1.0`, early-stopping patience `3`, inverse-frequency `pos_weight = 98.08`). Checkpoints were selected on validation pneumonia AUROC (`0.747–0.748` DenseNet-121; `0.756–0.762` EfficientNet-B0 across epochs `1` and `5`) and hash-verified against `configs/checkpoint_manifest.json`. `CheXpert -> CheXpert` and `CheXpert -> NIH` models were not trained or evaluated. Forward passes on Kaggle (`Tesla T4`, `PyTorch 2.11.0+cu130`, batch size `64`, `git_commit = d79bc756ba9a60d628674f2af1a683bbc25e2e6e`) executed in mixed half-precision (`fp16` via `torch.amp.autocast`) after passing the automated **NIH Sanity Gate** (`|Delta AUROC| <= 1e-4`, Spearman `rho >= 0.999` vs `configs/nih_test_reference_logits.npz`), with all prediction bundles verified for `data_source == "real_inference"`, `run_id == "oldckpt_real_v1"`, and identical row ordering.

### 3.2 Logit-Space Protocol and Corrupted Scan Sensitivity (`DEVIATIONS.md` `PRE-E-001`)
Label-blind metadata/QC inspection prior to computing outcome metrics identified two non-anatomical static-noise frontal scans triggering extreme finite logits in `efficientnet_b0_2024`: row `68292` (`patient20683/study2/view1_frontal.jpg`, PA, Pneumonia `-54.97`, Edema `-98.44`) and row `76123` (`patient23121/study4/view2_frontal.jpg`, AP, Pneumonia `-123.38`). Under `float32` sigmoid conversion, `logit = -123.38` underflows to exact `0.0`, producing infinite NLL or arbitrary clipping distortion in `log(y_score)`. As documented in `DEVIATIONS.md` (`PRE-E-001`), the primary analysis retains all `N = 191,027` images (`0` clipped or winsorized) and computes all metrics directly from raw `float64` logits via `scipy.special.expit` and `numpy.logaddexp` (`NLL`), paired with a pre-specified sensitivity table comparing `N = 191,027` vs `N = 191,025` excluding rows `(68292, 76123)` (Table 7).

### 3.3 Calibration Regimes and Constant Base-Rate Reference
Calibration metrics ($M = 15$ equal-width `ECE_uniform` and equal-mass quantile `ECE_adaptive` bins in `src/pneumoshift/evaluation/calibration.py`), Brier score ($\text{BS}$), Brier Skill Score ($\text{BSS} = 1 - \text{BS} / [\bar{y}(1 - \bar{y})]$), NLL, and unpenalized binomial logistic calibration slope ($b$) and intercept ($a$) on raw logits $z$ ($\text{logit}(P(Y = 1)) = a + b \cdot z$, where perfect calibration satisfies $a = 0, b = 1$) [13, 14] were evaluated across raw logits, single-parameter NIH-validation temperature scaling ($\sigma(z / T)$) [15], two-parameter NIH-validation Platt scaling ($\sigma(a z + b)$) [18], and 20 patient-disjoint 10%/90% Target Platt splits (`seeds 100–119`). Alongside every empirical regime, Table 2 explicitly includes the zero-skill constant-prevalence base-rate reference ($\hat{p} = \bar{y}$, `BSS = 0.000`).

### 3.4 Clinical Operating Decision Thresholds
Decision thresholds were selected individually per seed strictly on fresh NIH validation predictions ($N = 13,500$) under $\hat{y} = \mathbb{I}(\sigma(z) \ge \tau)$ using largest-threshold tie-breaking:
- **$\tau_{\text{sens90}}$ (Primary Rule-Out Policy)**: $\max\{\tau : \text{Sensitivity}_{\text{val}}(\tau) \ge 0.90\}$.
- **$\tau_{\text{Youden}}$ (Secondary Informedness Rule)**: $\max\{\arg\max_\tau (\text{Sensitivity}_{\text{val}}(\tau) + \text{Specificity}_{\text{val}}(\tau) - 1)\}$.
- **$\tau_{\text{sens95}}$ (Secondary High-Sensitivity Rule-Out)**: $\max\{\tau : \text{Sensitivity}_{\text{val}}(\tau) \ge 0.95\}$.

Per `ANALYSIS_PLAN_TRANSFER.md` §9.4, target-optimal F1 thresholding ($\tau_{\text{max-F1}}$) was explicitly excluded because F1 cutoffs depend directly on cohort prevalence. Operating specificity, flagged-positive rate, and PPV contrasts remain strictly secondary/descriptive (`ANALYSIS_PLAN_TRANSFER.md` §4.3); no confirmatory $p$-values or $q$-values are claimed for them.

### 3.5 Confirmatory Multiplicity and Bootstrap Uncertainty Scope
For each architecture, confirmatory primary contrasts define 3-seed mean differences:
$$\Delta\bar{\theta} = \frac{1}{3}\sum_{s \in \{42, 1337, 2024\}} \left(\hat{\theta}_{\text{NIH test}, s} - \hat{\theta}_{\text{CheXpert}, s}\right)$$
across $\Delta\text{AUROC}$, $\Delta\text{Calibration Slope}$, and $\Delta\text{Sensitivity}(\tau_{\text{sens90}})$ (`6` tests total). Patient-clustered bootstrapping ($B = 2,000$, `seed = 42`) independently resamples NIH test patients (`2,518`) and CheXpert patients (`64,534`) while pairing identical cluster draws across seeds and models. Continuity-corrected two-sided empirical $p$-values follow:
$$p = \min\left(1.0,\; 2 \cdot \min\left( \frac{1 + \sum_{b=1}^B \mathbb{I}(\Delta\bar{\theta}^{*(b)} \le 0)}{B + 1},\; \frac{1 + \sum_{b=1}^B \mathbb{I}(\Delta\bar{\theta}^{*(b)} \ge 0)}{B + 1} \right)\right)$$
Critically, bootstrap 95% percentile intervals quantify **test-patient sampling uncertainty strictly conditioned on the three fixed trained models**—they do not include training-seed variance, which is reported separately via between-seed SD (`ddof = 1`). Where empirical $p \le 0.001$ (continuity floor `2 / 2001 = 0.0010`), it is reported conservatively as **`p < 0.001`**. Benjamini-Hochberg FDR control [16] (`alpha = 0.05`) is reported to 3 decimal places across the 6-test confirmatory family, paired with unpaired two-sample DeLong sensitivity tests [17]. All remaining calibration regimes, threshold metrics, label policies (`u_ones`, `u_excluded`, `explicitly_labeled_only`), and subgroups are non-confirmatory.

---

## 4. Empirical Results

### 4.1 Primary Confirmatory Endpoints and Per-Seed Estimates
Zero-shot transfer significantly lowered discrimination in both architectures (Table 1, Figure 2, Figure 5): DenseNet-121 declined from `0.675` (`[0.652, 0.700]`, NIH between-seed SD `0.0338`) to `0.591` (`[0.584, 0.599]`, CheXpert between-seed SD `0.0352`; `Delta = +0.0837`, gap seed SD `0.0016` across seeds `42 / 1337 / 2024`: `+0.0818`, `+0.0846`, `+0.0846`, `p < 0.001`, $q = 0.001$), while EfficientNet-B0 declined from `0.683` (`[0.658, 0.707]`, seed SD `0.0240`) to `0.608` (`[0.601, 0.616]`, seed SD `0.0165`; `Delta = +0.0741`, gap seed SD `0.0131`: `+0.0780`, `+0.0848`, `+0.0595`, `p < 0.001`, $q = 0.001$). Unclustered two-sample DeLong sensitivity tests [17] concurred on every seed (maximum $p = 4.82e-11$ DenseNet-121; $p = 5.98e-06$ EfficientNet-B0), and 3-seed mean AUPRC declined from `0.043 -> 0.036` (DenseNet-121) and `0.045 -> 0.038` (EfficientNet-B0).

For calibration slope (`Delta = NIH test - CheXpert`), DenseNet-121 showed a significant three-seed mean decline (`0.581 -> 0.406`, `Delta = +0.1755`, `p < 0.001`, $q = 0.001$), but inspecting individual seeds (Table 1) demonstrates that this was driven primarily by seeds `1337` (`+0.2522`) and `2024` (`+0.2190`), whereas seed `42` shifted only modestly (`+0.0554`, $p = 0.074$). EfficientNet-B0 exhibited virtually no between-cohort calibration slope change (`0.519 -> 0.502`, `Delta = +0.0168`, $p = 0.686$, $q = 0.686$).

#### Table 1: Primary Confirmatory Endpoints (3-Seed Means and Per-Seed Estimates)
*Delta = NIH test - CheXpert under primary `u_zeros` (`N = 191,027` vs `22,744`); $B = 2,000$ patient-clustered bootstrap resamples conditioned on fixed trained models (`p < 0.001` where $p \le 0.001$); between-seed SD (`ddof = 1`); BH $q$-values across 6-test family (`alpha = 0.05`).*

| Architecture | Primary Endpoint | Seed / Summary | NIH Test [95% CI] | CheXpert Frontal [95% CI] | Delta (NIH - Chx) [95% CI] | Delta Seed SD (ddof=1) | Bootstrap p (B=2,000) | BH q (3 dec) | Decision (alpha=0.05) | Per-Seed DeLong p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DenseNet-121 | AUROC (NIH test vs CheXpert) | 3-Seed Mean | 0.675 [0.652, 0.700] | 0.591 [0.584, 0.599] | +0.0837 [+0.0588, +0.1082] | 0.0016 | p < 0.001 | 0.001 | Reject H0 | - |
| DenseNet-121 | AUROC (NIH test vs CheXpert) | Seed 42 | 0.708 [0.683, 0.734] | 0.626 [0.617, 0.635] | +0.0818 [+0.0547, +0.1086] | - | p < 0.001 | - (mean family only) | Per-seed reference | 1.06e-11 |
| DenseNet-121 | AUROC (NIH test vs CheXpert) | Seed 1337 | 0.677 [0.651, 0.703] | 0.592 [0.583, 0.601] | +0.0846 [+0.0570, +0.1129] | - | p < 0.001 | - (mean family only) | Per-seed reference | 4.94e-12 |
| DenseNet-121 | AUROC (NIH test vs CheXpert) | Seed 2024 | 0.641 [0.611, 0.670] | 0.556 [0.547, 0.566] | +0.0846 [+0.0526, +0.1143] | - | p < 0.001 | - (mean family only) | Per-seed reference | 4.82e-11 |
| DenseNet-121 | Calibration Slope (raw logits) | 3-Seed Mean | 0.581 [0.490, 0.683] | 0.406 [0.368, 0.443] | +0.1755 [+0.0767, +0.2806] | 0.1054 | p < 0.001 | 0.001 | Reject H0 | - |
| DenseNet-121 | Calibration Slope (raw logits) | Seed 42 | 0.395 [0.340, 0.458] | 0.340 [0.315, 0.363] | +0.0554 [-0.0058, +0.1201] | - | 0.074 | - (mean family only) | Per-seed reference | - |
| DenseNet-121 | Calibration Slope (raw logits) | Seed 1337 | 0.852 [0.704, 1.014] | 0.600 [0.538, 0.660] | +0.2522 [+0.0893, +0.4225] | - | 0.0020 | - (mean family only) | Per-seed reference | - |
| DenseNet-121 | Calibration Slope (raw logits) | Seed 2024 | 0.497 [0.387, 0.616] | 0.278 [0.234, 0.325] | +0.2190 [+0.0964, +0.3439] | - | p < 0.001 | - (mean family only) | Per-seed reference | - |
| DenseNet-121 | Sensitivity at NIH-val tau_sens90 | 3-Seed Mean | 0.946 [0.929, 0.963] | 0.966 [0.962, 0.970] | -0.0199 [-0.0379, -0.0027] | 0.0183 | 0.020 | 0.024 | Reject H0 | - |
| DenseNet-121 | Sensitivity at NIH-val tau_sens90 | Seed 42 | 0.955 [0.937, 0.974] | 0.954 [0.948, 0.960] | +0.0010 [-0.0191, +0.0201] | - | 0.914 | - (mean family only) | Per-seed reference | - |
| DenseNet-121 | Sensitivity at NIH-val tau_sens90 | Seed 1337 | 0.943 [0.921, 0.964] | 0.970 [0.965, 0.975] | -0.0273 [-0.0512, -0.0064] | - | 0.0090 | - (mean family only) | Per-seed reference | - |
| DenseNet-121 | Sensitivity at NIH-val tau_sens90 | Seed 2024 | 0.941 [0.919, 0.963] | 0.974 [0.969, 0.979] | -0.0334 [-0.0563, -0.0106] | - | 0.0030 | - (mean family only) | Per-seed reference | - |
| EfficientNet-B0 | AUROC (NIH test vs CheXpert) | 3-Seed Mean | 0.683 [0.658, 0.707] | 0.608 [0.601, 0.616] | +0.0741 [+0.0494, +0.0995] | 0.0131 | p < 0.001 | 0.001 | Reject H0 | - |
| EfficientNet-B0 | AUROC (NIH test vs CheXpert) | Seed 42 | 0.705 [0.679, 0.731] | 0.627 [0.619, 0.636] | +0.0780 [+0.0507, +0.1045] | - | p < 0.001 | - (mean family only) | Per-seed reference | 1.99e-10 |
| EfficientNet-B0 | AUROC (NIH test vs CheXpert) | Seed 1337 | 0.685 [0.659, 0.711] | 0.600 [0.591, 0.608] | +0.0848 [+0.0574, +0.1124] | - | p < 0.001 | - (mean family only) | Per-seed reference | 1.49e-11 |
| EfficientNet-B0 | AUROC (NIH test vs CheXpert) | Seed 2024 | 0.658 [0.628, 0.687] | 0.598 [0.589, 0.607] | +0.0595 [+0.0287, +0.0893] | - | p < 0.001 | - (mean family only) | Per-seed reference | 5.98e-06 |
| EfficientNet-B0 | Calibration Slope (raw logits) | 3-Seed Mean | 0.519 [0.439, 0.604] | 0.502 [0.455, 0.549] | +0.0168 [-0.0760, +0.1129] | 0.0215 | 0.686 | 0.686 | Fail to reject | - |
| EfficientNet-B0 | Calibration Slope (raw logits) | Seed 42 | 0.355 [0.306, 0.405] | 0.345 [0.323, 0.369] | +0.0091 [-0.0434, +0.0637] | - | 0.730 | - (mean family only) | Per-seed reference | - |
| EfficientNet-B0 | Calibration Slope (raw logits) | Seed 1337 | 0.708 [0.589, 0.838] | 0.667 [0.597, 0.735] | +0.0411 [-0.0972, +0.1854] | - | 0.541 | - (mean family only) | Per-seed reference | - |
| EfficientNet-B0 | Calibration Slope (raw logits) | Seed 2024 | 0.495 [0.399, 0.598] | 0.495 [0.407, 0.567] | +0.0002 [-0.1228, +0.1337] | - | 1.000 | - (mean family only) | Per-seed reference | - |
| EfficientNet-B0 | Sensitivity at NIH-val tau_sens90 | 3-Seed Mean | 0.938 [0.920, 0.954] | 0.970 [0.966, 0.973] | -0.0322 [-0.0503, -0.0156] | 0.0243 | p < 0.001 | 0.001 | Reject H0 | - |
| EfficientNet-B0 | Sensitivity at NIH-val tau_sens90 | Seed 42 | 0.931 [0.907, 0.953] | 0.937 [0.930, 0.944] | -0.0061 [-0.0309, +0.0170] | - | 0.615 | - (mean family only) | Per-seed reference | - |
| EfficientNet-B0 | Sensitivity at NIH-val tau_sens90 | Seed 1337 | 0.945 [0.921, 0.967] | 0.981 [0.977, 0.985] | -0.0364 [-0.0600, -0.0144] | - | p < 0.001 | - (mean family only) | Per-seed reference | - |
| EfficientNet-B0 | Sensitivity at NIH-val tau_sens90 | Seed 2024 | 0.937 [0.913, 0.958] | 0.991 [0.988, 0.994] | -0.0542 [-0.0789, -0.0316] | - | p < 0.001 | - (mean family only) | Per-seed reference | - |

![Figure 2: Empirical ROC and Precision-Recall Curves](../outputs/transfer_oldckpt_real_v1/figures_v2/fig2_roc_pr_curves.png)
*Figure 2: Single-column (`4.7 in`) stacked **(a)** empirical ROC and **(b)** Precision-Recall curves computed from real logits (3-seed mean curves $\pm 1$ seed SD shaded bands; legend brackets show patient-clustered 95% CIs; markers show mean $\tau_{90}$ and $\tau_{\text{Youden}}$ operating points). Vector file: [`fig2_roc_pr_curves.pdf`](../outputs/transfer_oldckpt_real_v1/figures_v2/fig2_roc_pr_curves.pdf).*

---

### 4.2 Baseline Overconfidence, Post-Hoc Recalibration, and Brier Skill Scores
Both architectures were strongly overconfident prior to any external deployment (Table 2, Figure 3). Across all seeds and both cohorts, uncalibrated mean predicted probabilities ranged from `0.210` to `0.444` (`~0.25–0.44` except `0.210` in EfficientNet-B0 seed `42` on CheXpert) against true prevalences of `2.16%` (NIH test) and `2.45%` (CheXpert). This baseline overconfidence arises directly from training with `pos_weight = 98.08`, which produced negative calibration intercepts around `-3.35` to `-3.45` (`raw logits` centered well above clinical base rates) [13, 14]. Crucially, across every uncalibrated model/cohort row in Table 2, `ECE_uniform` equals **mean predicted probability minus prevalence** (`mean_pred - prevalence`: DenseNet-121 NIH test `0.3140 - 0.0216 = 0.2924`; CheXpert `0.3342 - 0.0245 = 0.3097`).

Evaluating recalibration against the constant base-rate predictor (`BSS = 0.000`, `NLL = 0.1150` on CheXpert) exposed sharp mechanistic limits:
- **Source Temperature Scaling ($T < 1$ Fails Intercept Offset)** [15]: Fitting scalar temperature $T$ on NIH validation yielded $T < 1$ across all six models (`0.258–0.926`), which *sharpened* logits (`z / T`) rather than softening them and fixes $\sigma(0 / T) = 0.5$ without relocating the training-induced intercept offset, leaving CheXpert $\text{ECE}_{15} = 0.2350$ (`BSS = -4.874`) and `0.2330` (`BSS = -4.119`).
- **Source Platt Scaling Aligns Marginal Rates Without Adding Brier Skill** [18]: Two-parameter affine Platt scaling fitted exclusively on NIH validation ($a = 0.754 \pm 0.297, b = -3.630 \pm 0.444$ DenseNet-121; $a = 0.726 \pm 0.240, b = -3.716 \pm 0.170$ EfficientNet-B0) lowered CheXpert $\text{ECE}_{15}$ to $\le 0.014$ across every seed (`0.0044–0.0138`; means `0.0079` and `0.0083`). However, Brier Skill Scores stayed between `-0.003` and `+0.002` (means `-0.000` and `+0.000`, NLL `0.1163` vs base-rate NLL `0.1150`)—confirming zero meaningful skill beyond predicting the constant base rate.
- **Target-10% Platt Benchmark**: Refitting Platt parameters on 20 patient-disjoint 10% CheXpert holdout splits yielded $\text{ECE}_{15} = 0.0011$ (`NLL = 0.1136` / `0.1133`, `Cal Slope = 1.066` / `1.012`) with small positive BSS (`0.001` to `0.0055` across seeds).

#### Table 2: 15-Bin Calibration and Post-Hoc Recalibration with Constant-Prevalence Reference
*Metrics evaluated in `float64` logit space (`expit` / `logaddexp`). Constant base-rate predictor rows provide exact zero-skill baselines (`BSS = 0.000`).*

| Architecture | Cohort | Calibration Regime | Prevalence | Mean Pred | ECE_uniform (M=15) | ECE_adaptive (M=15) | BSS | NLL | Brier Score | Cal Slope | Cal Intercept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference | NIH Test | 0. Constant-Prevalence Reference (Base Rate) | 0.0216 | 0.0216 | 0.0000 | 0.0000 | 0.000 | 0.1042 | 0.0211 | - | - |
| Reference | CheXpert Frontal | 0. Constant-Prevalence Reference (Base Rate) | 0.0245 | 0.0245 | 0.0000 | 0.0000 | 0.000 | 0.1150 | 0.0239 | - | - |
| DenseNet-121 | NIH Test | 1. NIH Test Uncalibrated | 0.0216 | 0.3140 +- 0.0654 | 0.2924 +- 0.0654 | 0.2924 +- 0.0654 | -6.167 +- 2.626 | 0.4685 +- 0.1267 | 0.1514 +- 0.0555 | 0.581 +- 0.240 | -3.389 +- 0.376 |
| DenseNet-121 | NIH Test | 2. NIH Test Source Temp Scaled | 0.0216 | 0.2450 +- 0.1435 | 0.2249 +- 0.1410 | 0.2263 +- 0.1386 | -5.799 +- 4.167 | 0.4368 +- 0.2311 | 0.1436 +- 0.0880 | 0.280 +- 0.072 | -3.389 +- 0.376 |
| DenseNet-121 | NIH Test | 3. NIH Test Source Platt Scaled | 0.0216 | 0.0164 +- 0.0011 | 0.0052 +- 0.0011 | 0.0054 +- 0.0009 | 0.007 +- 0.003 | 0.1010 +- 0.0015 | 0.0210 +- 0.0001 | 0.780 +- 0.118 | -0.563 +- 0.520 |
| DenseNet-121 | CheXpert Frontal | 4. CheXpert Uncalibrated | 0.0245 | 0.3342 +- 0.0967 | 0.3097 +- 0.0967 | 0.3097 +- 0.0967 | -5.372 +- 2.887 | 0.4720 +- 0.1512 | 0.1521 +- 0.0689 | 0.406 +- 0.171 | -3.367 +- 0.280 |
| DenseNet-121 | CheXpert Frontal | 5. CheXpert Source Temp Scaled | 0.0245 | 0.2566 +- 0.1841 | 0.2350 +- 0.1795 | 0.2369 +- 0.1765 | -4.874 +- 4.370 | 0.4255 +- 0.2578 | 0.1402 +- 0.1043 | 0.203 +- 0.092 | -3.367 +- 0.280 |
| DenseNet-121 | CheXpert Frontal | 6. CheXpert Source Platt Scaled | 0.0245 | 0.0166 +- 0.0031 | 0.0079 +- 0.0031 | 0.0082 +- 0.0026 | -0.000 +- 0.001 | 0.1163 +- 0.0000 | 0.0239 +- 0.0000 | 0.563 +- 0.195 | -1.318 +- 0.903 |
| DenseNet-121 | CheXpert Frontal (90% eval) | 7. Target-10% Platt (20 patient splits) | 0.0245 (full u_zeros) | Not stored in results.json | 0.0011 +- 0.0001 | 0.0023 +- 0.0002 | 0.003 +- 0.002 | 0.1136 +- 0.0010 | 0.0238 +- 0.0001 | 1.066 +- 0.044 | 0.234 +- 0.162 |
| EfficientNet-B0 | NIH Test | 1. NIH Test Uncalibrated | 0.0216 | 0.3035 +- 0.0355 | 0.2819 +- 0.0355 | 0.2819 +- 0.0355 | -5.954 +- 0.604 | 0.4553 +- 0.0285 | 0.1469 +- 0.0128 | 0.519 +- 0.178 | -3.450 +- 0.088 |
| EfficientNet-B0 | NIH Test | 2. NIH Test Source Temp Scaled | 0.0216 | 0.2445 +- 0.0321 | 0.2229 +- 0.0321 | 0.2243 +- 0.0314 | -5.869 +- 0.990 | 0.4580 +- 0.0660 | 0.1451 +- 0.0209 | 0.266 +- 0.055 | -3.450 +- 0.088 |
| EfficientNet-B0 | NIH Test | 3. NIH Test Source Platt Scaled | 0.0216 | 0.0162 +- 0.0018 | 0.0059 +- 0.0013 | 0.0065 +- 0.0008 | 0.008 +- 0.003 | 0.1012 +- 0.0009 | 0.0210 +- 0.0001 | 0.718 +- 0.066 | -0.780 +- 0.339 |
| EfficientNet-B0 | CheXpert Frontal | 4. CheXpert Uncalibrated | 0.0245 | 0.3272 +- 0.1041 | 0.3027 +- 0.1041 | 0.3027 +- 0.1041 | -4.976 +- 2.149 | 0.4485 +- 0.1320 | 0.1427 +- 0.0513 | 0.502 +- 0.161 | -3.350 +- 0.176 |
| EfficientNet-B0 | CheXpert Frontal | 5. CheXpert Source Temp Scaled | 0.0245 | 0.2575 +- 0.0794 | 0.2330 +- 0.0794 | 0.2335 +- 0.0791 | -4.119 +- 2.188 | 0.3889 +- 0.1314 | 0.1222 +- 0.0522 | 0.258 +- 0.054 | -3.350 +- 0.176 |
| EfficientNet-B0 | CheXpert Frontal | 6. CheXpert Source Platt Scaled | 0.0245 | 0.0161 +- 0.0049 | 0.0083 +- 0.0048 | 0.0084 +- 0.0048 | 0.000 +- 0.003 | 0.1163 +- 0.0027 | 0.0239 +- 0.0001 | 0.697 +- 0.051 | -0.758 +- 0.436 |
| EfficientNet-B0 | CheXpert Frontal (90% eval) | 7. Target-10% Platt (20 patient splits) | 0.0245 (full u_zeros) | Not stored in results.json | 0.0011 +- 0.0000 | 0.0025 +- 0.0005 | 0.004 +- 0.002 | 0.1133 +- 0.0007 | 0.0238 +- 0.0000 | 1.012 +- 0.025 | 0.040 +- 0.090 |

![Figure 3: Calibration Reliability, BSS, and ECE Across Regimes](../outputs/transfer_oldckpt_real_v1/figures_v2/fig3_calibration_reliability.png)
*Figure 3: **(a, b)** Equal-mass 15-bin reliability diagrams on log-log axes across all three seeds (uncalibrated dashed vs source Platt solid). **(c)** Brier Skill Score (symlog scale) showing Source Platt clustering at the constant base-rate line (`BSS = 0`). **(d)** Equal-width $\text{ECE}_{{15}}$ starting strictly at `0`. Vector file: [`fig3_calibration_reliability.pdf`](../outputs/transfer_oldckpt_real_v1/figures_v2/fig3_calibration_reliability.pdf).*

---

### 4.3 Clinical Threshold Transfer: Positive Flagging Inflation and Unusable Operating Points
For Primary Endpoint 3 (`Delta = NIH test - CheXpert`), sensitivity at validation-selected $\tau_{\text{sens90}}$ was statistically significantly higher on CheXpert than NIH test for both DenseNet-121 (`0.946 -> 0.966`, `Delta = -0.0199`, `p = 0.020`, $q = 0.024$) and EfficientNet-B0 (`0.938 -> 0.970`, `Delta = -0.0322`, `p < 0.001`, $q = 0.001$).

Evaluating sensitivity alongside flagged-positive rate and secondary specificity (Table 3, Figure 4, Supplementary Figure S1) explains why this increase **is explicitly not an improvement and renders the operating point clinically unusable in both cohorts**: because raw predicted probabilities are inflated upward, $\tau_{\text{sens90}}$ (`0.1017` DenseNet-121; `0.0939` EfficientNet-B0) flagged **`80.9%`–`80.2%` (`~81%`)** of NIH test images and **`93.6%`–`93.9%` (`~94%`)** of CheXpert images as positive. Consequently, secondary specificity fell from `19.4%` to `6.5%` (DenseNet-121) and from `20.1%` to `6.2%` (EfficientNet-B0), leaving CheXpert secondary PPV at **`2.53%`** (barely above `2.45%` CheXpert and `2.16%` NIH test prevalences; target NPV `98.71%` and `98.78%`). Secondary thresholds showed matching degradation: Youden's $J$ (`tau_Youden`) flagged `57.6% -> 67.3%` (DenseNet-121) and `50.1% -> 65.6%` (EfficientNet-B0) with secondary specificity falling `0.428 -> 0.330` and `0.504 -> 0.347` (PPV `<= 3.27%`), while $\tau_{\text{sens95}}$ flagged `90.5% -> 98.2%` and `87.0% -> 96.7%` (specificity `0.096 -> 0.018` and `0.132 -> 0.034`). Specificity and PPV remain strictly descriptive/secondary contrasts without confirmatory $p$/$q$ claims.

#### Table 3: Clinical Operating Threshold Transfer Breakdown (Secondary Specificity and PPV)
*Thresholds fitted per seed on NIH validation (`N = 13,500`, `1.03%` prevalence). Specificity, flagged-positive rate, and PPV columns are secondary/descriptive.*

| Architecture | Threshold Rule | NIH Val Cutoff (mean +- SD) | NIH Test Sens [95% CI] | CheXpert Sens [95% CI] | NIH Flagged Pos Rate | CheXpert Flagged Pos Rate | NIH Spec (Secondary) [95% CI] | CheXpert Spec (Secondary) [95% CI] | Delta Spec (Secondary, NIH - Chx) | NIH PPV (Prev) [Secondary] | CheXpert PPV (Prev) [Secondary] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DenseNet-121 | Source Sens-90 (tau_sens90) | 0.1017 +- 0.0425 | 0.946 [0.929, 0.963] | 0.966 [0.962, 0.970] | 0.809 +- 0.014 | 0.936 +- 0.022 | 0.194 [0.180, 0.208] | 0.065 [0.064, 0.066] | +0.129 [+0.115, +0.144] | 2.53% (Prev 2.16%) | 2.53% (Prev 2.45%) |
| DenseNet-121 | Source Youden J (tau_Youden) | 0.2334 +- 0.0234 | 0.793 [0.758, 0.829] | 0.777 [0.767, 0.786] | 0.576 +- 0.101 | 0.673 +- 0.175 | 0.428 [0.407, 0.451] | 0.330 [0.327, 0.333] | +0.098 [+0.077, +0.122] | 3.01% (Prev 2.16%) | 2.89% (Prev 2.45%) |
| DenseNet-121 | Source Sens-95 (tau_sens95) | 0.0586 +- 0.0296 | 0.981 [0.971, 0.990] | 0.992 [0.990, 0.994] | 0.905 +- 0.015 | 0.982 +- 0.007 | 0.096 [0.088, 0.105] | 0.018 [0.018, 0.019] | +0.078 [+0.070, +0.087] | 2.34% (Prev 2.16%) | 2.47% (Prev 2.45%) |
| EfficientNet-B0 | Source Sens-90 (tau_sens90) | 0.0939 +- 0.0507 | 0.938 [0.920, 0.954] | 0.970 [0.966, 0.973] | 0.802 +- 0.046 | 0.939 +- 0.060 | 0.201 [0.188, 0.215] | 0.062 [0.061, 0.063] | +0.139 [+0.126, +0.153] | 2.53% (Prev 2.16%) | 2.53% (Prev 2.45%) |
| EfficientNet-B0 | Source Youden J (tau_Youden) | 0.2528 +- 0.0470 | 0.747 [0.708, 0.786] | 0.765 [0.757, 0.774] | 0.501 +- 0.090 | 0.656 +- 0.243 | 0.504 [0.483, 0.526] | 0.347 [0.345, 0.349] | +0.157 [+0.135, +0.180] | 3.27% (Prev 2.16%) | 2.99% (Prev 2.45%) |
| EfficientNet-B0 | Source Sens-95 (tau_sens95) | 0.0606 +- 0.0345 | 0.965 [0.952, 0.976] | 0.983 [0.981, 0.986] | 0.870 +- 0.058 | 0.967 +- 0.040 | 0.132 [0.123, 0.142] | 0.034 [0.033, 0.034] | +0.099 [+0.089, +0.109] | 2.40% (Prev 2.16%) | 2.49% (Prev 2.45%) |

![Figure 4: Paired Clinical Operating Point Shift Across Thresholds](../outputs/transfer_oldckpt_real_v1/figures_v2/fig4_operating_points.png)
*Figure 4: Seed-paired dot plots (NIH test open vs CheXpert filled) at validation-selected $\tau_{{90}}$ and $\tau_{{\text{{Youden}}}}$: **(a)** sensitivity, **(b)** secondary specificity, and **(c)** flagged-positive rate (`~81% -> ~94%` at $\tau_{{90}}$). Vector file: [`fig4_operating_points.pdf`](../outputs/transfer_oldckpt_real_v1/figures_v2/fig4_operating_points.pdf).*

![Supplementary Figure S1: Empirical Cutoff Sweep](../outputs/transfer_oldckpt_real_v1/figures_v2/figS1_threshold_sweep.png)
*Supplementary Figure S1: Sensitivity, specificity, and flagged-positive rate swept across $\tau \in [0.01, 0.60]$ with per-seed NIH-validation $\tau_{{90}}$ and $\tau_{{\text{{Youden}}}}$ rug ticks. Vector file: [`figS1_threshold_sweep.pdf`](../outputs/transfer_oldckpt_real_v1/figures_v2/figS1_threshold_sweep.pdf).*

---

### 4.4 Confirmatory Multiplicity Summary, Label Uncertainty Policies, and Outliers
Across the pre-specified 6-test Benjamini-Hochberg family (Table 6, Figure 5), 5 of 6 null hypotheses were rejected (`Delta = NIH test - CheXpert`); only EfficientNet-B0 $\Delta\text{Slope}$ (`+0.0168`, $q = 0.686$) was non-significant.

Evaluating secondary CheXpert uncertainty mappings (Table 4, Figure 5b) over the full frontal cohort (`u_ones`: `20,656` positive scans across `13,841` patients, `10.81%` image prevalence; `u_excluded`: `175,046` scans, `2.67%`) gave comparable modest AUROC values (`0.602–0.627`), with AUPRC scaling monotonically with base rate (`0.036 -> 0.166` DenseNet-121; `0.038 -> 0.167` EfficientNet-B0). By contrast, `explicitly_labeled_only` drops all `184,477` unmentioned and uncertain exams to isolate a different, selected `N = 6,550` sub-cohort (`5,522` patients, `71.37%` positive prevalence; AUPRC `0.836` / `0.809`), rendering its metrics non-comparable to full-cohort policies. Excluding the two decoded static-noise scans (`rows 68292, 76123`, `N = 191,027` vs `191,025`) in Table 7 changed `efficientnet_b0_2024` AUROC by `-0.0001` (`0.5981` vs `0.5983`), Uncalibrated NLL by `+0.0003` (`0.5645` vs `0.5642`), and joint `Delta Slope` by `+0.0102`.

#### Table 4: CheXpert Label Uncertainty Policies (with Explicitly-Labeled Cohort Marked Separately)
*3-seed means $\pm$ SD (`ddof = 1`). Explicitly-labeled-only (`N = 6,550`, `71.37%` positive) is a different selected cohort and not directly comparable.*

| Label Policy | Cohort Scope | Architecture | Images (Positives) | Patients (Positives) | Image Prev | AUROC | AUPRC | Sens @ tau_sens90 | Spec @ tau_sens90 (Secondary) | Uncal ECE_15 | Uncal NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| u_zeros (Primary policy: unmentioned and uncertain = negative) | Full frontal cohort | DenseNet-121 | 191,027 (4,675) | 64,534 (3,927) | 2.45% | 0.591 +- 0.035 | 0.036 +- 0.005 | 0.966 +- 0.011 | 0.065 +- 0.022 | 0.310 +- 0.097 | 0.472 +- 0.151 |
| u_zeros (Primary policy: unmentioned and uncertain = negative) | Full frontal cohort | EfficientNet-B0 | 191,027 (4,675) | 64,534 (3,927) | 2.45% | 0.608 +- 0.016 | 0.038 +- 0.004 | 0.970 +- 0.029 | 0.062 +- 0.061 | 0.303 +- 0.104 | 0.449 +- 0.132 |
| u_ones (Uncertain mapped positive) | Full frontal cohort | DenseNet-121 | 191,027 (20,656) | 64,534 (13,841) | 10.81% | 0.623 +- 0.023 | 0.166 +- 0.016 | 0.978 +- 0.010 | 0.069 +- 0.023 | 0.226 +- 0.097 | 0.511 +- 0.115 |
| u_ones (Uncertain mapped positive) | Full frontal cohort | EfficientNet-B0 | 191,027 (20,656) | 64,534 (13,841) | 10.81% | 0.627 +- 0.002 | 0.167 +- 0.004 | 0.973 +- 0.034 | 0.065 +- 0.063 | 0.223 +- 0.097 | 0.497 +- 0.085 |
| u_excluded (Uncertain dropped) | Excludes 15,981 uncertain rows | DenseNet-121 | 175,046 (4,675) | 61,490 (3,927) | 2.67% | 0.602 +- 0.037 | 0.042 +- 0.007 | 0.966 +- 0.011 | 0.069 +- 0.023 | 0.301 +- 0.097 | 0.461 +- 0.149 |
| u_excluded (Uncertain dropped) | Excludes 15,981 uncertain rows | EfficientNet-B0 | 175,046 (4,675) | 61,490 (3,927) | 2.67% | 0.619 +- 0.016 | 0.044 +- 0.004 | 0.970 +- 0.029 | 0.065 +- 0.063 | 0.295 +- 0.105 | 0.440 +- 0.132 |
| explicitly_labeled_only (Different cohort; not comparable) | Selected cohort: explicit 0/1 only | DenseNet-121 | 6,550 (4,675) | 5,522 (3,927) | 71.37% | 0.700 +- 0.019 | 0.836 +- 0.014 | 0.966 +- 0.011 | 0.140 +- 0.034 | 0.358 +- 0.081 | 0.887 +- 0.149 |
| explicitly_labeled_only (Different cohort; not comparable) | Selected cohort: explicit 0/1 only | EfficientNet-B0 | 6,550 (4,675) | 5,522 (3,927) | 71.37% | 0.652 +- 0.031 | 0.809 +- 0.016 | 0.970 +- 0.029 | 0.089 +- 0.050 | 0.353 +- 0.081 | 0.923 +- 0.252 |

![Figure 5: Confirmatory 6-Test Forest Plots](../outputs/transfer_oldckpt_real_v1/figures_v2/fig5_primary_endpoints.png)
*Figure 5: Three stacked single-column forest plots showing 3-seed mean contrasts (`Delta = NIH test - CheXpert`) with patient-clustered 95% CIs (`B = 2,000`, conditioned on fixed models), staggered seed points, and right-hand BH $q$-values. Vector file: [`fig5_primary_endpoints.pdf`](../outputs/transfer_oldckpt_real_v1/figures_v2/fig5_primary_endpoints.pdf).*

![Figure 5b: Label Uncertainty Policy AUROC Dot Plot](../outputs/transfer_oldckpt_real_v1/figures_v2/fig5b_label_policies.png)
*Figure 5b: CheXpert AUROC across uncertainty mappings relative to `Chance = 0.50`, with hatched shading indicating the selected explicitly-labeled sub-cohort (`not comparable`). Vector file: [`fig5b_label_policies.pdf`](../outputs/transfer_oldckpt_real_v1/figures_v2/fig5b_label_policies.pdf).*

---

### 4.5 Exploratory (Descriptive) Subgroup Stratification
Strictly exploratory (descriptive) subgroup AUROCs under `u_zeros` (Table 5, Figure 6) varied tightly across projection (`AP` `0.602 / 0.615` vs `PA` `0.604 / 0.597`; prevalence `2.15%` vs `4.07%` and AUPRC `0.033 / 0.035` vs `0.061 / 0.059`), sex (`Female` `0.591 / 0.610` vs `Male` `0.592 / 0.609`), and age (`<40` `0.602 / 0.620` to `>=65` `0.585 / 0.600`, alongside descriptive secondary specificity dropping from `15.5% -> 3.4%` DenseNet-121 and `12.2% -> 4.2%` EfficientNet-B0 as uncalibrated ECE increased `0.255 -> 0.328`). Crucially, every between-stratum AUROC difference (`<= 0.020`) is smaller than the between-seed AUROC SD (`0.035` DenseNet-121; `0.016` EfficientNet-B0), so demographic/projection differences cannot be separated from training-seed noise. Patient-clustered 95% CIs were not generated for exploratory subgroups in frozen `results.json` and are omitted from Figure 6.

#### Table 5: Exploratory (descriptive)
*Exploratory descriptive subgroup results under `u_zeros` (`3-seed` mean $\pm$ SD, `ddof = 1`); subgroup differences are smaller than between-seed SD (`0.035` DenseNet-121; `0.016` EfficientNet-B0). Note `17` frontal rows lack `AP/PA` projection tags and `1` row lacks binary sex.*

| Subgroup Stratum | Architecture | Images (Positives) | Image Prev | AUROC (3-Seed Mean +- SD) | AUROC Seeds (42 / 1337 / 2024) | AUPRC (mean +- SD) | Sens @ tau_sens90 | Spec @ tau_sens90 (Secondary) | Uncal ECE_15 | Cal Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Projection: AP | DenseNet-121 | 161,590 (3,476) | 2.15% | 0.602 +- 0.035 | 0.642 / 0.588 / 0.577 | 0.033 +- 0.005 | 0.973 +- 0.007 | 0.057 +- 0.018 | 0.321 +- 0.104 | 0.447 +- 0.110 |
| Projection: AP | EfficientNet-B0 | 161,590 (3,476) | 2.15% | 0.615 +- 0.015 | 0.631 / 0.603 / 0.611 | 0.035 +- 0.002 | 0.970 +- 0.029 | 0.061 +- 0.063 | 0.307 +- 0.109 | 0.554 +- 0.183 |
| Projection: PA | DenseNet-121 | 29,420 (1,198) | 4.07% | 0.604 +- 0.014 | 0.617 / 0.605 / 0.590 | 0.061 +- 0.006 | 0.948 +- 0.030 | 0.107 +- 0.058 | 0.248 +- 0.058 | 0.456 +- 0.163 |
| Projection: PA | EfficientNet-B0 | 29,420 (1,198) | 4.07% | 0.597 +- 0.009 | 0.601 / 0.602 / 0.587 | 0.059 +- 0.005 | 0.970 +- 0.030 | 0.066 +- 0.050 | 0.281 +- 0.078 | 0.426 +- 0.179 |
| Sex: Female | DenseNet-121 | 78,875 (1,947) | 2.47% | 0.591 +- 0.033 | 0.624 / 0.590 / 0.559 | 0.036 +- 0.004 | 0.955 +- 0.009 | 0.081 +- 0.022 | 0.296 +- 0.086 | 0.379 +- 0.149 |
| Sex: Female | EfficientNet-B0 | 78,875 (1,947) | 2.47% | 0.610 +- 0.015 | 0.627 / 0.603 / 0.599 | 0.038 +- 0.003 | 0.960 +- 0.035 | 0.077 +- 0.074 | 0.287 +- 0.105 | 0.490 +- 0.162 |
| Sex: Male | DenseNet-121 | 112,151 (2,728) | 2.43% | 0.592 +- 0.037 | 0.629 / 0.593 / 0.554 | 0.037 +- 0.005 | 0.974 +- 0.012 | 0.054 +- 0.023 | 0.319 +- 0.105 | 0.433 +- 0.186 |
| Sex: Male | EfficientNet-B0 | 112,151 (2,728) | 2.43% | 0.609 +- 0.018 | 0.630 / 0.598 / 0.599 | 0.039 +- 0.004 | 0.976 +- 0.024 | 0.051 +- 0.052 | 0.314 +- 0.103 | 0.521 +- 0.162 |
| Age: <40 yr | DenseNet-121 | 26,268 (611) | 2.33% | 0.602 +- 0.029 | 0.623 / 0.614 / 0.570 | 0.037 +- 0.006 | 0.919 +- 0.029 | 0.155 +- 0.050 | 0.255 +- 0.052 | 0.415 +- 0.215 |
| Age: <40 yr | EfficientNet-B0 | 26,268 (611) | 2.33% | 0.620 +- 0.025 | 0.649 / 0.613 / 0.600 | 0.039 +- 0.006 | 0.932 +- 0.045 | 0.122 +- 0.071 | 0.254 +- 0.087 | 0.487 +- 0.125 |
| Age: 40-64 yr | DenseNet-121 | 79,586 (1,757) | 2.21% | 0.592 +- 0.037 | 0.632 / 0.586 / 0.559 | 0.032 +- 0.005 | 0.962 +- 0.013 | 0.068 +- 0.026 | 0.308 +- 0.094 | 0.390 +- 0.124 |
| Age: 40-64 yr | EfficientNet-B0 | 79,586 (1,757) | 2.21% | 0.609 +- 0.012 | 0.623 / 0.601 / 0.603 | 0.035 +- 0.003 | 0.969 +- 0.029 | 0.064 +- 0.064 | 0.300 +- 0.103 | 0.488 +- 0.161 |
| Age: >=65 yr | DenseNet-121 | 85,173 (2,307) | 2.71% | 0.585 +- 0.038 | 0.621 / 0.588 / 0.545 | 0.039 +- 0.006 | 0.982 +- 0.009 | 0.034 +- 0.016 | 0.328 +- 0.113 | 0.413 +- 0.197 |
| Age: >=65 yr | EfficientNet-B0 | 85,173 (2,307) | 2.71% | 0.600 +- 0.018 | 0.621 / 0.591 / 0.589 | 0.041 +- 0.004 | 0.981 +- 0.025 | 0.042 +- 0.055 | 0.320 +- 0.111 | 0.523 +- 0.178 |

![Figure 6: Exploratory Subgroup AUROC](../outputs/transfer_oldckpt_real_v1/figures_v2/fig6_exploratory_subgroups.png)
*Figure 6: Exploratory subgroup AUROC dot plot showing 3-seed means and individual seed estimates relative to chance (`0.50`). Patient-clustered CIs were not pre-computed for subgroups in `results.json`; corrupted-scan sensitivity is separated into Table 7. Vector file: [`fig6_exploratory_subgroups.pdf`](../outputs/transfer_oldckpt_real_v1/figures_v2/fig6_exploratory_subgroups.pdf).*

---

### 4.6 Consolidated Confirmatory Family & Outlier Sensitivity Tables

#### Table 6: Confirmatory 6-Test Benjamini-Hochberg Hypothesis Summary
*Pre-specified confirmatory family (`Delta = NIH test - CheXpert`, $B = 2,000$ patient-clustered bootstrap resamples on fixed models).*

| Test ID | Pre-Specified Hypothesis | Estimand (Delta = NIH test - CheXpert) | Seed SD (ddof=1) | Bootstrap p (B=2,000) | BH q-value (3 dec) | Verdict (alpha=0.05) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| H1 (DenseNet-121) | Delta AUROC (NIH_test - Target) | +0.0837 [+0.0588, +0.1082] | 0.0016 | p < 0.001 | 0.001 | REJECT H0 (Significant) |
| H2 (DenseNet-121) | Delta Calibration Slope (NIH_test - Target) | +0.1755 [+0.0767, +0.2806] | 0.1054 | p < 0.001 | 0.001 | REJECT H0 (Significant) |
| H3 (DenseNet-121) | Delta Sensitivity at tau_sens90 (NIH_test - Target) | -0.0199 [-0.0379, -0.0027] | 0.0183 | 0.020 | 0.024 | REJECT H0 (Significant) |
| H4 (EfficientNet-B0) | Delta AUROC (NIH_test - Target) | +0.0741 [+0.0494, +0.0995] | 0.0131 | p < 0.001 | 0.001 | REJECT H0 (Significant) |
| H5 (EfficientNet-B0) | Delta Calibration Slope (NIH_test - Target) | +0.0168 [-0.0760, +0.1129] | 0.0215 | 0.686 | 0.686 | FAIL TO REJECT (NS) |
| H6 (EfficientNet-B0) | Delta Sensitivity at tau_sens90 (NIH_test - Target) | -0.0322 [-0.0503, -0.0156] | 0.0243 | p < 0.001 | 0.001 | REJECT H0 (Significant) |

#### Table 7: Effect of Excluding Two Corrupted Static-Noise CheXpert Images (EfficientNet-B0 Seed 2024)
*Pre-specified `PRE-E-001` check (`N = 191,027` vs `191,025` excluding rows `68292` and `76123`). Replaces Figure Panel 6B.*

| Analysis Cohort (EfficientNet-B0 seed 2024) | Images (Positives) | AUROC | AUPRC | Uncal Slope | Uncal Intercept | Uncal NLL | Uncal ECE_15 | Source Platt NLL | Source Platt ECE_15 | 3-Seed EffNet Delta AUROC | 3-Seed EffNet Delta Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Primary: All frontal images (N=191,027) | 191,027 (4,675) | 0.5981 | 0.0347 | 0.4946 | -3.5324 | 0.5645 | 0.3852 | 0.1146 | 0.0044 | 0.0741 | 0.0168 |
| Sensitivity: Excluding 2 corrupted images (N=191,025) | 191,025 (4,674) | 0.5983 | 0.0347 | 0.5254 | -3.5262 | 0.5642 | 0.3852 | 0.1143 | 0.0044 | 0.0741 | 0.0066 |
| Difference (All - Excluded) | +2 (+1) | -0.0001 | -0.0000 | -0.0308 | -0.0062 | +0.0003 | -0.0000 | +0.0002 | +0.0000 | +0.0000 | +0.0102 |

---

## 5. Discussion & Clinical Translation

### 5.1 Separating External Ranking Loss from Internal Training Artifacts
Our `NIH -> CheXpert` findings clarify how internal validation creates a falsely reassuring view of clinical readiness even when institutional base rates match (`2.16%` NIH test vs `2.45%` CheXpert `u_zeros`). On transfer, discrimination drops by `0.074`–`0.084` AUROC (`p < 0.001`), while restricting evaluation to `explicitly_labeled_only` studies (`N = 6,550`, `71.37%` positive) measures an artificially enriched sub-cohort rather than representative external screening performance—highlighting label-audit caveats documented across public imaging repositories [7, 8]. Moreover, NIH validation (`1.03%`) and NIH test (`2.16%`) already differ over twofold in pneumonia prevalence and nearly threefold in scans per patient (`3.21` vs `9.03`), demonstrating that part of the in-domain calibration discrepancy arises within NIH itself.

### 5.2 Class-Weighting Bias and Why Lower ECE Under Platt Scaling Masks Zero Brier Skill
A central mechanistic result resolves why **temperature scaling** [15] and **Platt scaling** [18] diverge numerically yet leave real discrimination weak [13, 14]. Training with `pos_weight = 98.08` pushes raw predicted probabilities upward (`0.25–0.44` per seed vs `2.16%–2.45%` prevalence; uncalibrated `ECE_15 = mean_pred - prevalence`), anchored by negative intercept shifts (`-3.35` to `-3.45`). Because scalar temperature scaling ($z / T$) fixes $\sigma(0 / T) = 0.5$ and fitted $T < 1$ (`0.258–0.926`), it sharpens logits and cannot remove intercept overconfidence (`ECE_15 = 0.233–0.235`). Affine source Platt scaling learns both slope attenuation and an intercept offset ($b \approx -3.6$ to $-3.7$), lowering $\text{ECE}_{15}$ to $\le 0.014$ per seed. However, evaluating against the constant base-rate predictor reveals source Platt Brier Skill Scores of only `-0.003` to `+0.002` (and Target-10% Platt `0.001–0.0055`), confirming that alignment of marginal averages via Platt scaling supplies virtually zero probabilistic skill beyond predicting a constant base rate when underlying discrimination is weak.

### 5.3 Why Apparent Sensitivity Preservation Signals Triage Collapse
Evaluating validation-derived $\tau_{\text{sens90}}$ without flagged-positive rates could mislead readers into thinking sensitivity generalizes (`0.946 -> 0.966` DenseNet-121; `0.938 -> 0.970` EfficientNet-B0). Reporting flagged-positive fractions directly shows the true mechanism: the cutoff flags `~81%` of NIH test scans and `~94%` of CheXpert scans positive, driving secondary specificity to `6.5%` / `6.2%` and PPV to `2.53%`. An operating rule that flags over nine in ten exams as pneumonia-positive is clinically non-viable in both cohorts.

### 5.4 Open Scope Boundaries: Future Work
Two natural extensions remain outside the executed evidence base and are designated strictly as future work: (1) symmetric reverse-direction (`CheXpert -> NIH`) model training and validation under an equivalent pre-specified protocol, and (2) quantitative visual saliency and anatomical localization auditing on real CheXpert predictions (consistent with confounding concerns in prior chest radiograph analyses [7, 8]).

---

## 6. Regulatory Perspectives

Under US Food & Drug Administration (FDA), European Medicines Agency (EMA), and Health Canada **Good Machine Learning Practice (GMLP)** principles for Software as a Medical Device (SaMD):
1. **Total Product Lifecycle (TPLC) & Fixed-Cutoff Non-Viability**: Internal test benchmarks fail to capture out-of-domain discrimination (`0.074`–`0.084` AUROC loss; `Delta = NIH test - CheXpert`) or triage specificity collapse. Submissions should mandate multi-center external evaluation reporting full flagged-positive rates and `PPV` relative to local prevalence; claiming preserved sensitivity when `>80%–94%` of exams trigger positive alerts is clinically uninformative.
2. **Predetermined Change Control Plans (PCCP) & Brier Skill Auditing Over ECE Alone**: Rather than locking uncalibrated logits or scalar temperature scaling (`T < 1`), PCCPs authorizing post-hoc affine recalibration should audit **Brier Skill Score (`BSS`) and `NLL`** relative to a constant base-rate baseline—since low `ECE` (`<= 0.014`) can coexist with zero skill over constant-prevalence prediction.
3. **Numeric Stability & Partition Documentation**: Diagnostic pipelines require `float64` logit-space evaluation (`PRE-E-001`) against corrupted static-noise scans, cluster-aware intervals (`B = 2,000`), and explicit separation of selected cohorts (`explicitly_labeled_only`) from full-population policies (`u_zeros`, `u_ones`, `u_excluded`).

---

## 7. Limitations & Open Challenges

Eleven concrete methodological and empirical limitations bound these results:
1. **Weak Baseline Classifiers**: Discrimination was modest even in-domain (`NIH test` AUROC `0.675` DenseNet-121, `0.683` EfficientNet-B0) and weaker externally (`0.556–0.627` per seed on CheXpert), limiting clinical utility independent of transfer loss.
2. **Small-Positive Checkpoint Selection & Validation-to-Test Drop**: Checkpoints were selected using just `139` validation positives (`N = 13,500`, `1.03%`), yielding large internal validation-to-test AUROC drops of `0.04–0.11` (`0.747–0.762` validation vs `0.641–0.708` test across epochs `1` and `5`).
3. **Training-Induced `98x` Positive Weighting**: Inverse-frequency loss weighting (`pos_weight = 98.08`) drove extreme intercept overconfidence (`mean_pred 0.25–0.44`) in both source and target cohorts.
4. **Heterogeneous NLP Labelers & 88% Blank Labels**: NIH and CheXpert use different rule-based radiology labelers [9, 10], and `88.21%` (`~88%`) of CheXpert frontal exams lack explicit pneumonia mentions (`NaN`).
5. **Image Resolution & `CenterCrop` Differences**: Native `1024 x 1024` NIH geometry differs from variable-aspect CheXpert scans under fixed `Resize(256)` + `CenterCrop(224)` peripheral trimming.
6. **Single Transfer Direction**: Inference evaluated `NIH -> CheXpert` exclusively; reverse `CheXpert -> NIH` transfer was not trained or tested.
7. **Absence of Empirical Saliency Attribution Evaluation**: No post-hoc saliency, insertion/deletion, or non-anatomical confounding localization checks were executed on CheXpert.
8. **Unpropagated Validation-Threshold Uncertainty**: Cutoffs ($\tau_{\text{sens90}}$, $\tau_{\text{Youden}}$, $\tau_{\text{sens95}}$) were fitted on `139` NIH validation positives and held fixed during test bootstrapping.
9. **Mixed Half-Precision (`fp16`) GPU Inference**: Kaggle forward passes executed under `fp16` autocast prior to `float64` metric computation.
10. **Corrupted Decoded CheXpert Images (`PRE-E-001`)**: PIL decode checks alone could not filter two non-anatomical static-noise frontal scans (`rows 68292, 76123`), which triggered extreme logits (`-54.97`, `-123.38`) in `efficientnet_b0_2024` and required strict `logaddexp`/`expit` stability plus Table 7 sensitivity checks.
11. **Bootstrap Variance Conditional on Fixed Models**: Patient-clustered bootstrap intervals quantify test-patient sampling variance over the three fixed checkpoints only and do not include retraining variance across random initializations (reported separately via between-seed SD).

---

## 8. Reproducibility & Code Availability

All analysis code, hash-stamped provenance utilities, pre-specified protocols, and publication deliverable scripts are open-sourced under the MIT License:
- **Repository**: `https://github.com/aditya-sharma2OO5/PneumoShift`
- **Frozen Protocol & Deviation Record**: [`ANALYSIS_PLAN_TRANSFER.md`](../ANALYSIS_PLAN_TRANSFER.md) (`v2.2.3`) and [`DEVIATIONS.md`](../DEVIATIONS.md) (`PRE-E-001`)
- **Frozen Numerical Evidence**: `outputs/transfer_oldckpt_real_v1/` (`results.json`, stamped CSVs, `paper_tables/`, `paper_tables_v2/`, `figures/`, `figures_v2/`), plus [transfer_run_manifest_template.txt](../outputs/transfer_run_manifest_template.txt)
- **Key Reproduction & Audit Commands**:
  ```bash
  # Frozen primary raw-logit transfer analysis (commit d79bc756ba9a60d628674f2af1a683bbc25e2e6e)
  python scripts/analyze_transfer.py --preds-dir <OLD_CKPT_PREDS_DIR> --expected-commit d79bc756ba9a60d628674f2af1a683bbc25e2e6e

  # Independent numpy/scipy/sklearn verification script (synthetic-tested; real run deferred)
  python scripts/crosscheck_transfer.py --help

  # Export v2 publication tables and rebuild 4.7-in EAI figures
  python scripts/export_paper_tables_v2.py
  python scripts/generate_transfer_figures.py --version v2 --preds-dir <OLD_CKPT_PREDS_DIR> --expected-commit d79bc756ba9a60d628674f2af1a683bbc25e2e6e

  # Verify every numeric token in docs/MANUSCRIPT.md matches saved outputs
  python scripts/audit_manuscript_numbers.py
  ```

---

## References

1. Rajpurkar P, Irvin J, Ball RL, et al. Deep learning for chest radiograph diagnosis: A retrospective comparison of the CheXNeXt algorithm to practicing radiologists. *PLOS Medicine*. 2018;15(11):e1002686.
2. Irvin J, Rajpurkar P, Ko M, et al. CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. *AAAI Conference on Artificial Intelligence*. 2019;33(01):590-597.
3. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. *PLOS Medicine*. 2018;15(11):e1002683.
4. Kelly CJ, Karthikesalingam A, Suleyman M, Corrado G, King D. Key challenges for delivering clinical impact with artificial intelligence. *BMC Medicine*. 2019;17(1):195.
5. Cohen JP, Hashir M, Ruiz R, et al. TorchXRayVision: A library of chest X-ray datasets and models. *Medical Imaging with Deep Learning (MIDL)*. 2022;1-15.
6. Seyyed-Kalantari L, Liu G, McDermott M, Chen IY, Ghassemi M. Underdiagnosis bias of artificial intelligence algorithms applied to chest radiographs in under-served patient populations. *Nature Medicine*. 2021;27(12):2176-2182.
7. DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects spurious confounders. *Nature Machine Intelligence*. 2021;3(7):610-619.
8. Oakden-Rayner L. Exploring large-scale public medical image datasets. *Academic Radiology*. 2020;27(1):106-112.
9. Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification. *IEEE CVPR*. 2017;2097-2106.
10. Irvin J, Rajpurkar P, Ko M, et al. CheXpert: A large chest radiograph dataset with uncertainty labels. *arXiv preprint arXiv:1901.07031*. 2019.
11. Huang G, Liu Z, Van Der Maaten L, Weinberger KQ. Densely connected convolutional networks. *IEEE CVPR*. 2017;4700-4708.
12. Tan M, Le QV. EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*. 2019;6105-6114.
13. Van Calster B, Nieboer D, Vergouwe Y, De Cock B, Pencina MJ, Steyerberg EW. A calibration hierarchy for risk models was defined: from utopia to empirical data. *Journal of Clinical Epidemiology*. 2016;74:167-176.
14. Steyerberg EW. Clinical Prediction Models: A Practical Approach to Development, Validation, and Updating. Springer; 2008.
15. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. *ICML*. 2017;1321-1330.
16. Benjamini Y, Hochberg Y. Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*. 1995;57(1):289-300.
17. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics*. 1988;44(3):837-845.
18. Platt JC. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*. MIT Press; 1999:61-74.
