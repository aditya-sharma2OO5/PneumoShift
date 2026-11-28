# Neutral Title and Abstract Options (NIH ChestX-ray14 to Stanford CheXpert Transfer)

Three neutral, single-direction options matching the verified `oldckpt_real_v1` evidence base. Select one when preparing final submission.

---

## Option 1: Clinical Generalization and Calibration Focus

**Title:**  
External Validation, Probability Calibration, and Screening Threshold Transfer of NIH ChestX-ray14 Pneumonia Classifiers on Stanford CheXpert

**Abstract:**  
- **Background:** Pneumonia classifiers trained on institutional chest radiograph archives are commonly benchmarked by internal Area Under the Receiver Operating Characteristic curve (AUROC), leaving external calibration properties and operating-threshold behavior insufficiently characterized.
- **Methods:** We evaluated six fixed convolutional models—DenseNet-121 and EfficientNet-B0 trained across three random seeds (`42`, `1337`, `2024`) on patient-disjoint NIH ChestX-ray14 splits (`73,024` training images with `pos_weight = 98.08`; `13,500` validation images; `22,744` test images)—without retraining on `191,027` frontal radiographs (`64,534` patients) from Stanford CheXpert under a pre-specified raw-logit protocol. Primary confirmatory testing evaluated three-seed mean contrasts ($\Delta = \text{NIH test} - \text{CheXpert}$) for AUROC, raw-logit calibration slope, and sensitivity at NIH-validation $\tau_{\text{sens90}}$ using $B = 2,000$ patient-clustered bootstrap resamples (conditioning on the three fixed models) with Benjamini-Hochberg false discovery rate (FDR) control across six tests.
- **Results:** External AUROC fell from `0.675` to `0.591` for DenseNet-121 ($\Delta = +0.0837$, $p < 0.001$, $q = 0.001$) and from `0.683` to `0.608` for EfficientNet-B0 ($\Delta = +0.0741$, $p < 0.001$, $q = 0.001$). Both architectures were already severely overconfident in-domain (NIH test uncalibrated $\text{ECE}_{15} = 0.292$ and $0.282$; mean predicted probabilities `0.25–0.44` across cohorts and seeds vs `2.16%–2.45%` prevalence). Temperature scaling fitted on NIH validation yielded $T < 1$ and left CheXpert overconfident ($\text{ECE}_{15} = 0.235$ and $0.233$), whereas two-parameter source Platt scaling reduced $\text{ECE}_{15}$ to $\le 0.014$ per seed while yielding Brier skill scores (BSS) of `-0.003` to `+0.002` (no skill beyond a constant base-rate predictor). At validation-selected $\tau_{\text{sens90}}$, sensitivity was higher on CheXpert (`0.946 -> 0.966` and `0.938 -> 0.970`) because positive flagging rose from approximately `81%` to `94%`, reducing secondary specificity to `6.5%` and `6.2%` (`PPV = 2.53%`) and rendering the operating point clinically unusable in both cohorts.
- **Conclusions:** Zero-shot NIH-to-CheXpert deployment lowers discrimination by ~`0.07–0.08` AUROC despite matching `~2.2%–2.5%` prevalences, exposes class-weighting overconfidence present since training, and flags nearly the entire target cohort at source screening thresholds.

---

## Option 2: Statistical & Methods Focus

**Title:**  
Raw-Logit Auditing of Discrimination, Affine Recalibration, and Operating-Point Collapse in Zero-Shot NIH-to-CheXpert Pneumonia Transfer

**Abstract:**  
- **Background:** Evaluation of multi-label chest radiograph models across external hospitals requires separating ranking loss from training-induced probability miscalibration, prevalence mismatch between validation and test splits, and threshold-level false-positive inflation.
- **Methods:** Six hash-verified NIH ChestX-ray14 checkpoints (DenseNet-121 and EfficientNet-B0 across seeds `42`, `1337`, `2024`) were evaluated in `float64` logit space on `22,744` NIH test images (`2,518` patients) and `191,027` CheXpert frontal images (`64,534` patients) under the primary unmentioned/uncertain-as-negative policy (`2.45%` prevalence). Confirmatory inference tested $\Delta\mathrm{AUROC}$, $\Delta\mathrm{Calibration\ Slope}$, and $\Delta\mathrm{Sensitivity}(\tau_{\text{sens90}})$ via $B = 2,000$ patient-clustered bootstrap resamples (fixed models) and six-test Benjamini-Hochberg adjustment; secondary analyses examined temperature scaling, source Platt scaling, 20-split Target-10% Platt recalibration, threshold transfer, four label mappings, descriptive subgroups, and two corrupted static-noise CheXpert scans.
- **Results:** Five of six primary contrasts were significant: AUROC decreased (`+0.0837` DenseNet-121; `+0.0741` EfficientNet-B0; both $p < 0.001, q = 0.001$), DenseNet-121 logit calibration slope decreased (`+0.1755`, $q = 0.001$, driven by seeds `1337` and `2024`) while EfficientNet-B0 slope did not (`+0.0168`, $p = 0.686, q = 0.686$), and $\tau_{\text{sens90}}$ sensitivity shifted upward (`-0.0199`, $q = 0.024$; `-0.0322`, $q = 0.001$) alongside secondary specificity drops (`19.4% -> 6.5%`; `20.1% -> 6.2%`) driven by `93.6%–93.9%` positive flagging. Uncalibrated models exhibited training-induced overconfidence (`pos_weight = 98.08`; $\text{ECE}_{15}$ equal to mean predicted probability minus prevalence). Source Platt lowered $\text{ECE}_{15}$ ($\le 0.014$) with base-rate BSS (`-0.003` to `+0.002`), whereas Target-10% Platt reached BSS `0.001–0.0055`. Excluding two corrupted static-noise scans left AUROC virtually unchanged (`0.5981` vs `0.5983`).
- **Conclusions:** Unidirectional NIH-to-CheXpert evaluation demonstrates severe discrimination loss, unusable fixed-cutoff screening specificity in both cohorts, and negligible Brier skill even after post-hoc logit recalibration.

---

## Option 3: Concise Empirical Audit Focus

**Title:**  
Pre-Specified Benchmark of NIH ChestX-ray14 Pneumonia Models Evaluated Zero-Shot on Stanford CheXpert

**Abstract:**  
- **Background:** Single-institution benchmarks rarely report jointly how pneumonia models behave in discrimination, logit calibration, and thresholded triage when applied zero-shot to an external radiograph cohort.
- **Methods:** Under a locked analytical protocol, three DenseNet-121 and three EfficientNet-B0 checkpoints trained on NIH ChestX-ray14 (`73,024` train / `13,500` val / `22,744` test images) were applied to `191,027` Stanford CheXpert frontal images (`64,534` patients). Fixed-model uncertainty was quantified via $B = 2,000$ patient-clustered bootstrap resamples (`Delta = NIH test - CheXpert`) with Benjamini-Hochberg adjustment over six primary hypotheses.
- **Results:** Between-cohort AUROC gaps reached `+0.0837` (DenseNet-121: `0.675` to `0.591`, $p < 0.001, q = 0.001$) and `+0.0741` (EfficientNet-B0: `0.683` to `0.608`, $p < 0.001, q = 0.001$), with DenseNet-121 between-seed CheXpert AUROC SD of `0.035`. Calibration slope fell in DenseNet-121 (`0.581` to `0.406`, $p < 0.001, q = 0.001$) but remained stable in EfficientNet-B0 (`0.519` to `0.502`, $q = 0.686$). In-domain and external predictions shared large intercept overconfidence ($\text{ECE}_{15} = 0.282–0.310$; BSS `-6.17` to `-4.98`). Temperature scaling ($T < 1$) failed to align probabilities ($\text{ECE}_{15} = 0.233–0.235$); source Platt achieved $\text{ECE}_{15} \le 0.014$ but BSS `-0.003` to `+0.002`. Using NIH-validation $\tau_{\text{sens90}}$ flagged `~81%` of NIH test scans and `~94%` of CheXpert scans, yielding `PPV = 2.53%` and rendering the cutoff unusable in both cohorts. Exploratory subgroup spreads were smaller than seed variance, and restricting evaluation to explicitly labeled CheXpert studies (`71.37%` positive) reflects a distinct selected sub-cohort.
- **Conclusions:** Zero-shot transfer from NIH ChestX-ray14 to Stanford CheXpert reveals substantial discrimination drop and unviable operating specificity, highlighting fundamental model and labeling limits prior to external clinical deployment.
