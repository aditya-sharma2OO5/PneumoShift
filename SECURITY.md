# Security Policy

## Scope & Clinical Non-Device Notice

**PneumoShift** is an academic machine learning research benchmark for external validation, probability calibration, and threshold transfer of chest radiograph pneumonia classifiers.

- This codebase is **not** a certified medical device, clinical decision-support product, or hardened hospital/PACS service.
- Do not deploy PneumoShift models or scripts in clinical production environments or expose inference scripts directly to untrusted network input without independent security hardening and regulatory review.

---

## Supported Versions

Security fixes are applied to the active `main` branch (`0.1.x` series in `pyproject.toml`). Historical provenance tags (such as `prov-hardening-v1`, `prov-hardening-v3`, `analysis-code-v1`, `spotcheck-v1`, and `spotcheck-v2`) are immutable research snapshots and are not patched retroactively.

| Version / Branch | Supported | Notes |
| :--- | :---: | :--- |
| `main` (`0.1.0`) | ✅ | Active branch receiving security and dependency updates |
| Historical provenance tags | ❌ | Immutable research/audit snapshots only |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities, leaked credentials, or dataset/privacy exposures through public GitHub issues, pull requests, or discussions.**

### Preferred Channel: GitHub Private Vulnerability Reporting
1. Navigate to the repository’s **Security** tab → **Advisories** → **Report a vulnerability** (`https://github.com/aditya-sharma2OO5/PneumoShift/security/advisories/new`).
2. Provide as much detail as possible so the issue can be reproduced safely:
   - Affected file(s), script, or dependency (e.g., `scripts/setup_real_data.py`, `src/pneumoshift/utils/io.py`).
   - Python / PyTorch / OS environment (`>= 3.10`, `torch >= 2.0.0`).
   - Minimal reproduction steps or proof of concept (**using synthetic `--smoke_test` inputs only—never attach real patient radiographs or private tokens**).
   - Potential impact (e.g., arbitrary code execution via pickle/checkpoint loading, path traversal, credential exposure, XSS in generated HTML reports).

### Response Expectations
- **Initial acknowledgment:** Target within **5 business days** on a best-effort academic maintainer schedule.
- **Triage & remediation:** Confirmed issues will be investigated, patched on `main`, and published with coordinated disclosure once a fix is ready.

---

## PneumoShift-Specific Security Model & Controls

Because PneumoShift processes large third-party medical imaging archives, serialized PyTorch weights, and Kaggle API credentials, contributors and users must follow these project-specific safeguards:

### 1. Unsafe Deserialization (`torch.load` & `np.load`)
- Several training and verification scripts (`scripts/train.py`, `scripts/evaluate_cross_domain.py`, `scripts/create_checkpoint_manifest.py`, and `scripts/verify_nih_predictions_against_checkpoints.py`) call `torch.load(..., weights_only=False)`, and prediction-stamping utilities (`scripts/stamp_predictions.py`, `scripts/verify_nih_predictions_against_checkpoints.py`) use `np.load(..., allow_pickle=True)`. Both invoke Python `pickle` deserialization.
- **User rule:** **Never** load `.pt`, `.pth`, `.ckpt`, or `.npz` files obtained from untrusted sources.
- **Integrity verification:** Before running evaluation or verification on locked weights, confirm file SHA-256 digests against [`configs/checkpoint_manifest.json`](configs/checkpoint_manifest.json) and verify linear classifier-head projection via [`scripts/verify_nih_predictions_against_checkpoints.py`](scripts/verify_nih_predictions_against_checkpoints.py).
- **Contributor rule:** All new `.npz` analysis/audit readers should enforce `allow_pickle=False` (matching [`scripts/audit_predictions.py`](scripts/audit_predictions.py) and [`scripts/crosscheck_transfer.py`](scripts/crosscheck_transfer.py)), and new checkpoint loaders should avoid `weights_only=False` wherever full state-dict-only loading (`weights_only=True`) suffices.

### 2. Dataset Archive Extraction (Zip-Slip / Path Traversal)
- [`scripts/setup_real_data.py`](scripts/setup_real_data.py) extracts `.zip`, `.tar`, `.tar.gz`, and `.tgz` dataset archives through `safe_extract_archive()`, which resolves target paths and raises `ArchiveSecurityError` if an archive member attempts directory traversal.
- Any contribution adding archive extraction or file-ingestion paths must preserve strict path-containment validation (`dest_path.resolve()` contained within the resolved target directory).

### 3. Configuration Parsing
- YAML configuration loading in [`src/pneumoshift/utils/io.py`](src/pneumoshift/utils/io.py) uses `yaml.safe_load()`. Never replace it with `yaml.load()` or `UnsafeLoader`.

### 4. Kaggle API Credentials & Institutional Dataset Compliance
- [`.gitignore`](.gitignore) blocks `kaggle.json`, `.env*`, `secrets.*`, `credentials.*`, and private keys (`*.key`, `*.pem`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`), as well as raw datasets (`/data/*`, excluding `!/data/splits/`).
- Store your Kaggle token strictly outside the repository (`~/.kaggle/kaggle.json` on Linux/macOS with `chmod 600 ~/.kaggle/kaggle.json`, or `%USERPROFILE%\.kaggle\kaggle.json` on Windows).
- Upstream cohorts (**NIH ChestX-ray14** and **Stanford CheXpert**) remain governed by their respective institutional data-use terms. Never commit radiographs, raw clinical tables, or patient-level artifacts beyond approved split manifests.

### 5. Offline HTML Deliverables (`reports/gallery.html`)
- [`reports/gallery.html`](reports/gallery.html) is intentionally built with **zero external CDN dependencies** so it can be inspected offline without third-party script execution or external network callbacks. New reporting/visualization code must preserve this zero-CDN isolation and properly escape any dynamic strings rendered into HTML.

### 6. Supply-Chain Dependencies
- Core image-parsing and ML dependencies include `torch`, `torchvision`, `timm`, `Pillow`, `opencv-python-headless`, `numpy`, and `pyyaml` (see [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml)). Contributors should keep dependency constraints compatible with patched upstream releases.

---

## Out of Scope for Security Reports

The following are **not** security vulnerabilities (use standard GitHub Issues or refer to project documentation instead):
- Model misclassifications, poor cross-domain AUROC, calibration error (`ECE_15`, negative/near-zero Brier skill scores), or screening threshold collapse—these are documented empirical behaviors of the evaluated models under institutional shift.
- Theoretical attacks that require a local user to run unverified scripts against malicious local files or checkpoints they explicitly supplied.
- Findings isolated to synthetic dummy tensors generated under `--smoke_test`.

---

## Related Community & Governance Files

- [Contributing Guidelines](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Accessibility Statement](ACCESSIBILITY.md)
