"""Build a 500-row spot-check reference bundle from saved Kaggle CheXpert predictions.

Samples 500 random rows (seed=2026) deterministically across all 6 CheXpert frontal
prediction .npz files, verifies strict row/path/patient/raw-label alignment across
all 6 models, and saves outputs/spotcheck_reference.npz containing:
  - row_indices (int64, fixed 500 sampled row indices)
  - metadata_path (str)
  - raw_pneumonia (float64: 1.0, 0.0, -1.0, or NaN)
  - patient_ids (str)
  - logits_<model_key> ((500, 8) float32 array for each of the 6 models)

Prints non-metric confirmation only (no discrimination or calibration metrics).
Also provides pure comparison helpers used by tests/ and notebooks/kaggle_spotcheck_chexpert.ipynb.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


ARCHITECTURES: Tuple[str, ...] = ("densenet121", "efficientnet_b0")
SEEDS: Tuple[int, ...] = (42, 1337, 2024)
MODEL_KEYS: Tuple[str, ...] = tuple(f"{arch}_{seed}" for arch in ARCHITECTURES for seed in SEEDS)
SHARED_CLASSES: Tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
    "Pneumonia",
    "Pneumothorax",
    "No Finding",
)
DEFAULT_N_SAMPLES: int = 500
DEFAULT_SEED: int = 2026
MAX_ABS_DIFF_TOL: float = 0.05
MIN_PEARSON_R: float = 0.9999


def _as_str_array(arr: Any) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype.kind == "S":
        return raw.astype(str)
    return np.array([str(x) for x in raw], dtype=str)


def _scalar_str(arr: Any) -> str:
    if isinstance(arr, np.ndarray):
        arr = arr.item() if arr.ndim == 0 else arr.flat[0]
    if isinstance(arr, bytes):
        return arr.decode("utf-8", "replace").strip()
    return str(arr).strip()


def normalize_chexpert_path(path_value: str) -> str:
    """Normalizes CheXpert relative Path strings across local/Kaggle mounts."""
    norm = str(path_value).strip().replace("\\", "/")
    marker = "CheXpert-v1.0-small/"
    if marker in norm and not norm.startswith(marker):
        return norm[norm.index(marker):]
    return norm.lstrip("./")


def labels_equal_nan_aware(a: float, b: float) -> bool:
    """Checks exact equality between raw CheXpert label values (treating NaN == NaN)."""
    fa = float(a)
    fb = float(b)
    if math.isnan(fa) and math.isnan(fb):
        return True
    if math.isnan(fa) or math.isnan(fb):
        return False
    return fa == fb


def parse_raw_label_str(val: Optional[str]) -> float:
    """Parses a raw CheXpert CSV Pneumonia field ('', '0.0', '1.0', '-1.0') into float/NaN."""
    if val is None:
        return float("nan")
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    return float(s)


def build_spotcheck_reference(
    preds_dir: Path,
    out_npz: Path,
    n_samples: int = DEFAULT_N_SAMPLES,
    seed: int = DEFAULT_SEED,
    allow_synthetic: bool = False,
) -> Dict[str, Any]:
    """Samples fixed rows from all 6 CheXpert prediction .npz files and writes spotcheck_reference.npz."""
    pdir = Path(preds_dir)
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ref_paths: Optional[np.ndarray] = None
    ref_raw: Optional[np.ndarray] = None
    ref_pids: Optional[np.ndarray] = None
    logits_by_model: Dict[str, np.ndarray] = {}
    n_total: Optional[int] = None

    for arch in ARCHITECTURES:
        for mseed in SEEDS:
            mkey = f"{arch}_{mseed}"
            fpath = pdir / f"predictions_chexpert_frontal_{arch}_{mseed}.npz"
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing CheXpert prediction file: {fpath}")

            with np.load(fpath, allow_pickle=False) as zf:
                if "data_source" in zf.files and not allow_synthetic:
                    ds = _scalar_str(zf["data_source"])
                    if ds != "real_inference":
                        raise ValueError(f"{fpath.name}: unexpected data_source={ds!r}")

                lkey = "y_logits" if "y_logits" in zf.files else "logits"
                logits = np.asarray(zf[lkey], dtype=np.float32)
                if logits.ndim != 2 or logits.shape[1] != 8:
                    raise ValueError(f"{fpath.name}: expected (N, 8) logits, got shape={logits.shape}")
                if not np.isfinite(logits).all():
                    raise ValueError(f"{fpath.name}: non-finite values in logits")

                raw_key = "raw_pneumonia" if "raw_pneumonia" in zf.files else "raw_pneumonia_label"
                raw_pneu = np.asarray(zf[raw_key], dtype=np.float64)
                meta_paths = _as_str_array(zf["metadata_path"])
                pids = _as_str_array(zf["patient_ids"])

                n_rows = logits.shape[0]
                if not (len(raw_pneu) == n_rows and len(meta_paths) == n_rows and len(pids) == n_rows):
                    raise ValueError(f"{fpath.name}: mismatched array lengths across logits/metadata/labels")

                if n_total is None:
                    n_total = n_rows
                    ref_paths = meta_paths
                    ref_raw = raw_pneu
                    ref_pids = pids
                else:
                    if n_rows != n_total:
                        raise ValueError(f"{fpath.name}: row count {n_rows} != {n_total}")
                    if not np.array_equal(meta_paths, ref_paths):
                        raise ValueError(f"{fpath.name}: metadata_path ordering mismatch")
                    if not np.array_equal(pids, ref_pids):
                        raise ValueError(f"{fpath.name}: patient_ids ordering mismatch")
                    if not np.array_equal(raw_pneu, ref_raw, equal_nan=True):
                        raise ValueError(f"{fpath.name}: raw_pneumonia label mismatch")

                logits_by_model[mkey] = logits

    assert n_total is not None and ref_paths is not None and ref_raw is not None and ref_pids is not None
    if n_samples <= 0 or n_samples > n_total:
        raise ValueError(f"Requested n_samples={n_samples} invalid for n_total={n_total}")

    rng = np.random.default_rng(seed)
    sampled_idx = np.sort(rng.choice(n_total, size=n_samples, replace=False)).astype(np.int64)

    payload: Dict[str, Any] = {
        "seed": np.int64(seed),
        "n_total_rows": np.int64(n_total),
        "n_samples": np.int64(n_samples),
        "row_indices": sampled_idx,
        "metadata_path": ref_paths[sampled_idx],
        "raw_pneumonia": ref_raw[sampled_idx],
        "patient_ids": ref_pids[sampled_idx],
        "model_keys": np.array(MODEL_KEYS, dtype=str),
    }
    for mkey in MODEL_KEYS:
        payload[f"logits_{mkey}"] = logits_by_model[mkey][sampled_idx].astype(np.float32)

    np.savez_compressed(out_path, **payload)
    return {
        "out_path": str(out_path),
        "n_total_rows": int(n_total),
        "n_samples": int(n_samples),
        "seed": int(seed),
        "n_models": len(MODEL_KEYS),
    }


def load_spotcheck_reference(npz_path: Path) -> Dict[str, Any]:
    """Loads spotcheck_reference.npz with allow_pickle=False."""
    with np.load(npz_path, allow_pickle=False) as zf:
        model_keys = [_scalar_str(k) for k in zf["model_keys"]] if "model_keys" in zf.files else list(MODEL_KEYS)
        out: Dict[str, Any] = {
            "seed": int(np.asarray(zf["seed"]).item()) if "seed" in zf.files else DEFAULT_SEED,
            "n_samples": int(np.asarray(zf["n_samples"]).item()),
            "row_indices": np.asarray(zf["row_indices"], dtype=np.int64),
            "metadata_path": _as_str_array(zf["metadata_path"]),
            "raw_pneumonia": np.asarray(zf["raw_pneumonia"], dtype=np.float64),
            "patient_ids": _as_str_array(zf["patient_ids"]),
            "model_keys": model_keys,
            "logits": {},
        }
        for mkey in model_keys:
            out["logits"][mkey] = np.asarray(zf[f"logits_{mkey}"], dtype=np.float32)
    return out


def compare_spotcheck_logits(
    ref_logits: np.ndarray,
    fresh_logits: np.ndarray,
    max_abs_tol: float = MAX_ABS_DIFF_TOL,
    min_r: float = MIN_PEARSON_R,
    metadata_paths: Optional[Sequence[str]] = None,
    row_indices: Optional[Sequence[int]] = None,
    max_exceed_list: int = 50,
) -> Dict[str, Any]:
    """Compares full (N, 8) logit matrices by max |diff|, flattened Pearson r, and lists exceeding rows."""
    ref = np.asarray(ref_logits, dtype=np.float64)
    fresh = np.asarray(fresh_logits, dtype=np.float64)
    if ref.shape != fresh.shape:
        raise ValueError(f"Logit shape mismatch: ref={ref.shape} vs fresh={fresh.shape}")
    if ref.size == 0 or not np.isfinite(ref).all() or not np.isfinite(fresh).all():
        return {
            "max_abs_diff": float("inf"),
            "pearson_r": float("nan"),
            "passed": False,
            "n_rows": int(ref.shape[0]),
            "n_cols": int(ref.shape[1]) if ref.ndim == 2 else 1,
            "n_exceeding_elements": int(ref.size),
            "n_exceeding_rows": int(ref.shape[0]),
            "exceeding_rows": [],
        }

    abs_diffs = np.abs(ref - fresh)
    max_abs_diff = float(np.max(abs_diffs))
    exceed_mask = (abs_diffs > max_abs_tol) | (~np.isfinite(abs_diffs))
    exceed_rows_mask = np.any(exceed_mask, axis=1) if abs_diffs.ndim == 2 else exceed_mask

    exceeding_records: List[Dict[str, Any]] = []
    if np.any(exceed_mask):
        coords = np.argwhere(exceed_mask)
        # Sort descending by abs_diff so largest discrepancies appear first
        diffs_at_coords = [float(abs_diffs[tuple(c)]) for c in coords]
        order = np.argsort(diffs_at_coords)[::-1]
        for idx in order[:max_exceed_list]:
            c_tuple = coords[idx]
            r_pos = int(c_tuple[0])
            c_pos = int(c_tuple[1]) if len(c_tuple) > 1 else 0
            cls_name = SHARED_CLASSES[c_pos] if 0 <= c_pos < len(SHARED_CLASSES) else f"col_{c_pos}"
            exceeding_records.append({
                "sampled_pos": r_pos,
                "row_index": int(row_indices[r_pos]) if row_indices is not None else r_pos,
                "metadata_path": str(metadata_paths[r_pos]) if metadata_paths is not None else "",
                "col_idx": c_pos,
                "class_name": cls_name,
                "ref_logit": float(ref[tuple(c_tuple)]),
                "fresh_logit": float(fresh[tuple(c_tuple)]),
                "abs_diff": float(abs_diffs[tuple(c_tuple)]),
            })

    a = ref.ravel()
    b = fresh.ravel()
    da = a - np.mean(a)
    db = b - np.mean(b)
    denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
    if denom <= 0.0:
        pearson_r = float("nan")
    else:
        pearson_r = float(np.clip(np.dot(da, db) / denom, -1.0, 1.0))

    passed = bool(
        np.isfinite(max_abs_diff)
        and np.isfinite(pearson_r)
        and max_abs_diff <= max_abs_tol
        and pearson_r >= min_r
    )
    return {
        "max_abs_diff": max_abs_diff,
        "pearson_r": pearson_r,
        "passed": passed,
        "n_rows": int(ref.shape[0]),
        "n_cols": int(ref.shape[1]) if ref.ndim == 2 else 1,
        "n_exceeding_elements": int(np.sum(exceed_mask)),
        "n_exceeding_rows": int(np.sum(exceed_rows_mask)),
        "exceeding_rows": exceeding_records,
    }


def verify_raw_label_join(
    metadata_paths: Sequence[str],
    ref_raw_pneumonia: Sequence[float],
    csv_path_to_raw: Dict[str, float],
) -> Dict[str, Any]:
    """Joins sampled paths with train.csv lookup dict and verifies exact raw Pneumonia labels."""
    n = len(metadata_paths)
    if len(ref_raw_pneumonia) != n:
        raise ValueError(f"Length mismatch: paths={n} vs labels={len(ref_raw_pneumonia)}")

    missing_paths: List[str] = []
    mismatches: List[Tuple[str, float, float]] = []
    matched = 0

    # Index normalized fallback map once
    norm_map = {normalize_chexpert_path(k): v for k, v in csv_path_to_raw.items()}

    for p_str, ref_lbl in zip(metadata_paths, ref_raw_pneumonia):
        key = str(p_str).strip()
        if key in csv_path_to_raw:
            csv_lbl = csv_path_to_raw[key]
        else:
            nkey = normalize_chexpert_path(key)
            if nkey not in norm_map:
                missing_paths.append(key)
                continue
            csv_lbl = norm_map[nkey]

        if labels_equal_nan_aware(float(ref_lbl), float(csv_lbl)):
            matched += 1
        else:
            mismatches.append((key, float(ref_lbl), float(csv_lbl)))

    passed = (len(missing_paths) == 0 and len(mismatches) == 0 and matched == n)
    return {
        "passed": passed,
        "n_checked": n,
        "n_matched": matched,
        "n_missing": len(missing_paths),
        "n_mismatched": len(mismatches),
        "sample_missing": missing_paths[:5],
        "sample_mismatches": mismatches[:5],
    }


def load_train_csv_pneumonia_map(train_csv_path: Path) -> Dict[str, float]:
    """Reads train.csv Path -> raw Pneumonia float (supporting empty string -> NaN)."""
    out: Dict[str, float] = {}
    with open(train_csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "Path" not in reader.fieldnames or "Pneumonia" not in reader.fieldnames:
            raise ValueError(f"{train_csv_path}: missing required columns 'Path' and 'Pneumonia'")
        for row in reader:
            out[row["Path"].strip()] = parse_raw_label_str(row["Pneumonia"])
    return out


def verify_spotcheck_bundle(
    ref_data: Dict[str, Any],
    fresh_logits_by_model: Dict[str, np.ndarray],
    train_csv_path: Path,
    max_abs_tol: float = MAX_ABS_DIFF_TOL,
    min_r: float = MIN_PEARSON_R,
    n_eval_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs complete spot-check validation: train.csv label join + per-model logit agreement."""
    paths = ref_data["metadata_path"]
    raw_lbls = ref_data["raw_pneumonia"]
    row_idxs = ref_data.get("row_indices")
    if n_eval_rows is not None:
        paths = paths[:n_eval_rows]
        raw_lbls = raw_lbls[:n_eval_rows]
        if row_idxs is not None:
            row_idxs = row_idxs[:n_eval_rows]

    csv_map = load_train_csv_pneumonia_map(train_csv_path)
    label_report = verify_raw_label_join(paths, raw_lbls, csv_map)

    per_model: Dict[str, Dict[str, Any]] = {}
    all_models_pass = True
    for mkey in ref_data["model_keys"]:
        if mkey not in fresh_logits_by_model:
            per_model[mkey] = {
                "max_abs_diff": float("inf"),
                "pearson_r": float("nan"),
                "passed": False,
                "error": f"Missing fresh logits for {mkey}",
                "n_exceeding_elements": 0,
                "n_exceeding_rows": 0,
                "exceeding_rows": [],
            }
            all_models_pass = False
            continue
        ref_mat = ref_data["logits"][mkey]
        if n_eval_rows is not None:
            ref_mat = ref_mat[:n_eval_rows]
        comp = compare_spotcheck_logits(
            ref_mat,
            fresh_logits_by_model[mkey],
            max_abs_tol=max_abs_tol,
            min_r=min_r,
            metadata_paths=paths,
            row_indices=row_idxs,
        )
        per_model[mkey] = comp
        if not comp["passed"]:
            all_models_pass = False

    verdict = "PASS" if (label_report["passed"] and all_models_pass) else "FAIL"
    return {
        "verdict": verdict,
        "label_join": label_report,
        "per_model": per_model,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sample 500 fixed CheXpert rows into outputs/spotcheck_reference.npz (prints no metrics)."
    )
    parser.add_argument("--preds-dir", required=True, help="Directory holding CheXpert prediction .npz files.")
    parser.add_argument("--out", default="outputs/spotcheck_reference.npz", help="Output .npz path.")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES, help="Rows to sample (default: 500).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: 2026).")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic .npz inputs.")
    args = parser.parse_args(argv)

    info = build_spotcheck_reference(
        Path(args.preds_dir),
        Path(args.out),
        n_samples=args.n_samples,
        seed=args.seed,
        allow_synthetic=args.allow_synthetic,
    )
    print(
        f"Saved spotcheck reference bundle: path={info['out_path']} "
        f"rows={info['n_samples']}/{info['n_total_rows']} seed={info['seed']} models={info['n_models']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
