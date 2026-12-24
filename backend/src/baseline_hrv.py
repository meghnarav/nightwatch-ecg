"""LogisticRegression baseline on per-window statistical and HRV-proxy features."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

try:
    from .evaluate import (
        compute_classification_report,
        disaggregated_report,
        per_recording_report,
        tune_threshold,
    )
    from .preprocess import SAMPLE_RATE, get_subject_id, split_patient_ids
    from .train_central import load_patients
except ImportError:
    from evaluate import (
        compute_classification_report,
        disaggregated_report,
        per_recording_report,
        tune_threshold,
    )
    from preprocess import SAMPLE_RATE, get_subject_id, split_patient_ids
    from train_central import load_patients


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def extract_window_features(window, sample_rate=SAMPLE_RATE):
    """Extract compact statistical and HRV-proxy features from one 1-minute ECG."""
    w = np.asarray(window, dtype=np.float64)
    diff = np.diff(w)
    mean = float(np.mean(w))
    std = float(np.std(w))
    q25, q75 = np.percentile(w, [25, 75])
    iqr = float(q75 - q25)
    rms = float(np.sqrt(np.mean(w**2)))
    zcr = float(np.mean(np.diff(np.signbit(w))))
    skew_val = float(skew(w)) if std > 1e-8 else 0.0
    kurt_val = float(kurtosis(w)) if std > 1e-8 else 0.0

    # Simple R-peak proxy using minimum refractory period of 300 ms (~200 BPM cap).
    prominence = max(0.5 * std, 0.25)
    peaks, _ = find_peaks(w, distance=int(0.3 * sample_rate), prominence=prominence)
    peak_count = float(len(peaks))
    if len(peaks) >= 2:
        rr_sec = np.diff(peaks) / float(sample_rate)
        rr_mean = float(np.mean(rr_sec))
        sdnn = float(np.std(rr_sec))
        rr_diff = np.diff(rr_sec)
        rmssd = float(np.sqrt(np.mean(rr_diff**2))) if len(rr_diff) > 0 else 0.0
        pnn50 = float(np.mean(np.abs(rr_diff) > 0.05)) if len(rr_diff) > 0 else 0.0
        bpm = 60.0 / rr_mean if rr_mean > 0 else 0.0
    else:
        rr_mean = sdnn = rmssd = pnn50 = bpm = 0.0

    return np.asarray(
        [
            mean,
            std,
            float(np.min(w)),
            float(np.max(w)),
            iqr,
            rms,
            float(np.std(diff)),
            zcr,
            skew_val,
            kurt_val,
            peak_count,
            bpm,
            rr_mean,
            sdnn,
            rmssd,
            pnn50,
        ],
        dtype=np.float32,
    )


def _extract_split(patients, record_ids, only_quality_ok=True):
    xs, ys = [], []
    for rid in record_ids:
        windows, labels, quality = patients[rid]
        mask = quality if only_quality_ok else np.ones(len(windows), dtype=bool)
        if not np.any(mask):
            continue
        xs.append(np.stack([extract_window_features(w) for w in windows[mask]]))
        ys.append(labels[mask])
    return np.concatenate(xs), np.concatenate(ys)


def _summarize_folds(fold_reports, keys=("accuracy", "f1", "roc_auc", "pr_auc")):
    summary: dict[str, dict[str, float | None]] = {}
    for key in keys:
        vals = [
            float(r[key])
            for r in fold_reports
            if r.get(key) is not None and not math.isnan(float(r[key]))
        ]
        if vals:
            summary[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }
        else:
            summary[key] = {"mean": None, "std": None}
    return summary


def run_hrv_group_kfold(patients, n_splits=3, seed=42, subject_map=None):
    """Run LogisticRegression baseline across subject-grouped GroupKFold splits."""
    record_ids = np.asarray(sorted(patients.keys()), dtype=str)
    subjects = np.asarray(
        [get_subject_id(r, subject_map) for r in record_ids], dtype=str
    )
    unique_subjects = np.unique(subjects)
    k = min(n_splits, len(unique_subjects))
    if k < 2:
        raise ValueError("at least 2 distinct subjects are required for GroupKFold")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_subjects)
    rank = {subj: idx for idx, subj in enumerate(perm)}
    groups = np.asarray([rank[s] for s in subjects], dtype=int)

    splitter = GroupKFold(n_splits=k)
    fold_reports = []
    for fold_idx, (train_idx, test_idx) in enumerate(
        splitter.split(record_ids, groups=groups), start=1
    ):
        train_ids = record_ids[train_idx]
        test_ids = record_ids[test_idx]
        x_train, y_train = _extract_split(patients, train_ids)
        x_test, y_test = _extract_split(patients, test_ids)

        scaler = StandardScaler()
        x_train_s = scaler.fit_transform(x_train)
        x_test_s = scaler.transform(x_test)

        clf = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed + fold_idx
        )
        clf.fit(x_train_s, y_train)
        probs = clf.predict_proba(x_test_s)[:, 1]
        report = compute_classification_report(y_test, probs, threshold=0.5)
        fold_reports.append(
            {
                "fold": fold_idx,
                "train_records": [str(r) for r in train_ids],
                "test_records": [str(r) for r in test_ids],
                **report,
            }
        )

    return {"folds": fold_reports, "summary": _summarize_folds(fold_reports)}


def train_hrv_baseline(data_dir, output_dir="runs/baseline_hrv", seed=42, n_splits=3):
    patients = load_patients(data_dir)
    splits = split_patient_ids(list(patients), seed=seed)

    x_train, y_train = _extract_split(patients, splits["train"])
    x_val, y_val = _extract_split(patients, splits["val"])
    x_test, y_test = _extract_split(patients, splits["test"])

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_val_s = scaler.transform(x_val)
    x_test_s = scaler.transform(x_test)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(x_train_s, y_train)

    val_probs = clf.predict_proba(x_val_s)[:, 1]
    op = tune_threshold(y_val, val_probs)
    test_probs = clf.predict_proba(x_test_s)[:, 1]
    test_report = compute_classification_report(y_test, test_probs, op["threshold"])

    rec_outputs = {}
    for rid in splits["test"]:
        windows, labels, quality = patients[rid]
        feats = scaler.transform(
            np.stack([extract_window_features(w) for w in windows])
        )
        rec_outputs[rid] = (labels, clf.predict_proba(feats)[:, 1], quality)
    per_rec = per_recording_report(rec_outputs, threshold=op["threshold"])
    disagg = disaggregated_report(rec_outputs, threshold=op["threshold"])
    cv_results = run_hrv_group_kfold(patients, n_splits=n_splits, seed=seed)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "logistic_regression_hrv",
        "data_dir": str(data_dir),
        "seed": seed,
        "n_splits": n_splits,
        "splits": {k: [str(r) for r in v] for k, v in splits.items()},
    }
    metrics_payload = {
        "validation_operating_point": op,
        "test": test_report,
        "per_recording": per_rec,
        "disaggregated": disagg,
        "group_kfold": cv_results,
    }
    (out / "config.json").write_text(json.dumps(_json_safe(config), indent=2))
    (out / "metrics.json").write_text(json.dumps(_json_safe(metrics_payload), indent=2))
    print(f"test={test_report}")
    print(f"group_kfold_summary={cv_results['summary']}")
    print(f"saved_run={out}")
    return metrics_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="runs/baseline_hrv")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_hrv_baseline(args.data_dir, args.output_dir, args.seed, args.n_splits)


if __name__ == "__main__":
    main()
