"""LogisticRegression baseline on per-window statistical and HRV-proxy features."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import wfdb.processing as wp
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from .evaluate import (
        disaggregated_report,
        summarize_across_folds,
        tune_threshold,
    )
    from .preprocess import SAMPLE_RATE
    from .splits import load_folds
    from .train_central import load_patients
except ImportError:
    from evaluate import (
        disaggregated_report,
        summarize_across_folds,
        tune_threshold,
    )
    from preprocess import SAMPLE_RATE
    from splits import load_folds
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

    try:
        peaks = wp.xqrs_detect(signal=w, fs=sample_rate, verbose=False)
    except Exception:
        peaks = np.asarray([], dtype=int)
    peak_count = float(len(peaks))
    if len(peaks) >= 3:
        rr_sec = np.diff(peaks) / float(sample_rate)
        rr_mean = float(np.mean(rr_sec))
        sdnn = float(np.std(rr_sec))
        rr_diff = np.diff(rr_sec)
        rmssd = float(np.sqrt(np.mean(rr_diff**2))) if len(rr_diff) > 0 else 0.0
        pnn50 = float(np.mean(np.abs(rr_diff) > 0.05)) if len(rr_diff) > 0 else 0.0
        bpm = 60.0 / rr_mean if rr_mean > 0 else 0.0
    elif len(peaks) == 2:
        rr_sec = np.diff(peaks) / float(sample_rate)
        rr_mean = float(np.mean(rr_sec))
        sdnn = 0.0
        rmssd = 0.0
        pnn50 = 0.0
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


def _predict_recordings(clf, scaler, patients, record_ids):
    outputs = {}
    for rid in record_ids:
        windows, labels, quality = patients[rid]
        feats = scaler.transform(
            np.stack([extract_window_features(w) for w in windows])
        )
        outputs[str(rid)] = (labels, clf.predict_proba(feats)[:, 1], quality)
    return outputs


def run_hrv_group_kfold(patients, clinic_splits, subject_map):
    """Run LogisticRegression baseline on canonical clinic splits (no fallback)."""
    if not clinic_splits:
        raise ValueError("clinic_splits loaded from canonical folds.json is required")
    if subject_map is None:
        raise ValueError("canonical subject_map from results/subject_map.json required")
    fold_filtered, fold_all, folds = [], [], []
    for fold_idx, (clinic_name, parts) in enumerate(
        sorted(clinic_splits.items()), start=1
    ):
        train_ids, test_ids = parts["train"], parts["test"]
        x_train, y_train = _extract_split(patients, train_ids, only_quality_ok=True)
        scaler = StandardScaler()
        clf = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42 + fold_idx
        )
        clf.fit(scaler.fit_transform(x_train), y_train)
        rec_out = _predict_recordings(clf, scaler, patients, test_ids)
        disagg = disaggregated_report(rec_out, subject_map=subject_map, threshold=0.5)
        fold_filtered.append(disagg["overall"]["quality_filtered"])
        fold_all.append(disagg["overall"]["all_minutes"])
        folds.append(
            {
                "fold": fold_idx,
                "clinic": clinic_name,
                "train_records": [str(r) for r in train_ids],
                "test_records": [str(r) for r in test_ids],
                "coverage_pct": disagg["overall"]["coverage_pct"],
                "quality_filtered": disagg["overall"]["quality_filtered"],
                "all_minutes": disagg["overall"]["all_minutes"],
            }
        )

    return {
        "folds": folds,
        "summary_quality_filtered": summarize_across_folds(fold_filtered),
        "summary_all_minutes": summarize_across_folds(fold_all),
    }


def train_hrv_baseline(
    data_dir,
    folds_path,
    output_dir="runs/baseline_hrv",
    seed=42,
    regime="balanced",
):
    patients = load_patients(data_dir)
    clinic_splits, splits, subject_map = load_folds(folds_path, regime=regime)

    x_train, y_train = _extract_split(patients, splits["train"])
    x_val, y_val = _extract_split(patients, splits["val"])

    scaler = StandardScaler()
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(scaler.fit_transform(x_train), y_train)

    val_probs = clf.predict_proba(scaler.transform(x_val))[:, 1]
    op = tune_threshold(y_val, val_probs)
    rec_outputs = _predict_recordings(clf, scaler, patients, splits["test"])
    disagg = disaggregated_report(
        rec_outputs, subject_map=subject_map, threshold=op["threshold"]
    )
    cv_results = run_hrv_group_kfold(
        patients, clinic_splits=clinic_splits, subject_map=subject_map
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "logistic_regression_hrv",
        "data_dir": str(data_dir),
        "folds_path": str(folds_path),
        "regime": regime,
        "seed": seed,
        "splits": {k: [r for r in v] for k, v in splits.items()},
    }
    metrics_payload = {
        "seed": seed,
        "validation_operating_point": op,
        "coverage_pct": disagg["overall"]["coverage_pct"],
        "disaggregated": disagg,
        "group_kfold": cv_results,
    }
    (out / "config.json").write_text(json.dumps(_json_safe(config), indent=2))
    (out / "metrics.json").write_text(json.dumps(_json_safe(metrics_payload), indent=2))
    print(
        f"hrv_test coverage={disagg['overall']['coverage_pct']:.1f}% "
        f"filtered={disagg['overall']['quality_filtered']} "
        f"all={disagg['overall']['all_minutes']}"
    )
    return metrics_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="runs/baseline_hrv")
    parser.add_argument("--folds-path", required=True)
    parser.add_argument("--regime", choices=("balanced", "skewed"), default="balanced")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_hrv_baseline(
        args.data_dir,
        args.folds_path,
        args.output_dir,
        args.seed,
        args.regime,
    )


if __name__ == "__main__":
    main()
