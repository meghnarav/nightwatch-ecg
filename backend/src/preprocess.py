"""Shared preprocessing, signal quality gating, and subject-grouped splitting."""

import argparse
import re
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import GroupKFold

SAMPLE_RATE = 100
WINDOW_SAMPLES = 60 * SAMPLE_RATE  # 6,000 samples per 1-minute window

# Record-to-subject mapping for PhysioNet Apnea-ECG v1.0.0 (35 labeled training
# records: a01-a20, b01-b05, c01-c10 from ~32 distinct subjects).
# NOTE: Verify against official PhysioNet Apnea-ECG metadata (age, sex, height,
# weight) before publishing benchmark numbers. Group any ambiguous records under
# a shared subject ID so the same person cannot appear in multiple splits.
RECORD_TO_SUBJECT: dict[str, str] = {
    **{f"a{i:02d}": f"subj_a{i:02d}" for i in range(1, 21)},
    **{f"b{i:02d}": f"subj_b{i:02d}" for i in range(1, 6)},
    **{f"c{i:02d}": f"subj_c{i:02d}" for i in range(1, 11)},
}


def get_subject_id(record_id: str, subject_map: dict[str, str] | None = None) -> str:
    """Resolve a recording ID to its subject ID using RECORD_TO_SUBJECT."""
    mapping = RECORD_TO_SUBJECT if subject_map is None else subject_map
    return mapping.get(record_id, record_id)


def record_group(record_id: str) -> str:
    """Return the published PhysioNet Apnea-ECG record group ('a', 'b', or 'c')."""
    if record_id and record_id[0] in ("a", "b", "c") and len(record_id) >= 3:
        return f"group_{record_id[0]}"
    return "group_other"


def load_record(record_id: str, data_dir: str | Path = "data/raw"):
    """Return one ECG channel and minute labels (1=apnea, 0=normal)."""
    record_path = Path(data_dir) / record_id
    record = wfdb.rdrecord(str(record_path))
    if record.fs != SAMPLE_RATE:
        raise ValueError(
            f"{record_id} is sampled at {record.fs} Hz, expected {SAMPLE_RATE} Hz"
        )
    signal = np.asarray(record.p_signal[:, 0], dtype=np.float64)
    annotations = wfdb.rdann(str(record_path), "apn")
    labels = np.asarray(
        [symbol == "A" for symbol in annotations.symbol], dtype=np.int64
    )
    return signal, labels


def bandpass_filter(
    signal: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    low_hz: float = 0.5,
    high_hz: float = 45.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase 0.5-45 Hz Butterworth bandpass filter."""
    sos = butter(
        order, (low_hz, high_hz), btype="bandpass", fs=sample_rate, output="sos"
    )
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float64))


def assess_signal_quality(
    window: np.ndarray,
    ref_median: float | None = None,
    ref_mad_scale: float | None = None,
    min_std: float = 0.01,
    flatline_diff_tol: float = 1e-5,
    max_flatline_ratio: float = 0.5,
    max_abs_z: float = 15.0,
    max_spike_ratio: float = 0.05,
) -> tuple[bool, str]:
    """Run quality checks on an un-normalized filtered 1-minute window.

    Uses robust center/scale (median & median-of-window-stds) so sharp normal
    QRS R-peaks pass while extreme artifacts and flatlines are rejected BEFORE
    computing per-recording z-score mean/std.
    """
    arr = np.asarray(window, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return False, "non_finite"

    std = float(arr.std())
    if std < min_std:
        return False, "low_variance"

    flat_ratio = float(np.mean(np.abs(np.diff(arr)) < flatline_diff_tol))
    if flat_ratio > max_flatline_ratio:
        return False, "flatline"

    center = float(np.median(arr)) if ref_median is None else float(ref_median)
    if ref_mad_scale is None:
        scale = max(std, np.finfo(float).eps)
    else:
        scale = max(float(ref_mad_scale), np.finfo(float).eps)

    robust_z = np.abs((arr - center) / scale)
    if float(robust_z.max()) > max_abs_z:
        return False, "extreme_spike"

    spike_ratio = float(np.mean(robust_z > 6.0))
    if spike_ratio > max_spike_ratio:
        return False, "excessive_spikes"

    return True, "ok"


def preprocess_signal(
    signal: np.ndarray,
    labels: np.ndarray | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> dict:
    """Single shared preprocessing entrypoint for BOTH training and API/worker.

    Order (critical to prevent artifact distortion):
      1. 0.5-45 Hz Butterworth bandpass filter (un-normalized)
      2. Segment into 6,000-sample (1-min at 100 Hz) windows
      3. Run Signal Quality Gate on un-normalized filtered windows using robust MAD
      4. Fit per-recording z-score mean/std ONLY on accepted (quality_ok=True) windows
      5. Z-score normalize all windows using that accepted-only mean/std
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected sample_rate={SAMPLE_RATE} Hz, got {sample_rate} Hz")

    raw = np.asarray(signal, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"expected 1D ECG signal, got shape {raw.shape}")

    filtered = bandpass_filter(raw, sample_rate=sample_rate)
    count = len(filtered) // WINDOW_SAMPLES
    if labels is not None:
        count = min(count, len(labels))
    if count == 0:
        raise ValueError("recording does not contain a complete 1-minute window")

    raw_windows = filtered[: count * WINDOW_SAMPLES].reshape(count, WINDOW_SAMPLES)

    # Use median window std (immune to huge artifact spikes and flatlines, while
    # preserving natural QRS R-peak amplitude energy unlike baseline-heavy MAD).
    finite_mask = np.all(np.isfinite(raw_windows), axis=1)
    if np.any(finite_mask):
        finite_wins = raw_windows[finite_mask]
        rec_median = float(np.median(finite_wins))
        win_stds = finite_wins.std(axis=1)
        rec_ref_std = max(float(np.median(win_stds)), 1e-6)
    else:
        rec_median, rec_ref_std = 0.0, 1.0

    quality_results = [
        assess_signal_quality(w, ref_median=rec_median, ref_mad_scale=rec_ref_std)
        for w in raw_windows
    ]
    quality_ok = np.asarray([ok for ok, _ in quality_results], dtype=bool)
    quality_reasons = [reason for _, reason in quality_results]
    coverage = float(quality_ok.mean()) if count > 0 else 0.0

    # Fit z-score mean & std ONLY across accepted (quality_ok=True) windows.
    if np.any(quality_ok):
        accepted = raw_windows[quality_ok]
        z_mean = float(accepted.mean())
        z_std = max(float(accepted.std()), np.finfo(float).eps)
    else:
        z_mean = 0.0
        z_std = 1.0

    windows = ((raw_windows - z_mean) / z_std).astype(np.float32)
    trimmed_labels = (
        np.asarray(labels[:count], dtype=np.int64) if labels is not None else None
    )
    return {
        "windows": windows,
        "labels": trimmed_labels,
        "quality_ok": quality_ok,
        "quality_reasons": quality_reasons,
        "coverage": coverage,
        "coverage_pct": round(coverage * 100.0, 2),
        "norm_mean": z_mean,
        "norm_std": z_std,
    }


def segment_record(signal: np.ndarray, labels: np.ndarray):
    """Convenience wrapper returning (windows, labels, quality_ok)."""
    out = preprocess_signal(signal, labels=labels, sample_rate=SAMPLE_RATE)
    return out["windows"], out["labels"], out["quality_ok"]


def clear_processed_dir(output_dir: str | Path = "data/processed") -> None:
    """Remove stale processed .npy arrays before writing fresh outputs."""
    out = Path(output_dir)
    if not out.exists():
        return
    for pattern in ("*_X.npy", "*_y.npy", "*_q.npy"):
        for stale_file in out.glob(pattern):
            stale_file.unlink()


def save_processed_record(
    record_id: str,
    windows: np.ndarray,
    labels: np.ndarray,
    quality_ok: np.ndarray,
    output_dir: str | Path = "data/processed",
) -> str:
    """Save windows, labels, and signal-quality flags under the public record ID."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    np.save(output_path / f"{record_id}_X.npy", windows)
    np.save(output_path / f"{record_id}_y.npy", labels)
    np.save(output_path / f"{record_id}_q.npy", np.asarray(quality_ok, dtype=bool))
    return record_id


def split_patient_ids(
    record_ids,
    train: float = 0.7,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
    subject_map: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Split record IDs by subject via GroupKFold so no subject crosses splits."""
    fractions = np.asarray([train, val, test], dtype=float)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("train, val, and test fractions must be positive and sum to 1")

    records = np.unique(np.asarray(record_ids, dtype=str))
    subjects = np.asarray([get_subject_id(r, subject_map) for r in records], dtype=str)
    unique_subjects = np.unique(subjects)
    if len(unique_subjects) < 3:
        raise ValueError(
            "at least three distinct subjects are required for train/val/test splits"
        )

    rng = np.random.default_rng(seed)
    perm_subjects = rng.permutation(unique_subjects)
    rank = {subj: idx for idx, subj in enumerate(perm_subjects)}
    groups = np.asarray([rank[s] for s in subjects], dtype=int)

    n_splits = min(len(unique_subjects), max(3, round(1.0 / max(test, val))))
    splitter = GroupKFold(n_splits=n_splits)
    folds = [test_idx for _, test_idx in splitter.split(records, groups=groups)]

    n_test_folds = max(1, round(test * n_splits))
    n_val_folds = max(1, round(val * n_splits))
    while n_test_folds + n_val_folds >= n_splits:
        if n_val_folds >= n_test_folds and n_val_folds > 1:
            n_val_folds -= 1
        elif n_test_folds > 1:
            n_test_folds -= 1
        else:
            break

    test_idx = np.concatenate(folds[:n_test_folds])
    val_idx = np.concatenate(folds[n_test_folds : n_test_folds + n_val_folds])
    train_idx = np.concatenate(folds[n_test_folds + n_val_folds :])

    return {
        "train": np.sort(records[train_idx]),
        "val": np.sort(records[val_idx]),
        "test": np.sort(records[test_idx]),
    }


def split_clinics(
    record_ids,
    clinic_count: int = 3,
    seed: int = 42,
    subject_map: dict[str, str] | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Partition distinct subjects across clinics, each with own train/val/test.

    Guarantees:
      - Zero subject overlap across clinics.
      - Zero subject overlap across train, val, and test within each clinic.
      - Consequently, zero subject overlap across global train, val, and test.
    """
    records = sorted(np.unique(np.asarray(record_ids, dtype=str)).tolist())
    subject_to_records: dict[str, list[str]] = {}
    for rid in records:
        subj = get_subject_id(rid, subject_map)
        subject_to_records.setdefault(subj, []).append(rid)

    unique_subjects = sorted(subject_to_records.keys())
    if len(unique_subjects) < clinic_count * 3:
        raise ValueError(
            f"need at least {clinic_count * 3} distinct subjects for "
            f"{clinic_count} clinics with separate train/val/test splits"
        )

    rng = np.random.default_rng(seed)
    shuffled_subjects = list(rng.permutation(unique_subjects))
    clinic_subject_groups = np.array_split(shuffled_subjects, clinic_count)

    clinics: dict[str, dict[str, list[str]]] = {}
    for idx, subj_group in enumerate(clinic_subject_groups, start=1):
        clinic_records = [
            rid for subj in subj_group for rid in subject_to_records[str(subj)]
        ]
        local = split_patient_ids(
            clinic_records,
            train=0.6,
            val=0.2,
            test=0.2,
            seed=seed + idx,
            subject_map=subject_map,
        )
        clinics[f"clinic_{idx}"] = {
            split: [str(r) for r in recs] for split, recs in local.items()
        }
    return clinics


def discover_records(data_dir: str | Path = "data/raw") -> list[str]:
    """Find the 35 labeled single-lead ECG records (a01-a20, b01-b05, c01-c10).

    Explicitly skips extra/respiration records such as *r and *er.
    """
    data_path = Path(data_dir)
    pattern = re.compile(r"^[abc]\d{2}$")
    return sorted(
        p.stem
        for p in data_path.glob("*.apn")
        if pattern.fullmatch(p.stem) and p.with_suffix(".hea").exists()
    )


def preprocess_record(
    record_id: str,
    data_dir: str | Path = "data/raw",
    output_dir: str | Path = "data/processed",
):
    signal, labels = load_record(record_id, data_dir)
    out = preprocess_signal(signal, labels=labels, sample_rate=SAMPLE_RATE)
    saved_id = save_processed_record(
        record_id, out["windows"], out["labels"], out["quality_ok"], output_dir
    )
    unscorable = int((~out["quality_ok"]).sum())
    return saved_id, len(out["windows"]), unscorable, out["coverage_pct"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "record_ids", nargs="*", help="PhysioNet record IDs, e.g. a01 a02"
    )
    parser.add_argument(
        "--all", action="store_true", help="process all labeled records in --data-dir"
    )
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="do not clear existing .npy files in --output-dir before writing",
    )
    args = parser.parse_args()

    record_ids = discover_records(args.data_dir) if args.all else args.record_ids
    if not record_ids:
        parser.error("provide one or more record IDs or pass --all")

    if not args.keep_existing:
        clear_processed_dir(args.output_dir)

    for record_id in record_ids:
        saved_id, total, unscorable, cov = preprocess_record(
            record_id, args.data_dir, args.output_dir
        )
        print(
            f"Processed {saved_id} windows={total} "
            f"unscorable={unscorable} coverage={cov:.1f}%"
        )


if __name__ == "__main__":
    main()
