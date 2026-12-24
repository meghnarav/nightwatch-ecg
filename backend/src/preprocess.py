"""Load, filter, quality-check, and subject-split PhysioNet Apnea-ECG recordings."""

import argparse
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import GroupKFold

SAMPLE_RATE = 100
WINDOW_SAMPLES = 60 * SAMPLE_RATE  # 6,000 samples per 1-minute window

# Placeholder record-to-subject mapping for PhysioNet Apnea-ECG v1.0.0.
# PhysioNet Apnea-ECG contains 70 recordings (35 labeled training records:
# a01-a20, b01-b05, c01-c10) from ~32 distinct subjects; a small number of
# records may be repeat nights of the same subject.
# IMPORTANT: Verify and update this mapping against the official PhysioNet
# Apnea-ECG metadata/subject documentation before publishing benchmark numbers.
RECORD_TO_SUBJECT: dict[str, str] = {
    **{f"a{i:02d}": f"subj_a{i:02d}" for i in range(1, 21)},
    **{f"b{i:02d}": f"subj_b{i:02d}" for i in range(1, 6)},
    **{f"c{i:02d}": f"subj_c{i:02d}" for i in range(1, 11)},
}


def get_subject_id(record_id: str, subject_map: dict[str, str] | None = None) -> str:
    """Resolve a recording ID to its subject ID using RECORD_TO_SUBJECT."""
    mapping = RECORD_TO_SUBJECT if subject_map is None else subject_map
    return mapping.get(record_id, record_id)


def load_record(record_id, data_dir="data/raw"):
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


def bandpass_filter(signal, sample_rate=SAMPLE_RATE, low_hz=0.5, high_hz=45.0, order=4):
    """Apply a zero-phase 0.5-45 Hz Butterworth bandpass filter."""
    sos = butter(
        order, (low_hz, high_hz), btype="bandpass", fs=sample_rate, output="sos"
    )
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float64))


def assess_signal_quality(
    window,
    min_std=0.1,
    flatline_diff_tol=1e-4,
    max_flatline_ratio=0.5,
    max_abs_z=12.0,
    max_spike_ratio=0.02,
):
    """Flag flatlined, non-finite, low-variance, or spike-corrupted 1-minute windows.

    Returns (quality_ok, reason) where reason is "ok" or a short diagnostic label.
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

    abs_vals = np.abs(arr)
    if float(abs_vals.max()) > max_abs_z:
        return False, "extreme_spike"

    spike_ratio = float(np.mean(abs_vals > 6.0))
    if spike_ratio > max_spike_ratio:
        return False, "excessive_spikes"

    return True, "ok"


def segment_record(signal, labels):
    """Filter, z-score normalize, slice 1-minute windows, and check quality."""
    filtered = bandpass_filter(signal)
    mean, std = float(filtered.mean()), float(filtered.std())
    normalized = (filtered - mean) / max(std, np.finfo(float).eps)
    count = min(len(normalized) // WINDOW_SAMPLES, len(labels))
    if count == 0:
        raise ValueError("record does not contain a complete labeled minute")

    windows = (
        normalized[: count * WINDOW_SAMPLES]
        .reshape(count, WINDOW_SAMPLES)
        .astype(np.float32)
    )
    trimmed_labels = np.asarray(labels[:count], dtype=np.int64)
    quality_flags = np.asarray(
        [assess_signal_quality(w)[0] for w in windows], dtype=bool
    )
    return windows, trimmed_labels, quality_flags


def clear_processed_dir(output_dir="data/processed"):
    """Remove stale processed .npy arrays before writing fresh outputs."""
    out = Path(output_dir)
    if not out.exists():
        return
    for pattern in ("*_X.npy", "*_y.npy", "*_q.npy"):
        for stale_file in out.glob(pattern):
            stale_file.unlink()


def save_processed_record(
    record_id, windows, labels, quality_ok, output_dir="data/processed"
):
    """Save windows, labels, and signal-quality flags under the public record ID."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    np.save(output_path / f"{record_id}_X.npy", windows)
    np.save(output_path / f"{record_id}_y.npy", labels)
    np.save(output_path / f"{record_id}_q.npy", np.asarray(quality_ok, dtype=bool))
    return record_id


def split_patient_ids(
    record_ids,
    train=0.7,
    val=0.15,
    test=0.15,
    seed=42,
    subject_map: dict[str, str] | None = None,
):
    """Split record IDs by subject via GroupKFold so subjects never cross splits."""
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

    # Permute subject IDs deterministically before GroupKFold so seed controls folds.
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


def discover_records(data_dir="data/raw"):
    """Find PhysioNet record IDs in data_dir with matching .apn annotation files."""
    data_path = Path(data_dir)
    return sorted(
        p.stem for p in data_path.glob("*.apn") if p.with_suffix(".hea").exists()
    )


def preprocess_record(record_id, data_dir="data/raw", output_dir="data/processed"):
    signal, labels = load_record(record_id, data_dir)
    windows, trimmed_labels, quality_ok = segment_record(signal, labels)
    saved_id = save_processed_record(
        record_id, windows, trimmed_labels, quality_ok, output_dir
    )
    unscorable = int((~quality_ok).sum())
    return saved_id, len(windows), unscorable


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
        saved_id, total, unscorable = preprocess_record(
            record_id, args.data_dir, args.output_dir
        )
        print(f"Processed {saved_id} windows={total} unscorable={unscorable}")


if __name__ == "__main__":
    main()
