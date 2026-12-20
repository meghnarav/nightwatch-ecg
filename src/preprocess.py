"""Load and prepare minute-labeled PhysioNet Apnea-ECG recordings."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt


SAMPLE_RATE = 100
WINDOW_SAMPLES = 60 * SAMPLE_RATE


def load_record(record_id, data_dir="data/raw"):
    """Return one ECG channel and minute labels (1=apnea, 0=normal)."""
    record_path = Path(data_dir) / record_id
    record = wfdb.rdrecord(str(record_path))
    if record.fs != SAMPLE_RATE:
        raise ValueError(f"{record_id} is sampled at {record.fs} Hz, expected 100 Hz")
    signal = np.asarray(record.p_signal[:, 0], dtype=np.float64)
    annotations = wfdb.rdann(str(record_path), "apn")
    labels = np.asarray([symbol == "A" for symbol in annotations.symbol], dtype=np.int64)
    return signal, labels


def bandpass_filter(signal, sample_rate=SAMPLE_RATE):
    """Apply a zero-phase 0.5–45 Hz Butterworth bandpass."""
    sos = butter(4, (0.5, 45), btype="bandpass", fs=sample_rate, output="sos")
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float64))


def segment_record(signal, labels):
    """Filter, normalize per patient, and return complete labeled minutes."""
    filtered = bandpass_filter(signal)
    mean, std = filtered.mean(), filtered.std()
    normalized = (filtered - mean) / max(float(std), np.finfo(float).eps)
    count = min(len(normalized) // WINDOW_SAMPLES, len(labels))
    if count == 0:
        raise ValueError("record does not contain a complete labeled minute")
    windows = normalized[: count * WINDOW_SAMPLES].reshape(count, WINDOW_SAMPLES)
    return windows.astype(np.float32), np.asarray(labels[:count], dtype=np.int64)


def hash_patient_id(record_id, salt):
    """Return a salted SHA-256 identifier; callers must supply the secret salt."""
    if not salt:
        raise ValueError("a non-empty salt is required")
    return hashlib.sha256(f"{salt}:{record_id}".encode("utf-8")).hexdigest()


def save_processed_record(record_id, windows, labels, output_dir="data/processed", salt=None):
    """Save windows and labels under a hashed patient identifier."""
    patient_hash = hash_patient_id(record_id, salt)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"{patient_hash}_X.npy", windows)
    np.save(output_dir / f"{patient_hash}_y.npy", labels)
    return patient_hash


def split_patient_ids(patient_ids, train=0.7, val=0.15, test=0.15, seed=42):
    """Split unique patient IDs, never individual windows, into disjoint sets."""
    fractions = np.asarray([train, val, test], dtype=float)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("train, val, and test fractions must be positive and sum to 1")
    patients = np.unique(np.asarray(patient_ids, dtype=str))
    if len(patients) < 3:
        raise ValueError("at least three patients are required for train/val/test splits")
    shuffled = np.random.default_rng(seed).permutation(patients)
    counts = np.ones(3, dtype=int)
    remaining = len(shuffled) - 3
    proportional = fractions * remaining
    counts += np.floor(proportional).astype(int)
    for i in np.argsort(-(proportional - np.floor(proportional)))[: remaining - int(np.floor(proportional).sum())]:
        counts[i] += 1
    train_end, val_end = counts[0], counts[0] + counts[1]
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def preprocess_record(record_id, data_dir="data/raw", output_dir="data/processed", salt=None):
    signal, labels = load_record(record_id, data_dir)
    windows, labels = segment_record(signal, labels)
    return save_processed_record(record_id, windows, labels, output_dir, salt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record_ids", nargs="+", help="PhysioNet record IDs, e.g. a01")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--salt", required=True, help="secret salt used to hash patient IDs")
    args = parser.parse_args()
    for record_id in args.record_ids:
        print(f"Processed patient {preprocess_record(record_id, args.data_dir, args.output_dir, args.salt)}")


if __name__ == "__main__":
    main()
