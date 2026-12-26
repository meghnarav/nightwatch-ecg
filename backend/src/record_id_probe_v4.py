"""Preregistered v4 control: how easily does each representation reveal the recording?

Fits the same linear probe (multinomial logistic regression on log power spectra)
to predict record ID from 5-minute windows of raw ECG or of the 2 Hz RR/EDR input.
Power spectra ignore phase, so neither representation needs aligned heartbeats.
Within each recording the first half trains and the second half tests, with a
5-minute gap so that no test window overlaps a training window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WINDOW_MIN = 5
N_BINS = 64


def log_spectrum(x: np.ndarray, fs: float) -> np.ndarray:
    """Mean log PSD in N_BINS equal-width bands for (windows, samples)."""
    _, psd = welch(x, fs=fs, nperseg=min(x.shape[1], 256), axis=1)
    bands = np.array_split(np.log(psd[:, 1:] + 1e-10), N_BINS, axis=1)
    return np.stack([b.mean(axis=1) for b in bands], axis=1)


def windows(x: np.ndarray, per_min: int) -> np.ndarray:
    """Overlapping 5-minute windows with a 1-minute step."""
    n = len(x) // per_min - WINDOW_MIN + 1
    return np.stack([x[i * per_min : (i + WINDOW_MIN) * per_min] for i in range(n)])


def split_halves(n: int) -> tuple[slice, slice]:
    half = n // 2
    return slice(0, half - WINDOW_MIN), slice(half, n)


def probe(features: dict[str, np.ndarray]) -> float:
    """Record-balanced accuracy on the held-out second halves."""
    x_tr, y_tr = [], []
    for r, f in features.items():
        x_tr.append(f[split_halves(len(f))[0]])
        y_tr += [r] * len(x_tr[-1])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    clf.fit(np.concatenate(x_tr), y_tr)
    return float(np.mean([np.mean(clf.predict(f[split_halves(len(f))[1]]) == r) for r, f in features.items()]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--rr-edr-dir", type=Path, default=Path("data/rr_edr_v4"))
    ap.add_argument("--output", type=Path, default=Path("results/dl_cv_v4/record_id_probe.json"))
    args = ap.parse_args()

    raw, rr = {}, {}
    for path in sorted(args.processed_dir.glob("*_X.npy")):
        rec = path.name[:3]
        raw[rec] = log_spectrum(windows(np.load(path).reshape(-1), 6000), 100.0)
        arr = np.load(args.rr_edr_dir / f"{rec}.npy")
        rr[rec] = np.concatenate([log_spectrum(windows(ch, 120), 2.0) for ch in arr[:2]], axis=1)
    result = {
        "n_records": len(raw),
        "chance_accuracy": round(1 / len(raw), 4),
        "raw_ecg_accuracy": round(probe(raw), 4),
        "rr_edr_accuracy": round(probe(rr), 4),
        "method": "multinomial logistic regression on 5-min log power spectra; first half trains, second half tests",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
