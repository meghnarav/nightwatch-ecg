"""Label-free whole-recording 2 Hz RR/EDR + quality-mask extractor for v4.

Reads raw PhysioNet Apnea-ECG records (data/raw/a01..c10), detects R-peaks
over the full recording, cross-checks against a second peak detector, rejects
artifacts (RR outside 0.3-2.0 s or >20% from local median), interpolates to
2 Hz, detrends very slow drift (<0.005 Hz), and writes per-record .npy tensors
plus a lightweight QC JSON summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.signal as sig


def _bandpass(x: np.ndarray, fs: float, low: float = 5.0, high: float = 15.0) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = sig.butter(3, [low / nyq, high / nyq], btype="band")
    return sig.filtfilt(b, a, x)


def _parabolic_refine(x: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    refined = peaks.astype(np.float64)
    n = len(x)
    for i, p in enumerate(peaks):
        if 0 < p < n - 1:
            y0, y1, y2 = x[p - 1], x[p], x[p + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                refined[i] = p + np.clip(delta, -0.5, 0.5)
    return refined


def _detect_rpeaks_primary(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Pan-Tompkins-style integrated energy detector."""
    bp = _bandpass(ecg, fs, 5.0, 15.0)
    diff = np.ediff1d(bp, to_begin=0.0)
    sq = diff ** 2
    win = max(1, int(0.15 * fs))
    mwi = np.convolve(sq, np.ones(win) / win, mode="same")
    thresh = np.median(mwi) + 0.25 * (np.percentile(mwi, 98) - np.median(mwi))
    min_dist = int(0.28 * fs)
    peaks, _ = sig.find_peaks(mwi, height=thresh, distance=min_dist)
    # Snap each peak to the local absolute max in the filtered ECG
    search = int(0.08 * fs)
    snapped = []
    for p in peaks:
        lo, hi = max(0, p - search), min(len(ecg), p + search + 1)
        snapped.append(lo + int(np.argmax(np.abs(bp[lo:hi]))))
    return np.unique(np.array(snapped, dtype=np.int64))


def _detect_rpeaks_secondary(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Simple prominence-based bandpass peak detector for cross-checking."""
    bp = _bandpass(ecg, fs, 5.0, 20.0)
    env = np.abs(bp)
    min_dist = int(0.28 * fs)
    prom = np.percentile(env, 95) * 0.35
    peaks, _ = sig.find_peaks(env, distance=min_dist, prominence=prom)
    return peaks.astype(np.int64)


def _agreement_rate(p1: np.ndarray, p2: np.ndarray, fs: float, tol_ms: float = 50.0) -> float:
    if len(p1) == 0 or len(p2) == 0:
        return 0.0
    tol = tol_ms * 1e-3 * fs
    idx = np.searchsorted(p2, p1)
    matched = 0
    for i, pos in enumerate(idx):
        best = np.inf
        if pos < len(p2):
            best = min(best, abs(p1[i] - p2[pos]))
        if pos > 0:
            best = min(best, abs(p1[i] - p2[pos - 1]))
        if best <= tol:
            matched += 1
    return float(matched / max(len(p1), len(p2)))


def _reference_match(peaks: np.ndarray, ref: np.ndarray, fs: float, tol_ms: float = 100.0) -> tuple[float, float]:
    """Return (sensitivity, precision) of detected peaks against reference beats."""

    def frac_near(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) == 0 or len(b) == 0:
            return 0.0
        j = np.searchsorted(b, a)
        left = np.abs(a - b[np.clip(j - 1, 0, len(b) - 1)])
        right = np.abs(a - b[np.clip(j, 0, len(b) - 1)])
        return float(np.mean(np.minimum(left, right) <= tol_ms * 1e-3 * fs))

    return frac_near(ref, peaks), frac_near(peaks, ref)


def _highpass_detrend(x: np.ndarray, fs: float, cutoff: float = 0.005) -> np.ndarray:
    """Remove very slow drift (<0.005 Hz) while preserving 0.01-0.04 Hz CVHR."""
    nyq = 0.5 * fs
    if cutoff >= nyq or len(x) < 100:
        return x - np.median(x)
    b, a = sig.butter(2, cutoff / nyq, btype="high")
    return sig.filtfilt(b, a, x)


def _robust_zscore(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad if mad > 1e-8 else (np.std(x) + 1e-8)
    return (x - med) / scale


def extract_signals(ecg: np.ndarray, fs: float, fs_out: float = 2.0) -> tuple[np.ndarray, dict, np.ndarray]:
    """RR, EDR and mask of one whole recording, its QC numbers, and the detected beats.

    Used by both the study and the demo app, so that they cannot drift apart.
    """
    ecg = np.asarray(ecg, dtype=np.float64)
    duration_s = len(ecg) / fs

    p1 = _detect_rpeaks_primary(ecg, fs)
    p2 = _detect_rpeaks_secondary(ecg, fs)
    agree = _agreement_rate(p1, p2, fs, tol_ms=50.0)

    t_grid = np.arange(0.0, duration_s, 1.0 / fs_out)
    qc = {
        "duration_min": round(duration_s / 60.0, 2),
        "n_peaks_primary": int(len(p1)),
        "n_peaks_secondary": int(len(p2)),
        "detector_agreement": round(agree, 4),
    }
    failed = {"valid_rr_fraction": 0.0, "n_samples_out": int(len(t_grid)), "status": "failed_insufficient_valid_rr"}
    if len(p1) < 2:
        return np.zeros((3, len(t_grid)), dtype=np.float32), qc | failed, p1

    p1_ref = _parabolic_refine(ecg, p1)
    t_peaks = p1_ref / fs
    rr = np.diff(t_peaks)
    t_rr = t_peaks[1:]
    edr = np.abs(ecg[p1[1:]])

    # Artifact rejection: RR outside [0.3, 2.0] s or >20% from local median
    in_bounds = (rr >= 0.3) & (rr <= 2.0)
    k = 11
    pad = k // 2
    rr_pad = np.pad(rr, pad, mode="edge")
    local_med = np.array([np.median(rr_pad[i : i + k]) for i in range(len(rr))])
    near_med = np.abs(rr - local_med) <= 0.20 * np.maximum(local_med, 1e-6)
    valid = in_bounds & near_med

    valid_frac = float(valid.mean()) if len(valid) else 0.0

    if valid.sum() < 4:
        arr = np.zeros((3, len(t_grid)), dtype=np.float32)
        return arr, qc | failed | {"valid_rr_fraction": round(valid_frac, 4)}, p1

    rr_interp = np.interp(t_grid, t_rr[valid], rr[valid])
    edr_interp = np.interp(t_grid, t_rr[valid], edr[valid])

    # Quality mask: 1.0 if nearest valid RR beat is within 2.5 s
    idx = np.searchsorted(t_rr[valid], t_grid)
    tv = t_rr[valid]
    dist = np.full(len(t_grid), np.inf)
    m_hi = idx < len(tv)
    dist[m_hi] = np.minimum(dist[m_hi], np.abs(t_grid[m_hi] - tv[idx[m_hi]]))
    m_lo = idx > 0
    dist[m_lo] = np.minimum(dist[m_lo], np.abs(t_grid[m_lo] - tv[idx[m_lo] - 1]))
    mask = (dist <= 2.5).astype(np.float32)

    rr_norm = _robust_zscore(_highpass_detrend(rr_interp, fs_out, 0.005)).astype(np.float32)
    edr_norm = _robust_zscore(_highpass_detrend(edr_interp, fs_out, 0.005)).astype(np.float32)

    out = np.stack([rr_norm, edr_norm, mask], axis=0)
    qc |= {
        "valid_rr_fraction": round(valid_frac, 4),
        "mask_good_fraction": round(float(mask.mean()), 4),
        "n_samples_out": int(len(t_grid)),
        "status": "ok",
    }
    return out, qc, p1


def process_record(rec_path: Path, fs_out: float = 2.0) -> tuple[np.ndarray, dict]:
    import wfdb  # here, because the browser demo imports this module without it

    rec = wfdb.rdrecord(str(rec_path))
    ecg = rec.p_signal[:, 0].astype(np.float64)
    fs = float(rec.fs)
    out, qc, p1 = extract_signals(ecg, fs, fs_out)
    qc = {"record": rec_path.name} | qc
    # valid_rr_fraction only grades beats that were found, so it cannot reveal missed
    # ones. PhysioNet's .qrs files are machine-made and unaudited, but independent.
    if qc["status"] == "ok" and rec_path.with_suffix(".qrs").is_file():
        ref = np.asarray(wfdb.rdann(str(rec_path), "qrs").sample)
        sens, prec = _reference_match(p1, ref[ref < len(ecg)], fs)
        qc["reference_beat_sensitivity"] = round(sens, 4)
        qc["reference_beat_precision"] = round(prec, 4)
        if min(sens, prec) < 0.9:
            qc["status"] = "poor_beat_detection"
    return out, qc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/rr_edr_v4"))
    parser.add_argument("--qc-out", type=Path, default=Path("results/dl_cv_v4/rr_edr_qc.json"))
    parser.add_argument("--fs-out", type=float, default=2.0)
    parser.add_argument("--qc-only", action="store_true", help="Rewrite the QC JSON without touching the .npy files")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.qc_out.parent.mkdir(parents=True, exist_ok=True)

    # Only labeled training records (a01-a20, b01-b05, c01-c10)
    hea_files = sorted(
        p for p in args.data_dir.glob("*.hea")
        if len(p.stem) == 3 and p.stem[0] in {"a", "b", "c"} and p.stem[1:].isdigit()
    )
    if not hea_files:
        raise FileNotFoundError(f"No labeled Apnea-ECG .hea files found in {args.data_dir}")

    qc_rows = []
    for hea in hea_files:
        arr, qc = process_record(hea.with_suffix(""), fs_out=args.fs_out)
        if not args.qc_only:
            np.save(args.output_dir / f"{hea.stem}.npy", arr)
        qc_rows.append(qc)
        print(f"{hea.stem}: agree={qc['detector_agreement']:.3f} valid_rr={qc['valid_rr_fraction']:.3f} shape={arr.shape}")

    summary = {
        "fs_out": args.fs_out,
        "n_records": len(qc_rows),
        "mean_detector_agreement": round(float(np.mean([r["detector_agreement"] for r in qc_rows])), 4),
        "mean_valid_rr_fraction": round(float(np.mean([r["valid_rr_fraction"] for r in qc_rows])), 4),
        "poor_beat_detection": [r["record"] for r in qc_rows if r["status"] == "poor_beat_detection"],
        "records": qc_rows,
    }
    args.qc_out.write_text(json.dumps(summary, indent=2))
    print(f"Saved QC JSON to {args.qc_out}")


if __name__ == "__main__":
    main()
