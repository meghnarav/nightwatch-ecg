"""Score one uploaded ECG with M1. Shared by the Docker worker and the browser demo.

Needs only NumPy and SciPy, because the public demo runs this file inside the
visitor's browser (Pyodide), where PyTorch is not available.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from scipy.special import erf

try:
    from .extract_rr_edr_v4 import extract_signals
    from .preprocess import SAMPLE_RATE, WINDOW_SAMPLES, preprocess_signal
except ImportError:
    from extract_rr_edr_v4 import extract_signals
    from preprocess import SAMPLE_RATE, WINDOW_SAMPLES, preprocess_signal

ALLOWED_EXTENSIONS = {".npy", ".csv"}

# Two independent beat detectors disagree when beats are missed or invented. This
# limit was chosen on the study's 35 recordings: it catches all 6 with poor beat
# detection, and also 5 of the 29 others.
MIN_DETECTOR_AGREEMENT = 0.95
MIN_USABLE_MINUTES = 0.80
MIN_RECORDING_MINUTES = 60
MIN_MINUTE_BEAT_COVERAGE = 0.5


class M1Numpy:
    """The four averaged M1 networks and Platt scaling, without PyTorch."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.w = {k: np.asarray(v) for k, v in weights.items()}
        self.n_members = 1 + max(int(k.split(".")[1]) for k in self.w if k.startswith("members."))

    @classmethod
    def load(cls, path: str | Path) -> M1Numpy:
        with np.load(path, allow_pickle=False) as f:
            return cls(dict(f))

    def _block(self, x: np.ndarray, name: str) -> np.ndarray:
        dw, pw = self.w[f"{name}.dw.weight"][:, 0], self.w[f"{name}.pw.weight"][:, :, 0]
        k = dw.shape[1]
        x = np.pad(x, ((0, 0), (0, 0), (k // 2, k // 2)))
        n_out = (x.shape[2] - k) // 2 + 1  # stride 2
        h = sum(dw[:, i, None] * x[:, :, i : i + 2 * n_out - 1 : 2] for i in range(k))
        h = pw @ h
        g = h.reshape(len(h), 4, -1)  # GroupNorm with 4 groups
        g = (g - g.mean(axis=2, keepdims=True)) / np.sqrt(g.var(axis=2, keepdims=True) + 1e-5)
        h = g.reshape(h.shape) * self.w[f"{name}.norm.weight"][:, None] + self.w[f"{name}.norm.bias"][:, None]
        return h * 0.5 * (1.0 + erf(h / np.sqrt(np.float32(2))))  # GELU

    def _logits(self, x: np.ndarray, member: int) -> np.ndarray:
        for b in ("b1", "b2", "b3"):
            x = self._block(x, f"members.{member}.{b}")
        pooled = np.concatenate([x.mean(axis=2), x.max(axis=2)], axis=1)
        return pooled @ self.w[f"members.{member}.head.weight"][0] + self.w[f"members.{member}.head.bias"][0]

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(windows), 128):
            x = windows[i : i + 128].astype(np.float32)
            out.append(np.mean([self._logits(x, m) for m in range(self.n_members)], axis=0))
        slope, intercept = self.w["platt"].tolist()
        return 1.0 / (1.0 + np.exp(-(slope * np.concatenate(out).astype(np.float64) + intercept)))


def parse_ecg(filename: str, raw: bytes, sample_rate: float) -> np.ndarray:
    """Read an uploaded .npy or .csv strictly; raises ValueError saying what is wrong."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if len(raw) == 0:
        raise ValueError("Uploaded file is empty")
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Unsupported sample_rate {sample_rate} Hz; expected {SAMPLE_RATE} Hz")
    try:
        if ext == ".npy":
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        else:
            arr = np.loadtxt(io.StringIO(raw.decode("utf-8")), delimiter=",")
        arr = np.asarray(arr, dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Could not safely parse ECG upload: this is not a plain {ext} file of numbers") from exc
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"ECG upload must be 1D (got shape {list(arr.shape)})")
    if len(arr) < WINDOW_SAMPLES:
        raise ValueError(f"Need at least {WINDOW_SAMPLES} samples (1 minute at 100 Hz)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("ECG array contains NaN or infinite values")
    return arr


def minute_windows(arr: np.ndarray, n_min: int, context_minutes: int = 2, fs: float = 2.0) -> np.ndarray:
    """One (3, T) window per minute, centered on it, with edge values repeated."""
    step, half = int(60 * fs), int(context_minutes * 60 * fs)
    padded = np.pad(arr, ((0, 0), (half, half)), mode="edge")
    windows = np.zeros((n_min, 3, step + 2 * half), dtype=np.float32)
    for m in range(n_min):
        windows[m] = padded[:, m * step : (m + 1) * step + 2 * half]
    return windows


def score_recording(model, ecg: np.ndarray, fs: float) -> dict:
    """Per-minute apnea probabilities, which minutes had usable beats, and warnings."""
    signals, qc, _ = extract_signals(ecg, fs)
    n_min = min(int(len(ecg) // (60 * fs)), signals.shape[1] // 120)
    beat_coverage = signals[2, : n_min * 120].reshape(n_min, 120).mean(axis=1)
    beats_ok = beat_coverage >= MIN_MINUTE_BEAT_COVERAGE
    return {
        "probs": model.predict_proba(minute_windows(signals, n_min)),
        "beats_ok": beats_ok,
        "signal_quality": assess_recording(qc["detector_agreement"], float(beats_ok.mean()), n_min),
    }


def assess_recording(agreement: float, usable_fraction: float, n_minutes: int) -> dict:
    """Plain-language reasons not to trust the result for a whole recording."""
    warnings = []
    if agreement < MIN_DETECTOR_AGREEMENT:
        warnings.append(
            f"Two heartbeat detectors agree on only {agreement:.0%} of beats, so heartbeats may be missed or invented."
        )
    if usable_fraction < MIN_USABLE_MINUTES:
        warnings.append(f"Heartbeats could be followed in only {usable_fraction:.0%} of minutes.")
    if n_minutes < MIN_RECORDING_MINUTES:
        warnings.append(
            f"The recording is only {n_minutes} min long. The model compares each minute with the whole night, "
            "so short recordings are unreliable."
        )
    return {
        "reliable": not warnings,
        "warnings": warnings,
        "detector_agreement": round(agreement, 4),
        "minutes_with_beats_pct": round(100 * usable_fraction, 2),
    }


def apnea_rate_summary(probabilities, quality_ok=None, threshold=0.5):
    """Report flagged apnea minutes per scorable hour (never fabricates AHI tiers)."""
    probs = np.asarray(probabilities, dtype=float)
    mask = (
        np.ones(len(probs), dtype=bool)
        if quality_ok is None
        else np.asarray(quality_ok, dtype=bool)
    )
    if len(probs) != len(mask):
        raise ValueError("probabilities and quality_ok must have the same length")

    total_minutes = len(probs)
    scorable_minutes = int(mask.sum())
    unscorable_minutes = total_minutes - scorable_minutes
    flagged_minutes = int(np.sum((probs >= threshold) & mask))
    scorable_hours = scorable_minutes / 60.0
    apnea_min_per_hr = (
        round(float(flagged_minutes / scorable_hours), 2)
        if scorable_hours > 0
        else None
    )
    coverage_pct = round(
        (scorable_minutes / total_minutes * 100.0) if total_minutes > 0 else 0.0, 2
    )
    return {
        "apnea_minutes_per_hour": apnea_min_per_hr,
        "flagged_minutes": flagged_minutes,
        "scorable_minutes": scorable_minutes,
        "unscorable_minutes": unscorable_minutes,
        "total_minutes": total_minutes,
        "coverage_pct": coverage_pct,
    }


def build_result(probs, quality_ok, reasons, signal_quality, sample_rate, threshold: float, model_version: str) -> dict:
    """The result the dashboard shows."""
    return {
        "model_version": model_version,
        "sample_rate": sample_rate,
        "locked_threshold": threshold,
        **apnea_rate_summary(probs, quality_ok=quality_ok, threshold=threshold),
        "signal_quality": signal_quality,
        "minutes": [
            {
                "minute_index": i,
                "apnea_prob": round(float(probs[i]), 4),
                "quality_ok": bool(quality_ok[i]),
                "quality_reason": reasons[i],
                "flagged": bool(quality_ok[i] and probs[i] >= threshold),
            }
            for i in range(len(probs))
        ],
        "disclaimer": "Not for clinical use. Research prototype only.",
    }


def screen_with_m1(model, ecg: np.ndarray, sample_rate: int, threshold: float, model_version: str) -> dict:
    """Full M1 result: noise checks on the raw ECG, then heartbeat timing and scores."""
    prep = preprocess_signal(ecg, labels=None, sample_rate=sample_rate)
    scored = score_recording(model, ecg, sample_rate)
    beats_ok = scored["beats_ok"]
    reasons = [
        "no_usable_heartbeats" if ok and not beats else reason
        for ok, beats, reason in zip(prep["quality_ok"], beats_ok, prep["quality_reasons"], strict=True)
    ]
    return build_result(
        scored["probs"], prep["quality_ok"] & beats_ok, reasons, scored["signal_quality"], sample_rate, threshold, model_version
    )


def screen_in_browser(folder: str, filename: str, raw: bytes, sample_rate: float) -> str:
    """Browser entry point: JSON holding either "result" or a readable "error"."""
    try:
        if filename.endswith(".npz"):  # a bundled example, stored as differences in ADC units
            with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                ecg = (np.cumsum(f["delta"], dtype=np.int64) / float(f["gain"])).astype(np.float32)
        else:
            ecg = parse_ecg(filename, raw, sample_rate)
        meta = json.loads((Path(folder) / "best_model_meta.json").read_text())
        model = M1Numpy.load(Path(folder) / "best_model.npz")
        return json.dumps({"result": screen_with_m1(model, ecg, SAMPLE_RATE, meta["locked_threshold"], "m1-1d-v1")})
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
