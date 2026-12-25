"""3-tier model comparison: RR+EDR baseline, ResNet1D, and context CNN-BiLSTM."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import wfdb.processing as wp
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

try:
    from .metrics import tune_threshold, within_record_auc
except ImportError:
    from metrics import tune_threshold, within_record_auc


def build_context_windows(windows: np.ndarray, half_context: int = 2) -> np.ndarray:
    """Build (N, 2*half_context+1, L) context windows within a single recording.

    Zero-pads at recording boundaries so minutes never leak across recordings.
    Memory note: for 5-minute context (span=5, L=6000) in float32, each minute
    uses ~120 KB (~60 MB per 500-minute recording; ~2 GB across 35 recordings).
    """
    arr = np.asarray(windows, dtype=np.float32)
    n, length = arr.shape
    span = 2 * half_context + 1
    out = np.zeros((n, span, length), dtype=np.float32)
    for i in range(n):
        for offset in range(-half_context, half_context + 1):
            src = i + offset
            if 0 <= src < n:
                out[i, offset + half_context] = arr[src]
    return out


def build_feature_context(feats: np.ndarray, half_context: int = 0) -> np.ndarray:
    """Concatenate neighboring-minute feature vectors within one recording."""
    arr = np.asarray(feats, dtype=np.float32)
    if half_context <= 0:
        return arr
    n, dim = arr.shape
    span = 2 * half_context + 1
    out = np.zeros((n, span * dim), dtype=np.float32)
    for i in range(n):
        for offset in range(-half_context, half_context + 1):
            src = i + offset
            if 0 <= src < n:
                c = offset + half_context
                out[i, c * dim : (c + 1) * dim] = arr[src]
    return out


def _band_power(sig: np.ndarray, fs: float, low: float, high: float) -> float:
    """Compute Welch PSD band power with nperseg up to 256 to resolve 0.01-0.04 Hz."""
    if len(sig) < 8 or float(np.std(sig)) < 1e-8:
        return 0.0
    nperseg = min(len(sig), 256)
    nfft = max(512, nperseg)
    freqs, psd = welch(sig, fs=fs, nperseg=nperseg, nfft=nfft)
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def extract_rr_edr_features(
    window: np.ndarray, sample_rate: int = 100
) -> np.ndarray:
    """Extract RR-interval + ECG-Derived Respiration (EDR) + CVHR summary features."""
    w = np.asarray(window, dtype=np.float64)
    std = float(np.std(w))
    q25, q75 = np.percentile(w, [25, 75])
    iqr = float(q75 - q25)
    rms = float(np.sqrt(np.mean(w**2)))
    zcr = float(np.mean(np.diff(np.signbit(w))))

    try:
        peaks = wp.xqrs_detect(signal=w, fs=sample_rate, verbose=False)
    except Exception:
        peaks = np.asarray([], dtype=int)

    n_peaks = float(len(peaks))
    if len(peaks) >= 3:
        rr = np.diff(peaks) / float(sample_rate)
        rr_mean = float(np.mean(rr))
        rr_std = float(np.std(rr))
        rr_diff = np.diff(rr)
        rmssd = float(np.sqrt(np.mean(rr_diff**2))) if len(rr_diff) > 0 else 0.0
        pnn50 = float(np.mean(np.abs(rr_diff) > 0.05)) if len(rr_diff) > 0 else 0.0
        rr_min, rr_max = float(np.min(rr)), float(np.max(rr))
        rq25, rq75 = np.percentile(rr, [25, 75])
        rr_iqr = float(rq75 - rq25)
        bpm = 60.0 / rr_mean if rr_mean > 0 else 0.0

        # EDR proxy: R-peak amplitude modulation resampled onto a uniform 4 Hz grid.
        r_amps = w[peaks]
        edr_mean = float(np.mean(r_amps))
        edr_std = float(np.std(r_amps))
        edr_range = float(np.max(r_amps) - np.min(r_amps))
        eq25, eq75 = np.percentile(r_amps, [25, 75])
        edr_iqr = float(eq75 - eq25)

        t_grid = np.linspace(0.0, len(w) / float(sample_rate), 240)
        t_peaks = peaks / float(sample_rate)
        edr_uniform = np.interp(t_grid, t_peaks, r_amps)
        edr_resp_pwr = _band_power(edr_uniform, fs=4.0, low=0.1, high=0.5)

        t_rr = (peaks[1:] + peaks[:-1]) / (2.0 * float(sample_rate))
        rr_uniform = np.interp(t_grid, t_rr, rr)
        cvhr_pwr = _band_power(rr_uniform, fs=4.0, low=0.01, high=0.04)
        lf_pwr = _band_power(rr_uniform, fs=4.0, low=0.04, high=0.15)
        hf_pwr = _band_power(rr_uniform, fs=4.0, low=0.15, high=0.4)
        lf_hf = float(lf_pwr / (hf_pwr + 1e-8))
    elif len(peaks) == 2:
        rr = np.diff(peaks) / float(sample_rate)
        rr_mean = float(np.mean(rr))
        rr_min = rr_max = rr_mean
        rr_std = rmssd = pnn50 = rr_iqr = 0.0
        bpm = 60.0 / rr_mean if rr_mean > 0 else 0.0
        r_amps = w[peaks]
        edr_mean = float(np.mean(r_amps))
        edr_std = float(np.std(r_amps))
        edr_range = float(np.max(r_amps) - np.min(r_amps))
        edr_iqr = edr_range
        edr_resp_pwr = cvhr_pwr = lf_pwr = hf_pwr = lf_hf = 0.0
    else:
        rr_mean = rr_std = rmssd = pnn50 = rr_min = rr_max = rr_iqr = bpm = 0.0
        edr_mean = edr_std = edr_range = edr_iqr = 0.0
        edr_resp_pwr = cvhr_pwr = lf_pwr = hf_pwr = lf_hf = 0.0

    return np.asarray(
        [
            std,
            iqr,
            rms,
            zcr,
            n_peaks,
            bpm,
            rr_mean,
            rr_std,
            rmssd,
            pnn50,
            rr_min,
            rr_max,
            rr_iqr,
            edr_mean,
            edr_std,
            edr_range,
            edr_iqr,
            edr_resp_pwr,
            cvhr_pwr,
            lf_pwr,
            hf_pwr,
            lf_hf,
        ],
        dtype=np.float32,
    )


def _extract_records(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    record_ids: list[str],
    sample_rate: int = 100,
    only_quality_ok: bool = False,
    context_minutes: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if context_minutes < 1 or context_minutes % 2 == 0:
        raise ValueError(f"context_minutes must be an odd integer >= 1, got {context_minutes}")
    half_context = context_minutes // 2
    xs, ys, rids, qs = [], [], [], []
    for rid in record_ids:
        windows, labels, quality = patients[rid]
        base_feats = np.stack([extract_rr_edr_features(w, sample_rate) for w in windows])
        feats = build_feature_context(base_feats, half_context=half_context)
        mask = (
            np.asarray(quality, dtype=bool)
            if only_quality_ok
            else np.ones(len(windows), dtype=bool)
        )
        if not np.any(mask):
            continue
        xs.append(feats[mask])
        ys.append(np.asarray(labels[mask], dtype=int))
        rids.append(np.full(int(mask.sum()), str(rid), dtype=object))
        qs.append(np.asarray(quality[mask], dtype=bool))
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(rids),
        np.concatenate(qs),
    )


def fit_predict_rr_baseline(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
    seed: int = 42,
    context_minutes: int = 1,
    min_apnea_minutes: int = 30,
    record_to_subject: dict[str, str] | None = None,
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> dict[str, Any]:
    """Properly scaled & regularized RR+EDR+CVHR LogisticRegression on val AUC."""
    x_tr, y_tr, _, _ = _extract_records(
        patients, train_ids, only_quality_ok=True, context_minutes=context_minutes
    )
    x_va, y_va, rid_va, q_va = _extract_records(
        patients, val_ids, only_quality_ok=False, context_minutes=context_minutes
    )
    x_te, y_te, rid_te, q_te = _extract_records(
        patients, test_ids, only_quality_ok=False, context_minutes=context_minutes
    )

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)
    x_te_s = scaler.transform(x_te)

    best_c = c_grid[0]
    best_auc = -1.0
    best_clf: LogisticRegression | None = None
    best_va_p = np.zeros(len(y_va), dtype=float)

    for c_val in c_grid:
        clf = LogisticRegression(
            C=c_val, class_weight="balanced", max_iter=2000, random_state=seed
        )
        clf.fit(x_tr_s, y_tr)
        va_p = clf.predict_proba(x_va_s)[:, 1]
        auc = within_record_auc(
            y_va,
            va_p,
            rid_va,
            quality_ok=q_va,
            min_apnea_minutes=min_apnea_minutes,
            record_to_subject=record_to_subject,
        )["within_record_auc"]
        score = float(auc) if auc is not None else -1.0
        if score > best_auc or best_clf is None:
            best_auc = score
            best_c = c_val
            best_clf = clf
            best_va_p = va_p

    assert best_clf is not None
    thr = tune_threshold(y_va[q_va], best_va_p[q_va], metric="f1")
    te_p = best_clf.predict_proba(x_te_s)[:, 1]
    return {
        "y_true": y_te,
        "y_prob": te_p,
        "record_ids": rid_te,
        "quality_ok": q_te,
        "val_within_record_auc": best_auc if best_auc >= 0 else None,
        "threshold": thr,
        "best_c": best_c,
        "context_minutes": context_minutes,
        "coef": best_clf.coef_.tolist(),
        "intercept": best_clf.intercept_.tolist(),
    }


class _ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.15):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_ch, out_ch, kernel_size=7, stride=stride, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=7, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.skip: nn.Module = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class ResNet1D(nn.Module):
    """Residual 1D-CNN operating directly on raw 1-minute ECG waveforms (B, 6000)."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.block1 = _ResBlock1D(32, 64, stride=2)
        self.block2 = _ResBlock1D(64, 128, stride=2)
        self.block3 = _ResBlock1D(128, 128, stride=2)
        # Exposed for 1D Grad-CAM hook targeting.
        self.target_layer = self.block3.conv2
        self.head = nn.Sequential(
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        avg_pool = h.mean(dim=-1)
        max_pool = h.amax(dim=-1)
        return self.head(torch.cat([avg_pool, max_pool], dim=1)).squeeze(-1)


class CNNBiLSTM(nn.Module):
    """1D-CNN feature extractor + BiLSTM over odd-length context windows (B, T, 6000)."""

    def __init__(self, embed_dim: int = 128, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(4),
            nn.Conv1d(64, embed_dim, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"CNNBiLSTM expects 3D context tensor (B, T, L), got shape {tuple(x.shape)}"
            )
        bsz, steps, length = x.shape
        enc = self.encoder(x.reshape(bsz * steps, 1, length)).reshape(bsz, steps, -1)
        seq_out, _ = self.lstm(enc)
        center = seq_out[:, steps // 2, :]
        return self.classifier(self.drop(self.norm(center))).squeeze(-1)


DL_MODELS = ("rr_baseline", "resnet1d", "cnn_bilstm")
