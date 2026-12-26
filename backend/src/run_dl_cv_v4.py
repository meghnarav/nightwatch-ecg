"""v4 Nested Cross-Fitting Benchmark: Small RR/EDR Sequence Models (M1, M2).

Implements the preregistered v4 protocol:
- Loads exact outer 6 subject-grouped folds from results/dl_cv_v3/folds.json.
- Inside each outer training split, runs 4 grouped inner folds.
- Models:
    M1: 3-block depthwise-separable 1D CNN (16->32->32), GroupNorm, GELU,
        dropout 0.3, avg+max pool, linear head (<=30k params).
    M2: M1 embedding concatenated with the standardized v3 features that M0
        uses: 22 per minute over a 5-minute context = 110 (<=40k params).
- Trains with cosine decay, recording-balanced weights, light augmentation
  (+/-10% time scaling, amplitude jitter, channel dropout), and averages
  weights over the last few epochs.
- Fits a 2-parameter Platt scaler on pooled inner OOF logits for calibrated
  recording-level apnea-minutes estimates (60 * mean(calibrated_prob)).
- Saves lightweight JSON metrics per fold/seed with resume support.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

try:
    from .models_dl import _stack_feature_context, extract_rr_edr_features
    from .preprocess import load_record, preprocess_signal
except ImportError:
    from models_dl import _stack_feature_context, extract_rr_edr_features
    from preprocess import load_record, preprocess_signal


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_apnea_labels(data_dir: Path, rec_name: str) -> np.ndarray:
    """Parse minute-level .apn labels via wfdb (1=apnea 'A', 0=normal 'N')."""
    import wfdb

    ann = wfdb.rdann(str(data_dir / rec_name), "apn")
    return np.array([1 if s == "A" else 0 for s in ann.symbol], dtype=np.int64)


def extract_v3_features(raw_dir: Path, rec: str) -> np.ndarray:
    """M0's features, rebuilt from raw ECG with the v3 code: (minutes, 110)."""
    signal, labels = load_record(rec, raw_dir)
    windows = preprocess_signal(signal, labels=labels)["windows"]
    feats = np.stack([extract_rr_edr_features(w) for w in windows])
    return _stack_feature_context(feats, context_minutes=5)


def minute_windows(arr: np.ndarray, n_min: int, context_minutes: int = 2, fs: float = 2.0) -> np.ndarray:
    """One (3, T) window per minute, centered on it, with edge values repeated."""
    step, half = int(60 * fs), int(context_minutes * 60 * fs)
    padded = np.pad(arr, ((0, 0), (half, half)), mode="edge")
    windows = np.zeros((n_min, 3, step + 2 * half), dtype=np.float32)
    for m in range(n_min):
        windows[m] = padded[:, m * step : (m + 1) * step + 2 * half]
    return windows


def build_dataset_index(
    rr_edr_dir: Path,
    raw_dir: Path,
    records: list[str],
    context_minutes: int = 2,
    fs: float = 2.0,
    with_features: bool = True,
) -> dict[str, dict]:
    """Load 2 Hz (3, T) arrays, minute labels and (for M2) v3 features into memory."""
    cache = {}
    v3_feats = {}
    if with_features:
        with ProcessPoolExecutor() as ex:
            v3_feats = dict(zip(records, ex.map(extract_v3_features, [raw_dir] * len(records), records)))
    step = int(60 * fs)

    for rec in records:
        npy_path = rr_edr_dir / f"{rec}.npy"
        if not npy_path.exists():
            raise FileNotFoundError(f"Missing {npy_path}. Run extract_rr_edr_v4 first.")
        arr = np.load(npy_path).astype(np.float32)
        labels = load_apnea_labels(raw_dir, rec)
        n_min = min(len(labels), arr.shape[1] // step)
        labels = labels[:n_min]

        windows = minute_windows(arr, n_min, context_minutes, fs)

        # M1 takes no features; an empty array keeps stacking uniform.
        feats = v3_feats.get(rec, np.zeros((n_min, 0), dtype=np.float32))
        if len(feats) != n_min:
            raise ValueError(f"{rec}: {len(feats)} v3 feature rows but {n_min} minutes")

        cache[rec] = {
            "windows": windows,
            "features": feats,
            "labels": labels,
        }
    return cache


class WindowDataset(Dataset):
    def __init__(
        self,
        windows: np.ndarray,
        features: np.ndarray | None,
        labels: np.ndarray,
        weights: np.ndarray,
        augment: bool = False,
    ) -> None:
        self.windows = windows
        self.features = features
        self.labels = labels.astype(np.float32)
        self.weights = weights.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def _apply_aug(self, w: np.ndarray) -> np.ndarray:
        w = w.copy()
        # Amplitude jitter on RR and EDR channels
        scale = np.random.uniform(0.9, 1.1, size=(2, 1)).astype(np.float32)
        noise = np.random.normal(0.0, 0.05, size=(2, w.shape[1])).astype(np.float32)
        w[:2] = w[:2] * scale + noise
        # Light +/-10% time-scaling via linear resampling
        if np.random.rand() < 0.5:
            T = w.shape[1]
            factor = np.random.uniform(0.9, 1.1)
            new_len = max(16, int(round(T * factor)))
            idx = np.linspace(0, T - 1, new_len)
            grid = np.linspace(0, new_len - 1, T)
            for c in range(3):
                tmp = np.interp(idx, np.arange(T), w[c])
                w[c] = np.interp(grid, np.arange(new_len), tmp)
        # Light channel dropout (RR or EDR only, keep mask)
        if np.random.rand() < 0.10:
            drop_c = np.random.randint(0, 2)
            w[drop_c] = 0.0
        return w

    def __getitem__(self, idx: int):
        w = self.windows[idx]
        if self.augment:
            w = self._apply_aug(w)
        if self.features is not None:
            return (
                torch.from_numpy(w),
                torch.from_numpy(self.features[idx]),
                torch.tensor(self.labels[idx]),
                torch.tensor(self.weights[idx]),
            )
        return (
            torch.from_numpy(w),
            torch.tensor(0.0),
            torch.tensor(self.labels[idx]),
            torch.tensor(self.weights[idx]),
        )


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(4, out_ch), num_channels=out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.pw(self.dw(x)))))


class SeqCNN(nn.Module):
    """M1: 3-block depthwise-separable CNN (<=30k params)."""

    def __init__(self, in_ch: int = 3, dropout: float = 0.3) -> None:
        super().__init__()
        self.b1 = DepthwiseSeparableBlock(in_ch, 16, kernel_size=9, stride=2, dropout=dropout)
        self.b2 = DepthwiseSeparableBlock(16, 32, kernel_size=7, stride=2, dropout=dropout)
        self.b3 = DepthwiseSeparableBlock(32, 32, kernel_size=5, stride=2, dropout=dropout)
        self.head = nn.Linear(64, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b3(self.b2(self.b1(x)))
        avg_p = h.mean(dim=-1)
        max_p = h.amax(dim=-1)
        return torch.cat([avg_p, max_p], dim=-1)

    def forward(self, x: torch.Tensor, feats: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encode(x)).squeeze(-1)


class HybridSeqCNN(nn.Module):
    """M2: M1 embedding concatenated with standardized v3 features (<=40k params)."""

    def __init__(self, feat_dim: int, in_ch: int = 3, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = SeqCNN(in_ch=in_ch, dropout=dropout)
        self.mlp = nn.Sequential(
            nn.Linear(64 + feat_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        emb = self.encoder.encode(x)
        return self.mlp(torch.cat([emb, feats], dim=-1)).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def stack_records(
    cache: dict[str, dict],
    records: list[str],
    group_map: dict[str, str],
    rng: np.random.Generator | None = None,
    permute_labels: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    ws, fs, ys, weights, rec_ids = [], [], [], [], []
    for r in records:
        d = cache[r]
        y = d["labels"].copy()
        # Global permutation is applied after stacking below
        n = len(y)
        ws.append(d["windows"])
        fs.append(d["features"])
        ys.append(y)
        # Equal weight per recording
        weights.append(np.full(n, 1.0 / max(1, n), dtype=np.float32))
        rec_ids.extend([r] * n)
    y_all = np.concatenate(ys, axis=0)
    if permute_labels and rng is not None:
        rng.shuffle(y_all)
    return (
        np.concatenate(ws, axis=0),
        np.concatenate(fs, axis=0),
        y_all,
        np.concatenate(weights, axis=0),
        rec_ids,
    )


def within_record_auc_mean(
    y_true: np.ndarray,
    scores: np.ndarray,
    rec_ids: list[str],
    group_map: dict[str, str],
    min_apnea_minutes: int = 30,
) -> float:
    by_rec: dict[str, tuple[list[int], list[float]]] = {}
    for y, s, r in zip(y_true, scores, rec_ids):
        if r not in by_rec:
            by_rec[r] = ([], [])
        by_rec[r][0].append(int(y))
        by_rec[r][1].append(float(s))

    by_group: dict[str, list[float]] = {}
    for r, (yr, sr) in by_rec.items():
        ya = np.array(yr)
        if ya.sum() < min_apnea_minutes or (len(ya) - ya.sum()) == 0:
            continue
        auc = float(roc_auc_score(ya, sr))
        g = group_map[r]
        by_group.setdefault(g, []).append(auc)

    if not by_group:
        return float("nan")
    return float(np.mean([np.mean(v) for v in by_group.values()]))


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    windows: np.ndarray,
    features: np.ndarray | None,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    out = []
    n = len(windows)
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(windows[i : i + batch_size]).to(device)
        fb = torch.from_numpy(features[i : i + batch_size]).to(device) if features is not None else None
        logits = model(xb, fb) if fb is not None else model(xb)
        out.append(logits.cpu().numpy())
    return np.concatenate(out, axis=0)


def train_one_model(
    model_name: str,
    X_tr: np.ndarray,
    F_tr: np.ndarray | None,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    F_va: np.ndarray | None,
    y_va: np.ndarray,
    rec_va: list[str],
    group_map: dict[str, str],
    device: torch.device,
    epochs: int,
    lr: float,
    wd: float,
    batch_size: int,
    seed: int,
    min_apnea_minutes: int,
) -> tuple[nn.Module, int, np.ndarray]:
    set_seed(seed)
    feat_dim = F_tr.shape[1] if F_tr is not None else 0
    if model_name == "m1":
        model = SeqCNN(in_ch=3, dropout=0.3).to(device)
    else:
        model = HybridSeqCNN(feat_dim=feat_dim, in_ch=3, dropout=0.3).to(device)

    pos = max(1.0, float(y_tr.sum()))
    neg = max(1.0, float(len(y_tr) - pos))
    pos_weight = torch.tensor([neg / pos], device=device)

    ds = WindowDataset(X_tr, F_tr, y_tr, w_tr, augment=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_auc = -1.0
    best_epoch = 1
    avg_state = None
    avg_count = 0
    last_k = max(1, min(3, epochs))

    for ep in range(1, epochs + 1):
        model.train()
        for xb, fb, yb, wb in loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            opt.zero_grad()
            logits = model(xb, fb.to(device)) if model_name == "m2" else model(xb)
            loss_vec = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight, reduction="none")
            loss = (loss_vec * wb).sum() / (wb.sum() + 1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        va_logits = predict_logits(model, X_va, F_va if model_name == "m2" else None, device)
        auc = within_record_auc_mean(y_va, va_logits, rec_va, group_map, min_apnea_minutes)
        if not math.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_epoch = ep

        if ep > epochs - last_k:
            if avg_state is None:
                avg_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    avg_state[k] += v.detach()
            avg_count += 1

    if avg_state is not None and avg_count > 0:
        for k in avg_state:
            avg_state[k] /= float(avg_count)
        model.load_state_dict(avg_state)

    final_va_logits = predict_logits(model, X_va, F_va if model_name == "m2" else None, device)
    return model, best_epoch, final_va_logits


def run_outer_fold(
    fold_idx: int,
    fold_info: dict,
    model_name: str,
    seed: int,
    cache: dict[str, dict],
    group_map: dict[str, str],
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    t0 = time.time()
    train_recs = sorted(set(fold_info["train_records"] + fold_info["val_records"]))
    test_recs = sorted(fold_info["test_records"])
    if args.train_fraction < 1.0:
        is_apnea = {r: cache[r]["labels"].sum() >= args.min_apnea_minutes for r in train_recs}
        train_recs = subset_groups(train_recs, group_map, is_apnea, args.train_fraction, seed + fold_idx)
    rng = np.random.default_rng(seed + fold_idx * 100)

    # 4 inner grouped folds over outer training groups
    groups = np.array([group_map[r] for r in train_recs])
    y_rec_strat = np.array([1 if cache[r]["labels"].sum() >= args.min_apnea_minutes else 0 for r in train_recs])
    sgkf = StratifiedGroupKFold(n_splits=4)

    X_te, F_te_raw, y_te, _, rec_te = stack_records(cache, test_recs, group_map)
    inner_oof_logits = []
    inner_oof_y = []
    inner_test_logits = []
    inner_best_epochs = []

    for inner_i, (tr_i, va_i) in enumerate(sgkf.split(train_recs, y_rec_strat, groups)):
        tr_r = [train_recs[i] for i in tr_i]
        va_r = [train_recs[i] for i in va_i]

        X_tr, F_tr_raw, y_tr, w_tr, _ = stack_records(
            cache, tr_r, group_map, rng=rng, permute_labels=args.label_permutation
        )
        X_va, F_va_raw, y_va, _, rec_va = stack_records(cache, va_r, group_map, rng=rng, permute_labels=args.label_permutation)

        scaler = StandardScaler()
        F_tr = scaler.fit_transform(F_tr_raw).astype(np.float32) if model_name == "m2" else None
        F_va = scaler.transform(F_va_raw).astype(np.float32) if model_name == "m2" else None
        F_te = scaler.transform(F_te_raw).astype(np.float32) if model_name == "m2" else None

        model, best_ep, va_logits = train_one_model(
            model_name=model_name,
            X_tr=X_tr,
            F_tr=F_tr,
            y_tr=y_tr,
            w_tr=w_tr,
            X_va=X_va,
            F_va=F_va,
            y_va=y_va,
            rec_va=rec_va,
            group_map=group_map,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            wd=args.weight_decay,
            batch_size=args.batch_size,
            seed=seed * 10 + inner_i,
            min_apnea_minutes=args.min_apnea_minutes,
        )
        inner_best_epochs.append(best_ep)
        inner_oof_logits.append(va_logits)
        inner_oof_y.append(y_va)
        inner_test_logits.append(predict_logits(model, X_te, F_te if model_name == "m2" else None, device))

    # 2-parameter Platt scaling on pooled inner OOF logits
    oof_l = np.concatenate(inner_oof_logits).reshape(-1, 1)
    oof_y = np.concatenate(inner_oof_y)
    platt = LogisticRegression(solver="lbfgs")
    platt.fit(oof_l, oof_y)

    # Average the 4 inner models on the untouched outer test fold
    test_logits = np.mean(np.stack(inner_test_logits, axis=0), axis=0)
    test_probs = platt.predict_proba(test_logits.reshape(-1, 1))[:, 1]

    within_auc = within_record_auc_mean(y_te, test_probs, rec_te, group_map, args.min_apnea_minutes)
    pooled_auc = float(roc_auc_score(y_te, test_probs)) if len(np.unique(y_te)) > 1 else float("nan")
    pooled_pr = float(average_precision_score(y_te, test_probs)) if len(np.unique(y_te)) > 1 else float("nan")

    # Recording-level apnea minutes per hour: 60 * mean(calibrated_prob)
    rec_preds = {}
    for r in test_recs:
        idx = [i for i, rr in enumerate(rec_te) if rr == r]
        true_rate = 60.0 * float(np.mean(y_te[idx]))
        pred_rate = 60.0 * float(np.mean(test_probs[idx]))
        rec_preds[r] = {"true_min_per_hr": round(true_rate, 4), "pred_min_per_hr": round(pred_rate, 4)}

    elapsed = time.time() - t0
    return {
        "fold": fold_idx,
        "model": model_name,
        "seed": seed,
        "label_permutation": args.label_permutation,
        "params": count_params(model),
        "inner_best_epochs": inner_best_epochs,
        "median_inner_best_epoch": int(np.median(inner_best_epochs)),
        "within_record_auc": round(within_auc, 6),
        "pooled_roc_auc": round(pooled_auc, 6),
        "pooled_pr_auc": round(pooled_pr, 6),
        "record_rates": rec_preds,
        "elapsed_sec": round(elapsed, 2),
        # Popped by main() into a *_preds.npz sidecar; the paired evaluation needs it.
        "predictions": {
            "y_true": y_te,
            "y_prob": test_probs,
            "logit": test_logits,
            "record_ids": np.array(rec_te, dtype=str),
        },
    }


CHANNELS = {"rr": 0, "edr": 1, "mask": 2}


def subset_groups(records: list[str], group_map: dict[str, str], is_apnea: dict[str, bool], fraction: float, seed: int) -> list[str]:
    """Learning-curve subset: a nested, class-stratified fraction of whole groups."""
    rng = np.random.default_rng(seed)
    keep: set[str] = set()
    for cls in (True, False):
        groups = sorted({group_map[r] for r in records if any(is_apnea[q] for q in records if group_map[q] == group_map[r]) == cls})
        order = rng.permutation(groups)
        keep |= set(order[: max(2, round(fraction * len(order)))])
    return [r for r in records if group_map[r] in keep]


RUN_CONFIG_KEYS = (
    "epochs",
    "lr",
    "weight_decay",
    "batch_size",
    "context_minutes",
    "min_apnea_minutes",
    "label_permutation",
)


def get_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def is_run_complete(json_path: Path, npz_path: Path, run_config: dict) -> bool:
    """A run counts as done only with predictions saved under the same config."""
    if not (json_path.is_file() and npz_path.is_file()):
        return False
    try:
        json.loads(json_path.read_text())
        with np.load(npz_path) as d:
            return json.loads(str(d["run_config"])) == run_config and all(len(d[k]) for k in ("y_true", "y_prob"))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False  # cut off mid-write: train it again


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rr-edr-dir", type=Path, default=Path("data/rr_edr_v4"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--folds-json", type=Path, default=Path("results/dl_cv_v3/folds.json"))
    parser.add_argument("--subject-map", type=Path, default=Path("results/subject_map.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/dl_cv_v4"))
    parser.add_argument("--model", choices=["m1", "m2"], default="m1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--fold-indices", type=int, nargs="+", default=None, help="Run only these outer folds (1-6)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--context-minutes", type=int, default=2)
    parser.add_argument("--min-apnea-minutes", type=int, default=30)
    parser.add_argument("--drop-channel", choices=sorted(CHANNELS), default=None, help="Ablation: zero one input channel")
    parser.add_argument("--train-fraction", type=float, default=1.0, help="Learning curve: fraction of training groups")
    parser.add_argument("--smoke-test", action="store_true", help="Run only fold 1, seed 42, 2 epochs")
    parser.add_argument("--label-permutation", action="store_true", help="Negative control: shuffle train labels")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Model: {args.model} | Smoke: {args.smoke_test} | Permute: {args.label_permutation}")

    folds_data = json.loads(args.folds_json.read_text())
    folds = folds_data["folds"] if isinstance(folds_data, dict) and "folds" in folds_data else folds_data
    subject_map_raw = json.loads(args.subject_map.read_text())
    group_map = subject_map_raw.get("record_to_subject", subject_map_raw.get("record_to_group", subject_map_raw))

    all_recs = sorted({r for f in folds for k in ("train_records", "val_records", "test_records") for r in f[k]})
    print(f"Loading 2 Hz RR/EDR cache for {len(all_recs)} records...")
    cache = build_dataset_index(
        args.rr_edr_dir, args.raw_dir, all_recs,
        context_minutes=args.context_minutes, with_features=args.model == "m2",
    )

    if args.drop_channel:
        for d in cache.values():
            d["windows"][:, CHANNELS[args.drop_channel]] = 0.0

    if args.smoke_test:
        folds_to_run = [(1, folds[0])]
        seeds_to_run = [args.seeds[0]]
        args.epochs = min(args.epochs, 2)
        if args.output_dir == Path("results/dl_cv_v4"):
            args.output_dir = Path("runs/smoke_v4")  # never overwrite real results
    else:
        folds_to_run = [
            (k, f) for k, f in enumerate(folds, start=1) if args.fold_indices is None or k in args.fold_indices
        ]
        seeds_to_run = args.seeds

    tag = f"{args.model}_perm" if args.label_permutation else args.model
    out_root = args.output_dir / tag
    out_root.mkdir(parents=True, exist_ok=True)

    run_config = {k: getattr(args, k) for k in RUN_CONFIG_KEYS}
    # Recorded only when used, so that default runs keep their original config.
    if args.drop_channel:
        run_config["drop_channel"] = args.drop_channel
    if args.train_fraction < 1.0:
        run_config["train_fraction"] = args.train_fraction
    git_sha = get_git_sha()

    for seed in seeds_to_run:
        for fold_idx, fold_info in folds_to_run:
            out_file = out_root / f"fold_{fold_idx}_seed_{seed}.json"
            npz_file = out_root / f"fold_{fold_idx}_seed_{seed}_preds.npz"
            if not args.smoke_test and is_run_complete(out_file, npz_file, run_config):
                print(f"[skip] {out_file} exists with matching config and predictions")
                continue
            res = run_outer_fold(fold_idx, fold_info, args.model, seed, cache, group_map, args, device)
            preds = res.pop("predictions")
            res["run_config"] = run_config
            res["git_sha"] = git_sha
            feature_set = "v3_rr_edr" if args.model == "m2" else "none"
            res["feature_set"] = feature_set
            # Write to temporary names first, so that a crash never leaves half a file.
            tmp_npz, tmp_json = npz_file.with_suffix(".tmp.npz"), out_file.with_suffix(".tmp")
            np.savez_compressed(
                tmp_npz, run_config=json.dumps(run_config), git_sha=git_sha, feature_set=feature_set, **preds
            )
            tmp_json.write_text(json.dumps(res, indent=2))
            os.replace(tmp_npz, npz_file)
            os.replace(tmp_json, out_file)
            print(
                f"fold={fold_idx} seed={seed} params={res['params']} "
                f"within_auc={res['within_record_auc']:.4f} pooled_auc={res['pooled_roc_auc']:.4f} "
                f"time={res['elapsed_sec']:.1f}s -> {out_file}"
            )


if __name__ == "__main__":
    main()
