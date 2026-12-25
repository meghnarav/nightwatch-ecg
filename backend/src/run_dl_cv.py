"""Resumable pure-DL stratified 6-fold CV runner (v3 audit-remediated)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .metrics import evaluate_predictions, tune_threshold, within_record_auc
    from .models_dl import (
        DL_MODELS,
        CNNBiLSTM,
        ResNet1D,
        build_context_windows,
        fit_predict_rr_baseline,
    )
    from .splits_dl import (
        build_stratified_cv_folds,
        load_subject_clusters,
        print_fold_summary,
    )
except ImportError:
    from metrics import evaluate_predictions, tune_threshold, within_record_auc
    from models_dl import (
        DL_MODELS,
        CNNBiLSTM,
        ResNet1D,
        build_context_windows,
        fit_predict_rr_baseline,
    )
    from splits_dl import (
        build_stratified_cv_folds,
        load_subject_clusters,
        print_fold_summary,
    )

# Keys that must match saved config.json before skipping a completed fold dir.
RESUME_MATCH_KEYS = (
    "model",
    "fold",
    "n_folds",
    "seed",
    "split_seed",
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "dropout",
    "scheduler",
    "per_record_norm",
    "augment",
    "context_minutes",
    "min_apnea_minutes",
    "data_manifest_sha256",
)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _compute_data_manifest_hash(data_dir: str | Path) -> str:
    """SHA-256 hash over sorted processed .npy filenames, sizes, and content heads."""
    h = hashlib.sha256()
    for p in sorted(Path(data_dir).glob("*.npy")):
        h.update(p.name.encode("utf-8"))
        h.update(str(p.stat().st_size).encode("utf-8"))
        with p.open("rb") as fh:
            h.update(fh.read(65536))
    return h.hexdigest()


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_per_record(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Independently z-score each recording to zero mean / unit std.

    Note: standard `data/processed/*_X.npy` arrays from `preprocess.py` are
    already per-recording z-scored over accepted windows, so enabling this flag
    is redundant unless raw/unnormalized arrays are supplied.
    """
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for rid, (windows, labels, quality) in patients.items():
        ref = windows[quality] if np.any(quality) else windows
        mean = float(np.mean(ref))
        std = float(np.std(ref))
        normed = ((windows - mean) / (std + 1e-6)).astype(np.float32)
        out[rid] = (normed, labels, quality)
    return out


def augment_ecg_batch(bx: torch.Tensor) -> torch.Tensor:
    """Apply train-only ECG augmentations independently per sample in the batch.

    For 3D context windows (B, T, L), each sample receives its own scale, noise,
    DC/wander, and circular shift (preserving alignment across its T context mins).
    """
    bsz = bx.shape[0]
    length = bx.shape[-1]
    device = bx.device
    view_shape = (bsz,) + (1,) * (bx.ndim - 1)

    scale = torch.empty(view_shape, device=device, dtype=bx.dtype).uniform_(0.85, 1.15)
    aug = bx * scale

    noise_std = torch.empty(view_shape, device=device, dtype=bx.dtype).uniform_(
        0.02, 0.05
    )
    aug = aug + torch.randn_like(aug) * noise_std

    dc = torch.empty(view_shape, device=device, dtype=bx.dtype).uniform_(-0.1, 0.1)
    t = torch.linspace(0.0, length / 100.0, length, device=device, dtype=bx.dtype)
    freq = torch.empty(view_shape, device=device, dtype=bx.dtype).uniform_(0.05, 0.3)
    phase = torch.empty(view_shape, device=device, dtype=bx.dtype).uniform_(
        0.0, 2.0 * math.pi
    )
    amp = torch.empty(view_shape, device=device, dtype=bx.dtype).uniform_(0.0, 0.1)
    aug = aug + dc + amp * torch.sin(2.0 * math.pi * freq * t + phase)

    shifts = torch.randint(-10, 11, (bsz,), device=device).tolist()
    shifted = [
        torch.roll(aug[i], shifts=int(s), dims=-1) if s != 0 else aug[i]
        for i, s in enumerate(shifts)
    ]
    return torch.stack(shifted, dim=0)


def load_processed_records(
    data_dir: str | Path,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load data/processed/*_{X,y,q}.npy without altering the existing format."""
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for x_path in sorted(Path(data_dir).glob("*_X.npy")):
        rid = x_path.name[:-6]
        y_path = x_path.with_name(f"{rid}_y.npy")
        q_path = x_path.with_name(f"{rid}_q.npy")
        if not y_path.is_file():
            raise FileNotFoundError(f"missing labels for {rid}: {y_path}")
        x = np.load(x_path).astype(np.float32)
        y = np.load(y_path).astype(np.int64)
        q = (
            np.load(q_path).astype(bool)
            if q_path.is_file()
            else np.ones(len(x), dtype=bool)
        )
        if len(x) != len(y):
            raise ValueError(f"window/label mismatch for {rid}: {len(x)} vs {len(y)}")
        patients[rid] = (x, y, q)
    if not patients:
        raise FileNotFoundError(f"no *_X.npy records found in '{data_dir}'")
    return patients


def _train_mean_apnea_rate(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    record_ids: list[str],
) -> float:
    rates: list[float] = []
    for rid in record_ids:
        _, labels, quality = patients[rid]
        yr = labels[quality] if np.any(quality) else labels
        hours = len(yr) / 60.0
        if hours > 0:
            rates.append(float((yr == 1).sum() / hours))
    return float(np.mean(rates)) if rates else 0.0


def _assemble_split(
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    record_ids: list[str],
    context_minutes: int,
    only_quality_ok: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    half_context = context_minutes // 2
    xs, ys, rids, qs = [], [], [], []
    for rid in record_ids:
        windows, labels, quality = patients[rid]
        feats = (
            build_context_windows(windows, half_context=half_context)
            if half_context > 0
            else windows
        )
        mask = quality if only_quality_ok else np.ones(len(windows), dtype=bool)
        if not np.any(mask):
            continue
        xs.append(feats[mask])
        ys.append(labels[mask])
        rids.append(np.full(int(mask.sum()), rid, dtype=object))
        qs.append(quality[mask])
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(rids),
        np.concatenate(qs),
    )


def _predict_dl(
    model: nn.Module,
    x_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_arr), batch_size):
            batch = torch.from_numpy(x_arr[start : start + batch_size]).to(device)
            p = torch.sigmoid(model(batch)).cpu().numpy()
            probs.append(np.atleast_1d(p))
    return np.concatenate(probs).astype(np.float64)


def _is_fold_complete(run_dir: Path, expected_config: dict[str, Any] | None = None) -> bool:
    """Return True iff all 4 artifacts exist AND config.json matches expected args."""
    required = ("metrics.json", "predictions.npz", "config.json", "best_model.pt")
    if not all((run_dir / name).is_file() for name in required):
        return False
    if expected_config is None:
        return True
    try:
        saved = json.loads((run_dir / "config.json").read_text())
    except Exception:
        return False
    for key in RESUME_MATCH_KEYS:
        if saved.get(key) != expected_config.get(key):
            return False
    return True


def _save_fold_artifacts(
    run_dir: Path,
    metrics: dict[str, Any],
    config: dict[str, Any],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    record_ids: np.ndarray,
    quality_ok: np.ndarray,
    model_state: Any,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(_json_safe(metrics), indent=2))
    (run_dir / "config.json").write_text(json.dumps(_json_safe(config), indent=2))
    np.savez_compressed(
        run_dir / "predictions.npz",
        y_true=np.asarray(y_true, dtype=np.int64),
        y_prob=np.asarray(y_prob, dtype=np.float32),
        record_ids=np.asarray(record_ids, dtype=str),
        quality_ok=np.asarray(quality_ok, dtype=bool),
    )
    torch.save(model_state, run_dir / "best_model.pt")


def _load_or_save_folds(
    output_dir: Path,
    subject_clusters: dict[str, list[str]],
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_folds: int,
    split_seed: int,
) -> list[dict[str, Any]]:
    folds_path = output_dir / "folds.json"
    if folds_path.is_file():
        saved = json.loads(folds_path.read_text())
        if saved.get("split_seed") == split_seed and saved.get("n_folds") == n_folds:
            return list(saved["folds"])
    folds = build_stratified_cv_folds(
        subject_clusters,
        patients=patients,
        n_folds=n_folds,
        n_val_groups=4,
        seed=split_seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    folds_path.write_text(
        json.dumps(
            {"split_seed": split_seed, "n_folds": n_folds, "folds": folds}, indent=2
        )
    )
    return folds


def _train_dl_fold(
    model_name: str,
    patients: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    fold: dict[str, Any],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    patience: int,
    device: torch.device,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    scheduler_name: str = "cosine",
    augment: bool = False,
    context_minutes: int = 1,
    min_apnea_minutes: int = 30,
    record_to_subject: dict[str, str] | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if model_name == "cnn_bilstm" and context_minutes < 1:
        context_minutes = 5

    # Ensure CNNBiLSTM always receives a 3D (N, T, L) tensor even when T=1.
    x_tr, y_tr, _, _ = _assemble_split(
        patients,
        fold["train_records"],
        context_minutes=context_minutes,
        only_quality_ok=True,
    )
    x_va, y_va, rid_va, q_va = _assemble_split(
        patients,
        fold["val_records"],
        context_minutes=context_minutes,
        only_quality_ok=False,
    )
    x_te, y_te, rid_te, q_te = _assemble_split(
        patients,
        fold["test_records"],
        context_minutes=context_minutes,
        only_quality_ok=False,
    )
    if model_name == "cnn_bilstm" and x_tr.ndim == 2:
        x_tr = x_tr[:, np.newaxis, :]
        x_va = x_va[:, np.newaxis, :]
        x_te = x_te[:, np.newaxis, :]

    train_ds = TensorDataset(
        torch.from_numpy(x_tr).float(), torch.from_numpy(y_tr).float()
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    pos = float((y_tr == 1).sum())
    neg = float((y_tr == 0).sum())
    pos_weight = torch.tensor(
        neg / max(pos, 1.0) if pos > 0 else 1.0, dtype=torch.float32, device=device
    )

    model: nn.Module = (
        ResNet1D(dropout=dropout).to(device)
        if model_name == "resnet1d"
        else CNNBiLSTM(dropout=dropout).to(device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        if scheduler_name == "cosine"
        else None
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            if augment:
                bx = augment_ecg_batch(bx)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(bx)
        if scheduler is not None:
            scheduler.step()
        train_loss = loss_sum / max(len(train_ds), 1)

        va_p = _predict_dl(model, x_va, device, batch_size=max(batch_size, 64))
        va_within = within_record_auc(
            y_va,
            va_p,
            rid_va,
            quality_ok=q_va,
            min_apnea_minutes=min_apnea_minutes,
            record_to_subject=record_to_subject,
        )
        val_auc = va_within["within_record_auc"]
        score = float(val_auc) if val_auc is not None else -1.0
        elapsed = time.perf_counter() - t0
        auc_str = f"{val_auc:.4f}" if val_auc is not None else "N/A"
        print(
            f"  [fold {fold['fold']} | {model_name}] Epoch {epoch}/{epochs} | "
            f"loss={train_loss:.4f} | val_within_auc={auc_str} | {elapsed:.1f}s",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_within_record_auc": val_auc,
            }
        )
        if score > best_val_auc or epoch == 1:
            best_val_auc = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(
                    f"  Early stopping at epoch {epoch} (best={best_epoch})",
                    flush=True,
                )
                break

    model.load_state_dict(best_state)
    va_p_best = _predict_dl(model, x_va, device, batch_size=max(batch_size, 64))
    thr = tune_threshold(y_va[q_va], va_p_best[q_va], metric="f1")
    te_p = _predict_dl(model, x_te, device, batch_size=max(batch_size, 64))
    train_mean_rate = _train_mean_apnea_rate(patients, fold["train_records"])
    metrics = evaluate_predictions(
        y_te,
        te_p,
        rid_te,
        threshold=thr,
        quality_ok=q_te,
        min_apnea_minutes=min_apnea_minutes,
        record_to_subject=record_to_subject,
        train_mean_apnea_min_per_hr=train_mean_rate,
    )
    metrics["best_epoch"] = best_epoch
    metrics["val_within_record_auc"] = best_val_auc if best_val_auc >= 0 else None
    metrics["history"] = history
    return metrics, y_te, te_p, rid_te, q_te, best_state


def aggregate_cv_results(
    output_dir: str | Path,
    model_name: str,
    seed: int,
    n_folds: int,
    split_seed: int | None = None,
    git_sha: str | None = None,
    run_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate completed fold metrics.json files with full provenance."""
    out = Path(output_dir)
    rows: list[dict[str, Any]] = []
    sample_cfg: dict[str, Any] | None = None
    for k in range(1, n_folds + 1):
        fold_dir = out / f"fold_{k}" / f"{model_name}_seed_{seed}"
        mpath = fold_dir / "metrics.json"
        if mpath.is_file():
            rows.append(json.loads(mpath.read_text()))
            if sample_cfg is None and (fold_dir / "config.json").is_file():
                sample_cfg = json.loads((fold_dir / "config.json").read_text())

    def _agg(values: list[float | None]) -> dict[str, float | int | None]:
        clean = [float(v) for v in values if v is not None]
        if not clean:
            return {"mean": None, "std": None, "n": 0}
        return {
            "mean": round(float(np.mean(clean)), 4),
            "std": round(float(np.std(clean)), 4),
            "n": len(clean),
        }

    cfg = run_config or sample_cfg or {}
    summary = {
        "model": model_name,
        "train_seeds": [seed],
        "split_seed": split_seed if split_seed is not None else cfg.get("split_seed"),
        "git_sha": git_sha or cfg.get("git_sha", "unknown"),
        "config": cfg,
        "n_folds_completed": len(rows),
        "n_folds_expected": n_folds,
        "min_apnea_minutes": cfg.get("min_apnea_minutes", 30),
        "within_record_auc": _agg([r.get("within_record_auc") for r in rows]),
        "within_record_pr_auc": _agg([r.get("within_record_pr_auc") for r in rows]),
        "within_record_auc_all_minutes": _agg(
            [r.get("within_record_auc_all_minutes") for r in rows]
        ),
        "apnea_min_per_hr_mae": _agg([r.get("apnea_min_per_hr_mae") for r in rows]),
        "apnea_min_per_hr_pearson_r": _agg(
            [r.get("apnea_min_per_hr_pearson_r") for r in rows]
        ),
        "apnea_min_per_hr_spearman_rho": _agg(
            [r.get("apnea_min_per_hr_spearman_rho") for r in rows]
        ),
        "constant_baseline_mae": _agg(
            [
                (r.get("constant_baseline") or {}).get("apnea_min_per_hr_mae")
                for r in rows
            ]
        ),
        "pooled": {
            key: _agg([r.get("pooled", {}).get(key) for r in rows])
            for key in ("roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "accuracy")
        },
        "test_prevalence_mean": _agg([r.get("test_prevalence") for r in rows]),
    }
    summary_path = out / f"summary_{model_name}_seed_{seed}.json"
    out.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2))
    print(f"aggregated_summary={summary_path} (n={len(rows)}/{n_folds})", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--subject-map", default="results/subject_map.json")
    parser.add_argument("--output-dir", default="results/dl_cv_v3")
    parser.add_argument("--model", choices=DL_MODELS, required=True)
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--fold-indices", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--scheduler", choices=("none", "cosine"), default="cosine")
    parser.add_argument("--per-record-norm", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--context-minutes", type=int, default=None)
    parser.add_argument("--min-apnea-minutes", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    ctx_min = (
        args.context_minutes
        if args.context_minutes is not None
        else (5 if args.model == "cnn_bilstm" else 1)
    )
    if ctx_min < 1 or ctx_min % 2 == 0:
        raise ValueError(f"--context-minutes must be odd >= 1, got {ctx_min}")

    if args.aggregate_only:
        aggregate_cv_results(
            args.output_dir, args.model, args.seed, args.folds, split_seed=args.split_seed
        )
        return

    patients = load_processed_records(args.data_dir)
    if args.per_record_norm:
        print(
            "NOTE: --per-record-norm is redundant on standard data/processed/*_X.npy "
            "(already z-scored per recording by preprocess.py).",
            flush=True,
        )
        patients = normalize_per_record(patients)

    subject_clusters, record_to_subject = load_subject_clusters(args.subject_map)
    out_dir = Path(args.output_dir)
    folds = _load_or_save_folds(
        out_dir, subject_clusters, patients, n_folds=args.folds, split_seed=args.split_seed
    )
    print_fold_summary(folds)

    target_indices = args.fold_indices or list(range(1, args.folds + 1))
    device = _select_device()
    git_sha = _get_git_sha()
    manifest_hash = _compute_data_manifest_hash(args.data_dir)
    print(
        f"device={device} git_sha={git_sha} model={args.model} "
        f"split_seed={args.split_seed} seed={args.seed} ctx={ctx_min}m "
        f"min_apnea={args.min_apnea_minutes}",
        flush=True,
    )

    last_config: dict[str, Any] = {}
    for fold in folds:
        k = fold["fold"]
        if k not in target_indices:
            continue
        config = {
            "model": args.model,
            "fold": k,
            "n_folds": args.folds,
            "seed": args.seed,
            "split_seed": args.split_seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "scheduler": args.scheduler,
            "per_record_norm": args.per_record_norm,
            "augment": args.augment,
            "context_minutes": ctx_min,
            "min_apnea_minutes": args.min_apnea_minutes,
            "patience": args.patience,
            "device": str(device),
            "git_sha": git_sha,
            "data_manifest_sha256": manifest_hash,
            "train_groups": fold["train_groups"],
            "val_groups": fold["val_groups"],
            "test_groups": fold["test_groups"],
            "test_class_breakdown": fold["test_class_breakdown"],
            "test_prevalence": fold["test_prevalence"],
        }
        last_config = config
        run_dir = out_dir / f"fold_{k}" / f"{args.model}_seed_{args.seed}"
        if _is_fold_complete(run_dir, expected_config=config):
            print(f"Skipping completed fold directory (config matched): {run_dir}", flush=True)
            continue

        print(f"=== Running fold {k}/{args.folds} ({args.model}) ===", flush=True)
        if args.model == "rr_baseline":
            res = fit_predict_rr_baseline(
                patients=patients,
                train_ids=fold["train_records"],
                val_ids=fold["val_records"],
                test_ids=fold["test_records"],
                seed=args.seed,
                context_minutes=ctx_min,
                min_apnea_minutes=args.min_apnea_minutes,
                record_to_subject=record_to_subject,
            )
            train_mean_rate = _train_mean_apnea_rate(patients, fold["train_records"])
            metrics = evaluate_predictions(
                res["y_true"],
                res["y_prob"],
                res["record_ids"],
                threshold=res["threshold"],
                quality_ok=res["quality_ok"],
                min_apnea_minutes=args.min_apnea_minutes,
                record_to_subject=record_to_subject,
                train_mean_apnea_min_per_hr=train_mean_rate,
            )
            metrics["val_within_record_auc"] = res["val_within_record_auc"]
            metrics["best_c"] = res["best_c"]
            y_te, te_p, rid_te, q_te = (
                res["y_true"],
                res["y_prob"],
                res["record_ids"],
                res["quality_ok"],
            )
            model_state: Any = {
                "best_c": res["best_c"],
                "context_minutes": ctx_min,
                "coef": res["coef"],
                "intercept": res["intercept"],
            }
        else:
            metrics, y_te, te_p, rid_te, q_te, model_state = _train_dl_fold(
                model_name=args.model,
                patients=patients,
                fold=fold,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed + k,
                patience=args.patience,
                device=device,
                weight_decay=args.weight_decay,
                dropout=args.dropout,
                scheduler_name=args.scheduler,
                augment=args.augment,
                context_minutes=ctx_min,
                min_apnea_minutes=args.min_apnea_minutes,
                record_to_subject=record_to_subject,
            )

        metrics["fold"] = k
        metrics["test_class_breakdown"] = fold["test_class_breakdown"]
        metrics["val_groups"] = fold["val_groups"]
        metrics["test_groups"] = fold["test_groups"]
        _save_fold_artifacts(run_dir, metrics, config, y_te, te_p, rid_te, q_te, model_state)
        print(
            f"Saved {run_dir} | within_record_auc={metrics['within_record_auc']} "
            f"(groups={metrics['n_subject_groups']}) | "
            f"pooled_roc={metrics['pooled']['roc_auc']} | "
            f"apnea_rate_mae={metrics['apnea_min_per_hr_mae']}",
            flush=True,
        )

    aggregate_cv_results(
        args.output_dir,
        args.model,
        args.seed,
        args.folds,
        split_seed=args.split_seed,
        git_sha=git_sha,
        run_config=last_config or None,
    )


if __name__ == "__main__":
    main()
