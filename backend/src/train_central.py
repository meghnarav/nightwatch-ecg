"""Centralized model training with strict validation selection and artifacts."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .evaluate import (
        compute_classification_report,
        disaggregated_report,
        per_recording_apnea_rate_report,
        record_prevalence_oracle_baseline,
        tune_threshold,
        within_record_topk_report,
        within_recording_selection_score,
    )
    from .models import MODEL_CLASSES, build_model, build_temporal_windows
    from .preprocess import assess_signal_quality
    from .splits import load_folds
except ImportError:
    from evaluate import (
        compute_classification_report,
        disaggregated_report,
        per_recording_apnea_rate_report,
        record_prevalence_oracle_baseline,
        tune_threshold,
        within_record_topk_report,
        within_recording_selection_score,
    )
    from models import MODEL_CLASSES, build_model, build_temporal_windows
    from preprocess import assess_signal_quality
    from splits import load_folds

OPTIMIZERS = {
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
    "adam": torch.optim.Adam,
}


def json_safe(obj):
    """Convert NaN/Inf floats to None so serialized JSON is strictly compliant."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def load_patients(data_dir):
    """Load processed recordings as {record_id: (windows, labels, quality_ok)}."""
    patients = {}
    for x_path in sorted(Path(data_dir).glob("*_X.npy")):
        record_id = x_path.name[:-6]
        y_path = x_path.with_name(f"{record_id}_y.npy")
        q_path = x_path.with_name(f"{record_id}_q.npy")
        if not y_path.exists():
            raise FileNotFoundError(f"missing labels for {record_id}")
        x, y = np.load(x_path), np.load(y_path)
        if len(x) != len(y):
            raise ValueError(f"window/label count mismatch for {record_id}")
        if q_path.exists():
            q = np.load(q_path).astype(bool)
        else:
            q = np.asarray([assess_signal_quality(w)[0] for w in x], dtype=bool)
        patients[record_id] = (x, y, q)
    if len(patients) < 3:
        raise ValueError("processed data must contain at least three recordings")
    return patients


def combine_patients(patients, record_ids, only_quality_ok=True, temporal=False):
    """Concatenate windows across record_ids into a single PyTorch TensorDataset."""
    xs, ys = [], []
    for rid in record_ids:
        x, y, q = patients[rid]
        feats = build_temporal_windows(x) if temporal else x
        if only_quality_ok:
            mask = q
            if not np.any(mask):
                continue
            xs.append(feats[mask])
            ys.append(y[mask])
        else:
            xs.append(feats)
            ys.append(y)
    return TensorDataset(
        torch.from_numpy(np.concatenate(xs)).float(),
        torch.from_numpy(np.concatenate(ys)).float(),
    )


def compute_pos_weight(dataset: TensorDataset, device: torch.device) -> torch.Tensor:
    """Compute neg/pos ratio for BCEWithLogitsLoss class imbalance weighting."""
    labels = dataset.tensors[1]
    pos = float((labels == 1).sum().item())
    neg = float((labels == 0).sum().item())
    weight = neg / max(pos, 1.0) if pos > 0 else 1.0
    return torch.tensor(weight, dtype=torch.float32, device=device)


def predict(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for x, y in loader:
            probs = torch.sigmoid(model(x.to(device))).cpu().numpy()
            probabilities.extend(np.atleast_1d(probs))
            labels.extend(np.atleast_1d(y.numpy()))
    return np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)


def predict_recordings(
    model, patients, record_ids, device, batch_size=32, temporal=False
):
    """Run inference per recording for disaggregated reporting."""
    outputs = {}
    model.eval()
    with torch.no_grad():
        for rid in record_ids:
            windows, labels, quality = patients[rid]
            feats = build_temporal_windows(windows) if temporal else windows
            probs = []
            for start in range(0, len(feats), batch_size):
                batch = torch.from_numpy(feats[start : start + batch_size]).float()
                out = torch.sigmoid(model(batch.to(device))).cpu().numpy()
                probs.extend(np.atleast_1d(out))
            outputs[str(rid)] = (labels, np.asarray(probs, dtype=float), quality)
    return outputs


def select_device(use_dp: bool = False) -> torch.device:
    """Choose mps -> cuda -> cpu when non-DP; avoid MPS for Opacus DP runs."""
    if not use_dp and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def selection_score(report: dict) -> float:
    """Deprecated pooled selector kept for reference; checkpoints use within-rec AUC."""
    for key in ("roc_auc", "pr_auc", "f1"):
        val = report.get(key)
        if val is not None and not math.isnan(float(val)):
            return float(val)
    return 0.0


def plot_privacy_utility(results, output_path, central_score=None, breakdown_key=None):
    """Save a privacy-vs-utility plot (F1 and PR-AUC vs window-level epsilon)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(results, key=lambda r: float(r.get("epsilon") or float("inf")))
    labels = [
        f"{r['epsilon']:.1f}" if r.get("epsilon") is not None else "∞" for r in ordered
    ]
    xs = np.arange(len(ordered))
    f1_vals = [np.nan if r.get("f1") is None else float(r["f1"]) for r in ordered]
    pr_vals = [
        np.nan if r.get("pr_auc") is None else float(r["pr_auc"]) for r in ordered
    ]

    ncols = 2 if breakdown_key else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.2), squeeze=False)
    ax = axes[0, 0]
    ax.plot(xs, f1_vals, marker="o", linewidth=2, color="#2eb398", label="F1")
    ax.plot(xs, pr_vals, marker="s", linewidth=2, color="#334155", label="PR-AUC")
    if central_score is not None:
        ax.axhline(
            float(central_score),
            linestyle="--",
            color="#ef4444",
            label="Centralized (non-DP)",
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Privacy Budget (epsilon, window-level)")
    ax.set_ylabel("Score")
    ax.set_title("Privacy vs. Utility (Overall)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8)

    if breakdown_key:
        ax_b = axes[0, 1]
        groups = sorted(
            {g for r in ordered for g in (r.get(breakdown_key) or {}).keys()}
        )
        for group in groups:
            g_vals = []
            for r in ordered:
                entry = (r.get(breakdown_key) or {}).get(group, {})
                nested = entry.get("quality_filtered", entry)
                val = nested.get("f1")
                g_vals.append(np.nan if val is None else float(val))
            ax_b.plot(xs, g_vals, marker="o", linewidth=1.8, label=group)
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels(labels)
        ax_b.set_ylim(0.0, 1.05)
        ax_b.set_xlabel("Privacy Budget (epsilon, window-level)")
        ax_b.set_ylabel("F1 (quality-filtered)")
        ax_b.set_title(
            f"F1 by {breakdown_key.replace('by_', '').replace('_', ' ').title()}"
        )
        ax_b.grid(True, linestyle=":", alpha=0.5)
        if groups:
            ax_b.legend(fontsize=8)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_run(output_dir, config, metrics_payload, model_state):
    """Persist config.json, metrics.json, and model.pt in output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # model.pt goes last and marks the run as finished, so drop any older one first.
    (out / "model.pt").unlink(missing_ok=True)
    (out / "config.json").write_text(json.dumps(json_safe(config), indent=2))
    (out / "metrics.json").write_text(json.dumps(json_safe(metrics_payload), indent=2))
    torch.save(model_state, out / "model.pt")
    return out


def train_central_model(
    patients,
    splits,
    model_name="cnn",
    optimizer_name="adam",
    epochs=15,
    patience=5,
    batch_size=32,
    learning_rate=1e-3,
    pos_weight="auto",
    seed=42,
    output_dir="",
    subject_map=None,
):
    """Train one centralized model; select checkpoint and threshold strictly on val."""
    torch.manual_seed(seed)
    temporal = model_name == "temporal_context"
    device = select_device(use_dp=False)

    train_data = combine_patients(patients, splits["train"], temporal=temporal)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(
        combine_patients(patients, splits["val"], temporal=temporal),
        batch_size=batch_size,
    )

    pw = (
        compute_pos_weight(train_data, device)
        if pos_weight == "auto"
        else torch.tensor(float(pos_weight), dtype=torch.float32, device=device)
    )

    model = build_model(model_name, use_dp=False).to(device)
    optimizer = OPTIMIZERS[optimizer_name](model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    best_score = -float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(x)
        train_loss = running_loss / max(len(train_data), 1)
        val_y, val_p = predict(model, val_loader, device)
        val_report = compute_classification_report(val_y, val_p)
        val_recs_ep = predict_recordings(
            model, patients, splits["val"], device, batch_size, temporal=temporal
        )
        score, within_sel = within_recording_selection_score(
            val_recs_ep, min_apnea_minutes=30, quality_filtered=True
        )
        elapsed = time.perf_counter() - epoch_start
        val_f1 = val_report["f1"]
        val_f1_str = f"{val_f1:.3f}" if val_f1 is not None else "N/A"
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_within_roc={score:.3f} | val_f1={val_f1_str} | "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val": val_report,
                "val_within_recording": within_sel,
            }
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    val_y, val_p = predict(model, val_loader, device)
    op = tune_threshold(val_y, val_p)
    thr = op["threshold"] if op["threshold"] is not None else 0.5
    val_rec_outputs = predict_recordings(
        model, patients, splits["val"], device, batch_size, temporal=temporal
    )
    val_disagg = disaggregated_report(
        val_rec_outputs, subject_map=subject_map, threshold=thr
    )
    test_rec_outputs = predict_recordings(
        model, patients, splits["test"], device, batch_size, temporal=temporal
    )
    test_disagg = disaggregated_report(
        test_rec_outputs, subject_map=subject_map, threshold=thr
    )

    config = {
        "model": model_name,
        "optimizer": optimizer_name,
        "epochs": epochs,
        "patience": patience,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "pos_weight": float(pw.item()),
        "seed": seed,
        "splits": {k: [str(r) for r in v] for k, v in splits.items()},
    }
    metrics_payload = {
        "seed": seed,
        "best_epoch": best_epoch,
        "selection_metric": "mean_within_recording_roc_auc_min30_apnea",
        "val_selection_score": best_score,
        "validation_operating_point": op,
        "val_disaggregated": val_disagg,
        "test_coverage_pct": test_disagg["overall"]["coverage_pct"],
        "test_disaggregated": test_disagg,
        "test_per_recording_rates": per_recording_apnea_rate_report(
            test_rec_outputs, threshold=thr
        ),
        "test_record_prevalence_oracle": record_prevalence_oracle_baseline(
            test_rec_outputs, quality_filtered=True
        ),
        "test_within_record_topk": within_record_topk_report(
            test_rec_outputs, top_k_pct=20.0, quality_filtered=True
        ),
        "history": history,
    }
    if output_dir:
        save_run(output_dir, config, metrics_payload, best_state)
    return model, metrics_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model", choices=MODEL_CLASSES, default="cnn")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adam")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--pos-weight", default="auto")
    parser.add_argument("--folds-path", required=True)
    parser.add_argument("--regime", choices=("balanced", "skewed"), default="balanced")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    patients = load_patients(args.data_dir)
    _, splits, subject_map = load_folds(args.folds_path, regime=args.regime)
    out_dir = args.output_dir or f"runs/central_{args.model}_{args.optimizer}"
    _, payload = train_central_model(
        patients=patients,
        splits=splits,
        model_name=args.model,
        optimizer_name=args.optimizer,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        pos_weight=args.pos_weight,
        seed=args.seed,
        output_dir=out_dir,
        subject_map=subject_map,
    )
    print(
        f"model={args.model} val_score={payload['val_selection_score']:.3f} "
        f"test_coverage={payload['test_coverage_pct']:.1f}% "
        f"saved={out_dir}"
    )


if __name__ == "__main__":
    main()
