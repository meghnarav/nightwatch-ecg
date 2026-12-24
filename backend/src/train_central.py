"""Train and evaluate minute-level ECG models using subject-grouped splits."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .evaluate import (
        compute_classification_report,
        disaggregated_report,
        threshold_curve,
        tune_threshold,
    )
    from .models import MODEL_CLASSES, build_model, build_temporal_windows
    from .preprocess import assess_signal_quality, split_patient_ids
except ImportError:
    from evaluate import (
        compute_classification_report,
        disaggregated_report,
        threshold_curve,
        tune_threshold,
    )
    from models import MODEL_CLASSES, build_model, build_temporal_windows
    from preprocess import assess_signal_quality, split_patient_ids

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


def metrics(labels, probabilities, threshold=0.5):
    """Backwards-compatible wrapper around compute_classification_report."""
    return compute_classification_report(labels, probabilities, threshold=threshold)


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
    """Run inference per recording for disaggregated and per-recording reports."""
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


def _selection_score(report: dict) -> float:
    roc_auc = report.get("roc_auc", float("nan"))
    if not math.isnan(roc_auc):
        return float(roc_auc)
    return float(report.get("f1", 0.0))


def plot_privacy_utility(results, output_path, central_score=None, breakdown_key=None):
    """Save a privacy-vs-utility plot (F1 and PR-AUC vs epsilon)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(results, key=lambda r: float(r.get("epsilon") or float("inf")))
    finite = [r for r in ordered if r.get("epsilon") is not None]
    if not finite:
        finite = ordered

    labels = [
        f"{r['epsilon']:.1f}" if r.get("epsilon") is not None else "∞" for r in finite
    ]
    xs = np.arange(len(finite))
    f1_vals = [np.nan if r.get("f1") is None else float(r["f1"]) for r in finite]
    pr_vals = [
        np.nan if r.get("pr_auc") is None else float(r["pr_auc"]) for r in finite
    ]

    ncols = 2 if breakdown_key else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.2), squeeze=False)
    ax = axes[0, 0]
    ax.plot(xs, f1_vals, marker="o", linewidth=2, color="#2eb398", label="Overall F1")
    ax.plot(
        xs, pr_vals, marker="s", linewidth=2, color="#334155", label="Overall PR-AUC"
    )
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
            {g for r in finite for g in (r.get(breakdown_key) or {}).keys()}
        )
        for group in groups:
            g_vals = [
                (r.get(breakdown_key) or {}).get(group, {}).get("f1", np.nan)
                for r in finite
            ]
            g_vals = [np.nan if v is None else float(v) for v in g_vals]
            ax_b.plot(xs, g_vals, marker="o", linewidth=1.8, label=group)
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels(labels)
        ax_b.set_ylim(0.0, 1.05)
        ax_b.set_xlabel("Privacy Budget (epsilon, window-level)")
        ax_b.set_ylabel("F1")
        ax_b.set_title(f"F1 by {breakdown_key.replace('by_', '').title()}")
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
    (out / "config.json").write_text(json.dumps(json_safe(config), indent=2))
    (out / "metrics.json").write_text(json.dumps(json_safe(metrics_payload), indent=2))
    torch.save(model_state, out / "model.pt")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model", choices=MODEL_CLASSES, default="cnn")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adam")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--pos-weight",
        default="auto",
        help="positive class weight for BCEWithLogitsLoss ('auto' or float)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="")
    parser.add_argument(
        "--plot-privacy-utility",
        default="",
        help="optional JSON file of [{epsilon, f1, pr_auc, ...}] to plot",
    )
    parser.add_argument("--plot-out", default="results/privacy_vs_utility.png")
    args = parser.parse_args()

    if args.plot_privacy_utility:
        entries = json.loads(Path(args.plot_privacy_utility).read_text())
        saved = plot_privacy_utility(entries, args.plot_out)
        print(f"saved_plot={saved}")
        return

    torch.manual_seed(args.seed)
    temporal = args.model == "temporal"
    patients = load_patients(args.data_dir)
    splits = split_patient_ids(list(patients), seed=args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data = combine_patients(patients, splits["train"], temporal=temporal)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(
        combine_patients(patients, splits["val"], temporal=temporal),
        batch_size=args.batch_size,
    )
    test_loader = DataLoader(
        combine_patients(patients, splits["test"], temporal=temporal),
        batch_size=args.batch_size,
    )

    if args.pos_weight == "auto":
        pos_weight = compute_pos_weight(train_data, device)
    else:
        pos_weight = torch.tensor(
            float(args.pos_weight), dtype=torch.float32, device=device
        )

    model = build_model(args.model, use_dp=False).to(device)
    optimizer = OPTIMIZERS[args.optimizer](model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_score = -float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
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
        score = _selection_score(val_report)
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val_report})
        print(f"epoch={epoch} train_loss={train_loss:.4f} val={val_report}")

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early_stopping_at_epoch={epoch} best_epoch={best_epoch}")
                break

    model.load_state_dict(best_state)
    val_y, val_p = predict(model, val_loader, device)
    operating_point = tune_threshold(val_y, val_p)
    test_y, test_p = predict(model, test_loader, device)
    rec_outputs = predict_recordings(
        model, patients, splits["test"], device, args.batch_size, temporal=temporal
    )
    disagg = disaggregated_report(rec_outputs, threshold=operating_point["threshold"])

    print(f"best_epoch={best_epoch} validation_operating_point={operating_point}")
    print(f"test={disagg['overall']}")

    output_dir = args.output_dir or f"runs/central_{args.model}_{args.optimizer}"
    config = {
        "model": args.model,
        "optimizer": args.optimizer,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "pos_weight": float(pos_weight.item()),
        "seed": args.seed,
        "data_dir": str(args.data_dir),
        "splits": {k: [str(r) for r in v] for k, v in splits.items()},
    }
    metrics_payload = {
        "best_epoch": best_epoch,
        "history": history,
        "validation_operating_point": operating_point,
        "test": disagg["overall"],
        "disaggregated": disagg,
        "threshold_curve": threshold_curve(test_y, test_p),
        "per_recording": disagg["by_recording"],
    }
    saved_dir = save_run(output_dir, config, metrics_payload, best_state)
    print(f"saved_run={saved_dir}")


if __name__ == "__main__":
    main()
