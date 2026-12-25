"""1D Grad-CAM explainability script for ResNet1D (TP, FP, TN comparison)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

try:
    from .models_dl import ResNet1D
except ImportError:
    from models_dl import ResNet1D


def compute_resnet1d_gradcam(
    model: ResNet1D,
    window: np.ndarray,
    device: torch.device | None = None,
) -> np.ndarray:
    """Compute normalized [0, 1] 1D Grad-CAM saliency for a single 6000-sample ECG."""
    dev = device or next(model.parameters()).device
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        activations.append(out)
        out.register_hook(lambda g: gradients.append(g))

    handle = model.target_layer.register_forward_hook(_fwd_hook)
    was_training = model.training
    model.eval()
    try:
        x = torch.as_tensor(window, dtype=torch.float32, device=dev)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.detach().requires_grad_(True)
        model.zero_grad()
        logit = model(x)
        logit.sum().backward()

        act = activations[0].detach()
        grad = gradients[0].detach()
        weights = grad.mean(dim=-1, keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        up = F.interpolate(cam, size=x.shape[-1], mode="linear", align_corners=False)
        saliency = up.squeeze().cpu().numpy()
        peak = float(saliency.max())
        if peak > 0:
            saliency = saliency / peak
        return np.clip(saliency, 0.0, 1.0).astype(np.float32)
    finally:
        handle.remove()
        model.train(was_training)


def _pick_examples(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    record_ids: np.ndarray,
    quality_ok: np.ndarray,
    threshold: float,
) -> dict[str, tuple[str, int, int, float]]:
    """Select confident TP, FP, and TN indices (quality_ok=True preferred)."""
    preds = (y_prob >= threshold).astype(int)
    valid = quality_ok if np.any(quality_ok) else np.ones(len(y_true), dtype=bool)
    cases = {
        "True Positive (Apnea)": np.where(valid & (y_true == 1) & (preds == 1))[0],
        "False Positive (Normal -> Flagged)": np.where(
            valid & (y_true == 0) & (preds == 1)
        )[0],
        "True Negative (Normal)": np.where(valid & (y_true == 0) & (preds == 0))[0],
    }
    picked: dict[str, tuple[str, int, int, float]] = {}
    for label, idxs in cases.items():
        if len(idxs) == 0:
            continue
        if "Negative" in label:
            idx = int(idxs[np.argmin(y_prob[idxs])])
        else:
            idx = int(idxs[np.argmax(y_prob[idxs])])
        rid = str(record_ids[idx])
        local_idx = int(np.sum(record_ids[:idx] == rid))
        picked[label] = (rid, local_idx, int(y_true[idx]), float(y_prob[idx]))
    return picked


def plot_gradcam_comparison(
    run_dir: str | Path,
    data_dir: str | Path = "data/processed",
    output_path: str | Path = "results/gradcam_resnet1d.png",
    threshold: float = 0.5,
) -> Path:
    """Load a completed ResNet1D fold and save TP / FP / TN 1D Grad-CAM panels."""
    rdir = Path(run_dir)
    ckpt = rdir / "best_model.pt"
    preds_path = rdir / "predictions.npz"
    if not ckpt.is_file() or not preds_path.is_file():
        raise FileNotFoundError(f"Expected best_model.pt and predictions.npz in {rdir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet1D().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    data = np.load(preds_path, allow_pickle=False)
    y_true = data["y_true"]
    y_prob = data["y_prob"]
    record_ids = data["record_ids"]
    quality_ok = (
        data["quality_ok"] if "quality_ok" in data else np.ones(len(y_true), dtype=bool)
    )

    picked = _pick_examples(y_true, y_prob, record_ids, quality_ok, threshold)
    if not picked:
        raise ValueError("No TP/FP/TN examples available in predictions.npz")

    fig, axes = plt.subplots(len(picked), 1, figsize=(12, 3.2 * len(picked)), sharex=True)
    if len(picked) == 1:
        axes = [axes]

    for ax, (title, (rid, local_idx, lbl, prob)) in zip(axes, picked.items()):
        windows = np.load(Path(data_dir) / f"{rid}_X.npy").astype(np.float32)
        window = windows[local_idx]
        cam = compute_resnet1d_gradcam(model, window, device=device)
        t = np.arange(len(window)) / 100.0
        ax.imshow(
            cam[np.newaxis, :],
            extent=[t[0], t[-1], float(window.min()), float(window.max())],
            aspect="auto",
            cmap="YlOrRd",
            alpha=0.45,
            vmin=0.0,
            vmax=1.0,
        )
        ax.plot(t, window, color="#0f172a", linewidth=0.7)
        ax.set_title(
            f"{title} | record={rid} min={local_idx} | y_true={lbl} | p(apnea)={prob:.3f}",
            fontsize=10,
        )
        ax.set_ylabel("z-norm ECG")
        ax.grid(True, linestyle=":", alpha=0.35)

    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle(
        "ResNet1D 1D Grad-CAM (Research Explainability Only — Not for Clinical Use)",
        fontsize=11,
        y=1.01,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved_gradcam_figure={out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Completed ResNet1D fold dir")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-path", default="results/gradcam_resnet1d.png")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    plot_gradcam_comparison(
        run_dir=args.run_dir,
        data_dir=args.data_dir,
        output_path=args.output_path,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
