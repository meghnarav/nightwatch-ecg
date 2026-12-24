"""STFT spectrogram + ResNet-18 transfer learning baseline for Apnea-ECG."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import stft
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

try:
    from .evaluate import tune_threshold
    from .preprocess import SAMPLE_RATE, split_patient_ids
    from .train_central import load_patients, metrics, predict
except ImportError:
    from evaluate import tune_threshold
    from preprocess import SAMPLE_RATE, split_patient_ids
    from train_central import load_patients, metrics, predict


def ecg_to_spectrogram(
    windows, sample_rate=SAMPLE_RATE, nperseg=128, noverlap=64, out_size=(128, 128)
):
    """Convert (N, T) ECG windows to normalized 3-channel STFT log-magnitude tensors."""
    specs = []
    for window in windows:
        _, _, zxx = stft(
            np.asarray(window, dtype=np.float32),
            fs=sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
        )
        mag = np.log1p(np.abs(zxx)).astype(np.float32)
        mag = (mag - mag.mean()) / max(float(mag.std()), 1e-6)
        specs.append(mag)
    tensor = torch.from_numpy(np.stack(specs)).unsqueeze(1)  # (N, 1, F, T)
    resized = F.interpolate(tensor, size=out_size, mode="bilinear", align_corners=False)
    return resized.repeat(1, 3, 1, 1)


def build_resnet18(pretrained=True):
    """Load ResNet-18 and replace the classification head for binary apnea screening."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def _make_dataset(patients, patient_ids, out_size):
    xs, ys = [], []
    for pid in patient_ids:
        x, y, q = patients[pid]
        if not np.any(q):
            continue
        xs.append(ecg_to_spectrogram(x[q], out_size=out_size))
        ys.append(torch.from_numpy(y[q]).float())
    return TensorDataset(torch.cat(xs), torch.cat(ys))


class _SqueezeLogit(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    patients = load_patients(args.data_dir)
    splits = split_patient_ids(list(patients), seed=args.seed)
    out_size = (args.img_size, args.img_size)

    train_loader = DataLoader(
        _make_dataset(patients, splits["train"], out_size),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        _make_dataset(patients, splits["val"], out_size), batch_size=args.batch_size
    )
    test_loader = DataLoader(
        _make_dataset(patients, splits["test"], out_size), batch_size=args.batch_size
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _SqueezeLogit(build_resnet18(pretrained=not args.no_pretrained)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        val_y, val_p = predict(model, val_loader, device)
        print(f"epoch={epoch} val={metrics(val_y, val_p)}")

    val_y, val_p = predict(model, val_loader, device)
    op = tune_threshold(val_y, val_p)
    test_y, test_p = predict(model, test_loader, device)
    print(f"validation_operating_point={op}")
    print(f"test={metrics(test_y, test_p, op['threshold'])}")

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.backbone.state_dict(), save_path)
        print(f"saved_model={save_path}")


if __name__ == "__main__":
    main()
