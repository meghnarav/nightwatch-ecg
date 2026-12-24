"""PyTorch architectures for minute-level single-lead ECG apnea screening.

All encoders use nn.GroupNorm (no BatchNorm layers), so no Opacus
ModuleValidator.fix() rewriting is required.
"""

import numpy as np
from torch import nn

DP_SCOPE_MESSAGE = (
    "window-level (protects individual 1-minute windows, NOT whole subjects)"
)


def build_temporal_windows(windows: np.ndarray, half_context: int = 2) -> np.ndarray:
    """Build (N, 2*half_context+1, T) context windows with edge-replicated padding."""
    arr = np.asarray(windows, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected (N, T) windows array, got shape {arr.shape}")
    padded = np.pad(arr, ((half_context, half_context), (0, 0)), mode="edge")
    span = 2 * half_context + 1
    return np.stack([padded[i : i + span] for i in range(len(arr))], axis=0)


class _ECGEncoder(nn.Module):
    """Two-block 1D convolutional encoder using GroupNorm for DP-SGD compatibility."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=7, padding=3),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.MaxPool1d(4),
        )

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return self.layers(x)


class CNN1DBaseline(nn.Module):
    """Compact 1D-CNN operating on a single 1-minute (6,000-sample) ECG window."""

    def __init__(self, use_dp: bool = False):
        super().__init__()
        self.use_dp = use_dp
        self.encoder = _ECGEncoder()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(32, 1)

    def forward(self, x):
        return self.classifier(self.pool(self.encoder(x)).squeeze(-1)).squeeze(-1)


class CNN1DBiLSTM(nn.Module):
    """1D-CNN encoder followed by a BiLSTM (DPLSTM when use_dp=True)."""

    def __init__(self, use_dp: bool = False):
        super().__init__()
        self.use_dp = use_dp
        self.encoder = _ECGEncoder()
        self.pool = nn.AdaptiveAvgPool1d(128)
        if use_dp:
            from opacus.layers import DPLSTM

            self.recurrent: nn.Module = DPLSTM(
                input_size=32, hidden_size=64, batch_first=True, bidirectional=True
            )
        else:
            self.recurrent = nn.LSTM(
                input_size=32, hidden_size=64, batch_first=True, bidirectional=True
            )
        self.classifier = nn.Linear(128, 1)

    def forward(self, x):
        features = self.pool(self.encoder(x)).transpose(1, 2)
        sequence, _ = self.recurrent(features)
        return self.classifier(sequence[:, -1]).squeeze(-1)


class TemporalContextModel(nn.Module):
    """Classify minute t using a 5-minute ECG context window (t-2..t+2) as channels."""

    def __init__(self, context_minutes: int = 5, use_dp: bool = False):
        super().__init__()
        self.context_minutes = context_minutes
        self.use_dp = use_dp
        self.encoder = _ECGEncoder(in_channels=context_minutes)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        if x.ndim == 2:
            if x.shape[1] % self.context_minutes != 0:
                raise ValueError(
                    f"input length {x.shape[1]} not divisible by {self.context_minutes}"
                )
            x = x.view(x.shape[0], self.context_minutes, -1)
        pooled = self.pool(self.encoder(x)).squeeze(-1)
        return self.head(pooled).squeeze(-1)


MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "cnn": CNN1DBaseline,
    "bilstm": CNN1DBiLSTM,
    "temporal_context": TemporalContextModel,
}


def build_model(name: str, use_dp: bool = False) -> nn.Module:
    """Instantiate a GroupNorm-based model by name."""
    if name not in MODEL_CLASSES:
        raise ValueError(
            f"unknown model {name!r}; expected one of {list(MODEL_CLASSES)}"
        )
    return MODEL_CLASSES[name](use_dp=use_dp)
