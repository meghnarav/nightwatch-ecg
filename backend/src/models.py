"""PyTorch architectures for minute-level single-lead ECG apnea screening."""

import numpy as np
from torch import nn

DP_SCOPE_MESSAGE = (
    "window-level (protects individual 1-minute windows, NOT whole subjects)"
)


def _make_dp_compatible(model: nn.Module) -> nn.Module:
    """Validate and replace incompatible layers (e.g. BatchNorm1d) via Opacus."""
    from opacus.validators import ModuleValidator

    if not ModuleValidator.is_valid(model):
        model = ModuleValidator.fix(model)
    return model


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

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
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
    def __init__(self, use_dp: bool = False):
        super().__init__()
        self.use_dp = use_dp
        self.encoder = _ECGEncoder()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(32, 1)
        if use_dp:
            _make_dp_compatible(self)

    def forward(self, x):
        return self.classifier(self.pool(self.encoder(x)).squeeze(-1)).squeeze(-1)


class _CNNRecurrent(nn.Module):
    recurrent_kind = "rnn"
    bidirectional = False

    def __init__(self, use_dp: bool = False):
        super().__init__()
        self.use_dp = use_dp
        self.encoder = _ECGEncoder()
        self.pool = nn.AdaptiveAvgPool1d(128)
        self.recurrent = self._build_recurrent(use_dp=use_dp)
        self.classifier = nn.Linear(64 * (2 if self.bidirectional else 1), 1)
        if use_dp:
            _make_dp_compatible(self)

    def _build_recurrent(self, use_dp: bool) -> nn.Module:
        if use_dp:
            from opacus.layers import DPLSTM, DPRNN

            recurrent_cls = DPLSTM if self.recurrent_kind == "lstm" else DPRNN
        else:
            recurrent_cls = nn.LSTM if self.recurrent_kind == "lstm" else nn.RNN
        return recurrent_cls(
            input_size=32,
            hidden_size=64,
            batch_first=True,
            bidirectional=self.bidirectional,
        )

    def forward(self, x):
        features = self.pool(self.encoder(x)).transpose(1, 2)
        sequence, _ = self.recurrent(features)
        return self.classifier(sequence[:, -1]).squeeze(-1)


class CNN1DRNN(_CNNRecurrent):
    recurrent_kind = "rnn"


class CNN1DLSTM(_CNNRecurrent):
    recurrent_kind = "lstm"


class CNN1DBiLSTM(_CNNRecurrent):
    recurrent_kind = "lstm"
    bidirectional = True


class TemporalContextModel(nn.Module):
    """Classify minute t using a 5-minute ECG context window (t-2..t+2)."""

    def __init__(self, context_minutes: int = 5, use_dp: bool = False):
        super().__init__()
        self.context_minutes = context_minutes
        self.use_dp = use_dp
        self.encoder = _ECGEncoder()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(32 * context_minutes, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        if use_dp:
            _make_dp_compatible(self)

    def forward(self, x):
        if x.ndim == 2:
            if x.shape[1] % self.context_minutes != 0:
                raise ValueError(
                    f"input length {x.shape[1]} not divisible by {self.context_minutes}"
                )
            x = x.view(x.shape[0], self.context_minutes, -1)
        batch_size, ctx, samples = x.shape
        encoded = self.encoder(x.reshape(batch_size * ctx, 1, samples))
        pooled = self.pool(encoded).reshape(batch_size, ctx * 32)
        return self.head(pooled).squeeze(-1)


MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "cnn": CNN1DBaseline,
    "rnn": CNN1DRNN,
    "lstm": CNN1DLSTM,
    "bilstm": CNN1DBiLSTM,
    "temporal": TemporalContextModel,
}


def build_model(name: str, use_dp: bool = False) -> nn.Module:
    """Instantiate a model by name, validating Opacus DP compatibility when enabled."""
    model = MODEL_CLASSES[name](use_dp=use_dp)
    if use_dp:
        model = _make_dp_compatible(model)
    return model
