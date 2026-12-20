"""Compact PyTorch models for minute-level ECG classification."""

import torch
from torch import nn


class _ECGEncoder(nn.Module):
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
    def __init__(self):
        super().__init__()
        self.encoder = _ECGEncoder()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(32, 1)

    def forward(self, x):
        return self.classifier(self.pool(self.encoder(x)).squeeze(-1)).squeeze(-1)


class _CNNRecurrent(nn.Module):
    recurrent_type = nn.RNN
    bidirectional = False

    def __init__(self):
        super().__init__()
        self.encoder = _ECGEncoder()
        self.pool = nn.AdaptiveAvgPool1d(128)
        self.recurrent = self.recurrent_type(
            input_size=32, hidden_size=64, batch_first=True,
            bidirectional=self.bidirectional,
        )
        self.classifier = nn.Linear(64 * (2 if self.bidirectional else 1), 1)

    def forward(self, x):
        features = self.pool(self.encoder(x)).transpose(1, 2)
        sequence, _ = self.recurrent(features)
        return self.classifier(sequence[:, -1]).squeeze(-1)


class CNN1DRNN(_CNNRecurrent):
    recurrent_type = nn.RNN


class CNN1DLSTM(_CNNRecurrent):
    recurrent_type = nn.LSTM


class CNN1DBiLSTM(_CNNRecurrent):
    recurrent_type = nn.LSTM
    bidirectional = True


class LSTMAutoencoder(nn.Module):
    """Sequence-to-sequence LSTM for normal-minute reconstruction."""

    def __init__(self, hidden_size=32):
        super().__init__()
        self.encoder = nn.LSTM(1, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        if x.ndim == 3:
            x = x.squeeze(1)
        _, (hidden, _) = self.encoder(x.unsqueeze(-1))
        repeated = hidden[-1].unsqueeze(1).expand(-1, x.shape[1], -1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded).squeeze(-1)
