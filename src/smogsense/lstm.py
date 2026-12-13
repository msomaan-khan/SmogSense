"""Notebook 04 model with state-dict keys compatible with lstm_best.pt."""

from torch import nn


class SmogLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, output_size=3):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


def masked_mse(predictions, targets, mask):
    """Use finite zero-filled targets and a binary observation mask."""
    squared_error = (predictions - targets) ** 2
    return (squared_error * mask).sum() / mask.sum().clamp_min(1.0)
