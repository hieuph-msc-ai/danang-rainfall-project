"""LSTM model for next-hour rainfall prediction."""

import torch
from torch import nn


class LSTMRegressor(nn.Module):
    """LSTM-based rainfall regression model."""

    def __init__(
        self,
        input_size: int = 14,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)

        # Use the final timestep representation.
        last_output = output[:, -1, :]

        return self.fc(last_output).squeeze(-1)
