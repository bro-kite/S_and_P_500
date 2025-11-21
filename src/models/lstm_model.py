"""
LSTM model for time series forecasting.
"""

import torch
import torch.nn as nn
from typing import Dict


class LSTMModel(nn.Module):
    """LSTM-based forecasting model."""

    def __init__(
        self,
        input_size: int,
        config: Dict
    ):
        """
        Initialize LSTM model.

        Args:
            input_size: Number of input features
            config: Model configuration
        """
        super(LSTMModel, self).__init__()

        self.hidden_size = config['models']['lstm']['hidden_size']
        self.num_layers = config['models']['lstm']['num_layers']
        self.dropout = config['models']['lstm']['dropout']
        self.bidirectional = config['models']['lstm']['bidirectional']

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout if self.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=self.bidirectional
        )

        # Calculate LSTM output size
        lstm_output_size = self.hidden_size * 2 if self.bidirectional else self.hidden_size

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(lstm_output_size // 2, lstm_output_size // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(lstm_output_size // 4, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, sequence_length, input_size)

        Returns:
            Output tensor (batch_size, 1)
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)

        # Take the output from the last time step
        lstm_last = lstm_out[:, -1, :]

        # Fully connected layers
        output = self.fc(lstm_last)

        return output

    def get_name(self) -> str:
        """Return model name."""
        return "LSTM"
