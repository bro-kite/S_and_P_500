"""
GRU model for time series forecasting.
"""

import torch
import torch.nn as nn
from typing import Dict


class GRUModel(nn.Module):
    """GRU-based forecasting model."""

    def __init__(
        self,
        input_size: int,
        config: Dict
    ):
        """
        Initialize GRU model.

        Args:
            input_size: Number of input features
            config: Model configuration
        """
        super(GRUModel, self).__init__()

        self.hidden_size = config['models']['gru']['hidden_size']
        self.num_layers = config['models']['gru']['num_layers']
        self.dropout = config['models']['gru']['dropout']
        self.bidirectional = config['models']['gru']['bidirectional']

        # GRU layers
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout if self.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=self.bidirectional
        )

        # Calculate GRU output size
        gru_output_size = self.hidden_size * 2 if self.bidirectional else self.hidden_size

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(gru_output_size, gru_output_size // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(gru_output_size // 2, gru_output_size // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(gru_output_size // 4, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, sequence_length, input_size)

        Returns:
            Output tensor (batch_size, 1)
        """
        # GRU forward pass
        gru_out, _ = self.gru(x)

        # Take the output from the last time step
        gru_last = gru_out[:, -1, :]

        # Fully connected layers
        output = self.fc(gru_last)

        return output

    def get_name(self) -> str:
        """Return model name."""
        return "GRU"
