"""
Transformer model for time series forecasting.
"""

import torch
import torch.nn as nn
import math
from typing import Dict


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer."""

    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Initialize positional encoding.

        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
        """
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor (batch_size, sequence_length, d_model)

        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return x


class TransformerModel(nn.Module):
    """Transformer-based forecasting model."""

    def __init__(
        self,
        input_size: int,
        config: Dict
    ):
        """
        Initialize Transformer model.

        Args:
            input_size: Number of input features
            config: Model configuration
        """
        super(TransformerModel, self).__init__()

        self.d_model = config['models']['transformer']['d_model']
        self.nhead = config['models']['transformer']['nhead']
        self.num_layers = config['models']['transformer']['num_encoder_layers']
        self.dim_feedforward = config['models']['transformer']['dim_feedforward']
        self.dropout = config['models']['transformer']['dropout']

        # Input projection
        self.input_projection = nn.Linear(input_size, self.d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(self.d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers
        )

        # Output layers
        self.fc = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, sequence_length, input_size)

        Returns:
            Output tensor (batch_size, 1)
        """
        # Project input to d_model dimensions
        x = self.input_projection(x)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Transformer encoder
        x = self.transformer_encoder(x)

        # Take the output from the last time step
        x = x[:, -1, :]

        # Output layer
        output = self.fc(x)

        return output

    def get_name(self) -> str:
        """Return model name."""
        return "Transformer"
