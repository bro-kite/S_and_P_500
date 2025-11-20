"""
N-BEATS inspired model for time series forecasting.
Simplified implementation of N-BEATS architecture.
"""

import torch
import torch.nn as nn
from typing import Dict, List


class NBeatsBlock(nn.Module):
    """Single block of N-BEATS architecture."""

    def __init__(
        self,
        input_size: int,
        theta_size: int,
        num_layers: int,
        layer_size: int,
        block_type: str = 'generic'
    ):
        """
        Initialize N-BEATS block.

        Args:
            input_size: Input dimension
            theta_size: Size of theta parameter vector
            num_layers: Number of FC layers
            layer_size: Size of hidden layers
            block_type: Type of block ('trend', 'seasonality', 'generic')
        """
        super(NBeatsBlock, self).__init__()

        self.input_size = input_size
        self.theta_size = theta_size
        self.block_type = block_type

        # Fully connected stack
        layers = []
        layers.append(nn.Linear(input_size, layer_size))
        layers.append(nn.ReLU())

        for _ in range(num_layers - 1):
            layers.append(nn.Linear(layer_size, layer_size))
            layers.append(nn.ReLU())

        self.fc_stack = nn.Sequential(*layers)

        # Theta layers
        self.theta_b_fc = nn.Linear(layer_size, theta_size)
        self.theta_f_fc = nn.Linear(layer_size, theta_size)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, input_size)

        Returns:
            Tuple of (backcast, forecast)
        """
        # Flatten if needed
        if len(x.shape) > 2:
            batch_size = x.shape[0]
            x = x.view(batch_size, -1)

        # FC stack
        h = self.fc_stack(x)

        # Generate theta parameters
        theta_b = self.theta_b_fc(h)
        theta_f = self.theta_f_fc(h)

        # Simple linear projection for backcast and forecast
        backcast = theta_b
        forecast = theta_f

        return backcast, forecast


class NBeatsModel(nn.Module):
    """N-BEATS model for time series forecasting."""

    def __init__(
        self,
        input_size: int,
        config: Dict
    ):
        """
        Initialize N-BEATS model.

        Args:
            input_size: Number of input features
            config: Model configuration
        """
        super(NBeatsModel, self).__init__()

        self.num_blocks = config['models']['nbeats']['num_blocks']
        self.num_layers = config['models']['nbeats']['num_layers']
        self.layer_size = config['models']['nbeats']['layer_size']
        stack_types = config['models']['nbeats']['stack_types']

        # Calculate theta size based on input
        theta_size = max(input_size // 2, 8)

        # Create blocks
        self.blocks = nn.ModuleList()
        for i in range(self.num_blocks):
            block_type = stack_types[i % len(stack_types)]
            block = NBeatsBlock(
                input_size=input_size,
                theta_size=theta_size,
                num_layers=self.num_layers,
                layer_size=self.layer_size,
                block_type=block_type
            )
            self.blocks.append(block)

        # Final output layer
        self.output_fc = nn.Linear(theta_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, sequence_length, input_size)

        Returns:
            Output tensor (batch_size, 1)
        """
        # Flatten input
        batch_size = x.shape[0]
        x_flat = x.view(batch_size, -1)

        # Process through blocks
        residual = x_flat
        forecast_sum = 0

        for block in self.blocks:
            backcast, forecast = block(residual)
            residual = residual - backcast
            forecast_sum = forecast_sum + forecast

        # Final output
        output = self.output_fc(forecast_sum)

        return output

    def get_name(self) -> str:
        """Return model name."""
        return "N-BEATS"
