"""
Model factory for creating deep learning models.
"""

import torch
import torch.nn as nn
from typing import Dict
import logging

from .lstm_model import LSTMModel
from .gru_model import GRUModel
from .transformer_model import TransformerModel
from .nbeats_model import NBeatsModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelFactory:
    """Factory class for creating deep learning models."""

    @staticmethod
    def create_model(
        model_type: str,
        input_size: int,
        config: Dict,
        device: torch.device
    ) -> nn.Module:
        """
        Create a deep learning model.

        Args:
            model_type: Type of model ('lstm', 'gru', 'transformer', 'nbeats')
            input_size: Number of input features
            config: Configuration dictionary
            device: Device to place model on

        Returns:
            Initialized model

        Raises:
            ValueError: If model_type is not supported
        """
        model_type = model_type.lower()

        if model_type == 'lstm':
            model = LSTMModel(input_size, config)
        elif model_type == 'gru':
            model = GRUModel(input_size, config)
        elif model_type == 'transformer':
            model = TransformerModel(input_size, config)
        elif model_type == 'nbeats':
            model = NBeatsModel(input_size, config)
        else:
            raise ValueError(f"Unknown model type: {model_type}. "
                           f"Supported types: lstm, gru, transformer, nbeats")

        model = model.to(device)

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Created {model.get_name()} model with {num_params:,} trainable parameters")

        return model

    @staticmethod
    def get_available_models() -> list:
        """
        Get list of available model types.

        Returns:
            List of model type names
        """
        return ['lstm', 'gru', 'transformer', 'nbeats']
