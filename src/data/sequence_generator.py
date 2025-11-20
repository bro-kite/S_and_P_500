"""
Sequence generator for time series deep learning models.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for time series sequences."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sequence_length: int
    ):
        """
        Initialize TimeSeriesDataset.

        Args:
            X: Features array (n_samples, n_features)
            y: Target array (n_samples,)
            sequence_length: Number of time steps in each sequence
        """
        self.X = X
        self.y = y
        self.sequence_length = sequence_length

        # Create sequences
        self.X_sequences, self.y_sequences = self._create_sequences()

    def _create_sequences(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences from time series data.

        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        X_seq = []
        y_seq = []

        for i in range(len(self.X) - self.sequence_length):
            X_seq.append(self.X[i:i + self.sequence_length])
            y_seq.append(self.y[i + self.sequence_length])

        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)

        logger.info(f"Created {len(X_seq)} sequences of length {self.sequence_length}")

        return X_seq, y_seq

    def __len__(self) -> int:
        """Return number of sequences."""
        return len(self.X_sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sequence.

        Args:
            idx: Index

        Returns:
            Tuple of (X_sequence, y_value)
        """
        X = torch.FloatTensor(self.X_sequences[idx])
        y = torch.FloatTensor([self.y_sequences[idx]])

        return X, y


def create_dataloaders(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    sequence_length: int,
    batch_size: int,
    shuffle_train: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for train, validation, and test sets.

    Args:
        X_train, X_val, X_test: Feature arrays
        y_train, y_val, y_test: Target arrays
        sequence_length: Number of time steps in each sequence
        batch_size: Batch size
        shuffle_train: Whether to shuffle training data

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_dataset = TimeSeriesDataset(X_train, y_train, sequence_length)
    val_dataset = TimeSeriesDataset(X_val, y_val, sequence_length)
    test_dataset = TimeSeriesDataset(X_test, y_test, sequence_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    logger.info(f"Created DataLoaders - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    return train_loader, val_loader, test_loader
