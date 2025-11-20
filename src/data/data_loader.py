"""
Data loading and preprocessing module for S&P 500 forecasting.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and preprocess S&P 500 economic data."""

    def __init__(self, config: Dict):
        """
        Initialize DataLoader.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.scaler_features = StandardScaler()
        self.scaler_target = StandardScaler()
        self.data = None
        self.feature_names = None

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load data from CSV file.

        Args:
            filepath: Path to CSV file

        Returns:
            DataFrame with loaded data
        """
        logger.info(f"Loading data from {filepath}")

        # Read CSV and handle BOM
        df = pd.read_csv(filepath, encoding='utf-8-sig')

        # Fix column name typo
        if 'UmemploymentRate' in df.columns:
            df.rename(columns={'UmemploymentRate': 'UnemploymentRate'}, inplace=True)
            logger.info("Fixed typo: UmemploymentRate -> UnemploymentRate")

        # Parse date column
        date_col = self.config['data']['date_column']
        df[date_col] = pd.to_datetime(df[date_col], format='%d/%m/%Y')

        # Sort by date
        df = df.sort_values(date_col).reset_index(drop=True)

        # Remove rows as in original notebook (last 3 rows with NaN target)
        target_col = self.config['data']['target_column']
        df = df[df[target_col].notna()].reset_index(drop=True)

        logger.info(f"Loaded {len(df)} samples with {len(df.columns)} columns")
        logger.info(f"Date range: {df[date_col].min()} to {df[date_col].max()}")

        self.data = df
        return df

    def prepare_features_target(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
        """
        Separate features and target, excluding date and target columns.

        Args:
            df: Input DataFrame

        Returns:
            Tuple of (features, target, dates)
        """
        date_col = self.config['data']['date_column']
        target_col = self.config['data']['target_column']
        drop_cols = self.config['data'].get('drop_columns', [])

        # Store dates
        dates = df[date_col]

        # Define feature columns (exclude date and target)
        exclude_cols = [date_col, target_col] + drop_cols
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        X = df[feature_cols].copy()
        y = df[target_col].copy()

        self.feature_names = feature_cols

        logger.info(f"Features: {len(feature_cols)} columns")
        logger.info(f"Feature columns: {feature_cols}")

        return X, y, dates

    def time_series_split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        dates: pd.DatetimeIndex
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets preserving temporal order.

        Args:
            X: Features DataFrame
            y: Target Series
            dates: Date index

        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        test_size = self.config['data']['test_size']
        val_size = self.config['data']['validation_size']

        n = len(X)
        n_test = int(n * test_size)
        n_val = int(n * val_size)
        n_train = n - n_test - n_val

        # Split preserving temporal order (NO random shuffling!)
        X_train = X.iloc[:n_train].values
        X_val = X.iloc[n_train:n_train+n_val].values
        X_test = X.iloc[n_train+n_val:].values

        y_train = y.iloc[:n_train].values
        y_val = y.iloc[n_train:n_train+n_val].values
        y_test = y.iloc[n_train+n_val:].values

        logger.info(f"Train set: {len(X_train)} samples ({dates.iloc[0]} to {dates.iloc[n_train-1]})")
        logger.info(f"Validation set: {len(X_val)} samples ({dates.iloc[n_train]} to {dates.iloc[n_train+n_val-1]})")
        logger.info(f"Test set: {len(X_test)} samples ({dates.iloc[n_train+n_val]} to {dates.iloc[-1]})")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def scale_data(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_val: np.ndarray,
        y_test: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Scale features and target using StandardScaler.
        Fit on training data only to prevent data leakage.

        Args:
            X_train, X_val, X_test: Feature arrays
            y_train, y_val, y_test: Target arrays

        Returns:
            Scaled versions of all arrays
        """
        # Scale features
        X_train_scaled = self.scaler_features.fit_transform(X_train)
        X_val_scaled = self.scaler_features.transform(X_val)
        X_test_scaled = self.scaler_features.transform(X_test)

        # Scale target
        y_train_scaled = self.scaler_target.fit_transform(y_train.reshape(-1, 1)).ravel()
        y_val_scaled = self.scaler_target.transform(y_val.reshape(-1, 1)).ravel()
        y_test_scaled = self.scaler_target.transform(y_test.reshape(-1, 1)).ravel()

        logger.info("Data scaling completed")

        return X_train_scaled, X_val_scaled, X_test_scaled, y_train_scaled, y_val_scaled, y_test_scaled

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled target values.

        Args:
            y_scaled: Scaled target values

        Returns:
            Original scale target values
        """
        return self.scaler_target.inverse_transform(y_scaled.reshape(-1, 1)).ravel()
