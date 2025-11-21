"""
Feature engineering module for time series forecasting.
"""

import pandas as pd
import numpy as np
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Create advanced features for time series forecasting."""

    def __init__(self, config: Dict):
        """
        Initialize FeatureEngineer.

        Args:
            config: Configuration dictionary
        """
        self.config = config

    def create_lagged_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        lags: List[int]
    ) -> pd.DataFrame:
        """
        Create lagged features for specified columns.

        Args:
            df: Input DataFrame
            columns: Columns to create lags for
            lags: List of lag periods

        Returns:
            DataFrame with lagged features
        """
        df_lagged = df.copy()

        for col in columns:
            for lag in lags:
                df_lagged[f'{col}_lag_{lag}'] = df[col].shift(lag)

        logger.info(f"Created {len(columns) * len(lags)} lagged features")
        return df_lagged

    def create_rolling_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        windows: List[int],
        stats: List[str] = ['mean', 'std', 'min', 'max']
    ) -> pd.DataFrame:
        """
        Create rolling window statistical features.

        Args:
            df: Input DataFrame
            columns: Columns to create rolling features for
            windows: List of window sizes
            stats: List of statistics to compute

        Returns:
            DataFrame with rolling features
        """
        df_rolling = df.copy()

        for col in columns:
            for window in windows:
                rolling = df[col].rolling(window=window, min_periods=1)

                if 'mean' in stats:
                    df_rolling[f'{col}_rolling_mean_{window}'] = rolling.mean()
                if 'std' in stats:
                    df_rolling[f'{col}_rolling_std_{window}'] = rolling.std()
                if 'min' in stats:
                    df_rolling[f'{col}_rolling_min_{window}'] = rolling.min()
                if 'max' in stats:
                    df_rolling[f'{col}_rolling_max_{window}'] = rolling.max()

        n_features = len(columns) * len(windows) * len(stats)
        logger.info(f"Created {n_features} rolling features")
        return df_rolling

    def create_technical_indicators(
        self,
        df: pd.DataFrame,
        price_col: str = 'S&P500Close'
    ) -> pd.DataFrame:
        """
        Create technical indicators commonly used in financial analysis.

        Args:
            df: Input DataFrame
            price_col: Name of price column

        Returns:
            DataFrame with technical indicators
        """
        df_tech = df.copy()

        if price_col not in df.columns:
            logger.warning(f"{price_col} not found in DataFrame. Skipping technical indicators.")
            return df_tech

        price = df[price_col]

        # Rate of Change (ROC)
        df_tech[f'{price_col}_ROC_1'] = price.pct_change(1)
        df_tech[f'{price_col}_ROC_3'] = price.pct_change(3)
        df_tech[f'{price_col}_ROC_12'] = price.pct_change(12)

        # Moving Average Convergence Divergence (MACD)
        ema_12 = price.ewm(span=12, adjust=False).mean()
        ema_26 = price.ewm(span=26, adjust=False).mean()
        df_tech[f'{price_col}_MACD'] = ema_12 - ema_26
        df_tech[f'{price_col}_MACD_signal'] = df_tech[f'{price_col}_MACD'].ewm(span=9, adjust=False).mean()

        # Relative Strength Index (RSI)
        delta = price.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        df_tech[f'{price_col}_RSI'] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        rolling_mean = price.rolling(window=20, min_periods=1).mean()
        rolling_std = price.rolling(window=20, min_periods=1).std()
        df_tech[f'{price_col}_BB_upper'] = rolling_mean + (rolling_std * 2)
        df_tech[f'{price_col}_BB_lower'] = rolling_mean - (rolling_std * 2)
        df_tech[f'{price_col}_BB_width'] = df_tech[f'{price_col}_BB_upper'] - df_tech[f'{price_col}_BB_lower']

        # Momentum
        df_tech[f'{price_col}_momentum_3'] = price - price.shift(3)
        df_tech[f'{price_col}_momentum_12'] = price - price.shift(12)

        logger.info("Created technical indicators")
        return df_tech

    def create_cyclical_features(
        self,
        df: pd.DataFrame,
        date_col: str = 'DATE'
    ) -> pd.DataFrame:
        """
        Create cyclical encoding for temporal features.

        Args:
            df: Input DataFrame
            date_col: Name of date column

        Returns:
            DataFrame with cyclical features
        """
        df_cyclical = df.copy()

        if date_col not in df.columns:
            logger.warning(f"{date_col} not found in DataFrame. Skipping cyclical features.")
            return df_cyclical

        # Ensure date column is datetime
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df_cyclical[date_col] = pd.to_datetime(df[date_col])

        # Month cyclical encoding
        month = df_cyclical[date_col].dt.month
        df_cyclical['month_sin'] = np.sin(2 * np.pi * month / 12)
        df_cyclical['month_cos'] = np.cos(2 * np.pi * month / 12)

        # Quarter
        quarter = df_cyclical[date_col].dt.quarter
        df_cyclical['quarter_sin'] = np.sin(2 * np.pi * quarter / 4)
        df_cyclical['quarter_cos'] = np.cos(2 * np.pi * quarter / 4)

        # Year (as continuous variable)
        df_cyclical['year'] = df_cyclical[date_col].dt.year

        logger.info("Created cyclical temporal features")
        return df_cyclical

    def create_interaction_features(
        self,
        df: pd.DataFrame,
        pairs: List[tuple] = None
    ) -> pd.DataFrame:
        """
        Create interaction features between important variables.

        Args:
            df: Input DataFrame
            pairs: List of tuples specifying column pairs

        Returns:
            DataFrame with interaction features
        """
        df_interact = df.copy()

        if pairs is None:
            # Default important interactions for economic data
            if all(col in df.columns for col in ['FedInterestRate', 'Inflation']):
                df_interact['Fed_x_Inflation'] = df['FedInterestRate'] * df['Inflation']

            if all(col in df.columns for col in ['UnemploymentRate', 'GDP']):
                df_interact['Unemployment_x_GDP'] = df['UnemploymentRate'] * df['GDP']

            if all(col in df.columns for col in ['GovernmentDebtGDP', 'CorporateDebt']):
                df_interact['GovDebt_x_CorpDebt'] = df['GovernmentDebtGDP'] * df['CorporateDebt']
        else:
            for col1, col2 in pairs:
                if col1 in df.columns and col2 in df.columns:
                    df_interact[f'{col1}_x_{col2}'] = df[col1] * df[col2]

        logger.info("Created interaction features")
        return df_interact

    def engineer_all_features(
        self,
        df: pd.DataFrame,
        date_col: str = 'DATE',
        target_col: str = 'SP5006monthslater'
    ) -> pd.DataFrame:
        """
        Apply all feature engineering steps.

        Args:
            df: Input DataFrame
            date_col: Name of date column
            target_col: Name of target column

        Returns:
            DataFrame with all engineered features
        """
        logger.info("Starting feature engineering pipeline")

        df_engineered = df.copy()

        # Get numeric columns (exclude date and target)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)

        # 1. Cyclical features
        if self.config['features'].get('use_cyclical_encoding', True):
            df_engineered = self.create_cyclical_features(df_engineered, date_col)

        # 2. Lagged features
        if self.config['features'].get('use_lagged_features', True):
            lags = self.config['features'].get('lag_periods', [1, 2, 3, 6, 12])
            df_engineered = self.create_lagged_features(df_engineered, numeric_cols, lags)

        # 3. Rolling features
        if self.config['features'].get('use_rolling_features', True):
            windows = self.config['features'].get('rolling_windows', [3, 6, 12])
            stats = self.config['features'].get('rolling_stats', ['mean', 'std'])
            df_engineered = self.create_rolling_features(df_engineered, numeric_cols, windows, stats)

        # 4. Technical indicators
        if self.config['features'].get('use_technical_indicators', True):
            df_engineered = self.create_technical_indicators(df_engineered)

        # 5. Interaction features
        df_engineered = self.create_interaction_features(df_engineered)

        # Drop rows with NaN created by lagging/rolling (at the beginning)
        initial_len = len(df_engineered)
        df_engineered = df_engineered.dropna().reset_index(drop=True)
        final_len = len(df_engineered)

        logger.info(f"Feature engineering complete. Dropped {initial_len - final_len} rows with NaN")
        logger.info(f"Final dataset: {final_len} rows, {len(df_engineered.columns)} columns")

        return df_engineered
