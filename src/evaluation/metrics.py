"""
Comprehensive evaluation metrics for time series forecasting.
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ForecastMetrics:
    """Calculate comprehensive forecasting metrics."""

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Root Mean Squared Error.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            RMSE value
        """
        return np.sqrt(mean_squared_error(y_true, y_pred))

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            MAE value
        """
        return mean_absolute_error(y_true, y_pred)

    @staticmethod
    def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-10) -> float:
        """
        Calculate Mean Absolute Percentage Error.

        Args:
            y_true: True values
            y_pred: Predicted values
            epsilon: Small value to avoid division by zero

        Returns:
            MAPE value (as percentage)
        """
        # Avoid division by zero
        mask = np.abs(y_true) > epsilon
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / (y_true[mask] + epsilon))) * 100

    @staticmethod
    def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate R² (coefficient of determination).

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            R² value
        """
        return r2_score(y_true, y_pred)

    @staticmethod
    def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate directional accuracy (percentage of correct direction predictions).

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Directional accuracy (as percentage)
        """
        if len(y_true) < 2:
            return 0.0

        # Calculate direction of change
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0

        # Calculate accuracy
        accuracy = np.mean(true_direction == pred_direction) * 100

        return accuracy

    @staticmethod
    def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-10) -> float:
        """
        Calculate Symmetric Mean Absolute Percentage Error.

        Args:
            y_true: True values
            y_pred: Predicted values
            epsilon: Small value to avoid division by zero

        Returns:
            sMAPE value (as percentage)
        """
        numerator = np.abs(y_true - y_pred)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + epsilon
        return np.mean(numerator / denominator) * 100

    @staticmethod
    def calculate_all_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate all evaluation metrics.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Dictionary of metric names and values
        """
        metrics = {
            'RMSE': ForecastMetrics.rmse(y_true, y_pred),
            'MAE': ForecastMetrics.mae(y_true, y_pred),
            'MAPE': ForecastMetrics.mape(y_true, y_pred),
            'sMAPE': ForecastMetrics.smape(y_true, y_pred),
            'R2': ForecastMetrics.r2(y_true, y_pred),
            'Directional_Accuracy': ForecastMetrics.directional_accuracy(y_true, y_pred)
        }

        return metrics

    @staticmethod
    def print_metrics(metrics: Dict[str, float], dataset_name: str = "Dataset"):
        """
        Print metrics in a formatted way.

        Args:
            metrics: Dictionary of metrics
            dataset_name: Name of the dataset
        """
        logger.info(f"\n{'='*50}")
        logger.info(f"Metrics for {dataset_name}")
        logger.info(f"{'='*50}")
        for metric_name, value in metrics.items():
            logger.info(f"{metric_name:25s}: {value:>12.4f}")
        logger.info(f"{'='*50}\n")

    @staticmethod
    def calculate_confidence_intervals(
        residuals: np.ndarray,
        alpha: float = 0.05
    ) -> Tuple[float, float]:
        """
        Calculate confidence intervals for predictions.

        Args:
            residuals: Prediction residuals (y_true - y_pred)
            alpha: Significance level

        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        std_residuals = np.std(residuals)
        mean_residuals = np.mean(residuals)

        # Calculate z-score for confidence level
        from scipy import stats
        z_score = stats.norm.ppf(1 - alpha / 2)

        lower_bound = mean_residuals - z_score * std_residuals
        upper_bound = mean_residuals + z_score * std_residuals

        return lower_bound, upper_bound
