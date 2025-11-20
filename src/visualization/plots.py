"""
Visualization module for time series forecasting results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


class ForecastVisualizer:
    """Create visualizations for forecasting results."""

    def __init__(self, save_dir: str = 'plots'):
        """
        Initialize ForecastVisualizer.

        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = save_dir

    def plot_training_history(
        self,
        history: Dict[str, list],
        save_path: Optional[str] = None
    ):
        """
        Plot training and validation loss over epochs.

        Args:
            history: Training history dictionary
            save_path: Path to save plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Loss plot
        epochs = range(1, len(history['train_loss']) + 1)
        ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Learning rate plot
        ax2.plot(epochs, history['learning_rate'], 'g-', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to {save_path}")

        plt.show()

    def plot_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        dates: Optional[np.ndarray] = None,
        title: str = "Predictions vs Actual",
        save_path: Optional[str] = None
    ):
        """
        Plot predictions against actual values.

        Args:
            y_true: True values
            y_pred: Predicted values
            dates: Optional date array for x-axis
            title: Plot title
            save_path: Path to save plot
        """
        fig, ax = plt.subplots(figsize=(15, 6))

        x_axis = dates if dates is not None else range(len(y_true))

        ax.plot(x_axis, y_true, 'b-', label='Actual', linewidth=2, alpha=0.7)
        ax.plot(x_axis, y_pred, 'r--', label='Predicted', linewidth=2, alpha=0.7)
        ax.set_xlabel('Time' if dates is not None else 'Sample')
        ax.set_ylabel('S&P 500 Value')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        if dates is not None:
            plt.xticks(rotation=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Predictions plot saved to {save_path}")

        plt.show()

    def plot_residuals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        Plot residual analysis.

        Args:
            y_true: True values
            y_pred: Predicted values
            save_path: Path to save plot
        """
        residuals = y_true - y_pred

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Residuals over time
        axes[0, 0].plot(residuals, 'b-', alpha=0.7)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Sample')
        axes[0, 0].set_ylabel('Residual')
        axes[0, 0].set_title('Residuals Over Time')
        axes[0, 0].grid(True, alpha=0.3)

        # Histogram of residuals
        axes[0, 1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[0, 1].set_xlabel('Residual')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of Residuals')
        axes[0, 1].grid(True, alpha=0.3)

        # Predicted vs Residuals
        axes[1, 0].scatter(y_pred, residuals, alpha=0.5)
        axes[1, 0].axhline(y=0, color='r', linestyle='--')
        axes[1, 0].set_xlabel('Predicted Value')
        axes[1, 0].set_ylabel('Residual')
        axes[1, 0].set_title('Predicted vs Residuals')
        axes[1, 0].grid(True, alpha=0.3)

        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Residuals plot saved to {save_path}")

        plt.show()

    def plot_scatter(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        Plot scatter of predictions vs actual with ideal line.

        Args:
            y_true: True values
            y_pred: Predicted values
            save_path: Path to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 10))

        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=50)

        # Ideal line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal')

        ax.set_xlabel('Actual Value')
        ax.set_ylabel('Predicted Value')
        ax.set_title('Predictions vs Actual (Scatter)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Scatter plot saved to {save_path}")

        plt.show()

    def plot_feature_importance(
        self,
        feature_names: List[str],
        importance_scores: np.ndarray,
        top_n: int = 20,
        save_path: Optional[str] = None
    ):
        """
        Plot feature importance.

        Args:
            feature_names: List of feature names
            importance_scores: Importance scores for each feature
            top_n: Number of top features to show
            save_path: Path to save plot
        """
        # Sort features by importance
        indices = np.argsort(importance_scores)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_scores = importance_scores[indices]

        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))

        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, top_scores, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features)
        ax.invert_yaxis()
        ax.set_xlabel('Importance Score')
        ax.set_title(f'Top {top_n} Feature Importance')
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")

        plt.show()

    def plot_model_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        metric: str = 'RMSE',
        save_path: Optional[str] = None
    ):
        """
        Plot comparison of different models.

        Args:
            results: Dictionary of model names to metrics
            metric: Metric to compare
            save_path: Path to save plot
        """
        models = list(results.keys())
        values = [results[model][metric] for model in models]

        fig, ax = plt.subplots(figsize=(10, 6))

        x_pos = np.arange(len(models))
        bars = ax.bar(x_pos, values, alpha=0.7, color='skyblue', edgecolor='black')

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom')

        ax.set_xticks(x_pos)
        ax.set_xticklabels(models)
        ax.set_ylabel(metric)
        ax.set_title(f'Model Comparison - {metric}')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison plot saved to {save_path}")

        plt.show()

    def plot_correlation_matrix(
        self,
        data: pd.DataFrame,
        save_path: Optional[str] = None
    ):
        """
        Plot correlation matrix heatmap.

        Args:
            data: DataFrame with features
            save_path: Path to save plot
        """
        # Calculate correlation matrix
        corr = data.corr()

        fig, ax = plt.subplots(figsize=(12, 10))

        # Create heatmap
        sns.heatmap(
            corr,
            annot=False,
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax
        )

        ax.set_title('Feature Correlation Matrix')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Correlation matrix plot saved to {save_path}")

        plt.show()
