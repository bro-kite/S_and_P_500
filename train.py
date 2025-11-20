"""
Main training script for S&P 500 deep learning forecasting.
"""

import argparse
import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path

from src.utils import load_config, set_seed, get_device
from src.data import DataLoader, FeatureEngineer, create_dataloaders
from src.models import ModelFactory
from src.training import ModelTrainer
from src.evaluation import ForecastMetrics
from src.visualization import ForecastVisualizer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train S&P 500 forecasting model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default='lstm',
                       choices=['lstm', 'gru', 'transformer', 'nbeats'],
                       help='Model type to train')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--save-dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--no-viz', action='store_true',
                       help='Disable visualization')

    return parser.parse_args()


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()

    # Create results directory
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, 'plots'), exist_ok=True)

    # Load configuration
    print("="*80)
    print("S&P 500 Deep Learning Forecasting - Training Pipeline")
    print("="*80)
    config = load_config(args.config)

    # Set random seed
    set_seed(config['seed'])

    # Get device
    device = get_device(args.device)

    # ========== Data Loading ==========
    print("\n" + "="*80)
    print("STEP 1: Data Loading and Preprocessing")
    print("="*80)

    data_loader = DataLoader(config)
    df = data_loader.load_data(config['data']['csv_path'])

    # ========== Feature Engineering ==========
    print("\n" + "="*80)
    print("STEP 2: Feature Engineering")
    print("="*80)

    feature_engineer = FeatureEngineer(config)
    df_engineered = feature_engineer.engineer_all_features(
        df,
        date_col=config['data']['date_column'],
        target_col=config['data']['target_column']
    )

    # ========== Prepare Data ==========
    print("\n" + "="*80)
    print("STEP 3: Preparing Features and Targets")
    print("="*80)

    X, y, dates = data_loader.prepare_features_target(df_engineered)

    # Time series split
    X_train, X_val, X_test, y_train, y_val, y_test = data_loader.time_series_split(
        X, y, dates
    )

    # Scale data
    X_train_scaled, X_val_scaled, X_test_scaled, \
    y_train_scaled, y_val_scaled, y_test_scaled = data_loader.scale_data(
        X_train, X_val, X_test, y_train, y_val, y_test
    )

    # Create sequences and dataloaders
    sequence_length = config['data']['sequence_length']
    batch_size = config['training']['batch_size']

    train_loader, val_loader, test_loader = create_dataloaders(
        X_train_scaled, X_val_scaled, X_test_scaled,
        y_train_scaled, y_val_scaled, y_test_scaled,
        sequence_length=sequence_length,
        batch_size=batch_size,
        shuffle_train=False  # Don't shuffle for time series
    )

    # ========== Model Creation ==========
    print("\n" + "="*80)
    print("STEP 4: Creating Model")
    print("="*80)

    input_size = X_train_scaled.shape[1]
    model = ModelFactory.create_model(
        model_type=args.model,
        input_size=input_size,
        config=config,
        device=device
    )

    # ========== Training ==========
    print("\n" + "="*80)
    print("STEP 5: Training Model")
    print("="*80)

    trainer = ModelTrainer(model, config, device)
    history = trainer.train(train_loader, val_loader)

    # Save model
    model_path = os.path.join(args.save_dir, 'models', f'{args.model}_best.pth')
    trainer.save_model(model_path)

    # ========== Evaluation ==========
    print("\n" + "="*80)
    print("STEP 6: Evaluation")
    print("="*80)

    # Predictions
    y_train_pred_scaled = trainer.predict(train_loader)
    y_val_pred_scaled = trainer.predict(val_loader)
    y_test_pred_scaled = trainer.predict(test_loader)

    # Inverse transform
    # Adjust indices for sequence length
    train_indices = slice(sequence_length, len(y_train))
    val_indices = slice(sequence_length, len(y_val))
    test_indices = slice(sequence_length, len(y_test))

    y_train_true = data_loader.inverse_transform_target(y_train_scaled[train_indices])
    y_train_pred = data_loader.inverse_transform_target(y_train_pred_scaled)

    y_val_true = data_loader.inverse_transform_target(y_val_scaled[val_indices])
    y_val_pred = data_loader.inverse_transform_target(y_val_pred_scaled)

    y_test_true = data_loader.inverse_transform_target(y_test_scaled[test_indices])
    y_test_pred = data_loader.inverse_transform_target(y_test_pred_scaled)

    # Calculate metrics
    metrics_train = ForecastMetrics.calculate_all_metrics(y_train_true, y_train_pred)
    metrics_val = ForecastMetrics.calculate_all_metrics(y_val_true, y_val_pred)
    metrics_test = ForecastMetrics.calculate_all_metrics(y_test_true, y_test_pred)

    # Print metrics
    ForecastMetrics.print_metrics(metrics_train, "Training Set")
    ForecastMetrics.print_metrics(metrics_val, "Validation Set")
    ForecastMetrics.print_metrics(metrics_test, "Test Set")

    # Save metrics to file
    metrics_dict = {
        'train': metrics_train,
        'validation': metrics_val,
        'test': metrics_test
    }

    metrics_df = pd.DataFrame(metrics_dict).T
    metrics_path = os.path.join(args.save_dir, f'{args.model}_metrics.csv')
    metrics_df.to_csv(metrics_path)
    print(f"\nMetrics saved to {metrics_path}")

    # ========== Visualization ==========
    if not args.no_viz:
        print("\n" + "="*80)
        print("STEP 7: Visualization")
        print("="*80)

        visualizer = ForecastVisualizer(save_dir=os.path.join(args.save_dir, 'plots'))

        # Training history
        visualizer.plot_training_history(
            history,
            save_path=os.path.join(args.save_dir, 'plots', f'{args.model}_training_history.png')
        )

        # Predictions
        visualizer.plot_predictions(
            y_test_true,
            y_test_pred,
            title=f"{args.model.upper()} - Test Set Predictions",
            save_path=os.path.join(args.save_dir, 'plots', f'{args.model}_test_predictions.png')
        )

        # Scatter plot
        visualizer.plot_scatter(
            y_test_true,
            y_test_pred,
            save_path=os.path.join(args.save_dir, 'plots', f'{args.model}_scatter.png')
        )

        # Residuals
        visualizer.plot_residuals(
            y_test_true,
            y_test_pred,
            save_path=os.path.join(args.save_dir, 'plots', f'{args.model}_residuals.png')
        )

    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"Model saved to: {model_path}")
    print(f"Results saved to: {args.save_dir}")
    print("="*80)


if __name__ == '__main__':
    main()
