"""
Inference Script for Paper-Compliant Context-Aware Dynamic Ensemble.

This script provides:
1. Single series prediction
2. Batch prediction on test set
3. Weight analysis and visualization
4. Comparison with individual base models
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.models import PaperCompliantEnsemble, NonTrainableBaseModels


class M4Predictor:
    """
    Predictor class for M4 dataset inference.
    """
    
    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        Args:
            model_path: Path to saved model checkpoint
            device: Device to use for inference
        """
        self.device = device
        
        # Load checkpoint
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # Get args from checkpoint
        args = checkpoint['args']
        
        # Create model
        self.model = PaperCompliantEnsemble(
            num_time_features=4,
            num_static_features=2,
            error_history_length=args['error_history_length'],
            context_hidden_dim=args['context_hidden_dim'],
            tree_depth=args['tree_depth'],
            seasonal_period=args['seasonal_period'],
            history_length=args['history_len'],
            lstm_layers=1,
            use_projection=True,
            projection_dim=args['projection_dim']
        ).to(device)
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Store config
        self.history_len = args['history_len']
        self.seasonal_period = args['seasonal_period']
        
        print(f"Model loaded successfully!")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Val Loss: {checkpoint['val_loss']:.6f}")
        print(f"  Base models: {self.model.get_model_names()}")
    
    def predict_single(self, history: np.ndarray, 
                       time_idx: int = 0, 
                       series_idx: int = 0,
                       normalize: bool = True,
                       reset_history: bool = True) -> dict:
        """
        Predict next value for a single time series.
        
        Args:
            history: Historical values, shape (seq_len,)
            time_idx: Time index for temporal encoding
            series_idx: Series index for static features
            normalize: Whether input is normalized
            
        Returns:
            Dictionary with prediction, weights, and base model predictions
        """
        # Ensure history length
        if len(history) < self.history_len:
            raise ValueError(f"History must have at least {self.history_len} values")
        
        history = history[-self.history_len:]
        
        # Ensure float32
        history = np.array(history, dtype=np.float32)
        
        # Convert to tensor
        history_tensor = torch.tensor(history, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Create features
        hour_of_day = time_idx % 24
        day_of_week = (time_idx // 24) % 7
        
        time_features = torch.tensor([
            np.sin(2 * np.pi * hour_of_day / 24),
            np.cos(2 * np.pi * hour_of_day / 24),
            np.sin(2 * np.pi * day_of_week / 7),
            np.cos(2 * np.pi * day_of_week / 7)
        ], dtype=torch.float32).unsqueeze(0).to(self.device)
        
        static_features = torch.tensor([
            np.sin(2 * np.pi * series_idx / 1000),
            np.cos(2 * np.pi * series_idx / 1000)
        ], dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Expand time features
        context_seq_len = 10
        time_features_seq = time_features.unsqueeze(1).expand(-1, context_seq_len, -1)
        
        # Initialize error history only if requested. When calling
        # predict_single from a rolling series loop we DON'T want to reset the
        # manager every step because that would zero-out past errors and make
        # weights constant. The caller (predict_series) initializes history
        # once and then updates it after each prediction.
        if reset_history:
            self.model.reset_history()
            self.model.init_error_history(1, self.device)
        
        # Forward pass
        with torch.no_grad():
            final_pred, base_preds, weights = self.model(
                history_tensor, time_features_seq, static_features
            )
        
        return {
            'prediction': final_pred.squeeze().cpu().item(),
            'weights': weights.squeeze().cpu().numpy(),
            'base_predictions': base_preds.squeeze().cpu().numpy(),
            'model_names': self.model.get_model_names()
        }
    
    def predict_series(self, series: np.ndarray, 
                       start_idx: int = None,
                       series_idx: int = 0) -> dict:
        """
        Make rolling predictions for an entire series.
        
        Args:
            series: Full time series
            start_idx: Starting index for predictions (default: history_len)
            series_idx: Series index for static features
            
        Returns:
            Dictionary with predictions, actuals, weights over time
        """
        if start_idx is None:
            start_idx = self.history_len
        
        # Ensure float type
        series = np.array(series, dtype=np.float64)
        
        # Normalize series
        mean = series.mean()
        std = series.std() + 1e-8
        series_norm = (series - mean) / std
        
        predictions = []
        actuals = []
        all_weights = []
        all_base_preds = []
        
        # Reset error history
        self.model.reset_history()
        self.model.init_error_history(1, self.device)
        
        for t in range(start_idx, len(series)):
            history = series_norm[t - self.history_len:t]
            
            # Do not reset history inside predict_single when running a
            # rolling forecast — keep the error history manager state.
            result = self.predict_single(
                history,
                time_idx=t,
                series_idx=series_idx,
                normalize=False,  # Already normalized
                reset_history=False
            )
            
            # Denormalize prediction
            pred_denorm = result['prediction'] * std + mean
            predictions.append(pred_denorm)
            actuals.append(series[t])
            all_weights.append(result['weights'])
            
            # Denormalize base predictions
            base_denorm = result['base_predictions'] * std + mean
            all_base_preds.append(base_denorm)
            
            # Update error history with actual (for online learning simulation)
            if t < len(series) - 1:
                y_true = torch.tensor([series_norm[t]], dtype=torch.float32).to(self.device)
                base_preds_tensor = torch.tensor(
                    result['base_predictions'], dtype=torch.float32
                ).unsqueeze(0).to(self.device)
                self.model.error_history_manager.update(y_true, base_preds_tensor)
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        all_weights = np.array(all_weights)
        all_base_preds = np.array(all_base_preds)
        
        # Compute metrics
        mse = np.mean((predictions - actuals) ** 2)
        mae = np.mean(np.abs(predictions - actuals))
        rmse = np.sqrt(mse)
        
        # MAPE (avoid division by zero)
        mape = np.mean(np.abs((actuals - predictions) / (np.abs(actuals) + 1e-8))) * 100
        
        return {
            'predictions': predictions,
            'actuals': actuals,
            'weights': all_weights,
            'base_predictions': all_base_preds,
            'model_names': self.model.get_model_names(),
            'metrics': {
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'mape': mape
            }
        }
    
    def evaluate_test_set(self, test_path: str, train_path: str = None) -> dict:
        """
        Evaluate on M4 test set.
        
        M4 test format: Each row is a series, columns are forecast horizons.
        We need training data to get history for prediction.
        
        Args:
            test_path: Path to test CSV
            train_path: Path to train CSV (for history)
            
        Returns:
            Evaluation metrics
        """
        print(f"Loading test data from {test_path}...")
        test_df = pd.read_csv(test_path)
        
        if train_path:
            print(f"Loading train data from {train_path}...")
            train_df = pd.read_csv(train_path)
        else:
            raise ValueError("train_path required for M4 evaluation")
        
        all_predictions = []
        all_actuals = []
        all_smape = []
        
        for idx in tqdm(range(len(test_df)), desc="Evaluating"):
            series_id = test_df.iloc[idx, 0]
            test_values = test_df.iloc[idx, 1:].dropna().values
            
            # Get corresponding training series
            train_row = train_df[train_df.iloc[:, 0] == series_id]
            if len(train_row) == 0:
                continue
            
            train_values = train_row.iloc[0, 1:].dropna().values
            
            # Skip if not enough history
            if len(train_values) < self.history_len:
                continue
            
            # Normalize using training data stats
            mean = train_values.mean()
            std = train_values.std() + 1e-8
            
            # Get history (last history_len values from training)
            history = (train_values[-self.history_len:] - mean) / std
            
            # Reset error history for this series
            self.model.reset_history()
            self.model.init_error_history(1, self.device)
            
            # Predict each horizon
            series_preds = []
            current_history = list(history)
            
            for h, actual in enumerate(test_values):
                result = self.predict_single(
                    np.array(current_history),
                    time_idx=len(train_values) + h,
                    series_idx=idx,
                    normalize=False
                )
                
                # Denormalize
                pred = result['prediction'] * std + mean
                series_preds.append(pred)
                
                # Update history with actual (normalized)
                actual_norm = (actual - mean) / std
                current_history.append(actual_norm)
                current_history = current_history[-self.history_len:]
                
                # Update error history
                y_true = torch.tensor([actual_norm], dtype=torch.float32).to(self.device)
                base_preds_tensor = torch.tensor(
                    result['base_predictions'], dtype=torch.float32
                ).unsqueeze(0).to(self.device)
                self.model.error_history_manager.update(y_true, base_preds_tensor)
            
            series_preds = np.array(series_preds)
            
            # Compute sMAPE for this series
            smape = 200 * np.mean(
                np.abs(test_values - series_preds) / 
                (np.abs(test_values) + np.abs(series_preds) + 1e-8)
            )
            all_smape.append(smape)
            
            all_predictions.extend(series_preds)
            all_actuals.extend(test_values)
        
        all_predictions = np.array(all_predictions)
        all_actuals = np.array(all_actuals)
        
        # Overall metrics
        mse = np.mean((all_predictions - all_actuals) ** 2)
        mae = np.mean(np.abs(all_predictions - all_actuals))
        rmse = np.sqrt(mse)
        smape = np.mean(all_smape)
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'smape': smape,
            'num_series': len(all_smape),
            'num_predictions': len(all_predictions)
        }


def plot_prediction(result: dict, save_path: str = None, title: str = None):
    """Plot predictions vs actuals with weight analysis."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Plot 1: Predictions vs Actuals
    ax1 = axes[0]
    ax1.plot(result['actuals'], label='Actual', alpha=0.8)
    ax1.plot(result['predictions'], label='Ensemble', alpha=0.8)
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Value')
    ax1.set_title(title or 'Ensemble Predictions vs Actuals')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Dynamic Weights over Time
    ax2 = axes[1]
    weights = result['weights']
    for i, name in enumerate(result['model_names']):
        ax2.plot(weights[:, i], label=name, alpha=0.8)
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Weight')
    ax2.set_title('Dynamic Weights Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    # Plot 3: Base Model Predictions
    ax3 = axes[2]
    ax3.plot(result['actuals'], label='Actual', color='black', linewidth=2)
    base_preds = result['base_predictions']
    for i, name in enumerate(result['model_names']):
        ax3.plot(base_preds[:, i], label=name, alpha=0.6, linestyle='--')
    ax3.plot(result['predictions'], label='Ensemble', color='red', linewidth=2)
    ax3.set_xlabel('Time')
    ax3.set_ylabel('Value')
    ax3.set_title('Base Model Predictions vs Ensemble')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_weight_heatmap(result: dict, save_path: str = None):
    """Plot weight distribution as heatmap."""
    weights = result['weights']
    
    fig, ax = plt.subplots(figsize=(12, 4))
    
    im = ax.imshow(weights.T, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    
    ax.set_yticks(range(len(result['model_names'])))
    ax.set_yticklabels(result['model_names'])
    ax.set_xlabel('Time')
    ax.set_ylabel('Base Model')
    ax.set_title('Dynamic Weight Heatmap')
    
    plt.colorbar(im, ax=ax, label='Weight')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved heatmap to {save_path}")
    
    plt.show()


def compare_with_baselines(result: dict):
    """Compare ensemble with individual base models."""
    actuals = result['actuals']
    ensemble_preds = result['predictions']
    base_preds = result['base_predictions']
    model_names = result['model_names']
    
    print("\n" + "="*60)
    print("COMPARISON: Ensemble vs Individual Base Models")
    print("="*60)
    
    # Ensemble metrics
    ensemble_rmse = np.sqrt(np.mean((ensemble_preds - actuals) ** 2))
    ensemble_mae = np.mean(np.abs(ensemble_preds - actuals))
    
    print(f"\n{'Model':<20} {'RMSE':>12} {'MAE':>12} {'Improvement':>12}")
    print("-" * 60)
    print(f"{'Ensemble':<20} {ensemble_rmse:>12.4f} {ensemble_mae:>12.4f} {'--':>12}")
    
    for i, name in enumerate(model_names):
        base_rmse = np.sqrt(np.mean((base_preds[:, i] - actuals) ** 2))
        base_mae = np.mean(np.abs(base_preds[:, i] - actuals))
        improvement = (base_rmse - ensemble_rmse) / base_rmse * 100
        
        print(f"{name:<20} {base_rmse:>12.4f} {base_mae:>12.4f} {improvement:>11.1f}%")
    
    print("-" * 60)
    
    # Weight statistics
    weights = result['weights']
    print(f"\nWeight Statistics:")
    print(f"{'Model':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print("-" * 60)
    for i, name in enumerate(model_names):
        w = weights[:, i]
        print(f"{name:<20} {w.mean():>10.4f} {w.std():>10.4f} {w.min():>10.4f} {w.max():>10.4f}")


def main():
    parser = argparse.ArgumentParser(description='Inference for Paper-Compliant Ensemble')
    
    parser.add_argument('--model_path', type=str, default='best_model.pt',
                        help='Path to saved model')
    parser.add_argument('--train_path', type=str, default='data/m4/Hourly-train.csv',
                        help='Path to training data')
    parser.add_argument('--test_path', type=str, default='data/m4/Hourly-test.csv',
                        help='Path to test data')
    parser.add_argument('--mode', type=str, choices=['single', 'series', 'test'], 
                        default='series', help='Inference mode')
    parser.add_argument('--series_idx', type=int, default=0,
                        help='Series index for single/series mode')
    parser.add_argument('--device', type=str, 
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    # Load predictor
    predictor = M4Predictor(args.model_path, args.device)
    
    if args.mode == 'test':
        # Evaluate on full test set
        print("\nEvaluating on M4 test set...")
        metrics = predictor.evaluate_test_set(args.test_path, args.train_path)
        
        print("\n" + "="*60)
        print("M4 HOURLY TEST SET RESULTS")
        print("="*60)
        print(f"Number of series: {metrics['num_series']}")
        print(f"Number of predictions: {metrics['num_predictions']}")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"MAE: {metrics['mae']:.4f}")
        print(f"sMAPE: {metrics['smape']:.2f}%")
        
    elif args.mode == 'series':
        # Load a series from training data
        print(f"\nLoading series {args.series_idx} for prediction...")
        train_df = pd.read_csv(args.train_path)
        
        series = train_df.iloc[args.series_idx, 1:].dropna().values
        series_id = train_df.iloc[args.series_idx, 0]
        
        print(f"Series ID: {series_id}")
        print(f"Series length: {len(series)}")
        
        # Guard: user passed a test CSV or too-short series. The predictor
        # requires at least `history_len` points to run rolling predictions.
        if len(series) <= predictor.history_len:
            print('\nERROR: Series is too short for rolling inference.')
            print(f"  Series length = {len(series)}, required history_len = {predictor.history_len}")
            print("  Hint: pass the training CSV (with full history) via --train_path, not the test CSV.")
            print("  Or choose a different --series_idx that has >= history_len points.")
            return
        # Make predictions
        result = predictor.predict_series(series, series_idx=args.series_idx)
        
        # Print metrics
        print(f"\nMetrics:")
        print(f"  RMSE: {result['metrics']['rmse']:.4f}")
        print(f"  MAE: {result['metrics']['mae']:.4f}")
        print(f"  MAPE: {result['metrics']['mape']:.2f}%")
        
        # Compare with baselines
        compare_with_baselines(result)
        
        # Plot results
        plot_prediction(result, f'inference_series_{args.series_idx}.png',
                       f'Series {series_id} - Ensemble Predictions')
        plot_weight_heatmap(result, f'inference_weights_{args.series_idx}.png')
        
    elif args.mode == 'single':
        # Single prediction demo
        print("\nSingle prediction demo...")
        train_df = pd.read_csv(args.train_path)
        
        series = train_df.iloc[args.series_idx, 1:].dropna().values
        mean, std = series.mean(), series.std() + 1e-8
        
        # Use last history_len values
        history = (series[-predictor.history_len:] - mean) / std
        
        result = predictor.predict_single(history, time_idx=len(series), 
                                          series_idx=args.series_idx)
        
        # Denormalize
        pred = result['prediction'] * std + mean
        base_preds = result['base_predictions'] * std + mean
        
        print(f"\nPrediction: {pred:.4f}")
        print(f"Weights: {result['weights']}")
        print(f"\nBase Model Predictions:")
        for name, bp in zip(result['model_names'], base_preds):
            print(f"  {name}: {bp:.4f}")


if __name__ == '__main__':
    main()

