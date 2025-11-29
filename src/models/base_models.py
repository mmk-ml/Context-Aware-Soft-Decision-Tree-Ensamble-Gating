"""
Base Models for Time Series Forecasting Ensemble.

This module contains:
1. NonTrainableBaseModels - Statistical baseline models (Naive, Seasonal Naive, Mean, Drift)
2. BaseModelCollection - Trainable neural network base models (LSTM, GRU, MLP, TCN, Linear)
3. HybridBaseModels - Combination of both approaches

Performance Comparison (Example):
    Model                        RMSE          MAE  Improvement
    ------------------------------------------------------------
    Ensemble                1160.9895     933.7460           --
    Naive                   1423.3855    1235.5092        18.4%
    Seasonal_Naive          2378.1097    1872.7761        51.2%
    Mean                    5619.7258    4911.8040        79.3%
    Drift                   1452.8776    1259.4277        20.1%
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional, Tuple


# ==============================================================================
# NON-TRAINABLE BASE MODELS (Statistical Methods)
# ==============================================================================

class NonTrainableBaseModels(nn.Module):
    """
    Non-trainable statistical base models for time series forecasting.
    
    These models follow the paper's approach where base models are simple
    statistical methods that don't require gradient-based training.
    
    Models included:
        1. Naive: y_hat = y_{t-1} (last observation)
        2. Seasonal Naive: y_hat = y_{t-seasonal_period}
        3. Mean: y_hat = mean(history)
        4. Drift: y_hat = y_{t-1} + (y_{t-1} - y_{t-n}) / (n-1)
    
    Note: All predictions are detached from the computation graph,
    so gradients do NOT flow through these models.
    """
    
    def __init__(self, seasonal_period: int = 24, history_length: int = 10):
        """
        Initialize non-trainable base models.
        
        Args:
            seasonal_period: Period for seasonal naive model (e.g., 24 for hourly data)
            history_length: Number of historical observations to use for mean/drift
        """
        super().__init__()
        self.seasonal_period = seasonal_period
        self.history_length = history_length
        self.num_models = 4  # Naive, Seasonal Naive, Mean, Drift
        
        # Model names for reference
        self._model_names = ['Naive', 'Seasonal_Naive', 'Mean', 'Drift']
    
    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """
        Generate predictions from all base models.
        
        Args:
            history: Historical time series values.
                     Shape: (batch_size, seq_len) or (batch_size, seq_len, 1)
        
        Returns:
            predictions: Base model predictions (detached, no gradient).
                        Shape: (batch_size, 4)
        """
        # Handle 3D input
        if history.dim() == 3:
            history = history.squeeze(-1)
        
        batch_size = history.size(0)
        seq_len = history.size(1)
        device = history.device
        
        predictions = torch.zeros(batch_size, self.num_models, device=device)
        
        # 1. Naive: Last observation
        predictions[:, 0] = history[:, -1]
        
        # 2. Seasonal Naive: Value from one season ago
        if seq_len >= self.seasonal_period:
            predictions[:, 1] = history[:, -self.seasonal_period]
        else:
            # Fallback to naive if not enough history
            predictions[:, 1] = history[:, -1]
        
        # 3. Mean: Average of history
        hist_len = min(self.history_length, seq_len)
        predictions[:, 2] = history[:, -hist_len:].mean(dim=1)
        
        # 4. Drift: Linear extrapolation
        # drift = y_{t-1} + (y_{t-1} - y_{t-n}) / (n-1)
        n = min(self.history_length, seq_len)
        if n > 1:
            drift_slope = (history[:, -1] - history[:, -n]) / (n - 1)
            predictions[:, 3] = history[:, -1] + drift_slope
        else:
            predictions[:, 3] = history[:, -1]
        
        # CRITICAL: Detach predictions so no gradient flows through base models
        return predictions.detach()
    
    def get_model_names(self) -> List[str]:
        """Return list of model names."""
        return self._model_names.copy()
    
    def predict_individual(self, history: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get individual predictions from each model.
        
        Args:
            history: Historical values. Shape: (batch_size, seq_len)
            
        Returns:
            Dictionary mapping model names to predictions
        """
        preds = self.forward(history)
        return {
            name: preds[:, i] 
            for i, name in enumerate(self._model_names)
        }


# ==============================================================================
# TRAINABLE BASE MODELS (Neural Networks)
# ==============================================================================

class BaseModelCollection(nn.Module):
    """
    Compatibility wrapper for base model collection.

    The original repository contained multiple trainable neural base models
    (LSTM, GRU, MLP, TCN, Linear). In the current workflow those neural base
    models are not used. To avoid breaking imports elsewhere while removing
    the neural implementations, this lightweight wrapper delegates to the
    non-trainable statistical base models (Naive, Seasonal_Naive, Mean, Drift).

    This preserves the external API expected by other modules: `forward`,
    `num_models`, and `get_model_names`.
    """

    def __init__(self, input_dim: int, seq_len: int, model_configs: List[Dict] = None):
        super().__init__()
        # Use the statistical models as the single source of base predictors
        # history_length uses seq_len to mimic previous behaviour where
        # history length was configurable.
        self._stat = NonTrainableBaseModels(seasonal_period=24, history_length=seq_len)
        self.num_models = self._stat.num_models
        self._model_names = self._stat.get_model_names()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward to statistical base models.

        Accepts either raw history (batch, seq_len) or feature tensors
        (batch, seq_len, input_dim). If a 3D tensor is provided we assume the
        value series is in the first feature channel.
        """
        # Accept history as (batch, seq_len) or (batch, seq_len, 1) or
        # feature tensors (batch, seq_len, input_dim)
        if x.dim() == 3:
            # If single feature, squeeze; otherwise take first feature
            if x.size(2) == 1:
                history = x.squeeze(-1)
            else:
                history = x[:, :, 0]
        else:
            history = x

        return self._stat(history)

    def get_model_names(self) -> List[str]:
        return self._model_names.copy()

    def predict_individual(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        preds = self.forward(x)
        return {name: preds[:, i] for i, name in enumerate(self._model_names)}


# ==============================================================================
# HYBRID BASE MODELS (Statistical + Neural Network)
# ==============================================================================

class HybridBaseModels(nn.Module):
    """
    Hybrid base model collection combining statistical and neural network models.
    
    This allows using both simple statistical baselines (like Naive, Seasonal Naive)
    alongside trainable neural network models in the same ensemble.
    
    Configuration:
        - Statistical models: Always non-trainable (detached gradients)
        - Neural models: Trainable by default
    """
    
    def __init__(self, 
                 input_dim: int, 
                 seq_len: int,
                 seasonal_period: int = 24,
                 history_length: int = 10,
                 use_statistical: bool = True,
                 neural_configs: List[Dict] = None,
                 trainable_neural: bool = True):
        """
        Initialize hybrid base models.
        
        Args:
            input_dim: Input feature dimension for neural models
            seq_len: Sequence length
            seasonal_period: Period for seasonal naive model
            history_length: History length for statistical models
            use_statistical: Whether to include statistical models
            neural_configs: Configurations for neural network models
            trainable_neural: Whether neural models should be trainable
        """
        super().__init__()
        
        self.use_statistical = use_statistical
        self.trainable_neural = trainable_neural
        
        # Statistical models (non-trainable)
        if use_statistical:
            self.statistical_models = NonTrainableBaseModels(
                seasonal_period=seasonal_period,
                history_length=history_length
            )
            self._stat_names = self.statistical_models.get_model_names()
        else:
            self.statistical_models = None
            self._stat_names = []
        
        # Neural network models (optionally trainable)
        if neural_configs is not None and len(neural_configs) > 0:
            self.neural_models = BaseModelCollection(
                input_dim=input_dim,
                seq_len=seq_len,
                model_configs=neural_configs
            )
            self._neural_names = self.neural_models.get_model_names()
            
            # Optionally freeze neural models
            if not trainable_neural:
                for param in self.neural_models.parameters():
                    param.requires_grad = False
        else:
            self.neural_models = None
            self._neural_names = []
        
        # Calculate total number of models
        self.num_models = len(self._stat_names) + len(self._neural_names)
        
        if self.num_models == 0:
            raise ValueError("At least one base model must be configured")
    
    def forward(self, 
                history: torch.Tensor, 
                features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get predictions from all base models.
        
        Args:
            history: Raw time series history for statistical models.
                     Shape: (batch_size, seq_len) or (batch_size, seq_len, 1)
            features: Feature tensor for neural models.
                      Shape: (batch_size, seq_len, input_dim)
                      If None, uses history for neural models too.
        
        Returns:
            predictions: Combined predictions. Shape: (batch_size, num_models)
        """
        predictions = []
        
        # Statistical predictions (always detached)
        if self.statistical_models is not None:
            stat_preds = self.statistical_models(history)  # (batch, 4)
            predictions.append(stat_preds)
        
        # Neural predictions
        if self.neural_models is not None:
            if features is None:
                # Use history as features (expand if needed)
                if history.dim() == 2:
                    features = history.unsqueeze(-1)
                else:
                    features = history
            
            neural_preds = self.neural_models(features)  # (batch, num_neural)
            
            if not self.trainable_neural:
                neural_preds = neural_preds.detach()
            
            predictions.append(neural_preds)
        
        return torch.cat(predictions, dim=1)
    
    def get_model_names(self) -> List[str]:
        """Return list of all model names."""
        return self._stat_names + self._neural_names
    
    def get_statistical_predictions(self, history: torch.Tensor) -> torch.Tensor:
        """Get only statistical model predictions."""
        if self.statistical_models is not None:
            return self.statistical_models(history)
        return None
    
    def get_neural_predictions(self, features: torch.Tensor) -> torch.Tensor:
        """Get only neural model predictions."""
        if self.neural_models is not None:
            return self.neural_models(features)
        return None


# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def compute_base_model_metrics(predictions: torch.Tensor, 
                                actuals: torch.Tensor,
                                model_names: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Compute error metrics for each base model.
    
    Args:
        predictions: Model predictions. Shape: (num_samples, num_models)
        actuals: Actual values. Shape: (num_samples,) or (num_samples, 1)
        model_names: List of model names
        
    Returns:
        Dictionary mapping model names to their metrics (MSE, MAE, RMSE)
    """
    if actuals.dim() == 2:
        actuals = actuals.squeeze(-1)
    
    metrics = {}
    
    for i, name in enumerate(model_names):
        preds = predictions[:, i]
        errors = preds - actuals
        
        mse = (errors ** 2).mean().item()
        mae = errors.abs().mean().item()
        rmse = np.sqrt(mse)
        
        metrics[name] = {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse
        }
    
    return metrics


def print_base_model_comparison(ensemble_preds: torch.Tensor,
                                 base_preds: torch.Tensor,
                                 actuals: torch.Tensor,
                                 model_names: List[str]) -> None:
    """
    Print comparison table of ensemble vs base models.
    
    Example output:
        Model                        RMSE          MAE  Improvement
        ------------------------------------------------------------
        Ensemble                1160.9895     933.7460           --
        Naive                   1423.3855    1235.5092        18.4%
        Seasonal_Naive          2378.1097    1872.7761        51.2%
        Mean                    5619.7258    4911.8040        79.3%
        Drift                   1452.8776    1259.4277        20.1%
    """
    if actuals.dim() == 2:
        actuals = actuals.squeeze(-1)
    if ensemble_preds.dim() == 2:
        ensemble_preds = ensemble_preds.squeeze(-1)
    
    # Ensemble metrics
    ens_errors = ensemble_preds - actuals
    ens_rmse = np.sqrt((ens_errors ** 2).mean().item())
    ens_mae = ens_errors.abs().mean().item()
    
    print(f"\n{'Model':<20} {'RMSE':>12} {'MAE':>12} {'Improvement':>12}")
    print("-" * 60)
    print(f"{'Ensemble':<20} {ens_rmse:>12.4f} {ens_mae:>12.4f} {'--':>12}")
    
    for i, name in enumerate(model_names):
        preds = base_preds[:, i]
        errors = preds - actuals
        
        rmse = np.sqrt((errors ** 2).mean().item())
        mae = errors.abs().mean().item()
        improvement = (rmse - ens_rmse) / rmse * 100
        
        print(f"{name:<20} {rmse:>12.4f} {mae:>12.4f} {improvement:>11.1f}%")


# ------------------------------------------------------------------------------
# Backwards-compatible exports expected by `src.models.__init__`
# ------------------------------------------------------------------------------
def Naive(history: torch.Tensor) -> torch.Tensor:
    """Single-step naive predictor: returns last observation.

    Args:
        history: (batch, seq_len) or (batch, seq_len, 1)
    Returns:
        tensor (batch,) of predictions
    """
    if history.dim() == 3:
        history = history.squeeze(-1)
    return history[:, -1]


def SeasonalNaive(history: torch.Tensor, seasonal_period: int = 24) -> torch.Tensor:
    """Single-step seasonal naive predictor.

    If history is too short, falls back to naive.
    """
    if history.dim() == 3:
        history = history.squeeze(-1)
    seq_len = history.size(1)
    if seq_len >= seasonal_period:
        return history[:, -seasonal_period]
    return history[:, -1]


def Mean(history: torch.Tensor, history_length: int = 10) -> torch.Tensor:
    """Mean predictor over the last `history_length` steps."""
    if history.dim() == 3:
        history = history.squeeze(-1)
    hist_len = min(history_length, history.size(1))
    return history[:, -hist_len:].mean(dim=1)


def Drift(history: torch.Tensor, history_length: int = 10) -> torch.Tensor:
    """Drift predictor: linear extrapolation using first and last of window."""
    if history.dim() == 3:
        history = history.squeeze(-1)
    n = min(history_length, history.size(1))
    if n > 1:
        drift_slope = (history[:, -1] - history[:, -n]) / (n - 1)
        return history[:, -1] + drift_slope
    return history[:, -1]


class MultiStepNonTrainableBaseModels:
    """Produce multi-step forecasts from the non-trainable base models.

    This helper creates horizon-step predictions for each base model. The
    output shape is (batch, horizon, num_models) where num_models == 4
    (Naive, Seasonal_Naive, Mean, Drift).
    """
    def __init__(self, seasonal_period: int = 24, history_length: int = 10):
        self.seasonal_period = seasonal_period
        self.history_length = history_length
        self.num_models = 4

    def forecast(self, history: torch.Tensor, horizon: int) -> torch.Tensor:
        """Generate multi-step forecasts.

        Args:
            history: (batch, seq_len) or (batch, seq_len, 1)
            horizon: number of steps ahead to forecast

        Returns:
            Tensor of shape (batch, horizon, num_models)
        """
        if history.dim() == 3:
            history = history.squeeze(-1)

        batch_size, seq_len = history.size(0), history.size(1)

        # Pre-allocate
        out = torch.zeros(batch_size, horizon, self.num_models, device=history.device)

        # For multi-step naive: replicate last observation
        last = history[:, -1].unsqueeze(1)  # (batch,1)
        out[:, :, 0] = last.repeat(1, horizon)

        # Seasonal naive: take value at t - s - (h-1) if available, else fall back
        for h in range(horizon):
            idx = seq_len - self.seasonal_period - h
            if idx >= 0:
                out[:, h, 1] = history[:, idx]
            else:
                out[:, h, 1] = last.squeeze(1)

        # Mean: same value for all horizons (mean of last history_length)
        hist_len = min(self.history_length, seq_len)
        mean_val = history[:, -hist_len:].mean(dim=1, keepdim=True)  # (batch,1)
        out[:, :, 2] = mean_val.repeat(1, horizon)

        # Drift: extrapolate linearly for each horizon step
        if hist_len > 1:
            slope = (history[:, -1] - history[:, -hist_len]) / (hist_len - 1)
            # prediction at h steps: last + slope * (h+1)
            for h in range(horizon):
                out[:, h, 3] = history[:, -1] + slope * (h + 1)
        else:
            out[:, :, 3] = last.repeat(1, horizon)

        return out.detach()
