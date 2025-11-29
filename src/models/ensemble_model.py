import torch
import torch.nn as nn
from .context_extractor import ContextExtractorLSTM
from .soft_decision_tree import SoftDecisionTree
from .base_models import BaseModelCollection, NonTrainableBaseModels, HybridBaseModels
from ..utils.error_history import BatchErrorHistoryManager


class PaperCompliantEnsemble(nn.Module):
    """
    Paper-Compliant Context-Aware Dynamic Ensemble.
    
    This implementation follows the paper's gradient formula exactly:
        ∂L_t/∂W_ℓ = -e(t) · p_ℓ(s'_t) · (φ_ℓ - w_t)
    
    Key difference from EndToEndEnsemble:
    - Base models are NON-TRAINABLE (statistical methods)
    - Gradient flows ONLY to: SDT parameters + Context LSTM
    - Base model predictions are detached (no gradient)
    
    Architecture:
        History → NonTrainableBaseModels → [ŷ₁, ŷ₂, ŷ₃, ŷ₄] (Naive, Seasonal, Mean, Drift)
                                              ↓ (detached, no gradient)
        Context Features → LSTM → s_t → Q → s'_t → SDT → w_t
                                              ↓
        Final: ŷ = Σ(w_t * ŷᵢ)
        
        Loss backpropagates through: SDT → LSTM (NOT base models!)
    """
    
    def __init__(self,
                 num_time_features: int,
                 num_static_features: int,
                 error_history_length: int,
                 context_hidden_dim: int,
                 tree_depth: int,
                 seasonal_period: int = 24,
                 history_length: int = 10,
                 lstm_layers: int = 1,
                 use_projection: bool = True,
                 projection_dim: int = None):
        """
        Args:
            num_time_features (int): Dimension of time-dependent features (d_t).
            num_static_features (int): Dimension of static features (z).
            error_history_length (int): Number of past errors to use (k).
            context_hidden_dim (int): LSTM hidden dimension.
            tree_depth (int): SDT depth.
            seasonal_period (int): Period for seasonal naive (e.g., 24 for hourly).
            history_length (int): History for mean/drift models.
            lstm_layers (int): Number of LSTM layers.
            use_projection (bool): Use linear projection Q.
            projection_dim (int): Projection dimension.
        """
        super().__init__()
        
        # NON-TRAINABLE Base Models (Paper's approach)
        self.base_models = NonTrainableBaseModels(
            seasonal_period=seasonal_period,
            history_length=history_length
        )
        self.num_base_models = self.base_models.num_models  # 4
        
        # Store dimensions
        self.num_time_features = num_time_features
        self.num_static_features = num_static_features
        self.error_history_length = error_history_length
        
        # Context input: d_t + z + (k * M)
        self.context_input_dim = (
            num_time_features +
            num_static_features +
            error_history_length * self.num_base_models
        )
        
        # Error history manager
        self.error_history_manager = None
        
        # Context Extractor LSTM
        self.context_extractor = ContextExtractorLSTM(
            input_dim=self.context_input_dim,
            hidden_dim=context_hidden_dim,
            num_layers=lstm_layers,
            use_projection=use_projection,
            projection_dim=projection_dim
        )
        
        # Soft Decision Tree
        tree_input_dim = projection_dim if use_projection else context_hidden_dim
        self.soft_decision_tree = SoftDecisionTree(
            input_dim=tree_input_dim,
            output_dim=self.num_base_models,
            depth=tree_depth
        )
    
    def init_error_history(self, batch_size, device=None):
        """Initialize error history for a new batch."""
        self.error_history_manager = BatchErrorHistoryManager(
            batch_size=batch_size,
            num_base_models=self.num_base_models,
            history_length=self.error_history_length
        )
        if device is not None:
            self.error_history_manager.error_history = \
                self.error_history_manager.error_history.to(device)
    
    def _build_context_input(self, time_features, static_features):
        """Build context input x_t = [d_t; z; past_errors²]."""
        batch_size, seq_len, _ = time_features.shape
        
        error_features = self.error_history_manager.get_error_features()
        
        static_expanded = static_features.unsqueeze(1).expand(-1, seq_len, -1)
        error_expanded = error_features.unsqueeze(1).expand(-1, seq_len, -1)
        
        return torch.cat([time_features, static_expanded, error_expanded], dim=2)
    
    def forward(self, history, time_features, static_features):
        """
        Forward pass with non-trainable base models.
        
        Args:
            history (torch.Tensor): Raw time series history.
                                    Shape: (batch_size, seq_len) or (batch_size, seq_len, 1)
            time_features (torch.Tensor): Time-dependent context features.
                                          Shape: (batch_size, context_seq_len, num_time_features)
            static_features (torch.Tensor): Static context features.
                                            Shape: (batch_size, num_static_features)
        
        Returns:
            final_pred (torch.Tensor): Ensemble prediction. Shape: (batch_size, 1)
            base_preds (torch.Tensor): Base model predictions (detached). Shape: (batch_size, 4)
            weights (torch.Tensor): Dynamic weights. Shape: (batch_size, 4)
        """
        batch_size = history.size(0)
        device = history.device
        
        # Initialize error history if needed
        if self.error_history_manager is None:
            self.init_error_history(batch_size, device)
        
        # 1. Get base model predictions (NON-TRAINABLE, NO GRADIENT)
        # This is the key difference from EndToEndEnsemble!
        base_preds = self.base_models(history)  # Already detached inside
        
        # 2. Build context input
        context_input = self._build_context_input(time_features, static_features)
        
        # 3. Extract context vector (TRAINABLE)
        context_vector = self.context_extractor(context_input)
        
        # 4. Generate dynamic weights via SDT (TRAINABLE)
        weights = self.soft_decision_tree(context_vector)
        
        # 5. Weighted combination
        # Note: base_preds is detached, so gradient only flows through weights
        weighted_preds = weights * base_preds
        final_pred = torch.sum(weighted_preds, dim=1, keepdim=True)
        
        return final_pred, base_preds, weights
    
    def step(self, history, time_features, static_features, y_true=None):
        """Single step with optional error history update."""
        final_pred, base_preds, weights = self.forward(history, time_features, static_features)
        
        if y_true is not None:
            self.error_history_manager.update(y_true, base_preds)
            
        return final_pred, base_preds, weights
    
    def reset_history(self):
        """Reset error history."""
        if self.error_history_manager is not None:
            self.error_history_manager.reset()
    
    def get_model_names(self):
        """Get names of base models."""
        return self.base_models.get_model_names()
    
    def get_trainable_params(self):
        """Get only trainable parameters (excludes base models)."""
        # Base models have no parameters anyway, but this is explicit
        params = []
        params.extend(self.context_extractor.parameters())
        params.extend(self.soft_decision_tree.parameters())
        return params


class EndToEndEnsemble(nn.Module):
    """
    End-to-End Trainable Ensemble Model.
    
    All components (base models, context extractor, soft decision tree) are 
    differentiable and trained jointly. Gradients flow through the entire pipeline.
    
    Architecture:
        Input (x) → Base Models → [ŷ₁, ŷ₂, ..., ŷₘ]
                         ↓
        Context Features → LSTM → s_t → (Q) → s'_t → SDT → w_t
                         ↓
        Final: ŷ = Σ(w_t * ŷᵢ)
        
        Loss backpropagates through: SDT → LSTM → Base Models
    """
    
    def __init__(self,
                 input_dim,
                 seq_len,
                 num_time_features,
                 num_static_features,
                 error_history_length,
                 context_hidden_dim,
                 tree_depth,
                 model_configs=None,
                 lstm_layers=1,
                 use_projection=False,
                 projection_dim=None):
        """
        Args:
            input_dim (int): Input feature dimension for base models.
            seq_len (int): Sequence length for base models.
            num_time_features (int): Dimension of time-dependent context features (d_t).
            num_static_features (int): Dimension of static context features (z).
            error_history_length (int): Number of past error steps (k).
            context_hidden_dim (int): LSTM hidden dimension.
            tree_depth (int): Soft Decision Tree depth.
            model_configs (list): Configuration for base models. None for default.
            lstm_layers (int): Number of LSTM layers.
            use_projection (bool): Use linear projection after LSTM.
            projection_dim (int): Projection dimension if use_projection=True.
        """
        super(EndToEndEnsemble, self).__init__()
        
        # 1. Differentiable Base Models
        self.base_models = BaseModelCollection(
            input_dim=input_dim,
            seq_len=seq_len,
            model_configs=model_configs
        )
        self.num_base_models = self.base_models.num_models
        
        # Store dimensions
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.num_time_features = num_time_features
        self.num_static_features = num_static_features
        self.error_history_length = error_history_length
        
        # Context input dimension: d_t + z + (k * M)
        self.context_input_dim = (
            num_time_features +
            num_static_features +
            error_history_length * self.num_base_models
        )
        
        # Error history manager
        self.error_history_manager = None
        
        # 2. Context Extractor LSTM
        self.context_extractor = ContextExtractorLSTM(
            input_dim=self.context_input_dim,
            hidden_dim=context_hidden_dim,
            num_layers=lstm_layers,
            use_projection=use_projection,
            projection_dim=projection_dim
        )
        
        # 3. Soft Decision Tree
        tree_input_dim = projection_dim if use_projection else context_hidden_dim
        self.soft_decision_tree = SoftDecisionTree(
            input_dim=tree_input_dim,
            output_dim=self.num_base_models,
            depth=tree_depth
        )
        
    def init_error_history(self, batch_size, device=None):
        """Initialize error history for a new batch."""
        self.error_history_manager = BatchErrorHistoryManager(
            batch_size=batch_size,
            num_base_models=self.num_base_models,
            history_length=self.error_history_length
        )
        if device is not None:
            self.error_history_manager.error_history = \
                self.error_history_manager.error_history.to(device)
    
    def _build_context_input(self, time_features, static_features):
        """Build context input vector x_t = [d_t; z; past_errors]."""
        batch_size, seq_len, _ = time_features.shape
        
        error_features = self.error_history_manager.get_error_features()
        
        static_expanded = static_features.unsqueeze(1).expand(-1, seq_len, -1)
        error_expanded = error_features.unsqueeze(1).expand(-1, seq_len, -1)
        
        return torch.cat([time_features, static_expanded, error_expanded], dim=2)
    
    def forward(self, x, time_features, static_features):
        """
        End-to-end forward pass.
        
        Args:
            x (torch.Tensor): Input for base models. Shape: (batch_size, seq_len, input_dim)
            time_features (torch.Tensor): Time-dependent context features.
                                          Shape: (batch_size, context_seq_len, num_time_features)
            static_features (torch.Tensor): Static context features.
                                            Shape: (batch_size, num_static_features)
        
        Returns:
            final_pred (torch.Tensor): Ensemble prediction. Shape: (batch_size, 1)
            base_preds (torch.Tensor): Base model predictions. Shape: (batch_size, num_models)
            weights (torch.Tensor): Dynamic weights. Shape: (batch_size, num_models)
        """
        batch_size = x.size(0)
        device = x.device
        
        # Initialize error history if needed
        if self.error_history_manager is None:
            self.init_error_history(batch_size, device)
        
        # 1. Get predictions from all base models (differentiable)
        # Gradients will flow back through base models!
        base_preds = self.base_models(x)  # (batch_size, num_models)
        
        # 2. Build context input
        context_input = self._build_context_input(time_features, static_features)
        
        # 3. Extract context vector
        context_vector = self.context_extractor(context_input)
        
        # 4. Generate dynamic weights via Soft Decision Tree
        weights = self.soft_decision_tree(context_vector)
        
        # 5. Weighted combination
        weighted_preds = weights * base_preds
        final_pred = torch.sum(weighted_preds, dim=1, keepdim=True)
        
        return final_pred, base_preds, weights
    
    def step(self, x, time_features, static_features, y_true=None):
        """
        Single step forward with optional error history update.
        
        Args:
            x: Input for base models.
            time_features: Time-dependent context features.
            static_features: Static context features.
            y_true: True value for error history update (optional).
            
        Returns:
            final_pred, base_preds, weights
        """
        final_pred, base_preds, weights = self.forward(x, time_features, static_features)
        
        if y_true is not None:
            self.error_history_manager.update(y_true, base_preds.detach())
            
        return final_pred, base_preds, weights
    
    def reset_history(self):
        """Reset error history."""
        if self.error_history_manager is not None:
            self.error_history_manager.reset()
            
    def get_model_names(self):
        """Get names of base models."""
        return self.base_models.get_model_names()


class ContextAwareDynamicEnsemble(nn.Module):
    def __init__(self, 
                 num_base_models, 
                 num_time_features,
                 num_static_features,
                 error_history_length,
                 context_hidden_dim, 
                 tree_depth, 
                 lstm_layers=1, 
                 use_projection=False, 
                 projection_dim=None):
        """
        Context-Aware Dynamic Ensemble (CADE) model.
        
        Combines Context Extractor LSTM and Soft Decision Tree to produce 
        dynamic weights for base model predictions.
        
        Architecture:
            x_t = [d_t; z; e^{1:M}_{(t-1)^2}, ..., e^{1:M}_{(t-k)^2}]
            s_t = LSTM(x_t, s_{t-1})
            s'_t = Q * s_t  (optional projection)
            w_t = SoftDecisionTree(s'_t)
            y_hat_t = w_t^T * y_hat_base
        
        Args:
            num_base_models (int): Number of base models (M).
            num_time_features (int): Dimension of time-dependent features (d_t).
            num_static_features (int): Dimension of static features (z).
            error_history_length (int): Number of past error steps to keep (k).
            context_hidden_dim (int): Hidden dimension of the LSTM.
            tree_depth (int): Depth of the Soft Decision Tree.
            lstm_layers (int): Number of LSTM layers.
            use_projection (bool): Whether to use a linear projection after LSTM.
            projection_dim (int): Dimension of the projected context vector.
        """
        super(ContextAwareDynamicEnsemble, self).__init__()
        
        self.num_base_models = num_base_models
        self.num_time_features = num_time_features
        self.num_static_features = num_static_features
        self.error_history_length = error_history_length
        
        # Calculate total input dimension for LSTM
        # x_t = [d_t; z; e^{1:M}_{(t-1)^2}, ..., e^{1:M}_{(t-k)^2}]
        # dim(x_t) = num_time_features + num_static_features + (error_history_length * num_base_models)
        self.context_input_dim = (
            num_time_features + 
            num_static_features + 
            error_history_length * num_base_models
        )
        
        # Error History Manager (will be initialized per batch)
        self.error_history_manager = None
        
        # 1. Context Extractor
        self.context_extractor = ContextExtractorLSTM(
            input_dim=self.context_input_dim,
            hidden_dim=context_hidden_dim,
            num_layers=lstm_layers,
            use_projection=use_projection,
            projection_dim=projection_dim
        )
        
        # Determine input dimension for the tree
        # If projection is used, it's projection_dim, otherwise it's hidden_dim
        tree_input_dim = projection_dim if use_projection else context_hidden_dim
        
        # 2. Soft Decision Tree
        self.soft_decision_tree = SoftDecisionTree(
            input_dim=tree_input_dim,
            output_dim=num_base_models,
            depth=tree_depth
        )
    
    def init_error_history(self, batch_size, device=None):
        """
        Initialize error history manager for a new batch.
        
        Args:
            batch_size (int): Size of the batch.
            device: torch device to use.
        """
        self.error_history_manager = BatchErrorHistoryManager(
            batch_size=batch_size,
            num_base_models=self.num_base_models,
            history_length=self.error_history_length
        )
        if device is not None:
            self.error_history_manager.error_history = \
                self.error_history_manager.error_history.to(device)
    
    def update_error_history(self, y_true, base_model_preds):
        """
        Update error history after observing true value.
        
        Args:
            y_true (torch.Tensor): True values. Shape: (batch_size,) or (batch_size, 1)
            base_model_preds (torch.Tensor): Base model predictions. Shape: (batch_size, num_base_models)
        """
        if self.error_history_manager is None:
            raise RuntimeError("Error history not initialized. Call init_error_history first.")
        self.error_history_manager.update(y_true, base_model_preds)
    
    def _build_context_input(self, time_features, static_features):
        """
        Build the input vector x_t = [d_t; z; past_errors].
        
        Args:
            time_features (torch.Tensor): Time-dependent features (d_t).
                                          Shape: (batch_size, seq_len, num_time_features)
            static_features (torch.Tensor): Static features (z).
                                            Shape: (batch_size, num_static_features)
                                            
        Returns:
            torch.Tensor: Combined context input. Shape: (batch_size, seq_len, context_input_dim)
        """
        batch_size, seq_len, _ = time_features.shape
        
        # Get error features: shape (batch_size, error_history_length * num_base_models)
        error_features = self.error_history_manager.get_error_features()
        
        # Expand static features to match sequence length
        # (batch_size, num_static_features) -> (batch_size, seq_len, num_static_features)
        static_expanded = static_features.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Expand error features to match sequence length
        # (batch_size, error_dim) -> (batch_size, seq_len, error_dim)
        error_expanded = error_features.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Concatenate: [d_t; z; past_errors]
        context_input = torch.cat([time_features, static_expanded, error_expanded], dim=2)
        
        return context_input
        
    def forward(self, time_features, static_features, base_model_preds):
        """
        Forward pass of the ensemble model.
        
        Args:
            time_features (torch.Tensor): Time-dependent features (d_t).
                                          Shape: (batch_size, seq_len, num_time_features)
            static_features (torch.Tensor): Static features (z).
                                            Shape: (batch_size, num_static_features)
            base_model_preds (torch.Tensor): Predictions from base models for the current step.
                                             Shape: (batch_size, num_base_models)
                                             
        Returns:
            final_pred (torch.Tensor): Ensemble prediction. Shape: (batch_size, 1)
            weights (torch.Tensor): Dynamic weights used. Shape: (batch_size, num_base_models)
        """
        # Initialize error history if not already done
        batch_size = time_features.size(0)
        if self.error_history_manager is None:
            self.init_error_history(batch_size, device=time_features.device)
        
        # 1. Build context input: x_t = [d_t; z; past_errors]
        context_input = self._build_context_input(time_features, static_features)
        
        # 2. Extract context vector (s_t or s'_t)
        context_vector = self.context_extractor(context_input)
        
        # 3. Generate dynamic weights using Soft Decision Tree (w_t)
        # weights shape: (batch_size, num_base_models)
        weights = self.soft_decision_tree(context_vector)
        
        # 4. Combine predictions: y_hat_t = w_t^T * y_hat_base
        # Element-wise multiplication
        weighted_preds = weights * base_model_preds
        
        # Sum across the models dimension (dim=1)
        final_pred = torch.sum(weighted_preds, dim=1, keepdim=True)
        
        return final_pred, weights
    
    def step(self, time_features, static_features, base_model_preds, y_true=None):
        """
        Single time step forward pass with optional error history update.
        
        Use this method during inference or training loop where you process
        one time step at a time and want to maintain error history.
        
        Args:
            time_features (torch.Tensor): Time-dependent features (d_t).
                                          Shape: (batch_size, seq_len, num_time_features)
            static_features (torch.Tensor): Static features (z).
                                            Shape: (batch_size, num_static_features)
            base_model_preds (torch.Tensor): Predictions from base models.
                                             Shape: (batch_size, num_base_models)
            y_true (torch.Tensor, optional): True value for updating error history.
                                             Shape: (batch_size,) or (batch_size, 1)
                                             If provided, error history will be updated.
                                             
        Returns:
            final_pred (torch.Tensor): Ensemble prediction. Shape: (batch_size, 1)
            weights (torch.Tensor): Dynamic weights used. Shape: (batch_size, num_base_models)
        """
        # Forward pass
        final_pred, weights = self.forward(time_features, static_features, base_model_preds)
        
        # Update error history if true value is provided
        if y_true is not None:
            self.update_error_history(y_true, base_model_preds)
            
        return final_pred, weights
    
    def reset_history(self):
        """Reset error history (call at the start of each new sequence/episode)."""
        if self.error_history_manager is not None:
            self.error_history_manager.reset()
