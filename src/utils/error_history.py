import torch
import numpy as np
from collections import deque

class ErrorHistoryManager:
    def __init__(self, num_base_models, history_length):
        """
        Manages the past squared errors of base models.
        
        Stores e_i(t-j)^2 = (y_{t-j} - y_hat^{(i)}_{t-j})^2 for each base model.
        
        Args:
            num_base_models (int): Number of base models (M).
            history_length (int): Number of past time steps to keep (k).
        """
        self.num_base_models = num_base_models
        self.history_length = history_length
        
        # Use deque for efficient FIFO operations
        # Each element in deque is a tensor of shape (num_base_models,)
        # representing squared errors at that time step
        self.error_history = deque(maxlen=history_length)
        
        # Initialize with zeros
        self._initialize_history()
        
    def _initialize_history(self):
        """Initialize error history with zeros."""
        for _ in range(self.history_length):
            self.error_history.append(torch.zeros(self.num_base_models))
            
    def update(self, y_true, base_model_preds):
        """
        Update error history with new squared errors.
        
        Args:
            y_true (torch.Tensor or float): True value at time t.
            base_model_preds (torch.Tensor): Predictions from base models.
                                             Shape: (num_base_models,)
        """
        if not isinstance(y_true, torch.Tensor):
            y_true = torch.tensor(y_true, dtype=torch.float32)
        if not isinstance(base_model_preds, torch.Tensor):
            base_model_preds = torch.tensor(base_model_preds, dtype=torch.float32)
            
        # Calculate squared errors: e_i(t)^2 = (y_t - y_hat^{(i)}_t)^2
        squared_errors = (y_true - base_model_preds) ** 2
        
        # Append to history (oldest will be automatically removed due to maxlen)
        self.error_history.append(squared_errors.detach())
        
    def get_error_features(self):
        """
        Get flattened error history as feature vector.
        
        Returns:
            torch.Tensor: Flattened error history.
                          Shape: (history_length * num_base_models,)
                          Order: [e_1(t-1)^2, ..., e_M(t-1)^2, e_1(t-2)^2, ..., e_M(t-k)^2]
        """
        # Stack all errors: shape (history_length, num_base_models)
        # Most recent first (reversed order)
        error_stack = torch.stack(list(reversed(self.error_history)))
        
        # Flatten: shape (history_length * num_base_models,)
        return error_stack.flatten()
    
    def get_error_sequence(self):
        """
        Get error history as a sequence (for LSTM input).
        
        Returns:
            torch.Tensor: Error history as sequence.
                          Shape: (history_length, num_base_models)
        """
        # Most recent first
        return torch.stack(list(reversed(self.error_history)))
    
    def reset(self):
        """Reset error history to zeros."""
        self.error_history.clear()
        self._initialize_history()


class BatchErrorHistoryManager:
    def __init__(self, batch_size, num_base_models, history_length):
        """
        Batch version of ErrorHistoryManager for parallel processing.
        
        Args:
            batch_size (int): Number of samples in batch.
            num_base_models (int): Number of base models (M).
            history_length (int): Number of past time steps to keep (k).
        """
        self.batch_size = batch_size
        self.num_base_models = num_base_models
        self.history_length = history_length
        
        # Shape: (batch_size, history_length, num_base_models)
        self.error_history = torch.zeros(batch_size, history_length, num_base_models)
        
    def update(self, y_true, base_model_preds):
        """
        Update error history with new squared errors.
        
        Args:
            y_true (torch.Tensor): True values. Shape: (batch_size,) or (batch_size, 1)
            base_model_preds (torch.Tensor): Predictions from base models.
                                             Shape: (batch_size, num_base_models)
        """
        y_true = y_true.view(-1, 1) if y_true.dim() == 1 else y_true
        
        # Calculate squared errors
        # Shape: (batch_size, num_base_models)
        squared_errors = (y_true - base_model_preds) ** 2
        
        # Shift history: remove oldest (index 0), add new at the end
        # Roll and replace the last position
        self.error_history = torch.roll(self.error_history, shifts=-1, dims=1)
        self.error_history[:, -1, :] = squared_errors.detach()
        
    def get_error_features(self):
        """
        Get flattened error history as feature vector.
        
        Returns:
            torch.Tensor: Flattened error history.
                          Shape: (batch_size, history_length * num_base_models)
        """
        # Flip to get most recent first, then flatten
        flipped = torch.flip(self.error_history, dims=[1])
        return flipped.view(self.batch_size, -1)
    
    def get_error_sequence(self):
        """
        Get error history as a sequence (for LSTM input).
        
        Returns:
            torch.Tensor: Error history as sequence.
                          Shape: (batch_size, history_length, num_base_models)
        """
        # Most recent first
        return torch.flip(self.error_history, dims=[1])
    
    def reset(self):
        """Reset error history to zeros."""
        self.error_history.zero_()
