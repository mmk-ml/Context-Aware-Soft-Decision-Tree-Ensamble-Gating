import torch
import torch.nn as nn

class ContextExtractorLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1, use_projection=False, projection_dim=None):
        """
        Context Extractor using LSTM to model temporal dependencies.
        
        Args:
            input_dim (int): Dimension of the input vector x_t.
            hidden_dim (int): Dimension of the LSTM hidden state s_t.
            num_layers (int): Number of LSTM layers.
            use_projection (bool): Whether to use a linear projection layer after LSTM.
            projection_dim (int): Dimension of the projected context vector s'_t. Required if use_projection is True.
        """
        super(ContextExtractorLSTM, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_projection = use_projection
        
        # LSTM Layer
        # Input: (batch_size, seq_len, input_dim)
        # Output: (batch_size, seq_len, hidden_dim)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        
        # Optional Linear Projection Layer
        # s'_t = Q * s_t
        if self.use_projection:
            if projection_dim is None:
                raise ValueError("projection_dim must be provided if use_projection is True")
            self.projection = nn.Linear(hidden_dim, projection_dim)
        else:
            self.projection = None
            
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input features. Shape: (batch_size, seq_len, input_dim)
            
        Returns:
            torch.Tensor: Context vector s_t or s'_t. 
                          If returning the last step: Shape (batch_size, output_dim)
        """
        # LSTM forward pass
        # out shape: (batch_size, seq_len, hidden_dim)
        # h_n shape: (num_layers, batch_size, hidden_dim)
        # c_n shape: (num_layers, batch_size, hidden_dim)
        out, (h_n, c_n) = self.lstm(x)
        
        # We typically use the output of the last time step as the context for the current prediction
        # s_t = out[:, -1, :]
        last_step_output = out[:, -1, :]
        
        if self.use_projection:
            # s'_t = Q * s_t
            context_vector = self.projection(last_step_output)
        else:
            context_vector = last_step_output
            
        return context_vector
