import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftDecisionTree(nn.Module):
    def __init__(self, input_dim, output_dim, depth):
        """
        Soft Decision Tree for dynamic ensemble weighting.
        
        Args:
            input_dim (int): Dimension of the input context vector (s'_t).
            output_dim (int): Number of base models (M).
            depth (int): Depth of the tree.
        """
        super(SoftDecisionTree, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.depth = depth
        self.num_leaves = 2 ** depth
        self.num_internal_nodes = self.num_leaves - 1
        
        # Internal nodes (routers)
        # We use a single Linear layer to compute gating probabilities for all internal nodes.
        # Input: context vector -> Output: probability logits for each internal node
        self.routers = nn.Linear(input_dim, self.num_internal_nodes)
        
        # Leaf parameters (phi_l)
        # Each leaf learns a weight distribution over the base models.
        # Shape: (num_leaves, output_dim)
        self.leaves = nn.Parameter(torch.randn(self.num_leaves, output_dim))
        
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Context vector batch. Shape: (batch_size, input_dim)
            
        Returns:
            torch.Tensor: Dynamic weights for base models. Shape: (batch_size, output_dim)
        """
        batch_size = x.size(0)
        
        # 1. Compute routing probabilities for all internal nodes
        # sigmoid(x * d_n + b_n) gives the probability of moving to the right child
        # Shape: (batch_size, num_internal_nodes)
        routing_probs = torch.sigmoid(self.routers(x))
        
        # 2. Compute probability of reaching each leaf
        # We start with probability 1 at the root and split it down the tree
        path_probs = torch.ones(batch_size, 1, device=x.device)
        
        start_index = 0
        for i in range(self.depth):
            num_nodes_at_level = 2 ** i
            end_index = start_index + num_nodes_at_level
            
            # Get routing probabilities for the current level's nodes
            # Shape: (batch_size, num_nodes_at_level)
            level_routers = routing_probs[:, start_index:end_index]
            
            # Expand current path probabilities for the split
            # Shape: (batch_size, num_nodes_at_level, 1)
            current_probs_expanded = path_probs.unsqueeze(2)
            level_routers_expanded = level_routers.unsqueeze(2)
            
            # Calculate probabilities for left and right children
            # Left child prob = parent_prob * (1 - router_prob)
            # Right child prob = parent_prob * router_prob
            prob_left = current_probs_expanded * (1 - level_routers_expanded)
            prob_right = current_probs_expanded * level_routers_expanded
            
            # Concatenate to form the next level's probabilities
            # Shape: (batch_size, num_nodes_at_level, 2) -> (batch_size, 2 * num_nodes_at_level)
            path_probs = torch.cat([prob_left, prob_right], dim=2).view(batch_size, -1)
            
            start_index = end_index
            
        # Now path_probs holds the probability of reaching each leaf
        # Shape: (batch_size, num_leaves)
        leaf_probs = path_probs
        
        # 3. Compute final ensemble weights
        # We apply softmax to leaf parameters to ensure they are valid distributions (sum to 1)
        # Shape: (num_leaves, output_dim)
        leaf_weights = F.softmax(self.leaves, dim=1)
        
        # Weighted sum of leaf distributions
        # w_t = sum(p_l * phi_l)
        # (batch, num_leaves) x (num_leaves, output_dim) -> (batch, output_dim)
        output_weights = torch.matmul(leaf_probs, leaf_weights)
        
        return output_weights
