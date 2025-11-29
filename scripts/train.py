"""
Training Script for Paper-Compliant Context-Aware Dynamic Ensemble.

This script implements the training procedure described in the paper:
- Non-trainable base models (Naive, Seasonal Naive, Mean, Drift)
- Gradient flows only to SDT + ContextExtractor LSTM
- M4 Competition Hourly dataset
- Online/sequential training with error history

Paper's Loss Function:
    L_t = (1/2) * (y_t - ŷ_t)²

Paper's Gradient (for leaf scores):
    ∂L_t/∂W_ℓ = -e(t) · p_ℓ(s'_t) · (φ_ℓ - w_t)
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.models import PaperCompliantEnsemble


# =============================================================================
# M4 Dataset
# =============================================================================

class M4HourlyDataset(Dataset):
    """
    M4 Competition Hourly Dataset.
    
    Each sample is a time series with:
    - Input: history window for base models + context features
    - Target: next value(s) to predict
    """
    
    def __init__(self, data_path: str, history_len: int = 48, 
                 forecast_horizon: int = 1, normalize: bool = True):
        """
        Args:
            data_path: Path to CSV file (e.g., Hourly-train.csv)
            history_len: Number of past values to use
            forecast_horizon: Number of steps to predict
            normalize: Whether to normalize each series
        """
        self.history_len = history_len
        self.forecast_horizon = forecast_horizon
        self.normalize = normalize
        
        # Load data
        df = pd.read_csv(data_path)
        self.series_ids = df.iloc[:, 0].values
        self.data = df.iloc[:, 1:].values  # Remove ID column
        
        # Build samples
        self.samples = []
        self.series_stats = []  # Store mean/std for denormalization
        
        for idx, series in enumerate(self.data):
            # Remove NaN values
            series = series[~np.isnan(series)]
            
            if len(series) < history_len + forecast_horizon:
                continue
            
            # Compute stats for normalization
            mean = series.mean()
            std = series.std() + 1e-8
            self.series_stats.append((mean, std))
            
            # Normalize if needed
            if normalize:
                series = (series - mean) / std
            
            # Create sliding window samples
            for t in range(history_len, len(series) - forecast_horizon + 1):
                history = series[t - history_len:t]
                target = series[t:t + forecast_horizon]
                
                self.samples.append({
                    'series_idx': idx,
                    'time_idx': t,
                    'history': history.astype(np.float32),
                    'target': target.astype(np.float32)
                })
        
        print(f"Loaded {len(self.samples)} samples from {len(self.series_stats)} series")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # History for base models
        history = torch.tensor(sample['history'], dtype=torch.float32)
        
        # Target
        target = torch.tensor(sample['target'], dtype=torch.float32)
        
        # Time features: sin/cos encoding of hour position
        time_idx = sample['time_idx']
        hour_of_day = time_idx % 24
        day_of_week = (time_idx // 24) % 7
        
        # Create temporal encoding
        time_features = torch.tensor([
            np.sin(2 * np.pi * hour_of_day / 24),
            np.cos(2 * np.pi * hour_of_day / 24),
            np.sin(2 * np.pi * day_of_week / 7),
            np.cos(2 * np.pi * day_of_week / 7)
        ], dtype=torch.float32)
        
        # Static features: series ID embedding (simplified as index)
        series_idx = sample['series_idx']
        static_features = torch.tensor([
            np.sin(2 * np.pi * series_idx / 1000),
            np.cos(2 * np.pi * series_idx / 1000)
        ], dtype=torch.float32)
        
        return {
            'history': history,
            'time_features': time_features,
            'static_features': static_features,
            'target': target,
            'series_idx': series_idx
        }


class M4SequenceDataset(Dataset):
    """Produce short sequences of consecutive prediction steps for each series.

    Each item is a sequence of length `seq_len`. For each time step in the
    sequence we provide a history window of length `history_len` plus the
    corresponding target. This allows batch-time parallelism over series while
    keeping time steps sequential inside each batch.
    """
    def __init__(self, data_path: str, history_len: int = 48,
                 seq_len: int = 8, normalize: bool = True):
        self.history_len = history_len
        self.seq_len = seq_len
        self.normalize = normalize

        df = pd.read_csv(data_path)
        self.series_ids = df.iloc[:, 0].values
        self.data = df.iloc[:, 1:].values

        self.samples = []  # each sample is a dict with arrays for the sequence
        self.series_stats = []

        for idx, series in enumerate(self.data):
            series = series[~np.isnan(series)]
            if len(series) < history_len + seq_len:
                continue

            mean = series.mean()
            std = series.std() + 1e-8
            self.series_stats.append((mean, std))

            if normalize:
                series = (series - mean) / std

            # For each possible start of a length-seq window
            # we need history windows for each internal step
            # start_t is the time index of the first prediction in the sequence
            # valid start_t ranges from history_len .. len(series) - seq_len
            for start_t in range(history_len, len(series) - seq_len + 1):
                histories = []
                targets = []
                time_feats = []
                for offset in range(self.seq_len):
                    t = start_t + offset
                    histories.append(series[t - history_len:t].astype(np.float32))
                    targets.append(np.array(series[t].astype(np.float32)))

                    hour_of_day = t % 24
                    day_of_week = (t // 24) % 7
                    time_feats.append(np.array([
                        np.sin(2 * np.pi * hour_of_day / 24),
                        np.cos(2 * np.pi * hour_of_day / 24),
                        np.sin(2 * np.pi * day_of_week / 7),
                        np.cos(2 * np.pi * day_of_week / 7)
                    ], dtype=np.float32))

                self.samples.append({
                    'series_idx': idx,
                    'histories': np.stack(histories, axis=0),   # (S, H)
                    'time_feats': np.stack(time_feats, axis=0), # (S, D)
                    'targets': np.stack(targets, axis=0).astype(np.float32) # (S,)
                })

        print(f"Loaded {len(self.samples)} sequence-samples from {len(self.series_stats)} series")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        static_idx = s['series_idx']
        # static features simplified as before
        static_features = np.array([
            np.sin(2 * np.pi * static_idx / 1000),
            np.cos(2 * np.pi * static_idx / 1000)
        ], dtype=np.float32)

        return {
            'histories': torch.tensor(s['histories'], dtype=torch.float32),  # (S, H)
            'time_feats': torch.tensor(s['time_feats'], dtype=torch.float32), # (S, D)
            'static_features': torch.tensor(static_features, dtype=torch.float32), # (D_s,)
            'targets': torch.tensor(s['targets'], dtype=torch.float32), # (S,)
            'series_idx': static_idx
        }


def collate_fn(batch):
    """Custom collate function for DataLoader."""
    return {
        'history': torch.stack([b['history'] for b in batch]),
        'time_features': torch.stack([b['time_features'] for b in batch]),
        'static_features': torch.stack([b['static_features'] for b in batch]),
        'target': torch.stack([b['target'] for b in batch]),
        'series_idx': torch.tensor([b['series_idx'] for b in batch])
    }


def collate_seq_fn(batch):
    """Collate for M4SequenceDataset.

    Returns tensors shaped:
      histories: (B, S, H)
      time_feats: (B, S, D)
      static_features: (B, D_s)
      targets: (B, S)
    """
    histories = torch.stack([b['histories'] for b in batch])
    time_feats = torch.stack([b['time_feats'] for b in batch])
    static_features = torch.stack([b['static_features'] for b in batch])
    targets = torch.stack([b['targets'] for b in batch])
    series_idx = torch.tensor([b['series_idx'] for b in batch])

    return {
        'histories': histories,
        'time_features': time_feats,
        'static_features': static_features,
        'targets': targets,
        'series_idx': series_idx
    }


# =============================================================================
# Training Functions
# =============================================================================

def train_epoch(model, dataloader, optimizer, device, epoch, writer=None, global_step_start=0, accum_steps=8, scaler=None, log_sample_every=100):
    """Train for one epoch using sequential per-sample updates within each batch.

    This ensures the BatchErrorHistoryManager receives meaningful updates
    during training so the context features are informative.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    global_step = global_step_start

    for batch in pbar:
        history = batch['history'].to(device)
        time_features = batch['time_features'].to(device)
        static_features = batch['static_features'].to(device)
        target = batch['target'].to(device).squeeze(-1)

        batch_size = history.size(0)

        # Expand time features to sequence (for LSTM input)
        context_seq_len = 10
        time_features_seq = time_features.unsqueeze(1).expand(-1, context_seq_len, -1)

        # Reset and initialize error history for this batch
        model.reset_history()
        model.init_error_history(batch_size, device)

        # Prepare reusable temporary manager and device-aligned history view to avoid per-sample allocations
        orig_mgr = model.error_history_manager
        mgr_cls = orig_mgr.__class__
        tmp_device = history.device
        try:
            tmp_mgr = mgr_cls(1, orig_mgr.num_base_models, orig_mgr.history_length)
            tmp_mgr.error_history = tmp_mgr.error_history.to(tmp_device)
            # copy original history to device once
            try:
                orig_history_dev = orig_mgr.error_history.to(tmp_device)
            except Exception:
                orig_history_dev = orig_mgr.error_history
        except Exception:
            tmp_mgr = orig_mgr
            orig_history_dev = orig_mgr.error_history

        # Zero grads before accumulation loop
        optimizer.zero_grad()
        for i in range(batch_size):
            h_i = history[i].unsqueeze(0)  # (1, seq_len)
            tf_i = time_features_seq[i].unsqueeze(0)  # (1, context_seq_len, feat)
            sf_i = static_features[i].unsqueeze(0)  # (1, static_dim)
            y_i = target[i].unsqueeze(0)  # (1,)

            # Copy slice into tmp_mgr without new allocations
            try:
                # Take a view of the original history for this sample (no copy)
                tmp_slice = orig_history_dev[i:i+1, :]
                # Rebind the tmp_mgr's tensor to the view to avoid a copy
                try:
                    tmp_mgr.error_history = tmp_slice
                except Exception:
                    # Fallback to copy if assignment is not supported
                    tmp_mgr.error_history.copy_(tmp_slice)
            except Exception:
                pass

            # Temporarily attach tmp manager
            model.error_history_manager = tmp_mgr

            # Mixed precision forward/backward (if available)
            if device.startswith('cuda') and scaler is not None:
                with torch.cuda.amp.autocast():
                    final_pred, base_preds, weights = model(h_i, tf_i, sf_i)
                    loss = 0.5 * nn.functional.mse_loss(final_pred.view(-1), y_i.view(-1))
                    loss = loss / float(accum_steps)
                scaler.scale(loss).backward()
            else:
                final_pred, base_preds, weights = model(h_i, tf_i, sf_i)
                loss = 0.5 * nn.functional.mse_loss(final_pred.view(-1), y_i.view(-1))
                loss = loss / float(accum_steps)
                loss.backward()

            # Update temp manager with this sample's error (in-place)
            try:
                tmp_mgr.update(y_i.detach(), base_preds.detach())
            except Exception:
                try:
                    tmp_mgr.update(y_i.detach().view(-1), base_preds.detach())
                except Exception:
                    pass

            # Write back updated history to the original batch manager (in-place)
            try:
                # If tmp_mgr.error_history is a view into orig_mgr this is redundant,
                # otherwise assign back without unnecessary intermediate copies.
                try:
                    orig_mgr.error_history[i:i+1, :].copy_(tmp_mgr.error_history.to(orig_mgr.error_history.device))
                except Exception:
                    # Try direct assignment (works if shapes and devices match)
                    orig_mgr.error_history[i:i+1, :] = tmp_mgr.error_history.to(orig_mgr.error_history.device)
                model.error_history_manager = orig_mgr
            except Exception:
                model.error_history_manager = orig_mgr

            total_loss += (loss.item() * float(accum_steps)) if isinstance(loss, torch.Tensor) else loss * float(accum_steps)
            total_samples += 1

            global_step += 1
            # Log sample-level loss less frequently to reduce I/O overhead
            if writer is not None and (global_step % log_sample_every == 0):
                writer.add_scalar('train/sample_loss', (loss.item() * float(accum_steps)) if isinstance(loss, torch.Tensor) else loss * float(accum_steps), global_step)

            # Step optimizer every accum_steps samples
            if ((i + 1) % accum_steps) == 0 or (i == batch_size - 1):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if device.startswith('cuda') and scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()

        pbar.set_postfix({'loss': total_loss / max(1, total_samples)})

    avg_loss = total_loss / max(1, total_samples)
    return avg_loss, global_step


def train_epoch_sequence(model, dataloader, optimizer, device, epoch, writer=None, global_step_start=0, accum_steps=8, scaler=None, log_sample_every=100):
    """Train for one epoch using sequence-in-batch parallelization.

    Each batch contains sequences of length S. We loop over t in 0..S-1 and
    process the whole batch in parallel per time-step. This preserves the
    error-history updates while using batch parallelism on the GPU.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} (seq)")

    global_step = global_step_start

    for batch in pbar:
        histories = batch['histories'].to(device)        # (B, S, H)
        time_feats = batch['time_features'].to(device)   # (B, S, D)
        static_features = batch['static_features'].to(device)  # (B, Dz)
        targets = batch['targets'].to(device)            # (B, S)

        B, S, H = histories.shape

        # Initialize/reset error history manager for batch
        model.reset_history()
        model.init_error_history(B, device)

        # Precompute base model predictions for all steps in a vectorized way
        # Flatten histories to (B*S, H) and then reshape predictions to (B, S, M)
        flat_hist = histories.view(B * S, H)
        with torch.no_grad():
            flat_base_preds = model.base_models(flat_hist)  # (B*S, M)
        base_preds = flat_base_preds.view(B, S, -1)

        # Initialize LSTM hidden state implicitly by letting context_extractor handle per-step input

        optimizer.zero_grad()
        # Maintain LSTM hidden/cell across steps for sequence processing
        num_layers = model.context_extractor.lstm.num_layers
        hidden_dim = model.context_extractor.lstm.hidden_size
        h = torch.zeros(num_layers, B, hidden_dim, device=device)
        c = torch.zeros(num_layers, B, hidden_dim, device=device)

        for t in range(S):
            h_t = histories[:, t, :]                # (B, H)
            bp_t = base_preds[:, t, :].detach()     # (B, M)
            tf_t = time_feats[:, t, :]              # (B, D)

            # Build context input: [time_feat; static; error_features]
            error_feat = model.error_history_manager.get_error_features()  # (B, error_dim)
            context_in = torch.cat([tf_t, static_features, error_feat], dim=1).unsqueeze(1)  # (B,1,input_dim)

            # Run single-step LSTM using existing hidden state (keeps it on GPU)
            with torch.no_grad():
                out, (h, c) = model.context_extractor.lstm(context_in, (h, c))
            last_out = out[:, -1, :]
            if model.context_extractor.use_projection:
                context_vector = model.context_extractor.projection(last_out)
            else:
                context_vector = last_out

            # Compute weights (trainable) and final prediction using precomputed base preds
            if device.startswith('cuda') and scaler is not None:
                with torch.cuda.amp.autocast():
                    weights = model.soft_decision_tree(context_vector)
            else:
                weights = model.soft_decision_tree(context_vector)

            final_pred = (weights * bp_t).sum(dim=1, keepdim=True)

            y_t = targets[:, t]
            loss = 0.5 * nn.functional.mse_loss(final_pred.view(-1), y_t.view(-1))
            loss = loss / float(accum_steps)

            if device.startswith('cuda') and scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # Update error history with this step (batch update)
            try:
                model.error_history_manager.update(y_t.view(-1, 1).detach(), bp_t.detach())
            except Exception:
                model.error_history_manager.update(y_t.detach().view(-1, 1), bp_t.detach())

            total_loss += (loss.item() * float(accum_steps)) if isinstance(loss, torch.Tensor) else loss * float(accum_steps)
            total_samples += B

            global_step += 1
            if writer is not None and (global_step % log_sample_every == 0):
                writer.add_scalar('train/sample_loss', (loss.item() * float(accum_steps)) if isinstance(loss, torch.Tensor) else loss * float(accum_steps), global_step)

            if ((t + 1) % accum_steps) == 0 or (t == S - 1):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if device.startswith('cuda') and scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()

        pbar.set_postfix({'loss': total_loss / max(1, total_samples)})

    avg_loss = total_loss / max(1, total_samples)
    return avg_loss, global_step


def evaluate(model, dataloader, device):
    """Evaluate on validation/test set."""
    model.eval()
    total_loss = 0
    total_samples = 0

    # Streaming accumulators to avoid storing all predictions on CPU
    sum_squared_error = 0.0
    sum_abs_error = 0.0

    # For weights: maintain running mean and mean of squares for std computation
    running_sum_weights = None
    running_sum_weights_sq = None

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Two modes: per-sample batches (history/key present) or sequence batches (histories key)
            if 'histories' in batch:
                # Sequence batch
                histories = batch['histories'].to(device, non_blocking=True)  # (B, S, H)
                time_feats = batch['time_features'].to(device, non_blocking=True) # (B, S, D)
                static_features = batch['static_features'].to(device, non_blocking=True) # (B, Dz)
                targets = batch['targets'].to(device)  # (B, S)

                B, S, H = histories.shape
                model.reset_history()
                model.init_error_history(B, device)

                # Precompute base preds
                flat_hist = histories.view(B * S, H)
                with torch.no_grad():
                    flat_base_preds = model.base_models(flat_hist)
                base_preds = flat_base_preds.view(B, S, -1)

                # Maintain LSTM hidden/cell across steps for evaluation
                num_layers = model.context_extractor.lstm.num_layers
                hidden_dim = model.context_extractor.lstm.hidden_size
                h = torch.zeros(num_layers, B, hidden_dim, device=device)
                c = torch.zeros(num_layers, B, hidden_dim, device=device)

                for t in range(S):
                    h_t = histories[:, t, :]
                    bp_t = base_preds[:, t, :]
                    tf_t = time_feats[:, t, :]

                    error_feat = model.error_history_manager.get_error_features()
                    context_in = torch.cat([tf_t, static_features, error_feat], dim=1).unsqueeze(1)

                    out, (h, c) = model.context_extractor.lstm(context_in, (h, c))
                    last_out = out[:, -1, :]
                    if model.context_extractor.use_projection:
                        context_vector = model.context_extractor.projection(last_out)
                    else:
                        context_vector = last_out

                    weights = model.soft_decision_tree(context_vector)
                    final_pred = (weights * bp_t).sum(dim=1, keepdim=True)

                    diff = final_pred.squeeze() - targets[:, t]
                    sum_squared_error += torch.sum(diff ** 2).item() * 0.5
                    sum_abs_error += torch.sum(torch.abs(diff)).item()

                    weights_cpu = weights.detach().cpu()
                    if running_sum_weights is None:
                        running_sum_weights = torch.sum(weights_cpu, dim=0)
                        running_sum_weights_sq = torch.sum(weights_cpu ** 2, dim=0)
                    else:
                        running_sum_weights += torch.sum(weights_cpu, dim=0)
                        running_sum_weights_sq += torch.sum(weights_cpu ** 2, dim=0)

                    total_loss += 0.5 * nn.functional.mse_loss(final_pred.squeeze(), targets[:, t]).item() * B
                    total_samples += B

                    # update history with true y
                    model.error_history_manager.update(targets[:, t].view(-1, 1), bp_t.detach())
            else:
                history = batch['history'].to(device, non_blocking=True)
                time_features = batch['time_features'].to(device, non_blocking=True)
                static_features = batch['static_features'].to(device, non_blocking=True)
                target = batch['target'].to(device).squeeze(-1)

                batch_size = history.size(0)

                context_seq_len = 10
                time_features_seq = time_features.unsqueeze(1).expand(-1, context_seq_len, -1)

                model.reset_history()
                model.init_error_history(batch_size, device)

                final_pred, base_preds, weights = model(history, time_features_seq, static_features)

                # Compute loss components
                diff = final_pred.squeeze() - target
                sum_squared_error += torch.sum(diff ** 2).item() * 0.5
                sum_abs_error += torch.sum(torch.abs(diff)).item()

                # Update weight running sums
                weights_cpu = weights.detach().cpu()
                if running_sum_weights is None:
                    running_sum_weights = torch.sum(weights_cpu, dim=0)
                    running_sum_weights_sq = torch.sum(weights_cpu ** 2, dim=0)
                else:
                    running_sum_weights += torch.sum(weights_cpu, dim=0)
                    running_sum_weights_sq += torch.sum(weights_cpu ** 2, dim=0)

                total_loss += 0.5 * nn.functional.mse_loss(final_pred.squeeze(), target).item() * batch_size
                total_samples += batch_size

    avg_loss = total_loss / total_samples

    mse = (2.0 * sum_squared_error) / total_samples  # sum_squared_error used 0.5 * mse per-sample
    mae = sum_abs_error / total_samples

    # Compute average weights and std
    avg_weights = (running_sum_weights / total_samples).numpy()
    # Var = E[w^2] - (E[w])^2
    mean_sq = (running_sum_weights_sq / total_samples).numpy()
    weight_std = (mean_sq - avg_weights ** 2) ** 0.5

    return {
        'loss': avg_loss,
        'mse': mse,
        'mae': mae,
        'rmse': np.sqrt(mse),
        'avg_weights': avg_weights,
        'weight_std': weight_std
    }


def plot_training_curves(train_losses, val_losses, save_path='training_curves.png'):
    """Plot training and validation loss curves."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Curves - Paper Compliant Ensemble')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"Saved training curves to {save_path}")


def plot_weight_distribution(weights, model_names, save_path='weight_distribution.png'):
    """Plot weight distribution across base models."""
    plt.figure(figsize=(10, 6))
    
    x = np.arange(len(model_names))
    width = 0.35
    
    avg_weights = weights['avg_weights']
    weight_std = weights['weight_std']
    
    plt.bar(x, avg_weights, width, yerr=weight_std, capsize=5, label='Average Weight')
    plt.xlabel('Base Model')
    plt.ylabel('Weight')
    plt.title('Dynamic Weight Distribution')
    plt.xticks(x, model_names)
    plt.legend()
    plt.grid(True, axis='y')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved weight distribution to {save_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train Paper-Compliant Ensemble')
    
    # Data
    parser.add_argument('--train_path', type=str, 
                        default='data/m4/Daily-train.csv',
                        help='Path to training data')
    parser.add_argument('--test_path', type=str,
                        default='data/m4/Daily-test.csv', 
                        help='Path to test data')
    
    # Model
    parser.add_argument('--history_len', type=int, default=48,
                        help='History length for base models')
    parser.add_argument('--seasonal_period', type=int, default=24,
                        help='Seasonal period (24 for hourly)')
    parser.add_argument('--context_hidden_dim', type=int, default=64,
                        help='LSTM hidden dimension')
    parser.add_argument('--projection_dim', type=int, default=32,
                        help='Projection dimension')
    parser.add_argument('--tree_depth', type=int, default=3,
                        help='SDT depth')
    parser.add_argument('--error_history_length', type=int, default=5,
                        help='Error history length (k)')
    
    # Training
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--seq_len', type=int, default=1,
                        help='Sequence length for sequence-in-batch training. If >1, use sequence dataset.')
    parser.add_argument('--accum_steps', type=int, default=8,
                        help='Gradient accumulation steps (reduce optimizer.step frequency)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--log_sample_every', type=int, default=100,
                        help='Log sample-level loss every N steps (reduce I/O)')
    
    # Other
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_path', type=str, default='checkpoints/best_model.pt')
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    print("="*60)
    print("Paper-Compliant Context-Aware Dynamic Ensemble Training")
    print("="*60)
    print(f"Device: {args.device}")
    print(f"Base Models: Naive, Seasonal Naive, Mean, Drift (NON-TRAINABLE)")
    print()
    
    # Check if data exists
    if not os.path.exists(args.train_path):
        print(f"ERROR: Training data not found at {args.train_path}")
        print("Please download M4 dataset or provide correct path.")
        return
    
    # Load datasets
    print("Loading datasets...")
    if args.seq_len > 1:
        train_dataset = M4SequenceDataset(
            args.train_path,
            history_len=args.history_len,
            seq_len=args.seq_len,
            normalize=True
        )
    else:
        train_dataset = M4HourlyDataset(
            args.train_path,
            history_len=args.history_len,
            forecast_horizon=1,
            normalize=True
        )
    
    # Split train into train/val (90/10)
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=(collate_seq_fn if args.seq_len > 1 else collate_fn),
        num_workers=min(8, os.cpu_count() or 4),
        pin_memory=True,
        persistent_workers=True if (os.cpu_count() or 0) > 1 else False,
        prefetch_factor=2
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=(collate_seq_fn if args.seq_len > 1 else collate_fn),
        num_workers=min(8, os.cpu_count() or 4),
        pin_memory=True,
        persistent_workers=True if (os.cpu_count() or 0) > 1 else False,
        prefetch_factor=2
    )
    
    # Create model
    print("\nCreating model...")
    model = PaperCompliantEnsemble(
        num_time_features=4,  # sin/cos hour + sin/cos day
        num_static_features=2,  # series embedding
        error_history_length=args.error_history_length,
        context_hidden_dim=args.context_hidden_dim,
        tree_depth=args.tree_depth,
        seasonal_period=args.seasonal_period,
        history_length=args.history_len,
        lstm_layers=1,
        use_projection=True,
        projection_dim=args.projection_dim
    ).to(args.device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")
    print(f"Base models: {model.get_model_names()}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    # Mixed precision scaler (optional)
    scaler = torch.cuda.amp.GradScaler() if str(args.device).startswith('cuda') else None
    
    # Training loop
    print("\nStarting training...")
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    # TensorBoard writer
    log_dir = getattr(args, 'log_dir', None) or os.path.join('logs', 'runs')
    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0
    
    for epoch in range(1, args.epochs + 1):
        # Train
        if args.seq_len > 1:
            train_loss, global_step = train_epoch_sequence(
                model,
                train_loader,
                optimizer,
                args.device,
                epoch,
                writer=writer,
                global_step_start=global_step,
                accum_steps=args.accum_steps,
                scaler=scaler,
                log_sample_every=args.log_sample_every
            )
        else:
            train_loss, global_step = train_epoch(
                model,
                train_loader,
                optimizer,
                args.device,
                epoch,
                writer=writer,
                global_step_start=global_step,
                accum_steps=args.accum_steps,
                scaler=scaler,
                log_sample_every=args.log_sample_every
            )
        train_losses.append(train_loss)
        writer.add_scalar('train/epoch_loss', train_loss, epoch)

        # Validate
        val_metrics = evaluate(model, val_loader, args.device)
        val_losses.append(val_metrics['loss'])
        writer.add_scalar('val/loss', val_metrics['loss'], epoch)
        writer.add_scalar('val/rmse', val_metrics['rmse'], epoch)
        writer.add_scalar('val/mae', val_metrics['mae'], epoch)

        # Log average weights per base model
        for i, name in enumerate(model.get_model_names()):
            writer.add_scalar(f'weights/avg/{name}', float(val_metrics['avg_weights'][i]), epoch)
            writer.add_scalar(f'weights/std/{name}', float(val_metrics['weight_std'][i]), epoch)

        # Log SDT leaf parameters histogram and routers
        try:
            sd = model.soft_decision_tree
            writer.add_histogram('sdt/leaves', sd.leaves.detach().cpu().numpy(), epoch)
            writer.add_histogram('sdt/routers_weight', sd.routers.weight.detach().cpu().numpy(), epoch)
            writer.add_histogram('sdt/routers_bias', sd.routers.bias.detach().cpu().numpy(), epoch)
        except Exception:
            pass

        # Update LR
        scheduler.step()

        # Print metrics
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss: {val_metrics['loss']:.6f}")
        print(f"  Val RMSE: {val_metrics['rmse']:.6f}")
        print(f"  Val MAE: {val_metrics['mae']:.6f}")
        print(f"  Avg Weights: {val_metrics['avg_weights']}")
        print(f"  Weight Std: {val_metrics['weight_std']}")

        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_metrics['loss'],
                'val_metrics': val_metrics,
                'args': vars(args)
            }, args.save_path)
            print(f"  Saved best model to {args.save_path}")

    # Close writer
    writer.flush()
    writer.close()
    
    # Plot training curves
    plot_training_curves(train_losses, val_losses, 'training_curves_paper.png')
    
    # Load best model and evaluate
    print("\n" + "="*60)
    print("Final Evaluation with Best Model")
    print("="*60)
    
    checkpoint = torch.load(args.save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    final_metrics = evaluate(model, val_loader, args.device)
    print(f"Best Epoch: {checkpoint['epoch']}")
    print(f"Val Loss: {final_metrics['loss']:.6f}")
    print(f"Val RMSE: {final_metrics['rmse']:.6f}")
    print(f"Val MAE: {final_metrics['mae']:.6f}")
    print(f"Avg Weights: {final_metrics['avg_weights']}")
    
    # Plot weight distribution
    plot_weight_distribution(
        final_metrics, 
        model.get_model_names(),
        'weight_distribution_paper.png'
    )
    
    print("\nTraining complete!")


if __name__ == '__main__':
    main()

