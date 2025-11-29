"""Evaluate M4 Daily test set and report sMAPE per base model and ensemble.

Usage:
    PYTHONPATH=$(pwd) python3 scripts/eval_daily_smape.py --model_path checkpoints/best_model.pt --train_path data/m4/Daily-train.csv --test_path data/m4/Daily-test.csv --device cpu

Outputs mean and median sMAPE for each model.
"""
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.models import PaperCompliantEnsemble, NonTrainableBaseModels, MultiStepNonTrainableBaseModels


def make_time_static(time_idx: int, series_idx: int, num_time_features=4, num_static=2):
    # Reuse simple features from inference script: sin/cos hour + sin/cos day
    hour_of_day = time_idx % 24
    day_of_week = (time_idx // 24) % 7

    time_features = torch.tensor([
        np.sin(2 * np.pi * hour_of_day / 24),
        np.cos(2 * np.pi * hour_of_day / 24),
        np.sin(2 * np.pi * day_of_week / 7),
        np.cos(2 * np.pi * day_of_week / 7)
    ], dtype=torch.float32)

    static_features = torch.tensor([
        np.sin(2 * np.pi * series_idx / 1000),
        np.cos(2 * np.pi * series_idx / 1000)
    ], dtype=torch.float32)

    return time_features, static_features


def series_smape(y_true, y_pred):
    # y_true and y_pred are 1D arrays for a single series horizon
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return 200.0 * np.mean(np.abs(y_true - y_pred) / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pt')
    parser.add_argument('--train_path', type=str, default='data/m4/Daily-train.csv')
    parser.add_argument('--test_path', type=str, default='data/m4/Daily-test.csv')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    device = args.device

    print(f"Loading model from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location=device)
    ck_args = checkpoint.get('args', {})

    # Build model similar to inference_paper
    model = PaperCompliantEnsemble(
        num_time_features=4,
        num_static_features=2,
        error_history_length=ck_args.get('error_history_length', 5),
        context_hidden_dim=ck_args.get('context_hidden_dim', 64),
        tree_depth=ck_args.get('tree_depth', 3),
        seasonal_period=ck_args.get('seasonal_period', 24),
        history_length=ck_args.get('history_len', 48),
        lstm_layers=1,
        use_projection=ck_args.get('projection_dim') is not None,
        projection_dim=ck_args.get('projection_dim')
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    history_len = ck_args.get('history_len', 48)

    print('Loading CSVs...')
    train_df = pd.read_csv(args.train_path)
    test_df = pd.read_csv(args.test_path)

    per_series_smape = { 'ensemble': [], 'Naive': [], 'Seasonal_Naive': [], 'Mean': [], 'Drift': [] }

    for idx in tqdm(range(len(test_df)), desc='Series'):
        series_id = test_df.iloc[idx, 0]
        test_values = test_df.iloc[idx, 1:].dropna().values.astype(np.float64)

        # find train row
        train_row = train_df[train_df.iloc[:,0] == series_id]
        if len(train_row) == 0:
            continue
        train_values = train_row.iloc[0,1:].dropna().values.astype(np.float64)

        if len(train_values) < history_len:
            continue

        # Normalize using training data
        mean = train_values.mean()
        std = train_values.std() + 1e-8

        history = (train_values[-history_len:] - mean) / std

        # reset model history
        model.reset_history()
        model.init_error_history(1, device)

        preds_ensemble = []
        preds_base = { 'Naive': [], 'Seasonal_Naive': [], 'Mean': [], 'Drift': [] }

        current_history = list(history)

        for h, actual in enumerate(test_values):
            time_idx = len(train_values) + h
            time_feat, static_feat = make_time_static(time_idx, idx)
            # expand
            context_seq_len = 10
            time_features = time_feat.unsqueeze(0).unsqueeze(1).expand(1, context_seq_len, -1).to(device)
            static_features = static_feat.unsqueeze(0).to(device)

            history_tensor = torch.tensor(np.array(current_history), dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                final_pred, base_preds, weights = model(history_tensor, time_features, static_features)

            # denormalize
            pred_denorm = final_pred.squeeze().cpu().item() * std + mean
            preds_ensemble.append(pred_denorm)

            base_denorm = (base_preds.squeeze().cpu().numpy() * std + mean)
            # order: Naive, Seasonal_Naive, Mean, Drift
            preds_base['Naive'].append(base_denorm[0])
            preds_base['Seasonal_Naive'].append(base_denorm[1])
            preds_base['Mean'].append(base_denorm[2])
            preds_base['Drift'].append(base_denorm[3])

            # update history with actual (normalized)
            actual_norm = (actual - mean) / std
            current_history.append(actual_norm)
            current_history = current_history[-history_len:]

            # update error history
            y_true = torch.tensor([actual_norm], dtype=torch.float32).to(device)
            base_preds_tensor = torch.tensor(base_preds, dtype=torch.float32).unsqueeze(0).to(device)
            model.error_history_manager.update(y_true, base_preds_tensor)

        # compute series smapes
        preds_ensemble = np.array(preds_ensemble)
        smape_ens = series_smape(test_values, preds_ensemble)
        per_series_smape['ensemble'].append(smape_ens)

        for name in ['Naive','Seasonal_Naive','Mean','Drift']:
            arr = np.array(preds_base[name])
            per_series_smape[name].append(series_smape(test_values, arr))

    # summarize
    print('\nSummary (Mean SMAPE, Median SMAPE) across series:')
    summary = {}
    for name, vals in per_series_smape.items():
        vals = np.array(vals)
        summary[name] = { 'mean': float(vals.mean()), 'median': float(np.median(vals)), 'n_series': int(len(vals)) }
        print(f"{name:20s}: mean={summary[name]['mean']:.4f}%  median={summary[name]['median']:.4f}%  series={summary[name]['n_series']}")

    # Save to file
    out_df = pd.DataFrame({k: v for k, v in summary.items()})
    out_df.to_csv('daily_smape_summary.csv')


if __name__ == '__main__':
    main()
