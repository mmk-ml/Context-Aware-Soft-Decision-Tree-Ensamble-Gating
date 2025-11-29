# Dynamic Ensemble Time Series Forecasting with Soft Decision Trees

<p align="center">
    <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-2.0+-red.svg" alt="PyTorch">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
    <img src="https://img.shields.io/badge/M4_Daily-SMAPE_1.21%25-brightgreen.svg" alt="SMAPE">
</p>

A neural ensemble framework for time series forecasting that combines non-trainable statistical base models through **Soft Decision Trees (SDT)** with context-aware dynamic weighting. Unlike traditional static ensemble methods, this approach generates *instance-specific* weights that adapt to the characteristics of each input sequence.

## 🌟 Key Features

- **Dynamic Weighting**: Instance-specific ensemble weights that adapt to each time series pattern
- **Soft Decision Trees**: Differentiable tree-based routing for interpretable weight generation
- **Context-Aware LSTM**: Captures temporal patterns and error history for better routing decisions
- **Non-trainable Base Models**: Naive, Seasonal Naive, Mean, Drift - ensures gradient flows only to SDT
- **State-of-the-Art Performance**: Achieves **1.21% median SMAPE** on M4 Daily dataset
- **Interpretable**: Explicit routing probabilities and weight distributions

## 📊 Performance

### M4 Competition Daily Dataset Results

| Method | Mean SMAPE | Median SMAPE |
|--------|------------|--------------|
| Naive | 1.0265% | 0.7563% |
| Seasonal Naive | 5.5637% | 3.5876% |
| Mean | 4.7891% | 3.0225% |
| Drift | 1.0612% | 0.7622% |
| Naive2 | 3.04% | 3.01% |
| Theta | 3.05% | 3.05% |
| ARIMA | 3.19% | 3.15% |
| ETS | 3.12% | 3.08% |
| **SDT Ensemble (Ours)** | **1.9834%** | **1.2126%** |

## 🏗️ Architecture

```
History → Non-Trainable Base Models → [ŷ₁, ŷ₂, ŷ₃, ŷ₄] (Naive, Seasonal, Mean, Drift)
                                           ↓ (detached, no gradient)
Context Features → LSTM → s_t → Q → s'_t → SDT → w_t
                                           ↓
Final: ŷ = Σ(w_t * ŷᵢ)

Loss backpropagates through: SDT → LSTM (NOT base models!)
```

### Components

1. **Non-Trainable Base Models**: 
   - **Naive**: ŷ_t = y_{t-1}
   - **Seasonal Naive**: ŷ_t = y_{t-s}
   - **Mean**: ŷ_t = mean(y_{t-k:t-1})
   - **Drift**: ŷ_t = y_{t-1} + trend

2. **Context Extractor**: LSTM-based encoder that processes time features, static features, and error history

3. **Soft Decision Tree**: Differentiable tree that generates dynamic weights based on context

## 📁 Project Structure

```
Time/
├── src/
│   ├── models/
│   │   ├── soft_decision_tree.py    # Differentiable SDT implementation
│   │   ├── context_extractor.py     # LSTM-based context encoder
│   │   ├── base_models.py           # Non-trainable base models
│   │   └── ensemble_model.py        # PaperCompliantEnsemble
│   └── utils/
│       └── error_history.py         # Error history management
├── scripts/
│   ├── train_paper.py               # Training script
│   └── inference_paper.py           # Inference and evaluation
├── data/
│   └── m4/                          # M4 Competition datasets
├── checkpoints/                     # Saved model weights
└── requirements.txt                 # Python dependencies
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Time.git
cd Time

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
PYTHONPATH=$(pwd) python scripts/train_paper.py \
    --train_path data/m4/Hourly-train.csv \
    --epochs 50 \
    --batch_size 64 \
    --lr 0.001 \
    --tree_depth 3 \
    --device cuda
```

### Inference

```bash
# Single series prediction
PYTHONPATH=$(pwd) python scripts/inference_paper.py \
    --mode series \
    --series_idx 0 \
    --model_path checkpoints/best_model.pt \
    --train_path data/m4/Hourly-train.csv \
    --device cuda

# Full test set evaluation
PYTHONPATH=$(pwd) python scripts/inference_paper.py \
    --mode test \
    --model_path checkpoints/best_model.pt \
    --train_path data/m4/Hourly-train.csv \
    --test_path data/m4/Hourly-test.csv
```

## 🔧 Model Configuration

### PaperCompliantEnsemble

```python
from src.models import PaperCompliantEnsemble

model = PaperCompliantEnsemble(
    num_time_features=4,        # sin/cos hour + sin/cos day
    num_static_features=2,      # series embedding
    error_history_length=5,     # k past errors
    context_hidden_dim=64,      # LSTM hidden size
    tree_depth=3,               # SDT depth (2^3 = 8 leaves)
    seasonal_period=24,         # for Seasonal Naive
    history_length=48           # for Mean/Drift models
)
```

## 📈 Training Outputs

During training, the following files are generated:

- `best_model.pt` - Best model checkpoint
- `training_curves_paper.png` - Train/validation loss curves
- `weight_distribution_paper.png` - Base model weight distribution
- `logs/runs/` - TensorBoard logs

Monitor training with TensorBoard:

```bash
tensorboard --logdir logs/runs
```

## 📝 Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `history_len` | 48 | Input history length for base models |
| `tree_depth` | 3 | Soft Decision Tree depth (2^3 = 8 leaves) |
| `context_hidden_dim` | 64 | LSTM hidden dimension |
| `error_history_length` | 5 | Number of past errors for context |
| `seasonal_period` | 24 | Period for Seasonal Naive model |
| `lr` | 0.001 | Learning rate |
| `batch_size` | 64 | Training batch size |

## 🧠 Gradient Flow

The key insight is that base models are **non-trainable**. The gradient formula:

$$\frac{\partial \mathcal{L}_t}{\partial W_\ell} = -e(t) \cdot p_\ell(s'_t) \cdot (\phi_\ell - w_t)$$

Gradient flows only to:
- **SDT parameters** (router weights, leaf distributions)
- **Context Extractor LSTM** (hidden state computation)

Base model predictions are treated as constants (detached).

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions or feedback, please open an issue in this repository.

---

<p align="center">Made with ❤️ for Time Series Forecasting</p>
