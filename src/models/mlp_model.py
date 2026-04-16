"""
mlp_model.py
------------
3-layer MLP (Multi-Layer Perceptron) for energy consumption prediction.

Architecture:
  Dense(256, ReLU) → Dropout(0.2) →
  Dense(128, ReLU) → Dropout(0.2) →
  Dense(64,  ReLU) → Dropout(0.2) →
  Dense(1)

Input: Same 28 features as all other models (StandardScaler applied).
Output: Scalar log_meter_reading prediction.

Training:
  - Optimizer: Adam (lr=1e-3)
  - Loss: MSELoss
  - Early stopping: patience=10 on validation RMSE
"""

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLS, TARGET_COL
from src.evaluate import evaluate_all, save_metrics, timer, back_transform


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

class MLPRegressor(nn.Module):
    """3-hidden-layer MLP with ReLU activations and Dropout."""

    def __init__(self, input_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------

def run_mlp(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = 50,
    batch_size: int = 2048,
    lr: float = 1e-3,
    patience: int = 10,
) -> dict:
    """
    Train and evaluate the MLP model.

    Parameters
    ----------
    train_df, val_df : DataFrames with FEATURE_COLS and TARGET_COL.
    epochs           : Max training epochs.
    batch_size       : Mini-batch size.
    lr               : Adam learning rate.
    patience         : Early stopping patience (validation RMSE).

    Returns
    -------
    metrics dict
    """
    # Device priority: CUDA (cloud/HPC) → MPS (Apple Silicon) → CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")   # Apple M-series GPU (free 3-5x speedup)
    else:
        device = torch.device("cpu")
    print(f"MLP using device: {device}")

    # Scale features (MLP is scale-sensitive, same as linear models)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLS].values).astype(np.float32)
    X_val   = scaler.transform(val_df[FEATURE_COLS].values).astype(np.float32)
    y_train = train_df[TARGET_COL].values.astype(np.float32)
    y_val   = val_df[TARGET_COL].values.astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds   = TensorDataset(torch.from_numpy(X_val),   torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = MLPRegressor(input_dim=len(FEATURE_COLS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state    = None
    patience_ctr  = 0

    with timer("MLP training") as t:
        for epoch in range(1, epochs + 1):
            # Train
            model.train()
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                loss = criterion(model(X_batch), y_batch)
                loss.backward()
                optimizer.step()

            # Validate
            model.eval()
            all_pred, all_true = [], []
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    preds = model(X_batch.to(device)).cpu().numpy()
                    all_pred.extend(preds)
                    all_true.extend(y_batch.numpy())

            val_rmse = np.sqrt(np.mean(
                (back_transform(np.array(all_true)) - back_transform(np.array(all_pred))) ** 2
            ))
            scheduler.step(val_rmse)
            print(f"Epoch {epoch}/{epochs}  Val RMSE: {val_rmse:.4f}  LR: {optimizer.param_groups[0]['lr']:.6f}")

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_state    = {k: v.clone() for k, v in model.state_dict().items()}
                patience_ctr  = 0
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    print(f"Early stopping at epoch {epoch}.")
                    break

    train_time = t.elapsed

    # Final inference
    model.load_state_dict(best_state)
    model.eval()
    all_pred, all_true = [], []
    with timer("MLP inference") as t:
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                preds = model(X_batch.to(device)).cpu().numpy()
                all_pred.extend(preds)
                all_true.extend(y_batch.numpy())
    infer_time = t.elapsed

    metrics = evaluate_all(
        np.array(all_true), np.array(all_pred),
        "MLP", train_time, infer_time
    )
    save_metrics(metrics)
    return metrics
