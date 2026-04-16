"""
timeseries_models.py
--------------------
ARIMA and LSTM models for time series forecasting.

ARIMA:
  - Fit one model per meter series using pmdarima.auto_arima
  - Parallelize across meters using joblib
  - Forecast Oct–Dec from the trained model

LSTM:
  - PyTorch implementation
  - Input: sliding window of 168 hours (1 week) of log_meter_reading + weather features
  - Architecture: 1-layer LSTM → Linear output
  - Train on windowed sequences, early stop on val RMSE

NOTE: These are the most compute-intensive models.
      ARIMA is CPU-bound; consider running overnight or on NYU HPC.
      LSTM requires GPU for reasonable training time on >1M sequences.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm

import pmdarima as pm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.features import TARGET_COL
from src.evaluate import evaluate_all, save_metrics, timer, back_transform

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
ARIMA_CACHE  = RESULTS_DIR / "arima_fitted_models.pkl"


# ===========================================================================
# ARIMA
# ===========================================================================

def _fit_arima_one_meter(
    meter_key: tuple,
    train_series: pd.Series,
) -> tuple:
    """
    Fit auto_arima to a single meter's training series.
    Returns (meter_key, fitted_model).
    """
    try:
        model = pm.auto_arima(
            train_series.values,
            seasonal=True,
            m=24,                # hourly seasonality
            max_p=3, max_q=3,
            max_P=1, max_Q=1,
            d=None,              # auto-determine differencing
            information_criterion="aic",
            stepwise=True,       # faster than exhaustive search
            error_action="ignore",
            suppress_warnings=True,
            n_jobs=1,            # parallelism is handled at the meter level
        )
        return (meter_key, model)
    except Exception as e:
        print(f"ARIMA fit failed for meter {meter_key}: {e}")
        return (meter_key, None)


def run_arima(train_df: pd.DataFrame, val_df: pd.DataFrame, n_jobs: int = -1) -> dict:
    """
    Fit ARIMA per (building_id, meter) pair and forecast the validation period.

    Parameters
    ----------
    train_df, val_df : DataFrames with TARGET_COL and timestamp.
    n_jobs : parallelism level for joblib (default -1 = all CPUs).

    Returns
    -------
    metrics dict
    """
    keys = list(train_df.groupby(["building_id", "meter"]).groups.keys())
    print(f"Fitting ARIMA for {len(keys)} meter series (this will take a while)...")

    # Fit all meters in parallel
    with timer("ARIMA training (all meters)") as t:
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_fit_arima_one_meter)(
                key,
                train_df[
                    (train_df["building_id"] == key[0]) &
                    (train_df["meter"] == key[1])
                ][TARGET_COL],
            )
            for key in tqdm(keys, desc="ARIMA fitting")
        )
    train_time = t.elapsed

    fitted_models = {k: m for k, m in results if m is not None}

    # Cache models to disk
    with open(ARIMA_CACHE, "wb") as f:
        pickle.dump(fitted_models, f)
    print(f"Saved {len(fitted_models)} ARIMA models to {ARIMA_CACHE}")

    # Forecast validation period
    all_true, all_pred = [], []
    with timer("ARIMA inference") as t:
        for (bid, meter), model in fitted_models.items():
            val_mask = (val_df["building_id"] == bid) & (val_df["meter"] == meter)
            n_periods = val_mask.sum()
            if n_periods == 0:
                continue
            preds = model.predict(n_periods=n_periods)
            truth = val_df.loc[val_mask, TARGET_COL].values
            all_true.extend(truth)
            all_pred.extend(preds)
    infer_time = t.elapsed

    metrics = evaluate_all(
        np.array(all_true), np.array(all_pred),
        "ARIMA", train_time, infer_time
    )
    save_metrics(metrics)
    return metrics


# ===========================================================================
# LSTM (PyTorch)
# ===========================================================================

SEQ_LEN = 168             # 1 week lookback (hours)
LSTM_FEATURES = [         # features used as LSTM input at each timestep
    "log_meter_reading",
    "air_temperature",
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "is_weekend", "is_holiday",
]


class MeterSequenceDataset(Dataset):
    """
    Sliding window dataset for one meter time series.

    Each sample is (X, y) where:
      X : (SEQ_LEN, len(LSTM_FEATURES)) — historical window
      y : scalar — next-step log_meter_reading
    """
    def __init__(self, df: pd.DataFrame, seq_len: int = SEQ_LEN):
        self.seq_len = seq_len
        arr = df[LSTM_FEATURES].values.astype(np.float32)
        self.X, self.y = [], []
        for i in range(seq_len, len(arr)):
            self.X.append(arr[i - seq_len : i])
            self.y.append(arr[i, 0])   # index 0 = log_meter_reading
        self.X = np.array(self.X)
        self.y = np.array(self.y, dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.X[idx]), torch.tensor(self.y[idx])


class LSTMRegressor(nn.Module):
    """Single-layer LSTM for energy forecasting."""
    def __init__(self, input_size: int, hidden_size: int = 64, dropout: float = 0.2):
        super().__init__()
        self.lstm   = nn.LSTM(input_size, hidden_size, batch_first=True, dropout=dropout)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :]).squeeze(-1)


def run_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 5,
) -> dict:
    """
    Train a single LSTM on all meter series combined.
    Uses early stopping on validation RMSE.

    NOTE: For best results, run on GPU. Set CUDA_VISIBLE_DEVICES appropriately.
    """
    # Device priority: CUDA (cloud/HPC) → MPS (Apple Silicon) → CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")   # Apple M-series GPU (free 3-5x speedup)
    else:
        device = torch.device("cpu")
    print(f"LSTM using device: {device}")

    train_ds = MeterSequenceDataset(train_df.sort_values("timestamp"))
    val_ds   = MeterSequenceDataset(val_df.sort_values("timestamp"))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = LSTMRegressor(input_size=len(LSTM_FEATURES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state    = None
    patience_ctr  = 0

    with timer("LSTM training") as t:
        for epoch in range(1, epochs + 1):
            model.train()
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                loss = criterion(model(X_batch), y_batch)
                loss.backward()
                optimizer.step()

            # Validation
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
            print(f"Epoch {epoch}/{epochs}  Val RMSE: {val_rmse:.4f}")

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

    # Final inference with best model
    model.load_state_dict(best_state)
    model.eval()
    all_pred, all_true = [], []
    with timer("LSTM inference") as t:
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                preds = model(X_batch.to(device)).cpu().numpy()
                all_pred.extend(preds)
                all_true.extend(y_batch.numpy())
    infer_time = t.elapsed

    metrics = evaluate_all(
        np.array(all_true), np.array(all_pred),
        "LSTM", train_time, infer_time
    )
    save_metrics(metrics)
    return metrics
