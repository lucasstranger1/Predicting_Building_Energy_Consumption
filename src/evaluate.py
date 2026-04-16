"""
evaluate.py
-----------
Standardized evaluation metrics for all models.

All metrics are computed on the ORIGINAL scale (after expm1 back-transform).
Never evaluate on log scale — it makes errors look artificially small.

Functions
---------
rmse(y_true, y_pred)        : Root Mean Squared Error (primary metric)
cv_rmse(y_true, y_pred)     : Coefficient of Variation RMSE = RMSE / mean(y_true)
mae(y_true, y_pred)         : Mean Absolute Error
evaluate_all(y_true, y_pred): Returns dict of all metrics
save_metrics(metrics, name) : Append model results to results/metrics_summary.csv
"""

import time
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)
METRICS_FILE = RESULTS_DIR / "metrics_summary.csv"


# ---------------------------------------------------------------------------
# Core metrics  (always on original scale)
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error on original (kWh) scale."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def cv_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Coefficient of Variation RMSE = RMSE / mean(y_true).
    Allows comparison across buildings with different consumption scales.
    """
    mean_y = np.mean(y_true)
    if mean_y == 0:
        return float("nan")
    return rmse(y_true, y_pred) / mean_y


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error on original (kWh) scale."""
    return float(np.mean(np.abs(y_true - y_pred)))


def back_transform(y_log: np.ndarray) -> np.ndarray:
    """Reverse log1p: expm1(x) = e^x - 1. Clips negatives to 0."""
    return np.clip(np.expm1(y_log), 0, None)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def evaluate_all(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    model_name: str,
    train_time_sec: float = float("nan"),
    infer_time_sec: float = float("nan"),
) -> dict:
    """
    Back-transform predictions and compute all metrics.

    Parameters
    ----------
    y_true_log  : true log_meter_reading from validation set
    y_pred_log  : predicted log_meter_reading
    model_name  : string identifier (e.g., 'LightGBM')
    train_time_sec : wall-clock training time in seconds
    infer_time_sec : wall-clock inference time in seconds

    Returns
    -------
    dict with keys: model, rmse, cv_rmse, mae, train_time_sec, infer_time_sec
    """
    y_true = back_transform(y_true_log)
    y_pred = back_transform(y_pred_log)

    metrics = {
        "model":           model_name,
        "rmse":            rmse(y_true, y_pred),
        "cv_rmse":         cv_rmse(y_true, y_pred),
        "mae":             mae(y_true, y_pred),
        "train_time_sec":  train_time_sec,
        "infer_time_sec":  infer_time_sec,
    }

    print(
        f"[{model_name}]  RMSE={metrics['rmse']:.4f}  "
        f"CV-RMSE={metrics['cv_rmse']:.4f}  MAE={metrics['mae']:.4f}  "
        f"Train={train_time_sec:.1f}s  Infer={infer_time_sec:.3f}s"
    )
    return metrics


def save_metrics(metrics: dict) -> None:
    """
    Append a metrics dict to results/metrics_summary.csv.
    Creates the file with headers if it doesn't exist.
    """
    row = pd.DataFrame([metrics])
    if METRICS_FILE.exists():
        row.to_csv(METRICS_FILE, mode="a", header=False, index=False)
    else:
        row.to_csv(METRICS_FILE, index=False)
    print(f"Metrics saved to {METRICS_FILE}")


# ---------------------------------------------------------------------------
# Timing context manager
# ---------------------------------------------------------------------------

@contextmanager
def timer(label: str = ""):
    """
    Context manager to measure wall-clock time.

    Usage:
        with timer("LightGBM training") as t:
            model.fit(X_train, y_train)
        elapsed = t.elapsed  # seconds
    """
    class _Timer:
        elapsed: float = 0.0

    t = _Timer()
    start = time.perf_counter()
    yield t
    t.elapsed = time.perf_counter() - start
    if label:
        print(f"[{label}] {t.elapsed:.2f}s")
