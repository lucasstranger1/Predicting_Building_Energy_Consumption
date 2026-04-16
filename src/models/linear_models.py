"""
linear_models.py
----------------
Train and evaluate the four linear regression models:
  - OLS (Ordinary Least Squares)
  - Ridge Regression
  - Lasso Regression
  - ElasticNet

All models:
  - Use the same 28 features defined in src/features.py
  - Use StandardScaler (linear models are scale-sensitive)
  - Tune regularization strength via TimeSeriesSplit CV (no standard k-fold)
  - Predict on log scale, evaluate on original scale via evaluate_all()
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import Pipeline

from src.features import FEATURE_COLS, TARGET_COL
from src.evaluate import evaluate_all, save_metrics, timer


# ---------------------------------------------------------------------------
# Helper — build a sklearn Pipeline (scaler + model)
# ---------------------------------------------------------------------------

def _make_pipeline(model) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  model),
    ])


# ---------------------------------------------------------------------------
# TimeSeriesSplit CV helper
# ---------------------------------------------------------------------------

def _ts_cv_search(pipeline, param_grid, X_train, y_train, n_splits=5):
    """
    Grid search with TimeSeriesSplit to prevent data leakage during tuning.
    Returns the best-fit pipeline.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"Best params: {search.best_params_}  |  Best CV RMSE: {-search.best_score_:.4f}")
    return search.best_estimator_


# ---------------------------------------------------------------------------
# OLS
# ---------------------------------------------------------------------------

def run_ols(X_train, y_train, X_val, y_val) -> dict:
    """Ordinary Least Squares — no regularization, no hyperparameter tuning."""
    pipe = _make_pipeline(LinearRegression())

    with timer("OLS training") as t:
        pipe.fit(X_train, y_train)
    train_time = t.elapsed

    with timer("OLS inference") as t:
        y_pred = pipe.predict(X_val)
    infer_time = t.elapsed

    metrics = evaluate_all(y_val, y_pred, "OLS", train_time, infer_time)
    save_metrics(metrics)
    return metrics


# ---------------------------------------------------------------------------
# Ridge
# ---------------------------------------------------------------------------

def run_ridge(X_train, y_train, X_val, y_val) -> dict:
    """Ridge regression — L2 regularization. Tune alpha via TimeSeriesSplit CV."""
    pipe = _make_pipeline(Ridge())
    param_grid = {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}

    with timer("Ridge tuning + training") as t:
        best_pipe = _ts_cv_search(pipe, param_grid, X_train, y_train)
    train_time = t.elapsed

    with timer("Ridge inference") as t:
        y_pred = best_pipe.predict(X_val)
    infer_time = t.elapsed

    metrics = evaluate_all(y_val, y_pred, "Ridge", train_time, infer_time)
    save_metrics(metrics)
    return metrics


# ---------------------------------------------------------------------------
# Lasso
# ---------------------------------------------------------------------------

def run_lasso(X_train, y_train, X_val, y_val) -> dict:
    """Lasso regression — L1 regularization. Tune alpha via TimeSeriesSplit CV."""
    pipe = _make_pipeline(Lasso(max_iter=5000))
    param_grid = {"model__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]}

    with timer("Lasso tuning + training") as t:
        best_pipe = _ts_cv_search(pipe, param_grid, X_train, y_train)
    train_time = t.elapsed

    with timer("Lasso inference") as t:
        y_pred = best_pipe.predict(X_val)
    infer_time = t.elapsed

    metrics = evaluate_all(y_val, y_pred, "Lasso", train_time, infer_time)
    save_metrics(metrics)
    return metrics


# ---------------------------------------------------------------------------
# ElasticNet
# ---------------------------------------------------------------------------

def run_elasticnet(X_train, y_train, X_val, y_val) -> dict:
    """ElasticNet — L1 + L2. Tune alpha and l1_ratio via TimeSeriesSplit CV."""
    pipe = _make_pipeline(ElasticNet(max_iter=5000))
    param_grid = {
        "model__alpha":   [0.001, 0.01, 0.1, 1.0],
        "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
    }

    with timer("ElasticNet tuning + training") as t:
        best_pipe = _ts_cv_search(pipe, param_grid, X_train, y_train)
    train_time = t.elapsed

    with timer("ElasticNet inference") as t:
        y_pred = best_pipe.predict(X_val)
    infer_time = t.elapsed

    metrics = evaluate_all(y_val, y_pred, "ElasticNet", train_time, infer_time)
    save_metrics(metrics)
    return metrics


# ---------------------------------------------------------------------------
# Run all linear models
# ---------------------------------------------------------------------------

def run_all_linear(train_df: pd.DataFrame, val_df: pd.DataFrame) -> list[dict]:
    """
    Train and evaluate all 4 linear models.

    Parameters
    ----------
    train_df, val_df : DataFrames with FEATURE_COLS and TARGET_COL present.

    Returns
    -------
    list of metric dicts (one per model)
    """
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df[TARGET_COL].values
    X_val   = val_df[FEATURE_COLS].values
    y_val   = val_df[TARGET_COL].values

    results = []
    results.append(run_ols(X_train, y_train, X_val, y_val))
    results.append(run_ridge(X_train, y_train, X_val, y_val))
    results.append(run_lasso(X_train, y_train, X_val, y_val))
    results.append(run_elasticnet(X_train, y_train, X_val, y_val))
    return results
