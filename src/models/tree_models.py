"""
tree_models.py
--------------
Train and evaluate the three tree-based models:
  - Decision Tree Regressor
  - Random Forest Regressor
  - LightGBM (primary model — tuned carefully)

No StandardScaler needed for tree models.
LightGBM handles categorical features natively.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
import lightgbm as lgb

from src.features import FEATURE_COLS, TARGET_COL
from src.evaluate import evaluate_all, save_metrics, timer

# LightGBM categorical feature columns (handled natively — no dummies needed)
CATEGORICAL_FEATURES = ["primary_use_encoded", "meter"]


# ---------------------------------------------------------------------------
# Decision Tree
# ---------------------------------------------------------------------------

def run_decision_tree(X_train, y_train, X_val, y_val) -> dict:
    """
    Decision Tree with max_depth tuned via TimeSeriesSplit CV.
    Shallow trees tend to underfit; deep trees overfit. Tune carefully.
    """
    tscv = TimeSeriesSplit(n_splits=5)
    param_grid = {"max_depth": [4, 6, 8, 10, 12, None]}

    search = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        param_grid,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=1,
    )

    with timer("Decision Tree tuning + training") as t:
        search.fit(X_train, y_train)
    train_time = t.elapsed

    print(f"Best max_depth: {search.best_params_}")
    best_model = search.best_estimator_

    with timer("Decision Tree inference") as t:
        y_pred = best_model.predict(X_val)
    infer_time = t.elapsed

    metrics = evaluate_all(y_val, y_pred, "DecisionTree", train_time, infer_time)
    save_metrics(metrics)
    return metrics


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------

def run_random_forest(X_train, y_train, X_val, y_val) -> dict:
    """
    Random Forest with 200 trees. Fixed hyperparameters based on best practices
    for ASHRAE-scale datasets. Tuning is expensive — use these defaults.

    To tune: wrap in GridSearchCV with n_estimators and min_samples_leaf.
    """
    model = RandomForestRegressor(
        n_estimators=200,
        max_features="sqrt",         # standard RF heuristic
        min_samples_leaf=10,         # prevents overfitting on noisy hourly data
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )

    with timer("Random Forest training") as t:
        model.fit(X_train, y_train)
    train_time = t.elapsed

    with timer("Random Forest inference") as t:
        y_pred = model.predict(X_val)
    infer_time = t.elapsed

    metrics = evaluate_all(y_val, y_pred, "RandomForest", train_time, infer_time)
    save_metrics(metrics)
    return metrics


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

def run_lightgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
) -> dict:
    """
    LightGBM with early stopping on validation RMSE.

    LightGBM receives DataFrames (not numpy arrays) to support categorical features.

    Hyperparameters are tuned based on published ASHRAE benchmarks.
    Adjust num_leaves and min_child_samples for larger/smaller data subsets.
    """
    X_train = train_df[feature_cols]
    y_train = train_df[TARGET_COL].values
    X_val   = val_df[feature_cols]
    y_val   = val_df[TARGET_COL].values

    # Cast categoricals properly
    for col in categorical_features:
        X_train = X_train.copy()
        X_val   = X_val.copy()
        X_train[col] = X_train[col].astype("category")
        X_val[col]   = X_val[col].astype("category")

    lgb_train = lgb.Dataset(X_train, label=y_train, categorical_feature=categorical_features, free_raw_data=False)
    lgb_val   = lgb.Dataset(X_val,   label=y_val,   categorical_feature=categorical_features, reference=lgb_train, free_raw_data=False)

    params = {
        "objective":       "regression",
        "metric":          "rmse",
        "num_leaves":       31,
        "learning_rate":    0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq":     5,
        "min_child_samples": 20,
        "reg_alpha":         0.1,
        "reg_lambda":        0.1,
        "verbose":          -1,
        "n_jobs":           -1,
        "seed":             42,
    }

    callbacks = [
        lgb.early_stopping(stopping_rounds=50, verbose=True),
        lgb.log_evaluation(period=100),
    ]

    with timer("LightGBM training") as t:
        booster = lgb.train(
            params,
            lgb_train,
            num_boost_round=2000,
            valid_sets=[lgb_val],
            callbacks=callbacks,
        )
    train_time = t.elapsed

    with timer("LightGBM inference") as t:
        y_pred = booster.predict(X_val, num_iteration=booster.best_iteration)
    infer_time = t.elapsed

    metrics = evaluate_all(y_val, y_pred, "LightGBM", train_time, infer_time)
    save_metrics(metrics)

    # Store booster for SHAP analysis
    return metrics, booster


# ---------------------------------------------------------------------------
# Run all tree models
# ---------------------------------------------------------------------------

def run_all_trees(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """
    Train and evaluate all 3 tree models.

    Returns
    -------
    list of metric dicts, and the LightGBM booster (for SHAP)
    """
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df[TARGET_COL].values
    X_val   = val_df[FEATURE_COLS].values
    y_val   = val_df[TARGET_COL].values

    results = []
    results.append(run_decision_tree(X_train, y_train, X_val, y_val))
    results.append(run_random_forest(X_train, y_train, X_val, y_val))

    lgbm_metrics, lgbm_booster = run_lightgbm(train_df, val_df)
    results.append(lgbm_metrics)

    return results, lgbm_booster
