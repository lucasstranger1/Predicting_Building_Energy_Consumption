"""
learning_curves.py
------------------
Sample complexity analysis: train models on increasing fractions of the
training set and measure validation RMSE at each size.

Answers the question: "Do we have enough data? Would more data help?"

Models compared:
  - OLS          (linear baseline)
  - Random Forest
  - LightGBM     (main model)

Training fractions: [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.85, 1.00]

Outputs:
  - results/learning_curve_data.csv   : RMSE per model per fraction
  - report/figures/learning_curves.png: plotted curves
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path
import time

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from src.features import FEATURE_COLS, TARGET_COL
from src.evaluate import back_transform
from src.models.tree_models import CATEGORICAL_FEATURES

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
REPORT_DIR  = Path(__file__).resolve().parents[1] / "report" / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FRACTIONS = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.85, 1.00]


# ---------------------------------------------------------------------------
# Per-fraction RMSE helpers
# ---------------------------------------------------------------------------

def _rmse_original(y_true_log, y_pred_log):
    return float(np.sqrt(np.mean(
        (back_transform(y_true_log) - back_transform(y_pred_log)) ** 2
    )))


def _train_ols(X_tr, y_tr, X_va, y_va):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    model  = LinearRegression()
    model.fit(X_tr_s, y_tr)
    return _rmse_original(y_va, model.predict(X_va_s))


def _train_rf(X_tr, y_tr, X_va, y_va):
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=10,
                                  n_jobs=-1, random_state=42)
    model.fit(X_tr, y_tr)
    return _rmse_original(y_va, model.predict(X_va))


def _train_lgbm(train_sub: pd.DataFrame, val_df: pd.DataFrame) -> float:
    X_tr = train_sub[FEATURE_COLS].copy()
    X_va = val_df[FEATURE_COLS].copy()
    for col in CATEGORICAL_FEATURES:
        X_tr[col] = X_tr[col].astype("category")
        X_va[col] = X_va[col].astype("category")

    ds_tr = lgb.Dataset(X_tr, label=train_sub[TARGET_COL].values,
                         categorical_feature=CATEGORICAL_FEATURES)
    ds_va = lgb.Dataset(X_va, label=val_df[TARGET_COL].values,
                         categorical_feature=CATEGORICAL_FEATURES, reference=ds_tr)

    params = {"objective": "regression", "metric": "rmse",
              "num_leaves": 31, "learning_rate": 0.05,
              "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 5, "verbose": -1, "seed": 42}

    callbacks = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)]
    booster = lgb.train(params, ds_tr, num_boost_round=1000,
                        valid_sets=[ds_va], callbacks=callbacks)
    preds = booster.predict(X_va, num_iteration=booster.best_iteration)
    return _rmse_original(val_df[TARGET_COL].values, preds)


# ---------------------------------------------------------------------------
# Main learning curve function
# ---------------------------------------------------------------------------

def run_learning_curves(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fractions: list[float] = TRAIN_FRACTIONS,
) -> pd.DataFrame:
    """
    Train OLS, Random Forest, and LightGBM on increasing fractions of the
    training set. Records validation RMSE and training time at each fraction.

    Parameters
    ----------
    train_df  : Full training DataFrame (already feature-engineered).
    val_df    : Validation DataFrame.
    fractions : List of training fractions in (0, 1].

    Returns
    -------
    pd.DataFrame with columns: fraction, n_samples, model, rmse, train_time_sec
    """
    X_val = val_df[FEATURE_COLS].values
    y_val = val_df[TARGET_COL].values
    n_total = len(train_df)

    records = []

    for frac in fractions:
        n_samples = max(int(n_total * frac), 100)
        # Chronological subsample: take the FIRST n_samples rows
        # (preserves temporal ordering — no leakage)
        sub = train_df.iloc[:n_samples]

        X_tr = sub[FEATURE_COLS].values
        y_tr = sub[TARGET_COL].values

        print(f"\nFraction {frac:.0%}  →  {n_samples:,} training samples")

        # OLS
        t0 = time.perf_counter()
        rmse_ols = _train_ols(X_tr, y_tr, X_val, y_val)
        records.append({"fraction": frac, "n_samples": n_samples,
                        "model": "OLS", "rmse": rmse_ols,
                        "train_time_sec": time.perf_counter() - t0})
        print(f"  OLS       RMSE={rmse_ols:.4f}")

        # Random Forest
        t0 = time.perf_counter()
        rmse_rf = _train_rf(X_tr, y_tr, X_val, y_val)
        records.append({"fraction": frac, "n_samples": n_samples,
                        "model": "RandomForest", "rmse": rmse_rf,
                        "train_time_sec": time.perf_counter() - t0})
        print(f"  RF        RMSE={rmse_rf:.4f}")

        # LightGBM
        t0 = time.perf_counter()
        rmse_lgb = _train_lgbm(sub, val_df)
        records.append({"fraction": frac, "n_samples": n_samples,
                        "model": "LightGBM", "rmse": rmse_lgb,
                        "train_time_sec": time.perf_counter() - t0})
        print(f"  LightGBM  RMSE={rmse_lgb:.4f}")

    df_results = pd.DataFrame(records)
    out_file = RESULTS_DIR / "learning_curve_data.csv"
    df_results.to_csv(out_file, index=False)
    print(f"\nLearning curve data saved to {out_file}")
    return df_results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_learning_curves(df: pd.DataFrame, filename: str = "learning_curves.png") -> None:
    """
    Plot RMSE vs. training set size for all models.
    Also includes a secondary x-axis showing fraction (%).

    Saved to: report/figures/learning_curves.png
    """
    COLORS = {"OLS": "#e05c5c", "RandomForest": "#5c8ee0", "LightGBM": "#5cbf7a"}
    MARKER = {"OLS": "o", "RandomForest": "s", "LightGBM": "^"}

    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name, grp in df.groupby("model"):
        grp = grp.sort_values("n_samples")
        ax.plot(
            grp["n_samples"], grp["rmse"],
            marker=MARKER.get(model_name, "o"),
            linewidth=2.2, markersize=7,
            color=COLORS.get(model_name, "gray"),
            label=model_name,
        )

    ax.set_xlabel("Training Set Size (# hourly observations)", fontsize=12)
    ax.set_ylabel("Validation RMSE (kWh, original scale)", fontsize=12)
    ax.set_title("Sample Complexity Curves — Energy Consumption Prediction", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    # Annotate the rightmost point with final RMSE
    for model_name, grp in df.groupby("model"):
        last = grp.sort_values("n_samples").iloc[-1]
        ax.annotate(
            f"{last['rmse']:.3f}",
            xy=(last["n_samples"], last["rmse"]),
            xytext=(8, -4), textcoords="offset points",
            fontsize=9, color=COLORS.get(model_name, "gray"),
        )

    plt.tight_layout()
    out = REPORT_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Learning curve plot saved to {out}")


def run_and_plot_learning_curves(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> pd.DataFrame:
    """Convenience wrapper: compute + plot."""
    df = run_learning_curves(train_df, val_df)
    plot_learning_curves(df)
    return df
