"""
imputation_experiment.py
------------------------
Tests whether different missing-value imputation strategies meaningfully
affect model performance (addresses professor's Suggestion #2).

Missing columns in ASHRAE GEPIII:
  - year_built  : ~60% missing → categorical / numeric metadata
  - floor_count : ~75% missing → excluded from features (too sparse)
  - cloud_coverage   : ~40% missing → continuous weather feature
  - precip_depth_1_hr: ~30% missing → continuous weather feature

Imputation strategies compared for year_built:
  1. site_median    : site-level median (our default)
  2. global_median  : single global median
  3. knn            : KNN imputer (k=5) using correlated building features
  4. mice           : IterativeImputer (MICE — multivariate imputation)
  5. constant_2000  : fill with a fixed constant (naive baseline)

Imputation strategies compared for weather columns:
  1. linear_interp  : per-site linear interpolation (our default)
  2. ffill_bfill    : forward fill, then backward fill
  3. global_median  : fill with the site-level median of each weather column
  4. knn_weather    : KNN across weather columns

For each combination, LightGBM is trained and val RMSE is recorded.

Outputs:
  - results/imputation_experiment.csv : RMSE per strategy combination
  - report/figures/imputation_heatmap.png : heatmap of RMSE differences
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 — must come before IterativeImputer import
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

from src.features import FEATURE_COLS, TARGET_COL, build_features
from src.evaluate import back_transform
from src.models.tree_models import CATEGORICAL_FEATURES
from src.preprocessing import (
    remove_anomalies,
    log_transform_target,
    train_val_split,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
REPORT_DIR  = Path(__file__).resolve().parents[1] / "report" / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

WEATHER_COLS = [
    "air_temperature", "dew_temperature", "wind_speed",
    "cloud_coverage", "precip_depth_1_hr",
]


# ---------------------------------------------------------------------------
# year_built imputation strategies
# ---------------------------------------------------------------------------

def impute_year_built_site_median(df: pd.DataFrame) -> pd.DataFrame:
    """Default: site-level median."""
    site_med = df.groupby("site_id")["year_built"].transform("median")
    df["year_built"] = df["year_built"].fillna(site_med)
    df["year_built"] = df["year_built"].fillna(df["year_built"].median())
    return df


def impute_year_built_global_median(df: pd.DataFrame) -> pd.DataFrame:
    """Global median — ignores site-level variation."""
    df["year_built"] = df["year_built"].fillna(df["year_built"].median())
    return df


def impute_year_built_knn(df: pd.DataFrame) -> pd.DataFrame:
    """
    KNN imputation using correlated building features:
    site_id, primary_use (encoded), square_feet.
    """
    le = LabelEncoder()
    df = df.copy()
    df["_pu_enc"] = le.fit_transform(df["primary_use"].astype(str))
    feat_cols = ["site_id", "_pu_enc", "square_feet", "year_built"]
    imputer = KNNImputer(n_neighbors=5)
    imputed = imputer.fit_transform(df[feat_cols])
    df["year_built"] = imputed[:, -1]
    df = df.drop(columns=["_pu_enc"])
    return df


def impute_year_built_mice(df: pd.DataFrame) -> pd.DataFrame:
    """
    MICE (Multiple Imputation by Chained Equations) via IterativeImputer.
    Uses site_id, square_feet, primary_use encoding as predictors.
    """
    le = LabelEncoder()
    df = df.copy()
    df["_pu_enc"] = le.fit_transform(df["primary_use"].astype(str))
    feat_cols = ["site_id", "_pu_enc", "square_feet", "year_built"]
    imputer = IterativeImputer(max_iter=10, random_state=42)
    imputed = imputer.fit_transform(df[feat_cols])
    df["year_built"] = imputed[:, -1]
    df = df.drop(columns=["_pu_enc"])
    return df


def impute_year_built_constant(df: pd.DataFrame, constant: float = 2000.0) -> pd.DataFrame:
    """Naive baseline: fill all missing year_built with a constant."""
    df["year_built"] = df["year_built"].fillna(constant)
    return df


YEAR_BUILT_STRATEGIES = {
    "site_median":   impute_year_built_site_median,
    "global_median": impute_year_built_global_median,
    "knn":           impute_year_built_knn,
    "mice":          impute_year_built_mice,
    "constant_2000": impute_year_built_constant,
}


# ---------------------------------------------------------------------------
# Weather imputation strategies
# ---------------------------------------------------------------------------

def impute_weather_linear(df: pd.DataFrame) -> pd.DataFrame:
    """Default: per-site linear interpolation."""
    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    for col in [c for c in WEATHER_COLS if c in df.columns]:
        df[col] = (
            df.groupby("site_id")[col]
            .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
        )
    return df


def impute_weather_ffill(df: pd.DataFrame) -> pd.DataFrame:
    """Forward fill then backward fill within each site."""
    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    for col in [c for c in WEATHER_COLS if c in df.columns]:
        df[col] = (
            df.groupby("site_id")[col]
            .transform(lambda s: s.ffill().bfill())
        )
    return df


def impute_weather_site_median(df: pd.DataFrame) -> pd.DataFrame:
    """Site-level median for each weather column."""
    for col in [c for c in WEATHER_COLS if c in df.columns]:
        site_med = df.groupby("site_id")[col].transform("median")
        df[col] = df[col].fillna(site_med)
        df[col] = df[col].fillna(df[col].median())
    return df


def impute_weather_knn(df: pd.DataFrame) -> pd.DataFrame:
    """
    KNN imputation across weather columns.
    More expensive — uses all available weather cols as neighbors.
    Only applied to rows/columns with missing values.
    """
    w_cols = [c for c in WEATHER_COLS if c in df.columns]
    imputer = KNNImputer(n_neighbors=5)
    df = df.copy()
    df[w_cols] = imputer.fit_transform(df[w_cols])
    return df


WEATHER_STRATEGIES = {
    "linear_interp": impute_weather_linear,
    "ffill_bfill":   impute_weather_ffill,
    "site_median":   impute_weather_site_median,
    "knn_weather":   impute_weather_knn,
}


# ---------------------------------------------------------------------------
# LightGBM evaluation helper
# ---------------------------------------------------------------------------

def _eval_lgbm(train_df: pd.DataFrame, val_df: pd.DataFrame) -> float:
    """Train LightGBM on given DataFrames and return validation RMSE."""
    X_tr = train_df[FEATURE_COLS].copy()
    X_va = val_df[FEATURE_COLS].copy()
    for col in CATEGORICAL_FEATURES:
        X_tr[col] = X_tr[col].astype("category")
        X_va[col] = X_va[col].astype("category")

    ds_tr = lgb.Dataset(X_tr, label=train_df[TARGET_COL].values,
                         categorical_feature=CATEGORICAL_FEATURES)
    ds_va = lgb.Dataset(X_va, label=val_df[TARGET_COL].values,
                         categorical_feature=CATEGORICAL_FEATURES, reference=ds_tr)

    params = {"objective": "regression", "metric": "rmse",
              "num_leaves": 31, "learning_rate": 0.05,
              "feature_fraction": 0.8, "verbose": -1, "seed": 42}

    callbacks = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)]
    booster = lgb.train(params, ds_tr, num_boost_round=1000,
                        valid_sets=[ds_va], callbacks=callbacks)
    preds = booster.predict(X_va, num_iteration=booster.best_iteration)
    return float(np.sqrt(np.mean(
        (back_transform(val_df[TARGET_COL].values) - back_transform(preds)) ** 2
    )))


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_imputation_experiment(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    For every combination of (year_built strategy × weather strategy),
    apply imputation → feature engineering → LightGBM → record RMSE.

    Parameters
    ----------
    raw_df : Raw merged DataFrame (BEFORE any imputation or feature engineering).
             This must be the output of data_loader.load_raw(), after
             remove_anomalies() but before imputation.

    Returns
    -------
    pd.DataFrame with columns: year_built_strategy, weather_strategy, rmse
    """
    # Remove anomalies first (shared across all experiments)
    raw_df = remove_anomalies(raw_df.copy())

    records = []
    n_total = len(YEAR_BUILT_STRATEGIES) * len(WEATHER_STRATEGIES)
    i = 0

    for yb_name, yb_fn in YEAR_BUILT_STRATEGIES.items():
        for w_name, w_fn in WEATHER_STRATEGIES.items():
            i += 1
            print(f"\n[{i}/{n_total}] year_built={yb_name}, weather={w_name}")

            try:
                df = raw_df.copy()

                # Apply imputation
                df = yb_fn(df)
                df = w_fn(df)

                # Drop floor_count (always excluded)
                if "floor_count" in df.columns:
                    df = df.drop(columns=["floor_count"])

                # Log-transform target
                df = log_transform_target(df)

                # Feature engineering
                df = build_features(df)

                # Split
                train_df, val_df = train_val_split(df)

                # Evaluate
                rmse = _eval_lgbm(train_df, val_df)
                print(f"  → RMSE = {rmse:.4f}")
                records.append({
                    "year_built_strategy": yb_name,
                    "weather_strategy":    w_name,
                    "rmse":                rmse,
                })

            except Exception as e:
                print(f"  ✗ Failed: {e}")
                records.append({
                    "year_built_strategy": yb_name,
                    "weather_strategy":    w_name,
                    "rmse":                float("nan"),
                })

    out_df = pd.DataFrame(records)
    out_file = RESULTS_DIR / "imputation_experiment.csv"
    out_df.to_csv(out_file, index=False)
    print(f"\nImputation experiment results saved to {out_file}")
    return out_df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_imputation_heatmap(df: pd.DataFrame, filename: str = "imputation_heatmap.png") -> None:
    """
    Heatmap of validation RMSE for each (year_built × weather) imputation combo.
    Color scale: lower RMSE = better (green).
    Annotated with the actual RMSE values.
    """
    pivot = df.pivot(
        index="year_built_strategy",
        columns="weather_strategy",
        values="rmse",
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(
        pivot,
        annot=True, fmt=".3f",
        cmap="RdYlGn_r",        # red=high RMSE (bad), green=low RMSE (good)
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Validation RMSE (kWh)"},
    )
    ax.set_title("Imputation Strategy Comparison — LightGBM Validation RMSE",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Weather Imputation Strategy", fontsize=11)
    ax.set_ylabel("year_built Imputation Strategy", fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    out = REPORT_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Imputation heatmap saved to {out}")


def plot_imputation_bars(df: pd.DataFrame, filename: str = "imputation_bars.png") -> None:
    """
    Supplementary bar chart: RMSE range per year_built strategy (marginal effect).
    Shows whether year_built imputation choice matters more than weather choice.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, col, title in zip(
        axes,
        ["year_built_strategy", "weather_strategy"],
        ["year_built Imputation", "Weather Imputation"],
    ):
        grp = df.groupby(col)["rmse"].agg(["mean", "min", "max"]).reset_index()
        grp = grp.sort_values("mean")
        colors = ["#5c8ee0" if v == grp["mean"].min() else "#b0c4de" for v in grp["mean"]]
        bars = ax.bar(grp[col], grp["mean"], color=colors, edgecolor="white",
                      linewidth=0.8, zorder=3)
        ax.errorbar(
            range(len(grp)), grp["mean"],
            yerr=[grp["mean"] - grp["min"], grp["max"] - grp["mean"]],
            fmt="none", color="black", capsize=4, linewidth=1.2, zorder=4
        )
        ax.set_title(f"RMSE by {title}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Mean Validation RMSE (kWh)", fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.set_ylim(bottom=0)

        # Label best bar
        best_idx = grp["mean"].idxmin()
        ax.annotate("★ Best", xy=(best_idx, grp.loc[best_idx, "mean"]),
                    xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, color="#1a6b2e", fontweight="bold")

    plt.tight_layout()
    out = REPORT_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Imputation bar chart saved to {out}")


def run_and_plot_imputation_experiment(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Convenience wrapper: run experiment + generate all plots."""
    df = run_imputation_experiment(raw_df)
    plot_imputation_heatmap(df)
    plot_imputation_bars(df)
    return df
