"""
shap_analysis.py
----------------
SHAP (SHapley Additive exPlanations) analysis for the LightGBM model.

Generates:
  1. Bar chart: mean |SHAP| per feature (global importance)
  2. Beeswarm / summary plot: SHAP value distribution
  3. Dependence plots for top 3 features (air_temperature, hour, meter_lag_24h)
  4. Per-meter-type SHAP importance comparison

Requires: shap, matplotlib, and a trained LightGBM booster.
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path

from src.features import FEATURE_COLS, TARGET_COL

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "shap_plots"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TOP_FEATURES = ["air_temperature", "hour", "meter_lag_24h"]   # features for dependence plots
METER_LABELS = {0: "Electricity", 1: "Chilled Water", 2: "Steam", 3: "Hot Water"}


# ---------------------------------------------------------------------------
# Core SHAP computation
# ---------------------------------------------------------------------------

def compute_shap_values(
    booster,
    val_df: pd.DataFrame,
    max_samples: int = 10_000,
) -> tuple[shap.Explanation, pd.DataFrame]:
    """
    Compute SHAP values for the LightGBM booster on validation data.

    Parameters
    ----------
    booster    : trained lgb.Booster
    val_df     : validation DataFrame with FEATURE_COLS
    max_samples: subsample validation rows for speed (SHAP is O(n))

    Returns
    -------
    shap_values : shap.Explanation object
    X_shap      : sampled feature DataFrame
    """
    if len(val_df) > max_samples:
        X_shap = val_df[FEATURE_COLS].sample(max_samples, random_state=42).copy()
    else:
        X_shap = val_df[FEATURE_COLS].copy()

    explainer   = shap.TreeExplainer(booster)
    shap_values = explainer(X_shap)
    print(f"SHAP computed on {len(X_shap):,} samples.")
    return shap_values, X_shap


# ---------------------------------------------------------------------------
# Plot 1 — Mean |SHAP| bar chart
# ---------------------------------------------------------------------------

def plot_mean_shap_bar(shap_values: shap.Explanation, filename: str = "shap_bar.png") -> None:
    """Bar chart of mean absolute SHAP values per feature (global importance)."""
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.bar(shap_values, ax=ax, show=False)
    ax.set_title("Global Feature Importance (Mean |SHAP|) — LightGBM", fontsize=13)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


# ---------------------------------------------------------------------------
# Plot 2 — Beeswarm summary plot
# ---------------------------------------------------------------------------

def plot_beeswarm(shap_values: shap.Explanation, filename: str = "shap_beeswarm.png") -> None:
    """Beeswarm plot showing SHAP value distribution per feature."""
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, ax=ax, show=False)
    ax.set_title("SHAP Value Distribution — LightGBM", fontsize=13)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {RESULTS_DIR / filename}")


# ---------------------------------------------------------------------------
# Plot 3 — Dependence plots for top 3 features
# ---------------------------------------------------------------------------

def plot_dependence(
    shap_values: shap.Explanation,
    X_shap: pd.DataFrame,
    features: list[str] = TOP_FEATURES,
) -> None:
    """Dependence plot for each of the top features."""
    for feat in features:
        if feat not in X_shap.columns:
            print(f"Skipping dependence plot for '{feat}' — not in features.")
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.scatter(shap_values[:, feat], ax=ax, show=False)
        ax.set_title(f"SHAP Dependence: {feat}", fontsize=13)
        plt.tight_layout()
        fname = f"shap_dep_{feat}.png"
        fig.savefig(RESULTS_DIR / fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {RESULTS_DIR / fname}")


# ---------------------------------------------------------------------------
# Plot 4 — Per-meter-type SHAP importance
# ---------------------------------------------------------------------------

def plot_shap_by_meter_type(
    booster,
    val_df: pd.DataFrame,
    max_samples_per_meter: int = 2500,
) -> None:
    """
    Compute and compare SHAP importances separately for each meter type.
    Shows whether feature rankings shift between electricity, steam, etc.
    """
    meter_types = sorted(val_df["meter"].unique())
    fig, axes = plt.subplots(1, len(meter_types), figsize=(6 * len(meter_types), 6), sharey=True)

    explainer = shap.TreeExplainer(booster)

    for ax, meter in zip(axes, meter_types):
        subset = val_df[val_df["meter"] == meter]
        if len(subset) > max_samples_per_meter:
            subset = subset.sample(max_samples_per_meter, random_state=42)
        X_sub = subset[FEATURE_COLS].copy()
        sv    = explainer.shap_values(X_sub)

        mean_abs = np.abs(sv).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[-10:]       # top 10 features
        ax.barh([FEATURE_COLS[i] for i in top_idx], mean_abs[top_idx])
        ax.set_title(f"{METER_LABELS.get(meter, meter)}", fontsize=11)
        ax.set_xlabel("Mean |SHAP|")

    plt.suptitle("SHAP Importance by Meter Type — LightGBM", fontsize=13, y=1.02)
    plt.tight_layout()
    fname = "shap_by_meter_type.png"
    fig.savefig(RESULTS_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {RESULTS_DIR / fname}")


# ---------------------------------------------------------------------------
# Convenience wrapper — run all SHAP plots
# ---------------------------------------------------------------------------

def run_shap_analysis(booster, val_df: pd.DataFrame) -> None:
    """Run all SHAP analyses and save all plots."""
    print("Computing SHAP values...")
    shap_values, X_shap = compute_shap_values(booster, val_df)

    print("Generating SHAP bar chart...")
    plot_mean_shap_bar(shap_values)

    print("Generating SHAP beeswarm plot...")
    plot_beeswarm(shap_values)

    print("Generating SHAP dependence plots...")
    plot_dependence(shap_values, X_shap)

    print("Generating per-meter-type SHAP...")
    plot_shap_by_meter_type(booster, val_df)

    print("SHAP analysis complete.")
