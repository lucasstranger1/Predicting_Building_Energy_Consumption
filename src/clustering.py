"""
clustering.py
-------------
K-means clustering of buildings by hourly consumption profiles,
followed by per-cluster LightGBM training.

Workflow:
  1. Compute normalized average hourly profile (24-dim) per building
  2. Find optimal k with elbow method (k=3 to 10)
  3. Assign each building to a cluster
  4. Train a separate LightGBM per cluster
  5. Compare cluster-specific vs. global LightGBM RMSE

This tests whether buildings with similar consumption patterns
benefit from specialized models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

from src.features import FEATURE_COLS, TARGET_COL
from src.evaluate import evaluate_all, save_metrics, timer, back_transform
from src.models.tree_models import CATEGORICAL_FEATURES

from pathlib import Path
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
REPORT_DIR  = Path(__file__).resolve().parents[1] / "report" / "figures"


# ---------------------------------------------------------------------------
# Step 1 — Build building hourly profiles
# ---------------------------------------------------------------------------

def compute_hourly_profiles(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the normalized mean meter_reading per hour-of-day per building.

    Returns a DataFrame with index=building_id and columns=hour_0..hour_23.
    Each row is L2-normalized (unit vector), removing the effect of scale.
    """
    # Mean meter_reading per (building_id, hour)
    profile = (
        train_df.groupby(["building_id", "hour"])["meter_reading"]
        .mean()
        .unstack(level="hour")
        .fillna(0)
    )
    profile.columns = [f"hour_{h}" for h in profile.columns]

    # L2-normalize each building's profile
    norms = np.linalg.norm(profile.values, axis=1, keepdims=True)
    norms[norms == 0] = 1          # avoid divide-by-zero for flat meters
    profile_norm = pd.DataFrame(
        profile.values / norms,
        index=profile.index,
        columns=profile.columns,
    )
    return profile_norm


# ---------------------------------------------------------------------------
# Step 2 — Elbow method to find optimal k
# ---------------------------------------------------------------------------

def find_optimal_k(profiles: pd.DataFrame, k_range=range(3, 11)) -> int:
    """
    Compute within-cluster sum of squares (inertia) for k in k_range.
    Plot elbow curve and return the suggested optimal k.
    """
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(profiles.values)
        inertias.append(km.inertia_)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(k_range), inertias, marker="o", linewidth=2)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster SS)")
    ax.set_title("K-Means Elbow Curve — Building Hourly Profiles")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(REPORT_DIR / "kmeans_elbow.png", dpi=150)
    plt.close()
    print(f"Elbow plot saved to {REPORT_DIR / 'kmeans_elbow.png'}")

    # Simple elbow detection: largest second derivative
    second_diff = np.diff(np.diff(inertias))
    optimal_k   = list(k_range)[np.argmax(second_diff) + 1]
    print(f"Suggested optimal k = {optimal_k}")
    return optimal_k


# ---------------------------------------------------------------------------
# Step 3 — Assign clusters
# ---------------------------------------------------------------------------

def assign_clusters(profiles: pd.DataFrame, k: int) -> pd.Series:
    """
    Fit K-Means with k clusters and return a Series mapping building_id → cluster_id.
    """
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(profiles.values)
    labels = pd.Series(km.labels_, index=profiles.index, name="cluster_id")
    print(f"Cluster sizes:\n{labels.value_counts().sort_index()}")
    return labels


# ---------------------------------------------------------------------------
# Step 4 — Train per-cluster LightGBM
# ---------------------------------------------------------------------------

def train_cluster_lgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cluster_col: str = "cluster_id",
) -> dict:
    """
    Train one LightGBM per cluster and evaluate per-cluster + aggregate RMSE.

    Parameters
    ----------
    train_df, val_df : DataFrames with 'cluster_id' column added.
        Call assign_clusters() and merge result before calling this function.

    Returns
    -------
    dict with per-cluster metrics and aggregate metrics
    """
    clusters = sorted(train_df[cluster_col].unique())
    all_true, all_pred = [], []
    cluster_metrics = {}

    lgb_params = {
        "objective":       "regression",
        "metric":          "rmse",
        "num_leaves":      31,
        "learning_rate":   0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq":    5,
        "verbose":        -1,
        "seed":            42,
    }

    with timer("Clustered LightGBM training") as t:
        for c in clusters:
            tr = train_df[train_df[cluster_col] == c]
            va = val_df[val_df[cluster_col] == c]

            if len(tr) < 100 or len(va) < 10:
                print(f"Cluster {c}: too few samples, skipping.")
                continue

            X_tr = tr[FEATURE_COLS].copy()
            X_va = va[FEATURE_COLS].copy()
            for col in CATEGORICAL_FEATURES:
                X_tr[col] = X_tr[col].astype("category")
                X_va[col] = X_va[col].astype("category")

            ds_tr = lgb.Dataset(X_tr, label=tr[TARGET_COL].values, categorical_feature=CATEGORICAL_FEATURES)
            ds_va = lgb.Dataset(X_va, label=va[TARGET_COL].values, categorical_feature=CATEGORICAL_FEATURES, reference=ds_tr)

            callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
            booster = lgb.train(lgb_params, ds_tr, num_boost_round=2000, valid_sets=[ds_va], callbacks=callbacks)

            y_pred_c = booster.predict(X_va, num_iteration=booster.best_iteration)
            y_true_c = va[TARGET_COL].values

            all_true.extend(y_true_c)
            all_pred.extend(y_pred_c)

            y_t = back_transform(y_true_c)
            y_p = back_transform(y_pred_c)
            cluster_rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
            cluster_metrics[f"cluster_{c}"] = cluster_rmse
            print(f"  Cluster {c}: n_buildings={tr['building_id'].nunique()}, RMSE={cluster_rmse:.4f}")

    train_time = t.elapsed

    with timer("Clustered LightGBM inference (aggregate)") as t:
        pass  # already collected above
    infer_time = t.elapsed

    aggregate = evaluate_all(
        np.array(all_true), np.array(all_pred),
        "LightGBM_Clustered", train_time, infer_time
    )
    save_metrics(aggregate)
    return {"aggregate": aggregate, "per_cluster": cluster_metrics}


# ---------------------------------------------------------------------------
# Convenience wrapper — run full clustering experiment
# ---------------------------------------------------------------------------

def run_clustering_experiment(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    """Full pipeline: profile → elbow → assign → train per-cluster LightGBM."""
    print("Computing building hourly profiles...")
    profiles = compute_hourly_profiles(train_df)

    print("Finding optimal k...")
    optimal_k = find_optimal_k(profiles)

    print(f"Assigning clusters (k={optimal_k})...")
    cluster_labels = assign_clusters(profiles, k=optimal_k)

    # Merge cluster labels onto train/val
    train_df = train_df.merge(cluster_labels.rename("cluster_id"), on="building_id", how="left")
    val_df   = val_df.merge(cluster_labels.rename("cluster_id"),   on="building_id", how="left")

    print("Training per-cluster LightGBM...")
    results = train_cluster_lgbm(train_df, val_df)
    return results
