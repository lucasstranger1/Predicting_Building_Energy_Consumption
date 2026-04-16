"""
run_all.py
----------
Orchestrate all experiments sequentially.
Results are appended to results/metrics_summary.csv after each model.

Usage:
    python experiments/run_all.py [--sites 0 1 2] [--skip-arima] [--skip-lstm]
"""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features import build_features
from src.data_loader import load_raw
from src.preprocessing import preprocess, train_val_split
from src.models.linear_models import run_all_linear
from src.models.tree_models import run_all_trees
from src.models.timeseries_models import run_arima, run_lstm
from src.models.mlp_model import run_mlp
from src.clustering import run_clustering_experiment
from src.shap_analysis import run_shap_analysis
from src.learning_curves import run_and_plot_learning_curves
from src.imputation_experiment import run_and_plot_imputation_experiment
from src.data_loader import load_raw

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
RESULTS   = Path(__file__).resolve().parents[1] / "results"


def main(sites=None, skip_arima=False, skip_lstm=False,
         skip_learning_curves=False, skip_imputation=False):
    # ------------------------------------------------------------------ data
    cache_file = PROCESSED / "features_subset.parquet"
    if cache_file.exists():
        print(f"Loading cached features from {cache_file} ...")
        df = pd.read_parquet(cache_file)
    else:
        raw = load_raw(sites=sites)
        df  = preprocess(raw)
        df  = build_features(df)
        PROCESSED.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file, index=False)

    train_df, val_df = train_val_split(df)

    # ------------------------------------------------------- linear models
    print("\n" + "="*60)
    print("PHASE 3 — Linear Models")
    print("="*60)
    run_all_linear(train_df, val_df)

    # --------------------------------------------------------- tree models
    print("\n" + "="*60)
    print("PHASE 4 — Tree Models")
    print("="*60)
    _, lgbm_booster = run_all_trees(train_df, val_df)

    # -------------------------------------------------- time series models
    if not skip_arima:
        print("\n" + "="*60)
        print("PHASE 5a — ARIMA")
        print("="*60)
        run_arima(train_df, val_df)

    if not skip_lstm:
        print("\n" + "="*60)
        print("PHASE 5b — LSTM")
        print("="*60)
        run_lstm(train_df, val_df)

    # -------------------------------------------------------------- MLP
    print("\n" + "="*60)
    print("PHASE 6 — MLP")
    print("="*60)
    run_mlp(train_df, val_df)

    # ------------------------------------------------------- clustering
    print("\n" + "="*60)
    print("PHASE 7 — Clustering Experiment")
    print("="*60)
    run_clustering_experiment(train_df, val_df)

    # ----------------------------------------------------------- SHAP
    print("\n" + "="*60)
    print("PHASE 8 — SHAP Analysis")
    print("="*60)
    if lgbm_booster is not None:
        run_shap_analysis(lgbm_booster, val_df)

    # ------------------------------------------------- learning curves
    if not skip_learning_curves:
        print("\n" + "="*60)
        print("PHASE 9 — Sample Complexity Curves")
        print("="*60)
        run_and_plot_learning_curves(train_df, val_df)

    # ----------------------------------------------- imputation study
    if not skip_imputation:
        print("\n" + "="*60)
        print("PHASE 10 — Imputation Experiment (loads raw data)")
        print("="*60)
        raw_df = load_raw(sites=sites)
        run_and_plot_imputation_experiment(raw_df)

    # ------------------------------------------------- final summary
    metrics_file = RESULTS / "metrics_summary.csv"
    if metrics_file.exists():
        summary = pd.read_csv(metrics_file)
        print("\n" + "="*60)
        print("FINAL RESULTS SUMMARY")
        print("="*60)
        print(summary.sort_values("rmse").to_string(index=False))
    else:
        print("No metrics summary found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites",               nargs="*", type=int, default=None)
    parser.add_argument("--skip-arima",          action="store_true")
    parser.add_argument("--skip-lstm",           action="store_true")
    parser.add_argument("--skip-learning-curves",action="store_true")
    parser.add_argument("--skip-imputation",     action="store_true")
    args = parser.parse_args()
    main(
        sites=args.sites,
        skip_arima=args.skip_arima,
        skip_lstm=args.skip_lstm,
        skip_learning_curves=args.skip_learning_curves,
        skip_imputation=args.skip_imputation,
    )
