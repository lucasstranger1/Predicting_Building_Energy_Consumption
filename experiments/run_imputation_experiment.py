"""
run_imputation_experiment.py
----------------------------
Compare multiple missing-value imputation strategies and their effect
on LightGBM validation RMSE.

Strategies tested:
  year_built : site_median, global_median, knn, mice, constant_2000
  weather    : linear_interp, ffill_bfill, site_median, knn_weather

Total: 5 × 4 = 20 LightGBM training runs.

Usage:
    python experiments/run_imputation_experiment.py [--sites 0 1 2]

    # IMPORTANT: --sites is strongly recommended here.
    # Running on all 20M rows × 20 combinations will be very slow.
    # Use 2-3 sites for a representative but fast experiment.

Outputs:
    results/imputation_experiment.csv
    report/figures/imputation_heatmap.png
    report/figures/imputation_bars.png
"""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_raw
from src.imputation_experiment import run_and_plot_imputation_experiment


def main(sites=None):
    # NOTE: We load raw data (not cached) because each run needs
    # a different imputation applied before feature engineering.
    print("Loading raw data (required for imputation experiment — cannot use parquet cache)...")
    raw_df = load_raw(sites=sites)

    results = run_and_plot_imputation_experiment(raw_df)

    print("\n=== Imputation Experiment Results ===")
    pivot = results.pivot(
        index="year_built_strategy",
        columns="weather_strategy",
        values="rmse",
    )
    print(pivot.to_string())

    best = results.loc[results["rmse"].idxmin()]
    print(f"\nBest combination: year_built={best['year_built_strategy']}, "
          f"weather={best['weather_strategy']} → RMSE={best['rmse']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sites", nargs="*", type=int, default=None,
        help="Recommended: use 2-3 sites (e.g. --sites 0 1 2) to keep runtime manageable.",
    )
    args = parser.parse_args()
    main(sites=args.sites)
