"""
run_learning_curves.py
----------------------
Sample complexity analysis — trains OLS, Random Forest, and LightGBM
on increasing fractions of the training set.

Usage:
    python experiments/run_learning_curves.py [--sites 0 1 2]

Outputs:
    results/learning_curve_data.csv
    report/figures/learning_curves.png
"""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features import build_features
from src.data_loader import load_raw
from src.preprocessing import preprocess, train_val_split
from src.learning_curves import run_and_plot_learning_curves

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def main(sites=None):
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
    results = run_and_plot_learning_curves(train_df, val_df)

    print("\n=== Learning Curve Summary ===")
    print(results.pivot(index="fraction", columns="model", values="rmse").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="*", type=int, default=None,
                        help="Site IDs to include. Omit for all sites.")
    args = parser.parse_args()
    main(sites=args.sites)
