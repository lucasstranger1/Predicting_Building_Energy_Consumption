"""
run_linear.py
-------------
Run all 4 linear models (OLS, Ridge, Lasso, ElasticNet).

Usage:
    python experiments/run_linear.py [--sites 0 1 2]
"""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq
import pandas as pd

from src.features import FEATURE_COLS, TARGET_COL, build_features
from src.data_loader import load_raw
from src.preprocessing import preprocess, train_val_split
from src.models.linear_models import run_all_linear

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def main(sites=None):
    cache_file = PROCESSED / "features_subset.parquet"

    if cache_file.exists():
        print(f"Loading cached features from {cache_file} ...")
        df = pd.read_parquet(cache_file)
    else:
        print("No cache found. Running full pipeline...")
        raw = load_raw(sites=sites)
        df  = preprocess(raw)
        df  = build_features(df)
        PROCESSED.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file, index=False)
        print(f"Cached features to {cache_file}")

    train_df, val_df = train_val_split(df)
    run_all_linear(train_df, val_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="*", type=int, default=None,
                        help="Site IDs to include (e.g. --sites 0 1 2). Omit for all sites.")
    args = parser.parse_args()
    main(sites=args.sites)
