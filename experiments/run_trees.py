"""
run_trees.py
------------
Run all 3 tree models (Decision Tree, Random Forest, LightGBM).

Usage:
    python experiments/run_trees.py [--sites 0 1 2]
"""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features import build_features
from src.data_loader import load_raw
from src.preprocessing import preprocess, train_val_split
from src.models.tree_models import run_all_trees
from src.shap_analysis import run_shap_analysis

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def main(sites=None, run_shap=True):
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
    results, lgbm_booster = run_all_trees(train_df, val_df)

    if run_shap and lgbm_booster is not None:
        print("\nRunning SHAP analysis on LightGBM...")
        run_shap_analysis(lgbm_booster, val_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="*", type=int, default=None)
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP analysis")
    args = parser.parse_args()
    main(sites=args.sites, run_shap=not args.no_shap)
