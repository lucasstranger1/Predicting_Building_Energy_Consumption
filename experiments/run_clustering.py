"""
run_clustering.py
-----------------
Run the clustering experiment: K-means on hourly profiles → per-cluster LightGBM.

Usage:
    python experiments/run_clustering.py [--sites 0 1 2]
"""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features import build_features
from src.data_loader import load_raw
from src.preprocessing import preprocess, train_val_split
from src.clustering import run_clustering_experiment

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def main(sites=None):
    cache_file = PROCESSED / "features_subset.parquet"

    if cache_file.exists():
        df = pd.read_parquet(cache_file)
    else:
        raw = load_raw(sites=sites)
        df  = preprocess(raw)
        df  = build_features(df)
        PROCESSED.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file, index=False)

    train_df, val_df = train_val_split(df)
    results = run_clustering_experiment(train_df, val_df)

    print("\n=== Clustering Results ===")
    print(f"Aggregate RMSE (clustered): {results['aggregate']['rmse']:.4f}")
    print("Per-cluster RMSE:")
    for k, v in results["per_cluster"].items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="*", type=int, default=None)
    args = parser.parse_args()
    main(sites=args.sites)
