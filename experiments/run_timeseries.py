"""
run_timeseries.py
-----------------
Run ARIMA and LSTM models.

Usage:
    python experiments/run_timeseries.py [--sites 0 1 2] [--skip-arima] [--skip-lstm]

Flags:
    --skip-arima : Skip ARIMA (use if already cached or running out of time)
    --skip-lstm  : Skip LSTM training
"""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features import build_features
from src.data_loader import load_raw
from src.preprocessing import preprocess, train_val_split
from src.models.timeseries_models import run_arima, run_lstm

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def main(sites=None, skip_arima=False, skip_lstm=False):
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

    if not skip_arima:
        print("\n=== ARIMA ===")
        run_arima(train_df, val_df)

    if not skip_lstm:
        print("\n=== LSTM ===")
        run_lstm(train_df, val_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="*", type=int, default=None)
    parser.add_argument("--skip-arima", action="store_true")
    parser.add_argument("--skip-lstm",  action="store_true")
    args = parser.parse_args()
    main(sites=args.sites, skip_arima=args.skip_arima, skip_lstm=args.skip_lstm)
