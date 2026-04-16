"""
data_loader.py
--------------
Load and merge the three ASHRAE GEPIII raw CSVs into a single DataFrame.

Raw files expected in data/raw/:
  - train.csv              : (building_id, meter, timestamp, meter_reading)
  - building_metadata.csv  : (building_id, site_id, primary_use, square_feet, year_built, floor_count)
  - weather_train.csv      : (site_id, timestamp, air_temperature, dew_temperature, ...)
"""

from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_raw(sites: list[int] | None = None) -> pd.DataFrame:
    """
    Load and merge all three raw CSVs. Optionally filter to a subset of site_ids.

    Parameters
    ----------
    sites : list of int, optional
        If provided, only return rows whose site_id is in this list.
        Example: sites=[0, 1, 2] for the three largest education sites.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with columns from all three source tables.
        Timestamp is parsed and set as a DatetimeIndex-style column (not index).
    """
    print("Loading train.csv ...")
    train = pd.read_csv(RAW_DIR / "train.csv", parse_dates=["timestamp"])

    print("Loading building_metadata.csv ...")
    meta = pd.read_csv(RAW_DIR / "building_metadata.csv")

    print("Loading weather_train.csv ...")
    weather = pd.read_csv(RAW_DIR / "weather_train.csv", parse_dates=["timestamp"])

    # Merge train ← metadata (on building_id)
    df = train.merge(meta, on="building_id", how="left")

    # Merge ← weather (on site_id + timestamp)
    df = df.merge(weather, on=["site_id", "timestamp"], how="left")

    # Optional site filter
    if sites is not None:
        df = df[df["site_id"].isin(sites)].reset_index(drop=True)
        print(f"Filtered to sites {sites}: {len(df):,} rows remaining.")

    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns.")
    return df


def describe_sites(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of row counts and unique buildings per site."""
    return (
        df.groupby("site_id")
        .agg(
            n_rows=("meter_reading", "count"),
            n_buildings=("building_id", "nunique"),
            n_meters=("meter", "nunique"),
            mean_reading=("meter_reading", "mean"),
        )
        .sort_values("n_rows", ascending=False)
    )
