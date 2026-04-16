"""
preprocessing.py
----------------
Clean the merged ASHRAE DataFrame and prepare it for feature engineering.

Steps performed (in order):
  1. Remove known faulty/anomalous readings (zeros, flatlines)
  2. Impute missing year_built with site-level median
  3. Drop floor_count (>75% missing, not worth imputing)
  4. Linear interpolation of weather gaps (per site)
  5. Log1p transform of target column
  6. Chronological train / validation split
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Step 1 — Anomaly removal
# ---------------------------------------------------------------------------

def remove_anomalies(df: pd.DataFrame, zero_threshold: int = 48) -> pd.DataFrame:
    """
    Remove buildings where meter_reading is zero for more than `zero_threshold`
    consecutive hours (indicator of faulty / offline meter).

    Also removes any negative readings.

    Parameters
    ----------
    df : pd.DataFrame
        Merged dataframe with 'meter_reading' column.
    zero_threshold : int
        Number of consecutive zero hours to treat as faulty.

    Returns
    -------
    pd.DataFrame
    """
    # Drop negative readings
    df = df[df["meter_reading"] >= 0].copy()

    # Flag buildings with a long run of zeros
    def _has_long_zero_run(series: pd.Series, threshold: int) -> bool:
        max_run = (series == 0).astype(int).groupby(
            (series != 0).astype(int).cumsum()
        ).sum().max()
        return bool(max_run > threshold)

    flagged = (
        df.groupby("building_id")["meter_reading"]
        .apply(lambda s: _has_long_zero_run(s, zero_threshold))
    )
    bad_buildings = flagged[flagged].index.tolist()

    if bad_buildings:
        print(f"Removing {len(bad_buildings)} buildings with >{zero_threshold}h zero runs.")
        df = df[~df["building_id"].isin(bad_buildings)].reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Step 2 & 3 — Imputation and drop
# ---------------------------------------------------------------------------

def impute_and_drop(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Impute year_built with site-level median.
    - Drop floor_count (>75% missing).

    Returns
    -------
    pd.DataFrame
    """
    # Site-level median imputation for year_built
    site_year_median = df.groupby("site_id")["year_built"].transform("median")
    df["year_built"] = df["year_built"].fillna(site_year_median)
    # Fallback: global median if a site has no year_built at all
    df["year_built"] = df["year_built"].fillna(df["year_built"].median())

    # Drop floor_count
    if "floor_count" in df.columns:
        df = df.drop(columns=["floor_count"])

    return df


# ---------------------------------------------------------------------------
# Step 4 — Weather interpolation
# ---------------------------------------------------------------------------

def interpolate_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Linear interpolation of weather columns within each site, sorted by timestamp.
    Fills gaps caused by missing hourly observations.

    Weather columns interpolated:
      air_temperature, dew_temperature, wind_speed,
      cloud_coverage, precip_depth_1_hr, sea_level_pressure, wind_direction
    """
    weather_cols = [
        "air_temperature", "dew_temperature", "wind_speed",
        "cloud_coverage", "precip_depth_1_hr", "sea_level_pressure", "wind_direction",
    ]
    weather_cols = [c for c in weather_cols if c in df.columns]

    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    for col in weather_cols:
        df[col] = (
            df.groupby("site_id")[col]
            .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
        )

    return df


# ---------------------------------------------------------------------------
# Step 5 — Log-transform target
# ---------------------------------------------------------------------------

def log_transform_target(df: pd.DataFrame, col: str = "meter_reading") -> pd.DataFrame:
    """
    Apply log1p (log(1 + x)) to the target column. Stores result in
    'log_meter_reading'. The original column is kept for reference.
    """
    df["log_meter_reading"] = np.log1p(df[col])
    return df


# ---------------------------------------------------------------------------
# Step 6 — Train / Validation split
# ---------------------------------------------------------------------------

def train_val_split(
    df: pd.DataFrame,
    val_start: str = "2016-10-01",
    timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strict chronological train/validation split.

    Train : Jan 2016 – Sep 2016 (< val_start)
    Val   : Oct 2016 – Dec 2016 (>= val_start)

    Parameters
    ----------
    df : pd.DataFrame
    val_start : str, ISO date string for start of validation period.

    Returns
    -------
    train_df, val_df : tuple of DataFrames
    """
    cutoff = pd.Timestamp(val_start)
    train_df = df[df[timestamp_col] < cutoff].reset_index(drop=True)
    val_df   = df[df[timestamp_col] >= cutoff].reset_index(drop=True)

    # Sanity check — no leakage
    assert train_df[timestamp_col].max() < val_df[timestamp_col].min(), \
        "DATA LEAKAGE: Training timestamps overlap with validation timestamps!"

    print(f"Train: {len(train_df):,} rows  ({train_df[timestamp_col].min().date()} → {train_df[timestamp_col].max().date()})")
    print(f"Val:   {len(val_df):,} rows  ({val_df[timestamp_col].min().date()} → {val_df[timestamp_col].max().date()})")
    return train_df, val_df


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run all preprocessing steps in order and return a clean DataFrame."""
    df = remove_anomalies(df)
    df = impute_and_drop(df)
    df = interpolate_weather(df)
    df = log_transform_target(df)
    return df
