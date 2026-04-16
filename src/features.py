"""
features.py
-----------
All 28 feature engineering functions for the ASHRAE energy prediction project.

Feature groups:
  1. Temporal          (4 features)
  2. Cyclical encodings(4 features)
  3. Calendar flags    (2 features)
  4. Weather           (5 features)
  5. Rolling stats     (3 features)
  6. Lag features      (2 features)
  7. Building metadata (5 features)
  8. Interaction       (1 feature)
  + label/target encoding helpers

IMPORTANT: All lag and rolling features must only use PAST data.
           Use shift() — never transform() across the full series.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import holidays


# ---------------------------------------------------------------------------
# 1. Temporal features
# ---------------------------------------------------------------------------

def add_temporal_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Add hour, dayofweek, month, weekofyear from timestamp."""
    df["hour"]       = df[ts_col].dt.hour                      # 0–23
    df["dayofweek"]  = df[ts_col].dt.dayofweek                 # 0=Mon, 6=Sun
    df["month"]      = df[ts_col].dt.month                     # 1–12
    df["weekofyear"] = df[ts_col].dt.isocalendar().week.astype(int)  # 1–53
    return df


# ---------------------------------------------------------------------------
# 2. Cyclical encodings (avoids midnight / Sunday discontinuity)
# ---------------------------------------------------------------------------

def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode hour and dayofweek as sine/cosine pairs.
    Requires temporal features to already be added.
    """
    df["hour_sin"]      = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]      = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]       = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"]       = np.cos(2 * np.pi * df["dayofweek"] / 7)
    return df


# ---------------------------------------------------------------------------
# 3. Calendar flags
# ---------------------------------------------------------------------------

def add_calendar_flags(
    df: pd.DataFrame,
    ts_col: str = "timestamp",
    country: str = "US",
    year: int = 2016,
) -> pd.DataFrame:
    """
    Add is_weekend and is_holiday binary flags.

    Parameters
    ----------
    country : str
        Country code for holidays library (default 'US').
    year : int
        Year to generate holidays for.
    """
    us_holidays = holidays.country_holidays(country, years=year)

    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_holiday"] = df[ts_col].dt.date.astype(str).map(
        lambda d: int(pd.Timestamp(d) in us_holidays)
    )
    return df


# ---------------------------------------------------------------------------
# 4. Weather features (passthrough — already in df after merge)
# ---------------------------------------------------------------------------

WEATHER_COLS = [
    "air_temperature",
    "dew_temperature",
    "wind_speed",
    "cloud_coverage",
    "precip_depth_1_hr",
]

def select_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    No-op function — weather features are already present after merge.
    Kept for documentation: these 5 columns are the weather features.
    Missing values should already be interpolated in preprocessing.py.
    """
    missing = [c for c in WEATHER_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing weather columns after merge: {missing}")
    return df


# ---------------------------------------------------------------------------
# 5. Rolling weather statistics (6h and 24h windows)
# ---------------------------------------------------------------------------

def add_rolling_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-site rolling mean and std of air_temperature.

    Windows: 6h (short-term), 24h (daily), 24h std (variability).
    Uses shift(1) to ensure only past observations are used.
    """
    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    # Shift by 1 to exclude current hour (no leakage)
    df["temp_rolling_mean_6h"] = (
        df.groupby("site_id")["air_temperature"]
        .transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    )
    df["temp_rolling_mean_24h"] = (
        df.groupby("site_id")["air_temperature"]
        .transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
    )
    df["temp_rolling_std_24h"] = (
        df.groupby("site_id")["air_temperature"]
        .transform(lambda s: s.shift(1).rolling(24, min_periods=1).std())
    )
    return df


# ---------------------------------------------------------------------------
# 6. Lag features (24h and 168h = 1 week)
# ---------------------------------------------------------------------------

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-building lag features of log_meter_reading.
    - lag_24h  : same hour yesterday   (thermal inertia proxy)
    - lag_168h : same hour last week   (weekly seasonality proxy)

    IMPORTANT: Must be computed on the full time series (train + val joined),
               then split. Otherwise val rows won't have valid lags.
    """
    df = df.sort_values(["building_id", "meter", "timestamp"]).reset_index(drop=True)

    df["meter_lag_24h"] = (
        df.groupby(["building_id", "meter"])["log_meter_reading"]
        .transform(lambda s: s.shift(24))
    )
    df["meter_lag_168h"] = (
        df.groupby(["building_id", "meter"])["log_meter_reading"]
        .transform(lambda s: s.shift(168))
    )
    return df


# ---------------------------------------------------------------------------
# 7. Building metadata features
# ---------------------------------------------------------------------------

def add_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical metadata columns and flag useful numeric metadata.

    primary_use → label-encoded integer (0-based)
    meter       → already integer (0=electricity, 1=chilled water, 2=steam, 3=hot water)
    square_feet → kept as-is (log-scale if skewed may help linear models)
    year_built  → kept as-is (already imputed in preprocessing.py)
    building_age → derived feature: 2016 - year_built
    """
    # Label-encode primary_use
    df["primary_use_encoded"] = df["primary_use"].astype("category").cat.codes

    # Building age (simpler for linear models than raw year)
    df["building_age"] = 2016 - df["year_built"]

    # Log square feet (reduces influence of extreme outliers)
    df["log_square_feet"] = np.log1p(df["square_feet"])

    return df


# ---------------------------------------------------------------------------
# 8. Interaction feature
# ---------------------------------------------------------------------------

def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add interaction between log_square_feet and air_temperature.
    This captures the fact that larger buildings have proportionally
    more HVAC energy at extreme temperatures.
    """
    df["sqft_x_temp"] = df["log_square_feet"] * df["air_temperature"]
    return df


# ---------------------------------------------------------------------------
# Master feature list  (used by model training scripts)
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    # Temporal
    "hour", "dayofweek", "month", "weekofyear",
    # Cyclical
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    # Calendar
    "is_weekend", "is_holiday",
    # Weather (cloud_coverage and precip_depth_1_hr excluded — 40-56% missing,
    # too sparse for reliable interpolation; would inject bias into linear models)
    "air_temperature", "dew_temperature", "wind_speed",
    # Rolling weather
    "temp_rolling_mean_6h", "temp_rolling_mean_24h", "temp_rolling_std_24h",
    # Lag
    "meter_lag_24h", "meter_lag_168h",
    # Metadata
    "primary_use_encoded", "meter", "log_square_feet",
    "year_built", "building_age",
    # Interaction
    "sqft_x_temp",
]

TARGET_COL = "log_meter_reading"


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all feature engineering steps in order.
    Returns DataFrame with all features and the target column ready for modeling.

    NOTE: Lag features require the full time series (train+val joined).
          Run build_features() BEFORE splitting into train/val.
    """
    df = add_temporal_features(df)
    df = add_cyclical_features(df)
    df = add_calendar_flags(df)
    df = select_weather_features(df)
    df = add_rolling_weather(df)
    df = add_lag_features(df)        # must come BEFORE train/val split
    df = add_metadata_features(df)
    df = add_interaction_features(df)

    # Drop rows with NaN lags (first 168h per building — expected)
    n_before = len(df)
    df = df.dropna(subset=["meter_lag_24h", "meter_lag_168h"]).reset_index(drop=True)
    print(f"Dropped {n_before - len(df):,} rows with NaN lags (first 168h per building).")

    # Safety fill: any remaining NaNs in feature columns get site-level median,
    # then global median fallback. Protects linear models (sklearn rejects NaN).
    remaining_nan = df[FEATURE_COLS].isnull().sum()
    remaining_nan = remaining_nan[remaining_nan > 0]
    if len(remaining_nan) > 0:
        print(f"Filling residual NaNs in {len(remaining_nan)} feature column(s): {list(remaining_nan.index)}")
        for col in remaining_nan.index:
            if col in df.columns:
                if "site_id" in df.columns:
                    site_med = df.groupby("site_id")[col].transform("median")
                    df[col] = df[col].fillna(site_med)
                df[col] = df[col].fillna(df[col].median())
                df[col] = df[col].fillna(0)   # last resort

    return df
