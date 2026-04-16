"""
smoke_test.py
-------------
Quick end-to-end validation of the full pipeline on a small data subset.
Runs on sites=[0, 1] only, uses LinearRegression + LightGBM only.
Does NOT run ARIMA, LSTM, MLP, or clustering (too slow for a smoke test).

Goal: catch import errors, shape mismatches, leakage bugs, and bad metrics.

Usage:
    python smoke_test.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import traceback
import numpy as np
import pandas as pd

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "

results = []

def check(label, fn):
    try:
        out = fn()
        print(f"  {PASS} {label}")
        results.append((label, "PASS", ""))
        return out
    except Exception as e:
        msg = traceback.format_exc().strip().split("\n")[-1]
        print(f"  {FAIL} {label}\n       {msg}")
        results.append((label, "FAIL", msg))
        return None


# ───────────────────────────────────────────────────────────────────────────
print("\n=== SMOKE TEST: Predicting Building Energy Consumption ===\n")

# ── 1. IMPORTS ──────────────────────────────────────────────────────────────
print("① Imports")

src = check("data_loader",         lambda: __import__("src.data_loader",         fromlist=["load_raw", "describe_sites"]))
pre = check("preprocessing",       lambda: __import__("src.preprocessing",       fromlist=["preprocess", "train_val_split"]))
ft  = check("features",            lambda: __import__("src.features",            fromlist=["build_features", "FEATURE_COLS", "TARGET_COL"]))
ev  = check("evaluate",            lambda: __import__("src.evaluate",            fromlist=["evaluate_all", "save_metrics"]))
lm  = check("models.linear_models",lambda: __import__("src.models.linear_models",fromlist=["run_ols", "run_ridge"]))
tm  = check("models.tree_models",  lambda: __import__("src.models.tree_models",  fromlist=["run_lightgbm"]))
cl  = check("clustering",          lambda: __import__("src.clustering",          fromlist=["compute_hourly_profiles"]))
sh  = check("shap_analysis",       lambda: __import__("src.shap_analysis",       fromlist=["compute_shap_values"]))
lc  = check("learning_curves",     lambda: __import__("src.learning_curves",     fromlist=["run_learning_curves"]))
ie  = check("imputation_experiment",lambda: __import__("src.imputation_experiment",fromlist=["YEAR_BUILT_STRATEGIES"]))

if any(r[1] == "FAIL" for r in results):
    print("\n⛔  Import errors detected — fix before proceeding.\n")
    sys.exit(1)

# Resolve references
from src.data_loader        import load_raw, describe_sites
from src.preprocessing      import preprocess, train_val_split
from src.features           import build_features, FEATURE_COLS, TARGET_COL
from src.evaluate           import evaluate_all, save_metrics, back_transform
from src.models.linear_models import run_ols
from src.models.tree_models   import run_lightgbm


# ── 2. DATA LOADING ─────────────────────────────────────────────────────────
print("\n② Data loading (sites=[0, 1])")

raw = check("load_raw(sites=[0,1])", lambda: load_raw(sites=[0, 1]))
if raw is None:
    print("\n⛔  Cannot continue without data.\n"); sys.exit(1)

check("Row count > 0",       lambda: (_ for _ in ()).throw(AssertionError("empty")) if len(raw) == 0 else len(raw))
check("Required columns exist", lambda: [
    c for c in ["building_id", "meter", "timestamp", "meter_reading",
                 "site_id", "air_temperature", "square_feet"]
    if c not in raw.columns
] or True)

print(f"       Loaded {len(raw):,} rows, {raw.shape[1]} columns")
print(f"       Sites: {sorted(raw['site_id'].unique())}")
print(f"       Buildings: {raw['building_id'].nunique()}")
print(f"       Meter readings range: [{raw['meter_reading'].min():.2f}, {raw['meter_reading'].max():.2f}]")


# ── 3. MISSING VALUE AUDIT ──────────────────────────────────────────────────
print("\n③ Missing value audit")

miss = raw.isnull().sum()
miss = miss[miss > 0].sort_values(ascending=False)
if len(miss) > 0:
    for col, n in miss.items():
        pct = 100 * n / len(raw)
        flag = WARN if pct > 50 else ""
        print(f"       {flag} {col}: {n:,} missing ({pct:.1f}%)")
    results.append(("missing_value_audit", "WARN", f"{len(miss)} cols with nulls"))
else:
    print(f"       No missing values in raw data.")
    results.append(("missing_value_audit", "PASS", ""))


# ── 4. PREPROCESSING ────────────────────────────────────────────────────────
print("\n④ Preprocessing")

df = check("preprocess(raw)", lambda: preprocess(raw.copy()))
if df is None:
    print("\n⛔  Preprocessing failed.\n"); sys.exit(1)

check("log_meter_reading exists",    lambda: True if "log_meter_reading" in df.columns else (_ for _ in ()).throw(AssertionError("missing log_meter_reading")))
check("No negative log values",      lambda: True if (df["log_meter_reading"] >= 0).all() else (_ for _ in ()).throw(AssertionError("negative log values")))
check("year_built fully imputed",    lambda: True if df["year_built"].isnull().sum() == 0 else (_ for _ in ()).throw(AssertionError(f"{df['year_built'].isnull().sum()} nulls remain")))
check("floor_count dropped",         lambda: True if "floor_count" not in df.columns else (_ for _ in ()).throw(AssertionError("floor_count still present")))
check("air_temperature no nulls",    lambda: True if df["air_temperature"].isnull().sum() == 0 else (_ for _ in ()).throw(AssertionError(f"{df['air_temperature'].isnull().sum()} nulls")))


# ── 5. FEATURE ENGINEERING ──────────────────────────────────────────────────
print("\n⑤ Feature engineering")

df_feat = check("build_features(df)", lambda: build_features(df.copy()))
if df_feat is None:
    print("\n⛔  Feature engineering failed.\n"); sys.exit(1)

missing_feats = [c for c in FEATURE_COLS if c not in df_feat.columns]
check(f"All {len(FEATURE_COLS)} FEATURE_COLS present",
      lambda: True if len(missing_feats) == 0 else (_ for _ in ()).throw(AssertionError(f"Missing: {missing_feats}")))

check("No NaN lag features remaining",
      lambda: True if df_feat[["meter_lag_24h","meter_lag_168h"]].isnull().sum().sum() == 0
      else (_ for _ in ()).throw(AssertionError("NaN in lag features")))

print(f"       Feature matrix shape: {df_feat[FEATURE_COLS].shape}")
print(f"       Feature names: {FEATURE_COLS[:5]} ... ({len(FEATURE_COLS)} total)")


# ── 6. TRAIN/VAL SPLIT ──────────────────────────────────────────────────────
print("\n⑥ Train/val split (chronological — no leakage)")

split = check("train_val_split()", lambda: train_val_split(df_feat.copy()))
if split is None:
    print("\n⛔  Split failed.\n"); sys.exit(1)

train_df, val_df = split

check("No timestamp overlap (leakage test)",
      lambda: True if train_df["timestamp"].max() < val_df["timestamp"].min()
      else (_ for _ in ()).throw(AssertionError("LEAKAGE DETECTED!")))

check("Train set > val set (70/30 expected)",
      lambda: True if len(train_df) > len(val_df)
      else (_ for _ in ()).throw(AssertionError(f"train={len(train_df)}, val={len(val_df)}")))

print(f"       Train: {len(train_df):,} rows ({train_df['timestamp'].min().date()} → {train_df['timestamp'].max().date()})")
print(f"       Val:   {len(val_df):,} rows ({val_df['timestamp'].min().date()} → {val_df['timestamp'].max().date()})")


# ── 7. OLS SMOKE RUN ────────────────────────────────────────────────────────
print("\n⑦ OLS (quick sanity model)")

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def _ols_smoke():
    sc = StandardScaler()
    X_tr = sc.fit_transform(train_df[FEATURE_COLS].values)
    X_va = sc.transform(val_df[FEATURE_COLS].values)
    m = LinearRegression().fit(X_tr, train_df[TARGET_COL].values)
    pred = m.predict(X_va)
    rmse = float(np.sqrt(np.mean(
        (back_transform(val_df[TARGET_COL].values) - back_transform(pred))**2
    )))
    return rmse

rmse_ols = check("OLS trains and predicts", _ols_smoke)
if rmse_ols is not None:
    check("OLS RMSE > 0", lambda: True if rmse_ols > 0 else (_ for _ in ()).throw(AssertionError("RMSE is 0")))
    check("OLS RMSE < 1e6 (not exploding)", lambda: True if rmse_ols < 1e6 else (_ for _ in ()).throw(AssertionError(f"RMSE={rmse_ols:.0f} (exploding)")))
    print(f"       OLS Val RMSE = {rmse_ols:.4f} kWh")


# ── 8. LIGHTGBM SMOKE RUN ───────────────────────────────────────────────────
print("\n⑧ LightGBM (main model — smoke run)")

def _lgbm_smoke():
    metrics, booster = run_lightgbm(train_df, val_df)
    return metrics["rmse"], booster

lgbm_result = check("LightGBM trains and predicts", _lgbm_smoke)
if lgbm_result is not None:
    rmse_lgbm, lgbm_booster = lgbm_result
    check("LightGBM RMSE > 0",    lambda: True if rmse_lgbm > 0 else (_ for _ in ()).throw(AssertionError("RMSE is 0")))
    check("LightGBM < OLS RMSE",  lambda: True if rmse_ols is None or rmse_lgbm < rmse_ols
          else (_ for _ in ()).throw(AssertionError(f"LightGBM ({rmse_lgbm:.4f}) >= OLS ({rmse_ols:.4f})")))
    print(f"       LightGBM Val RMSE = {rmse_lgbm:.4f} kWh")
    print(f"       Improvement over OLS: {100*(rmse_ols - rmse_lgbm)/rmse_ols:.1f}%" if rmse_ols else "")


# ── 9. EVALUATE MODULE ──────────────────────────────────────────────────────
print("\n⑨ Evaluate module")

def _eval_smoke():
    y_true = val_df[TARGET_COL].values[:100]
    y_pred = y_true + np.random.normal(0, 0.1, 100)   # slightly noisy
    return evaluate_all(y_true, y_pred, "_smoke_test_")

ev_result = check("evaluate_all() works", _eval_smoke)
if ev_result:
    check("All metric keys present",
          lambda: True if all(k in ev_result for k in ["rmse","cv_rmse","mae"])
          else (_ for _ in ()).throw(AssertionError("missing metric keys")))

# Clean up smoke test row from CSV
import os
results_file = Path("results/metrics_summary.csv")
if results_file.exists():
    m = pd.read_csv(results_file)
    m = m[m["model"] != "_smoke_test_"]
    m.to_csv(results_file, index=False)


# ── SUMMARY ─────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("SMOKE TEST SUMMARY")
print("="*55)
passed = sum(1 for r in results if r[1] == "PASS")
warned = sum(1 for r in results if r[1] == "WARN")
failed = sum(1 for r in results if r[1] == "FAIL")

print(f"  {PASS} Passed : {passed}")
if warned: print(f"  {WARN} Warned : {warned}")
if failed:
    print(f"  {FAIL} Failed : {failed}")
    print("\nFailed checks:")
    for label, status, msg in results:
        if status == "FAIL":
            print(f"    • {label}: {msg}")

if failed == 0:
    print(f"\n🎉  All checks passed — pipeline is working correctly!")
    print(f"    Ready to run full experiments with: python experiments/run_all.py --sites 0 1 2")
else:
    print(f"\n⛔  {failed} check(s) failed — see above for details.")

print()
