# Predicting Building Energy Consumption

**NYU GA-1003 Machine Learning — Final Project, Spring 2026**

## Overview

This project benchmarks **10 machine learning models** across 4 families (linear, tree ensemble, time series, neural network) on the [ASHRAE GEPIII dataset](https://www.kaggle.com/c/ashrae-energy-prediction) — 20M+ hourly meter readings from 1,449 buildings. We investigate where and why each model family succeeds or fails, with a novel clustering-based analysis and SHAP feature attribution.

## Models

| Family | Models |
|---|---|
| Linear | OLS, Ridge, Lasso, ElasticNet |
| Tree Ensemble | Decision Tree, Random Forest, LightGBM |
| Time Series | ARIMA, LSTM |
| Neural Network | MLP (3-layer) |

## Setup

```bash
# 1. Clone repo
git clone <repo-url>
cd Predicting_Building_Energy_Consumption

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download ASHRAE data from Kaggle
#    Place train.csv, building_metadata.csv, weather_train.csv in data/raw/
```

## Project Structure

```
data/raw/           # Raw Kaggle CSVs (not committed)
data/processed/     # Cached feature-engineered parquet files
notebooks/          # Exploratory analysis notebooks
src/                # Importable Python modules
  data_loader.py    # Load and merge raw CSVs
  preprocessing.py  # Cleaning, imputation, log-transform
  features.py       # 28 feature engineering functions
  models/           # One file per model family
  evaluate.py       # RMSE, CV-RMSE, MAE, timing
  clustering.py     # K-means + per-cluster LightGBM
  shap_analysis.py  # SHAP analysis for LightGBM
experiments/        # CLI run scripts
results/            # Saved metrics and SHAP plots (not committed)
report/             # Final paper figures
```

## Running Experiments

```bash
# Run a specific model family
python experiments/run_linear.py
python experiments/run_trees.py
python experiments/run_timeseries.py
python experiments/run_mlp.py
python experiments/run_clustering.py

# Run everything sequentially
python experiments/run_all.py
```

## Key Design Decisions

- **Target:** `log1p(meter_reading)` — back-transformed to original scale for evaluation
- **Train/Val Split:** Jan–Sep 2016 (train), Oct–Dec 2016 (val) — strict chronological, no shuffling
- **Hyperparameter Tuning:** `TimeSeriesSplit` CV — no standard k-fold to prevent leakage
- **Feature Engineering:** 28 features including cyclical time encodings, rolling weather stats, 24h/168h lag features

## Evaluation Metrics

- **RMSE** (primary, original scale)
- **CV-RMSE** = RMSE / mean(y) — normalized for cross-building comparison
- **MAE** — secondary metric
- **Wall-clock training time** — compute cost comparison
