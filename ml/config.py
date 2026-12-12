"""Configuration for machine learning pipeline."""

from pathlib import Path
import pandas as pd

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parents[1]

# Generated artifacts, grouped by purpose.
OUTPUT_ROOT = BASE_DIR / "ml" / "outputs"
DATASET_OUTPUT_DIR = OUTPUT_ROOT / "datasets"
EDA_OUTPUT_DIR = OUTPUT_ROOT / "eda"
BASELINE_OUTPUT_DIR = OUTPUT_ROOT / "baseline"
RANDOM_FOREST_OUTPUT_DIR = OUTPUT_ROOT / "random_forest"
XGBOOST_OUTPUT_DIR = OUTPUT_ROOT / "xgboost"
DEEP_LEARNING_OUTPUT_DIR = OUTPUT_ROOT / "deep_learning"
DEEP_LEARNING_MODEL_OUTPUT_DIR = DEEP_LEARNING_OUTPUT_DIR / "models"
DEEP_LEARNING_SCALER_OUTPUT_DIR = DEEP_LEARNING_OUTPUT_DIR / "scalers"
TEST_EVALUATION_OUTPUT_DIR = OUTPUT_ROOT / "test_evaluation"
TEST_TREE_MODEL_PATHS = {
    "random_forest": RANDOM_FOREST_OUTPUT_DIR / "random_forest.joblib",
    "random_forest_tuned": RANDOM_FOREST_OUTPUT_DIR / "random_forest_tuned.joblib",
    "xgboost": XGBOOST_OUTPUT_DIR / "xgboost.joblib",
}

for output_dir in (
    DATASET_OUTPUT_DIR,
    EDA_OUTPUT_DIR,
    BASELINE_OUTPUT_DIR,
    RANDOM_FOREST_OUTPUT_DIR,
    XGBOOST_OUTPUT_DIR,
    DEEP_LEARNING_OUTPUT_DIR,
    DEEP_LEARNING_MODEL_OUTPUT_DIR,
    DEEP_LEARNING_SCALER_OUTPUT_DIR,
    TEST_EVALUATION_OUTPUT_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)

# Feature engineering configuration
RAIN_LAGS = [1, 3, 6, 12, 24]
RAIN_ROLLING_WINDOWS = [3, 6, 12, 24]

# Target configuration
TARGET_COLUMN = "target_rain"
TIME_COLUMN = "target_datetime"
EVALUATION_KEY_COLUMNS = ["location_id", TIME_COLUMN]
TIMEZONE = "Asia/Ho_Chi_Minh"

# Chronological split configuration
TRAIN_END = "2025-01-01"
VALIDATION_END = "2026-01-01"
TRAIN_END_TIMESTAMP = pd.Timestamp(TRAIN_END, tz=TIMEZONE)
VALIDATION_END_TIMESTAMP = pd.Timestamp(VALIDATION_END, tz=TIMEZONE)

# Feature columns for model training
WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "rain",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover",
    "dew_point_2m",
    "vapour_pressure_deficit",
    "pressure_msl",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "wind_speed_100m",
    "wind_gusts_10m",
]
# `surface_pressure` varies with point elevation within a shared model grid;
# boundary-layer height and total-column water vapour lack full archive coverage.
# They remain available in PostgreSQL/EDA but are excluded from the common model.

# Wind direction features
WIND_FEATURES = [
    "wind_direction_sin",
    "wind_direction_cos",
    "wind_direction_100m_sin",
    "wind_direction_100m_cos",
]

# Time features
TIME_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "target_hour",
    "target_month",
]

# Rainfall features
RAINFALL_FEATURES = [
    "rain_lag_1",
    "rain_lag_3",
    "rain_lag_6",
    "rain_rolling_sum_3h",
    "rain_rolling_sum_6h",
    "rain_rolling_sum_12h",
]

# Location features
LOCATION_FEATURES = [
    "grid_latitude",
    "grid_longitude",
]

# Combined feature columns
FEATURE_COLUMNS = (
    WEATHER_FEATURES
    + WIND_FEATURES
    + TIME_FEATURES
    + RAINFALL_FEATURES
    + LOCATION_FEATURES
)

# Features used by the LSTM and GRU sequence models.
DL_FEATURE_COLUMNS = (
    WEATHER_FEATURES + WIND_FEATURES + TIME_FEATURES + LOCATION_FEATURES
)

# Shared feature set for distribution and shift analysis.
DISTRIBUTION_FEATURES = WEATHER_FEATURES + WIND_FEATURES + RAINFALL_FEATURES

# Rainfall thresholds (mm/hour)
RAINFALL_THRESHOLDS = [1, 10, 25, 50]

# Dataset splits
DATASET_SPLITS = ["train", "validation", "test"]

# Shared random seed for reproducible ML experiments.
RANDOM_STATE = 42
RANDOM_SEED = RANDOM_STATE

# Deep learning training configuration.
LOOKBACK = 24
BATCH_SIZE = 256
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2

# Random Forest model parameters
RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "max_features": 1.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Cross-validation configuration
N_SPLITS = 3
N_ITER = 8

# Hyperparameter search space for Random Forest
RANDOM_FOREST_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_split": [5, 10, 20],
    "min_samples_leaf": [2, 5, 10],
    "max_features": [0.7, 1.0],
}

# XGBoost model parameters
XGBOOST_PARAMETERS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "tree_method": "hist",
}

# Correlation threshold for feature selection
CORRELATION_THRESHOLD = 0.90
