"""Configuration for machine learning pipeline."""

from pathlib import Path

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parents[1]

# Output directory for processed datasets and model artifacts
OUTPUT_DIR = BASE_DIR / "ml" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Feature engineering configuration
RAIN_LAGS = [1, 3, 6, 12, 24]
RAIN_ROLLING_WINDOWS = [3, 6, 12, 24]

# Target configuration
TARGET_COLUMN = "target_rain"
TIME_COLUMN = "target_datetime"
TIMEZONE = "Asia/Ho_Chi_Minh"

# Chronological split configuration
TRAIN_END = "2025-01-01"
VALIDATION_END = "2026-01-01"

# Weather features
WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "surface_pressure",
    "cloud_cover",
]

# Wind direction features
WIND_FEATURES = [
    "wind_direction_sin",
    "wind_direction_cos",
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

# Rainfall history features
RAINFALL_FEATURES = [
    "rain_lag_1",
    "rain_lag_3",
    "rain_lag_6",
    "rain_lag_12",
    "rain_lag_24",
    "rain_rolling_mean_3h",
    "rain_rolling_mean_6h",
    "rain_rolling_mean_12h",
    "rain_rolling_mean_24h",
    "rain_rolling_sum_3h",
    "rain_rolling_sum_6h",
    "rain_rolling_sum_12h",
    "rain_rolling_sum_24h",
]

# Location features
LOCATION_FEATURES = [
    "latitude",
    "longitude",
    "elevation",
]

# All model input features
FEATURE_COLUMNS = (
    WEATHER_FEATURES
    + WIND_FEATURES
    + TIME_FEATURES
    + RAINFALL_FEATURES
    + LOCATION_FEATURES
)

# Rainfall thresholds (mm/hour)
RAINFALL_THRESHOLDS = [1, 10, 25, 50]

# Dataset splits
DATASET_SPLITS = ["train", "validation", "test"]

# Random Forest model parameters
RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "max_features": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}

# Cross-validation configuration
N_SPLITS = 3
N_ITER = 8
RANDOM_STATE = 42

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
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",
}