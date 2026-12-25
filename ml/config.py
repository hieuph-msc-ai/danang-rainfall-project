"""Configuration for machine learning pipeline."""

from pathlib import Path
import pandas as pd

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parents[1]

# Generated artifacts, grouped by purpose.
OUTPUT_ROOT = BASE_DIR / "ml" / "outputs"
DATASET_OUTPUT_DIR = OUTPUT_ROOT / "datasets"
EDA_OUTPUT_DIR = OUTPUT_ROOT / "eda"
RAINFALL_OUTPUT_DIR = OUTPUT_ROOT / "rainfall"

for output_dir in (
    DATASET_OUTPUT_DIR,
    EDA_OUTPUT_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)

# Feature engineering configuration
RAIN_LAGS = [1, 3, 6, 12, 24]
RAIN_ROLLING_WINDOWS = [3, 6, 12, 24]

# Target configuration
TARGET_COLUMN = "target_rain"
TIME_COLUMN = "target_datetime"
EVALUATION_KEY_COLUMNS = ["grid_id", TIME_COLUMN]
TIMEZONE = "Asia/Ho_Chi_Minh"

# Chronological split configuration
TRAIN_END = "2023-01-01"
VALIDATION_END = "2025-01-01"
TRAIN_END_TIMESTAMP = pd.Timestamp(TRAIN_END, tz=TIMEZONE)
VALIDATION_END_TIMESTAMP = pd.Timestamp(VALIDATION_END, tz=TIMEZONE)

TRAIN_END_YEAR = 2022
CALIBRATION_YEAR = 2023
EVALUATION_YEAR = 2024
RAIN_THRESHOLD = 0.1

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

TEMPORAL_FEATURES = [
    "rain_delta_1h",
    "rain_delta_3h",
    "rain_recent_vs_previous_3h",
]

SPATIAL_FEATURES = [
    "spatial_rain_mean_other_grids",
    "spatial_rain_max_other_grids",
    "spatial_rain_std_other_grids",
    "spatial_rain_nearest_1",
    "spatial_rain_nearest_2",
    "spatial_precip_mean_other_grids",
    "spatial_precip_max_other_grids",
]

SPATIAL_DYNAMICS_FEATURES = [
    "spatial_rain_contrast_mean",
    "spatial_rain_contrast_max",
    "spatial_rain_cv",
    "spatial_nearest_gradient",
    "spatial_nearest_gap",
    "spatial_precip_contrast_mean",
]

TEMPERATURE_DYNAMICS_FEATURES = [
    "temperature_change_1h",
    "temperature_change_3h",
]

HUMIDITY_DYNAMICS_FEATURES = [
    "humidity_change_1h",
    "humidity_change_3h",
]

# Combined feature columns
FEATURE_SET_NAME = "ALL_ENGINEERED_FEATURES"
FEATURE_COLUMNS = (
    WEATHER_FEATURES
    + WIND_FEATURES
    + TIME_FEATURES
    + RAINFALL_FEATURES
    + LOCATION_FEATURES
)

ALL_FEATURE_COLUMNS = (
    FEATURE_COLUMNS
    + TEMPORAL_FEATURES
    + SPATIAL_FEATURES
    + SPATIAL_DYNAMICS_FEATURES
    + TEMPERATURE_DYNAMICS_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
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

# Correlation threshold for feature selection
CORRELATION_THRESHOLD = 0.90
