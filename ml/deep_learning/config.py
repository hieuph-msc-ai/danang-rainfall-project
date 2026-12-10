"""Configuration for deep learning models."""

import pandas as pd

from ml.config import (
    BASE_DIR,
    TRAIN_END,
    VALIDATION_END,
    TIMEZONE,
)

# Output directories
DL_OUTPUT_DIR = BASE_DIR / "ml" / "outputs" / "deep_learning"
DL_MODEL_DIR = DL_OUTPUT_DIR / "models"
DL_SCALER_DIR = DL_OUTPUT_DIR / "scalers"

DL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
DL_SCALER_DIR.mkdir(parents=True, exist_ok=True)

# Sequence configuration
LOOKBACK = 24

# Features for LSTM and GRU
DL_FEATURE_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "rain",
    "wind_speed_10m",
    "cloud_cover",
    "wind_direction_sin",
    "wind_direction_cos",
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "target_hour",
    "target_month",
    "longitude",
]

# Chronological split boundaries
TRAIN_END_TIMESTAMP = pd.Timestamp(TRAIN_END, tz=TIMEZONE)
VALIDATION_END_TIMESTAMP = pd.Timestamp(
    VALIDATION_END,
    tz=TIMEZONE,
)
