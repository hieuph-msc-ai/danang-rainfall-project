"""Feature engineering for next-hour rainfall prediction."""

import numpy as np
import pandas as pd

from analysis.data_loader import load_weather_data
from ml.config import (
    RAIN_LAGS,
    RAIN_ROLLING_WINDOWS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
)


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create cyclical time features for rainfall prediction."""
    df = df.copy()

    # Current hour: 24-hour cycle.
    hour = df["datetime"].dt.hour

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Day of year: annual cycle.
    day_of_year = df["datetime"].dt.day_of_year

    df["day_of_year_sin"] = np.sin(
        2 * np.pi * day_of_year / 365.25
    )
    df["day_of_year_cos"] = np.cos(
        2 * np.pi * day_of_year / 365.25
    )

    # Known calendar features at prediction time (t+1).
    target_datetime = df["datetime"] + pd.Timedelta(hours=1)

    df["target_hour"] = target_datetime.dt.hour
    df["target_month"] = target_datetime.dt.month

    return df


def create_wind_direction_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Encode wind direction using sine and cosine."""
    df = df.copy()

    angle = np.radians(df["wind_direction_10m"])

    df["wind_direction_sin"] = np.sin(angle)
    df["wind_direction_cos"] = np.cos(angle)

    return df


def create_rainfall_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Create lag and rolling rainfall features."""
    df = df.copy()

    grouped_rain = df.groupby("location_id")["rain"]

    # Historical rainfall values before the current timestamp.
    for lag in RAIN_LAGS:
        df[f"rain_lag_{lag}"] = grouped_rain.shift(lag)

    # Rolling windows include the current hour and previous hours.
    for window in RAIN_ROLLING_WINDOWS:
        df[f"rain_rolling_mean_{window}h"] = (
            df.groupby("location_id")["rain"]
            .transform(
                lambda series: series.rolling(
                    window=window,
                    min_periods=window,
                ).mean()
            )
        )

        df[f"rain_rolling_sum_{window}h"] = (
            df.groupby("location_id")["rain"]
            .transform(
                lambda series: series.rolling(
                    window=window,
                    min_periods=window,
                ).sum()
            )
        )

    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create the next-hour rainfall prediction target."""
    df = df.copy()

    grouped = df.groupby("location_id", sort=False)

    df["target_datetime"] = grouped["datetime"].shift(-1)
    df["target_rain"] = grouped["rain"].shift(-1)

    # Keep only records whose next observation is exactly one hour later.
    valid_next_hour = (
        df["target_datetime"] - df["datetime"]
        == pd.Timedelta(hours=1)
    )

    df.loc[~valid_next_hour, "target_rain"] = np.nan

    return df


def build_features() -> pd.DataFrame:
    """Load weather data and build the feature dataset."""
    print("Loading weather data...")

    df = load_weather_data()

    print(f"Original records: {len(df):,}")

    df["datetime"] = pd.to_datetime(df["datetime"])

    df = df.sort_values(
        ["location_id", "datetime"]
    ).reset_index(drop=True)

    df = create_time_features(df)
    df = create_wind_direction_features(df)
    df = create_rainfall_features(df)
    df = create_target(df)

    # Remove rows without sufficient historical data or target.
    df = df.dropna(
        subset=[
            "target_rain",
            *[f"rain_lag_{lag}" for lag in RAIN_LAGS],
            *[
                f"rain_rolling_sum_{window}h"
                for window in [3, 6, 12]
            ],
        ]
    ).reset_index(drop=True)

    print(f"Feature records: {len(df):,}")
    print(f"Locations: {df['location_id'].nunique()}")

    # Keep only selected features and required metadata.
    selected_columns = [
        TIME_COLUMN,
        "location_id",
        "location_name",
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    df = df[selected_columns].copy()

    print(f"Selected features: {len(FEATURE_COLUMNS)}")
    print(f"Final dataset shape: {df.shape}")

    return df


if __name__ == "__main__":
    feature_df = build_features()

    print("\n========== FEATURE DATASET ==========")
    print(f"Shape: {feature_df.shape}")

    print("\nTarget statistics:")
    print(feature_df["target_rain"].describe())

    print("\nMissing values:")
    print(feature_df.isnull().sum())

    print("\nSample records:")
    print(feature_df.head())
