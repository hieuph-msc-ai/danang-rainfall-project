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
    WEATHER_FEATURES,
    WIND_FEATURES,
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

    df["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # Known calendar features at prediction time (t+1).
    target_datetime = df["datetime"] + pd.Timedelta(hours=1)

    df["target_hour"] = target_datetime.dt.hour
    df["target_month"] = target_datetime.dt.month

    return df


def create_wind_direction_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Encode 10 m and 100 m wind directions using sine and cosine."""
    df = df.copy()

    for height in ("10m", "100m"):
        angle = np.radians(df[f"wind_direction_{height}"])
        prefix = "wind_direction" if height == "10m" else f"wind_direction_{height}"
        df[f"{prefix}_sin"] = np.sin(angle)
        df[f"{prefix}_cos"] = np.cos(angle)

    return df


def collapse_duplicate_grids(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per model grid/hour instead of weighting duplicated sites."""
    df = df.copy()
    grid_columns = ["grid_latitude", "grid_longitude"]
    if df[grid_columns].isna().any().any():
        raise ValueError("Cannot train unique-grid models with missing grid coordinates.")
    df["grid_latitude"] = df["grid_latitude"].round(5)
    df["grid_longitude"] = df["grid_longitude"].round(5)
    df["grid_id"] = (
        df["grid_latitude"].astype(str) + "," + df["grid_longitude"].astype(str)
    )

    duplicate_mask = df.duplicated(["grid_id", "datetime"], keep=False)
    duplicate_groups = df.loc[duplicate_mask].groupby(["grid_id", "datetime"])
    rain_conflicts = duplicate_groups["rain"].nunique(dropna=True)
    conflicts = rain_conflicts[rain_conflicts > 1]
    if not conflicts.empty:
        raise ValueError(
            "Rain differs across locations assigned to the same grid/hour in "
            f"{len(conflicts):,} cases; resolve target conflicts before training."
        )

    aggregate_columns = [
        *WEATHER_FEATURES,
        *WIND_FEATURES,
    ]
    grouped = df.groupby(["grid_id", "datetime"], as_index=False).agg(
        location_id=("location_id", "min"),
        location_name=(
            "location_name",
            lambda names: ", ".join(sorted(set(names))),
        ),
        grid_latitude=("grid_latitude", "first"),
        grid_longitude=("grid_longitude", "first"),
        **{column: (column, "mean") for column in aggregate_columns},
    )
    return grouped.sort_values(["grid_id", "datetime"]).reset_index(drop=True)


def create_rainfall_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Create lag and rolling rainfall features."""
    df = df.copy()

    # A row shift is not necessarily one elapsed hour when collection has
    # missing timestamps. Start a fresh segment after every time gap so lags
    # and rolling windows always describe consecutive hourly history.
    grouped_datetime = df.groupby("location_id", sort=False)["datetime"]
    previous_datetime = grouped_datetime.shift(1)
    starts_segment = previous_datetime.isna() | (
        df["datetime"] - previous_datetime != pd.Timedelta(hours=1)
    )
    df["_continuity_segment"] = starts_segment.groupby(
        df["location_id"], sort=False
    ).cumsum()
    grouped_rain = df.groupby(
        ["location_id", "_continuity_segment"], sort=False
    )["rain"]

    # Historical rainfall values before the current timestamp.
    for lag in RAIN_LAGS:
        df[f"rain_lag_{lag}"] = grouped_rain.shift(lag)

    # Rolling windows include the current hour and previous hours.
    for window in RAIN_ROLLING_WINDOWS:
        df[f"rain_rolling_mean_{window}h"] = grouped_rain.transform(
            lambda series: series.rolling(
                window=window,
                min_periods=window,
            ).mean()
        )

        df[f"rain_rolling_sum_{window}h"] = grouped_rain.transform(
            lambda series: series.rolling(
                window=window,
                min_periods=window,
            ).sum()
        )

    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create the next-hour rainfall prediction target."""
    df = df.copy()

    grouped = df.groupby("location_id", sort=False)

    df["target_datetime"] = grouped["datetime"].shift(-1)
    df["target_rain"] = grouped["rain"].shift(-1)

    # Keep only records whose next observation is exactly one hour later.
    valid_next_hour = df["target_datetime"] - df["datetime"] == pd.Timedelta(hours=1)

    df.loc[~valid_next_hour, "target_rain"] = np.nan

    return df


def build_features() -> pd.DataFrame:
    """Load weather data and build the feature dataset."""
    print("Loading weather data...")

    df = load_weather_data()

    print(f"Original records: {len(df):,}")

    df["datetime"] = pd.to_datetime(df["datetime"])

    df = df.sort_values(["location_id", "datetime"]).reset_index(drop=True)

    if df.duplicated(["location_id", "datetime"]).any():
        raise ValueError("Duplicate location_id/datetime rows found before feature creation.")

    df = create_wind_direction_features(df)
    location_count = df["location_id"].nunique()
    df = collapse_duplicate_grids(df)
    print(
        f"Training rows collapsed to {df['grid_id'].nunique()} unique grids "
        f"from {location_count} locations."
    )
    df = create_time_features(df)
    df = create_rainfall_features(df)
    df = create_target(df)

    # Keep rows only when the next-hour target and selected model inputs exist.
    df = df.dropna(
        subset=[TARGET_COLUMN, *FEATURE_COLUMNS]
    ).reset_index(drop=True)

    print(f"Feature records: {len(df):,}")
    print(f"Locations: {df['location_id'].nunique()}")

    # Keep only selected features and required metadata.
    selected_columns = [
        TIME_COLUMN,
        "location_id",
        "location_name",
        "grid_id",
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
