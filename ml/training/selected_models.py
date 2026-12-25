
"""
Reusable feature-engineering utilities for rainfall models.

Responsibilities:
    - Load train.csv and validation.csv.
    - Build the engineered features used by R18.
    - Validate feature columns and values.
    - Prepare model input matrices.

R18 feature definitions are imported from ml.config.
This module does not train models or load test.csv.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    ALL_FEATURE_COLUMNS,
    TEMPORAL_FEATURES,
    SPATIAL_FEATURES,
    SPATIAL_DYNAMICS_FEATURES,
    TEMPERATURE_DYNAMICS_FEATURES,
    HUMIDITY_DYNAMICS_FEATURES,
    TARGET_COLUMN,
    TIME_COLUMN,
)


# ============================================================
# 1. FEATURE CONFIGURATION
# ============================================================

LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"
EXTRA_FEATURES = [
    column
    for column in ALL_FEATURE_COLUMNS
    if column not in FEATURE_COLUMNS
]


def validate_feature_configuration() -> None:
    """Check feature definitions imported from ml.config."""

    if len(ALL_FEATURE_COLUMNS) != len(set(ALL_FEATURE_COLUMNS)):
        raise ValueError(
            "ALL_FEATURE_COLUMNS contains duplicate feature names."
        )

    if len(FEATURE_COLUMNS) != 32:
        raise ValueError(
            f"Expected 32 base features, got {len(FEATURE_COLUMNS)}."
        )

    if len(ALL_FEATURE_COLUMNS) != 52:
        raise ValueError(
            f"Expected 52 R18 features, got {len(ALL_FEATURE_COLUMNS)}."
        )

    missing_base = [
        column
        for column in FEATURE_COLUMNS
        if column not in ALL_FEATURE_COLUMNS
    ]

    if missing_base:
        raise ValueError(
            f"R18 is missing base features: {missing_base}"
        )


validate_feature_configuration()


# ============================================================
# 2. DATA LOADING
# ============================================================

def prepare_dataframe(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize timestamps to the project's local timezone."""

    result = frame.copy()

    timestamp = pd.to_datetime(
        result[TIME_COLUMN],
        utc=True,
        errors="raise",
    )

    result[TIME_COLUMN] = timestamp.dt.tz_convert(
        LOCAL_TIMEZONE
    )

    return (
        result.sort_values(TIME_COLUMN)
        .reset_index(drop=True)
    )


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load train.csv and validation.csv.

    This function intentionally does not load test.csv.
    """

    train_path = Path(DATASET_OUTPUT_DIR) / "train.csv"
    validation_path = Path(DATASET_OUTPUT_DIR) / "validation.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Cannot find dataset: {train_path}"
        )

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Cannot find dataset: {validation_path}"
        )

    print(f"Loading: {train_path}")
    train_df = prepare_dataframe(
        pd.read_csv(train_path)
    )

    print(f"Loading: {validation_path}")
    validation_df = prepare_dataframe(
        pd.read_csv(validation_path)
    )

    required_columns = [
        TIME_COLUMN,
        TARGET_COLUMN,
        *FEATURE_COLUMNS,
    ]

    for name, frame in (
        ("train", train_df),
        ("validation", validation_df),
    ):
        missing = [
            column
            for column in required_columns
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{name}.csv missing columns: {missing}"
            )

        numeric = frame[
            [*FEATURE_COLUMNS, TARGET_COLUMN]
        ].apply(
            pd.to_numeric,
            errors="coerce",
        )

        if not np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{name}.csv contains NaN or infinite "
                "base features/target."
            )

        if (numeric[TARGET_COLUMN] < 0).any():
            raise ValueError(
                f"{name}.csv contains negative rainfall."
            )

    return train_df, validation_df


# ============================================================
# 3. GRID IDENTIFICATION
# ============================================================
def get_grid_keys(
    frame: pd.DataFrame,
) -> pd.Series:
    """Create a consistent identifier for each weather grid."""

    if "grid_id" in frame.columns:
        return frame["grid_id"].astype(str)

    if {
        "grid_latitude",
        "grid_longitude",
    }.issubset(frame.columns):

        return (
            frame["grid_latitude"].round(5).astype(str)
            + "_"
            + frame["grid_longitude"].round(5).astype(str)
        )

    if "location_id" in frame.columns:
        return frame["location_id"].astype(str)

    raise ValueError(
        "Spatial features require grid_id, "
        "grid_latitude/grid_longitude, or location_id."
    )


def get_grid_coordinates(
    frame: pd.DataFrame,
    grid_columns: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return latitude and longitude for each grid."""

    coordinate_columns = {
        "grid_latitude",
        "grid_longitude",
    }

    if coordinate_columns.issubset(frame.columns):

        coordinate_frame = (
            frame.groupby("_grid_key")[
                ["grid_latitude", "grid_longitude"]
            ]
            .median()
            .reindex(grid_columns)
        )

        latitudes = coordinate_frame[
            "grid_latitude"
        ].to_numpy(dtype=float)

        longitudes = coordinate_frame[
            "grid_longitude"
        ].to_numpy(dtype=float)

        if (
            np.isfinite(latitudes).all()
            and np.isfinite(longitudes).all()
        ):
            return latitudes, longitudes

    # Deterministic fallback.
    # This fallback is not a geographic distance.
    n_grids = len(grid_columns)

    return (
        np.arange(n_grids, dtype=float),
        np.zeros(n_grids, dtype=float),
    )


def calculate_haversine_matrix(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> np.ndarray:
    """Calculate pairwise geographic distances between grids."""

    lat = np.radians(latitudes)
    lon = np.radians(longitudes)

    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]

    hav = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat[:, None])
        * np.cos(lat[None, :])
        * np.sin(dlon / 2) ** 2
    )

    return 2 * np.arcsin(
        np.sqrt(np.clip(hav, 0, 1))
    )


# ============================================================
# 4. TEMPORAL FEATURES
# ============================================================
def add_temporal_features(
    frame: pd.DataFrame,
    dataset_name: str = "dataset",
) -> pd.DataFrame:
    """Create rainfall temporal features."""

    result = frame.copy()

    required = [
        TIME_COLUMN,
        "rain",
        "rain_lag_1",
        "rain_lag_3",
        "rain_rolling_sum_3h",
        "rain_rolling_sum_6h",
    ]

    # Validate required columns
    missing = [
        column
        for column in required
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name}: missing temporal columns: {missing}"
        )

    # Remove invalid timestamps
    before = len(result)

    result = result.loc[
        result[TIME_COLUMN].notna()
    ].copy()

    removed_nat = before - len(result)

    # Convert temporal source columns to numeric
    result[required[1:]] = (
        result[required[1:]]
        .apply(pd.to_numeric, errors="coerce")
    )

    # Remove rows without sufficient historical data
    source_values = result[
        required[1:]
    ].to_numpy(dtype=float)

    valid_mask = np.isfinite(
        source_values
    ).all(axis=1)

    removed_invalid = int(
        (~valid_mask).sum()
    )

    result = result.loc[
        valid_mask
    ].copy()

    if result.empty:
        raise ValueError(
            f"{dataset_name}: no valid rows remain "
            "for temporal feature generation."
        )

    # Calculate original R18 temporal features
    result["rain_delta_1h"] = (
        result["rain"]
        - result["rain_lag_1"]
    )

    result["rain_delta_3h"] = (
        result["rain"]
        - result["rain_lag_3"]
    )

    result["rain_recent_vs_previous_3h"] = (
        result["rain_rolling_sum_3h"]
        - (
            result["rain_rolling_sum_6h"]
            - result["rain_rolling_sum_3h"]
        )
    )

    # Validate temporal outputs
    temporal_features = [
        "rain_delta_1h",
        "rain_delta_3h",
        "rain_recent_vs_previous_3h",
    ]

    temporal_values = result[
        temporal_features
    ].to_numpy(dtype=float)

    if not np.isfinite(temporal_values).all():
        raise ValueError(
            f"{dataset_name}: temporal features still "
            "contain NaN/inf after source filtering."
        )

    print(
        f"[Temporal] Removed NaT rows: {removed_nat:,}"
    )

    print(
        "[Temporal] Removed rows without sufficient "
        f"historical data: {removed_invalid:,}"
    )

    print(
        f"[Temporal] Valid rows: {len(result):,}"
    )

    return result


# ============================================================
# SPATIAL FEATURES
# ============================================================
def add_spatial_features(
    frame: pd.DataFrame,
    dataset_name: str = "dataset",
) -> pd.DataFrame:
    """Calculate spatial rainfall and precipitation features."""

    result = frame.copy()

    # Validate source columns
    required_columns = [
        TIME_COLUMN,
        "rain",
        "precipitation",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in result.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: missing required columns: "
            f"{missing_columns}"
        )

    # Remove invalid timestamps
    before = len(result)

    result = result.loc[
        result[TIME_COLUMN].notna()
    ].copy()

    removed_nat = before - len(result)

    # Remove timestamps with insufficient source data
    source_valid = (
        result[["rain", "precipitation"]]
        .notna()
        .all(axis=1)
        &
        np.isfinite(
            result[["rain", "precipitation"]]
            .to_numpy(dtype=float)
        ).all(axis=1)
    )

    valid_grid_count = (
        source_valid.groupby(result[TIME_COLUMN])
        .transform("sum")
    )

    valid_timestamps = valid_grid_count >= 2

    removed_insufficient = int(
        (~valid_timestamps).sum()
    )

    result = result.loc[
        valid_timestamps
    ].copy()

    if result.empty:
        raise ValueError(
            f"{dataset_name}: no valid rows remain after "
            "spatial source-data filtering."
        )

    print(
        f"[Spatial] Removed NaT rows: {removed_nat:,}"
    )

    print(
        "[Spatial] Removed rows at timestamps with "
        f"insufficient source data: {removed_insufficient:,}"
    )

    # Prepare grid keys
    result["_grid_key"] = get_grid_keys(
        result
    ).to_numpy()

    # Other-grid statistics
    for source_column, prefix in (
        ("rain", "spatial_rain"),
        ("precipitation", "spatial_precip"),
    ):

        pivot = result.pivot_table(
            index=TIME_COLUMN,
            columns="_grid_key",
            values=source_column,
            aggfunc="mean",
        )

        grid_columns = list(pivot.columns)

        aligned = pivot.reindex(
            pd.Index(result[TIME_COLUMN])
        )

        matrix = aligned.to_numpy(dtype=float)

        key_to_col = {
            str(key): index
            for index, key in enumerate(grid_columns)
        }

        own_indices = result["_grid_key"].map(
            key_to_col
        )

        if own_indices.isna().any():
            raise ValueError(
                f"{dataset_name}: some grid keys cannot be "
                f"matched to {source_column} pivot columns."
            )

        own_indices = own_indices.to_numpy(dtype=int)

        masked = matrix.copy()

        masked[
            np.arange(len(result)),
            own_indices,
        ] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                category=RuntimeWarning,
            )

            result[
                f"{prefix}_mean_other_grids"
            ] = np.nanmean(masked, axis=1)

            result[
                f"{prefix}_max_other_grids"
            ] = np.nanmax(masked, axis=1)

            if source_column == "rain":
                result[
                    "spatial_rain_std_other_grids"
                ] = np.nanstd(masked, axis=1)

    # Nearest-grid rainfall
    rain_pivot = result.pivot_table(
        index=TIME_COLUMN,
        columns="_grid_key",
        values="rain",
        aggfunc="mean",
    )

    grid_columns = list(rain_pivot.columns)

    aligned_rain = rain_pivot.reindex(
        pd.Index(result[TIME_COLUMN])
    ).to_numpy(dtype=float)

    key_to_col = {
        str(key): index
        for index, key in enumerate(grid_columns)
    }

    own_indices = result["_grid_key"].map(
        key_to_col
    )

    if own_indices.isna().any():
        raise ValueError(
            f"{dataset_name}: some grid keys cannot be "
            "matched to rainfall pivot columns."
        )

    own_indices = own_indices.to_numpy(dtype=int)

    latitudes, longitudes = get_grid_coordinates(
        result,
        grid_columns,
    )

    distances = calculate_haversine_matrix(
        latitudes,
        longitudes,
    )

    nearest_indices = np.argsort(
        distances,
        axis=1,
    )

    nearest_values = np.full(
        (len(result), 2),
        np.nan,
        dtype=float,
    )

    for row_index, own_index in enumerate(own_indices):

        neighbours = [
            index
            for index in nearest_indices[own_index]
            if index != own_index
        ][:2]

        if neighbours:
            nearest_values[
                row_index,
                :len(neighbours),
            ] = aligned_rain[
                row_index,
                neighbours,
            ]

    result["spatial_rain_nearest_1"] = (
        nearest_values[:, 0]
    )

    result["spatial_rain_nearest_2"] = (
        nearest_values[:, 1]
    )

    # Handle missing spatial values
    for column in SPATIAL_FEATURES:

        if "rain" in column:
            fill_column = (
                "spatial_rain_mean_other_grids"
            )
        else:
            fill_column = (
                "spatial_precip_mean_other_grids"
            )

        result[column] = result[column].fillna(
            result[fill_column]
        )

    # Validate spatial features
    spatial_values = result[
        SPATIAL_FEATURES
    ].to_numpy(dtype=float)

    if not np.isfinite(spatial_values).all():

        bad_mask = ~np.isfinite(
            spatial_values
        ).all(axis=1)

        grid_coverage = (
            result.groupby(TIME_COLUMN)["_grid_key"]
            .nunique()
        )

        source_invalid = {}

        for column in ["rain", "precipitation"]:
            values = result[column].to_numpy(dtype=float)

            source_invalid[column] = {
                "NaN": int(np.isnan(values).sum()),
                "Inf": int(np.isinf(values).sum()),
            }

        invalid_counts = {}

        for column in SPATIAL_FEATURES:
            values = result[column].to_numpy(dtype=float)

            invalid_counts[column] = {
                "NaN": int(np.isnan(values).sum()),
                "Inf": int(np.isinf(values).sum()),
            }

        debug_columns = [
            TIME_COLUMN,
            "_grid_key",
            "grid_id",
            "location_id",
            "rain",
            "precipitation",
            *SPATIAL_FEATURES,
        ]

        debug_columns = [
            column
            for column in debug_columns
            if column in result.columns
        ]

        debug = result.loc[
            bad_mask,
            debug_columns,
        ].head(30)

        diagnostic = [
            f"Rows: {len(result):,} | Timestamps: {len(grid_coverage):,}",
            f"Unique grids: {result['_grid_key'].nunique()}",
            f"Grid coverage:\n{grid_coverage.value_counts().sort_index().to_string()}",
            f"Invalid source values: {source_invalid}",
            f"Invalid spatial features: {invalid_counts}",
            f"Rows with invalid features: {int(bad_mask.sum()):,}",
            f"Sample invalid rows:\n{debug.head(10).to_string(index=False)}",
        ]

        raise ValueError(
            f"{dataset_name}: spatial features contain NaN/inf.\n"
            + "\n".join(diagnostic)
        )

    return result.drop(
        columns=["_grid_key"]
    )


# ============================================================
# 6. WEATHER DYNAMICS
# ============================================================
def add_weather_dynamics_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Create temperature and humidity change features."""

    result = frame.copy()

    weather_columns = {
        "temperature_2m": "temperature",
        "relative_humidity_2m": "humidity",
    }

    missing = [
        column
        for column in weather_columns
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Weather dynamics missing columns: {missing}"
        )

    result["_grid_key"] = get_grid_keys(
        result
    ).to_numpy()

    result["_row_order"] = np.arange(len(result))

    result = result.sort_values(
        ["_grid_key", TIME_COLUMN]
    ).copy()

    for source_column, prefix in weather_columns.items():

        grouped = result.groupby(
            "_grid_key",
            sort=False,
        )[source_column]

        lag_1 = grouped.shift(1)
        lag_3 = grouped.shift(3)

        result[f"{prefix}_change_1h"] = (
            result[source_column] - lag_1
        ).fillna(0.0)

        result[f"{prefix}_change_3h"] = (
            result[source_column] - lag_3
        ).fillna(0.0)

    return (
        result.sort_values("_row_order")
        .drop(columns=["_grid_key", "_row_order"])
        .reset_index(drop=True)
    )


# ============================================================
# 7. SPATIAL DYNAMICS
# ============================================================

def add_spatial_dynamics_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Create spatial contrast and heterogeneity features."""

    result = frame.copy()

    required = [
        "rain",
        "precipitation",
        "spatial_rain_mean_other_grids",
        "spatial_rain_max_other_grids",
        "spatial_rain_std_other_grids",
        "spatial_rain_nearest_1",
        "spatial_rain_nearest_2",
        "spatial_precip_mean_other_grids",
    ]

    missing = [
        column
        for column in required
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Spatial dynamics missing columns: {missing}"
        )

    eps = 1e-6

    result["spatial_rain_contrast_mean"] = (
        result["rain"]
        - result["spatial_rain_mean_other_grids"]
    )

    result["spatial_rain_contrast_max"] = (
        result["spatial_rain_max_other_grids"]
        - result["rain"]
    )

    result["spatial_rain_cv"] = (
        result["spatial_rain_std_other_grids"]
        / (
            result["spatial_rain_mean_other_grids"].abs()
            + eps
        )
    )

    result["spatial_nearest_gradient"] = (
        result["spatial_rain_nearest_1"]
        - result["rain"]
    )

    result["spatial_nearest_gap"] = (
        result["spatial_rain_nearest_1"]
        - result["spatial_rain_nearest_2"]
    )

    result["spatial_precip_contrast_mean"] = (
        result["precipitation"]
        - result["spatial_precip_mean_other_grids"]
    )

    return result


# ============================================================
# 8. BUILD R18 FEATURES
# ============================================================


def add_features(
    frame: pd.DataFrame,
    dataset_name: str = "dataset",
) -> pd.DataFrame:
    """
    Build all engineered features required by R18.
    """

    print(
        f"\nBuilding R18 features: {dataset_name}"
    )

    # Validate base features
    missing_base = [
        column
        for column in FEATURE_COLUMNS
        if column not in frame.columns
    ]

    if missing_base:
        raise ValueError(
            f"{dataset_name}: missing base features: "
            f"{missing_base}"
        )

    result = frame.copy()

    initial_rows = len(result)

    # Temporal features
    result = add_temporal_features(
        result,
        dataset_name,
    )

    # Spatial features
    result = add_spatial_features(
        result,
        dataset_name,
    )

    # Weather dynamics features
    result = add_weather_dynamics_features(
        result
    )

    # Spatial dynamics features
    result = add_spatial_dynamics_features(
        result
    )

    # Validate feature configuration
    missing_features = [
        column
        for column in ALL_FEATURE_COLUMNS
        if column not in result.columns
    ]

    if missing_features:
        raise ValueError(
            f"{dataset_name}: failed to create R18 features: "
            f"{missing_features}"
        )

    # Validate all engineered features
    values = (
        result[EXTRA_FEATURES]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )

    if not np.isfinite(values).all():

        bad_features = []
        for column in EXTRA_FEATURES:
            column_values = pd.to_numeric(
                result[column],
                errors="coerce",
            ).to_numpy(dtype=float)

            invalid_count = int(
                (~np.isfinite(column_values)).sum()
            )

            if invalid_count > 0:
                bad_features.append(
                    f"{column}: {invalid_count} invalid rows"
                )

        raise ValueError(
            f"{dataset_name}: engineered features contain "
            "NaN/inf:\n"
            + "\n".join(bad_features)
        )

    # Final summary
    print("\n" + "=" * 70)
    print(f"R18 FEATURE GENERATION: {dataset_name}")
    print("=" * 70)

    print(
        f"Initial rows: {initial_rows:,}"
    )

    print(
        f"Final rows: {len(result):,}"
    )

    print(
        f"Removed rows: {initial_rows - len(result):,}"
    )

    print(
        f"Base features: {len(FEATURE_COLUMNS)}"
    )

    print(
        f"Engineered features: {len(EXTRA_FEATURES)}"
    )

    print(
        f"Total R18 features: {len(ALL_FEATURE_COLUMNS)}"
    )

    print(
        "Feature validation: PASSED"
    )

    print("=" * 70)

    return result


# ============================================================
# 9. FEATURE VALIDATION
# ============================================================

def validate_features(
    frame: pd.DataFrame,
    feature_columns: list[str] | None = None,
    dataset_name: str = "dataset",
    require_target: bool = True,
) -> None:
    """
    Validate feature existence and numeric values.

    Set require_target=False when validating inference input,
    because future rainfall targets are not available.
    """

    if feature_columns is None:
        feature_columns = ALL_FEATURE_COLUMNS

    missing = [
        column
        for column in feature_columns
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} missing features: {missing}"
        )

    values = (
        frame[feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{dataset_name} contains NaN/inf features."
        )

    if require_target:

        if TARGET_COLUMN not in frame.columns:
            raise ValueError(
                f"{dataset_name} missing target: {TARGET_COLUMN}"
            )

        target = pd.to_numeric(
            frame[TARGET_COLUMN],
            errors="coerce",
        ).to_numpy(dtype=float)

        if not np.isfinite(target).all():
            raise ValueError(
                f"{dataset_name} contains invalid target values."
            )

        if (target < 0).any():
            raise ValueError(
                f"{dataset_name} contains negative rainfall."
            )


# ============================================================
# 10. MODEL INPUT
# ============================================================

def get_xy(
    frame: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract feature matrix and target array."""

    if feature_columns is None:
        feature_columns = ALL_FEATURE_COLUMNS

    validate_features(
        frame,
        feature_columns,
        dataset_name="model input",
        require_target=True,
    )

    x = frame[
        feature_columns
    ].apply(
        pd.to_numeric,
        errors="raise",
    ).copy()

    y = pd.to_numeric(
        frame[TARGET_COLUMN],
        errors="raise",
    ).to_numpy(dtype=float)

    return x, y
