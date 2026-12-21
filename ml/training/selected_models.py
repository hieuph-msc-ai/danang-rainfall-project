
"""
Standalone combined rainfall regression experiments.

Experiments:
    R0: Base 32 features + Random Forest
    R3: Base + temporal + spatial features + XGBoost Tweedie
    R8: R3 + spatial contrast dynamics
    R9: R3 + humidity dynamics
    R12: R3 + temperature + humidity dynamics
    R18: R3 + spatial + temperature + humidity dynamics

Additional LightGBM experiments:
    LGBM_R18_REG
    LGBM_R18_TWEEDIE
    LGBM_R18_HURDLE

Protocol:
    Train       : 2017-2022
    Calibration : 2023
    Evaluation  : 2024
    Test        : test.csv is never loaded.

Run:
    python -m ml.training.selected_models
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    RAINFALL_OUTPUT_DIR,
)

from ml.training.random_forest import (
    fit_experiment,
    calibrate_threshold,
    HEAVY_RAIN_THRESHOLD,
    WET_RAIN_THRESHOLD,
    CALIBRATION_YEAR,
    EVALUATION_YEAR,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"
RANDOM_STATE = 42

OUTPUT_DIR = Path(RAINFALL_OUTPUT_DIR) / "selected_models_final"

BASE_FEATURES = list(FEATURE_COLUMNS)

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

R3_FEATURES = (
    BASE_FEATURES
    + TEMPORAL_FEATURES
    + SPATIAL_FEATURES
)

R8_FEATURES = (
    R3_FEATURES
    + SPATIAL_DYNAMICS_FEATURES
)

R9_FEATURES = (
    R3_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
)

R12_FEATURES = (
    R3_FEATURES
    + TEMPERATURE_DYNAMICS_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
)

R18_FEATURES = (
    R3_FEATURES
    + SPATIAL_DYNAMICS_FEATURES
    + TEMPERATURE_DYNAMICS_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
)

EXTRA_FEATURES = (
    TEMPORAL_FEATURES
    + SPATIAL_FEATURES
    + SPATIAL_DYNAMICS_FEATURES
    + TEMPERATURE_DYNAMICS_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
)


# ============================================================
# 2. LIGHTGBM CONFIGURATION
# ============================================================

# Use the same wet-rain threshold as the existing project.
WET_THRESHOLD = WET_RAIN_THRESHOLD

LIGHTGBM_COMMON_PARAMS = {
    "n_estimators": 700,
    "learning_rate": 0.035,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 80,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
    "force_col_wise": True,
}

LIGHTGBM_HURDLE_CLASSIFIER_PARAMS = {
    **LIGHTGBM_COMMON_PARAMS,
    "n_estimators": 600,
    "min_child_samples": 100,
    "objective": "binary",
    "class_weight": "balanced",
}

LIGHTGBM_EXPERIMENTS = [
    {
        "experiment": "LGBM_R18_REG",
        "feature_set": "R18",
        "regression_id": "LightGBM Regression",
        "model_type": "lightgbm_reg",
        "features": R18_FEATURES,
    },
    {
        "experiment": "LGBM_R18_TWEEDIE",
        "feature_set": "R18",
        "regression_id": "LightGBM Tweedie",
        "model_type": "lightgbm_tweedie",
        "features": R18_FEATURES,
    },
    {
        "experiment": "LGBM_R18_HURDLE",
        "feature_set": "R18",
        "regression_id": "LightGBM Hurdle",
        "model_type": "lightgbm_hurdle",
        "features": R18_FEATURES,
    },
]


# ============================================================
# 3. SELECTED EXPERIMENTS
# ============================================================

EXPERIMENTS = [
    {
        "experiment": "R0",
        "feature_set": "BASE",
        "regression_id": "R0",
        "model_type": "legacy",
        "features": BASE_FEATURES,
    },
    {
        "experiment": "R3",
        "feature_set": "BASE_PLUS_TEMPORAL_SPATIAL",
        "regression_id": "R2",
        "model_type": "legacy",
        "features": R3_FEATURES,
    },
    {
        "experiment": "R8",
        "feature_set": "R3_PLUS_SPATIAL_DYNAMICS",
        "regression_id": "R2",
        "model_type": "legacy",
        "features": R8_FEATURES,
    },
    {
        "experiment": "R9",
        "feature_set": "R3_PLUS_HUMIDITY_DYNAMICS",
        "regression_id": "R2",
        "model_type": "legacy",
        "features": R9_FEATURES,
    },
    {
        "experiment": "R12",
        "feature_set": "R3_PLUS_TEMPERATURE_HUMIDITY_DYNAMICS",
        "regression_id": "R2",
        "model_type": "legacy",
        "features": R12_FEATURES,
    },
    {
        "experiment": "R18",
        "feature_set": "R3_PLUS_SPATIAL_TEMPERATURE_HUMIDITY_DYNAMICS",
        "regression_id": "R2",
        "model_type": "legacy",
        "features": R18_FEATURES,
    },
]

ALL_EXPERIMENTS = EXPERIMENTS + LIGHTGBM_EXPERIMENTS


# ============================================================
# 4. LOAD AND PREPARE DATA
# ============================================================

def prepare_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    timestamp = pd.to_datetime(
        frame[TIME_COLUMN],
        utc=True,
        errors="raise",
    )

    frame[TIME_COLUMN] = timestamp.dt.tz_convert(LOCAL_TIMEZONE)

    return frame.sort_values(
        TIME_COLUMN
    ).reset_index(drop=True)


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = Path(DATASET_OUTPUT_DIR) / "train.csv"
    validation_path = Path(DATASET_OUTPUT_DIR) / "validation.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Cannot find dataset: {train_path}")

    if not validation_path.exists():
        raise FileNotFoundError(f"Cannot find dataset: {validation_path}")

    print(f"Loading: {train_path}")
    train_df = prepare_dataframe(pd.read_csv(train_path))

    print(f"Loading: {validation_path}")
    validation_df = prepare_dataframe(pd.read_csv(validation_path))

    required = [
        TIME_COLUMN,
        TARGET_COLUMN,
        *BASE_FEATURES,
    ]

    for name, frame in (
        ("train", train_df),
        ("validation", validation_df),
    ):
        missing = [
            column for column in required
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{name}.csv missing columns: {missing}"
            )

        numeric = frame[
            [*BASE_FEATURES, TARGET_COLUMN]
        ].apply(
            pd.to_numeric,
            errors="coerce",
        )

        if not np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{name}.csv contains NaN or infinite base features/target."
            )

        if (numeric[TARGET_COLUMN] < 0).any():
            raise ValueError(
                f"{name}.csv contains negative rainfall."
            )

    return train_df, validation_df


# ============================================================
# 5. GRID IDENTIFICATION AND SPATIAL HELPERS
# ============================================================

def get_grid_keys(frame: pd.DataFrame) -> pd.Series:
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
        "Spatial features require grid_id, grid_latitude/grid_longitude, "
        "or location_id."
    )


def get_grid_coordinates(
    frame: pd.DataFrame,
    grid_columns: list[str],
) -> tuple[np.ndarray, np.ndarray]:

    if {
        "grid_latitude",
        "grid_longitude",
    }.issubset(frame.columns):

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

    # Deterministic fallback; this is not geographic distance.
    n_grids = len(grid_columns)

    return (
        np.arange(n_grids, dtype=float),
        np.zeros(n_grids, dtype=float),
    )


def calculate_haversine_matrix(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> np.ndarray:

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
# 6. TEMPORAL FEATURES
# ============================================================

def add_temporal_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    result = frame.copy()

    required = [
        "rain",
        "rain_lag_1",
        "rain_lag_3",
        "rain_rolling_sum_3h",
        "rain_rolling_sum_6h",
    ]

    missing = [
        column for column in required
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot build temporal features. Missing: {missing}"
        )

    result["rain_delta_1h"] = (
        result["rain"] - result["rain_lag_1"]
    )

    result["rain_delta_3h"] = (
        result["rain"] - result["rain_lag_3"]
    )

    result["rain_recent_vs_previous_3h"] = (
        result["rain_rolling_sum_3h"]
        - (
            result["rain_rolling_sum_6h"]
            - result["rain_rolling_sum_3h"]
        )
    )

    return result


# ============================================================
# 7. SPATIAL FEATURES
# ============================================================

def add_spatial_features(
    frame: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    result = frame.copy()

    for column in ("rain", "precipitation"):
        if column not in result.columns:
            raise ValueError(
                f"Spatial features require {column}."
            )

    result["_grid_key"] = get_grid_keys(result).to_numpy()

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
        ).to_numpy(dtype=int)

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
    ).to_numpy(dtype=int)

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

    for column in SPATIAL_FEATURES:

        fill_column = (
            "spatial_rain_mean_other_grids"
            if "rain" in column
            else "spatial_precip_mean_other_grids"
        )

        result[column] = result[column].fillna(
            result[fill_column]
        )

    spatial_values = result[
        SPATIAL_FEATURES
    ].to_numpy(dtype=float)

    if not np.isfinite(spatial_values).all():

        bad = [
            column
            for column in SPATIAL_FEATURES
            if not np.isfinite(
                result[column].to_numpy(dtype=float)
            ).all()
        ]

        raise ValueError(
            f"{dataset_name}: spatial features contain NaN/inf: {bad}. "
            "Check same-timestamp grid coverage."
        )

    return result.drop(
        columns=["_grid_key"]
    )


# ============================================================
# 8. WEATHER DYNAMICS
# ============================================================

def add_weather_dynamics_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:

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
# 9. SPATIAL CONTRAST / HETEROGENEITY
# ============================================================

def add_spatial_dynamics_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:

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
        column for column in required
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
# 10. BUILD ALL FEATURES
# ============================================================

def add_features(
    frame: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    print(
        f"Building selected engineered features: {dataset_name}"
    )

    result = add_temporal_features(frame)

    result = add_spatial_features(
        result,
        dataset_name,
    )

    result = add_weather_dynamics_features(
        result
    )

    result = add_spatial_dynamics_features(
        result
    )

    missing = [
        column
        for column in EXTRA_FEATURES
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name}: failed to create features: {missing}"
        )

    values = result[
        EXTRA_FEATURES
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        bad = [
            column
            for column in EXTRA_FEATURES
            if not np.isfinite(
                result[column].to_numpy(dtype=float)
            ).all()
        ]

        raise ValueError(
            f"{dataset_name}: engineered features contain NaN/inf: {bad}"
        )

    return result


# ============================================================
# 11. VALIDATION AND DATA HELPERS
# ============================================================

def validate_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    dataset_name: str,
) -> None:

    missing = [
        column
        for column in feature_columns
        if column not in frame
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


def get_xy(
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:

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


def validate_all_experiment_features(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> None:

    for experiment in ALL_EXPERIMENTS:

        name = experiment["experiment"]
        features = experiment["features"]

        validate_features(
            train_df,
            features,
            f"{name} train",
        )

        validate_features(
            validation_df,
            features,
            f"{name} validation",
        )

    print(
        "All experiment features validated successfully."
    )


# ============================================================
# 12. LIGHTGBM MODEL TRAINING
# ============================================================

def import_lightgbm():
    try:
        from lightgbm import (
            LGBMRegressor,
            LGBMClassifier,
        )
    except ImportError as exc:
        raise ImportError(
            "LightGBM is not installed. Install it with:\n"
            "pip install lightgbm"
        ) from exc

    return LGBMRegressor, LGBMClassifier


def select_hurdle_probability_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, pd.DataFrame]:

    actual_wet = (
        y_true >= WET_THRESHOLD
    ).astype(int)

    if len(np.unique(actual_wet)) < 2:
        raise ValueError(
            "2023 calibration data must contain both wet and dry samples."
        )

    thresholds = np.round(
        np.arange(0.10, 0.901, 0.025),
        3,
    )

    rows = []

    for threshold in thresholds:

        predicted_wet = (
            probabilities >= threshold
        ).astype(int)

        f1 = f1_score(
            actual_wet,
            predicted_wet,
            zero_division=0,
        )

        tp = int(
            np.logical_and(
                actual_wet == 1,
                predicted_wet == 1,
            ).sum()
        )

        fp = int(
            np.logical_and(
                actual_wet == 0,
                predicted_wet == 1,
            ).sum()
        )

        fn = int(
            np.logical_and(
                actual_wet == 1,
                predicted_wet == 0,
            ).sum()
        )

        precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        rows.append({
            "probability_threshold": float(threshold),
            "wet_precision": float(precision),
            "wet_recall": float(recall),
            "wet_f1": float(f1),
            "wet_tp": tp,
            "wet_fp": fp,
            "wet_fn": fn,
        })

    calibration_df = pd.DataFrame(rows)

    calibration_df = calibration_df.sort_values(
        [
            "wet_f1",
            "wet_precision",
            "probability_threshold",
        ],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    best_threshold = float(
        calibration_df.iloc[0][
            "probability_threshold"
        ]
    )

    return best_threshold, calibration_df


def fit_lightgbm_experiment(
    experiment: dict[str, Any],
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    calibration_x: pd.DataFrame,
    calibration_y: np.ndarray,
) -> tuple[Any, dict[str, Any]]:

    LGBMRegressor, LGBMClassifier = import_lightgbm()

    experiment_id = experiment["experiment"]
    model_type = experiment["model_type"]

    metadata: dict[str, Any] = {
        "model_type": model_type,
        "training_rows": int(len(train_x)),
        "wet_threshold_mm": float(WET_THRESHOLD),
        "feature_count": int(train_x.shape[1]),
        "random_state": RANDOM_STATE,
    }

    print(
        f"\nTraining LightGBM model: {experiment_id}"
    )

    # --------------------------------------------------------
    # REGRESSION
    # --------------------------------------------------------

    if model_type == "lightgbm_reg":

        model = LGBMRegressor(
            **LIGHTGBM_COMMON_PARAMS,
            objective="regression",
        )

        model.fit(
            train_x,
            train_y,
        )

        metadata["objective"] = "regression"
        metadata["training_rows_after_sampling"] = int(
            len(train_x)
        )

        return model, metadata

    # --------------------------------------------------------
    # TWEEDIE
    # --------------------------------------------------------

    if model_type == "lightgbm_tweedie":

        model = LGBMRegressor(
            **LIGHTGBM_COMMON_PARAMS,
            objective="tweedie",
            tweedie_variance_power=1.5,
        )

        model.fit(
            train_x,
            train_y,
        )

        metadata["objective"] = "tweedie"
        metadata["tweedie_variance_power"] = 1.5
        metadata["training_rows_after_sampling"] = int(
            len(train_x)
        )

        return model, metadata

    # --------------------------------------------------------
    # HURDLE
    # --------------------------------------------------------

    if model_type == "lightgbm_hurdle":

        wet_mask = (
            train_y >= WET_THRESHOLD
        )

        wet_y = wet_mask.astype(int)

        if len(np.unique(wet_y)) < 2:
            raise ValueError(
                "Hurdle classifier training requires both wet and dry samples."
            )

        if int(wet_mask.sum()) < 10:
            raise ValueError(
                "Not enough wet samples to train Hurdle regression."
            )

        print(
            f"Hurdle wet samples: {int(wet_mask.sum()):,}"
        )

        print(
            f"Hurdle dry samples: {int((~wet_mask).sum()):,}"
        )

        classifier = LGBMClassifier(
            **LIGHTGBM_HURDLE_CLASSIFIER_PARAMS,
        )

        classifier.fit(
            train_x,
            wet_y,
        )

        # Train amount regressor only on wet samples.
        amount_regressor = LGBMRegressor(
            **LIGHTGBM_COMMON_PARAMS,
            objective="regression",
        )

        amount_regressor.fit(
            train_x.loc[wet_mask],
            train_y[wet_mask],
        )

        # Calibrate wet probability threshold on 2023 only.
        calibration_probabilities = classifier.predict_proba(
            calibration_x
        )[:, 1]

        wet_probability_threshold, wet_calibration_table = (
            select_hurdle_probability_threshold(
                calibration_y,
                calibration_probabilities,
            )
        )

        wet_calibration_table.to_csv(
            OUTPUT_DIR
            / f"{experiment_id.lower()}_wet_threshold_calibration_2023.csv",
            index=False,
        )

        model = {
            "model_type": "lightgbm_hurdle",
            "classifier": classifier,
            "amount_regressor": amount_regressor,
            "wet_probability_threshold": wet_probability_threshold,
            "wet_threshold_mm": float(WET_THRESHOLD),
            "feature_columns": list(train_x.columns),
        }

        metadata.update({
            "objective": "hurdle",
            "classifier_objective": "binary",
            "amount_regressor_objective": "regression",
            "wet_probability_threshold": float(
                wet_probability_threshold
            ),
            "training_wet_rows": int(wet_mask.sum()),
            "training_dry_rows": int((~wet_mask).sum()),
            "training_rows_after_sampling": int(len(train_x)),
        })

        print(
            "Selected wet probability threshold: "
            f"{wet_probability_threshold:.3f}"
        )

        return model, metadata

    raise ValueError(
        f"Unsupported LightGBM model type: {model_type}"
    )


# ============================================================
# 13. LIGHTGBM PREDICTION
# ============================================================

def predict_lightgbm_experiment(
    model: Any,
    model_type: str,
    x: pd.DataFrame,
) -> np.ndarray:

    if model_type in (
        "lightgbm_reg",
        "lightgbm_tweedie",
    ):

        predictions = model.predict(x)

        return np.maximum(
            np.asarray(predictions, dtype=float),
            0.0,
        )

    if model_type == "lightgbm_hurdle":

        classifier = model["classifier"]
        amount_regressor = model["amount_regressor"]

        probability_threshold = float(
            model["wet_probability_threshold"]
        )

        wet_probabilities = classifier.predict_proba(
            x
        )[:, 1]

        amount_predictions = amount_regressor.predict(
            x
        )

        amount_predictions = np.maximum(
            np.asarray(amount_predictions, dtype=float),
            0.0,
        )

        predictions = np.where(
            wet_probabilities >= probability_threshold,
            amount_predictions,
            0.0,
        )

        return predictions.astype(float)

    raise ValueError(
        f"Unsupported LightGBM model type: {model_type}"
    )


# ============================================================
# 14. METRICS
# ============================================================

def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:

    y_pred = np.maximum(
        y_pred,
        0.0,
    )

    wet_mask = (
        y_true >= WET_RAIN_THRESHOLD
    )

    heavy_mask = (
        y_true >= HEAVY_RAIN_THRESHOLD
    )

    return {
        "mae_mm": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "rmse_mm": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "r2": float(
            r2_score(y_true, y_pred)
        ),

        "wet_mae_mm": (
            float(
                mean_absolute_error(
                    y_true[wet_mask],
                    y_pred[wet_mask],
                )
            )
            if wet_mask.any()
            else float("nan")
        ),

        "wet_rmse_mm": (
            float(
                np.sqrt(
                    mean_squared_error(
                        y_true[wet_mask],
                        y_pred[wet_mask],
                    )
                )
            )
            if wet_mask.any()
            else float("nan")
        ),

        "heavy_mae_mm": (
            float(
                mean_absolute_error(
                    y_true[heavy_mask],
                    y_pred[heavy_mask],
                )
            )
            if heavy_mask.any()
            else float("nan")
        ),

        "heavy_rmse_mm": (
            float(
                np.sqrt(
                    mean_squared_error(
                        y_true[heavy_mask],
                        y_pred[heavy_mask],
                    )
                )
            )
            if heavy_mask.any()
            else float("nan")
        ),
    }


def calculate_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> dict[str, Any]:

    actual_heavy = (
        y_true >= HEAVY_RAIN_THRESHOLD
    )

    predicted_heavy = (
        y_pred >= prediction_threshold
    )

    tp = int(
        np.logical_and(
            actual_heavy,
            predicted_heavy,
        ).sum()
    )

    fp = int(
        np.logical_and(
            ~actual_heavy,
            predicted_heavy,
        ).sum()
    )

    fn = int(
        np.logical_and(
            actual_heavy,
            ~predicted_heavy,
        ).sum()
    )

    tn = int(
        np.logical_and(
            ~actual_heavy,
            ~predicted_heavy,
        ).sum()
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    csi = (
        tp / (tp + fp + fn)
        if tp + fp + fn
        else 0.0
    )

    far = (
        fp / (tp + fp)
        if tp + fp
        else 0.0
    )

    return {
        "prediction_threshold_mm": float(
            prediction_threshold
        ),
        "heavy_precision": float(precision),
        "heavy_recall": float(recall),
        "heavy_f1": float(f1),
        "heavy_csi": float(csi),
        "heavy_far": float(far),
        "heavy_tp": tp,
        "heavy_fp": fp,
        "heavy_fn": fn,
        "heavy_tn": tn,
    }


# ============================================================
# 15. SAVE FEATURE IMPORTANCE
# ============================================================

def save_one_feature_importance(
    model: Any,
    experiment_id: str,
    feature_columns: list[str],
    suffix: str = "",
) -> None:

    if not hasattr(model, "feature_importances_"):
        return

    importance = np.asarray(
        model.feature_importances_,
        dtype=float,
    )

    if len(importance) != len(feature_columns):
        raise ValueError(
            f"{experiment_id}: feature importance length mismatch."
        )

    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": importance,
    }).sort_values(
        "importance",
        ascending=False,
    )

    filename = (
        f"{experiment_id.lower()}"
        f"{suffix}_feature_importance.csv"
    )

    importance_df.to_csv(
        OUTPUT_DIR / filename,
        index=False,
    )


def save_feature_importance(
    model: Any,
    experiment_id: str,
    feature_columns: list[str],
    model_type: str,
) -> None:

    if model_type == "lightgbm_hurdle":

        save_one_feature_importance(
            model["classifier"],
            experiment_id,
            feature_columns,
            suffix="_classifier",
        )

        save_one_feature_importance(
            model["amount_regressor"],
            experiment_id,
            feature_columns,
            suffix="_amount_regressor",
        )

        return

    if model_type.startswith("lightgbm"):

        save_one_feature_importance(
            model,
            experiment_id,
            feature_columns,
        )

        return

    save_one_feature_importance(
        model,
        experiment_id,
        feature_columns,
    )


# ============================================================
# 16. SAVE PREDICTIONS
# ============================================================

def save_predictions(
    experiment_id: str,
    evaluation_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> None:

    metadata_columns = [
        column
        for column in (
            TIME_COLUMN,
            "grid_id",
            "location_id",
            "grid_latitude",
            "grid_longitude",
        )
        if column in evaluation_df.columns
    ]

    prediction_df = evaluation_df[
        metadata_columns
    ].copy()

    y_pred = np.maximum(
        y_pred,
        0.0,
    )

    prediction_df["y_true_mm"] = y_true
    prediction_df["y_pred_mm"] = y_pred

    prediction_df["actual_heavy"] = (
        y_true >= HEAVY_RAIN_THRESHOLD
    )

    prediction_df["predicted_heavy"] = (
        y_pred >= threshold
    )

    prediction_df["prediction_threshold_mm"] = (
        threshold
    )

    prediction_df.to_csv(
        OUTPUT_DIR
        / f"{experiment_id.lower()}_predictions_2024.csv",
        index=False,
    )


# ============================================================
# 17. SAVE CONFIG
# ============================================================

def save_experiment_config(
    experiment_id: str,
    feature_set: str,
    regression_id: str,
    feature_columns: list[str],
    metadata: dict[str, Any],
    threshold: float,
) -> None:

    config = {
        "experiment": experiment_id,
        "feature_set": feature_set,
        "regression_model": regression_id,
        "features": feature_columns,
        "feature_count": len(feature_columns),
        "calibration_year": CALIBRATION_YEAR,
        "evaluation_year": EVALUATION_YEAR,
        "heavy_rain_threshold_mm": HEAVY_RAIN_THRESHOLD,
        "wet_rain_threshold_mm": WET_RAIN_THRESHOLD,
        "prediction_threshold_mm": threshold,
        "threshold_selection": (
            "Highest F1, then highest precision, "
            "then highest prediction threshold"
        ),
        "metadata": metadata,
        "test_csv_loaded": False,
    }

    with (
        OUTPUT_DIR
        / f"{experiment_id.lower()}_config.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )


# ============================================================
# 18. RUN ONE EXPERIMENT
# ============================================================

def run_one_experiment(
    experiment: dict[str, Any],
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
) -> dict[str, Any]:

    experiment_id = experiment["experiment"]
    feature_set = experiment["feature_set"]
    regression_id = experiment["regression_id"]
    model_type = experiment["model_type"]
    feature_columns = experiment["features"]

    print("\n" + "=" * 110)
    print(f"RUNNING: {experiment_id}")
    print(f"Feature set: {feature_set}")
    print(f"Regression model: {regression_id}")
    print(f"Model type: {model_type}")
    print(f"Feature count: {len(feature_columns)}")
    print("=" * 110)

    validate_features(
        train_df,
        feature_columns,
        f"{experiment_id} train",
    )

    validate_features(
        calibration_df,
        feature_columns,
        f"{experiment_id} calibration",
    )

    validate_features(
        evaluation_df,
        feature_columns,
        f"{experiment_id} evaluation",
    )

    train_x, train_y = get_xy(
        train_df,
        feature_columns,
    )

    calibration_x, calibration_y = get_xy(
        calibration_df,
        feature_columns,
    )

    evaluation_x, evaluation_y = get_xy(
        evaluation_df,
        feature_columns,
    )

    # --------------------------------------------------------
    # FIT MODEL
    # --------------------------------------------------------

    if model_type.startswith("lightgbm"):

        model, metadata = fit_lightgbm_experiment(
            experiment=experiment,
            train_x=train_x,
            train_y=train_y,
            calibration_x=calibration_x,
            calibration_y=calibration_y,
        )

        calibration_predictions = (
            predict_lightgbm_experiment(
                model,
                model_type,
                calibration_x,
            )
        )

        evaluation_predictions = (
            predict_lightgbm_experiment(
                model,
                model_type,
                evaluation_x,
            )
        )

    else:

        model, metadata = fit_experiment(
            regression_id,
            train_x,
            train_y,
        )

        calibration_predictions = np.maximum(
            model.predict(calibration_x),
            0.0,
        )

        evaluation_predictions = np.maximum(
            model.predict(evaluation_x),
            0.0,
        )

    training_rows = metadata.get(
        "training_rows_after_sampling",
        len(train_x),
    )

    print(
        f"Training rows after sampling: {training_rows:,}"
    )

    # --------------------------------------------------------
    # CALIBRATE HEAVY RAIN THRESHOLD ON 2023
    # --------------------------------------------------------

    selected_threshold, calibration_table = (
        calibrate_threshold(
            calibration_y,
            calibration_predictions,
        )
    )

    calibration_table.to_csv(
        OUTPUT_DIR
        / f"{experiment_id.lower()}_threshold_calibration_2023.csv",
        index=False,
    )

    # --------------------------------------------------------
    # EVALUATE ON 2024
    # --------------------------------------------------------

    regression_metrics = calculate_regression_metrics(
        evaluation_y,
        evaluation_predictions,
    )

    detection_metrics = calculate_detection_metrics(
        evaluation_y,
        evaluation_predictions,
        selected_threshold,
    )

    result = {
        "experiment": experiment_id,
        "feature_set": feature_set,
        "regression_model": regression_id,
        "model_type": model_type,
        "feature_count": len(feature_columns),
        **regression_metrics,
        **detection_metrics,
        "training_rows_after_sampling": training_rows,
        "calibration_year": CALIBRATION_YEAR,
        "evaluation_year": EVALUATION_YEAR,
    }

    if model_type == "lightgbm_hurdle":

        result["wet_probability_threshold"] = float(
            metadata["wet_probability_threshold"]
        )

        result["wet_threshold_mm"] = float(
            WET_THRESHOLD
        )

    # --------------------------------------------------------
    # SAVE MODEL AND OUTPUTS
    # --------------------------------------------------------

    joblib.dump(
        model,
        OUTPUT_DIR
        / f"{experiment_id.lower()}_model.joblib",
    )

    save_feature_importance(
        model,
        experiment_id,
        feature_columns,
        model_type,
    )

    save_predictions(
        experiment_id,
        evaluation_df,
        evaluation_y,
        evaluation_predictions,
        selected_threshold,
    )

    save_experiment_config(
        experiment_id,
        feature_set,
        regression_id,
        feature_columns,
        metadata,
        selected_threshold,
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print(f"MAE       : {result['mae_mm']:.5f}")
    print(f"RMSE      : {result['rmse_mm']:.5f}")
    print(f"R2        : {result['r2']:.5f}")

    if model_type == "lightgbm_hurdle":
        print(
            "Wet probability threshold: "
            f"{metadata['wet_probability_threshold']:.3f}"
        )

    print(
        f"Heavy threshold : {selected_threshold:.2f} mm/h"
    )

    print(
        f"Precision : {result['heavy_precision']:.5f}"
    )

    print(
        f"Recall    : {result['heavy_recall']:.5f}"
    )

    print(
        f"Heavy F1  : {result['heavy_f1']:.5f}"
    )

    print(
        f"Heavy CSI : {result['heavy_csi']:.5f}"
    )

    print(
        f"Heavy FAR : {result['heavy_far']:.5f}"
    )

    return result


# ============================================================
# 19. MAIN
# ============================================================

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading train.csv and validation.csv...")

    train_df, validation_df = load_datasets()

    print(
        f"Original train rows      : {len(train_df):,}"
    )

    print(
        f"Original validation rows : {len(validation_df):,}"
    )

    # Engineer features for each complete split before splitting
    # validation into calibration and evaluation years.
    print("\nBuilding engineered features...")

    train_engineered = add_features(
        train_df,
        "train",
    )

    validation_engineered = add_features(
        validation_df,
        "validation",
    )

    validate_all_experiment_features(
        train_engineered,
        validation_engineered,
    )

    # --------------------------------------------------------
    # TRAIN: 2017-2022
    # --------------------------------------------------------

    train_mask = (
        train_engineered[TIME_COLUMN].dt.year
        <= CALIBRATION_YEAR - 1
    )

    train_engineered = train_engineered.loc[
        train_mask
    ].copy()

    if train_engineered.empty:
        raise ValueError(
            "Training dataset is empty."
        )

    # --------------------------------------------------------
    # CALIBRATION: 2023
    # --------------------------------------------------------

    calibration_df = validation_engineered.loc[
        validation_engineered[TIME_COLUMN].dt.year
        == CALIBRATION_YEAR
    ].copy()

    # --------------------------------------------------------
    # EVALUATION: 2024
    # --------------------------------------------------------

    evaluation_df = validation_engineered.loc[
        validation_engineered[TIME_COLUMN].dt.year
        == EVALUATION_YEAR
    ].copy()

    if calibration_df.empty:
        raise ValueError(
            f"No calibration data for {CALIBRATION_YEAR}."
        )

    if evaluation_df.empty:
        raise ValueError(
            f"No evaluation data for {EVALUATION_YEAR}."
        )

    train_y = train_engineered[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    calibration_y = calibration_df[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    evaluation_y = evaluation_df[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    # --------------------------------------------------------
    # DATA SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 110)
    print("SELECTED EXPERIMENTS")
    print("=" * 110)

    print(
        f"Train rows       : {len(train_engineered):,}"
    )

    print(
        f"Calibration rows : {len(calibration_df):,}"
    )

    print(
        f"Evaluation rows  : {len(evaluation_df):,}"
    )

    print(
        f"Train heavy rows : "
        f"{int((train_y >= HEAVY_RAIN_THRESHOLD).sum()):,}"
    )

    print(
        f"2023 heavy rows  : "
        f"{int((calibration_y >= HEAVY_RAIN_THRESHOLD).sum()):,}"
    )

    print(
        f"2024 heavy rows  : "
        f"{int((evaluation_y >= HEAVY_RAIN_THRESHOLD).sum()):,}"
    )

    print(
        f"Base features    : {len(BASE_FEATURES)}"
    )

    print(
        f"R3 features      : {len(R3_FEATURES)}"
    )

    print(
        f"R8 features      : {len(R8_FEATURES)}"
    )

    print(
        f"R9 features      : {len(R9_FEATURES)}"
    )

    print(
        f"R12 features     : {len(R12_FEATURES)}"
    )

    print(
        f"R18 features     : {len(R18_FEATURES)}"
    )

    print(
        "\nSelected models:"
    )

    for experiment in ALL_EXPERIMENTS:
        print(
            f"  - {experiment['experiment']} "
            f"({len(experiment['features'])} features)"
        )

    print("\ntest.csv         : NOT LOADED / NOT USED")
    print(f"Output directory : {OUTPUT_DIR.resolve()}")
    print("=" * 110)

    # --------------------------------------------------------
    # RUN EXPERIMENTS
    # --------------------------------------------------------

    all_results = []

    for experiment in ALL_EXPERIMENTS:

        result = run_one_experiment(
            experiment=experiment,
            train_df=train_engineered,
            calibration_df=calibration_df,
            evaluation_df=evaluation_df,
        )

        all_results.append(result)

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    comparison_df = pd.DataFrame(
        all_results
    )

    comparison_df = comparison_df.sort_values(
        [
            "heavy_f1",
            "heavy_precision",
            "mae_mm",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    comparison_df.insert(
        0,
        "rank",
        range(1, len(comparison_df) + 1),
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "combined_comparison_2024.csv",
        index=False,
    )

    # --------------------------------------------------------
    # REGRESSION METRICS
    # --------------------------------------------------------

    regression_columns = [
        "experiment",
        "regression_model",
        "feature_count",
        "mae_mm",
        "rmse_mm",
        "r2",
        "wet_mae_mm",
        "wet_rmse_mm",
        "heavy_mae_mm",
        "heavy_rmse_mm",
    ]

    comparison_df[
        regression_columns
    ].to_csv(
        OUTPUT_DIR / "regression_metrics_2024.csv",
        index=False,
    )

    # --------------------------------------------------------
    # HEAVY RAIN DETECTION METRICS
    # --------------------------------------------------------

    detection_columns = [
        "experiment",
        "prediction_threshold_mm",
        "heavy_precision",
        "heavy_recall",
        "heavy_f1",
        "heavy_csi",
        "heavy_far",
        "heavy_tp",
        "heavy_fp",
        "heavy_fn",
        "heavy_tn",
    ]

    if "wet_probability_threshold" in comparison_df.columns:
        detection_columns.insert(
            1,
            "wet_probability_threshold",
        )

    detection_columns = [
        column
        for column in detection_columns
        if column in comparison_df.columns
    ]

    comparison_df[
        detection_columns
    ].to_csv(
        OUTPUT_DIR / "heavy_rain_detection_2024.csv",
        index=False,
    )

    # --------------------------------------------------------
    # DISPLAY COMPARISON
    # --------------------------------------------------------

    display_columns = [
        "rank",
        "experiment",
        "feature_count",
        "mae_mm",
        "rmse_mm",
        "r2",
        "prediction_threshold_mm",
        "heavy_precision",
        "heavy_recall",
        "heavy_f1",
        "heavy_csi",
        "heavy_far",
        "heavy_tp",
        "heavy_fp",
        "heavy_fn",
    ]

    print("\n" + "=" * 160)
    print("FINAL COMPARISON - 2024 EVALUATION")
    print("=" * 160)

    print(
        comparison_df[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    # --------------------------------------------------------
    # BEST MODELS
    # --------------------------------------------------------

    best_f1 = comparison_df.iloc[0]

    best_mae = comparison_df.loc[
        comparison_df["mae_mm"].idxmin()
    ]

    best_rmse = comparison_df.loc[
        comparison_df["rmse_mm"].idxmin()
    ]

    print("\n" + "=" * 100)
    print("BEST MODELS - 2024")
    print("=" * 100)

    print(
        f"Best Heavy F1 : {best_f1['experiment']} "
        f"({best_f1['heavy_f1']:.5f})"
    )

    print(
        f"Best MAE      : {best_mae['experiment']} "
        f"({best_mae['mae_mm']:.5f})"
    )

    print(
        f"Best RMSE     : {best_rmse['experiment']} "
        f"({best_rmse['rmse_mm']:.5f})"
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 110)
    print("EXPERIMENTS COMPLETED")
    print("=" * 110)

    print(
        f"Results saved to:\n{OUTPUT_DIR.resolve()}"
    )

    print("\nGenerated summary files:")
    print("- combined_comparison_2024.csv")
    print("- regression_metrics_2024.csv")
    print("- heavy_rain_detection_2024.csv")

    print("\nIndividual outputs:")
    print("- *_model.joblib")
    print("- *_feature_importance.csv")
    print("- *_predictions_2024.csv")
    print("- *_config.json")
    print("- *_threshold_calibration_2023.csv")
    print("- *_wet_threshold_calibration_2023.csv (Hurdle only)")

    print("\nData protocol:")
    print("- Train       : 2017-2022")
    print("- Calibration : 2023")
    print("- Evaluation  : 2024")
    print("- test.csv    : NOT LOADED")

    print("=" * 110)


if __name__ == "__main__":
    main()
