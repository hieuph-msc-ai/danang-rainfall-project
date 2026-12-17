"""
Standalone combined rainfall regression experiments.

Experiments:
    R0: Base 32 features + Random Forest
    R1: Base 32 features + Random Forest + Light Oversampling
    R2: Base 32 features + XGBoost Tweedie (power=1.5)
    R3: Base + 3 temporal + 7 spatial features
            + XGBoost Tweedie (power=1.5)

Data:
    Train       : 2017-2022
    Calibration : 2023
    Evaluation  : 2024

IMPORTANT:
    - Does not import advanced_rainfall.py.
    - Temporal/spatial feature engineering is implemented here.
    - Original R0-R2 training logic is reused from random_forest.py.
    - test.csv is NOT loaded.
    - Target remains the existing next-hour rainfall target.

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
    LIGHT_OVERSAMPLE_FACTORS,
)


# CONFIGURATION
LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"
RANDOM_STATE = 42

OUTPUT_DIR = Path(RAINFALL_OUTPUT_DIR) / "selected_models"

# Temporal features
TEMPORAL_FEATURES = [
    "rain_delta_1h",
    "rain_delta_3h",
    "rain_recent_vs_previous_3h",
]

# Spatial features
SPATIAL_FEATURES = [
    "spatial_rain_mean_other_grids",
    "spatial_rain_max_other_grids",
    "spatial_rain_std_other_grids",
    "spatial_rain_nearest_1",
    "spatial_rain_nearest_2",
    "spatial_precip_mean_other_grids",
    "spatial_precip_max_other_grids",
]

EXTRA_FEATURES = TEMPORAL_FEATURES + SPATIAL_FEATURES

BASE_FEATURES = list(FEATURE_COLUMNS)

# R3: 32 + 3 + 7 = 42
R3_FEATURES = BASE_FEATURES + TEMPORAL_FEATURES + SPATIAL_FEATURES

# Selected experiments only
EXPERIMENTS = [
    {
        "experiment": "R0",
        "feature_set": "BASE",
        "regression_id": "R0",
        "features": BASE_FEATURES,
    },
    {
        "experiment": "R1",
        "feature_set": "BASE",
        "regression_id": "R1",
        "features": BASE_FEATURES,
    },
    {
        "experiment": "R2",
        "feature_set": "BASE",
        "regression_id": "R2",
        "features": BASE_FEATURES,
    },
    {
        "experiment": "R3",
        "feature_set": "R3_FEATURES",
        "regression_id": "R2",
        "features": R3_FEATURES,
    },
]


# LOAD DATASETS
def prepare_dataframe(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    frame = frame.copy()

    timestamp = pd.to_datetime(
        frame[TIME_COLUMN],
        utc=True,
        errors="raise",
    )

    frame[TIME_COLUMN] = timestamp.dt.tz_convert(LOCAL_TIMEZONE)

    return frame.sort_values(TIME_COLUMN).reset_index(drop=True)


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

    required_columns = [
        TIME_COLUMN,
        TARGET_COLUMN,
        *BASE_FEATURES,
    ]

    for name, frame in (
        ("train", train_df),
        ("validation", validation_df),
    ):
        missing = [column for column in required_columns if column not in frame.columns]

        if missing:
            raise ValueError(f"{name}.csv missing columns: {missing}")

        numeric = frame[[*BASE_FEATURES, TARGET_COLUMN]].apply(
            pd.to_numeric,
            errors="coerce",
        )

        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(
                f"{name}.csv contains NaN or infinite base features or target values."
            )

        if (numeric[TARGET_COLUMN] < 0).any():
            raise ValueError(f"{name}.csv contains negative rainfall.")

    return train_df, validation_df


# 3. TEMPORAL FEATURE ENGINEERING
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

    missing = [column for column in required if column not in result.columns]

    if missing:
        raise ValueError(f"Cannot build temporal features. Missing columns: {missing}")

    # Difference between current observed rainfall
    # and rainfall one hour earlier.
    result["rain_delta_1h"] = result["rain"] - result["rain_lag_1"]

    # Difference between current observed rainfall
    # and rainfall three hours earlier.
    result["rain_delta_3h"] = result["rain"] - result["rain_lag_3"]

    # Compare recent 3-hour rainfall against
    # the previous 3-hour rainfall.
    #
    # Recent period  : rolling_sum_3h
    # Previous period: rolling_sum_6h - rolling_sum_3h
    result["rain_recent_vs_previous_3h"] = result["rain_rolling_sum_3h"] - (
        result["rain_rolling_sum_6h"] - result["rain_rolling_sum_3h"]
    )

    return result


# GRID IDENTIFICATION AND COORDINATES
def get_grid_keys(
    frame: pd.DataFrame,
) -> pd.Series:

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
        "grid_latitude/grid_longitude, "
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
            frame.assign(_grid_key=frame["_grid_key"])
            .groupby("_grid_key")[
                [
                    "grid_latitude",
                    "grid_longitude",
                ]
            ]
            .median()
            .reindex(grid_columns)
        )

        latitudes = coordinate_frame["grid_latitude"].to_numpy(dtype=float)

        longitudes = coordinate_frame["grid_longitude"].to_numpy(dtype=float)

        if np.isfinite(latitudes).all() and np.isfinite(longitudes).all():
            return latitudes, longitudes

    # Fallback when geographic coordinates are unavailable.
    # This is a deterministic ordering, NOT geographic distance.
    n_grids = len(grid_columns)

    return (
        np.arange(n_grids, dtype=float),
        np.zeros(n_grids, dtype=float),
    )


# HAVERSINE DISTANCE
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
        + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    )

    distances = 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))

    return distances


# SPATIAL FEATURE ENGINEERING
def add_spatial_features(
    frame: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    result = frame.copy()

    if "rain" not in result.columns:
        raise ValueError("Spatial features require rain.")

    if "precipitation" not in result.columns:
        raise ValueError("Spatial features require precipitation.")

    # Stable grid identifier.
    result["_grid_key"] = get_grid_keys(result).to_numpy()

    # Same-timestamp spatial aggregation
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

        aligned = pivot.reindex(pd.Index(result[TIME_COLUMN]))

        matrix = aligned.to_numpy(dtype=float)

        key_to_col = {str(key): index for index, key in enumerate(grid_columns)}

        own_indices = result["_grid_key"].map(key_to_col).to_numpy(dtype=int)

        # Exclude the current grid.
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

            result[f"{prefix}_mean_other_grids"] = np.nanmean(
                masked,
                axis=1,
            )

            result[f"{prefix}_max_other_grids"] = np.nanmax(
                masked,
                axis=1,
            )

            if source_column == "rain":
                result["spatial_rain_std_other_grids"] = np.nanstd(
                    masked,
                    axis=1,
                )

    # Nearest two other grids
    rain_pivot = result.pivot_table(
        index=TIME_COLUMN,
        columns="_grid_key",
        values="rain",
        aggfunc="mean",
    )

    grid_columns = list(rain_pivot.columns)

    aligned_rain = rain_pivot.reindex(pd.Index(result[TIME_COLUMN])).to_numpy(
        dtype=float
    )

    key_to_col = {str(key): index for index, key in enumerate(grid_columns)}

    own_indices = result["_grid_key"].map(key_to_col).to_numpy(dtype=int)

    # Get static grid coordinates.
    latitudes, longitudes = get_grid_coordinates(
        result,
        grid_columns,
    )

    distances = calculate_haversine_matrix(
        latitudes,
        longitudes,
    )

    # Sort grids by distance.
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
            index for index in nearest_indices[own_index] if index != own_index
        ][:2]

        if neighbours:
            nearest_values[
                row_index,
                : len(neighbours),
            ] = aligned_rain[
                row_index,
                neighbours,
            ]

    result["spatial_rain_nearest_1"] = nearest_values[:, 0]

    result["spatial_rain_nearest_2"] = nearest_values[:, 1]

    # Fill missing spatial values
    # Use same-time other-grid mean.
    # No target or future information is used.
    for column in SPATIAL_FEATURES:
        if "rain" in column:
            fill_column = "spatial_rain_mean_other_grids"

        else:
            fill_column = "spatial_precip_mean_other_grids"

        result[column] = result[column].fillna(result[fill_column])

    # --------------------------------------------------------
    # 6.4 Validate spatial features
    # --------------------------------------------------------

    spatial_values = result[SPATIAL_FEATURES].to_numpy(dtype=float)

    if not np.isfinite(spatial_values).all():
        bad_columns = [
            column
            for column in SPATIAL_FEATURES
            if not np.isfinite(result[column].to_numpy(dtype=float)).all()
        ]

        raise ValueError(
            f"{dataset_name}: spatial features contain "
            f"NaN or infinite values: {bad_columns}. "
            "Check same-timestamp grid coverage."
        )

    result.drop(columns=["_grid_key"])

    return result


# BUILD ALL ENGINEERED FEATURES
def add_features(
    frame: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    print(f"Building temporal/spatial features: {dataset_name}")

    result = add_temporal_features(frame)

    result = add_spatial_features(
        result,
        dataset_name,
    )

    # Validate all engineered features.
    values = result[EXTRA_FEATURES].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{dataset_name}: engineered features contain NaN or infinite values."
        )

    return result


# DATA VALIDATION
def validate_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    dataset_name: str,
) -> None:

    missing = [column for column in feature_columns if column not in frame.columns]

    if missing:
        raise ValueError(f"{dataset_name} missing features: {missing}")

    values = (
        frame[feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )

    if not np.isfinite(values).all():
        raise ValueError(f"{dataset_name} contains NaN or infinite features.")

    target = pd.to_numeric(
        frame[TARGET_COLUMN],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not np.isfinite(target).all():
        raise ValueError(f"{dataset_name} contains invalid target values.")

    if (target < 0).any():
        raise ValueError(f"{dataset_name} contains negative rainfall.")


def get_xy(
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:

    x = frame[feature_columns].apply(pd.to_numeric, errors="raise").copy()

    y = pd.to_numeric(
        frame[TARGET_COLUMN],
        errors="raise",
    ).to_numpy(dtype=float)

    return x, y


# REGRESSION METRICS
def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:

    y_pred = np.maximum(
        y_pred,
        0.0,
    )

    wet_mask = y_true >= WET_RAIN_THRESHOLD

    heavy_mask = y_true >= HEAVY_RAIN_THRESHOLD

    return {
        "mae_mm": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),
        "rmse_mm": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        ),
        "r2": float(
            r2_score(
                y_true,
                y_pred,
            )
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


# HEAVY RAIN DETECTION METRICS
def calculate_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> dict[str, Any]:

    actual_heavy = y_true >= HEAVY_RAIN_THRESHOLD

    predicted_heavy = y_pred >= prediction_threshold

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

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0

    recall = tp / (tp + fn) if tp + fn > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    )

    csi = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0

    far = fp / (tp + fp) if tp + fp > 0 else 0.0

    return {
        "prediction_threshold_mm": float(prediction_threshold),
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


# FEATURE IMPORTANCE
def save_feature_importance(
    model: Any,
    experiment_id: str,
    feature_columns: list[str],
) -> None:

    if not hasattr(
        model,
        "feature_importances_",
    ):
        return

    importance = np.asarray(
        model.feature_importances_,
        dtype=float,
    )

    if len(importance) != len(feature_columns):
        raise ValueError(
            f"{experiment_id}: feature importance length "
            "does not match feature columns."
        )

    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": importance,
        }
    )

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    importance_df.to_csv(
        OUTPUT_DIR / f"{experiment_id.lower()}_feature_importance.csv",
        index=False,
    )


# 12. SAVE PREDICTIONS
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

    prediction_df = evaluation_df[metadata_columns].copy()

    y_pred = np.maximum(
        y_pred,
        0.0,
    )

    prediction_df["y_true_mm"] = y_true
    prediction_df["y_pred_mm"] = y_pred

    prediction_df["actual_heavy"] = y_true >= HEAVY_RAIN_THRESHOLD

    prediction_df["predicted_heavy"] = y_pred >= threshold

    prediction_df["prediction_threshold_mm"] = threshold

    prediction_df.to_csv(
        OUTPUT_DIR / f"{experiment_id.lower()}_predictions_2024.csv",
        index=False,
    )


# 13. SAVE EXPERIMENT CONFIG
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
        "heavy_rain_threshold_mm": (HEAVY_RAIN_THRESHOLD),
        "wet_rain_threshold_mm": (WET_RAIN_THRESHOLD),
        "prediction_threshold_mm": threshold,
        "threshold_selection": (
            "Highest F1, then highest precision, then highest prediction threshold"
        ),
        "metadata": metadata,
        "test_csv_loaded": False,
    }

    with (OUTPUT_DIR / f"{experiment_id.lower()}_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )


# 14. RUN ONE EXPERIMENT
def run_one_experiment(
    experiment: dict[str, Any],
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
) -> dict[str, Any]:

    experiment_id = experiment["experiment"]
    feature_set = experiment["feature_set"]
    regression_id = experiment["regression_id"]
    feature_columns = experiment["features"]

    print("\n" + "=" * 100)
    print(f"RUNNING: {experiment_id}")
    print(f"Feature set: {feature_set}")
    print(f"Regression model: {regression_id}")
    print(f"Feature count: {len(feature_columns)}")
    print("=" * 100)

    # Validate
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

    # Prepare data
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

    # Train original R0-R2 model
    model, metadata = fit_experiment(
        regression_id,
        train_x,
        train_y,
    )

    training_rows = metadata.get(
        "training_rows_after_sampling",
        len(train_x),
    )

    print(f"Training rows after sampling: {training_rows:,}")

    # Predict calibration data: 2023
    calibration_predictions = np.maximum(
        model.predict(calibration_x),
        0.0,
    )

    # Predict evaluation data: 2024
    evaluation_predictions = np.maximum(
        model.predict(evaluation_x),
        0.0,
    )

    # Calibrate threshold using 2023 only
    selected_threshold, calibration_table = calibrate_threshold(
        calibration_y,
        calibration_predictions,
    )

    calibration_table.to_csv(
        OUTPUT_DIR / (f"{experiment_id.lower()}_threshold_calibration_2023.csv"),
        index=False,
    )

    # Evaluate on 2024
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
        "feature_count": len(feature_columns),
        **regression_metrics,
        **detection_metrics,
        "training_rows_after_sampling": training_rows,
        "calibration_year": CALIBRATION_YEAR,
        "evaluation_year": EVALUATION_YEAR,
    }

    # Save model
    joblib.dump(
        model,
        OUTPUT_DIR / f"{experiment_id.lower()}_model.joblib",
    )

    # Save feature importance
    save_feature_importance(
        model,
        experiment_id,
        feature_columns,
    )

    # Save predictions
    save_predictions(
        experiment_id,
        evaluation_df,
        evaluation_y,
        evaluation_predictions,
        selected_threshold,
    )

    # Save config
    save_experiment_config(
        experiment_id,
        feature_set,
        regression_id,
        feature_columns,
        metadata,
        selected_threshold,
    )

    print(f"MAE       : {result['mae_mm']:.5f}")
    print(f"RMSE      : {result['rmse_mm']:.5f}")
    print(f"R2        : {result['r2']:.5f}")

    print(f"Threshold : {selected_threshold:.2f} mm/h")

    print(f"Precision : {result['heavy_precision']:.5f}")

    print(f"Recall    : {result['heavy_recall']:.5f}")

    print(f"Heavy F1  : {result['heavy_f1']:.5f}")

    print(f"Heavy CSI : {result['heavy_csi']:.5f}")

    print(f"Heavy FAR : {result['heavy_far']:.5f}")

    return result


# 15. MAIN
def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load datasets
    print("\nLoading train.csv and validation.csv...")

    train_df, validation_df = load_datasets()

    print(f"Original train rows      : {len(train_df):,}")
    print(f"Original validation rows : {len(validation_df):,}")

    # --------------------------------------------------------
    # Build engineered features
    #
    # Build features on complete splits before separating
    # validation into 2023 and 2024.
    # This preserves same-timestamp information across grids.
    # --------------------------------------------------------

    print("\nBuilding engineered features...")

    train_engineered = add_features(
        train_df,
        "train",
    )

    validation_engineered = add_features(
        validation_df,
        "validation",
    )

    # Split train: 2017-2022
    train_mask = train_engineered[TIME_COLUMN].dt.year <= CALIBRATION_YEAR - 1

    train_engineered = train_engineered.loc[train_mask].copy()

    if train_engineered.empty:
        raise ValueError("Training dataset is empty.")

    # Split calibration: 2023
    calibration_mask = validation_engineered[TIME_COLUMN].dt.year == CALIBRATION_YEAR

    calibration_df = validation_engineered.loc[calibration_mask].copy()

    # Split evaluation: 2024
    evaluation_mask = validation_engineered[TIME_COLUMN].dt.year == EVALUATION_YEAR

    evaluation_df = validation_engineered.loc[evaluation_mask].copy()

    if calibration_df.empty:
        raise ValueError(f"No calibration data for {CALIBRATION_YEAR}.")

    if evaluation_df.empty:
        raise ValueError(f"No evaluation data for {EVALUATION_YEAR}.")

    # Dataset summary
    train_y = train_engineered[TARGET_COLUMN].to_numpy(dtype=float)

    calibration_y = calibration_df[TARGET_COLUMN].to_numpy(dtype=float)

    evaluation_y = evaluation_df[TARGET_COLUMN].to_numpy(dtype=float)

    print("\n" + "=" * 100)
    print("COMBINED R0-R3 EXPERIMENTS")
    print("=" * 100)

    print(f"Train rows       : {len(train_engineered):,}")
    print(f"Calibration rows : {len(calibration_df):,}")
    print(f"Evaluation rows  : {len(evaluation_df):,}")

    print(f"Train heavy rows : {int((train_y >= HEAVY_RAIN_THRESHOLD).sum()):,}")

    print(f"2023 heavy rows  : {int((calibration_y >= HEAVY_RAIN_THRESHOLD).sum()):,}")

    print(f"2024 heavy rows  : {int((evaluation_y >= HEAVY_RAIN_THRESHOLD).sum()):,}")

    print(f"Base features    : {len(BASE_FEATURES)}")
    print(f"Temporal features: {len(TEMPORAL_FEATURES)}")
    print(f"Spatial features : {len(SPATIAL_FEATURES)}")

    print(f"R3 features      : {len(R3_FEATURES)}")

    print(f"R1 oversampling  : {LIGHT_OVERSAMPLE_FACTORS}")

    print("Experiments      : R0, R1, R2, R3")

    print("test.csv         : NOT LOADED / NOT USED")

    print("=" * 100)

    # Run all six experiments
    all_results = []

    for experiment in EXPERIMENTS:
        result = run_one_experiment(
            experiment=experiment,
            train_df=train_engineered,
            calibration_df=calibration_df,
            evaluation_df=evaluation_df,
        )

        all_results.append(result)

    # Final comparison
    comparison_df = pd.DataFrame(all_results)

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

    # Regression metrics
    regression_columns = [
        "experiment",
        "feature_count",
        "mae_mm",
        "rmse_mm",
        "r2",
        "wet_mae_mm",
        "wet_rmse_mm",
        "heavy_mae_mm",
        "heavy_rmse_mm",
    ]

    comparison_df[regression_columns].to_csv(
        OUTPUT_DIR / "regression_metrics_2024.csv",
        index=False,
    )

    # Heavy rain detection metrics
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

    comparison_df[detection_columns].to_csv(
        OUTPUT_DIR / "heavy_rain_detection_2024.csv",
        index=False,
    )

    # Print final comparison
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

    print("\n" + "=" * 150)
    print("FINAL COMPARISON - 2024 EVALUATION")
    print("=" * 150)

    print(
        comparison_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    # Finish
    print("\n" + "=" * 100)
    print("EXPERIMENTS COMPLETED")
    print("=" * 100)

    print(f"\nResults saved to:\n{OUTPUT_DIR.resolve()}")

    print("\nGenerated files:")
    print("- combined_comparison_2024.csv")
    print("- regression_metrics_2024.csv")
    print("- heavy_rain_detection_2024.csv")
    print("- Individual model files")
    print("- Individual feature importance files")
    print("- Individual prediction files")
    print("- Individual 2023 threshold calibration files")
    print("- Individual experiment configs")

    print("\nFeature definitions:")
    print("- R0-R2 : Base 32 features")
    print("- R3 : Base 32 + Temporal 3 + Spatial 7 = 42")

    print("\nData protocol:")
    print("- Train       : 2017-2022")
    print("- Calibration : 2023")
    print("- Evaluation  : 2024")
    print("- test.csv    : NOT LOADED")

    print("=" * 100)


if __name__ == "__main__":
    main()
