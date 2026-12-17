"""
FINAL TEST EVALUATION - SELECTED RAINFALL MODELS

Models:
    R0 : Random Forest baseline
    R1 : Random Forest + Light Oversampling
    R2 : XGBoost Tweedie (power=1.5)
    R3 : XGBoost Tweedie (power=1.5)
         + Temporal + Spatial features

Data:
    Training       : 2017-2022
    Calibration    : 2023
    Validation     : 2024 (not used here)
    Final Test     : 2025-2026

IMPORTANT:
    - No model retraining.
    - No threshold recalibration.
    - No hyperparameter tuning.
    - Test data is used only for final evaluation.
    - Existing next-hour rainfall target is preserved.
    - R3 temporal/spatial features are reconstructed
      using the same logic as the training script.

Metrics:
    1. Overall regression:
       MAE, MSE, RMSE, R2

    2. Rainy-hour regression:
       Rainy MAE, MSE, RMSE, R2

    3. Heavy-rain regression:
       Heavy MAE, MSE, RMSE

    4. Heavy-rain detection:
       Precision, Recall, F1, CSI, FAR, TP, FP, FN, TN

    5. Four-class rainfall classification:
       No Rain, Light Rain, Moderate Rain, Heavy Rain
       Precision, Recall, F1, Support

    6. Overall classification:
       Accuracy, Macro F1, Weighted F1

Run:
    python -m ml.training.test_selected_models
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
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
)


# 1. CONFIGURATION
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "ml" / "outputs" / "rainfall" / "selected_models"

TEST_FILE = Path(DATASET_OUTPUT_DIR) / "test.csv"

OUTPUT_DIR = PROJECT_ROOT / "ml" / "outputs" / "rainfall" / "test_selected_models"

EXPERIMENTS = [
    "R0",
    "R1",
    "R2",
    "R3",
]

LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"

# Rainfall thresholds
WET_RAIN_THRESHOLD = 0.1

LIGHT_RAIN_THRESHOLD = 0.1
MODERATE_RAIN_THRESHOLD = 2.5
HEAVY_RAIN_THRESHOLD = 7.5

VERY_HEAVY_RAIN_THRESHOLD = 20.0

# Four-class classification
CLASS_LABELS = [
    "No Rain",
    "Light Rain",
    "Moderate Rain",
    "Heavy Rain",
]

CLASS_IDS = [0, 1, 2, 3]

# R3 engineered features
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

EXTRA_FEATURES = TEMPORAL_FEATURES + SPATIAL_FEATURES


# 2. DATA PREPARATION
def prepare_dataframe(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    result = frame.copy()

    timestamp = pd.to_datetime(
        result[TIME_COLUMN],
        utc=True,
        errors="raise",
    )

    result[TIME_COLUMN] = timestamp.dt.tz_convert(LOCAL_TIMEZONE)

    return result.sort_values(
        [TIME_COLUMN],
        kind="stable",
    ).reset_index(drop=True)


def load_test_data() -> pd.DataFrame:

    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Test dataset not found: {TEST_FILE}")

    print(f"Loading test dataset: {TEST_FILE}")

    df = pd.read_csv(TEST_FILE)

    df = prepare_dataframe(df)

    required_columns = [
        TIME_COLUMN,
        TARGET_COLUMN,
        "location_id",
        *FEATURE_COLUMNS,
    ]

    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(f"test.csv is missing columns: {missing}")

    # Verify Test period
    years = sorted(df[TIME_COLUMN].dt.year.unique().tolist())

    if not years or min(years) < 2025 or max(years) > 2026:
        raise ValueError(f"Unexpected Test years: {years}. Expected only 2025-2026.")

    # Validate numeric columns
    numeric_columns = [
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    numeric = df[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Test dataset contains NaN or infinite base features/target.")

    if (numeric[TARGET_COLUMN] < 0).any():
        raise ValueError("Test dataset contains negative rainfall.")

    df[numeric_columns] = numeric

    print(f"Test rows : {len(df):,}")
    print(f"Test years: {years}")

    print(f"Test period: {df[TIME_COLUMN].min()} -> {df[TIME_COLUMN].max()}")

    return df


# 3. GRID IDENTIFICATION
def get_grid_keys(
    frame: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:

    if "grid_id" in frame.columns:
        keys = frame["grid_id"].astype(str)

    elif {
        "grid_latitude",
        "grid_longitude",
    }.issubset(frame.columns):
        keys = (
            frame["grid_latitude"].round(5).astype(str)
            + "_"
            + frame["grid_longitude"].round(5).astype(str)
        )

    elif "location_id" in frame.columns:
        keys = frame["location_id"].astype(str)

    else:
        raise ValueError(
            "Cannot identify spatial grids. "
            "Expected grid_id, coordinates or location_id."
        )

    if {
        "grid_latitude",
        "grid_longitude",
    }.issubset(frame.columns):
        coords = (
            frame.assign(_grid_key=keys)
            .groupby("_grid_key")[
                [
                    "grid_latitude",
                    "grid_longitude",
                ]
            ]
            .median()
        )

    else:
        coords = pd.DataFrame(
            index=pd.Index(
                keys.unique(),
                name="_grid_key",
            )
        )

    return keys, coords


# 4. TEMPORAL + SPATIAL FEATURE ENGINEERING
def add_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reconstruct R3 temporal/spatial features.

    Temporal:
        - rain_delta_1h
        - rain_delta_3h
        - rain_recent_vs_previous_3h

    Spatial:
        - Same-timestamp rainfall aggregation
        - Same-timestamp precipitation aggregation
        - Nearest two grids based on geographic distance

    No target values are used as input features.
    """

    result = frame.copy()

    # 4.1 Temporal features
    required_temporal = [
        "rain",
        "rain_lag_1",
        "rain_lag_3",
        "rain_rolling_sum_3h",
        "rain_rolling_sum_6h",
    ]

    missing = [column for column in required_temporal if column not in result.columns]

    if missing:
        raise ValueError(f"Cannot create temporal features: {missing}")

    result["rain_delta_1h"] = result["rain"] - result["rain_lag_1"]

    result["rain_delta_3h"] = result["rain"] - result["rain_lag_3"]

    result["rain_recent_vs_previous_3h"] = result["rain_rolling_sum_3h"] - (
        result["rain_rolling_sum_6h"] - result["rain_rolling_sum_3h"]
    )

    # 4.2 Grid identification
    keys, _ = get_grid_keys(result)

    result["_grid_key"] = keys.to_numpy()

    # 4.3 Same-time spatial aggregation

    for source_column, prefix in (
        ("rain", "spatial_rain"),
        ("precipitation", "spatial_precip"),
    ):
        if source_column not in result.columns:
            raise ValueError(f"Missing spatial source column: {source_column}")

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

    # 4.4 Nearest two grids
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

    # Geographic distance
    if {
        "grid_latitude",
        "grid_longitude",
    }.issubset(result.columns):
        grid_coords = (
            result.groupby("_grid_key")[
                [
                    "grid_latitude",
                    "grid_longitude",
                ]
            ]
            .median()
            .reindex([str(key) for key in grid_columns])
        )

        lat = np.radians(grid_coords["grid_latitude"].to_numpy(dtype=float))

        lon = np.radians(grid_coords["grid_longitude"].to_numpy(dtype=float))

        dlat = lat[:, None] - lat[None, :]

        dlon = lon[:, None] - lon[None, :]

        hav = (
            np.sin(dlat / 2) ** 2
            + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
        )

        distances = 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))

    else:
        # Same fallback ordering as training.
        n_grids = len(grid_columns)

        fallback_lat = np.arange(
            n_grids,
            dtype=float,
        )

        fallback_lon = np.zeros(
            n_grids,
            dtype=float,
        )

        lat = np.radians(fallback_lat)
        lon = np.radians(fallback_lon)

        dlat = lat[:, None] - lat[None, :]

        dlon = lon[:, None] - lon[None, :]

        hav = (
            np.sin(dlat / 2) ** 2
            + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
        )

        distances = 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))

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

    # 4.5 Fill missing spatial values
    for column in SPATIAL_FEATURES:
        mean_column = (
            "spatial_rain_mean_other_grids"
            if "rain" in column
            else "spatial_precip_mean_other_grids"
        )

        result[column] = result[column].fillna(result[mean_column])

    # 4.6 Validate engineered features
    result.drop(
        columns=["_grid_key"],
        inplace=True,
    )

    values = result[EXTRA_FEATURES].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        bad_columns = [
            column
            for column in EXTRA_FEATURES
            if not np.isfinite(result[column].to_numpy(dtype=float)).all()
        ]

        raise ValueError(
            f"Temporal/spatial features generated NaN/Inf values: {bad_columns}"
        )

    return result


# 5. MODEL AND CONFIG LOADING
def load_model_and_config(
    experiment_id: str,
) -> tuple[Any, dict[str, Any], float]:

    model_path = MODEL_DIR / f"{experiment_id.lower()}_model.joblib"

    config_path = MODEL_DIR / f"{experiment_id.lower()}_config.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    model = joblib.load(model_path)

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = json.load(file)

    # Verify calibration year
    if int(config.get("calibration_year", -1)) != 2023:
        raise ValueError(f"{experiment_id}: Config calibration_year must be 2023.")

    # Load saved prediction threshold

    threshold = config.get("prediction_threshold_mm")

    if threshold is None:
        raise ValueError(f"{experiment_id}: Missing saved prediction_threshold_mm.")

    threshold = float(threshold)

    if not np.isfinite(threshold):
        raise ValueError(f"{experiment_id}: Invalid threshold.")

    # Load feature list
    features = config.get("features")

    if not isinstance(features, list) or not features:
        raise ValueError(f"{experiment_id}: Missing feature list.")

    print(
        f"{experiment_id} | "
        f"Model: {model_path.name} | "
        f"Features: {len(features)} | "
        f"2023 threshold: {threshold:.2f} mm/h"
    )

    return model, config, threshold


# 6. FOUR-CLASS LABEL GENERATION
def convert_rainfall_to_classes(
    rainfall: np.ndarray,
) -> np.ndarray:
    """
    Convert rainfall into four fixed classes.

    Class 0: No Rain       < 0.1 mm/h
    Class 1: Light Rain    0.1 - < 2.5 mm/h
    Class 2: Moderate Rain 2.5 - < 7.5 mm/h
    Class 3: Heavy Rain    >= 7.5 mm/h

    The same fixed thresholds are used for both
    actual rainfall and predicted rainfall.
    """

    rainfall = np.asarray(
        rainfall,
        dtype=float,
    )

    classes = np.zeros(
        len(rainfall),
        dtype=int,
    )

    classes[
        (rainfall >= LIGHT_RAIN_THRESHOLD) & (rainfall < MODERATE_RAIN_THRESHOLD)
    ] = 1

    classes[
        (rainfall >= MODERATE_RAIN_THRESHOLD) & (rainfall < HEAVY_RAIN_THRESHOLD)
    ] = 2

    classes[rainfall >= HEAVY_RAIN_THRESHOLD] = 3

    return classes


# 7. SAFE R2
def calculate_safe_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:

    if len(y_true) < 2:
        return float("nan")

    if np.var(y_true) == 0:
        return float("nan")

    return float(
        r2_score(
            y_true,
            y_pred,
        )
    )


# 8. REGRESSION METRICS
def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """
    Calculate regression metrics for:

        1. Entire Test dataset
        2. Actual rainy hours: y_true >= 0.1
        3. Actual heavy-rain hours: y_true >= 7.5

    Rainy/heavy masks are based on actual rainfall,
    not predicted rainfall.
    """

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.maximum(
        np.asarray(
            y_pred,
            dtype=float,
        ),
        0.0,
    )

    # Overall

    overall_mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    overall_mse = mean_squared_error(
        y_true,
        y_pred,
    )

    overall_rmse = np.sqrt(overall_mse)

    overall_r2 = calculate_safe_r2(
        y_true,
        y_pred,
    )

    # Rainy hours

    rainy_mask = y_true >= WET_RAIN_THRESHOLD

    rainy_true = y_true[rainy_mask]
    rainy_pred = y_pred[rainy_mask]

    if rainy_mask.any():
        rainy_mae = mean_absolute_error(
            rainy_true,
            rainy_pred,
        )

        rainy_mse = mean_squared_error(
            rainy_true,
            rainy_pred,
        )

        rainy_rmse = np.sqrt(rainy_mse)

        rainy_r2 = calculate_safe_r2(
            rainy_true,
            rainy_pred,
        )

    else:
        rainy_mae = float("nan")
        rainy_mse = float("nan")
        rainy_rmse = float("nan")
        rainy_r2 = float("nan")

    # Heavy-rain hours

    heavy_mask = y_true >= HEAVY_RAIN_THRESHOLD

    heavy_true = y_true[heavy_mask]
    heavy_pred = y_pred[heavy_mask]

    if heavy_mask.any():
        heavy_mae = mean_absolute_error(
            heavy_true,
            heavy_pred,
        )

        heavy_mse = mean_squared_error(
            heavy_true,
            heavy_pred,
        )

        heavy_rmse = np.sqrt(heavy_mse)

    else:
        heavy_mae = float("nan")
        heavy_mse = float("nan")
        heavy_rmse = float("nan")

    return {
        # Overall
        "mae_mm": float(overall_mae),
        "mse_mm2": float(overall_mse),
        "rmse_mm": float(overall_rmse),
        "r2": float(overall_r2),
        # Rainy hours
        "rainy_rows": int(rainy_mask.sum()),
        "rainy_mae_mm": float(rainy_mae),
        "rainy_mse_mm2": float(rainy_mse),
        "rainy_rmse_mm": float(rainy_rmse),
        "rainy_r2": float(rainy_r2),
        # Heavy-rain hours
        "heavy_rows": int(heavy_mask.sum()),
        "heavy_mae_mm": float(heavy_mae),
        "heavy_mse_mm2": float(heavy_mse),
        "heavy_rmse_mm": float(heavy_rmse),
    }


# 9. HEAVY RAIN DETECTION METRICS
def calculate_heavy_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> dict[str, Any]:
    """
    Actual heavy:
        y_true >= 7.5 mm/h

    Predicted heavy:
        y_pred >= calibrated threshold from 2023

    The prediction threshold is NOT recalibrated on Test.
    """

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
        "actual_heavy_rows": int(actual_heavy.sum()),
        "predicted_heavy_rows": int(predicted_heavy.sum()),
    }


# 10. FOUR-CLASS CLASSIFICATION METRICS
def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    experiment_id: str,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Evaluate rainfall prediction as a four-class problem.

    Important:
        This is separate from calibrated Heavy Rain Detection.

        Here, both actual and predicted rainfall use fixed
        class boundaries: 0.1, 2.5 and 7.5 mm/h.
    """

    actual_classes = convert_rainfall_to_classes(y_true)

    predicted_classes = convert_rainfall_to_classes(y_pred)

    # Per-class Precision / Recall / F1
    precision, recall, f1, support = precision_recall_fscore_support(
        actual_classes,
        predicted_classes,
        labels=CLASS_IDS,
        zero_division=0,
    )

    class_rows = []

    for index, label in enumerate(CLASS_LABELS):
        class_rows.append(
            {
                "experiment": experiment_id,
                "class_id": CLASS_IDS[index],
                "rain_class": label,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
        )

    class_report_df = pd.DataFrame(class_rows)

    # Overall classification metrics
    accuracy = accuracy_score(
        actual_classes,
        predicted_classes,
    )

    macro_f1 = f1_score(
        actual_classes,
        predicted_classes,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        actual_classes,
        predicted_classes,
        labels=CLASS_IDS,
        average="weighted",
        zero_division=0,
    )

    overall_metrics = {
        "classification_accuracy": float(accuracy),
        "classification_macro_f1": float(macro_f1),
        "classification_weighted_f1": float(weighted_f1),
    }

    # Confusion matrix
    matrix = confusion_matrix(
        actual_classes,
        predicted_classes,
        labels=CLASS_IDS,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=CLASS_LABELS,
        columns=CLASS_LABELS,
    )

    confusion_df.index.name = "actual_class"

    confusion_df = confusion_df.reset_index().rename_axis(None, axis=1)

    confusion_df.insert(
        0,
        "experiment",
        experiment_id,
    )

    return (
        overall_metrics,
        class_report_df,
        confusion_df,
    )


# 11. SAVE ROW-LEVEL PREDICTIONS
def save_predictions(
    experiment_id: str,
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> None:

    metadata_columns = [
        column
        for column in (
            TIME_COLUMN,
            "location_id",
            "location_name",
            "grid_id",
            "grid_latitude",
            "grid_longitude",
        )
        if column in test_df.columns
    ]

    prediction_df = test_df[metadata_columns].copy()

    prediction_df["y_true_mm"] = y_true
    prediction_df["y_pred_mm"] = y_pred

    # Heavy detection labels
    prediction_df["actual_heavy"] = y_true >= HEAVY_RAIN_THRESHOLD

    prediction_df["predicted_heavy"] = y_pred >= threshold

    prediction_df["prediction_threshold_mm"] = threshold

    # Rainfall class labels
    actual_classes = convert_rainfall_to_classes(y_true)

    predicted_classes = convert_rainfall_to_classes(y_pred)

    prediction_df["actual_rain_class"] = np.array(CLASS_LABELS)[actual_classes]

    prediction_df["predicted_rain_class"] = np.array(CLASS_LABELS)[predicted_classes]

    prediction_df["actual_rain_class_id"] = actual_classes

    prediction_df["predicted_rain_class_id"] = predicted_classes

    prediction_df.to_csv(
        OUTPUT_DIR / f"{experiment_id.lower()}_predictions_test.csv",
        index=False,
    )


# 12. RUN ONE MODEL
def run_one_model(
    experiment_id: str,
    test_df: pd.DataFrame,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
]:

    print("\n" + "=" * 100)
    print(f"TESTING {experiment_id}")
    print("=" * 100)

    model, config, threshold = load_model_and_config(experiment_id)

    feature_columns = config["features"]

    # Validate features

    missing = [column for column in feature_columns if column not in test_df.columns]

    if missing:
        raise ValueError(f"{experiment_id}: Missing Test features: {missing}")

    X = test_df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{experiment_id}: Test features contain NaN/Inf.")

    y_true = pd.to_numeric(
        test_df[TARGET_COLUMN],
        errors="raise",
    ).to_numpy(dtype=float)

    # Predict
    # No model fitting.
    # No threshold calibration.
    # No test-set tuning.
    y_pred = np.maximum(
        model.predict(X),
        0.0,
    )

    # Regression metrics
    regression_metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    # Heavy detection metrics
    detection_metrics = calculate_heavy_detection_metrics(
        y_true,
        y_pred,
        threshold,
    )

    # Four-class classification metrics
    (
        classification_metrics,
        class_report_df,
        confusion_df,
    ) = calculate_classification_metrics(
        y_true,
        y_pred,
        experiment_id,
    )

    # Combine all metrics
    metrics = {
        "experiment": experiment_id,
        "feature_count": len(feature_columns),
        "calibration_year": 2023,
        "test_period": "2025-2026",
        "test_rows": len(test_df),
        **regression_metrics,
        **detection_metrics,
        **classification_metrics,
    }

    # Save predictions
    save_predictions(
        experiment_id,
        test_df,
        y_true,
        y_pred,
        threshold,
    )

    # Save per-class report

    class_report_df.to_csv(
        OUTPUT_DIR / (f"{experiment_id.lower()}_classification_report_test.csv"),
        index=False,
    )

    # Save confusion matrix
    confusion_df.to_csv(
        OUTPUT_DIR / (f"{experiment_id.lower()}_confusion_matrix_test.csv"),
        index=False,
    )

    # Print regression metrics
    print("\n[OVERALL REGRESSION]")

    print(f"MAE       : {metrics['mae_mm']:.5f}")

    print(f"MSE       : {metrics['mse_mm2']:.5f}")

    print(f"RMSE      : {metrics['rmse_mm']:.5f}")

    print(f"R2        : {metrics['r2']:.5f}")

    # Print rainy-hour metrics
    print("\n[RAINY-HOUR REGRESSION]")

    print(f"Rainy rows: {metrics['rainy_rows']:,}")

    print(f"Rainy MAE : {metrics['rainy_mae_mm']:.5f}")

    print(f"Rainy MSE : {metrics['rainy_mse_mm2']:.5f}")

    print(f"Rainy RMSE: {metrics['rainy_rmse_mm']:.5f}")

    print(f"Rainy R2  : {metrics['rainy_r2']:.5f}")

    # Print heavy-hour regression metrics
    print("\n[HEAVY-HOUR REGRESSION]")

    print(f"Heavy rows: {metrics['heavy_rows']:,}")

    print(f"Heavy MAE : {metrics['heavy_mae_mm']:.5f}")

    print(f"Heavy MSE : {metrics['heavy_mse_mm2']:.5f}")

    print(f"Heavy RMSE: {metrics['heavy_rmse_mm']:.5f}")

    # Print heavy detection metrics
    print("\n[HEAVY RAIN DETECTION]")

    print(f"Threshold : {threshold:.2f} mm/h")

    print(f"Precision : {metrics['heavy_precision']:.5f}")

    print(f"Recall    : {metrics['heavy_recall']:.5f}")

    print(f"Heavy F1  : {metrics['heavy_f1']:.5f}")

    print(f"Heavy CSI : {metrics['heavy_csi']:.5f}")

    print(f"Heavy FAR : {metrics['heavy_far']:.5f}")

    print(
        f"TP / FP / FN / TN: "
        f"{metrics['heavy_tp']} / "
        f"{metrics['heavy_fp']} / "
        f"{metrics['heavy_fn']} / "
        f"{metrics['heavy_tn']}"
    )

    # Print four-class metrics
    print("\n[FOUR-CLASS CLASSIFICATION]")

    print(f"Accuracy  : {metrics['classification_accuracy']:.5f}")

    print(f"Macro F1  : {metrics['classification_macro_f1']:.5f}")

    print(f"Weighted F1: {metrics['classification_weighted_f1']:.5f}")

    print("\nPer-class report:")

    print(
        class_report_df[
            [
                "rain_class",
                "precision",
                "recall",
                "f1",
                "support",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\nConfusion matrix:")

    print(confusion_df.drop(columns=["experiment"]).to_string(index=False))

    return (
        metrics,
        class_report_df,
        confusion_df,
    )


# 13. SAVE FINAL COMPARISON REPORTS
def save_final_reports(
    results: list[dict[str, Any]],
    all_class_reports: list[pd.DataFrame],
    all_confusion_matrices: list[pd.DataFrame],
) -> pd.DataFrame:

    comparison = pd.DataFrame(results)

    # Sort by Heavy F1
    comparison = comparison.sort_values(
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

    comparison.insert(
        0,
        "rank",
        np.arange(
            1,
            len(comparison) + 1,
        ),
    )

    # Full comparison
    comparison.to_csv(
        OUTPUT_DIR / "final_test_comparison_2025_2026.csv",
        index=False,
    )

    # Overall regression metrics
    regression_columns = [
        "experiment",
        "feature_count",
        "mae_mm",
        "mse_mm2",
        "rmse_mm",
        "r2",
    ]

    comparison[regression_columns].to_csv(
        OUTPUT_DIR / "overall_regression_metrics_test.csv",
        index=False,
    )

    # Rainy-hour regression metrics
    rainy_columns = [
        "experiment",
        "rainy_rows",
        "rainy_mae_mm",
        "rainy_mse_mm2",
        "rainy_rmse_mm",
        "rainy_r2",
    ]

    comparison[rainy_columns].to_csv(
        OUTPUT_DIR / "rainy_hour_regression_metrics_test.csv",
        index=False,
    )

    # Heavy-hour regression metrics
    heavy_regression_columns = [
        "experiment",
        "heavy_rows",
        "heavy_mae_mm",
        "heavy_mse_mm2",
        "heavy_rmse_mm",
    ]

    comparison[heavy_regression_columns].to_csv(
        OUTPUT_DIR / "heavy_hour_regression_metrics_test.csv",
        index=False,
    )

    # Heavy detection metrics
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
        "actual_heavy_rows",
        "predicted_heavy_rows",
    ]

    comparison[detection_columns].to_csv(
        OUTPUT_DIR / "heavy_rain_detection_metrics_test.csv",
        index=False,
    )

    # Overall classification metrics
    classification_columns = [
        "experiment",
        "classification_accuracy",
        "classification_macro_f1",
        "classification_weighted_f1",
    ]

    comparison[classification_columns].to_csv(
        OUTPUT_DIR / "overall_classification_metrics_test.csv",
        index=False,
    )

    # Combine per-class reports
    if all_class_reports:
        all_classes_df = pd.concat(
            all_class_reports,
            ignore_index=True,
        )

        all_classes_df.to_csv(
            OUTPUT_DIR / "four_class_metrics_all_models_test.csv",
            index=False,
        )

    # Combine confusion matrices
    if all_confusion_matrices:
        all_confusion_df = pd.concat(
            all_confusion_matrices,
            ignore_index=True,
        )

        all_confusion_df.to_csv(
            OUTPUT_DIR / "confusion_matrices_all_models_test.csv",
            index=False,
        )

    return comparison


# 14. MAIN
def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 100)
    print("FINAL TEST EVALUATION - FOUR SELECTED MODELS")
    print("=" * 100)

    print("Models       : R0, R1, R2, R3")
    print("Test period  : 2025-2026")
    print("Threshold    : Loaded from 2023 config")
    print("Retraining   : NO")
    print("Recalibrate  : NO")
    print("Test tuning  : NO")

    print("\nRainfall classes:")

    print("- No Rain       : < 0.1 mm/h")
    print("- Light Rain    : 0.1 - < 2.5 mm/h")
    print("- Moderate Rain : 2.5 - < 7.5 mm/h")
    print("- Heavy Rain    : >= 7.5 mm/h")

    # 14.1 Load Test
    test_df = load_test_data()

    # 14.2 Build R3 features
    print("\nBuilding temporal/spatial features for R3...")

    test_engineered = add_features(test_df)

    print(f"Feature engineering completed: {len(test_engineered):,} rows")

    # 14.3 Dataset statistics
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    no_rain_rows = int((y_test < LIGHT_RAIN_THRESHOLD).sum())

    light_rows = int(
        ((y_test >= LIGHT_RAIN_THRESHOLD) & (y_test < MODERATE_RAIN_THRESHOLD)).sum()
    )

    moderate_rows = int(
        ((y_test >= MODERATE_RAIN_THRESHOLD) & (y_test < HEAVY_RAIN_THRESHOLD)).sum()
    )

    heavy_rows = int((y_test >= HEAVY_RAIN_THRESHOLD).sum())

    print("\n" + "=" * 100)
    print("TEST DATA DISTRIBUTION")
    print("=" * 100)

    print(f"Total rows    : {len(y_test):,}")

    print(f"No Rain       : {no_rain_rows:,} ({no_rain_rows / len(y_test) * 100:.2f}%)")

    print(f"Light Rain    : {light_rows:,} ({light_rows / len(y_test) * 100:.2f}%)")

    print(
        f"Moderate Rain : {moderate_rows:,} ({moderate_rows / len(y_test) * 100:.2f}%)"
    )

    print(f"Heavy Rain    : {heavy_rows:,} ({heavy_rows / len(y_test) * 100:.2f}%)")

    print(f"Rainy hours   : {int((y_test >= WET_RAIN_THRESHOLD).sum()):,}")

    # 14.4 Evaluate selected models
    results = []

    all_class_reports = []

    all_confusion_matrices = []

    for experiment_id in EXPERIMENTS:
        # R0, R1, R2 use base features.
        # R3 uses engineered temporal/spatial features.

        if experiment_id == "R3":
            current_df = test_engineered

        else:
            current_df = test_df

        (
            result,
            class_report,
            confusion,
        ) = run_one_model(
            experiment_id,
            current_df,
        )

        results.append(result)

        all_class_reports.append(class_report)

        all_confusion_matrices.append(confusion)

    # 14.5 Save all comparison reports
    comparison = save_final_reports(
        results,
        all_class_reports,
        all_confusion_matrices,
    )

    # 14.6 Print final regression comparison
    regression_columns = [
        "rank",
        "experiment",
        "feature_count",
        "mae_mm",
        "mse_mm2",
        "rmse_mm",
        "r2",
    ]

    print("\n" + "=" * 130)
    print("OVERALL REGRESSION COMPARISON - TEST 2025-2026")
    print("=" * 130)

    print(
        comparison[regression_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    # 14.7 Print rainy-hour comparison
    rainy_columns = [
        "experiment",
        "rainy_rows",
        "rainy_mae_mm",
        "rainy_mse_mm2",
        "rainy_rmse_mm",
        "rainy_r2",
    ]

    print("\n" + "=" * 130)
    print("RAINY-HOUR REGRESSION COMPARISON")
    print("=" * 130)

    print(
        comparison[rainy_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    # 14.8 Print heavy-hour comparison
    heavy_regression_columns = [
        "experiment",
        "heavy_rows",
        "heavy_mae_mm",
        "heavy_mse_mm2",
        "heavy_rmse_mm",
    ]

    print("\n" + "=" * 100)
    print("HEAVY-HOUR REGRESSION COMPARISON")
    print("=" * 100)

    print(
        comparison[heavy_regression_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    # 14.9 Print heavy detection comparison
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
    ]

    print("\n" + "=" * 140)
    print("HEAVY RAIN DETECTION COMPARISON")
    print("=" * 140)

    print(
        comparison[detection_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    # 14.10 Print overall classification comparison
    classification_columns = [
        "experiment",
        "classification_accuracy",
        "classification_macro_f1",
        "classification_weighted_f1",
    ]

    print("\n" + "=" * 120)
    print("FOUR-CLASS CLASSIFICATION COMPARISON")
    print("=" * 120)

    print(
        comparison[classification_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    # 14.11 Final summary
    best_heavy_f1 = comparison.iloc[0]

    best_mae = comparison.loc[comparison["mae_mm"].idxmin()]

    best_rainy_rmse = comparison.loc[comparison["rainy_rmse_mm"].idxmin()]

    best_macro_f1 = comparison.loc[comparison["classification_macro_f1"].idxmax()]

    print("\n" + "=" * 100)
    print("FINAL TEST SUMMARY")
    print("=" * 100)

    print(
        f"Best Heavy F1       : "
        f"{best_heavy_f1['experiment']} "
        f"({best_heavy_f1['heavy_f1']:.5f})"
    )

    print(f"Best Overall MAE    : {best_mae['experiment']} ({best_mae['mae_mm']:.5f})")

    print(
        f"Best Rainy RMSE     : "
        f"{best_rainy_rmse['experiment']} "
        f"({best_rainy_rmse['rainy_rmse_mm']:.5f})"
    )

    print(
        f"Best Classification: "
        f"{best_macro_f1['experiment']} "
        f"(Macro F1 = "
        f"{best_macro_f1['classification_macro_f1']:.5f})"
    )

    # 14.12 Finish
    print("\n" + "=" * 100)
    print("TEST EVALUATION COMPLETED")
    print("=" * 100)

    print(f"Results saved to:\n{OUTPUT_DIR.resolve()}")

    print("\nGenerated files:")

    print("\n[Predictions]")

    for experiment_id in EXPERIMENTS:
        print(f"- {experiment_id.lower()}_predictions_test.csv")

    print("\n[Overall regression]")

    print("- overall_regression_metrics_test.csv")

    print("\n[Rainy-hour regression]")

    print("- rainy_hour_regression_metrics_test.csv")

    print("\n[Heavy-hour regression]")

    print("- heavy_hour_regression_metrics_test.csv")

    print("\n[Heavy detection]")

    print("- heavy_rain_detection_metrics_test.csv")

    print("\n[Four-class classification]")

    print("- overall_classification_metrics_test.csv")

    print("- four_class_metrics_all_models_test.csv")

    print("- confusion_matrices_all_models_test.csv")

    print("\n[Individual classification reports]")

    for experiment_id in EXPERIMENTS:
        print(f"- {experiment_id.lower()}_classification_report_test.csv")

        print(f"- {experiment_id.lower()}_confusion_matrix_test.csv")

    print("\n[Full comparison]")

    print("- final_test_comparison_2025_2026.csv")

    print("\nEvaluation protocol:")

    print("- Training       : 2017-2022")

    print("- Calibration    : 2023")

    print("- Validation     : 2024 (not used)")

    print("- Final Test     : 2025-2026")

    print("- No model retraining.")

    print("- No threshold recalibration.")

    print("- No test-set tuning.")

    print("=" * 100)


if __name__ == "__main__":
    main()
