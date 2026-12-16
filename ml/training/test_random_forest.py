
"""
Final Test Evaluation for Rainfall Regression Experiments R0-R10.

Protocol:
    Calibration : validation.csv, year 2023
    Final Test  : test.csv, years 2025-2026

Important:
    - Load saved models only. Never train or refit.
    - Calibrate Heavy prediction threshold on 2023 for EVERY model.
    - Never use test.csv to select thresholds.
    - Actual Heavy rainfall threshold remains 7.5 mm/hour.
    - target_rain is already the next-hour rainfall target.
"""

from __future__ import annotations
import logging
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
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

EXPERIMENTS = (
    "R0",
    "R1",
    "R2",
    "R3",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    PROJECT_ROOT
    / "ml"
    / "outputs"
    / "random_forest"
    / "threshold_tuning"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml"
    / "outputs"
    / "random_forest"
    / "test_evaluation"
)

VALIDATION_FILE = Path(DATASET_OUTPUT_DIR) / "validation.csv"
TEST_FILE = Path(DATASET_OUTPUT_DIR) / "test.csv"

LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"

CALIBRATION_YEAR = 2023

ACTUAL_WET_THRESHOLD = 0.1
ACTUAL_HEAVY_THRESHOLD = 7.5

# Threshold search: same range as the training experiments.
THRESHOLD_MIN = 3.0
THRESHOLD_MAX = 10.0
THRESHOLD_STEP = 0.25

METADATA_COLUMNS = [
    TIME_COLUMN,
    "location_id",
    "location_name",
    "grid_id",
    "grid_latitude",
    "grid_longitude",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. DATA PREPARATION
# ============================================================

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Convert timestamps to Vietnam local time.
    timestamp = pd.to_datetime(
        df[TIME_COLUMN],
        utc=True,
        errors="raise",
    )

    df[TIME_COLUMN] = timestamp.dt.tz_convert(
        LOCAL_TIMEZONE
    )

    return df


def validate_dataset(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    required_columns = (
        list(FEATURE_COLUMNS)
        + [TARGET_COLUMN, TIME_COLUMN, "location_id"]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing columns: "
            f"{missing_columns}"
        )

    X = df[FEATURE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    y = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce",
    )

    if X.isna().any().any():
        raise ValueError(
            f"{dataset_name} contains missing or "
            "non-numeric features."
        )

    if y.isna().any():
        raise ValueError(
            f"{dataset_name} contains missing targets."
        )

    if not np.isfinite(X.to_numpy(dtype=np.float64)).all():
        raise ValueError(
            f"{dataset_name} contains infinite features."
        )

    if not np.isfinite(y.to_numpy(dtype=np.float64)).all():
        raise ValueError(
            f"{dataset_name} contains infinite targets."
        )

    if (y < 0).any():
        raise ValueError(
            f"{dataset_name} contains negative rainfall."
        )


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation file not found: {VALIDATION_FILE}"
        )

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test file not found: {TEST_FILE}"
        )

    logger.info("Loading validation.csv...")
    validation_df = pd.read_csv(VALIDATION_FILE)

    logger.info("Loading test.csv...")
    test_df = pd.read_csv(TEST_FILE)

    validation_df = prepare_dataframe(validation_df)
    test_df = prepare_dataframe(test_df)

    validate_dataset(
        validation_df,
        "validation.csv",
    )

    validate_dataset(
        test_df,
        "test.csv",
    )

    # Deterministic sorting.
    sort_columns = [TIME_COLUMN, "location_id"]

    validation_df = validation_df.sort_values(
        sort_columns,
        kind="stable",
    ).reset_index(drop=True)

    test_df = test_df.sort_values(
        sort_columns,
        kind="stable",
    ).reset_index(drop=True)

    # Ensure unique location/time records.
    if validation_df.duplicated(
        [TIME_COLUMN, "location_id"]
    ).any():
        raise ValueError(
            "Duplicate location/time records in validation.csv."
        )

    if test_df.duplicated(
        [TIME_COLUMN, "location_id"]
    ).any():
        raise ValueError(
            "Duplicate location/time records in test.csv."
        )

    logger.info(
        "Validation rows: %s",
        f"{len(validation_df):,}",
    )

    logger.info(
        "Test rows: %s",
        f"{len(test_df):,}",
    )

    logger.info(
        "Features: %s",
        len(FEATURE_COLUMNS),
    )

    logger.info(
        "Test locations: %s",
        test_df["location_id"].nunique(),
    )

    return validation_df, test_df


# ============================================================
# 3. METRICS
# ============================================================

def calculate_binary_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float | int]:

    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)

    tp = int(np.sum(actual & predicted))
    tn = int(np.sum(~actual & ~predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> dict[str, float | int]:

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    # Wet rainfall detection.
    actual_wet = (
        y_true >= ACTUAL_WET_THRESHOLD
    )

    predicted_wet = (
        y_pred >= ACTUAL_WET_THRESHOLD
    )

    wet_metrics = calculate_binary_metrics(
        actual_wet,
        predicted_wet,
    )

    # Heavy rainfall detection.
    # Actual threshold is always 7.5 mm/h.
    actual_heavy = (
        y_true >= ACTUAL_HEAVY_THRESHOLD
    )

    predicted_heavy = (
        y_pred >= prediction_threshold
    )

    heavy_metrics = calculate_binary_metrics(
        actual_heavy,
        predicted_heavy,
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),

        "Wet_Precision": wet_metrics["Precision"],
        "Wet_Recall": wet_metrics["Recall"],
        "Wet_F1": wet_metrics["F1"],

        "Heavy_Precision": heavy_metrics["Precision"],
        "Heavy_Recall": heavy_metrics["Recall"],
        "Heavy_F1": heavy_metrics["F1"],

        "Heavy_TP": heavy_metrics["TP"],
        "Heavy_FP": heavy_metrics["FP"],
        "Heavy_FN": heavy_metrics["FN"],
        "Heavy_TN": heavy_metrics["TN"],
    }


# ============================================================
# 4. THRESHOLD CALIBRATION ON 2023
# ============================================================

def calibrate_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """
    Select the prediction threshold using 2023 only.

    Priority:
        1. Highest Heavy F1
        2. Highest Heavy Precision
        3. Higher prediction threshold

    Test data is never used here.
    """

    thresholds = np.round(
        np.arange(
            THRESHOLD_MIN,
            THRESHOLD_MAX + THRESHOLD_STEP / 2,
            THRESHOLD_STEP,
        ),
        2,
    )

    rows = []

    for threshold in thresholds:

        actual_heavy = (
            y_true >= ACTUAL_HEAVY_THRESHOLD
        )

        predicted_heavy = (
            y_pred >= threshold
        )

        metrics = calculate_binary_metrics(
            actual_heavy,
            predicted_heavy,
        )

        rows.append({
            "prediction_threshold_mm": float(threshold),
            "heavy_precision": metrics["Precision"],
            "heavy_recall": metrics["Recall"],
            "heavy_f1": metrics["F1"],
            "heavy_tp": metrics["TP"],
            "heavy_fp": metrics["FP"],
            "heavy_fn": metrics["FN"],
        })

    calibration_df = pd.DataFrame(rows)

    calibration_df = calibration_df.sort_values(
        [
            "heavy_f1",
            "heavy_precision",
            "prediction_threshold_mm",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    ).reset_index(drop=True)

    best_threshold = float(
        calibration_df.iloc[0][
            "prediction_threshold_mm"
        ]
    )

    return best_threshold, calibration_df


# ============================================================
# 5. MODEL LOADING
# ============================================================

def load_model(experiment_id: str) -> Any:

    model_path = (
        MODEL_DIR
        / f"{experiment_id.lower()}_model.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"{experiment_id} model not found: {model_path}"
        )

    logger.info(
        "%s | Loading model: %s",
        experiment_id,
        model_path,
    )

    return joblib.load(model_path)


# ============================================================
# 6. PREDICTION
# ============================================================

def predict_model(
    model: Any,
    X: pd.DataFrame,
    experiment_id: str,
) -> np.ndarray:

    expected_features = getattr(
        model,
        "n_features_in_",
        None,
    )

    if (
        expected_features is not None
        and expected_features != X.shape[1]
    ):
        raise ValueError(
            f"{experiment_id}: Model expects "
            f"{expected_features} features, "
            f"but received {X.shape[1]}."
        )

    predictions = model.predict(X)

    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    ).reshape(-1)

    if len(predictions) != len(X):
        raise ValueError(
            f"{experiment_id}: Prediction length mismatch."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            f"{experiment_id}: Predictions contain "
            "NaN or infinite values."
        )

    # Rainfall cannot be negative.
    predictions = np.maximum(
        predictions,
        0.0,
    )

    return predictions


# ============================================================
# 7. EVALUATE ONE EXPERIMENT
# ============================================================

def evaluate_experiment(
    experiment_id: str,
    calibration_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:

    logger.info("=" * 70)
    logger.info("Evaluating %s", experiment_id)
    logger.info("=" * 70)

    model = load_model(experiment_id)

    X_calibration = calibration_df[
        FEATURE_COLUMNS
    ]

    X_test = test_df[
        FEATURE_COLUMNS
    ]

    y_calibration = calibration_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.float64)

    y_test = test_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.float64)

    # --------------------------------------------------------
    # Predict 2023 calibration data.
    # --------------------------------------------------------

    calibration_predictions = predict_model(
        model,
        X_calibration,
        experiment_id,
    )

    # --------------------------------------------------------
    # Calibrate threshold on 2023.
    # --------------------------------------------------------

    threshold, calibration_table = calibrate_threshold(
        y_calibration,
        calibration_predictions,
    )

    calibration_path = (
        OUTPUT_DIR
        / f"{experiment_id.lower()}_calibration_2023.csv"
    )

    calibration_table.to_csv(
        calibration_path,
        index=False,
        encoding="utf-8-sig",
    )

    logger.info(
        "%s | Calibrated threshold: %.2f mm",
        experiment_id,
        threshold,
    )

    # --------------------------------------------------------
    # Predict Test data.
    # --------------------------------------------------------

    test_predictions = predict_model(
        model,
        X_test,
        experiment_id,
    )

    # --------------------------------------------------------
    # Evaluate Test data.
    # --------------------------------------------------------

    metrics = calculate_all_metrics(
        y_true=y_test,
        y_pred=test_predictions,
        prediction_threshold=threshold,
    )

    # --------------------------------------------------------
    # Create row-level prediction output.
    # --------------------------------------------------------

    metadata_columns = [
        column
        for column in METADATA_COLUMNS
        if column in test_df.columns
    ]

    prediction_df = test_df[
        metadata_columns
    ].copy()

    prediction_df["experiment_id"] = experiment_id

    prediction_df["y_true_mm"] = y_test
    prediction_df["y_pred_mm"] = test_predictions

    prediction_df["actual_wet"] = (
        y_test >= ACTUAL_WET_THRESHOLD
    )

    prediction_df["predicted_wet"] = (
        test_predictions >= ACTUAL_WET_THRESHOLD
    )

    prediction_df["actual_heavy"] = (
        y_test >= ACTUAL_HEAVY_THRESHOLD
    )

    prediction_df["predicted_heavy"] = (
        test_predictions >= threshold
    )

    prediction_df["prediction_threshold_mm"] = threshold

    metrics_row = {
        "experiment_id": experiment_id,
        "test_samples": len(test_df),
        "prediction_threshold_mm": threshold,
        **metrics,
    }

    # --------------------------------------------------------
    # Save individual predictions.
    # --------------------------------------------------------

    prediction_path = (
        OUTPUT_DIR
        / f"{experiment_id.lower()}_test_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False,
        encoding="utf-8-sig",
    )

    logger.info(
        "%s | MAE: %.6f | RMSE: %.6f | R2: %.6f",
        experiment_id,
        metrics["MAE"],
        metrics["RMSE"],
        metrics["R2"],
    )

    logger.info(
        "%s | Heavy Precision: %.4f | Recall: %.4f | F1: %.4f",
        experiment_id,
        metrics["Heavy_Precision"],
        metrics["Heavy_Recall"],
        metrics["Heavy_F1"],
    )

    logger.info(
        "%s | Saved predictions: %s",
        experiment_id,
        prediction_path,
    )

    return prediction_df, metrics_row


# ============================================================
# 8. PER-LOCATION EVALUATION
# ============================================================

def calculate_location_metrics(
    prediction_df: pd.DataFrame,
) -> list[dict]:

    results = []

    for location_id, group in prediction_df.groupby(
        "location_id",
        sort=True,
    ):

        y_true = group[
            "y_true_mm"
        ].to_numpy(dtype=np.float64)

        y_pred = group[
            "y_pred_mm"
        ].to_numpy(dtype=np.float64)

        threshold = float(
            group[
                "prediction_threshold_mm"
            ].iloc[0]
        )

        metrics = calculate_all_metrics(
            y_true,
            y_pred,
            threshold,
        )

        location_name = (
            group["location_name"].iloc[0]
            if "location_name" in group.columns
            else str(location_id)
        )

        results.append({
            "experiment_id": group[
                "experiment_id"
            ].iloc[0],

            "location_id": location_id,
            "location_name": location_name,

            "test_samples": len(group),
            "prediction_threshold_mm": threshold,

            **metrics,
        })

    return results


# ============================================================
# 9. MAIN
# ============================================================

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger.info("=" * 80)
    logger.info("FINAL RAINFALL MODEL TEST EVALUATION")
    logger.info("=" * 80)

    logger.info("Model directory: %s", MODEL_DIR)
    logger.info("Validation file: %s", VALIDATION_FILE)
    logger.info("Test file: %s", TEST_FILE)
    logger.info("Output directory: %s", OUTPUT_DIR)

    # --------------------------------------------------------
    # Load datasets.
    # --------------------------------------------------------

    validation_df, test_df = load_datasets()

    # --------------------------------------------------------
    # Extract 2023 calibration data only.
    # --------------------------------------------------------

    calibration_df = validation_df[
        validation_df[TIME_COLUMN].dt.year
        == CALIBRATION_YEAR
    ].copy()

    if calibration_df.empty:
        raise ValueError(
            "No calibration data found for 2023."
        )

    if test_df.empty:
        raise ValueError(
            "test.csv is empty."
        )

    logger.info(
        "2023 calibration rows: %s",
        f"{len(calibration_df):,}",
    )

    logger.info(
        "Test rows: %s",
        f"{len(test_df):,}",
    )

    logger.info(
        "2023 actual Heavy rows: %s",
        f"{int((calibration_df[TARGET_COLUMN] >= ACTUAL_HEAVY_THRESHOLD).sum()):,}",
    )

    logger.info(
        "Test actual Heavy rows: %s",
        f"{int((test_df[TARGET_COLUMN] >= ACTUAL_HEAVY_THRESHOLD).sum()):,}",
    )

    logger.info(
        "All models will use thresholds calibrated on 2023."
    )

    # --------------------------------------------------------
    # Evaluate all saved experiments.
    # --------------------------------------------------------

    overall_results = []
    location_results = []

    for experiment_id in EXPERIMENTS:

        prediction_df, metrics_row = evaluate_experiment(
            experiment_id=experiment_id,
            calibration_df=calibration_df,
            test_df=test_df,
        )

        overall_results.append(metrics_row)

        location_results.extend(
            calculate_location_metrics(
                prediction_df
            )
        )

    # --------------------------------------------------------
    # Overall comparison.
    # --------------------------------------------------------

    overall_df = pd.DataFrame(
        overall_results
    )

    overall_df = overall_df.sort_values(
        [
            "Heavy_F1",
            "MAE",
        ],
        ascending=[
            False,
            True,
        ],
    ).reset_index(drop=True)

    overall_path = (
        OUTPUT_DIR
        / "test_overall_comparison.csv"
    )

    overall_df.to_csv(
        overall_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Per-location comparison.
    # --------------------------------------------------------

    location_df = pd.DataFrame(
        location_results
    )

    location_path = (
        OUTPUT_DIR
        / "test_per_location_metrics.csv"
    )

    location_df.to_csv(
        location_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Final report.
    # --------------------------------------------------------

    display_columns = [
        "experiment_id",
        "MAE",
        "RMSE",
        "R2",
        "prediction_threshold_mm",
        "Heavy_Precision",
        "Heavy_Recall",
        "Heavy_F1",
        "Heavy_FP",
        "Heavy_FN",
    ]

    print("\n")
    print("=" * 110)
    print("FINAL COMPARISON - TEST DATA (2025-2026)")
    print("=" * 110)

    print(
        overall_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\n")
    print("=" * 80)
    print("OUTPUT FILES")
    print("=" * 80)

    print(f"Overall comparison : {overall_path}")
    print(f"Per-location       : {location_path}")

    print("\nImportant:")
    print("- Models R0-R3 were loaded from saved joblib files.")
    print("- No model was retrained.")
    print("- All Heavy prediction thresholds were calibrated on 2023.")
    print("- Test data was used only for final evaluation.")
    print("- Actual Heavy rainfall threshold remains 7.5 mm/hour.")

    print("=" * 80)


if __name__ == "__main__":
    main()
