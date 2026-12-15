
"""
Evaluate saved Random Forest experiments on the frozen Test dataset.

Experiments:
    R0, R6, R9, R12, R13, R15, R16

Important:
    - Load thresholds from each experiment's saved JSON config.
    - Preserve row-level location and grid metadata.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENTS = (
    "R0",
    "R6",
    "R9",
    "R12",
    "R13",
    "R15",
    "R16",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    PROJECT_ROOT
    / "ml"
    / "outputs"
    / "random_forest"
    / "threshold_tuning"
)

TEST_FILE = Path(DATASET_OUTPUT_DIR) / "test.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml"
    / "outputs"
    / "random_forest"
    / "test_evaluation"
)

ACTUAL_WET_THRESHOLD = 0.1
ACTUAL_HEAVY_THRESHOLD = 7.5

PREDICTION_METADATA_COLUMNS = [
    TIME_COLUMN,
    "location_id",
    "location_name",
    "grid_id",
    "grid_latitude",
    "grid_longitude",
]

THRESHOLD_KEYS = {
    "prediction_threshold_mm",
    "best_prediction_threshold_mm",
    "heavy_prediction_threshold_mm",
    "selected_prediction_threshold_mm",
    "best_threshold_mm",
    "best_threshold",
    "prediction_threshold",
    "threshold_mm",
    "threshold",
}

TARGET_TRANSFORM_KEYS = {
    "target_transform",
    "y_transform",
    "target_scaler",
    "target_transformation",
}

LOG_TARGET_KEYS = {
    "use_log_target",
    "log_target",
    "target_log1p",
    "use_log1p",
    "log1p_target",
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# CONFIG HELPERS
# ============================================================

def normalize_key(key: str) -> str:
    return key.lower().strip().replace("-", "_").replace(" ", "_")


def find_config_value(
    data: Any,
    accepted_keys: set[str],
) -> tuple[str | None, Any]:
    """
    Recursively find a config value by key.
    """

    if isinstance(data, dict):
        for key, value in data.items():
            normalized = normalize_key(str(key))

            if normalized in accepted_keys:
                return str(key), value

        for value in data.values():
            found_key, found_value = find_config_value(
                value,
                accepted_keys,
            )

            if found_key is not None:
                return found_key, found_value

    elif isinstance(data, list):
        for value in data:
            found_key, found_value = find_config_value(
                value,
                accepted_keys,
            )

            if found_key is not None:
                return found_key, found_value

    return None, None


def load_experiment_config(experiment_id: str) -> dict:
    config_path = MODEL_DIR / f"{experiment_id.lower()}_config.json"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    return config


def get_saved_threshold(
    experiment_id: str,
    config: dict,
) -> float:
    """
    Load the saved threshold.
    Never calculate or calibrate a new threshold on Test.
    """

    key, value = find_config_value(
        config,
        THRESHOLD_KEYS,
    )

    if key is None:
        raise ValueError(
            f"{experiment_id}: Cannot find saved prediction threshold "
            f"in config. Please check the JSON config structure."
        )

    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{experiment_id}: Invalid threshold value "
            f"{key}={value!r}"
        ) from exc

    if not np.isfinite(threshold):
        raise ValueError(
            f"{experiment_id}: Threshold is not finite: {threshold}"
        )

    logger.info(
        "%s | Saved threshold: %.6f mm",
        experiment_id,
        threshold,
    )

    return threshold


def uses_log1p_target(config: dict) -> bool:
    """
    Detect log1p target transformation only when explicitly
    specified in the saved config.
    """

    key, value = find_config_value(
        config,
        LOG_TARGET_KEYS,
    )

    if key is not None:
        return str(value).strip().lower() in {
            "true",
            "1",
            "yes",
        }

    key, value = find_config_value(
        config,
        TARGET_TRANSFORM_KEYS,
    )

    if key is not None:
        if isinstance(value, str):
            normalized = value.lower().replace("_", "").replace("-", "")
            return normalized in {
                "log1p",
                "log",
                "logtransform",
            }

        if isinstance(value, dict):
            transform_name = str(
                value.get("name", value.get("type", ""))
            ).lower()

            return "log1p" in transform_name or transform_name == "log"

    return False


# ============================================================
# DATA LOADING
# ============================================================

def load_test_data() -> pd.DataFrame:
    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_FILE}"
        )

    logger.info("Loading frozen Test dataset: %s", TEST_FILE)

    df = pd.read_csv(TEST_FILE)

    required_columns = (
        list(FEATURE_COLUMNS)
        + [TARGET_COLUMN, TIME_COLUMN]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in test.csv: "
            f"{missing_columns}"
        )

    # Keep metadata from the original Test rows.
    available_metadata = [
        column
        for column in PREDICTION_METADATA_COLUMNS
        if column in df.columns
    ]

    if "location_id" not in df.columns:
        raise ValueError(
            "test.csv must contain location_id."
        )

    # Sort deterministically while preserving row alignment.
    df = df.sort_values(
        [TIME_COLUMN, "location_id"],
        kind="stable",
    ).reset_index(drop=True)

    # Validate features and target.
    X = df[FEATURE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    y = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce",
    )

    invalid_features = X.isna().any(axis=1)
    invalid_target = y.isna()

    invalid_rows = invalid_features | invalid_target

    if invalid_rows.any():
        raise ValueError(
            f"Test dataset contains {int(invalid_rows.sum())} "
            "rows with missing or non-numeric features/target. "
            "Please resolve these rows before evaluation."
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Test features contain infinite values."
        )

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(
            "Test target contains infinite values."
        )

    if (y < 0).any():
        raise ValueError(
            "Rainfall target contains negative values."
        )

    logger.info("Test rows: %s", f"{len(df):,}")
    logger.info("Number of features: %s", len(FEATURE_COLUMNS))
    logger.info(
        "Locations: %s",
        df["location_id"].nunique(),
    )

    return df


# ============================================================
# METRICS
# ============================================================

def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    errors = y_true - y_pred

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }


def calculate_binary_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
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

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if tp + tn + fp + fn > 0
        else 0.0
    )

    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "Accuracy": float(accuracy),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> dict:
    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    # Wet rainfall detection.
    actual_wet = y_true >= ACTUAL_WET_THRESHOLD
    predicted_wet = y_pred >= ACTUAL_WET_THRESHOLD

    wet_metrics = calculate_binary_metrics(
        actual_wet,
        predicted_wet,
    )

    # Heavy rainfall detection.
    # Actual heavy rainfall remains >= 7.5 mm/h.
    # Prediction uses the saved experiment-specific threshold.
    actual_heavy = y_true >= ACTUAL_HEAVY_THRESHOLD
    predicted_heavy = y_pred >= prediction_threshold

    heavy_metrics = calculate_binary_metrics(
        actual_heavy,
        predicted_heavy,
    )

    metrics.update({
        "Wet_Precision": wet_metrics["Precision"],
        "Wet_Recall": wet_metrics["Recall"],
        "Wet_F1": wet_metrics["F1"],
        "Wet_Accuracy": wet_metrics["Accuracy"],
        "Wet_TP": wet_metrics["TP"],
        "Wet_FP": wet_metrics["FP"],
        "Wet_FN": wet_metrics["FN"],

        "Heavy_Precision": heavy_metrics["Precision"],
        "Heavy_Recall": heavy_metrics["Recall"],
        "Heavy_F1": heavy_metrics["F1"],
        "Heavy_Accuracy": heavy_metrics["Accuracy"],
        "Heavy_TP": heavy_metrics["TP"],
        "Heavy_TN": heavy_metrics["TN"],
        "Heavy_FP": heavy_metrics["FP"],
        "Heavy_FN": heavy_metrics["FN"],
    })

    return metrics


# ============================================================
# MODEL LOADING AND PREDICTION
# ============================================================

def load_model(experiment_id: str):
    model_path = MODEL_DIR / f"{experiment_id.lower()}_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    logger.info(
        "%s | Loading model: %s",
        experiment_id,
        model_path.name,
    )

    return joblib.load(model_path)


def predict_experiment(
    experiment_id: str,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    logger.info("=" * 70)
    logger.info("Evaluating %s", experiment_id)
    logger.info("=" * 70)

    config = load_experiment_config(experiment_id)

    threshold = get_saved_threshold(
        experiment_id,
        config,
    )

    model = load_model(experiment_id)

    X = test_df[FEATURE_COLUMNS]

    # Check model feature count when available.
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
            f"{expected_features} features, but Test provides "
            f"{X.shape[1]} features."
        )

    # Prediction only. No fit, refit, or calibration.
    raw_predictions = model.predict(X)

    y_pred = np.asarray(
        raw_predictions,
        dtype=np.float64,
    ).reshape(-1)

    if len(y_pred) != len(test_df):
        raise ValueError(
            f"{experiment_id}: Prediction count does not "
            "match Test row count."
        )

    if not np.isfinite(y_pred).all():
        raise ValueError(
            f"{experiment_id}: Model returned NaN or infinite "
            "predictions."
        )

    # Reverse target transformation only if explicitly configured.
    if uses_log1p_target(config):
        logger.info(
            "%s | Applying inverse log1p transformation.",
            experiment_id,
        )

        y_pred = np.expm1(y_pred)

    # Rainfall cannot be negative.
    y_pred = np.maximum(y_pred, 0.0)

    y_true = test_df[TARGET_COLUMN].to_numpy(
        dtype=np.float64,
    )

    metrics = calculate_all_metrics(
        y_true=y_true,
        y_pred=y_pred,
        prediction_threshold=threshold,
    )

    # Preserve metadata from the exact rows used for prediction.
    prediction_df = test_df[
        [
            column
            for column in PREDICTION_METADATA_COLUMNS
            if column in test_df.columns
        ]
    ].copy()

    prediction_df["experiment_id"] = experiment_id
    prediction_df["y_true_mm"] = y_true
    prediction_df["y_pred_mm"] = y_pred

    prediction_df["actual_wet"] = (
        y_true >= ACTUAL_WET_THRESHOLD
    )

    prediction_df["predicted_wet"] = (
        y_pred >= ACTUAL_WET_THRESHOLD
    )

    prediction_df["actual_heavy"] = (
        y_true >= ACTUAL_HEAVY_THRESHOLD
    )

    prediction_df["predicted_heavy"] = (
        y_pred >= threshold
    )

    prediction_df["prediction_threshold_mm"] = threshold

    metrics_row = {
        "experiment_id": experiment_id,
        "test_samples": len(test_df),
        "prediction_threshold_mm": threshold,
        **metrics,
    }

    logger.info(
        "%s | MAE: %.4f | RMSE: %.4f | R2: %.4f",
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

    return prediction_df, metrics_row


# ============================================================
# PER-LOCATION EVALUATION
# ============================================================

def calculate_location_metrics(
    prediction_df: pd.DataFrame,
) -> list[dict]:
    results = []

    for location_id, group in prediction_df.groupby(
        "location_id",
        sort=True,
    ):
        y_true = group["y_true_mm"].to_numpy(
            dtype=np.float64,
        )

        y_pred = group["y_pred_mm"].to_numpy(
            dtype=np.float64,
        )

        threshold = float(
            group["prediction_threshold_mm"].iloc[0]
        )

        metrics = calculate_all_metrics(
            y_true=y_true,
            y_pred=y_pred,
            prediction_threshold=threshold,
        )

        location_name = (
            group["location_name"].iloc[0]
            if "location_name" in group.columns
            else str(location_id)
        )

        results.append({
            "experiment_id": group["experiment_id"].iloc[0],
            "location_id": location_id,
            "location_name": location_name,
            "test_samples": len(group),
            "prediction_threshold_mm": threshold,
            **metrics,
        })

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger.info("Starting frozen Test evaluation.")
    logger.info("Model directory: %s", MODEL_DIR)
    logger.info("Test dataset: %s", TEST_FILE)
    logger.info("Output directory: %s", OUTPUT_DIR)

    test_df = load_test_data()

    overall_results = []
    location_results = []

    for experiment_id in EXPERIMENTS:
        prediction_df, metrics_row = predict_experiment(
            experiment_id=experiment_id,
            test_df=test_df,
        )

        # Save row-level predictions for each experiment.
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
            "%s | Saved predictions: %s",
            experiment_id,
            prediction_path,
        )

        overall_results.append(metrics_row)

        location_results.extend(
            calculate_location_metrics(prediction_df)
        )

    # Overall comparison.
    overall_df = pd.DataFrame(overall_results)

    overall_path = OUTPUT_DIR / "test_overall_comparison.csv"

    overall_df.to_csv(
        overall_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Per-location comparison.
    location_df = pd.DataFrame(location_results)

    location_path = OUTPUT_DIR / "test_per_location_metrics.csv"

    location_df.to_csv(
        location_path,
        index=False,
        encoding="utf-8-sig",
    )

    logger.info("=" * 70)
    logger.info("TEST EVALUATION COMPLETED")
    logger.info("=" * 70)

    logger.info("Overall comparison: %s", overall_path)
    logger.info("Per-location metrics: %s", location_path)

    display_columns = [
        "experiment_id",
        "MAE",
        "RMSE",
        "R2",
        "Heavy_Precision",
        "Heavy_Recall",
        "Heavy_F1",
    ]

    print("\nOVERALL TEST COMPARISON")
    print(
        overall_df[display_columns].to_string(
            index=False,
        )
    )


if __name__ == "__main__":
    main()
