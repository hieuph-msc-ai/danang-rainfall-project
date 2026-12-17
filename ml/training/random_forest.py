"""
Random Forest / XGBoost experiments (trimmed module).

Public API used by other modules:
    fit_experiment
    calibrate_threshold
    HEAVY_RAIN_THRESHOLD
    WET_RAIN_THRESHOLD
    CALIBRATION_YEAR
    EVALUATION_YEAR
    LIGHT_OVERSAMPLE_FACTORS
"""

from __future__ import annotations
import math
from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import precision_recall_fscore_support
from xgboost import XGBRegressor
from ml.config import RANDOM_FOREST_PARAMS


# CONFIGURATION
HEAVY_RAIN_THRESHOLD = 7.5
WET_RAIN_THRESHOLD = 0.1

CALIBRATION_YEAR = 2023
EVALUATION_YEAR = 2024

# Prediction threshold search range.
THRESHOLD_MIN = 3.0
THRESHOLD_MAX = 10.0
THRESHOLD_STEP = 0.25

RANDOM_STATE = 42

# Multiplier means total desired multiplicity.
LIGHT_OVERSAMPLE_FACTORS = {
    "moderate": 1.5,
    "very_heavy": 2.0,
}


# OVERSAMPLING
def _indices_for_multiplier(
    indices: np.ndarray,
    multiplier: float,
    rng: np.random.Generator,
) -> list[int]:
    """
    Generate additional row indices for a multiplier.

    Supports fractional oversampling.

    Example:
        2.0 -> add one complete copy.
        1.5 -> add approximately half a copy.
        3.0 -> add two complete copies.
    """

    if len(indices) == 0 or multiplier <= 1.0:
        return []

    extra_multiplier = multiplier - 1.0

    whole_copies = int(math.floor(extra_multiplier))

    fractional_part = extra_multiplier - whole_copies

    selected_indices = []

    # Add complete copies.
    for _ in range(whole_copies):
        selected_indices.extend(indices.tolist())

    # Add fractional copy.
    fractional_count = int(round(len(indices) * fractional_part))

    if fractional_count > 0:
        fractional_indices = rng.choice(
            indices,
            size=min(
                fractional_count,
                len(indices),
            ),
            replace=False,
        )

        selected_indices.extend(fractional_indices.tolist())

    return selected_indices


def oversample_indices(
    y: np.ndarray,
    factors: dict[str, float],
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """
    Oversample moderate and very-heavy rainfall samples.

    Moderate:
        7.5 <= rainfall < 20

    Very heavy:
        rainfall >= 20
    """

    rng = np.random.default_rng(random_state)

    moderate_indices = np.flatnonzero((y >= HEAVY_RAIN_THRESHOLD) & (y < 20.0))

    very_heavy_indices = np.flatnonzero(y >= 20.0)

    additional_indices = []

    additional_indices.extend(
        _indices_for_multiplier(
            moderate_indices,
            factors["moderate"],
            rng,
        )
    )

    additional_indices.extend(
        _indices_for_multiplier(
            very_heavy_indices,
            factors["very_heavy"],
            rng,
        )
    )

    original_indices = np.arange(
        len(y),
        dtype=int,
    )

    if not additional_indices:
        return original_indices

    return np.concatenate(
        [
            original_indices,
            np.asarray(
                additional_indices,
                dtype=int,
            ),
        ]
    )


# MODEL FACTORIES
def make_random_forest() -> RandomForestRegressor:
    """
    Create RandomForestRegressor using project configuration.
    """

    params = dict(RANDOM_FOREST_PARAMS)

    allowed_params = set(RandomForestRegressor().get_params().keys())

    params = {key: value for key, value in params.items() if key in allowed_params}

    params.setdefault(
        "random_state",
        RANDOM_STATE,
    )

    return RandomForestRegressor(**params)


def make_xgboost_regressor(
    objective: str = "reg:squarederror",
    tweedie_power: float = 1.5,
) -> XGBRegressor:
    """
    Create XGBoost regressor.

    Supported objectives:
        - reg:squarederror
        - reg:tweedie

    Tweedie variance power must be between 1 and 2
    for the compound Poisson-Gamma rainfall setting.
    """

    params = {
        "objective": objective,
        "n_estimators": 600,
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "tree_method": "hist",
    }

    if objective == "reg:tweedie":
        if not 1.0 < tweedie_power < 2.0:
            raise ValueError("Tweedie power must be between 1 and 2.")

        params["tweedie_variance_power"] = tweedie_power

    return XGBRegressor(**params)


# EXPERIMENT TRAINING
def fit_experiment(
    experiment_id: str,
    train_x: pd.DataFrame,
    train_y: np.ndarray,
) -> tuple[
    Any,
    dict[str, Any],
]:

    metadata = {
        "experiment": experiment_id,
    }

    x_fit = train_x
    y_fit = train_y

    sample_weight = None

    # R0: RF Baseline
    if experiment_id == "R0":
        model = make_random_forest()

    # R1: RF + Light Oversampling
    elif experiment_id == "R1":
        indices = oversample_indices(
            train_y,
            LIGHT_OVERSAMPLE_FACTORS,
        )

        x_fit = train_x.iloc[indices]

        y_fit = train_y[indices]

        model = make_random_forest()

        metadata.update(
            {
                "oversampling": (LIGHT_OVERSAMPLE_FACTORS),
            }
        )

    # R2: XGBoost + Tweedie Loss (power = 1.5)
    elif experiment_id == "R2":
        model = make_xgboost_regressor(
            objective="reg:tweedie",
            tweedie_power=1.5,
        )

        metadata.update(
            {
                "model_type": "XGBRegressor",
                "loss": "tweedie",
                "tweedie_variance_power": 1.5,
                "sample_weighting": False,
            }
        )

    # Fit model.
    if sample_weight is None:
        model.fit(
            x_fit,
            y_fit,
        )

    else:
        model.fit(
            x_fit,
            y_fit,
            sample_weight=sample_weight,
        )

    metadata["training_rows_after_sampling"] = int(len(y_fit))

    return model, metadata


# HEAVY RAIN DETECTION METRICS
def detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> dict[str, float]:

    # Actual heavy-rain threshold is fixed at 7.5 mm/h.
    actual_heavy = y_true >= HEAVY_RAIN_THRESHOLD

    # Prediction threshold can be calibrated.
    predicted_heavy = y_pred >= prediction_threshold

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual_heavy,
        predicted_heavy,
        average="binary",
        zero_division=0,
    )

    true_positives = int(
        np.logical_and(
            actual_heavy,
            predicted_heavy,
        ).sum()
    )

    false_positives = int(
        np.logical_and(
            ~actual_heavy,
            predicted_heavy,
        ).sum()
    )

    false_negatives = int(
        np.logical_and(
            actual_heavy,
            ~predicted_heavy,
        ).sum()
    )

    return {
        "prediction_threshold_mm": float(prediction_threshold),
        "heavy_precision": float(precision),
        "heavy_recall": float(recall),
        "heavy_f1": float(f1),
        "heavy_true_positives": (true_positives),
        "heavy_false_positives": (false_positives),
        "heavy_false_negatives": (false_negatives),
    }


# THRESHOLD CALIBRATION
def calibrate_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[
    float,
    pd.DataFrame,
]:
    """
    Find the best prediction threshold using calibration-year data.

    Selection priority:
        1. Highest Heavy F1
        2. Highest Precision
        3. Higher prediction threshold

    Actual heavy-rain label remains >= 7.5 mm/h.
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
        metrics = detection_metrics(
            y_true,
            y_pred,
            float(threshold),
        )

        rows.append(metrics)

    calibration_table = pd.DataFrame(rows)

    calibration_table = calibration_table.sort_values(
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

    best_threshold = float(calibration_table.iloc[0]["prediction_threshold_mm"])

    return (
        best_threshold,
        calibration_table,
    )
