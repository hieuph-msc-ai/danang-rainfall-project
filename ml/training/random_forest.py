
"""
Random Forest experiments with threshold calibration.

Experiments:
    R0  : RF baseline
    R6  : RF + original sample weighting + original oversampling
    R9  : Gradient Boosting Huber + original sample weighting
    R12 : RF + light sample weighting
    R13 : RF + light oversampling
    R15 : RF + original sample weighting + light oversampling
    R16 : RF + light sample weighting + original oversampling

Data:
    Train      : 2017-2022
    Calibration: 2023
    Evaluation : 2024

IMPORTANT:
    - test.csv is NOT loaded or used.
    - Threshold is calibrated only on 2023.
    - Final metrics are reported on 2024.
    - Actual heavy-rain threshold is always 7.5 mm/hour.

Run from project root:
    python -m ml.training.random_forest
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_recall_fscore_support,
)

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    RANDOM_FOREST_PARAMS,
)

try:
    from ml.config import RANDOM_FOREST_OUTPUT_DIR
except ImportError:
    RANDOM_FOREST_OUTPUT_DIR = Path("ml/outputs/random_forest")


# ============================================================
# 1. CONFIGURATION
# ============================================================

HEAVY_RAIN_THRESHOLD = 7.5
WET_RAIN_THRESHOLD = 0.1

CALIBRATION_YEAR = 2023
EVALUATION_YEAR = 2024

# Prediction threshold search range.
THRESHOLD_MIN = 3.0
THRESHOLD_MAX = 10.0
THRESHOLD_STEP = 0.25

LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"

RANDOM_STATE = 42

OUTPUT_DIR = (
    Path(RANDOM_FOREST_OUTPUT_DIR)
    / "threshold_tuning"
)


# ============================================================
# 2. SAMPLE WEIGHT CONFIGURATION
# ============================================================

# Rainfall bins:
#
# [0, 0.1)
# [0.1, 2.5)
# [2.5, 7.5)
# [7.5, 20)
# [20, +inf)

ORIGINAL_SAMPLE_WEIGHTS = (
    1.0,
    1.0,
    2.0,
    4.0,
    6.0,
)

LIGHT_SAMPLE_WEIGHTS = (
    1.0,
    1.0,
    1.5,
    2.5,
    4.0,
)


# ============================================================
# 3. OVERSAMPLING CONFIGURATION
# ============================================================

# Multiplier means total desired multiplicity.
#
# Example:
# multiplier = 2.0
# -> original rows + one additional copy.
#
# multiplier = 1.5
# -> original rows + approximately half of the rows.

ORIGINAL_OVERSAMPLE_FACTORS = {
    "moderate": 2.0,
    "very_heavy": 3.0,
}

LIGHT_OVERSAMPLE_FACTORS = {
    "moderate": 1.5,
    "very_heavy": 2.0,
}


# ============================================================
# 4. DATA PREPARATION
# ============================================================

def prepare_dataframe(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare a dataframe without deprecated inplace operations.

    Convert timestamps to Vietnam local time before extracting
    calendar years for calibration/evaluation splitting.
    """

    frame = frame.copy()

    timestamp = pd.to_datetime(
        frame[TIME_COLUMN],
        utc=True,
        errors="raise",
    )

    frame[TIME_COLUMN] = timestamp.dt.tz_convert(
        LOCAL_TIMEZONE
    )

    return (
        frame
        .sort_values(TIME_COLUMN)
        .reset_index(drop=True)
    )


def load_datasets() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Load train.csv and validation.csv only.

    test.csv is intentionally not loaded.
    """

    train_path = (
        Path(DATASET_OUTPUT_DIR)
        / "train.csv"
    )

    validation_path = (
        Path(DATASET_OUTPUT_DIR)
        / "validation.csv"
    )

    if not train_path.exists():
        raise FileNotFoundError(
            f"Cannot find dataset: {train_path}"
        )

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Cannot find dataset: {validation_path}"
        )

    train_df = pd.read_csv(train_path)

    validation_df = pd.read_csv(
        validation_path
    )

    train_df = prepare_dataframe(train_df)

    validation_df = prepare_dataframe(
        validation_df
    )

    required_columns = [
        TIME_COLUMN,
        TARGET_COLUMN,
        *FEATURE_COLUMNS,
    ]

    for name, frame in [
        ("train", train_df),
        ("validation", validation_df),
    ]:

        missing_columns = [
            column
            for column in required_columns
            if column not in frame.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{name}.csv is missing columns: "
                f"{missing_columns}"
            )

    return train_df, validation_df


def validate_numeric_data(
    frame: pd.DataFrame,
    name: str,
) -> None:
    """
    Check whether features and target contain
    invalid or non-finite values.
    """

    columns = [
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    numeric = frame[columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    values = numeric.to_numpy(
        dtype=float
    )

    invalid_count = int(
        (~np.isfinite(values)).sum()
    )

    if invalid_count > 0:
        raise ValueError(
            f"{name} contains {invalid_count} "
            "invalid or non-finite numeric values."
        )

    if (
        numeric[TARGET_COLUMN] < 0
    ).any():

        raise ValueError(
            f"{name} contains negative rainfall values."
        )


def get_xy(
    frame: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
]:

    x = frame[FEATURE_COLUMNS].apply(
        pd.to_numeric,
        errors="raise",
    )

    y = pd.to_numeric(
        frame[TARGET_COLUMN],
        errors="raise",
    ).to_numpy(dtype=float)

    return x, y


# ============================================================
# 5. SAMPLE WEIGHTING
# ============================================================

def make_sample_weights(
    y: np.ndarray,
    weights: tuple[float, ...],
) -> np.ndarray:
    """
    Assign sample weights based on rainfall intensity.

    Weights are normalized to mean 1.0.
    """

    conditions = [
        y < 0.1,

        (y >= 0.1) & (y < 2.5),

        (y >= 2.5) & (y < 7.5),

        (y >= 7.5) & (y < 20.0),

        y >= 20.0,
    ]

    sample_weights = np.select(
        conditions,
        list(weights),
        default=1.0,
    ).astype(float)

    mean_weight = sample_weights.mean()

    if mean_weight > 0:
        sample_weights /= mean_weight

    return sample_weights


# ============================================================
# 6. OVERSAMPLING
# ============================================================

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

    if (
        len(indices) == 0
        or multiplier <= 1.0
    ):
        return []

    extra_multiplier = multiplier - 1.0

    whole_copies = int(
        math.floor(extra_multiplier)
    )

    fractional_part = (
        extra_multiplier - whole_copies
    )

    selected_indices = []

    # Add complete copies.
    for _ in range(whole_copies):
        selected_indices.extend(
            indices.tolist()
        )

    # Add fractional copy.
    fractional_count = int(
        round(
            len(indices) * fractional_part
        )
    )

    if fractional_count > 0:

        fractional_indices = rng.choice(
            indices,
            size=min(
                fractional_count,
                len(indices),
            ),
            replace=False,
        )

        selected_indices.extend(
            fractional_indices.tolist()
        )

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

    rng = np.random.default_rng(
        random_state
    )

    moderate_indices = np.flatnonzero(
        (y >= HEAVY_RAIN_THRESHOLD)
        & (y < 20.0)
    )

    very_heavy_indices = np.flatnonzero(
        y >= 20.0
    )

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


# ============================================================
# 7. MODEL FACTORIES
# ============================================================

def make_random_forest() -> RandomForestRegressor:
    """
    Create RandomForestRegressor using project configuration.
    """

    params = dict(
        RANDOM_FOREST_PARAMS
    )

    allowed_params = set(
        RandomForestRegressor().get_params().keys()
    )

    params = {
        key: value
        for key, value in params.items()
        if key in allowed_params
    }

    params.setdefault(
        "random_state",
        RANDOM_STATE,
    )

    return RandomForestRegressor(
        **params
    )


def make_huber_gradient_boosting() -> GradientBoostingRegressor:
    """
    R9 reference model.

    RandomForestRegressor does not support Huber loss,
    so R9 uses GradientBoostingRegressor with Huber loss.
    """

    return GradientBoostingRegressor(
        loss="huber",
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
    )


# ============================================================
# 8. EXPERIMENT TRAINING
# ============================================================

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

    # --------------------------------------------------------
    # R0: RF Baseline
    # --------------------------------------------------------

    if experiment_id == "R0":

        model = make_random_forest()

    # --------------------------------------------------------
    # R6: Original Weighting + Original Oversampling
    # --------------------------------------------------------

    elif experiment_id == "R6":

        sample_weight = make_sample_weights(
            train_y,
            ORIGINAL_SAMPLE_WEIGHTS,
        )

        indices = oversample_indices(
            train_y,
            ORIGINAL_OVERSAMPLE_FACTORS,
        )

        x_fit = train_x.iloc[
            indices
        ]

        y_fit = train_y[
            indices
        ]

        sample_weight = sample_weight[
            indices
        ]

        model = make_random_forest()

        metadata.update(
            {
                "sample_weights": list(
                    ORIGINAL_SAMPLE_WEIGHTS
                ),
                "oversampling": (
                    ORIGINAL_OVERSAMPLE_FACTORS
                ),
            }
        )

    # --------------------------------------------------------
    # R9: Huber Gradient Boosting + Original Weighting
    # --------------------------------------------------------

    elif experiment_id == "R9":

        sample_weight = make_sample_weights(
            train_y,
            ORIGINAL_SAMPLE_WEIGHTS,
        )

        model = make_huber_gradient_boosting()

        metadata.update(
            {
                "model_type": (
                    "GradientBoostingRegressor"
                ),
                "loss": "huber",
                "sample_weights": list(
                    ORIGINAL_SAMPLE_WEIGHTS
                ),
            }
        )

    # --------------------------------------------------------
    # R12: RF + Light Sample Weighting
    # --------------------------------------------------------

    elif experiment_id == "R12":

        sample_weight = make_sample_weights(
            train_y,
            LIGHT_SAMPLE_WEIGHTS,
        )

        model = make_random_forest()

        metadata.update(
            {
                "sample_weights": list(
                    LIGHT_SAMPLE_WEIGHTS
                ),
            }
        )

    # --------------------------------------------------------
    # R13: RF + Light Oversampling
    # --------------------------------------------------------

    elif experiment_id == "R13":

        indices = oversample_indices(
            train_y,
            LIGHT_OVERSAMPLE_FACTORS,
        )

        x_fit = train_x.iloc[
            indices
        ]

        y_fit = train_y[
            indices
        ]

        model = make_random_forest()

        metadata.update(
            {
                "oversampling": (
                    LIGHT_OVERSAMPLE_FACTORS
                ),
            }
        )

    # --------------------------------------------------------
    # R15: Original Weighting + Light Oversampling
    # --------------------------------------------------------

    elif experiment_id == "R15":

        sample_weight = make_sample_weights(
            train_y,
            ORIGINAL_SAMPLE_WEIGHTS,
        )

        indices = oversample_indices(
            train_y,
            LIGHT_OVERSAMPLE_FACTORS,
        )

        x_fit = train_x.iloc[
            indices
        ]

        y_fit = train_y[
            indices
        ]

        sample_weight = sample_weight[
            indices
        ]

        model = make_random_forest()

        metadata.update(
            {
                "sample_weights": list(
                    ORIGINAL_SAMPLE_WEIGHTS
                ),
                "oversampling": (
                    LIGHT_OVERSAMPLE_FACTORS
                ),
            }
        )  

    # --------------------------------------------------------
    # R16: Light Weighting + Original Oversampling
    # --------------------------------------------------------

    elif experiment_id == "R16":

        sample_weight = make_sample_weights(
            train_y,
            LIGHT_SAMPLE_WEIGHTS,
        )

        indices = oversample_indices(
            train_y,
            ORIGINAL_OVERSAMPLE_FACTORS,
        )

        x_fit = train_x.iloc[
            indices
        ]

        y_fit = train_y[
            indices
        ]

        sample_weight = sample_weight[
            indices
        ]

        model = make_random_forest()

        metadata.update(
            {
                "sample_weights": list(
                    LIGHT_SAMPLE_WEIGHTS
                ),
                "oversampling": (
                    ORIGINAL_OVERSAMPLE_FACTORS
                ),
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

    metadata[
        "training_rows_after_sampling"
    ] = int(len(y_fit))

    return model, metadata


# ============================================================
# 9. REGRESSION METRICS
# ============================================================

def regression_metrics(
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

    result = {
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

        "wet_mae_mm": float(
            mean_absolute_error(
                y_true[wet_mask],
                y_pred[wet_mask],
            )
        ) if wet_mask.any() else float("nan"),

        "wet_rmse_mm": float(
            np.sqrt(
                mean_squared_error(
                    y_true[wet_mask],
                    y_pred[wet_mask],
                )
            )
        ) if wet_mask.any() else float("nan"),

        "heavy_mae_mm": float(
            mean_absolute_error(
                y_true[heavy_mask],
                y_pred[heavy_mask],
            )
        ) if heavy_mask.any() else float("nan"),

        "heavy_rmse_mm": float(
            np.sqrt(
                mean_squared_error(
                    y_true[heavy_mask],
                    y_pred[heavy_mask],
                )
            )
        ) if heavy_mask.any() else float("nan"),
    }

    return result


# ============================================================
# 10. HEAVY RAIN DETECTION METRICS
# ============================================================

def detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> dict[str, float]:

    # Actual heavy-rain threshold is fixed at 7.5 mm/h.
    actual_heavy = (
        y_true >= HEAVY_RAIN_THRESHOLD
    )

    # Prediction threshold can be calibrated.
    predicted_heavy = (
        y_pred >= prediction_threshold
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            actual_heavy,
            predicted_heavy,
            average="binary",
            zero_division=0,
        )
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
        "prediction_threshold_mm": float(
            prediction_threshold
        ),

        "heavy_precision": float(
            precision
        ),

        "heavy_recall": float(
            recall
        ),

        "heavy_f1": float(
            f1
        ),

        "heavy_true_positives": (
            true_positives
        ),

        "heavy_false_positives": (
            false_positives
        ),

        "heavy_false_negatives": (
            false_negatives
        ),
    }


# ============================================================
# 11. THRESHOLD CALIBRATION
# ============================================================

def calibrate_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[
    float,
    pd.DataFrame,
]:
    """
    Find the best prediction threshold using 2023 data.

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

    calibration_table = pd.DataFrame(
        rows
    )

    calibration_table = (
        calibration_table
        .sort_values(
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
        )
        .reset_index(drop=True)
    )

    best_threshold = float(
        calibration_table.iloc[0][
            "prediction_threshold_mm"
        ]
    )

    return (
        best_threshold,
        calibration_table,
    )


# ============================================================
# 12. EVALUATION
# ============================================================

def evaluate_predictions(
    experiment_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> dict[str, Any]:

    y_pred = np.maximum(
        y_pred,
        0.0,
    )

    return {
        "experiment": experiment_id,

        "evaluation_period": str(
            EVALUATION_YEAR
        ),

        **regression_metrics(
            y_true,
            y_pred,
        ),

        **detection_metrics(
            y_true,
            y_pred,
            prediction_threshold,
        ),
    }


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    model: Any,
    experiment_id: str,
) -> None:

    if not hasattr(
        model,
        "feature_importances_",
    ):
        return

    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,

            "importance": (
                model.feature_importances_
            ),
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    output_path = (
        OUTPUT_DIR
        / f"{experiment_id.lower()}_feature_importance.csv"
    )

    importance_df.to_csv(
        output_path,
        index=False,
    )


# ============================================================
# 14. SAVE PREDICTIONS
# ============================================================

def save_predictions(
    experiment_id: str,
    evaluation_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prediction_threshold: float,
) -> None:

    prediction_df = evaluation_df[
        [TIME_COLUMN]
    ].copy()

    prediction_df["y_true_mm"] = y_true

    prediction_df["y_pred_mm"] = np.maximum(
        y_pred,
        0.0,
    )

    prediction_df["actual_heavy"] = (
        y_true >= HEAVY_RAIN_THRESHOLD
    )

    prediction_df["predicted_heavy"] = (
        y_pred >= prediction_threshold
    )

    prediction_df[
        "prediction_threshold_mm"
    ] = prediction_threshold

    output_path = (
        OUTPUT_DIR
        / f"{experiment_id.lower()}_predictions_2024.csv"
    )

    prediction_df.to_csv(
        output_path,
        index=False,
    )


# ============================================================
# 15. MAIN
# ============================================================

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    train_df, validation_df = (
        load_datasets()
    )

    validate_numeric_data(
        train_df,
        "train.csv",
    )

    validate_numeric_data(
        validation_df,
        "validation.csv",
    )

    # --------------------------------------------------------
    # Split validation by Vietnam local calendar year.
    # --------------------------------------------------------

    calibration_df = validation_df[
        validation_df[TIME_COLUMN].dt.year
        == CALIBRATION_YEAR
    ].copy()

    evaluation_df = validation_df[
        validation_df[TIME_COLUMN].dt.year
        == EVALUATION_YEAR
    ].copy()

    if calibration_df.empty:
        raise ValueError(
            f"No data found for {CALIBRATION_YEAR}."
        )

    if evaluation_df.empty:
        raise ValueError(
            f"No data found for {EVALUATION_YEAR}."
        )

    # --------------------------------------------------------
    # Prepare X and y
    # --------------------------------------------------------

    train_x, train_y = get_xy(
        train_df
    )

    calibration_x, calibration_y = (
        get_xy(calibration_df)
    )

    evaluation_x, evaluation_y = (
        get_xy(evaluation_df)
    )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("RANDOM FOREST EXPERIMENTS")
    print("=" * 80)

    print(
        f"Train rows:       {len(train_df):,}"
    )

    print(
        f"Calibration rows: {len(calibration_df):,}"
    )

    print(
        f"Evaluation rows:  {len(evaluation_df):,}"
    )

    print(
        f"Train period:     "
        f"{train_df[TIME_COLUMN].min()} -> "
        f"{train_df[TIME_COLUMN].max()}"
    )

    print(
        f"Calibration:      "
        f"{calibration_df[TIME_COLUMN].min()} -> "
        f"{calibration_df[TIME_COLUMN].max()}"
    )

    print(
        f"Evaluation:       "
        f"{evaluation_df[TIME_COLUMN].min()} -> "
        f"{evaluation_df[TIME_COLUMN].max()}"
    )

    print(
        "Train heavy rows: "
        f"{int((train_y >= HEAVY_RAIN_THRESHOLD).sum()):,}"
    )

    print(
        "2023 heavy rows:  "
        f"{int((calibration_y >= HEAVY_RAIN_THRESHOLD).sum()):,}"
    )

    print(
        "2024 heavy rows:  "
        f"{int((evaluation_y >= HEAVY_RAIN_THRESHOLD).sum()):,}"
    )

    print(
        "test.csv: NOT LOADED / NOT USED"
    )

    print("=" * 80)

    # --------------------------------------------------------
    # Experiments
    # --------------------------------------------------------

    experiment_ids = [
        "R0",
        "R6",
        "R9",
        "R12",
        "R13",
        "R15",
        "R16",
    ]

    calibrated_experiments = {
        "R12",
        "R13",
        "R15",
        "R16",
    }

    results = []

    # --------------------------------------------------------
    # Train and evaluate each experiment
    # --------------------------------------------------------

    for experiment_id in experiment_ids:

        print(
            f"\n[{experiment_id}] Training model..."
        )

        model, metadata = fit_experiment(
            experiment_id,
            train_x,
            train_y,
        )

        # Predict 2023 calibration data.
        calibration_predictions = np.maximum(
            model.predict(calibration_x),
            0.0,
        )

        # Predict 2024 evaluation data.
        evaluation_predictions = np.maximum(
            model.predict(evaluation_x),
            0.0,
        )

        # ----------------------------------------------------
        # Threshold selection
        # ----------------------------------------------------

        if experiment_id in calibrated_experiments:

            selected_threshold, calibration_table = (
                calibrate_threshold(
                    calibration_y,
                    calibration_predictions,
                )
            )

            calibration_table.to_csv(
                OUTPUT_DIR
                / (
                    f"{experiment_id.lower()}_"
                    "threshold_calibration_2023.csv"
                ),
                index=False,
            )

            threshold_source = (
                f"calibrated_on_{CALIBRATION_YEAR}"
            )

        else:

            # Control models retain original threshold.
            selected_threshold = (
                HEAVY_RAIN_THRESHOLD
            )

            threshold_source = (
                "fixed_7.5_mm"
            )

        # ----------------------------------------------------
        # Evaluate on 2024 only
        # ----------------------------------------------------

        result = evaluate_predictions(
            experiment_id,
            evaluation_y,
            evaluation_predictions,
            selected_threshold,
        )

        result["threshold_source"] = (
            threshold_source
        )

        result["calibration_threshold_mm"] = (
            selected_threshold
        )

        result["training_rows_after_sampling"] = (
            metadata[
                "training_rows_after_sampling"
            ]
        )

        results.append(result)

        # ----------------------------------------------------
        # Save model
        # ----------------------------------------------------

        model_path = (
            OUTPUT_DIR
            / f"{experiment_id.lower()}_model.joblib"
        )

        joblib.dump(
            model,
            model_path,
        )

        # ----------------------------------------------------
        # Save feature importance
        # ----------------------------------------------------

        save_feature_importance(
            model,
            experiment_id,
        )

        # ----------------------------------------------------
        # Save 2024 predictions
        # ----------------------------------------------------

        save_predictions(
            experiment_id,
            evaluation_df,
            evaluation_y,
            evaluation_predictions,
            selected_threshold,
        )

        # ----------------------------------------------------
        # Save experiment configuration
        # ----------------------------------------------------

        config = {
            **metadata,

            "prediction_threshold_mm": (
                selected_threshold
            ),

            "threshold_source": (
                threshold_source
            ),

            "calibration_year": (
                CALIBRATION_YEAR
                if experiment_id in calibrated_experiments
                else None
            ),

            "evaluation_year": (
                EVALUATION_YEAR
            ),

            "actual_heavy_rain_threshold_mm": (
                HEAVY_RAIN_THRESHOLD
            ),

            "uses_test_csv": False,
        }

        config_path = (
            OUTPUT_DIR
            / f"{experiment_id.lower()}_config.json"
        )

        with config_path.open(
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

        # ----------------------------------------------------
        # Print experiment result
        # ----------------------------------------------------

        print(
            f"{experiment_id} | "
            f"MAE={result['mae_mm']:.4f} | "
            f"RMSE={result['rmse_mm']:.4f} | "
            f"R2={result['r2']:.4f} | "
            f"Threshold={selected_threshold:.2f} mm | "
            f"Heavy F1={result['heavy_f1']:.4f} | "
            f"Precision={result['heavy_precision']:.4f} | "
            f"Recall={result['heavy_recall']:.4f}"
        )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    comparison_df = pd.DataFrame(
        results
    )

    comparison_df = (
        comparison_df
        .sort_values(
            [
                "heavy_f1",
                "mae_mm",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )

    comparison_path = (
        OUTPUT_DIR
        / "comparison_2024.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    # --------------------------------------------------------
    # Display comparison
    # --------------------------------------------------------

    display_columns = [
        "experiment",
        "mae_mm",
        "rmse_mm",
        "r2",
        "prediction_threshold_mm",
        "heavy_precision",
        "heavy_recall",
        "heavy_f1",
        "heavy_false_positives",
        "heavy_false_negatives",
    ]

    print("\n" + "=" * 100)
    print("FINAL COMPARISON - 2024 EVALUATION")
    print("=" * 100)

    print(
        comparison_df[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 80)

    print(
        f"Results saved to:\n{OUTPUT_DIR.resolve()}"
    )

    print(
        "\nImportant:"
        "\n- R0, R6, R9 are control experiments."
        "\n- R12-R13, R15-R16 calibrate prediction thresholds on 2023."
        "\n- All reported evaluation metrics use 2024."
        "\n- test.csv has not been loaded or used."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
