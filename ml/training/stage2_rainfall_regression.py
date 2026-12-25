
"""
Stage 2 - Conditional Rainfall Regression

Selected Stage 2 model:
    LGBM_GAMMA_WEIGHTED_LOG1P

Training:
    - Conditional regression: target_rain > 0.1 mm/h
    - Objective: Gamma
    - Target: log1p(target_rain)
    - Sample weights: strong intensity-aware profile
    - Early stopping: 2023 calibration data
    - Evaluation: 2024

Temporal protocol:
    Train       : 2017-2022
    Calibration : 2023
    Evaluation  : 2024

IMPORTANT:
    - Only train.csv and validation.csv are loaded.
    - test.csv is never loaded.
    - Stage 2 trains only on target_rain > 0.1.
    - Stage 1 is loaded and kept frozen.
    - Sample weights are applied during training.
    - Model predictions are inverse-transformed using expm1.
    - No model selection using 2025-2026 data.

Run:
    python -m ml.training.stage2_rainfall_regression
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
    median_absolute_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    brier_score_loss,
)

from ml.config import (
    TARGET_COLUMN,
    TIME_COLUMN,
    RAINFALL_OUTPUT_DIR,
)

from ml.training import selected_models as sm


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

WET_THRESHOLD = 0.1

TRAIN_END_YEAR = 2022
CALIBRATION_YEAR = 2023
EVALUATION_YEAR = 2024

FEATURE_SET_NAME = "R18"
FEATURE_COLUMNS = list(sm.R18_FEATURES)

OUTPUT_DIR = (
    Path(RAINFALL_OUTPUT_DIR)
    / "stage2_rainfall_regression"
)

STAGE1_DIR = (
    Path(RAINFALL_OUTPUT_DIR)
    / "stage1_wet_classification"
)

STAGE1_MODEL_PATH = STAGE1_DIR / "wet_lgbm.joblib"
STAGE1_CONFIG_PATH = STAGE1_DIR / "stage1_config.json"

STAGE1_THRESHOLD_OVERRIDE = None

MODEL_NAME = "LGBM_GAMMA_WEIGHTED_LOG1P"

MODEL_PATH = (
    OUTPUT_DIR
    / f"{MODEL_NAME.lower()}_model.joblib"
)

# ============================================================
# 2. LIGHTGBM PARAMETERS
# ============================================================

LGBM_COMMON_PARAMS = {
    "n_estimators": 1200,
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

LGBM_EXPERIMENT = {
    "objective": "gamma",
    "weighted": True,
    "target_transform": "log1p",
    "weight_profile": "strong",
}

WEIGHT_PROFILES = {
    "strong": {
        "light": 1.0,
        "moderate": 2.0,
        "heavy": 4.0,
        "very_heavy": 8.0,
    },
}


# ============================================================
# 3. DATA LOADING AND FEATURE ENGINEERING
# ============================================================

def load_and_prepare_data():

    print("\nLoading train.csv and validation.csv...")

    # Only train.csv and validation.csv.
    train_df, validation_df = sm.load_datasets()

    print(f"Original train rows      : {len(train_df):,}")
    print(f"Original validation rows : {len(validation_df):,}")

    print("\nBuilding R18 engineered features...")

    train_engineered = sm.add_features(
        train_df,
        "stage2_train",
    )

    validation_engineered = sm.add_features(
        validation_df,
        "stage2_validation",
    )

    sm.validate_features(
        train_engineered,
        FEATURE_COLUMNS,
        "Stage 2 train",
    )

    sm.validate_features(
        validation_engineered,
        FEATURE_COLUMNS,
        "Stage 2 validation",
    )

    # Train: 2017-2022
    train_engineered = train_engineered.loc[
        train_engineered[TIME_COLUMN].dt.year <= TRAIN_END_YEAR
    ].copy()

    # Calibration: 2023
    calibration_df = validation_engineered.loc[
        validation_engineered[TIME_COLUMN].dt.year
        == CALIBRATION_YEAR
    ].copy()

    # Evaluation: 2024
    evaluation_df = validation_engineered.loc[
        validation_engineered[TIME_COLUMN].dt.year
        == EVALUATION_YEAR
    ].copy()

    if train_engineered.empty:
        raise ValueError("Training data is empty.")

    if calibration_df.empty:
        raise ValueError("2023 calibration data is empty.")

    if evaluation_df.empty:
        raise ValueError("2024 evaluation data is empty.")

    return (
        train_engineered,
        calibration_df,
        evaluation_df,
    )


# ============================================================
# 4. STAGE 1 ARTIFACT LOADING
# ============================================================

def find_threshold_in_dict(data: Any) -> float | None:

    if not isinstance(data, dict):
        return None

    threshold_keys = {
        "probability_threshold",
        "wet_probability_threshold",
        "classification_threshold",
        "selected_threshold",
        "best_threshold",
        "selected_probability_threshold",
    }

    for key, value in data.items():

        if key in threshold_keys:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass

    for value in data.values():

        result = find_threshold_in_dict(value)

        if result is not None:
            return result

    return None


def extract_classifier(artifact: Any):

    if hasattr(artifact, "predict_proba"):
        return artifact

    if isinstance(artifact, dict):

        possible_keys = [
            "classifier",
            "model",
            "wet_classifier",
            "wet_model",
        ]

        for key in possible_keys:

            if key in artifact:
                result = extract_classifier(artifact[key])

                if result is not None:
                    return result

    return None


def load_stage1_artifacts():

    classifier = None
    probability_threshold = STAGE1_THRESHOLD_OVERRIDE

    if not STAGE1_MODEL_PATH.exists():
        warnings.warn(
            f"Stage 1 model not found: {STAGE1_MODEL_PATH}"
        )
    else:

        artifact = joblib.load(STAGE1_MODEL_PATH)

        classifier = extract_classifier(artifact)

        if classifier is None:
            warnings.warn(
                "Stage 1 artifact does not contain "
                "a compatible predict_proba model."
            )
        else:
            print(f"\nLoaded frozen Stage 1 model: {STAGE1_MODEL_PATH}")

            if probability_threshold is None:
                probability_threshold = find_threshold_in_dict(
                    artifact
                )

    if (
        probability_threshold is None
        and STAGE1_CONFIG_PATH.exists()
    ):

        with STAGE1_CONFIG_PATH.open(
            "r",
            encoding="utf-8",
        ) as file:
            config = json.load(file)

        probability_threshold = find_threshold_in_dict(config)

    if probability_threshold is not None:

        probability_threshold = float(probability_threshold)

        print(
            "Stage 1 probability threshold: "
            f"{probability_threshold:.4f}"
        )

    else:
        print(
            "Stage 1 threshold unavailable. "
            "Integrated evaluation will be skipped."
        )

    return classifier, probability_threshold


# ============================================================
# 5. BUILD STAGE 2 DATA
# ============================================================


def build_stage2_data(
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
):

    train_y_all = train_df[TARGET_COLUMN].to_numpy(dtype=float)

    calibration_y_all = calibration_df[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    evaluation_y_all = evaluation_df[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    train_mask = train_y_all > WET_THRESHOLD
    calibration_mask = calibration_y_all > WET_THRESHOLD
    evaluation_mask = evaluation_y_all > WET_THRESHOLD

    train_x = train_df[FEATURE_COLUMNS].copy()
    calibration_x = calibration_df[FEATURE_COLUMNS].copy()
    evaluation_x = evaluation_df[FEATURE_COLUMNS].copy()

    # Conditional training samples: wet only
    train_wet_x = train_x.loc[train_mask].copy()
    train_wet_y = train_y_all[train_mask]

    # Conditional calibration samples: wet only
    calibration_wet_x = calibration_x.loc[
        calibration_mask
    ].copy()

    calibration_wet_y = calibration_y_all[
        calibration_mask
    ]

    # Conditional evaluation samples: wet only
    evaluation_wet_x = evaluation_x.loc[
        evaluation_mask
    ].copy()

    evaluation_wet_y = evaluation_y_all[
        evaluation_mask
    ]

    if len(train_wet_x) == 0:
        raise ValueError("No wet training samples.")

    if len(calibration_wet_x) == 0:
        raise ValueError("No wet calibration samples.")

    if len(evaluation_wet_x) == 0:
        raise ValueError("No wet evaluation samples.")

    return {
        "train_x": train_wet_x,
        "train_y": train_wet_y,

        "calibration_x": calibration_wet_x,
        "calibration_y": calibration_wet_y,

        # All 2024 rows, required for integrated evaluation.
        "evaluation_x": evaluation_x,
        "evaluation_y": evaluation_y_all,

        # Wet-only 2024 rows, required for conditional evaluation.
        "evaluation_wet_x": evaluation_wet_x,
        "evaluation_wet_y": evaluation_wet_y,
        "evaluation_wet_mask": evaluation_mask,
    }


# ============================================================
# 6. SAMPLE WEIGHTS
# ============================================================

def make_rainfall_sample_weights(
    y: np.ndarray,
    profile_name: str,
) -> np.ndarray:

    y = np.asarray(y, dtype=float)

    if profile_name not in WEIGHT_PROFILES:
        raise ValueError(
            f"Unknown weight profile: {profile_name}"
        )

    config = WEIGHT_PROFILES[profile_name]

    weights = np.select(
        [
            (y > WET_THRESHOLD) & (y < 2.5),
            (y >= 2.5) & (y < 7.5),
            (y >= 7.5) & (y < 20.0),
            y >= 20.0,
        ],
        [
            config["light"],
            config["moderate"],
            config["heavy"],
            config["very_heavy"],
        ],
        default=1.0,
    ).astype(float)

    # Normalize mean weight to 1.
    mean_weight = float(weights.mean())

    if mean_weight > 0:
        weights /= mean_weight

    return weights


# ============================================================
# 7. TARGET TRANSFORMATION AND EVALUATION METRIC
# ============================================================

def inverse_log1p_predictions(
    predictions: np.ndarray,
) -> np.ndarray:

    predictions = np.asarray(predictions, dtype=float)

    with np.errstate(over="raise", invalid="raise"):
        try:
            result = np.expm1(predictions)
        except FloatingPointError as exc:
            raise ValueError(
                "Inverse log1p generated overflow. "
                "Inspect the model predictions before evaluation."
            ) from exc

    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Non-finite rainfall predictions after inverse log1p."
        )

    return np.maximum(result, 0.0)


def original_scale_l1(y_true, y_pred):

    # LightGBM supplies y_true and y_pred on the transformed
    # target scale because training uses log1p(target_rain).

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    y_true_mm = inverse_log1p_predictions(y_true)
    y_pred_mm = inverse_log1p_predictions(y_pred)

    mae = mean_absolute_error(
        y_true_mm,
        y_pred_mm,
    )

    return (
        "mae_mm_h",
        float(mae),
        False,
    )


# ============================================================
# 8. LIGHTGBM TRAINING
# ============================================================

def train_lightgbm(data: dict):

    try:
        from lightgbm import LGBMRegressor, early_stopping
    except ImportError as exc:
        raise ImportError(
            "LightGBM is not installed. "
            "Run: pip install lightgbm"
        ) from exc

    params = {
        **LGBM_COMMON_PARAMS,
        "objective": LGBM_EXPERIMENT["objective"],
    }

    model = LGBMRegressor(**params)

    # Original rainfall target in mm/h.
    train_y = np.asarray(data["train_y"], dtype=float)
    calibration_y = np.asarray(data["calibration_y"], dtype=float)

    # --------------------------------------------------------
    # Correct target transformation
    # --------------------------------------------------------

    fit_train_y = np.log1p(train_y)
    fit_calibration_y = np.log1p(calibration_y)

    if np.any(fit_train_y <= 0):
        raise ValueError(
            "Gamma objective requires strictly positive transformed "
            "training targets. Check wet filtering."
        )

    if np.any(fit_calibration_y <= 0):
        raise ValueError(
            "Gamma objective requires strictly positive transformed "
            "calibration targets. Check wet filtering."
        )

    # --------------------------------------------------------
    # Sample weights calculated from ORIGINAL rainfall values
    # --------------------------------------------------------

    train_weights = make_rainfall_sample_weights(
        train_y,
        LGBM_EXPERIMENT["weight_profile"],
    )

    print("\nSample weight configuration:")
    print(f"Profile: {LGBM_EXPERIMENT['weight_profile']}")

    for label, lower, upper, weight in [
        ("Light", WET_THRESHOLD, 2.5, 1.0),
        ("Moderate", 2.5, 7.5, 2.0),
        ("Heavy", 7.5, 20.0, 4.0),
        ("Very heavy", 20.0, np.inf, 8.0),
    ]:

        if np.isinf(upper):
            mask = train_y >= lower
        else:
            mask = (train_y >= lower) & (train_y < upper)

        print(
            f"{label:12s}: "
            f"n={int(mask.sum()):,}, "
            f"base_weight={weight:.1f}"
        )

    print(f"Normalized mean sample weight: {train_weights.mean():.6f}")

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print(f"TRAINING {MODEL_NAME}")
    print(f"Objective       : {LGBM_EXPERIMENT['objective']}")
    print(f"Weighted        : {LGBM_EXPERIMENT['weighted']}")
    print(f"Weight profile  : {LGBM_EXPERIMENT['weight_profile']}")
    print(f"Target transform: log1p")
    print("=" * 100)

    model.fit(
        data["train_x"],
        fit_train_y,
        eval_X=data["calibration_x"],
        eval_y=fit_calibration_y,
        eval_metric=original_scale_l1,
        sample_weight=train_weights,
        callbacks=[
            early_stopping(
                stopping_rounds=100,
                first_metric_only=True,
                verbose=False,
            )
        ],
    )

    best_iteration = getattr(
        model,
        "best_iteration_",
        None,
    )

    if not best_iteration:
        best_iteration = model.n_estimators

    print(f"\nBest iteration: {best_iteration}")

    return model, int(best_iteration)


# ============================================================
# 9. PREDICTION
# ============================================================

def predict_amount(
    model: Any,
    x: pd.DataFrame,
) -> np.ndarray:

    # Model predicts log1p(rainfall).
    raw_predictions = np.asarray(
        model.predict(x),
        dtype=float,
    )

    if not np.all(np.isfinite(raw_predictions)):
        raise ValueError(
            "Model returned non-finite predictions."
        )

    # Convert log1p(mm/h) back to mm/h.
    predictions = inverse_log1p_predictions(
        raw_predictions
    )

    return predictions


# ============================================================
# 10. REGRESSION METRICS
# ============================================================

def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "r2": float(
            r2_score(y_true, y_pred)
        ),

        "median_ae": float(
            median_absolute_error(y_true, y_pred)
        ),

        "bias": float(
            np.mean(y_pred - y_true)
        ),
    }


# ============================================================
# 11. WET CLASSIFICATION METRICS
# ============================================================

def calculate_wet_metrics(
    y_true: np.ndarray,
    predicted_wet: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict:

    actual_wet = (
        np.asarray(y_true) > WET_THRESHOLD
    ).astype(int)

    predicted_wet = np.asarray(
        predicted_wet,
        dtype=int,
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

    csi = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) > 0
        else 0.0
    )

    result = {
        "wet_precision": float(
            precision_score(
                actual_wet,
                predicted_wet,
                zero_division=0,
            )
        ),

        "wet_recall": float(
            recall_score(
                actual_wet,
                predicted_wet,
                zero_division=0,
            )
        ),

        "wet_f1": float(
            f1_score(
                actual_wet,
                predicted_wet,
                zero_division=0,
            )
        ),

        "wet_csi": float(csi),

        "wet_tp": tp,
        "wet_fp": fp,
        "wet_fn": fn,
    }

    if probabilities is not None:

        result["wet_pr_auc"] = float(
            average_precision_score(
                actual_wet,
                probabilities,
            )
        )

        result["wet_brier"] = float(
            brier_score_loss(
                actual_wet,
                probabilities,
            )
        )

    return result


# ============================================================
# 12. STAGE 1 + STAGE 2 INTEGRATION
# ============================================================

def evaluate_integrated_system(
    stage1_model: Any,
    stage1_threshold: float,
    evaluation_x: pd.DataFrame,
    evaluation_y: np.ndarray,
    amount_predictions: np.ndarray,
):

    probabilities = stage1_model.predict_proba(
        evaluation_x
    )[:, 1]

    predicted_wet = (
        probabilities >= stage1_threshold
    ).astype(int)

    integrated_predictions = np.where(
        predicted_wet == 1,
        amount_predictions,
        0.0,
    )

    regression_metrics = calculate_regression_metrics(
        evaluation_y,
        integrated_predictions,
    )

    wet_metrics = calculate_wet_metrics(
        evaluation_y,
        predicted_wet,
        probabilities,
    )

    return (
        integrated_predictions,
        {
            **regression_metrics,
            **wet_metrics,
        },
    )


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(model: Any):

    if not hasattr(model, "feature_importances_"):
        return

    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": model.feature_importances_,
        }
    )

    importance = importance.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    importance.to_csv(
        OUTPUT_DIR / f"{MODEL_NAME.lower()}_feature_importance.csv",
        index=False,
    )


# ============================================================
# 14. EVALUATE MODEL
# ============================================================

def evaluate_experiment(
    model: Any,
    best_iteration: int,
    data: dict,
    evaluation_df: pd.DataFrame,
    stage1_model: Any | None,
    stage1_threshold: float | None,
):

    amount_predictions = predict_amount(
        model,
        data["evaluation_x"],
    )

    wet_predictions = amount_predictions[
        data["evaluation_wet_mask"]
    ]

    conditional_metrics = calculate_regression_metrics(
        data["evaluation_wet_y"],
        wet_predictions,
    )

    result = {
        "model": MODEL_NAME,
        "feature_set": FEATURE_SET_NAME,
        "feature_count": len(FEATURE_COLUMNS),
        "objective": LGBM_EXPERIMENT["objective"],
        "weighted": LGBM_EXPERIMENT["weighted"],
        "weight_profile": LGBM_EXPERIMENT["weight_profile"],
        "target_transform": "log1p",
        "best_iteration": best_iteration,

        "train_wet_rows": len(data["train_y"]),
        "calibration_wet_rows": len(data["calibration_y"]),
        "evaluation_wet_rows": len(data["evaluation_wet_y"]),

        "conditional_mae_mm_h": conditional_metrics["mae"],
        "conditional_rmse_mm_h": conditional_metrics["rmse"],
        "conditional_r2": conditional_metrics["r2"],
        "conditional_median_ae_mm_h": conditional_metrics["median_ae"],
        "conditional_bias_mm_h": conditional_metrics["bias"],
    }

    integrated_predictions = None

    if stage1_model is not None and stage1_threshold is not None:

        integrated_predictions, integrated_metrics = (
            evaluate_integrated_system(
                stage1_model=stage1_model,
                stage1_threshold=stage1_threshold,
                evaluation_x=data["evaluation_x"],
                evaluation_y=data["evaluation_y"],
                amount_predictions=amount_predictions,
            )
        )

        for key, value in integrated_metrics.items():
            result[f"integrated_{key}"] = value

    prediction_df = pd.DataFrame(
        {
            TIME_COLUMN: evaluation_df[TIME_COLUMN].to_numpy(),
            "actual_rain": data["evaluation_y"],
            "actual_wet": (
                data["evaluation_y"] > WET_THRESHOLD
            ).astype(int),

            f"{MODEL_NAME}_amount_prediction": amount_predictions,

            f"{MODEL_NAME}_amount_error": (
                amount_predictions - data["evaluation_y"]
            ),
        }
    )

    if integrated_predictions is not None:

        prediction_df[
            f"{MODEL_NAME}_integrated_prediction"
        ] = integrated_predictions

    prediction_path = (
        OUTPUT_DIR
        / f"{MODEL_NAME.lower()}_predictions_2024.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False,
    )

    print(f"\nSaved predictions: {prediction_path}")

    return result, prediction_df


# ============================================================
# 15. REMOVE UNUSED MODEL ARTIFACTS
# ============================================================

def remove_unused_model_artifacts():

    removed_experiments = [
        "lgbm_gamma_base",
        "lgbm_gamma_log1p",
    ]

    artifact_suffixes = [
        "_model.joblib",
        "_predictions_2024.csv",
        "_feature_importance.csv",
    ]

    removed = []

    for experiment in removed_experiments:

        for suffix in artifact_suffixes:

            path = OUTPUT_DIR / f"{experiment}{suffix}"

            if path.exists():
                path.unlink()
                removed.append(path.name)

    if removed:

        print("\nRemoved artifacts for unused Stage 2 models:")

        for filename in removed:
            print(f"  - {filename}")

    else:
        print("\nNo artifacts from unused Stage 2 models found.")


# ============================================================
# 16. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 110)
    print("STAGE 2 - CONDITIONAL RAINFALL REGRESSION")
    print("=" * 110)

    print(f"Model         : {MODEL_NAME}")
    print(f"Wet threshold : target_rain > {WET_THRESHOLD} mm/h")
    print(f"Feature set   : {FEATURE_SET_NAME} ({len(FEATURE_COLUMNS)} features)")
    print("Train         : 2017-2022")
    print("Calibration   : 2023")
    print("Evaluation    : 2024")
    print("Target        : log1p(target_rain)")
    print("Objective     : Gamma")
    print("Sample weight : strong")
    print("Test.csv      : NOT LOADED")

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    train_df, calibration_df, evaluation_df = (
        load_and_prepare_data()
    )

    data = build_stage2_data(
        train_df,
        calibration_df,
        evaluation_df,
    )

    print("\n" + "=" * 100)
    print("STAGE 2 DATA SUMMARY")
    print("=" * 100)

    print(f"Train wet rows       : {len(data['train_y']):,}")
    print(f"Calibration wet rows : {len(data['calibration_y']):,}")
    print(f"Evaluation wet rows  : {len(data['evaluation_wet_y']):,}")

    print(f"Train wet mean       : {data['train_y'].mean():.4f} mm/h")
    print(f"Train wet median     : {np.median(data['train_y']):.4f} mm/h")
    print(f"Train wet maximum    : {data['train_y'].max():.4f} mm/h")

    # --------------------------------------------------------
    # Frozen Stage 1
    # --------------------------------------------------------

    stage1_model, stage1_threshold = load_stage1_artifacts()

    # --------------------------------------------------------
    # Train Stage 2
    # --------------------------------------------------------

    model, best_iteration = train_lightgbm(data)

    # --------------------------------------------------------
    # Evaluate 2024
    # --------------------------------------------------------

    result, prediction_df = evaluate_experiment(
        model=model,
        best_iteration=best_iteration,
        data=data,
        evaluation_df=evaluation_df,
        stage1_model=stage1_model,
        stage1_threshold=stage1_threshold,
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    joblib.dump(
        model,
        MODEL_PATH,
    )

    print(f"\nSaved model: {MODEL_PATH}")

    save_feature_importance(model)

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    comparison = pd.DataFrame([result])

    ranking_column = (
        "integrated_mae"
        if "integrated_mae" in comparison.columns
        else "conditional_mae_mm_h"
    )

    comparison.insert(
        0,
        "rank_by_" + ranking_column,
        [1],
    )

    comparison.to_csv(
        OUTPUT_DIR / "stage2_imbalance_comparison_2024.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save all predictions
    # --------------------------------------------------------

    combined_predictions = evaluation_df[
        [TIME_COLUMN, TARGET_COLUMN]
    ].copy()

    for column in prediction_df.columns:

        if column in (TIME_COLUMN, "actual_rain"):
            continue

        if column not in combined_predictions.columns:
            combined_predictions[column] = (
                prediction_df[column].to_numpy()
            )

    combined_predictions.to_csv(
        OUTPUT_DIR / "stage2_imbalance_all_predictions_2024.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    config = {
        "stage": 2,
        "method": "conditional_rainfall_regression",
        "primary_model": MODEL_NAME,

        "wet_threshold_mm_h": WET_THRESHOLD,

        "target_column": TARGET_COLUMN,
        "time_column": TIME_COLUMN,

        "feature_set": FEATURE_SET_NAME,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,

        "train_period": "2017-2022",
        "calibration_year": CALIBRATION_YEAR,
        "evaluation_year": EVALUATION_YEAR,

        "calibration_method": (
            "early_stopping_on_2023_original_scale_mae"
        ),

        "objective": "gamma",
        "target_transform": "log1p",
        "prediction_inverse_transform": "expm1",

        "weighted": True,
        "weight_profile": "strong",
        "weight_profiles": WEIGHT_PROFILES,

        "stage1_probability_threshold": stage1_threshold,
        "stage1_model_loaded": stage1_model is not None,

        "uses_test_csv": False,

        "best_iteration": best_iteration,
        "model_path": str(MODEL_PATH),
        "results": [result],
    }

    config_path = OUTPUT_DIR / "stage2_imbalance_config.json"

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

    # --------------------------------------------------------
    # Display final results
    # --------------------------------------------------------

    print("\n" + "=" * 155)
    print("STAGE 2 - PRIMARY MODEL EVALUATION (2024)")
    print("=" * 155)

    with pd.option_context(
        "display.max_columns", None,
        "display.width", 320,
        "display.max_colwidth", 35,
    ):
        print(
            comparison.to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

    # --------------------------------------------------------
    # Prediction distribution sanity check
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("2024 PREDICTION DISTRIBUTION SANITY CHECK")
    print("=" * 100)

    print(
        pd.Series(
            prediction_df[
                f"{MODEL_NAME}_amount_prediction"
            ]
        ).describe(
            percentiles=[0.5, 0.9, 0.95, 0.99, 0.999]
        )
    )

    print("\n" + "=" * 110)
    print("STAGE 2 TRAINING COMPLETED")
    print("=" * 110)

    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print(f"Model artifact  : {MODEL_PATH}")
    print(f"Config          : {config_path}")

    print(
        "Stage 1 integration: "
        + (
            "AVAILABLE"
            if stage1_model is not None and stage1_threshold is not None
            else "NOT AVAILABLE"
        )
    )

    print("test.csv: NOT LOADED")


if __name__ == "__main__":
    main()
