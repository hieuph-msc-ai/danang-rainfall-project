
"""
Stage 2 - Conditional Rainfall Regression

Two retained candidate models:
    1. LGBM_GAMMA
    2. LGBM_HUBER

Wet definition:
    target_rain > 0.1 mm/h

Feature set:
    R18 - 52 features from selected_models.py

Temporal protocol:
    Train       : 2017-2022
    Calibration : 2023 (early stopping)
    Evaluation  : 2024

IMPORTANT:
    - Only train.csv and validation.csv are loaded.
    - test.csv is never loaded.
    - Stage 2 trains only on target_rain > 0.1.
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

# Stage 1 artifacts.
STAGE1_DIR = (
    Path(RAINFALL_OUTPUT_DIR)
    / "stage1_wet_classification"
)

STAGE1_MODEL_PATH = (
    STAGE1_DIR / "wet_lgbm.joblib"
)

STAGE1_CONFIG_PATH = (
    STAGE1_DIR / "stage1_config.json"
)

# If automatic threshold loading fails, set the saved
# Stage 1 probability threshold here.
# Example: 0.41
STAGE1_THRESHOLD_OVERRIDE = None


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

LGBM_EXPERIMENTS = {
    "LGBM_GAMMA": {
        "objective": "gamma",
    },

    "LGBM_HUBER": {
        "objective": "huber",
        "alpha": 0.9,
    },
}


# ============================================================
# 3. DATA LOADING AND FEATURE ENGINEERING
# ============================================================

def load_and_prepare_data():

    print("\nLoading train.csv and validation.csv...")

    # selected_models.load_datasets() loads only:
    # train.csv and validation.csv.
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

    # --------------------------------------------------------
    # Train: 2017-2022
    # --------------------------------------------------------

    train_engineered = train_engineered.loc[
        train_engineered[TIME_COLUMN].dt.year
        <= TRAIN_END_YEAR
    ].copy()

    # --------------------------------------------------------
    # Calibration: 2023
    # --------------------------------------------------------

    calibration_df = validation_engineered.loc[
        validation_engineered[TIME_COLUMN].dt.year
        == CALIBRATION_YEAR
    ].copy()

    # --------------------------------------------------------
    # Evaluation: 2024
    # --------------------------------------------------------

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
# 5. STAGE 1 ARTIFACT LOADING
# ============================================================

def find_threshold_in_dict(
    data: Any,
) -> float | None:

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


def extract_classifier(
    artifact: Any,
):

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

                result = extract_classifier(
                    artifact[key]
                )

                if result is not None:
                    return result

    return None


def load_stage1_artifacts():

    classifier = None
    probability_threshold = STAGE1_THRESHOLD_OVERRIDE

    # --------------------------------------------------------
    # Load classifier
    # --------------------------------------------------------

    if STAGE1_MODEL_PATH.exists():

        try:

            artifact = joblib.load(
                STAGE1_MODEL_PATH
            )

            classifier = extract_classifier(
                artifact
            )

            if classifier is None:
                warnings.warn(
                    "Stage 1 artifact does not contain "
                    "a compatible predict_proba model."
                )

            else:
                print(
                    f"\nLoaded Stage 1 model: "
                    f"{STAGE1_MODEL_PATH}"
                )

                if probability_threshold is None:

                    probability_threshold = (
                        find_threshold_in_dict(
                            artifact
                        )
                    )

        except Exception as exc:

            warnings.warn(
                f"Cannot load Stage 1 model: {exc}"
            )

    else:

        warnings.warn(
            f"Stage 1 model not found: {STAGE1_MODEL_PATH}"
        )

    # --------------------------------------------------------
    # Load saved threshold from config
    # --------------------------------------------------------

    if (
        probability_threshold is None
        and STAGE1_CONFIG_PATH.exists()
    ):

        try:

            with STAGE1_CONFIG_PATH.open(
                "r",
                encoding="utf-8",
            ) as file:

                config = json.load(file)

            probability_threshold = (
                find_threshold_in_dict(config)
            )

        except Exception as exc:

            warnings.warn(
                f"Cannot read Stage 1 config: {exc}"
            )

    if probability_threshold is not None:

        probability_threshold = float(
            probability_threshold
        )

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
# 6. BUILD STAGE 2 DATA
# ============================================================

def build_stage2_data(
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
):

    # All rows are retained for 2024 prediction.
    # Only actual wet samples are used for conditional metrics.

    train_y_all = train_df[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    calibration_y_all = calibration_df[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    evaluation_y_all = evaluation_df[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    train_mask = (
        train_y_all > WET_THRESHOLD
    )

    calibration_mask = (
        calibration_y_all > WET_THRESHOLD
    )

    evaluation_mask = (
        evaluation_y_all > WET_THRESHOLD
    )

    train_x = train_df[
        FEATURE_COLUMNS
    ].copy()

    calibration_x = calibration_df[
        FEATURE_COLUMNS
    ].copy()

    evaluation_x = evaluation_df[FEATURE_COLUMNS].copy()
    evaluation_y = evaluation_df[TARGET_COLUMN].copy()

    # Conditional training samples.
    train_wet_x = train_x.loc[
        train_mask
    ].copy()

    train_wet_y = train_y_all[
        train_mask
    ]

    # Conditional calibration samples.
    calibration_wet_x = calibration_x.loc[
        calibration_mask
    ].copy()

    calibration_wet_y = calibration_y_all[
        calibration_mask
    ]

    # Conditional evaluation samples.
    evaluation_wet_x = evaluation_x.loc[
        evaluation_mask
    ].copy()

    evaluation_wet_y = evaluation_y_all[
        evaluation_mask
    ]

    if len(train_wet_x) == 0:
        raise ValueError(
            "No wet training samples."
        )

    if len(calibration_wet_x) == 0:
        raise ValueError(
            "No wet calibration samples."
        )

    if len(evaluation_wet_x) == 0:
        raise ValueError(
            "No wet evaluation samples."
        )

    return {
        "train_x": train_wet_x,
        "train_y": train_wet_y,

        "calibration_x": calibration_wet_x,
        "calibration_y": calibration_wet_y,

        "evaluation_x": evaluation_x,
        "evaluation_y": evaluation_y,

        "evaluation_wet_x": evaluation_wet_x,
        "evaluation_wet_y": evaluation_wet_y,

        "evaluation_wet_mask": evaluation_mask,
    }


# ============================================================
# 7. LIGHTGBM TRAINING
# ============================================================

def train_lightgbm(
    experiment_name: str,
    data: dict,
):

    try:
        from lightgbm import (
            LGBMRegressor,
            early_stopping,
        )

    except ImportError as exc:

        raise ImportError(
            "LightGBM is not installed. "
            "Run: pip install lightgbm"
        ) from exc

    params = {
        **LGBM_COMMON_PARAMS,
        **LGBM_EXPERIMENTS[experiment_name],
    }

    model = LGBMRegressor(
        **params
    )

    print("\n" + "=" * 90)
    print(f"TRAINING {experiment_name}")
    print("=" * 90)

    model.fit(
        data["train_x"],
        data["train_y"],
        eval_X=data["calibration_x"],
        eval_y=data["calibration_y"],
        eval_metric="l1",
        callbacks=[
            early_stopping(
                stopping_rounds=100,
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

    print(
        f"Best iteration: {best_iteration}"
    )

    return model, int(best_iteration)


# ============================================================
# 8. PREDICTION
# ============================================================

def predict_amount(
    model: Any,
    x: pd.DataFrame,
) -> np.ndarray:

    predictions = model.predict(x)

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    # Rainfall cannot be negative.
    predictions = np.maximum(
        predictions,
        0.0,
    )

    return predictions


# ============================================================
# 10. REGRESSION METRICS
# ============================================================

def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    return {
        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),

        "rmse": float(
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

        "median_ae": float(
            median_absolute_error(
                y_true,
                y_pred,
            )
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

    # Stage 1 decides whether it rains.
    # Stage 2 predicts rainfall amount.
    integrated_predictions = np.where(
        predicted_wet == 1,
        amount_predictions,
        0.0,
    )

    regression_metrics = (
        calculate_regression_metrics(
            evaluation_y,
            integrated_predictions,
        )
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

def save_feature_importance(
    model: Any,
    experiment_name: str,
):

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
        OUTPUT_DIR
        / f"{experiment_name.lower()}_feature_importance.csv",
        index=False,
    )


# ============================================================
# 14. EVALUATE ONE MODEL
# ============================================================

def evaluate_experiment(
    experiment_name: str,
    model: Any,
    best_iteration: int,
    data: dict,
    evaluation_df: pd.DataFrame,
    stage1_model: Any | None,
    stage1_threshold: float | None,
):

    # Predict all 2024 rows for possible integration.
    amount_predictions = predict_amount(
        model,
        data["evaluation_x"],
    )

    # --------------------------------------------------------
    # Conditional regression:
    # actual target_rain > 0.1 only
    # --------------------------------------------------------

    wet_predictions = amount_predictions[
        data["evaluation_wet_mask"]
    ]

    conditional_metrics = (
        calculate_regression_metrics(
            data["evaluation_wet_y"],
            wet_predictions,
        )
    )

    result = {
        "model": experiment_name,
        "feature_set": FEATURE_SET_NAME,
        "feature_count": len(FEATURE_COLUMNS),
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

    # --------------------------------------------------------
    # Integrated system:
    # Stage 1 + Stage 2
    # --------------------------------------------------------

    integrated_predictions = None

    if (
        stage1_model is not None
        and stage1_threshold is not None
    ):

        (
            integrated_predictions,
            integrated_metrics,
        ) = evaluate_integrated_system(
            stage1_model=stage1_model,
            stage1_threshold=stage1_threshold,
            evaluation_x=data["evaluation_x"],
            evaluation_y=data["evaluation_y"],
            amount_predictions=amount_predictions,
        )

        for key, value in integrated_metrics.items():

            result[f"integrated_{key}"] = value

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    prediction_df = pd.DataFrame(
        {
            TIME_COLUMN: evaluation_df[
                TIME_COLUMN
            ].to_numpy(),

            "actual_rain": data["evaluation_y"],

            "actual_wet": (
                data["evaluation_y"] > WET_THRESHOLD
            ).astype(int),

            f"{experiment_name}_amount_prediction": (
                amount_predictions
            ),

            f"{experiment_name}_amount_error": (
                amount_predictions - data["evaluation_y"]
            ),
        }
    )

    if integrated_predictions is not None:

        prediction_df[
            f"{experiment_name}_integrated_prediction"
        ] = integrated_predictions

    prediction_df.to_csv(
        OUTPUT_DIR
        / f"{experiment_name.lower()}_predictions_2024.csv",
        index=False,
    )

    return result, prediction_df


# ============================================================
# 15. MAIN
# ============================================================

def remove_unused_model_artifacts():
    """Remove artifacts for experiments no longer retained."""

    obsolete_experiments = [
        "lgbm_reg",
        "xgb_reg",
        "lgbm_tweedie",
    ]

    obsolete_suffixes = [
        "_model.joblib",
        "_predictions_2024.csv",
        "_feature_importance.csv",
    ]

    removed = []

    for experiment in obsolete_experiments:
        for suffix in obsolete_suffixes:
            path = OUTPUT_DIR / f"{experiment}{suffix}"
            if path.exists():
                path.unlink()
                removed.append(path.name)

    if removed:
        print("\nRemoved obsolete Stage 2 artifacts:")
        for filename in removed:
            print(f"  - {filename}")
    else:
        print("\nNo obsolete Stage 2 model artifacts found.")


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    remove_unused_model_artifacts()

    print("\n" + "=" * 110)
    print("STAGE 2 - CONDITIONAL RAINFALL REGRESSION (GAMMA + HUBER)")
    print("=" * 110)

    print(f"Wet threshold : target_rain > {WET_THRESHOLD} mm/h")
    print(f"Feature set   : {FEATURE_SET_NAME}")
    print(f"Features      : {len(FEATURE_COLUMNS)}")
    print("Train         : 2017-2022")
    print("Calibration   : 2023")
    print("Evaluation    : 2024")
    print("Test.csv      : NOT LOADED")

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    (
        train_df,
        calibration_df,
        evaluation_df,
    ) = load_and_prepare_data()

    # --------------------------------------------------------
    # Prepare wet-only Stage 2 data
    # --------------------------------------------------------

    data = build_stage2_data(
        train_df,
        calibration_df,
        evaluation_df,
    )

    print("\n" + "=" * 100)
    print("STAGE 2 DATA SUMMARY")
    print("=" * 100)

    print(f"Train total rows       : {len(train_df):,}")
    print(f"Train wet rows         : {len(data['train_y']):,}")

    print(f"Calibration total rows : {len(calibration_df):,}")
    print(f"Calibration wet rows   : {len(data['calibration_y']):,}")

    print(f"Evaluation total rows  : {len(evaluation_df):,}")
    print(f"Evaluation wet rows    : {len(data['evaluation_wet_y']):,}")

    print(
        f"Train wet ratio        : "
        f"{len(data['train_y']) / len(train_df):.4%}"
    )

    print(
        f"Calibration wet ratio  : "
        f"{len(data['calibration_y']) / len(calibration_df):.4%}"
    )

    print(
        f"Evaluation wet ratio   : "
        f"{len(data['evaluation_wet_y']) / len(evaluation_df):.4%}"
    )

    print(
        f"Mean rainfall (train)  : "
        f"{data['train_y'].mean():.4f} mm/h"
    )

    print(
        f"Median rainfall (train): "
        f"{np.median(data['train_y']):.4f} mm/h"
    )

    print(
        f"Maximum rainfall       : "
        f"{data['train_y'].max():.4f} mm/h"
    )

    # --------------------------------------------------------
    # Load Stage 1 model and saved threshold
    # --------------------------------------------------------

    stage1_model, stage1_threshold = (
        load_stage1_artifacts()
    )

    # --------------------------------------------------------
    # Two retained experiments
    # --------------------------------------------------------

    experiment_names = [
        "LGBM_GAMMA",
        "LGBM_HUBER",
    ]

    results = []
    prediction_frames = []

    for experiment_name in experiment_names:

        # ----------------------------------------------------
        # Train model
        # ----------------------------------------------------

        model, best_iteration = train_lightgbm(
            experiment_name,
            data,
        )

        # ----------------------------------------------------
        # Evaluate
        # ----------------------------------------------------

        result, prediction_df = evaluate_experiment(
            experiment_name=experiment_name,
            model=model,
            best_iteration=best_iteration,
            data=data,
            evaluation_df=evaluation_df,
            stage1_model=stage1_model,
            stage1_threshold=stage1_threshold,
        )

        results.append(result)
        prediction_frames.append(prediction_df)

        # ----------------------------------------------------
        # Save model
        # ----------------------------------------------------

        model_path = (
            OUTPUT_DIR
            / f"{experiment_name.lower()}_model.joblib"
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
            experiment_name,
        )

        print(
            f"\nSaved model: {model_path}"
        )

    # ========================================================
    # 16. FINAL COMPARISON
    # ========================================================

    comparison = pd.DataFrame(
        results
    )

    # Primary ranking:
    # integrated MAE if Stage 1 is available.
    # Otherwise conditional MAE.
    if "integrated_mae" in comparison.columns:

        ranking_column = "integrated_mae"

    else:

        ranking_column = "conditional_mae_mm_h"

    comparison = comparison.sort_values(
        ranking_column,
        ascending=True,
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "rank",
        np.arange(1, len(comparison) + 1),
    )

    comparison.to_csv(
        OUTPUT_DIR / "stage2_comparison_2024.csv",
        index=False,
    )

    # ========================================================
    # 17. COMBINED PREDICTIONS
    # ========================================================

    combined_predictions = evaluation_df[
        [TIME_COLUMN, TARGET_COLUMN]
    ].copy()

    for prediction_df in prediction_frames:

        for column in prediction_df.columns:

            if column in (
                TIME_COLUMN,
                "actual_rain",
            ):
                continue

            if column not in combined_predictions.columns:

                combined_predictions[column] = (
                    prediction_df[column].to_numpy()
                )

    combined_predictions.to_csv(
        OUTPUT_DIR / "stage2_all_predictions_2024.csv",
        index=False,
    )

    # ========================================================
    # 18. SAVE CONFIGURATION
    # ========================================================

    config = {
        "stage": 2,
        "method": "conditional_rainfall_regression",
        "wet_threshold_mm_h": WET_THRESHOLD,
        "target_column": TARGET_COLUMN,
        "time_column": TIME_COLUMN,
        "feature_set": FEATURE_SET_NAME,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "train_period": "2017-2022",
        "calibration_year": CALIBRATION_YEAR,
        "evaluation_year": EVALUATION_YEAR,
        "calibration_method": "early_stopping",
        "stage1_probability_threshold": stage1_threshold,
        "stage1_model_loaded": stage1_model is not None,
        "experiments": experiment_names,
        "uses_test_csv": False,
        "results": results,
    }

    with (
        OUTPUT_DIR / "stage2_config.json"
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

    # ========================================================
    # 19. PRINT FINAL TABLE
    # ========================================================

    print("\n" + "=" * 150)
    print("STAGE 2 - FINAL COMPARISON (2024)")
    print("=" * 150)

    with pd.option_context(
        "display.max_columns", None,
        "display.width", 300,
        "display.max_colwidth", 30,
    ):

        print(
            comparison.to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

    print("\n" + "=" * 110)
    print("STAGE 2 COMPLETED")
    print("=" * 110)

    print(f"Output directory: {OUTPUT_DIR.resolve()}")

    print(
        "Stage 1 integration: "
        + (
            "AVAILABLE"
            if (
                stage1_model is not None
                and stage1_threshold is not None
            )
            else "NOT AVAILABLE"
        )
    )

    print("test.csv: NOT LOADED")


if __name__ == "__main__":
    main()
