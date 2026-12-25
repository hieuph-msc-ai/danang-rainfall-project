
"""
Evaluate Heavy-aware integration with frozen Stage 1 + Stage 2A.

Variants:
    1. BASELINE
       Stage 1 wet/dry + Stage 2A rainfall amount.

    2. HEAVY_DETECTOR
       Stage 1 wet/dry + Heavy Detector event flag.
       Rainfall amount remains unchanged from Stage 2A.

    3. HEAVY_AWARE_FLOOR
       Stage 1 wet/dry + Stage 2A amount.
       If Heavy Detector predicts heavy, apply a 7.5 mm/h floor.

Rules:
    - Load saved models only. No training.
    - No threshold recalibration.
    - Stage 1 threshold = 0.38.
    - Heavy Detector threshold = 0.51.
    - Wet threshold = 0.1 mm/h.
    - Heavy threshold = 7.5 mm/h.
    - Evaluate 2024 only.
    - Never load test.csv.

Run:
    python -m ml.testing.evaluate_heavy_aware_integration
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
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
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

WET_THRESHOLD = 0.1
HEAVY_THRESHOLD = 7.5

STAGE1_THRESHOLD = 0.38
HEAVY_DETECTOR_THRESHOLD = 0.51

EVALUATION_YEAR = 2024

FEATURE_SET_NAME = "R18"
FEATURE_COLUMNS = list(sm.R18_FEATURES)

ROOT_OUTPUT_DIR = Path(RAINFALL_OUTPUT_DIR)

STAGE1_DIR = (
    ROOT_OUTPUT_DIR / "stage1_wet_classification"
)

STAGE2_DIR = (
    ROOT_OUTPUT_DIR / "stage2_rainfall_regression"
)

HEAVY_DIR = (
    ROOT_OUTPUT_DIR / "stage2_heavy_aware"
)

OUTPUT_DIR = (
    ROOT_OUTPUT_DIR / "heavy_aware_integration"
)

STAGE1_MODEL_PATH = (
    STAGE1_DIR / "wet_lgbm.joblib"
)

STAGE2_MODEL_PATH = (
    STAGE2_DIR
    / "lgbm_gamma_weighted_log1p_model.joblib"
)

HEAVY_MODEL_PATH = (
    HEAVY_DIR / "heavy_detector_lgbm.joblib"
)


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def load_joblib_model(path: Path) -> Any:

    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}"
        )

    print(f"Loading model: {path}")

    return joblib.load(path)


def extract_model(
    artifact: Any,
    method_name: str,
) -> Any:
    """
    Extract model from either a direct estimator
    or a dictionary-based artifact.
    """

    if hasattr(artifact, method_name):
        return artifact

    if isinstance(artifact, dict):

        preferred_keys = [
            "model",
            "classifier",
            "regressor",
            "wet_classifier",
            "wet_model",
            "heavy_detector",
        ]

        for key in preferred_keys:

            if key in artifact:

                try:
                    return extract_model(
                        artifact[key],
                        method_name,
                    )
                except ValueError:
                    pass

        for value in artifact.values():

            try:
                return extract_model(
                    value,
                    method_name,
                )
            except ValueError:
                pass

    raise ValueError(
        f"Cannot find an object with "
        f"{method_name}() in the artifact."
    )


def validate_features(
    df: pd.DataFrame,
    feature_columns: list[str],
    dataset_name: str,
) -> None:

    missing = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing features: {missing}"
        )

    if df[feature_columns].isna().any().any():
        missing_counts = (
            df[feature_columns]
            .isna()
            .sum()
        )

        missing_counts = missing_counts[
            missing_counts > 0
        ]

        raise ValueError(
            f"{dataset_name} contains missing feature values:\n"
            f"{missing_counts.to_string()}"
        )


def predict_positive_probability(
    model: Any,
    x: pd.DataFrame,
) -> np.ndarray:

    probabilities = np.asarray(
        model.predict_proba(x),
        dtype=float,
    )

    if probabilities.ndim != 2:
        raise ValueError(
            "predict_proba must return a 2D array."
        )

    if probabilities.shape[1] != 2:
        raise ValueError(
            "Expected binary classifier with two probability columns."
        )

    return probabilities[:, 1]


# ============================================================
# 3. LOAD AND PREPARE 2024 DATA
# ============================================================

def load_evaluation_data() -> pd.DataFrame:

    print("\nLoading train.csv and validation.csv...")

    # This function loads train.csv and validation.csv only.
    # It does not load test.csv.
    train_df, validation_df = sm.load_datasets()

    print(f"Train rows      : {len(train_df):,}")
    print(f"Validation rows : {len(validation_df):,}")

    print("\nBuilding R18 features...")

    # Match the feature engineering used during training.
    train_engineered = sm.add_features(
        train_df,
        "heavy_integration_train",
    )

    validation_engineered = sm.add_features(
        validation_df,
        "heavy_integration_validation",
    )

    validate_features(
        train_engineered,
        FEATURE_COLUMNS,
        "Train",
    )

    validate_features(
        validation_engineered,
        FEATURE_COLUMNS,
        "Validation",
    )

    evaluation_df = validation_engineered.loc[
        validation_engineered[TIME_COLUMN].dt.year
        == EVALUATION_YEAR
    ].copy()

    evaluation_df = evaluation_df.sort_values(
        TIME_COLUMN
    ).reset_index(drop=True)

    if evaluation_df.empty:
        raise ValueError(
            f"No evaluation rows for {EVALUATION_YEAR}."
        )

    if evaluation_df[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Evaluation target contains missing values."
        )

    print(
        f"\nEvaluation rows ({EVALUATION_YEAR}): "
        f"{len(evaluation_df):,}"
    )

    return evaluation_df


# ============================================================
# 4. LOAD ALL FROZEN MODELS
# ============================================================

def load_all_models():

    stage1_artifact = load_joblib_model(
        STAGE1_MODEL_PATH
    )

    stage2_artifact = load_joblib_model(
        STAGE2_MODEL_PATH
    )

    heavy_artifact = load_joblib_model(
        HEAVY_MODEL_PATH
    )

    stage1_model = extract_model(
        stage1_artifact,
        "predict_proba",
    )

    stage2_model = extract_model(
        stage2_artifact,
        "predict",
    )

    heavy_model = extract_model(
        heavy_artifact,
        "predict_proba",
    )

    print("\nAll three models loaded successfully.")

    return (
        stage1_model,
        stage2_model,
        heavy_model,
    )


# ============================================================
# 5. PREDICTION
# ============================================================

def predict_stage1(
    model: Any,
    x: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:

    wet_probability = predict_positive_probability(
        model,
        x,
    )

    predicted_wet = (
        wet_probability >= STAGE1_THRESHOLD
    ).astype(int)

    return wet_probability, predicted_wet


def predict_stage2_amount(
    model: Any,
    x: pd.DataFrame,
) -> np.ndarray:
    """
    Stage 2A was trained on log1p(target_rain).

    Therefore:
        model.predict() -> log1p rainfall
        expm1()          -> original mm/h scale

    Apply inverse transformation exactly once.
    """

    log_predictions = np.asarray(
        model.predict(x),
        dtype=float,
    )

    amount_predictions = np.expm1(
        log_predictions
    )

    return np.maximum(
        amount_predictions,
        0.0,
    )


def predict_heavy_detector(
    model: Any,
    x: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:

    heavy_probability = predict_positive_probability(
        model,
        x,
    )

    predicted_heavy = (
        heavy_probability >= HEAVY_DETECTOR_THRESHOLD
    ).astype(int)

    return heavy_probability, predicted_heavy


# ============================================================
# 6. METRICS
# ============================================================

def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:

    return {
        "MAE": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        ),

        "R2": float(
            r2_score(
                y_true,
                y_pred,
            )
        ),

        "Median_AE": float(
            median_absolute_error(
                y_true,
                y_pred,
            )
        ),

        "Bias": float(
            np.mean(y_pred - y_true)
        ),
    }


def event_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict:

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=int,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    csi_denominator = tp + fp + fn

    csi = (
        tp / csi_denominator
        if csi_denominator > 0
        else 0.0
    )

    result = {
        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "Recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "F1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "CSI": float(csi),

        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }

    if probabilities is not None:

        if len(np.unique(y_true)) == 2:

            result["PR_AUC"] = float(
                average_precision_score(
                    y_true,
                    probabilities,
                )
            )

            result["ROC_AUC"] = float(
                roc_auc_score(
                    y_true,
                    probabilities,
                )
            )

        result["Brier"] = float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        )

    return result


# ============================================================
# 7. BUILD THREE INTEGRATION VARIANTS
# ============================================================

def build_predictions(
    y_true: np.ndarray,
    stage1_wet: np.ndarray,
    stage2_amount: np.ndarray,
    heavy_flag: np.ndarray,
    heavy_probability: np.ndarray,
) -> dict:

    # --------------------------------------------------------
    # Variant 1: Original baseline
    # --------------------------------------------------------

    baseline_prediction = np.where(
        stage1_wet == 1,
        stage2_amount,
        0.0,
    )

    # --------------------------------------------------------
    # Variant 2: Heavy detector event flag only
    #
    # Rainfall amount is unchanged.
    # Heavy event detection uses Stage 1 wet gate
    # AND Heavy Detector positive prediction.
    # --------------------------------------------------------

    heavy_event_flag = (
        (stage1_wet == 1)
        & (heavy_flag == 1)
    ).astype(int)

    detector_only_prediction = baseline_prediction.copy()

    # --------------------------------------------------------
    # Variant 3: Heavy-aware floor
    #
    # If both Stage 1 and Heavy Detector predict positive,
    # force predicted amount to be at least 7.5 mm/h.
    # --------------------------------------------------------

    floor_prediction = baseline_prediction.copy()

    apply_floor = (
        (stage1_wet == 1)
        & (heavy_flag == 1)
    )

    floor_prediction[apply_floor] = np.maximum(
        floor_prediction[apply_floor],
        HEAVY_THRESHOLD,
    )

    return {
        "BASELINE": baseline_prediction,

        "HEAVY_DETECTOR": detector_only_prediction,

        "HEAVY_AWARE_FLOOR": floor_prediction,

        "HEAVY_EVENT_FLAG": heavy_event_flag,
    }


# ============================================================
# 8. EVALUATE ALL VARIANTS
# ============================================================

def evaluate_all_variants(
    y_true: np.ndarray,
    predictions: dict,
    stage1_wet: np.ndarray,
    heavy_flag: np.ndarray,
    heavy_probability: np.ndarray,
) -> pd.DataFrame:

    actual_heavy = (
        y_true >= HEAVY_THRESHOLD
    ).astype(int)

    results = []

    for variant in [
        "BASELINE",
        "HEAVY_DETECTOR",
        "HEAVY_AWARE_FLOOR",
    ]:

        predicted_amount = predictions[variant]

        # For baseline, heavy event is determined by
        # the predicted rainfall amount.
        if variant == "BASELINE":

            predicted_heavy = (
                predicted_amount >= HEAVY_THRESHOLD
            ).astype(int)

        elif variant == "HEAVY_DETECTOR":

            predicted_heavy = predictions[
                "HEAVY_EVENT_FLAG"
            ]

        else:

            predicted_heavy = (
                predicted_amount >= HEAVY_THRESHOLD
            ).astype(int)

        reg = regression_metrics(
            y_true,
            predicted_amount,
        )

        heavy = event_metrics(
            actual_heavy,
            predicted_heavy,
        )

        results.append({
            "Variant": variant,

            **reg,

            "Heavy_Precision": heavy["Precision"],
            "Heavy_Recall": heavy["Recall"],
            "Heavy_F1": heavy["F1"],
            "Heavy_CSI": heavy["CSI"],

            "Heavy_TP": heavy["TP"],
            "Heavy_FP": heavy["FP"],
            "Heavy_FN": heavy["FN"],
            "Heavy_TN": heavy["TN"],
        })

    return pd.DataFrame(results)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 110)
    print("HEAVY-AWARE INTEGRATION EVALUATION")
    print("=" * 110)

    print(f"Feature set              : {FEATURE_SET_NAME}")
    print(f"Feature count            : {len(FEATURE_COLUMNS)}")
    print(f"Stage 1 threshold        : {STAGE1_THRESHOLD}")
    print(f"Heavy Detector threshold : {HEAVY_DETECTOR_THRESHOLD}")
    print(f"Wet threshold            : {WET_THRESHOLD} mm/h")
    print(f"Heavy threshold          : {HEAVY_THRESHOLD} mm/h")
    print(f"Evaluation year          : {EVALUATION_YEAR}")
    print("Model training           : DISABLED")
    print("Threshold calibration   : DISABLED")
    print("test.csv                 : NOT LOADED")

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    evaluation_df = load_evaluation_data()

    x_eval = evaluation_df[
        FEATURE_COLUMNS
    ].copy()

    y_true = evaluation_df[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    # --------------------------------------------------------
    # Load frozen models
    # --------------------------------------------------------

    (
        stage1_model,
        stage2_model,
        heavy_model,
    ) = load_all_models()

    # --------------------------------------------------------
    # Stage 1 prediction
    # --------------------------------------------------------

    print("\nPredicting Stage 1 wet probability...")

    wet_probability, stage1_wet = predict_stage1(
        stage1_model,
        x_eval,
    )

    # --------------------------------------------------------
    # Stage 2A amount prediction
    # --------------------------------------------------------

    print("Predicting Stage 2A rainfall amount...")

    stage2_amount = predict_stage2_amount(
        stage2_model,
        x_eval,
    )

    # --------------------------------------------------------
    # Heavy Detector prediction
    # --------------------------------------------------------

    print("Predicting Heavy Detector probability...")

    heavy_probability, heavy_flag = predict_heavy_detector(
        heavy_model,
        x_eval,
    )

    # --------------------------------------------------------
    # Build variants
    # --------------------------------------------------------

    predictions = build_predictions(
        y_true=y_true,
        stage1_wet=stage1_wet,
        stage2_amount=stage2_amount,
        heavy_flag=heavy_flag,
        heavy_probability=heavy_probability,
    )

    # --------------------------------------------------------
    # Evaluate integrated system
    # --------------------------------------------------------

    comparison = evaluate_all_variants(
        y_true=y_true,
        predictions=predictions,
        stage1_wet=stage1_wet,
        heavy_flag=heavy_flag,
        heavy_probability=heavy_probability,
    )

    # --------------------------------------------------------
    # Stage 1 wet metrics
    # --------------------------------------------------------

    actual_wet = (
        y_true > WET_THRESHOLD
    ).astype(int)

    stage1_metrics = event_metrics(
        actual_wet,
        stage1_wet,
        wet_probability,
    )

    # --------------------------------------------------------
    # Heavy detector independent metrics
    # Evaluate only actual wet samples.
    # This is supplementary and not directly comparable
    # with the end-to-end metrics above.
    # --------------------------------------------------------

    actual_wet_mask = (
        y_true > WET_THRESHOLD
    )

    independent_heavy_metrics = event_metrics(
        (
            y_true[actual_wet_mask]
            >= HEAVY_THRESHOLD
        ).astype(int),

        heavy_flag[actual_wet_mask],

        heavy_probability[actual_wet_mask],
    )

    # --------------------------------------------------------
    # Save prediction file
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({
        TIME_COLUMN: evaluation_df[TIME_COLUMN].to_numpy(),

        "actual_rain": y_true,

        "actual_wet": actual_wet,

        "actual_heavy": (
            y_true >= HEAVY_THRESHOLD
        ).astype(int),

        "stage1_wet_probability": wet_probability,

        "stage1_predicted_wet": stage1_wet,

        "stage2a_amount_prediction": stage2_amount,

        "heavy_detector_probability": heavy_probability,

        "heavy_detector_flag": heavy_flag,

        "baseline_prediction": predictions["BASELINE"],

        "heavy_detector_prediction": predictions[
            "HEAVY_DETECTOR"
        ],

        "heavy_aware_floor_prediction": predictions[
            "HEAVY_AWARE_FLOOR"
        ],

        "heavy_event_flag": predictions[
            "HEAVY_EVENT_FLAG"
        ],
    })

    prediction_path = (
        OUTPUT_DIR / "heavy_aware_predictions_2024.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    comparison_path = (
        OUTPUT_DIR / "heavy_aware_comparison_2024.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save supplementary metrics
    # --------------------------------------------------------

    supplementary = {
        "evaluation_year": EVALUATION_YEAR,

        "evaluation_rows": len(y_true),

        "actual_wet_rows": int(actual_wet.sum()),

        "actual_heavy_rows": int(
            (y_true >= HEAVY_THRESHOLD).sum()
        ),

        "stage1_threshold": STAGE1_THRESHOLD,

        "heavy_detector_threshold": (
            HEAVY_DETECTOR_THRESHOLD
        ),

        "stage1_wet_metrics": stage1_metrics,

        "heavy_detector_independent_wet_only_metrics": (
            independent_heavy_metrics
        ),

        "feature_set": FEATURE_SET_NAME,

        "feature_count": len(FEATURE_COLUMNS),

        "uses_test_csv": False,

        "retrained_models": False,

        "recalibrated_thresholds": False,
    }

    supplementary_path = (
        OUTPUT_DIR / "heavy_aware_supplementary_metrics.json"
    )

    with supplementary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            supplementary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 130)
    print("HEAVY-AWARE INTEGRATED COMPARISON - 2024")
    print("=" * 130)

    with pd.option_context(
        "display.max_columns", None,
        "display.width", 300,
        "display.float_format", lambda x: f"{x:.6f}",
    ):

        print(
            comparison.to_string(
                index=False
            )
        )

    print("\n" + "=" * 100)
    print("STAGE 1 WET CLASSIFICATION")
    print("=" * 100)

    for key, value in stage1_metrics.items():
        print(f"{key:20s}: {value}")

    print("\n" + "=" * 100)
    print("HEAVY DETECTOR - INDEPENDENT WET-ONLY EVALUATION")
    print("=" * 100)

    for key, value in independent_heavy_metrics.items():
        print(f"{key:20s}: {value}")

    print("\n" + "=" * 100)
    print("SAVED OUTPUTS")
    print("=" * 100)

    print(f"Comparison   : {comparison_path}")
    print(f"Predictions  : {prediction_path}")
    print(f"Supplementary: {supplementary_path}")

    print("\nNo model was trained.")
    print("No threshold was recalibrated.")
    print("test.csv was not loaded.")


if __name__ == "__main__":
    main()
