
"""Stage 1: WET_LGBM wet/dry classification.

Features: BASE + TEMPORAL + SPATIAL
          + SPATIAL_DYNAMICS
          + TEMPERATURE_DYNAMICS
          + HUMIDITY_DYNAMICS

Data protocol:
    Train       : 2017-2022
    Calibration : 2023
    Evaluation  : 2024

IMPORTANT:
    - Only train.csv and validation.csv are loaded.
    - test.csv is NEVER loaded.
    - Threshold is calibrated on 2023 only.
    - Final Stage 1 evaluation is performed on 2024.
    
Run from project root:
    python -m ml.training.stage1_wet_classification
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.config import (
    TARGET_COLUMN,
    TIME_COLUMN,
    FEATURE_COLUMNS,
    RAINFALL_OUTPUT_DIR,
)

from ml.training import selected_models as sm


# ============================================================
# CONFIGURATION
# ============================================================

RAIN_THRESHOLD = 0.1

CALIBRATION_YEAR = 2023
EVALUATION_YEAR = 2024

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

EXPERIMENT_NAME = "WET_LGBM"
FEATURE_SET_NAME = "ALL_ENGINEERED_FEATURES"

ALL_FEATURE_COLUMNS = (
    BASE_FEATURES
    + TEMPORAL_FEATURES
    + SPATIAL_FEATURES
    + SPATIAL_DYNAMICS_FEATURES
    + TEMPERATURE_DYNAMICS_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
)

OUTPUT_DIR = (
    RAINFALL_OUTPUT_DIR
    / "stage1_wet_classification"
)

MODEL_PATH = OUTPUT_DIR / "wet_lgbm.joblib"

RANDOM_STATE = 42

CLASSIFICATION_THRESHOLDS = np.round(
    np.arange(0.05, 0.951, 0.01),
    3,
)


# ============================================================
# MODEL
# ============================================================

def make_model() -> LGBMClassifier:
    """Create the Stage 1 wet/dry classifier."""

    return LGBMClassifier(
        objective="binary",
        n_estimators=700,
        learning_rate=0.035,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=80,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
        force_col_wise=True,
    )


# ============================================================
# DATA LOADING
# ============================================================

def load_stage1_data():
    """
    Load train and validation datasets.

    This function intentionally does not load test.csv.
    """

    train_df, validation_df = sm.load_datasets()

    print("\nBuilding engineered features for Stage 1...")

    train_df = sm.add_features(
        train_df,
        "train",
    )

    validation_df = sm.add_features(
        validation_df,
        "validation",
    )

    sm.validate_features(
        train_df,
        ALL_FEATURE_COLUMNS,
        "train",
    )

    sm.validate_features(
        validation_df,
        ALL_FEATURE_COLUMNS,
        "validation",
    )

    required_columns = [
        TARGET_COLUMN,
        TIME_COLUMN,
    ]

    for column in required_columns:
        if column not in train_df.columns:
            raise ValueError(
                f"Missing column in train data: {column}"
            )

        if column not in validation_df.columns:
            raise ValueError(
                f"Missing column in validation data: {column}"
            )

    # Chỉ loại bỏ mẫu thiếu target hoặc timestamp.
    # Giữ lại các mẫu có feature bị NaN để LightGBM tự xử lý.
    train_df = train_df.dropna(
        subset=[TARGET_COLUMN, TIME_COLUMN]
    ).copy()

    validation_df = validation_df.dropna(
        subset=[TARGET_COLUMN, TIME_COLUMN]
    ).copy()

    calibration_df = validation_df[
        validation_df[TIME_COLUMN].dt.year == CALIBRATION_YEAR
    ].copy()

    evaluation_df = validation_df[
        validation_df[TIME_COLUMN].dt.year == EVALUATION_YEAR
    ].copy()

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if calibration_df.empty:
        raise ValueError("2023 calibration dataset is empty.")

    if evaluation_df.empty:
        raise ValueError("2024 evaluation dataset is empty.")

    print("\n========== STAGE 1 DATA ==========")
    print(f"Train       : {len(train_df):,}")
    print(f"Calibration : {len(calibration_df):,}")
    print(f"Evaluation  : {len(evaluation_df):,}")

    return train_df, calibration_df, evaluation_df


# ============================================================
# PROBABILITY
# ============================================================

def get_wet_probability(
    model: LGBMClassifier,
    frame: pd.DataFrame,
) -> np.ndarray:
    """Return probability of wet class (class 1)."""

    class_positions = np.flatnonzero(
        model.classes_ == 1
    )

    if len(class_positions) != 1:
        raise ValueError(
            f"Cannot locate wet class in model classes: {model.classes_}"
        )

    return model.predict_proba(
        frame[ALL_FEATURE_COLUMNS]
    )[:, int(class_positions[0])]


# ============================================================
# THRESHOLD CALIBRATION - 2023
# ============================================================

def calculate_binary_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    """Calculate binary classification metrics."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    denominator = tp + fp + fn

    csi = (
        tp / denominator
        if denominator > 0
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "csi": float(csi),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def calibrate_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
):
    """
    Select threshold using 2023 only.

    Selection priority:
        1. Highest F1
        2. Highest recall
        3. Highest precision
        4. Threshold closest to 0.5
    """

    results = []

    for threshold in CLASSIFICATION_THRESHOLDS:
        metrics = calculate_binary_metrics(
            y_true,
            probabilities,
            threshold,
        )

        results.append(metrics)

    threshold_df = pd.DataFrame(results)

    threshold_df["_distance"] = (
        threshold_df["threshold"] - 0.5
    ).abs()

    threshold_df = threshold_df.sort_values(
        by=[
            "f1",
            "recall",
            "precision",
            "_distance",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    best_threshold = float(
        threshold_df.iloc[0]["threshold"]
    )

    threshold_df = threshold_df.drop(
        columns=["_distance"]
    )

    print("\n========== THRESHOLD CALIBRATION ==========")
    print(f"Calibration year : {CALIBRATION_YEAR}")
    print(f"Selected threshold: {best_threshold:.3f}")

    print(
        threshold_df.head(10).to_string(
            index=False
        )
    )

    return best_threshold, threshold_df


# ============================================================
# EVALUATION - 2024
# ============================================================

def evaluate_model(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    """Evaluate the calibrated model."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    result = {
        "experiment": EXPERIMENT_NAME,
        "feature_set": FEATURE_SET_NAME,
        "n_features": len(ALL_FEATURE_COLUMNS),
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "csi": float(
            tp / (tp + fp + fn)
            if (tp + fp + fn) > 0
            else 0.0
        ),

        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        ),

        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1],
            )
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    return result


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    model: LGBMClassifier,
    threshold: float,
    calibration_thresholds: pd.DataFrame,
    evaluation_metrics: dict,
    evaluation_df: pd.DataFrame,
    evaluation_probabilities: np.ndarray,
    evaluation_predictions: np.ndarray,
):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Save model and metadata
    # --------------------------------------------------------

    model_bundle = {
        "experiment": EXPERIMENT_NAME,
        "feature_set": FEATURE_SET_NAME,
        "feature_columns": ALL_FEATURE_COLUMNS,
        "n_features": len(ALL_FEATURE_COLUMNS),
        "model": model,
        "classification_threshold": threshold,
        "rain_threshold_mm_h": RAIN_THRESHOLD,
        "calibration_year": CALIBRATION_YEAR,
        "evaluation_year": EVALUATION_YEAR,
        "model_params": model.get_params(),
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH,
    )

    # --------------------------------------------------------
    # 2. Save threshold calibration results
    # --------------------------------------------------------

    calibration_thresholds.to_csv(
        OUTPUT_DIR / "threshold_calibration_2023.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 3. Save 2024 evaluation metrics
    # --------------------------------------------------------

    pd.DataFrame(
        [evaluation_metrics]
    ).to_csv(
        OUTPUT_DIR / "evaluation_metrics_2024.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 4. Save feature importance
    # --------------------------------------------------------

    importance_df = pd.DataFrame({
        "feature": ALL_FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    )

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 5. Save 2024 predictions
    # --------------------------------------------------------

    prediction_columns = [
        column
        for column in [
            TIME_COLUMN,
            "grid_id",
            "location_id",
            "location_name",
        ]
        if column in evaluation_df.columns
    ]

    prediction_df = evaluation_df[
        prediction_columns
    ].copy()

    prediction_df["actual_rain"] = (
        evaluation_df[TARGET_COLUMN].to_numpy()
    )

    prediction_df["actual_wet"] = (
        evaluation_df[TARGET_COLUMN].to_numpy()
        > RAIN_THRESHOLD
    ).astype(int)

    prediction_df["wet_probability"] = (
        evaluation_probabilities
    )

    prediction_df["predicted_wet"] = (
        evaluation_predictions
    )

    prediction_df["threshold"] = threshold

    prediction_df.to_csv(
        OUTPUT_DIR / "predictions_2024.csv",
        index=False,
    )

    print("\n========== SAVED OUTPUTS ==========")
    print(f"Model              : {MODEL_PATH}")
    print(f"Output directory   : {OUTPUT_DIR}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("STAGE 1 - WET_LGBM WET/DRY CLASSIFICATION")
    print("=" * 85)

    print(f"Wet label threshold: > {RAIN_THRESHOLD} mm/h")
    print(f"Calibration year  : {CALIBRATION_YEAR}")
    print(f"Evaluation year   : {EVALUATION_YEAR}")
    print(f"Feature set       : {FEATURE_SET_NAME}")
    print(f"Feature count     : {len(ALL_FEATURE_COLUMNS)}")

    # --------------------------------------------------------
    # 1. Load data
    # --------------------------------------------------------

    train_df, calibration_df, evaluation_df = (
        load_stage1_data()
    )

    # --------------------------------------------------------
    # 2. Prepare labels
    # --------------------------------------------------------

    y_train = (
        train_df[TARGET_COLUMN].to_numpy()
        > RAIN_THRESHOLD
    ).astype(int)

    y_calibration = (
        calibration_df[TARGET_COLUMN].to_numpy()
        > RAIN_THRESHOLD
    ).astype(int)

    y_evaluation = (
        evaluation_df[TARGET_COLUMN].to_numpy()
        > RAIN_THRESHOLD
    ).astype(int)

    print("\n========== WET PREVALENCE ==========")
    print(f"Train       : {y_train.mean():.4%}")
    print(f"Calibration : {y_calibration.mean():.4%}")
    print(f"Evaluation  : {y_evaluation.mean():.4%}")

    if len(np.unique(y_train)) != 2:
        raise ValueError(
            "Training data must contain both dry and wet classes."
        )

    if len(np.unique(y_calibration)) != 2:
        raise ValueError(
            "2023 calibration data must contain both classes."
        )

    if len(np.unique(y_evaluation)) != 2:
        raise ValueError(
            "2024 evaluation data must contain both classes."
        )

    # --------------------------------------------------------
    # 3. Train WET_LGBM
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("TRAINING WET_LGBM")
    print("=" * 85)

    model = make_model()

    print(f"Training rows : {len(train_df):,}")
    print(f"Features      : {len(ALL_FEATURE_COLUMNS)}")

    model.fit(
        train_df[ALL_FEATURE_COLUMNS],
        y_train,
    )

    print("Training completed.")

    # --------------------------------------------------------
    # 4. Calibrate threshold on 2023
    # --------------------------------------------------------

    calibration_probabilities = get_wet_probability(
        model,
        calibration_df,
    )

    best_threshold, calibration_thresholds = (
        calibrate_threshold(
            y_calibration,
            calibration_probabilities,
        )
    )

    # --------------------------------------------------------
    # 5. Evaluate on 2024
    # --------------------------------------------------------

    evaluation_probabilities = get_wet_probability(
        model,
        evaluation_df,
    )

    evaluation_predictions = (
        evaluation_probabilities >= best_threshold
    ).astype(int)

    evaluation_metrics = evaluate_model(
        y_evaluation,
        evaluation_probabilities,
        best_threshold,
    )

    evaluation_metrics.update({
        "n_train": len(train_df),
        "n_calibration": len(calibration_df),
        "n_evaluation": len(evaluation_df),
        "train_wet_prevalence": float(y_train.mean()),
        "calibration_wet_prevalence": float(y_calibration.mean()),
        "evaluation_wet_prevalence": float(y_evaluation.mean()),
    })

    print("\n========== 2024 EVALUATION ==========")

    for key, value in evaluation_metrics.items():
        if isinstance(value, float):
            print(f"{key:30}: {value:.6f}")
        else:
            print(f"{key:30}: {value}")

    # --------------------------------------------------------
    # 6. Save model and reports
    # --------------------------------------------------------

    save_outputs(
        model=model,
        threshold=best_threshold,
        calibration_thresholds=calibration_thresholds,
        evaluation_metrics=evaluation_metrics,
        evaluation_df=evaluation_df,
        evaluation_probabilities=evaluation_probabilities,
        evaluation_predictions=evaluation_predictions,
    )

    print("\n" + "=" * 85)
    print("STAGE 1 COMPLETED - WET_LGBM")
    print("=" * 85)


if __name__ == "__main__":
    main()
