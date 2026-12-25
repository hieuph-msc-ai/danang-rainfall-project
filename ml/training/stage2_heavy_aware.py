
"""
STAGE 2 - HEAVY-AWARE EXPERIMENT
================================

Architecture:
    Heavy Detector: LightGBM Binary Classification

Labels:
    0: 0.1 < target_rain < 7.5
    1: target_rain >= 7.5

Features:
    R18 - 52 features

Data:
    Train       : 2017-2022
    Calibration : 2023
    Evaluation  : 2024

Rules:
    - Stage 1 is not retrained.
    - Baseline Stage 2A is not retrained.
    - Only wet samples are used to train Heavy Detector.
    - Threshold is calibrated on 2023.
    - Final evaluation uses 2024.
    - test.csv is never loaded.

Run:
    python -m ml.training.stage2_heavy_aware
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier, early_stopping

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)


# ============================================================
# 1. PROJECT IMPORTS
# ============================================================

from ml.config import (
    TARGET_COLUMN,
    TIME_COLUMN,
    RAINFALL_OUTPUT_DIR,
)

from ml.training import selected_models as sm


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

WET_THRESHOLD = 0.1
HEAVY_THRESHOLD = 7.5

TRAIN_END_YEAR = 2022
CALIBRATION_YEAR = 2023
EVALUATION_YEAR = 2024

FEATURE_NAME = "R18"
FEATURE_COLUMNS = list(sm.R18_FEATURES)

OUTPUT_DIR = (
    Path(RAINFALL_OUTPUT_DIR)
    / "stage2_heavy_aware"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 3. MODEL CONFIGURATION
# ============================================================

MODEL_PARAMS = {
    "objective": "binary",

    "n_estimators": 1500,
    "learning_rate": 0.03,

    "num_leaves": 31,
    "max_depth": -1,

    "min_child_samples": 40,

    "subsample": 0.85,
    "subsample_freq": 1,

    "colsample_bytree": 0.85,

    "reg_alpha": 0.1,
    "reg_lambda": 2.0,

    "class_weight": "balanced",

    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
    "force_col_wise": True,
}

THRESHOLD_GRID = np.round(
    np.arange(0.05, 0.96, 0.01),
    2,
)


# ============================================================
# 4. LOAD DATA
# ============================================================

def load_data():

    print("\n" + "=" * 100)
    print("LOADING DATA")
    print("=" * 100)

    # Only load train.csv and validation.csv.
    # sm.load_datasets() is the existing project loader.
    train_df, validation_df = sm.load_datasets()

    print(f"Train rows      : {len(train_df):,}")
    print(f"Validation rows : {len(validation_df):,}")

    return train_df, validation_df


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

def prepare_features(train_df, validation_df):

    print("\n" + "=" * 100)
    print("FEATURE ENGINEERING")
    print("=" * 100)

    train_df = train_df.copy()
    validation_df = validation_df.copy()

    # Use the same feature engineering pipeline as the project.
    train_df = sm.add_features(
        train_df,
        "heavy_aware_train",
    )

    validation_df = sm.add_features(
        validation_df,
        "heavy_aware_validation",
    )

    # Validate R18 features.
    missing_train = [
        col for col in FEATURE_COLUMNS
        if col not in train_df.columns
    ]

    missing_validation = [
        col for col in FEATURE_COLUMNS
        if col not in validation_df.columns
    ]

    if missing_train:
        raise ValueError(
            f"Missing train features: {missing_train}"
        )

    if missing_validation:
        raise ValueError(
            f"Missing validation features: {missing_validation}"
        )

    print(f"Feature set : {FEATURE_NAME}")
    print(f"Feature count: {len(FEATURE_COLUMNS)}")

    return train_df, validation_df


# ============================================================
# 6. TEMPORAL SPLIT
# ============================================================

def temporal_split(train_df, validation_df):

    train_df = train_df.copy()
    validation_df = validation_df.copy()

    train_df[TIME_COLUMN] = pd.to_datetime(
        train_df[TIME_COLUMN]
    )

    validation_df[TIME_COLUMN] = pd.to_datetime(
        validation_df[TIME_COLUMN]
    )

    train_df = train_df[
        train_df[TIME_COLUMN].dt.year <= TRAIN_END_YEAR
    ].copy()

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

    print("\n" + "=" * 100)
    print("TEMPORAL SPLIT")
    print("=" * 100)

    print(
        f"Train       : {train_df[TIME_COLUMN].min()} "
        f"-> {train_df[TIME_COLUMN].max()}"
    )

    print(
        f"Calibration : {calibration_df[TIME_COLUMN].min()} "
        f"-> {calibration_df[TIME_COLUMN].max()}"
    )

    print(
        f"Evaluation  : {evaluation_df[TIME_COLUMN].min()} "
        f"-> {evaluation_df[TIME_COLUMN].max()}"
    )

    return train_df, calibration_df, evaluation_df


# ============================================================
# 7. BUILD HEAVY LABELS
# ============================================================

def build_heavy_dataset(
    train_df,
    calibration_df,
    evaluation_df,
):

    # Stage 2 trains only on actual wet samples.
    train_df = train_df[
        train_df[TARGET_COLUMN] > WET_THRESHOLD
    ].copy()

    calibration_df = calibration_df[
        calibration_df[TARGET_COLUMN] > WET_THRESHOLD
    ].copy()

    evaluation_df = evaluation_df[
        evaluation_df[TARGET_COLUMN] > WET_THRESHOLD
    ].copy()

    # Binary classification target.
    for df in (
        train_df,
        calibration_df,
        evaluation_df,
    ):
        df["heavy_label"] = (
            df[TARGET_COLUMN] >= HEAVY_THRESHOLD
        ).astype("int8")

    # Check training classes.
    if train_df["heavy_label"].nunique() != 2:
        raise ValueError(
            "Training data must contain both heavy and non-heavy samples."
        )

    if calibration_df["heavy_label"].nunique() != 2:
        raise ValueError(
            "2023 calibration data must contain both classes."
        )

    if evaluation_df["heavy_label"].nunique() != 2:
        raise ValueError(
            "2024 evaluation data must contain both classes."
        )

    print("\n" + "=" * 100)
    print("HEAVY LABEL DISTRIBUTION")
    print("=" * 100)

    for name, df in [
        ("TRAIN", train_df),
        ("CALIBRATION", calibration_df),
        ("EVALUATION", evaluation_df),
    ]:

        heavy_count = int(
            (df["heavy_label"] == 1).sum()
        )

        non_heavy_count = int(
            (df["heavy_label"] == 0).sum()
        )

        print(f"\n{name}")
        print(f"Total      : {len(df):,}")
        print(f"Non-heavy  : {non_heavy_count:,}")
        print(f"Heavy      : {heavy_count:,}")
        print(
            f"Heavy rate : "
            f"{heavy_count / len(df):.4%}"
        )

    return (
        train_df,
        calibration_df,
        evaluation_df,
    )


# ============================================================
# 8. PREPARE X / Y
# ============================================================

def prepare_xy(
    train_df,
    calibration_df,
    evaluation_df,
):

    x_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df["heavy_label"].copy()

    x_calibration = calibration_df[
        FEATURE_COLUMNS
    ].copy()

    y_calibration = calibration_df[
        "heavy_label"
    ].copy()

    x_evaluation = evaluation_df[
        FEATURE_COLUMNS
    ].copy()

    y_evaluation = evaluation_df[
        "heavy_label"
    ].copy()

    # Reject non-finite feature values.
    for name, x in [
        ("train", x_train),
        ("calibration", x_calibration),
        ("evaluation", x_evaluation),
    ]:

        values = x.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values detected in {name} features. "
                "Check the existing preprocessing pipeline."
            )

    return {
        "train_x": x_train,
        "train_y": y_train,

        "cal_x": x_calibration,
        "cal_y": y_calibration,

        "eval_x": x_evaluation,
        "eval_y": y_evaluation,

        "evaluation_df": evaluation_df,
    }


# ============================================================
# 9. TRAIN HEAVY DETECTOR
# ============================================================

def train_model(data):

    print("\n" + "=" * 100)
    print("TRAINING HEAVY DETECTOR")
    print("=" * 100)

    model = LGBMClassifier(
        **MODEL_PARAMS
    )

    model.fit(
        data["train_x"],
        data["train_y"],
        eval_X=data["cal_x"],
        eval_y=data["cal_y"],
        eval_metric="binary_logloss",
        callbacks=[
            early_stopping(stopping_rounds=100, verbose=True)
        ],
    )

    print(
        f"\nBest iteration: {model.best_iteration_}"
    )

    return model


# ============================================================
# 10. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    csi = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) > 0
        else 0.0
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "csi": float(csi),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


# ============================================================
# 11. THRESHOLD CALIBRATION - 2023
# ============================================================

def calibrate_threshold(model, data):

    print("\n" + "=" * 100)
    print("THRESHOLD CALIBRATION - 2023")
    print("=" * 100)

    probabilities = model.predict_proba(
        data["cal_x"]
    )[:, 1]

    rows = []

    for threshold in THRESHOLD_GRID:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            data["cal_y"],
            predictions,
        )

        rows.append({
            "threshold": float(threshold),
            **metrics,
        })

    results = pd.DataFrame(rows)

    # Optimize F1.
    # Tie-break by CSI, then precision.
    results = results.sort_values(
        [
            "f1",
            "csi",
            "precision",
            "threshold",
        ],
        ascending=[
            False,
            False,
            False,
            False,
        ],
    ).reset_index(drop=True)

    best_threshold = float(
        results.iloc[0]["threshold"]
    )

    results.to_csv(
        OUTPUT_DIR / "threshold_calibration_2023.csv",
        index=False,
    )

    print(
        results.head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(
        f"\nSelected threshold: {best_threshold:.2f}"
    )

    return best_threshold


# ============================================================
# 12. EVALUATION - 2024
# ============================================================

def evaluate_model(
    model,
    data,
    threshold,
):

    print("\n" + "=" * 100)
    print("HEAVY DETECTOR EVALUATION - 2024")
    print("=" * 100)

    probabilities = model.predict_proba(
        data["eval_x"]
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        data["eval_y"],
        predictions,
    )

    metrics["pr_auc"] = float(
        average_precision_score(
            data["eval_y"],
            probabilities,
        )
    )

    metrics["roc_auc"] = float(
        roc_auc_score(
            data["eval_y"],
            probabilities,
        )
    )

    metrics["brier"] = float(
        brier_score_loss(
            data["eval_y"],
            probabilities,
        )
    )

    for key, value in metrics.items():
        print(f"{key:15s}: {value}")

    # Save predictions.
    prediction_df = data["evaluation_df"].copy()

    prediction_df["heavy_probability"] = probabilities
    prediction_df["heavy_prediction"] = predictions

    prediction_df.to_csv(
        OUTPUT_DIR / "heavy_detector_predictions_2024.csv",
        index=False,
    )

    return metrics


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(model):

    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    print("\n" + "=" * 100)
    print("TOP 20 FEATURE IMPORTANCE")
    print("=" * 100)

    print(
        importance.head(20).to_string(
            index=False,
        )
    )


# ============================================================
# 14. SAVE ARTIFACTS
# ============================================================

def save_artifacts(
    model,
    threshold,
    metrics,
):

    model_path = (
        OUTPUT_DIR / "heavy_detector_lgbm.joblib"
    )

    joblib.dump(
        model,
        model_path,
    )

    config = {
        "experiment": "HEAVY_AWARE",
        "model": "LightGBM Binary Classifier",

        "feature_set": FEATURE_NAME,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,

        "wet_threshold": WET_THRESHOLD,
        "heavy_threshold": HEAVY_THRESHOLD,

        "train_period": "2017-2022",
        "calibration_year": CALIBRATION_YEAR,
        "evaluation_year": EVALUATION_YEAR,

        "probability_threshold": threshold,

        "best_iteration": int(
            model.best_iteration_
            or MODEL_PARAMS["n_estimators"]
        ),

        "model_params": MODEL_PARAMS,
        "evaluation_metrics": metrics,

        "test_csv_loaded": False,
    }

    config_path = (
        OUTPUT_DIR / "heavy_detector_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            config,
            f,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 100)
    print("SAVED ARTIFACTS")
    print("=" * 100)

    print(f"Model  : {model_path}")
    print(f"Config : {config_path}")


# ============================================================
# 15. MAIN
# ============================================================

def main():

    print("\n" + "=" * 110)
    print("STAGE 2 - HEAVY-AWARE EXPERIMENT")
    print("=" * 110)

    print(f"Feature set     : {FEATURE_NAME}")
    print(f"Feature count   : {len(FEATURE_COLUMNS)}")
    print(f"Wet threshold   : {WET_THRESHOLD} mm/h")
    print(f"Heavy threshold : {HEAVY_THRESHOLD} mm/h")

    print("Train           : 2017-2022")
    print("Calibration     : 2023")
    print("Evaluation      : 2024")

    print("Stage 1         : NOT RETRAINED")
    print("Stage 2A         : NOT RETRAINED")
    print("test.csv         : NOT LOADED")

    # 1. Load datasets.
    train_df, validation_df = load_data()

    # 2. Build R18 features.
    train_df, validation_df = prepare_features(
        train_df,
        validation_df,
    )

    # 3. Temporal split.
    train_df, calibration_df, evaluation_df = temporal_split(
        train_df,
        validation_df,
    )

    # 4. Build wet-only binary classification data.
    train_df, calibration_df, evaluation_df = build_heavy_dataset(
        train_df,
        calibration_df,
        evaluation_df,
    )

    # 5. Prepare X/Y.
    data = prepare_xy(
        train_df,
        calibration_df,
        evaluation_df,
    )

    # 6. Train new Heavy Detector only.
    model = train_model(data)

    # 7. Calibrate probability threshold on 2023.
    threshold = calibrate_threshold(
        model,
        data,
    )

    # 8. Evaluate once on 2024.
    metrics = evaluate_model(
        model,
        data,
        threshold,
    )

    # 9. Feature importance.
    save_feature_importance(model)

    # 10. Save artifacts.
    save_artifacts(
        model,
        threshold,
        metrics,
    )

    print("\n" + "=" * 110)
    print("HEAVY-AWARE EXPERIMENT COMPLETED")
    print("=" * 110)

    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print("test.csv was not loaded.")


if __name__ == "__main__":
    main()
