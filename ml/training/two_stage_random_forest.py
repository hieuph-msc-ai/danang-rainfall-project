
"""
TWO-STAGE RAINFALL FORECASTING
Selected experiments: A1 + B0 + C1 + C2 + D1

Stage 1:
    B0 - RandomForestClassifier
    A1 - Threshold optimized by Wet F1 on 2023

Stage 2:
    C1 - Huber GradientBoostingRegressor
         log1p(target), weights (1, 2, 4, 6)

    C2 - Huber GradientBoostingRegressor
         raw target, weights (1, 2, 6, 10)

    D1 - Huber GradientBoostingRegressor
         raw target, weights (1, 2, 5, 8)

Data:
    train.csv      : 2017-2022
    validation.csv : 2023-2024

IMPORTANT:
    - Does NOT load test.csv.
    - target_rain is already next-hour rainfall.
    - Stage 2 trains only on wet samples.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
)

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    RANDOM_FOREST_PARAMS,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

WET_THRESHOLD = 0.1
HEAVY_THRESHOLD = 7.5
VERY_HEAVY_THRESHOLD = 20.0
MODERATE_THRESHOLD = 2.5

# A1 threshold is calibrated on 2023.
# Set to None to calculate it again from 2023.
LOCKED_THRESHOLD = None

OUTPUT_DIR = (
    Path("ml/outputs/random_forest")
    / "selected_methods_a1_b0_c1_c2_d1"
)

MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# Stage 2 model parameters shared by all candidates.
STAGE2_PARAMS = {
    "loss": "huber",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 5,
    "random_state": RANDOM_STATE,
}

# Weights are ordered:
# Light, Moderate, Heavy, Very Heavy.
STAGE2_CONFIGS = {
    "C1": {
        "weights": (1.0, 2.0, 4.0, 6.0),
        "log_transform": True,
    },
    "C2": {
        "weights": (1.0, 2.0, 6.0, 10.0),
        "log_transform": False,
    },
    "D1": {
        "weights": (1.0, 2.0, 5.0, 8.0),
        "log_transform": False,
    },
}


# ============================================================
# 2. DATA LOADING
# ============================================================

def load_datasets():
    """
    Load train.csv and validation.csv only.

    test.csv is intentionally not loaded.
    """

    train_path = Path(DATASET_OUTPUT_DIR) / "train.csv"
    validation_path = Path(DATASET_OUTPUT_DIR) / "validation.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing file: {train_path}")

    if not validation_path.exists():
        raise FileNotFoundError(f"Missing file: {validation_path}")

    print("\nLoading training and validation datasets...")

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    for df in (train_df, validation_df):
        df[TIME_COLUMN] = pd.to_datetime(
            df[TIME_COLUMN],
            errors="coerce",
            utc=True,
        )

        # Convert to Vietnam local timezone.
        df[TIME_COLUMN] = (
            df[TIME_COLUMN]
            .dt.tz_convert("Asia/Ho_Chi_Minh")
        )

        df.sort_values(TIME_COLUMN, inplace=True)
        df.reset_index(drop=True, inplace=True)

    required_columns = (
        list(FEATURE_COLUMNS)
        + [TARGET_COLUMN, TIME_COLUMN]
    )

    for name, df in [
        ("train", train_df),
        ("validation", validation_df),
    ]:
        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name}.csv is missing columns: {missing}"
            )

        if df[required_columns].isna().any().any():
            raise ValueError(
                f"{name}.csv contains missing values "
                "in selected features or target."
            )

    # Training: 2017-2022.
    # Validation: 2023-2024.
    train_df = train_df[
        train_df[TIME_COLUMN].dt.year <= 2022
    ].copy()

    validation_df = validation_df[
        validation_df[TIME_COLUMN].dt.year.isin([2023, 2024])
    ].copy()

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if validation_df.empty:
        raise ValueError("Validation dataset is empty.")

    print(f"Train rows       : {len(train_df):,}")
    print(f"Validation rows  : {len(validation_df):,}")
    print("Test.csv         : NOT LOADED")

    return train_df, validation_df


# ============================================================
# 3. DATA SPLITTING
# ============================================================

def split_validation_by_year(validation_df):

    calibration_df = validation_df[
        validation_df[TIME_COLUMN].dt.year == 2023
    ].copy()

    evaluation_df = validation_df[
        validation_df[TIME_COLUMN].dt.year == 2024
    ].copy()

    if calibration_df.empty:
        raise ValueError("No validation data for 2023.")

    if evaluation_df.empty:
        raise ValueError("No validation data for 2024.")

    print("\nValidation split:")
    print(f"2023 calibration : {len(calibration_df):,}")
    print(f"2024 evaluation  : {len(evaluation_df):,}")

    return calibration_df, evaluation_df


# ============================================================
# 4. STAGE 1 - B0 RANDOM FOREST CLASSIFIER
# ============================================================

def get_classifier_params():

    allowed_params = (
        RandomForestClassifier()
        .get_params()
        .keys()
    )

    params = {
        key: value
        for key, value in RANDOM_FOREST_PARAMS.items()
        if key in allowed_params
    }

    params["random_state"] = RANDOM_STATE

    return params


def train_stage1(train_df):

    print("\n" + "=" * 80)
    print("TRAINING STAGE 1 - B0 RANDOM FOREST CLASSIFIER")
    print("=" * 80)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = (
        train_df[TARGET_COLUMN] >= WET_THRESHOLD
    ).astype(int)

    print(f"Training rows : {len(X_train):,}")
    print(f"Dry rows      : {(y_train == 0).sum():,}")
    print(f"Wet rows      : {(y_train == 1).sum():,}")

    model = RandomForestClassifier(
        **get_classifier_params()
    )

    model.fit(X_train, y_train)

    model_path = MODEL_DIR / "stage1_b0_random_forest.joblib"
    joblib.dump(model, model_path)

    print(f"\nSaved Stage 1 model: {model_path}")

    return model


# ============================================================
# 5. A1 - CALIBRATE STAGE 1 THRESHOLD ON 2023
# ============================================================

def calibrate_stage1_threshold(
    stage1_model,
    calibration_df,
):

    if LOCKED_THRESHOLD is not None:
        print(
            "\nUsing locked A1 threshold:",
            LOCKED_THRESHOLD,
        )
        return float(LOCKED_THRESHOLD)

    print("\n" + "=" * 80)
    print("A1 - CALIBRATING THRESHOLD USING 2023 WET F1")
    print("=" * 80)

    X_cal = calibration_df[FEATURE_COLUMNS]

    y_cal = (
        calibration_df[TARGET_COLUMN] >= WET_THRESHOLD
    ).astype(int)

    probabilities = stage1_model.predict_proba(X_cal)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_cal,
        probabilities,
    )

    # precision and recall have one more element than thresholds.
    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = (
        2 * precision * recall
        / (precision + recall + 1e-12)
    )

    best_index = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_index])

    print(f"Best threshold : {best_threshold:.8f}")
    print(f"2023 Wet F1    : {f1_scores[best_index]:.6f}")
    print(f"2023 Precision : {precision[best_index]:.6f}")
    print(f"2023 Recall    : {recall[best_index]:.6f}")

    return best_threshold


# ============================================================
# 6. SAMPLE WEIGHTS FOR STAGE 2
# ============================================================

def build_sample_weights(y, configured_weights):
    """
    Rainfall categories:

    Light       : 0.1 <= rain < 2.5
    Moderate    : 2.5 <= rain < 7.5
    Heavy       : 7.5 <= rain < 20
    Very Heavy  : rain >= 20

    Normalize sample weights to mean = 1.
    """

    y = np.asarray(y, dtype=float)

    light_weight, moderate_weight, heavy_weight, very_heavy_weight = (
        configured_weights
    )

    sample_weights = np.ones(len(y), dtype=float)

    light_mask = (
        (y >= WET_THRESHOLD)
        & (y < MODERATE_THRESHOLD)
    )

    moderate_mask = (
        (y >= MODERATE_THRESHOLD)
        & (y < HEAVY_THRESHOLD)
    )

    heavy_mask = (
        (y >= HEAVY_THRESHOLD)
        & (y < VERY_HEAVY_THRESHOLD)
    )

    very_heavy_mask = y >= VERY_HEAVY_THRESHOLD

    sample_weights[light_mask] = light_weight
    sample_weights[moderate_mask] = moderate_weight
    sample_weights[heavy_mask] = heavy_weight
    sample_weights[very_heavy_mask] = very_heavy_weight

    sample_weights /= sample_weights.mean()

    return sample_weights


# ============================================================
# 7. STAGE 2 - TRAIN C1 / C2 / D1
# ============================================================

def train_stage2_candidate(
    train_df,
    candidate_name,
    candidate_config,
):

    print("\n" + "-" * 80)
    print(f"TRAINING STAGE 2 - {candidate_name}")
    print("-" * 80)

    # Stage 2 uses wet samples only.
    wet_train_df = train_df[
        train_df[TARGET_COLUMN] >= WET_THRESHOLD
    ].copy()

    X_train = wet_train_df[FEATURE_COLUMNS]

    y_raw = wet_train_df[TARGET_COLUMN].to_numpy(
        dtype=float
    )

    sample_weights = build_sample_weights(
        y_raw,
        candidate_config["weights"],
    )

    use_log = candidate_config["log_transform"]

    if use_log:
        y_train = np.log1p(y_raw)
    else:
        y_train = y_raw.copy()

    print(f"Wet training rows : {len(wet_train_df):,}")
    print(f"Log transform     : {use_log}")
    print(f"Configured weights: {candidate_config['weights']}")
    print(f"Mean sample weight: {sample_weights.mean():.6f}")

    model = GradientBoostingRegressor(
        **STAGE2_PARAMS
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
    )

    model_path = (
        MODEL_DIR
        / f"{candidate_name.lower()}_stage2.joblib"
    )

    joblib.dump(model, model_path)

    config_path = (
        MODEL_DIR
        / f"{candidate_name.lower()}_config.json"
    )

    config_to_save = {
        "candidate": candidate_name,
        "weights": list(candidate_config["weights"]),
        "log_transform": use_log,
        "stage2_params": STAGE2_PARAMS,
        "wet_threshold": WET_THRESHOLD,
        "heavy_threshold": HEAVY_THRESHOLD,
        "very_heavy_threshold": VERY_HEAVY_THRESHOLD,
    }

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(
            config_to_save,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"Saved model: {model_path}")

    return model


# ============================================================
# 8. PREDICTION
# ============================================================

def predict_pipeline(
    stage1_model,
    stage2_model,
    df,
    threshold,
    log_transform,
):

    X = df[FEATURE_COLUMNS]

    stage1_probabilities = (
        stage1_model.predict_proba(X)[:, 1]
    )

    predicted_wet = (
        stage1_probabilities >= threshold
    )

    # Stage 2 predicts rainfall amount.
    stage2_predictions = stage2_model.predict(X)

    if log_transform:
        stage2_predictions = np.expm1(
            stage2_predictions
        )

    stage2_predictions = np.maximum(
        stage2_predictions,
        0.0,
    )

    # Dry predictions are set to zero.
    final_predictions = np.where(
        predicted_wet,
        stage2_predictions,
        0.0,
    )

    return (
        final_predictions,
        stage1_probabilities,
        predicted_wet,
    )


# ============================================================
# 9. EVALUATION
# ============================================================

def evaluate_predictions(
    df,
    predictions,
    stage1_probabilities,
    predicted_wet,
    candidate_name,
    dataset_name,
):

    y_true = df[TARGET_COLUMN].to_numpy(dtype=float)

    y_wet_true = (
        y_true >= WET_THRESHOLD
    ).astype(int)

    y_wet_pred = predicted_wet.astype(int)

    y_heavy_true = (
        y_true >= HEAVY_THRESHOLD
    ).astype(int)

    y_heavy_pred = (
        predictions >= HEAVY_THRESHOLD
    ).astype(int)

    mae = mean_absolute_error(
        y_true,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, predictions)
    )

    r2 = r2_score(
        y_true,
        predictions,
    )

    wet_precision = precision_score(
        y_wet_true,
        y_wet_pred,
        zero_division=0,
    )

    wet_recall = recall_score(
        y_wet_true,
        y_wet_pred,
        zero_division=0,
    )

    wet_f1 = f1_score(
        y_wet_true,
        y_wet_pred,
        zero_division=0,
    )

    wet_accuracy = accuracy_score(
        y_wet_true,
        y_wet_pred,
    )

    wet_ap = average_precision_score(
        y_wet_true,
        stage1_probabilities,
    )

    heavy_precision = precision_score(
        y_heavy_true,
        y_heavy_pred,
        zero_division=0,
    )

    heavy_recall = recall_score(
        y_heavy_true,
        y_heavy_pred,
        zero_division=0,
    )

    heavy_f1 = f1_score(
        y_heavy_true,
        y_heavy_pred,
        zero_division=0,
    )

    # Stage 2 conditional regression metrics:
    # evaluate on actual wet samples only.
    actual_wet_mask = y_true >= WET_THRESHOLD

    if actual_wet_mask.any():
        stage2_wet_mae = mean_absolute_error(
            y_true[actual_wet_mask],
            predictions[actual_wet_mask],
        )

        stage2_wet_rmse = np.sqrt(
            mean_squared_error(
                y_true[actual_wet_mask],
                predictions[actual_wet_mask],
            )
        )
    else:
        stage2_wet_mae = np.nan
        stage2_wet_rmse = np.nan

    tp = int(
        np.sum(
            (y_heavy_true == 1)
            & (y_heavy_pred == 1)
        )
    )

    fp = int(
        np.sum(
            (y_heavy_true == 0)
            & (y_heavy_pred == 1)
        )
    )

    fn = int(
        np.sum(
            (y_heavy_true == 1)
            & (y_heavy_pred == 0)
        )
    )

    tn = int(
        np.sum(
            (y_heavy_true == 0)
            & (y_heavy_pred == 0)
        )
    )

    result = {
        "candidate": candidate_name,
        "dataset": dataset_name,
        "rows": len(df),

        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,

        "Wet_Accuracy": wet_accuracy,
        "Wet_Precision": wet_precision,
        "Wet_Recall": wet_recall,
        "Wet_F1": wet_f1,
        "Wet_AP": wet_ap,

        "Heavy_Precision": heavy_precision,
        "Heavy_Recall": heavy_recall,
        "Heavy_F1": heavy_f1,

        "Stage2_Wet_MAE": stage2_wet_mae,
        "Stage2_Wet_RMSE": stage2_wet_rmse,

        "Heavy_TN": tn,
        "Heavy_FP": fp,
        "Heavy_FN": fn,
        "Heavy_TP": tp,
    }

    return result


# ============================================================
# 10. SAVE PREDICTIONS
# ============================================================

def save_predictions(
    df,
    predictions,
    stage1_probabilities,
    predicted_wet,
    candidate_name,
    dataset_name,
):

    output_df = df[
        [TIME_COLUMN, TARGET_COLUMN]
    ].copy()

    output_df["stage1_probability"] = (
        stage1_probabilities
    )

    output_df["stage1_predicted_wet"] = (
        predicted_wet.astype(int)
    )

    output_df["predicted_rain"] = predictions

    output_df["actual_rain_category"] = pd.cut(
        output_df[TARGET_COLUMN],
        bins=[
            -np.inf,
            WET_THRESHOLD,
            MODERATE_THRESHOLD,
            HEAVY_THRESHOLD,
            VERY_HEAVY_THRESHOLD,
            np.inf,
        ],
        labels=[
            "dry",
            "light",
            "moderate",
            "heavy",
            "very_heavy",
        ],
        right=False,
    )

    output_df["predicted_rain_category"] = pd.cut(
        output_df["predicted_rain"],
        bins=[
            -np.inf,
            WET_THRESHOLD,
            MODERATE_THRESHOLD,
            HEAVY_THRESHOLD,
            VERY_HEAVY_THRESHOLD,
            np.inf,
        ],
        labels=[
            "dry",
            "light",
            "moderate",
            "heavy",
            "very_heavy",
        ],
        right=False,
    )

    output_path = (
        PREDICTION_DIR
        / f"{candidate_name.lower()}_{dataset_name.lower()}.csv"
    )

    output_df.to_csv(
        output_path,
        index=False,
    )

    print(f"Saved predictions: {output_path}")


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 80)
    print("TWO-STAGE RAINFALL FORECASTING")
    print("Selected methods: A1 + B0 + C1 + C2 + D1")
    print("=" * 80)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    train_df, validation_df = load_datasets()

    calibration_df, evaluation_df = (
        split_validation_by_year(validation_df)
    )

    # --------------------------------------------------------
    # Stage 1: B0
    # --------------------------------------------------------

    stage1_model = train_stage1(train_df)

    # --------------------------------------------------------
    # A1: threshold calibration on 2023
    # --------------------------------------------------------

    threshold = calibrate_stage1_threshold(
        stage1_model,
        calibration_df,
    )

    threshold_path = OUTPUT_DIR / "a1_threshold.json"

    with open(threshold_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "method": "A1",
                "stage1_model": "B0_RandomForestClassifier",
                "threshold": threshold,
                "calibration_year": 2023,
                "optimization_metric": "Wet_F1",
            },
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Stage 1 evaluation
    # --------------------------------------------------------

    print("\nEvaluating Stage 1 on 2024...")

    X_eval = evaluation_df[FEATURE_COLUMNS]

    y_eval_wet = (
        evaluation_df[TARGET_COLUMN] >= WET_THRESHOLD
    ).astype(int)

    eval_probabilities = (
        stage1_model.predict_proba(X_eval)[:, 1]
    )

    eval_wet_predictions = (
        eval_probabilities >= threshold
    ).astype(int)

    print(
        "2024 Wet Precision:",
        precision_score(
            y_eval_wet,
            eval_wet_predictions,
            zero_division=0,
        ),
    )

    print(
        "2024 Wet Recall:",
        recall_score(
            y_eval_wet,
            eval_wet_predictions,
            zero_division=0,
        ),
    )

    print(
        "2024 Wet F1:",
        f1_score(
            y_eval_wet,
            eval_wet_predictions,
            zero_division=0,
        ),
    )

    # --------------------------------------------------------
    # Stage 2: C1, C2, D1
    # --------------------------------------------------------

    all_results = []

    for candidate_name, candidate_config in (
        STAGE2_CONFIGS.items()
    ):

        stage2_model = train_stage2_candidate(
            train_df,
            candidate_name,
            candidate_config,
        )

        use_log = candidate_config["log_transform"]

        # Evaluate both calibration and evaluation years.
        for dataset_name, current_df in [
            ("2023", calibration_df),
            ("2024", evaluation_df),
        ]:

            (
                predictions,
                stage1_probabilities,
                predicted_wet,
            ) = predict_pipeline(
                stage1_model,
                stage2_model,
                current_df,
                threshold,
                use_log,
            )

            result = evaluate_predictions(
                current_df,
                predictions,
                stage1_probabilities,
                predicted_wet,
                candidate_name,
                dataset_name,
            )

            all_results.append(result)

            save_predictions(
                current_df,
                predictions,
                stage1_probabilities,
                predicted_wet,
                candidate_name,
                dataset_name,
            )

            print("\n" + "-" * 80)
            print(
                f"{candidate_name} - {dataset_name} RESULTS"
            )
            print("-" * 80)

            for key, value in result.items():
                if isinstance(value, float):
                    print(f"{key:25s}: {value:.6f}")
                else:
                    print(f"{key:25s}: {value}")

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary_df = pd.DataFrame(all_results)

    summary_path = OUTPUT_DIR / "final_summary.csv"

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)

    display_columns = [
        "candidate",
        "dataset",
        "MAE",
        "RMSE",
        "R2",
        "Wet_F1",
        "Heavy_Precision",
        "Heavy_Recall",
        "Heavy_F1",
        "Stage2_Wet_MAE",
        "Stage2_Wet_RMSE",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETED")
    print("=" * 80)

    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Summary file    : {summary_path}")
    print(f"A1 threshold    : {threshold:.8f}")
    print("Test.csv        : NOT LOADED")


if __name__ == "__main__":
    main()
