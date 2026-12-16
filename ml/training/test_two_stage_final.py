
"""
FINAL TEST - TWO-STAGE RAINFALL FORECASTING

Stage 1:
    B0 - RandomForestClassifier
    A1 - Fixed threshold: 0.39984977

Stage 2:
    C1 - Huber GBR + log1p(target) + weights (1, 2, 4, 6)
    D1 - Huber GBR + raw target + weights (1, 2, 5, 8)
    C2 - Huber GBR + raw target + weights (1, 2, 6, 10)

IMPORTANT:
    - Only loads saved models.
    - Does NOT train or refit any model.
    - Does NOT tune thresholds.
    - Does NOT modify model parameters.
    - Uses test.csv only for final evaluation.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
)


warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    BASE_DIR
    / "ml"
    / "outputs"
    / "random_forest"
    / "final_stage2_candidates"
)

OUTPUT_DIR = (
    BASE_DIR
    / "ml"
    / "outputs"
    / "random_forest"
    / "final_test_two_stage"
)

TEST_FILE = Path(DATASET_OUTPUT_DIR) / "test.csv"

STAGE1_MODEL_PATH = MODEL_DIR / "shared_stage1_random_forest.joblib"

STAGE1_THRESHOLD = 0.39984977

WET_THRESHOLD = 0.1
HEAVY_THRESHOLD = 7.5
VERY_HEAVY_THRESHOLD = 20.0

LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"

CANDIDATES = {
    "C1": {
        "model_file": "c1_stage2.joblib",
        "log_transform": True,
        "weights": (1, 2, 4, 6),
    },
    "D1": {
        "model_file": "d1_stage2.joblib",
        "log_transform": False,
        "weights": (1, 2, 5, 8),
    },
    "C2": {
        "model_file": "c2_stage2.joblib",
        "log_transform": False,
        "weights": (1, 2, 6, 10),
    },
}


# ============================================================
# 2. DATA LOADING
# ============================================================

def load_test_data():

    print("=" * 100)
    print("LOADING FINAL TEST DATA")
    print("=" * 100)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find test dataset: {TEST_FILE}"
        )

    df = pd.read_csv(TEST_FILE)

    required_columns = (
        list(FEATURE_COLUMNS)
        + [TARGET_COLUMN, TIME_COLUMN]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in test.csv: {missing_columns}"
        )

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        utc=True,
        errors="coerce",
    )

    df[TIME_COLUMN] = df[TIME_COLUMN].dt.tz_convert(
        LOCAL_TIMEZONE
    )

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce",
    )

    df = df.dropna(
        subset=list(FEATURE_COLUMNS)
        + [TARGET_COLUMN, TIME_COLUMN]
    )

    df = df.sort_values(
        TIME_COLUMN
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("test.csv contains no valid rows.")

    # Ensure the test dataset contains only 2025-2026.
    years = set(df[TIME_COLUMN].dt.year.unique())

    if not years.issubset({2025, 2026}):
        raise ValueError(
            f"Unexpected years in test.csv: {sorted(years)}"
        )

    X_test = df[list(FEATURE_COLUMNS)].copy()
    y_test = df[TARGET_COLUMN].to_numpy(dtype=float)

    print(f"Test rows       : {len(df):,}")
    print(f"Number features : {len(FEATURE_COLUMNS)}")
    print(f"Test period     : {df[TIME_COLUMN].min()} -> "
          f"{df[TIME_COLUMN].max()}")
    print(f"Actual wet rows : {(y_test >= WET_THRESHOLD).sum():,}")
    print(f"Actual heavy    : {(y_test >= HEAVY_THRESHOLD).sum():,}")

    return df, X_test, y_test


# ============================================================
# 3. LOAD SAVED MODELS
# ============================================================

def load_saved_models():

    print("\n" + "=" * 100)
    print("LOADING SAVED MODELS")
    print("=" * 100)

    if not STAGE1_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Stage 1 model not found: {STAGE1_MODEL_PATH}"
        )

    stage1_model = joblib.load(STAGE1_MODEL_PATH)

    print("Loaded Stage 1: B0 Random Forest")

    stage2_models = {}

    for name, config in CANDIDATES.items():

        model_path = MODEL_DIR / config["model_file"]

        if not model_path.exists():
            raise FileNotFoundError(
                f"{name} model not found: {model_path}"
            )

        stage2_models[name] = joblib.load(model_path)

        print(f"Loaded Stage 2: {name}")

    return stage1_model, stage2_models


# ============================================================
# 4. STAGE 1 PREDICTION
# ============================================================

def predict_stage1(stage1_model, X_test):

    print("\n" + "=" * 100)
    print("STAGE 1 - B0 RANDOM FOREST")
    print("=" * 100)

    classes = list(stage1_model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Stage 1 model does not contain wet class 1."
        )

    wet_class_index = classes.index(1)

    wet_probability = stage1_model.predict_proba(
        X_test
    )[:, wet_class_index]

    predicted_wet = (
        wet_probability >= STAGE1_THRESHOLD
    ).astype(int)

    print(f"Fixed threshold : {STAGE1_THRESHOLD}")
    print(f"Predicted wet   : {predicted_wet.sum():,}")
    print(f"Predicted dry   : {(predicted_wet == 0).sum():,}")

    return wet_probability, predicted_wet


# ============================================================
# 5. STAGE 2 PREDICTION
# ============================================================

def predict_stage2(
    model,
    X_test,
    log_transform,
):

    # Predict rainfall amount for every test row.
    prediction = model.predict(X_test)

    prediction = np.asarray(
        prediction,
        dtype=float,
    )

    # C1 was trained on log1p(target).
    if log_transform:
        prediction = np.expm1(prediction)

    # Rainfall cannot be negative.
    prediction = np.clip(
        prediction,
        a_min=0.0,
        a_max=None,
    )

    return prediction


# ============================================================
# 6. EVALUATION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    wet_probability,
    predicted_wet,
    stage2_prediction,
):

    actual_wet = (
        y_true >= WET_THRESHOLD
    ).astype(int)

    actual_heavy = (
        y_true >= HEAVY_THRESHOLD
    ).astype(int)

    # Full two-stage pipeline prediction.
    # If Stage 1 predicts dry, final rainfall = 0.
    final_prediction = np.where(
        predicted_wet == 1,
        stage2_prediction,
        0.0,
    )

    predicted_heavy = (
        final_prediction >= HEAVY_THRESHOLD
    ).astype(int)

    # Regression metrics across all test rows.
    mae = mean_absolute_error(
        y_true,
        final_prediction,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            final_prediction,
        )
    )

    r2 = r2_score(
        y_true,
        final_prediction,
    )

    # Stage 1 classification metrics.
    wet_precision = precision_score(
        actual_wet,
        predicted_wet,
        zero_division=0,
    )

    wet_recall = recall_score(
        actual_wet,
        predicted_wet,
        zero_division=0,
    )

    wet_f1 = f1_score(
        actual_wet,
        predicted_wet,
        zero_division=0,
    )

    wet_ap = average_precision_score(
        actual_wet,
        wet_probability,
    )

    # Heavy rain detection metrics.
    heavy_precision = precision_score(
        actual_heavy,
        predicted_heavy,
        zero_division=0,
    )

    heavy_recall = recall_score(
        actual_heavy,
        predicted_heavy,
        zero_division=0,
    )

    heavy_f1 = f1_score(
        actual_heavy,
        predicted_heavy,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        actual_heavy,
        predicted_heavy,
        labels=[0, 1],
    ).ravel()

    # Stage 2 regression performance on actual wet rows.
    actual_wet_mask = (
        y_true >= WET_THRESHOLD
    )

    if actual_wet_mask.any():

        stage2_wet_mae = mean_absolute_error(
            y_true[actual_wet_mask],
            stage2_prediction[actual_wet_mask],
        )

        stage2_wet_rmse = np.sqrt(
            mean_squared_error(
                y_true[actual_wet_mask],
                stage2_prediction[actual_wet_mask],
            )
        )

    else:
        stage2_wet_mae = np.nan
        stage2_wet_rmse = np.nan

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,

        "Wet_Precision": wet_precision,
        "Wet_Recall": wet_recall,
        "Wet_F1": wet_f1,
        "Wet_AP": wet_ap,

        "Heavy_Precision": heavy_precision,
        "Heavy_Recall": heavy_recall,
        "Heavy_F1": heavy_f1,

        "Stage2_Wet_MAE": stage2_wet_mae,
        "Stage2_Wet_RMSE": stage2_wet_rmse,

        "Heavy_TN": int(tn),
        "Heavy_FP": int(fp),
        "Heavy_FN": int(fn),
        "Heavy_TP": int(tp),

        "Actual_Wet_Count": int(actual_wet.sum()),
        "Predicted_Wet_Count": int(predicted_wet.sum()),

        "Actual_Heavy_Count": int(actual_heavy.sum()),
        "Predicted_Heavy_Count": int(predicted_heavy.sum()),
    }

    return metrics, final_prediction, predicted_heavy


# ============================================================
# 7. SAVE PREDICTIONS
# ============================================================

def save_predictions(
    df,
    y_true,
    wet_probability,
    predicted_wet,
    stage2_prediction,
    final_prediction,
    predicted_heavy,
    candidate_name,
):

    output = pd.DataFrame()

    output[TIME_COLUMN] = df[TIME_COLUMN]

    if "location_id" in df.columns:
        output["location_id"] = df["location_id"]

    if "location_name" in df.columns:
        output["location_name"] = df["location_name"]

    output["actual_rain"] = y_true
    output["wet_probability"] = wet_probability
    output["predicted_wet"] = predicted_wet

    output["stage2_prediction_mm"] = stage2_prediction
    output["predicted_rain"] = final_prediction

    output["actual_wet"] = (
        y_true >= WET_THRESHOLD
    ).astype(int)

    output["actual_heavy"] = (
        y_true >= HEAVY_THRESHOLD
    ).astype(int)

    output["predicted_heavy"] = predicted_heavy

    output.to_csv(
        OUTPUT_DIR / f"{candidate_name}_test_predictions.csv",
        index=False,
    )


# ============================================================
# 8. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 100)
    print("FINAL TWO-STAGE MODEL EVALUATION")
    print("=" * 100)

    print("Stage 1       : B0 Random Forest")
    print(f"Threshold     : {STAGE1_THRESHOLD}")
    print("Stage 2       : C1 / D1 / C2")
    print("Training      : DISABLED")
    print("Tuning        : DISABLED")
    print("Test dataset  : test.csv (2025-2026)")

    # Load test dataset.
    df, X_test, y_test = load_test_data()

    # Load saved models.
    stage1_model, stage2_models = load_saved_models()

    # Stage 1 prediction is shared across all candidates.
    wet_probability, predicted_wet = predict_stage1(
        stage1_model,
        X_test,
    )

    all_results = []

    # Evaluate each Stage 2 candidate.
    for candidate_name, config in CANDIDATES.items():

        print("\n" + "=" * 100)
        print(f"EVALUATING {candidate_name}")
        print("=" * 100)

        stage2_prediction = predict_stage2(
            model=stage2_models[candidate_name],
            X_test=X_test,
            log_transform=config["log_transform"],
        )

        metrics, final_prediction, predicted_heavy = (
            calculate_metrics(
                y_true=y_test,
                y_pred=final_prediction_placeholder(y_test),
                wet_probability=wet_probability,
                predicted_wet=predicted_wet,
                stage2_prediction=stage2_prediction,
            )
        )

        save_predictions(
            df=df,
            y_true=y_test,
            wet_probability=wet_probability,
            predicted_wet=predicted_wet,
            stage2_prediction=stage2_prediction,
            final_prediction=final_prediction,
            predicted_heavy=predicted_heavy,
            candidate_name=candidate_name,
        )

        metrics["Model"] = candidate_name
        metrics["Stage1"] = "B0_RF"
        metrics["Stage1_Threshold"] = STAGE1_THRESHOLD
        metrics["Stage2_Weights"] = str(config["weights"])
        metrics["Log_Transform"] = config["log_transform"]

        all_results.append(metrics)

        print(f"MAE          : {metrics['MAE']:.6f}")
        print(f"RMSE         : {metrics['RMSE']:.6f}")
        print(f"R2           : {metrics['R2']:.6f}")
        print(f"Wet F1       : {metrics['Wet_F1']:.6f}")
        print(f"Wet AP       : {metrics['Wet_AP']:.6f}")
        print(f"Heavy P      : {metrics['Heavy_Precision']:.6f}")
        print(f"Heavy R      : {metrics['Heavy_Recall']:.6f}")
        print(f"Heavy F1     : {metrics['Heavy_F1']:.6f}")

    # Summary.
    summary = pd.DataFrame(all_results)

    preferred_columns = [
        "Model",
        "MAE",
        "RMSE",
        "R2",
        "Wet_Precision",
        "Wet_Recall",
        "Wet_F1",
        "Wet_AP",
        "Heavy_Precision",
        "Heavy_Recall",
        "Heavy_F1",
        "Stage2_Wet_MAE",
        "Stage2_Wet_RMSE",
        "Heavy_TN",
        "Heavy_FP",
        "Heavy_FN",
        "Heavy_TP",
        "Actual_Wet_Count",
        "Predicted_Wet_Count",
        "Actual_Heavy_Count",
        "Predicted_Heavy_Count",
        "Stage1",
        "Stage1_Threshold",
        "Stage2_Weights",
        "Log_Transform",
    ]

    summary = summary[preferred_columns]

    summary.to_csv(
        OUTPUT_DIR / "final_test_summary.csv",
        index=False,
    )

    # Save evaluation configuration.
    evaluation_config = {
        "stage1": "B0 RandomForestClassifier",
        "stage1_threshold": STAGE1_THRESHOLD,
        "wet_threshold": WET_THRESHOLD,
        "heavy_threshold": HEAVY_THRESHOLD,
        "very_heavy_threshold": VERY_HEAVY_THRESHOLD,
        "test_file": str(TEST_FILE),
        "candidates": CANDIDATES,
        "training_performed": False,
        "threshold_tuning_performed": False,
    }

    with open(
        OUTPUT_DIR / "evaluation_config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            evaluation_config,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 100)
    print("FINAL TEST SUMMARY")
    print("=" * 100)

    print(
        summary[
            [
                "Model",
                "MAE",
                "RMSE",
                "R2",
                "Wet_F1",
                "Heavy_Precision",
                "Heavy_Recall",
                "Heavy_F1",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("EVALUATION COMPLETED")
    print("=" * 100)

    print(f"Output directory: {OUTPUT_DIR}")


# ============================================================
# 9. ENTRY POINT
# ============================================================

def final_prediction_placeholder(y_true):
    """
    This function only provides a temporary zero array
    for the unused y_pred argument in calculate_metrics.
    """
    return np.zeros_like(y_true, dtype=float)


if __name__ == "__main__":
    main()
