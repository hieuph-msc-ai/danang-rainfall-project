
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from ml.training import selected_models as sm
from ml.config import (
    TARGET_COLUMN,
    TIME_COLUMN,
    RAIN_THRESHOLD as WET_THRESHOLD,
    ALL_FEATURE_COLUMNS
)


# ============================================================
# 1. FROZEN CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT / "ml/outputs/datasets/test.csv"

STAGE1_PATH = (
    ROOT
    / "ml/outputs/rainfall/stage1_wet_classification/"
      "wet_lgbm.joblib"
)

STAGE2_PATH = (
    ROOT
    / "ml/outputs/rainfall/stage2_rainfall_regression/"
      "lgbm_gamma_weighted_log1p_model.joblib"
)

OUTPUT_DIR = (
    ROOT / "ml/outputs/rainfall/final_test_evaluation"
)

STAGE1_THRESHOLD = 0.38
HEAVY_THRESHOLD = 7.5
VERY_HEAVY_THRESHOLD = 20.0

# ============================================================
# 2. ARTIFACT HELPERS
# ============================================================

def extract_stage2_model(artifact):
    """
    Extract regressor from Stage 2 artifact.

    Supports:
    - Direct model
    - Dictionary containing model/regressor
    - Nested dictionaries
    """

    if isinstance(artifact, dict):

        preferred_keys = [
            "model",
            "regressor",
            "estimator",
            "rainfall_model",
            "stage2_model",
        ]

        for key in preferred_keys:
            if key in artifact:
                candidate = artifact[key]

                if hasattr(candidate, "predict"):
                    return candidate

                if isinstance(candidate, dict):
                    try:
                        return extract_stage2_model(candidate)
                    except ValueError:
                        pass

        for value in artifact.values():
            if isinstance(value, dict):
                try:
                    return extract_stage2_model(value)
                except ValueError:
                    pass

            elif hasattr(value, "predict"):
                return value

        raise ValueError(
            "Không tìm thấy regression model trong Stage 2 artifact. "
            f"Available keys: {list(artifact.keys())}"
        )

    if hasattr(artifact, "predict"):
        return artifact

    raise ValueError(
        f"Stage 2 artifact không phải model hợp lệ: {type(artifact)}"
    )


def validate_model_features(model, expected_features, model_name):
    """
    Validate feature count and names when available.
    """

    expected_features = list(expected_features)

    if hasattr(model, "n_features_in_"):
        actual_count = int(model.n_features_in_)

        if actual_count != len(expected_features):
            raise ValueError(
                f"{model_name}: feature count mismatch. "
                f"Model={actual_count}, "
                f"Expected={len(expected_features)}"
            )

    model_feature_names = None

    if hasattr(model, "feature_name_"):
        model_feature_names = list(model.feature_name_)

    elif hasattr(model, "booster_"):
        model_feature_names = list(
            model.booster_.feature_name()
        )

    if model_feature_names:
        if model_feature_names != expected_features:
            raise ValueError(
                f"{model_name}: feature names/order mismatch.\n"
                f"Model: {model_feature_names}\n"
                f"Expected: {expected_features}"
            )


def check_features(df, features, model_name):
    missing = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{model_name} thiếu {len(missing)} features:\n"
            f"{missing}"
        )

    X = df.loc[:, features].copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().any().any():
        missing_summary = X.isna().sum()
        missing_summary = missing_summary[
            missing_summary > 0
        ]

        raise ValueError(
            f"{model_name} có missing values:\n"
            f"{missing_summary.to_string()}"
        )

    return X.astype(np.float32)


# ============================================================
# 3. METRIC HELPERS
# ============================================================

def intensity_group(value):

    if value < WET_THRESHOLD:
        return "No rain"

    if value < 2.5:
        return "Light"

    if value < HEAVY_THRESHOLD:
        return "Moderate"

    if value < VERY_HEAVY_THRESHOLD:
        return "Heavy"

    return "Very Heavy"


def regression_metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) == 0:
        return {
            "count": 0,
            "MAE": None,
            "RMSE": None,
            "R2": None,
            "Bias": None,
        }

    result = {
        "count": int(len(y_true)),
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "Bias": float(
            np.mean(y_pred - y_true)
        ),
    }

    result["R2"] = (
        float(r2_score(y_true, y_pred))
        if len(y_true) >= 2
        else None
    )

    return result


def grouped_regression_metrics(
    df,
    group_column,
    y_true_column,
    y_pred_column,
):
    rows = []

    for group_value, group in df.groupby(
        group_column,
        dropna=False
    ):
        metrics = regression_metrics(
            group[y_true_column],
            group[y_pred_column],
        )

        rows.append({
            group_column: group_value,
            **metrics,
        })

    return pd.DataFrame(rows)


# ============================================================
# 4. LOAD TEST DATA
# ============================================================

def load_test_data():

    print("\n[1/8] Loading final test dataset...")

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy test CSV: {TEST_PATH}"
        )

    df = pd.read_csv(TEST_PATH)

    required_columns = [
        TARGET_COLUMN,
        TIME_COLUMN,
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Test CSV thiếu columns: {missing}"
        )

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="coerce",
    )

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce",
    )

    df = df.dropna(
        subset=[TIME_COLUMN, TARGET_COLUMN]
    ).copy()

    # Only final test period: 2025–2026.
    df = df[
        df[TIME_COLUMN].dt.year.between(2025, 2026)
    ].copy()

    if df.empty:
        raise ValueError(
            "Không có dữ liệu thuộc giai đoạn 2025–2026."
        )

    df = df.sort_values(
        TIME_COLUMN
    ).reset_index(drop=True)

    if (df[TARGET_COLUMN] < 0).any():
        raise ValueError(
            "Phát hiện target_rain âm trong test dataset."
        )

    print(f"Rows: {len(df):,}")
    print(f"Start: {df[TIME_COLUMN].min()}")
    print(f"End  : {df[TIME_COLUMN].max()}")

    return df


# ============================================================
# 5. LOAD FROZEN MODELS
# ============================================================

def load_frozen_models():

    print("\n[2/8] Loading frozen models...")

    if not STAGE1_PATH.exists():
        raise FileNotFoundError(STAGE1_PATH)

    if not STAGE2_PATH.exists():
        raise FileNotFoundError(STAGE2_PATH)

    # Stage 1 artifact is a dictionary.
    stage1_artifact = joblib.load(STAGE1_PATH)

    if not isinstance(stage1_artifact, dict):
        raise TypeError(
            "Stage 1 artifact không có cấu trúc dictionary "
            "như artifact đã kiểm tra."
        )

    required_keys = [
        "model",
        "feature_columns",
        "n_features",
        "classification_threshold",
    ]

    missing_keys = [
        key for key in required_keys
        if key not in stage1_artifact
    ]

    if missing_keys:
        raise ValueError(
            f"Stage 1 artifact thiếu keys: {missing_keys}"
        )

    stage1_model = stage1_artifact["model"]

    stage1_features = list(
        stage1_artifact["feature_columns"]
    )

    if len(stage1_features) != int(
        stage1_artifact["n_features"]
    ):
        raise ValueError(
            "Stage 1 artifact feature count không nhất quán."
        )

    saved_threshold = float(
        stage1_artifact["classification_threshold"]
    )

    if not np.isclose(
        saved_threshold,
        STAGE1_THRESHOLD,
    ):
        raise ValueError(
            f"Stage 1 threshold mismatch: "
            f"artifact={saved_threshold}, "
            f"frozen={STAGE1_THRESHOLD}"
        )

    validate_model_features(
        stage1_model,
        stage1_features,
        "Stage 1",
    )

    # Stage 2 artifact may be a model or dictionary.
    stage2_artifact = joblib.load(STAGE2_PATH)

    stage2_model = extract_stage2_model(
        stage2_artifact
    )

    validate_model_features(
        stage2_model,
        ALL_FEATURE_COLUMNS,
        "Stage 2",
    )

    if len(ALL_FEATURE_COLUMNS) != 52:
        raise ValueError(
            f"Stage 2 phải có 52 features, "
            f"hiện tại có {len(ALL_FEATURE_COLUMNS)}."
        )

    print(f"Stage 1 model: {type(stage1_model)}")
    print(f"Stage 1 features: {len(stage1_features)}")
    print(f"Stage 1 threshold: {saved_threshold}")

    print(f"Stage 2 model: {type(stage2_model)}")
    print(f"Stage 2 features: {len(ALL_FEATURE_COLUMNS)}")

    return (
        stage1_model,
        stage1_features,
        stage2_model,
    )


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

def prepare_test_features(test_df):

    print("\n[3/8] Building test features...")

    # Reuse the same feature engineering function
    # used by the test pipeline.
    test_features = sm.add_features(
        test_df.copy(),
        "final_test",
    )

    if test_features is None:
        raise ValueError(
            "sm.add_features() returned None."
        )

    test_features = test_features.reset_index(
        drop=True
    )

    return test_features


# ============================================================
# 7. STAGE 1 + STAGE 2 INFERENCE
# ============================================================

def run_inference(
    df,
    stage1_model,
    stage1_features,
    stage2_model,
):

    print("\n[4/8] Running Stage 1 wet classifier...")

    X_stage1 = check_features(
        df,
        stage1_features,
        "Stage 1",
    )

    wet_probability = stage1_model.predict_proba(
        X_stage1
    )[:, 1]

    predicted_wet = (
        wet_probability >= STAGE1_THRESHOLD
    ).astype(np.int8)

    print("Stage 1 completed.")

    print("\n[5/8] Running Stage 2 regressor...")

    X_stage2 = check_features(
        df,
        ALL_FEATURE_COLUMNS,
        "Stage 2",
    )

    # Stage 2 predicts log1p(target_rain).
    predicted_log_amount = stage2_model.predict(
        X_stage2
    )

    predicted_log_amount = np.asarray(
        predicted_log_amount,
        dtype=float,
    )

    if not np.isfinite(predicted_log_amount).all():
        raise ValueError(
            "Stage 2 tạo ra NaN hoặc Inf predictions."
        )

    # Inverse log1p exactly once.
    predicted_amount = np.maximum(
        np.expm1(predicted_log_amount),
        0.0,
    )

    print("Stage 2 completed.")

    # Integrated Stage 1 + Stage 2.
    final_prediction = np.where(
        predicted_wet == 1,
        predicted_amount,
        0.0,
    )

    return (
        wet_probability,
        predicted_wet,
        predicted_amount,
        final_prediction,
    )


# ============================================================
# 8. EVALUATION
# ============================================================

def evaluate_results(
    df,
    wet_probability,
    predicted_wet,
    predicted_amount,
    final_prediction,
):

    print("\n[6/8] Calculating final metrics...")

    result = df.copy()

    y_true = result[TARGET_COLUMN].to_numpy(
        dtype=float
    )

    actual_wet = (
        y_true > WET_THRESHOLD
    ).astype(np.int8)

    result["actual_rain"] = y_true
    result["stage1_wet_probability"] = wet_probability
    result["actual_wet"] = actual_wet
    result["predicted_wet"] = predicted_wet

    result["stage2_amount_prediction"] = (
        predicted_amount
    )

    result["final_prediction"] = final_prediction

    result["prediction_error"] = (
        final_prediction - y_true
    )

    result["absolute_error"] = np.abs(
        result["prediction_error"]
    )

    result["actual_intensity"] = [
        intensity_group(value)
        for value in y_true
    ]

    result["predicted_intensity"] = [
        intensity_group(value)
        for value in final_prediction
    ]

    # --------------------------------------------------------
    # Overall integrated regression metrics
    # --------------------------------------------------------

    overall = regression_metrics(
        y_true,
        final_prediction,
    )

    # --------------------------------------------------------
    # Stage 1 classification metrics
    # --------------------------------------------------------

    tn, fp, fn, tp = confusion_matrix(
        actual_wet,
        predicted_wet,
        labels=[0, 1],
    ).ravel()

    overall.update({
        "Wet_Precision": float(
            precision_score(
                actual_wet,
                predicted_wet,
                zero_division=0,
            )
        ),
        "Wet_Recall": float(
            recall_score(
                actual_wet,
                predicted_wet,
                zero_division=0,
            )
        ),
        "Wet_F1": float(
            f1_score(
                actual_wet,
                predicted_wet,
                zero_division=0,
            )
        ),
        "Wet_TN": int(tn),
        "Wet_FP": int(fp),
        "Wet_FN": int(fn),
        "Wet_TP": int(tp),
        "Stage1_Threshold": STAGE1_THRESHOLD,
        "Wet_Threshold_mm_h": WET_THRESHOLD,
    })

    # --------------------------------------------------------
    # Conditional Stage 2 metrics: actual wet samples only
    # --------------------------------------------------------

    wet_mask = y_true > WET_THRESHOLD

    conditional_metrics = regression_metrics(
        y_true[wet_mask],
        predicted_amount[wet_mask],
    )

    # --------------------------------------------------------
    # Metrics by actual rainfall intensity
    # --------------------------------------------------------

    result["intensity_group"] = result[
        "actual_intensity"
    ]

    intensity_rows = []

    intensity_order = [
        "Light",
        "Moderate",
        "Heavy",
        "Very Heavy",
    ]

    for intensity in intensity_order:

        subset = result[
            result["intensity_group"] == intensity
        ]

        metrics = regression_metrics(
            subset["actual_rain"],
            subset["final_prediction"],
        )

        intensity_rows.append({
            "intensity": intensity,
            **metrics,
        })

    intensity_metrics = pd.DataFrame(
        intensity_rows
    )

    # --------------------------------------------------------
    # Metrics by grid
    # --------------------------------------------------------

    grid_column = None

    for candidate in [
        "grid_id",
        "location_id",
        "grid",
        "location",
    ]:
        if candidate in result.columns:
            grid_column = candidate
            break

    if grid_column is not None:

        grid_metrics = grouped_regression_metrics(
            result,
            grid_column,
            "actual_rain",
            "final_prediction",
        )

    else:
        grid_metrics = pd.DataFrame()

        warnings.warn(
            "Không tìm thấy grid_id/location_id/grid/location. "
            "Bỏ qua báo cáo theo grid."
        )

    # --------------------------------------------------------
    # Metrics by month
    # --------------------------------------------------------

    result["year_month"] = (
        result[TIME_COLUMN]
        .dt.to_period("M")
        .astype(str)
    )

    monthly_metrics = grouped_regression_metrics(
        result,
        "year_month",
        "actual_rain",
        "final_prediction",
    )

    # --------------------------------------------------------
    # Metrics by year
    # --------------------------------------------------------

    result["year"] = result[TIME_COLUMN].dt.year

    yearly_metrics = grouped_regression_metrics(
        result,
        "year",
        "actual_rain",
        "final_prediction",
    )

    # --------------------------------------------------------
    # Save all outputs
    # --------------------------------------------------------

    print("\n[7/8] Saving evaluation outputs...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    prediction_path = (
        OUTPUT_DIR / "final_test_predictions.csv"
    )

    if prediction_path.exists():
        raise FileExistsError(
            f"Kết quả final test đã tồn tại: {prediction_path}\n"
            "Không ghi đè hoặc chạy lại đánh giá."
        )

    result.to_csv(
        prediction_path,
        index=False,
    )

    with open(
        OUTPUT_DIR / "overall_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            overall,
            f,
            indent=4,
            ensure_ascii=False,
        )

    with open(
        OUTPUT_DIR / "stage2_conditional_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            conditional_metrics,
            f,
            indent=4,
            ensure_ascii=False,
        )

    intensity_metrics.to_csv(
        OUTPUT_DIR / "metrics_by_intensity.csv",
        index=False,
    )

    if not grid_metrics.empty:
        grid_metrics.to_csv(
            OUTPUT_DIR / "metrics_by_grid.csv",
            index=False,
        )

    monthly_metrics.to_csv(
        OUTPUT_DIR / "metrics_by_month.csv",
        index=False,
    )

    yearly_metrics.to_csv(
        OUTPUT_DIR / "metrics_by_year.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("FINAL TEST RESULTS | 2025–2026")
    print("=" * 90)

    print("\nOVERALL INTEGRATED METRICS")

    for key, value in overall.items():

        if isinstance(value, float):
            print(f"{key:<28}: {value:.6f}")
        else:
            print(f"{key:<28}: {value}")

    print("\nSTAGE 2 CONDITIONAL METRICS | ACTUAL WET ONLY")

    for key, value in conditional_metrics.items():

        if isinstance(value, float):
            print(f"{key:<28}: {value:.6f}")
        else:
            print(f"{key:<28}: {value}")

    print("\nMETRICS BY RAINFALL INTENSITY")
    print(intensity_metrics.to_string(index=False))

    if not grid_metrics.empty:
        print("\nMETRICS BY GRID")
        print(grid_metrics.to_string(index=False))

    print("\nMETRICS BY YEAR")
    print(yearly_metrics.to_string(index=False))

    print("\nMETRICS BY MONTH")
    print(monthly_metrics.to_string(index=False))

    print("\nSaved outputs:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"- {path}")

    return overall


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("FINAL TEST EVALUATION")
    print("Frozen Stage 1 + Stage 2")
    print("=" * 90)

    # 1. Load test only.
    test_raw = load_test_data()

    # 2. Load frozen models.
    (
        stage1_model,
        stage1_features,
        stage2_model,
    ) = load_frozen_models()

    # 3. Build features using existing pipeline.
    test_df = prepare_test_features(test_raw)

    # 4. Ensure target and timestamp are retained.
    for column in [TARGET_COLUMN, TIME_COLUMN]:

        if column not in test_df.columns:
            raise ValueError(
                f"Feature engineering làm mất cột {column}."
            )

    # 5. Run inference.
    (
        wet_probability,
        predicted_wet,
        predicted_amount,
        final_prediction,
    ) = run_inference(
        test_df,
        stage1_model,
        stage1_features,
        stage2_model,
    )

    # 6. Evaluate and save.
    evaluate_results(
        test_df,
        wet_probability,
        predicted_wet,
        predicted_amount,
        final_prediction,
    )

    print("\n" + "=" * 90)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
