"""Train a two-stage XGBoost model on the six unique weather grids.

Run from the project root with ``python -m ml.training.xgboost_unique_grids``.
The input is read from PostgreSQL; outputs are written below ml/outputs/xgboost/.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
)
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from xgboost import XGBClassifier, XGBRegressor

from analysis.config import WEATHER_MODEL
from app.database.connection import engine
from ml.config import BASE_DIR
from sqlalchemy import text


OUTPUT_DIR = BASE_DIR / "ml" / "outputs" / "xgboost" / "unique_grids"
LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"
TRAIN_END = pd.Timestamp("2025-01-01", tz=LOCAL_TIMEZONE)
VALIDATION_END = pd.Timestamp("2026-01-01", tz=LOCAL_TIMEZONE)
RAIN_THRESHOLD = 0.0
CLASSIFICATION_THRESHOLD = 0.5
SELECTED_FEATURE_COUNT = 15

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "rain",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover",
    "wind_direction_sin",
    "wind_direction_cos",
    "dew_point_2m",
    "vapour_pressure_deficit",
    "pressure_msl",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "wind_speed_100m",
    "wind_direction_100m_sin",
    "wind_direction_100m_cos",
    "wind_gusts_10m",
]


def load_unique_grid_data() -> pd.DataFrame:
    """Fetch configured-model observations, coalescing locations on the same grid."""
    query = text("""
        SELECT l.name AS location_name,
               l.grid_latitude,
               l.grid_longitude,
               w.datetime,
               w.temperature_2m,
               w.relative_humidity_2m,
               w.rain,
               w.precipitation,
               w.wind_speed_10m,
               w.wind_direction_10m,
               w.cloud_cover,
               w.surface_pressure,
               w.dew_point_2m,
               w.vapour_pressure_deficit,
               w.pressure_msl,
               w.cloud_cover_low,
               w.cloud_cover_mid,
               w.cloud_cover_high,
               w.wind_speed_100m,
               w.wind_direction_100m,
               w.wind_gusts_10m
        FROM weather_data AS w
        JOIN locations AS l ON l.id = w.location_id
        WHERE w.model = :model
          AND l.grid_latitude IS NOT NULL
          AND l.grid_longitude IS NOT NULL
        ORDER BY w.datetime, l.grid_latitude, l.grid_longitude, l.name
    """)
    with engine.connect() as connection:
        frame = pd.read_sql(query, connection, params={"model": WEATHER_MODEL})
    if frame.empty:
        raise ValueError(f"No weather data found for model={WEATHER_MODEL!r}.")

    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True).dt.tz_convert(
        LOCAL_TIMEZONE
    )
    # Open-Meteo grid coordinates represent the forecast cell. Rounding to 5
    # decimal places avoids floating-point representation differences only.
    frame["grid_latitude"] = frame["grid_latitude"].round(5)
    frame["grid_longitude"] = frame["grid_longitude"].round(5)
    frame["grid_id"] = (
        frame["grid_latitude"].astype(str)
        + ","
        + frame["grid_longitude"].astype(str)
    )
    for height in ("10m", "100m"):
        angle = np.radians(frame[f"wind_direction_{height}"])
        prefix = "wind_direction" if height == "10m" else f"wind_direction_{height}"
        frame[f"{prefix}_sin"] = np.sin(angle)
        frame[f"{prefix}_cos"] = np.cos(angle)

    input_locations = frame.groupby("grid_id")["location_name"].agg(
        lambda names: ", ".join(sorted(set(names)))
    )
    print(f"Locations in database: {frame['location_name'].nunique()}")
    print(f"Unique coordinate grids: {frame['grid_id'].nunique()}")
    print("Grid mapping:")
    for grid_id, names in input_locations.items():
        print(f"  {grid_id}: {names}")

    # Average duplicate grid-hours so each grid/hour contributes one row, but
    # report any variables whose repeated API records disagree. Rainfall is the
    # target, so a disagreement there deserves particular attention.
    duplicate_keys = frame.duplicated(["grid_id", "datetime"], keep=False)
    if duplicate_keys.any():
        duplicate_rows = frame.loc[duplicate_keys]
        duplicate_groups = duplicate_rows.groupby(["grid_id", "datetime"])
        for column in [*WEATHER_COLUMNS, "surface_pressure"]:
            distinct_counts = duplicate_groups[column].nunique(dropna=True)
            disagreements = int((distinct_counts > 1).sum())
            if disagreements:
                print(
                    f"Warning: duplicate grid-hours have differing {column} "
                    f"values in {disagreements:,} cases; grid aggregation averages this diagnostic."
                )

    # Do not feed surface pressure to the model: it varies with point elevation
    # even when two points resolve to the same forecast grid.
    # Retain location names for traceability and average features in overlapping
    # same-grid hours, including circular direction components.
    grouped = frame.groupby(["grid_id", "datetime"], as_index=False).agg(
        grid_latitude=("grid_latitude", "first"),
        grid_longitude=("grid_longitude", "first"),
        location_names=("location_name", lambda x: ", ".join(sorted(set(x)))),
        **{column: (column, "mean") for column in WEATHER_COLUMNS},
    )
    return grouped.sort_values(["grid_id", "datetime"]).reset_index(drop=True)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build one-hour-ahead targets and history features without crossing gaps."""
    result = frame.copy().sort_values(["grid_id", "datetime"]).reset_index(drop=True)
    groups = result.groupby("grid_id", sort=False)
    previous_time = groups["datetime"].shift(1)
    new_segment = previous_time.isna() | (
        result["datetime"] - previous_time != pd.Timedelta(hours=1)
    )
    result["segment_id"] = new_segment.groupby(result["grid_id"]).cumsum()
    segment_groups = result.groupby(["grid_id", "segment_id"], sort=False)

    for lag in (1, 2, 3, 6, 12, 24):
        result[f"rain_lag_{lag}"] = segment_groups["rain"].shift(lag)
    for window in (3, 6, 12, 24):
        result[f"rain_rolling_mean_{window}h"] = segment_groups["rain"].transform(
            lambda series: series.rolling(window, min_periods=window).mean()
        )
        result[f"rain_rolling_sum_{window}h"] = segment_groups["rain"].transform(
            lambda series: series.rolling(window, min_periods=window).sum()
        )

    # Include rain and weather measured at t; predict rain at exactly t+1.
    result["target_datetime"] = segment_groups["datetime"].shift(-1)
    result["target_rain"] = segment_groups["rain"].shift(-1)
    valid_target = result["target_datetime"] - result["datetime"] == pd.Timedelta(
        hours=1
    )
    result.loc[~valid_target, "target_rain"] = np.nan

    # Calendar features correspond to the target hour, known at prediction time.
    target_hour = result["datetime"].dt.hour + 1
    result["target_hour_sin"] = np.sin(2 * np.pi * (target_hour % 24) / 24)
    result["target_hour_cos"] = np.cos(2 * np.pi * (target_hour % 24) / 24)
    target_day = (result["datetime"] + pd.Timedelta(hours=1)).dt.day_of_year
    result["target_day_sin"] = np.sin(2 * np.pi * target_day / 365.25)
    result["target_day_cos"] = np.cos(2 * np.pi * target_day / 365.25)

    features = (
        WEATHER_COLUMNS
        + [f"rain_lag_{lag}" for lag in (1, 2, 3, 6, 12, 24)]
        + [
            f"rain_rolling_{stat}_{window}h"
            for window in (3, 6, 12, 24)
            for stat in ("mean", "sum")
        ]
        + ["target_hour_sin", "target_hour_cos", "target_day_sin", "target_day_cos"]
        + ["grid_latitude", "grid_longitude"]
    )
    result = result.dropna(subset=features + ["target_rain"]).copy()
    result.attrs["feature_columns"] = features
    return result


def score_predictions(y_true: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    wet = y_true > RAIN_THRESHOLD
    return {
        "mae_mm_h": float(mean_absolute_error(y_true, predicted)),
        "rmse_mm_h": float(np.sqrt(mean_squared_error(y_true, predicted))),
        "wet_hour_count": int(wet.sum()),
        "wet_hour_mae_mm_h": (
            float(mean_absolute_error(y_true[wet], predicted[wet]))
            if wet.any()
            else float("nan")
        ),
    }


def rank_features_by_mutual_information(
    x: pd.DataFrame,
    y_class: np.ndarray,
    y_amount: np.ndarray,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Select features using train-only MI scores, separately for both stages."""
    wet = y_class > RAIN_THRESHOLD
    classifier_scores = mutual_info_classif(
        x,
        wet.astype(int),
        random_state=42,
        n_neighbors=5,
    )
    regressor_scores = mutual_info_regression(
        x.loc[wet],
        np.log1p(y_amount[wet]),
        random_state=42,
        n_neighbors=5,
    )
    rank = pd.DataFrame(
        {
            "feature": x.columns,
            "classifier_mutual_information": classifier_scores,
            "positive_rain_regressor_mutual_information": regressor_scores,
        }
    )
    count = min(SELECTED_FEATURE_COUNT, len(x.columns))
    classifier_features = rank.nlargest(
        count, "classifier_mutual_information"
    )["feature"].tolist()
    regressor_features = rank.nlargest(
        count, "positive_rain_regressor_mutual_information"
    )["feature"].tolist()
    return rank, classifier_features, regressor_features


def evaluate_candidate(
    name: str,
    classifier: XGBClassifier,
    regressor: XGBRegressor,
    classifier_features: list[str],
    regressor_features: list[str],
    validation: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Evaluate rain occurrence and amount on the same chronological holdout."""
    x_valid = validation
    y_valid = x_valid["target_rain"].to_numpy()
    wet_probability = classifier.predict_proba(x_valid[classifier_features])[:, 1]
    positive_amount = np.expm1(regressor.predict(x_valid[regressor_features])).clip(min=0)
    predicted = np.where(
        wet_probability >= CLASSIFICATION_THRESHOLD, positive_amount, 0.0
    )
    wet_actual = (y_valid > RAIN_THRESHOLD).astype(int)
    wet_predicted = (wet_probability >= CLASSIFICATION_THRESHOLD).astype(int)
    metrics = {
        "model": name,
        "classifier_feature_count": len(classifier_features),
        "regressor_feature_count": len(regressor_features),
        "precision": float(precision_score(wet_actual, wet_predicted, zero_division=0)),
        "recall": float(recall_score(wet_actual, wet_predicted, zero_division=0)),
        "f1": float(f1_score(wet_actual, wet_predicted, zero_division=0)),
        "average_precision": float(average_precision_score(wet_actual, wet_probability)),
        "r2": float(r2_score(y_valid, predicted)),
        **score_predictions(y_valid, predicted),
    }
    predictions = pd.DataFrame(
        {
            "target_datetime": x_valid["target_datetime"].to_numpy(),
            "grid_id": x_valid["grid_id"].to_numpy(),
            "actual_rain": y_valid,
            f"{name}_wet_probability": wet_probability,
            f"{name}_predicted_rain": predicted,
        }
    )
    return metrics, predictions


def make_classifier(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def make_regressor() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def main() -> None:
    frame = add_features(load_unique_grid_data())
    features = frame.attrs["feature_columns"]
    train = frame[frame["target_datetime"] < TRAIN_END].copy()
    validation = frame[
        (frame["target_datetime"] >= TRAIN_END)
        & (frame["target_datetime"] < VALIDATION_END)
    ].copy()
    if train.empty or validation.empty:
        raise ValueError(
            "Train or validation split is empty. Check data coverage and split dates."
        )

    y_train = train["target_rain"].to_numpy()
    wet_train = y_train > RAIN_THRESHOLD
    if not wet_train.any() or wet_train.all():
        raise ValueError("Training period must contain both rainy and dry hours.")
    positive_weight = float((~wet_train).sum() / wet_train.sum())
    # Select features from training data only, following the repository's MI
    # analysis approach; no validation labels enter selection.
    mi_scores, classifier_selected, regressor_selected = rank_features_by_mutual_information(
        train[features], y_train, y_train
    )

    candidates = {}
    for name, classifier_features, regressor_features in (
        ("all_features", features, features),
        ("mutual_info_selected", classifier_selected, regressor_selected),
    ):
        classifier = make_classifier(positive_weight)
        classifier.fit(
            train[classifier_features], wet_train.astype(int)
        )
        # Regress only positive amounts and compress their heavy tail with log1p.
        regressor = make_regressor()
        regressor.fit(
            train.loc[wet_train, regressor_features],
            np.log1p(y_train[wet_train]),
        )
        candidates[name] = {
            "classifier": classifier,
            "regressor": regressor,
            "classifier_features": classifier_features,
            "regressor_features": regressor_features,
        }

    y_valid = validation["target_rain"].to_numpy()
    validation = validation.copy()
    metric_rows = []
    prediction_frame = None
    for name, candidate in candidates.items():
        metrics, predictions = evaluate_candidate(
            name,
            candidate["classifier"],
            candidate["regressor"],
            candidate["classifier_features"],
            candidate["regressor_features"],
            validation,
        )
        metric_rows.append(metrics)
        if prediction_frame is None:
            prediction_frame = predictions
        else:
            prediction_frame = prediction_frame.merge(
                predictions.drop(columns=["actual_rain"]),
                on=["target_datetime", "grid_id"],
                validate="one_to_one",
            )

    persistence = validation["rain"].clip(lower=0).to_numpy()
    wet_actual = (y_valid > RAIN_THRESHOLD).astype(int)
    persistence_wet = (persistence > RAIN_THRESHOLD).astype(int)
    metric_rows.append(
        {
            "model": "persistence",
            "classifier_feature_count": 0,
            "regressor_feature_count": 0,
            "precision": float(precision_score(wet_actual, persistence_wet, zero_division=0)),
            "recall": float(recall_score(wet_actual, persistence_wet, zero_division=0)),
            "f1": float(f1_score(wet_actual, persistence_wet, zero_division=0)),
            "average_precision": float(average_precision_score(wet_actual, persistence)),
            "r2": float(r2_score(y_valid, persistence)),
            **score_predictions(y_valid, persistence),
        }
    )
    prediction_frame["persistence_predicted_rain"] = persistence
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mi_scores).sort_values(
        "classifier_mutual_information", ascending=False
    ).to_csv(OUTPUT_DIR / "mutual_information_scores.csv", index=False)

    joblib.dump(
        {
            "candidates": candidates,
            "feature_selection": "train-only mutual information",
            "selected_feature_count_per_stage": SELECTED_FEATURE_COUNT,
            "rain_threshold_mm_h": RAIN_THRESHOLD,
            "classification_threshold": CLASSIFICATION_THRESHOLD,
        },
        OUTPUT_DIR / "two_stage_xgboost.joblib",
    )
    pd.DataFrame(metric_rows).assign(
        model_source=WEATHER_MODEL,
        train_rows=len(train),
        validation_rows=len(validation),
        train_wet_ratio=float(wet_train.mean()),
        validation_wet_ratio=float(wet_actual.mean()),
        rain_threshold_mm_h=RAIN_THRESHOLD,
        classification_threshold=CLASSIFICATION_THRESHOLD,
    ).to_csv(OUTPUT_DIR / "validation_metrics.csv", index=False)
    prediction_frame.to_csv(OUTPUT_DIR / "validation_predictions.csv", index=False)

    importance_frames = []
    for name, candidate in candidates.items():
        for stage, model_key, feature_key in (
            ("wet_classifier", "classifier", "classifier_features"),
            ("positive_rain_regressor", "regressor", "regressor_features"),
        ):
            model = candidate[model_key]
            importance_frames.append(
                pd.DataFrame(
                    {
                        "candidate": name,
                        "stage": stage,
                        "feature": candidate[feature_key],
                        "importance": model.feature_importances_,
                    }
                )
            )
    pd.concat(importance_frames, ignore_index=True).to_csv(
        OUTPUT_DIR / "feature_importance.csv", index=False
    )

    print("\nFeature selection (computed on training rows only):")
    print(f"Classifier features: {classifier_selected}")
    print(f"Positive-rain regressor features: {regressor_selected}")
    print("\nValidation metrics (rain event is target_rain > 0):")
    print(pd.DataFrame(metric_rows).to_string(index=False))
    print(f"\nSaved model and reports to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
