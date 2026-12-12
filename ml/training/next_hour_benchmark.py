"""Compare next-hour rainfall models on one row per unique weather grid/hour.

Run with ``python -m ml.training.next_hour_benchmark`` from the project root.
The benchmark uses train < 2025, validation in 2025, and 2026 as a diagnostic
period. The 2026 period has already been used in earlier project comparisons,
so treat its scores as a historical diagnostic rather than a blind final test.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from xgboost import XGBClassifier, XGBRegressor
from sqlalchemy import text

from analysis.config import WEATHER_MODEL
from app.database.connection import engine
from ml.config import BASE_DIR


OUTPUT_DIR = BASE_DIR / "ml" / "outputs" / "next_hour_benchmark"
TIMEZONE = "Asia/Ho_Chi_Minh"
TRAIN_END = pd.Timestamp("2025-01-01", tz=TIMEZONE)
VALIDATION_END = pd.Timestamp("2026-01-01", tz=TIMEZONE)
WET_THRESHOLD = 0.0
RAIN_THRESHOLDS = (1.0, 5.0, 10.0)

RAW_WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "rain",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
    "surface_pressure",
    "dew_point_2m",
    "vapour_pressure_deficit",
    "pressure_msl",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "wind_speed_100m",
    "wind_direction_100m",
    "wind_gusts_10m",
    "boundary_layer_height",
    "total_column_integrated_water_vapour",
]
FEATURE_WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "rain",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_sin",
    "wind_direction_cos",
    "cloud_cover",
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
    # These fields are not available across the full historical period, so
    # using them here would discard most 2022–2024 training rows.
]


def load_grid_hourly_data() -> pd.DataFrame:
    """Collapse duplicate location requests to one validated row per grid/hour."""
    query = text("""
        SELECT l.name AS location_name,
               l.latitude,
               l.longitude,
               l.elevation,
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
               w.wind_gusts_10m,
               w.boundary_layer_height,
               w.total_column_integrated_water_vapour
        FROM weather_data AS w
        JOIN locations AS l ON l.id = w.location_id
        WHERE w.model = :model
          AND l.grid_latitude IS NOT NULL
          AND l.grid_longitude IS NOT NULL
        ORDER BY l.grid_latitude, l.grid_longitude, w.datetime, l.name
    """)
    with engine.connect() as connection:
        raw = pd.read_sql(query, connection, params={"model": WEATHER_MODEL})
    if raw.empty:
        raise ValueError(f"No weather rows found for model {WEATHER_MODEL!r}.")

    raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True).dt.tz_convert(
        TIMEZONE
    )
    raw["grid_latitude"] = raw["grid_latitude"].round(5)
    raw["grid_longitude"] = raw["grid_longitude"].round(5)
    raw["grid_id"] = (
        raw["grid_latitude"].astype(str) + "," + raw["grid_longitude"].astype(str)
    )

    mapping = raw.groupby("grid_id")["location_name"].agg(
        lambda names: ", ".join(sorted(set(names)))
    )
    print(f"Locations: {raw['location_name'].nunique()}")
    print(f"Unique grids: {len(mapping)}")
    for grid_id, names in mapping.items():
        print(f"  {grid_id}: {names}")

    duplicate_mask = raw.duplicated(["grid_id", "datetime"], keep=False)
    duplicate_groups = raw.loc[duplicate_mask].groupby(["grid_id", "datetime"])
    rain_conflicts = duplicate_groups["rain"].nunique(dropna=True)
    conflict_count = int((rain_conflicts > 1).sum())
    if conflict_count:
        examples = rain_conflicts[rain_conflicts > 1].head(10)
        raise ValueError(
            "Rain differs across locations assigned to the same grid/hour in "
            f"{conflict_count:,} grid-hours. Resolve these target conflicts first:\n"
            f"{examples.to_string()}"
        )

    for column in RAW_WEATHER_COLUMNS:
        value_counts = duplicate_groups[column].nunique(dropna=True)
        mismatches = int((value_counts > 1).sum())
        if mismatches:
            print(
                f"Duplicate-grid diagnostic: {column} differs in "
                f"{mismatches:,} grid-hours; the base model will "
                f"{'exclude this feature' if column == 'surface_pressure' else 'average duplicate values'}."
            )

    # Rain is verified identical across duplicate grid rows. Other repeated
    # weather values are averaged; pressure is retained only as a diagnostic
    # ablation because it varies with the requested point's elevation.
    data = raw.groupby(["grid_id", "datetime"], as_index=False).agg(
        grid_latitude=("grid_latitude", "first"),
        grid_longitude=("grid_longitude", "first"),
        location_names=("location_name", lambda names: ", ".join(sorted(set(names)))),
        mean_site_elevation=("elevation", "mean"),
        **{column: (column, "mean") for column in RAW_WEATHER_COLUMNS},
    )
    return data.sort_values(["grid_id", "datetime"]).reset_index(drop=True)


def build_features(hourly: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Make one-hour-ahead rows; reset lags/rolling features after every gap."""
    frame = hourly.copy().sort_values(["grid_id", "datetime"]).reset_index(drop=True)
    radians = np.radians(frame["wind_direction_10m"])
    frame["wind_direction_sin"] = np.sin(radians)
    frame["wind_direction_cos"] = np.cos(radians)
    radians_100m = np.radians(frame["wind_direction_100m"])
    frame["wind_direction_100m_sin"] = np.sin(radians_100m)
    frame["wind_direction_100m_cos"] = np.cos(radians_100m)

    grid_groups = frame.groupby("grid_id", sort=False)
    previous_time = grid_groups["datetime"].shift(1)
    starts_segment = previous_time.isna() | (
        frame["datetime"] - previous_time != pd.Timedelta(hours=1)
    )
    frame["segment_id"] = starts_segment.groupby(frame["grid_id"]).cumsum()
    segments = frame.groupby(["grid_id", "segment_id"], sort=False)

    for lag in (1, 2, 3, 6, 12, 24):
        frame[f"rain_lag_{lag}"] = segments["rain"].shift(lag)
    for window in (3, 6, 12, 24):
        frame[f"rain_rolling_mean_{window}h"] = segments["rain"].transform(
            lambda values: values.rolling(window, min_periods=window).mean()
        )
        frame[f"rain_rolling_sum_{window}h"] = segments["rain"].transform(
            lambda values: values.rolling(window, min_periods=window).sum()
        )

    frame["target_datetime"] = segments["datetime"].shift(-1)
    frame["target_rain"] = segments["rain"].shift(-1)
    exact_next_hour = (
        frame["target_datetime"] - frame["datetime"] == pd.Timedelta(hours=1)
    )
    frame.loc[~exact_next_hour, "target_rain"] = np.nan

    next_time = frame["datetime"] + pd.Timedelta(hours=1)
    frame["target_hour_sin"] = np.sin(2 * np.pi * next_time.dt.hour / 24)
    frame["target_hour_cos"] = np.cos(2 * np.pi * next_time.dt.hour / 24)
    frame["target_day_sin"] = np.sin(2 * np.pi * next_time.dt.day_of_year / 365.25)
    frame["target_day_cos"] = np.cos(2 * np.pi * next_time.dt.day_of_year / 365.25)

    features = (
        FEATURE_WEATHER_COLUMNS
        + [f"rain_lag_{lag}" for lag in (1, 2, 3, 6, 12, 24)]
        + [
            f"rain_rolling_{stat}_{window}h"
            for window in (3, 6, 12, 24)
            for stat in ("mean", "sum")
        ]
        + ["target_hour_sin", "target_hour_cos", "target_day_sin", "target_day_cos"]
        + ["grid_latitude", "grid_longitude"]
    )
    frame = frame.dropna(subset=features + ["target_rain"]).copy()
    return frame, features


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Score thresholded rainfall events from predicted amount."""
    results = {}
    thresholds = [("wet", WET_THRESHOLD)] + [
        (f"ge_{int(value)}mm", value) for value in RAIN_THRESHOLDS
    ]
    for label, threshold in thresholds:
        observed = y_true > threshold if label == "wet" else y_true >= threshold
        forecast = y_pred > threshold if label == "wet" else y_pred >= threshold
        results[f"{label}_support"] = int(observed.sum())
        results[f"{label}_precision"] = float(
            precision_score(observed, forecast, zero_division=0)
        )
        results[f"{label}_recall"] = float(
            recall_score(observed, forecast, zero_division=0)
        )
        results[f"{label}_f1"] = float(
            f1_score(observed, forecast, zero_division=0)
        )
    return results


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_pred = np.clip(y_pred, 0, None)
    wet = y_true > 0
    absolute_error = np.abs(y_true - y_pred)
    return {
        "mae_mm_h": float(mean_absolute_error(y_true, y_pred)),
        "rmse_mm_h": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "within_0_1_mm_h_pct": float((absolute_error <= 0.1).mean() * 100),
        "within_0_5_mm_h_pct": float((absolute_error <= 0.5).mean() * 100),
        "wet_within_0_1_mm_h_pct": float((absolute_error[wet] <= 0.1).mean() * 100),
        "wet_within_0_5_mm_h_pct": float((absolute_error[wet] <= 0.5).mean() * 100),
        "wet_mae_mm_h": float(mean_absolute_error(y_true[wet], y_pred[wet])),
        "wet_rmse_mm_h": float(
            np.sqrt(mean_squared_error(y_true[wet], y_pred[wet]))
        ),
        **classification_metrics(y_true, y_pred),
    }


def make_xgb_regressor(objective: str = "reg:squarederror", **extra) -> XGBRegressor:
    params = {
        "n_estimators": 400,
        "max_depth": 5,
        "learning_rate": 0.04,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "objective": objective,
        "eval_metric": "rmse",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": 0,
    }
    params.update(extra)
    return XGBRegressor(**params)


def fit_two_stage(
    train: pd.DataFrame,
    features: list[str],
    pressure_feature: bool = False,
) -> dict:
    y = train["target_rain"].to_numpy()
    wet = y > WET_THRESHOLD
    weight = float((~wet).sum() / wet.sum())
    classifier = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        scale_pos_weight=weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    regressor = make_xgb_regressor()
    classifier.fit(train[features], wet.astype(int))
    regressor.fit(
        train.loc[wet, features],
        np.log1p(y[wet]),
    )
    return {
        "classifier": classifier,
        "regressor": regressor,
        "features": features,
        "wet_threshold": WET_THRESHOLD,
        "probability_threshold": 0.5,
        "pressure_feature": pressure_feature,
    }


def predict_two_stage(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    features = bundle["features"]
    probability = bundle["classifier"].predict_proba(frame[features])[:, 1]
    amount = np.expm1(bundle["regressor"].predict(frame[features])).clip(min=0)
    return np.where(probability >= bundle["probability_threshold"], amount, 0.0)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    hourly = load_grid_hourly_data()
    frame, base_features = build_features(hourly)

    splits = {
        "train": frame[frame.target_datetime < TRAIN_END].copy(),
        "validation": frame[
            (frame.target_datetime >= TRAIN_END)
            & (frame.target_datetime < VALIDATION_END)
        ].copy(),
        "test_diagnostic": frame[frame.target_datetime >= VALIDATION_END].copy(),
    }
    for name, split in splits.items():
        if split.empty:
            raise ValueError(f"{name} dataset is empty.")
        print(
            f"{name}: {len(split):,} rows, "
            f"{split.target_datetime.min()} -> {split.target_datetime.max()}, "
            f"wet ratio={(split.target_rain > 0).mean():.3%}"
        )
        split.to_csv(OUTPUT_DIR / f"{name}_dataset.csv", index=False)

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test_diagnostic"]
    y_train = train.target_rain.to_numpy()

    models = {}
    models["persistence"] = {"type": "persistence"}

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features=1.0,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(train[base_features], y_train)
    models["random_forest"] = {"type": "regressor", "model": rf, "features": base_features}

    xgb_raw = make_xgb_regressor()
    xgb_raw.fit(train[base_features], y_train)
    models["xgboost_raw"] = {"type": "regressor", "model": xgb_raw, "features": base_features}

    xgb_log = make_xgb_regressor()
    xgb_log.fit(train[base_features], np.log1p(y_train))
    models["xgboost_log1p"] = {"type": "log_regressor", "model": xgb_log, "features": base_features}

    xgb_tweedie = make_xgb_regressor(
        objective="reg:tweedie",
        tweedie_variance_power=1.5,
    )
    xgb_tweedie.fit(train[base_features], y_train)
    models["xgboost_tweedie"] = {
        "type": "regressor",
        "model": xgb_tweedie,
        "features": base_features,
    }

    models["xgboost_two_stage"] = {
        "type": "two_stage",
        **fit_two_stage(train, base_features),
    }

    # Ablation only: compare pressure averaged across duplicate location rows
    # against the no-pressure base. It is not the canonical feature set.
    pressure_features = base_features + ["surface_pressure"]
    models["xgboost_two_stage_with_mean_pressure"] = {
        "type": "two_stage",
        **fit_two_stage(train, pressure_features, pressure_feature=True),
    }

    metric_rows = []
    prediction_frames = {}
    for model_name, bundle in models.items():
        prediction_frames[model_name] = {}
        for split_name, split in (("validation", validation), ("test_diagnostic", test)):
            y_true = split.target_rain.to_numpy()
            if bundle["type"] == "persistence":
                y_pred = split["rain"].to_numpy()
            elif bundle["type"] == "two_stage":
                y_pred = predict_two_stage(bundle, split)
            elif bundle["type"] == "log_regressor":
                y_pred = np.expm1(
                    bundle["model"].predict(split[bundle["features"]])
                ).clip(min=0)
            else:
                y_pred = bundle["model"].predict(split[bundle["features"]])

            metrics = regression_metrics(y_true, y_pred)
            metric_rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "n_rows": len(split),
                    "wet_ratio": float((y_true > 0).mean()),
                    **metrics,
                }
            )
            prediction_frames[model_name][split_name] = pd.DataFrame(
                {
                    "target_datetime": split.target_datetime.to_numpy(),
                    "grid_id": split.grid_id.to_numpy(),
                    "actual_rain": y_true,
                    "predicted_rain": np.clip(y_pred, 0, None),
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    for model_name, split_predictions in prediction_frames.items():
        for split_name, predictions in split_predictions.items():
            predictions.to_csv(
                OUTPUT_DIR / f"{model_name}_{split_name}_predictions.csv",
                index=False,
            )
    joblib.dump(models, OUTPUT_DIR / "models.joblib")

    print("\nValidation results (use these for model comparison):")
    print(
        metrics_df[metrics_df.split == "validation"]
        .sort_values("mae_mm_h")
        .to_string(index=False)
    )
    print(
        "\n2026 scores are diagnostic only; this period has already been used "
        "in earlier project model comparisons."
    )
    print(f"Outputs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
