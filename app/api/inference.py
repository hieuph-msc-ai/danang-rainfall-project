"""Frozen-model inference using the training R18 feature pipeline."""

from __future__ import annotations

import contextlib
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests

from app.config.locations import MODEL_GRID_COORDINATES
from ml.config import ALL_FEATURE_COLUMNS, BASE_DIR
from ml.feature_engineering import (
    collapse_duplicate_grids,
    create_rainfall_features,
    create_time_features,
    create_wind_direction_features,
)
from ml.training import selected_models as sm

TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")
MODEL_VERSION = "ecmwf-ifs-two-stage-gamma-log1p-v1"
OUTPUT = BASE_DIR / "ml" / "outputs" / "rainfall"
STAGE1_PATH = OUTPUT / "stage1_wet_classification" / "wet_lgbm.joblib"
STAGE1_CONFIG_PATH = OUTPUT / "stage1_wet_classification" / "stage1_config.json"
STAGE2_PATH = OUTPUT / "stage2_rainfall_regression" / "lgbm_gamma_weighted_log1p_model.joblib"
STAGE2_CONFIG_PATH = OUTPUT / "stage2_rainfall_regression" / "stage2_imbalance_config.json"
FORECAST_URL = "https://api.open-meteo.com/v1/ecmwf"
HOURLY_FIELDS = [
    "temperature_2m", "relative_humidity_2m", "rain", "precipitation",
    "wind_speed_10m", "wind_direction_10m", "cloud_cover", "dew_point_2m",
    "vapour_pressure_deficit", "pressure_msl", "cloud_cover_low",
    "cloud_cover_mid", "cloud_cover_high", "wind_speed_100m",
    "wind_direction_100m", "wind_gusts_10m",
]


class InferenceInputError(ValueError):
    """Raised when forecast input is incomplete or invalid."""


def extract_classifier(artifact: Any) -> Any:
    if hasattr(artifact, "predict_proba"):
        return artifact
    if isinstance(artifact, dict):
        for key in ("classifier", "model", "wet_classifier", "wet_model"):
            if key in artifact:
                found = extract_classifier(artifact[key])
                if found is not None:
                    return found
    return None


def probability_threshold(value: Any) -> float | None:
    if not isinstance(value, dict):
        return None
    for key in (
        "probability_threshold", "wet_probability_threshold",
        "classification_threshold", "selected_threshold", "best_threshold",
        "selected_probability_threshold", "stage1_probability_threshold",
    ):
        if key in value:
            try:
                return float(value[key])
            except (TypeError, ValueError):
                pass
    for nested in value.values():
        found = probability_threshold(nested)
        if found is not None:
            return found
    return None


class RainfallInference:
    """Loads the frozen model pair once and predicts one valid hour per grid."""

    def __init__(self) -> None:
        missing = [str(path) for path in (STAGE1_PATH, STAGE2_PATH) if not path.is_file()]
        if missing:
            raise RuntimeError("Thiếu model artifact/config: " + ", ".join(missing))
        stage1_artifact = joblib.load(STAGE1_PATH)
        self.classifier = extract_classifier(stage1_artifact)
        self.regressor = joblib.load(STAGE2_PATH)
        if self.classifier is None or not hasattr(self.regressor, "predict"):
            raise RuntimeError("Model artifact không có interface inference tương thích.")
        self.threshold = probability_threshold(stage1_artifact)
        if self.threshold is None and STAGE1_CONFIG_PATH.is_file():
            with STAGE1_CONFIG_PATH.open(encoding="utf-8") as file:
                self.threshold = probability_threshold(json.load(file))
        if self.threshold is None:
            with STAGE2_CONFIG_PATH.open(encoding="utf-8") as file:
                self.threshold = probability_threshold(json.load(file))
        if self.threshold is None:
            raise RuntimeError("Không tìm thấy threshold đã calibration cho stage 1.")

    def _fetch_inputs(self) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        session = requests.Session()
        try:
            params = {
                "latitude": ",".join(str(grid["latitude"]) for grid in MODEL_GRID_COORDINATES),
                "longitude": ",".join(str(grid["longitude"]) for grid in MODEL_GRID_COORDINATES),
                "hourly": ",".join(HOURLY_FIELDS),
                "past_days": 2,
                "forecast_days": 1,
                "timezone": "Asia/Ho_Chi_Minh",
                "temperature_unit": "celsius",
                "wind_speed_unit": "ms",
                "precipitation_unit": "mm",
                "cell_selection": "land",
            }
            response = session.get(FORECAST_URL, params=params, timeout=60)
            response.raise_for_status()
            payloads = response.json()
            if isinstance(payloads, dict):
                payloads = [payloads]
            if len(payloads) != len(MODEL_GRID_COORDINATES):
                raise InferenceInputError(
                    f"Open-Meteo trả {len(payloads)} vị trí, cần {len(MODEL_GRID_COORDINATES)} vị trí."
                )
            for location_id, (grid, payload) in enumerate(zip(MODEL_GRID_COORDINATES, payloads, strict=True), start=1):
                hourly = payload.get("hourly") or {}
                times = hourly.get("time") or []
                if not times:
                    raise InferenceInputError(f"Open-Meteo không trả hourly data cho grid {grid['grid_id']}.")
                absent = [column for column in HOURLY_FIELDS if column not in hourly]
                if absent:
                    raise InferenceInputError(f"Thiếu biến forecast tại grid {grid['grid_id']}: {', '.join(absent)}")
                for index, raw_time in enumerate(times):
                    timestamp = pd.Timestamp(raw_time)
                    timestamp = timestamp.tz_localize(TIMEZONE) if timestamp.tzinfo is None else timestamp.tz_convert(TIMEZONE)
                    item: dict[str, Any] = {
                        "location_id": location_id,
                        "location_name": grid["grid_id"],
                        "grid_latitude": float(grid["latitude"]),
                        "grid_longitude": float(grid["longitude"]),
                        "datetime": timestamp,
                    }
                    item.update({column: hourly[column][index] for column in HOURLY_FIELDS})
                    records.append(item)
        finally:
            session.close()
        frame = pd.DataFrame.from_records(records)
        if frame.empty:
            raise InferenceInputError("Không có dữ liệu forecast để tạo feature.")
        numeric_fields = [*HOURLY_FIELDS, "grid_latitude", "grid_longitude"]
        frame[numeric_fields] = frame[numeric_fields].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(frame[numeric_fields].to_numpy(dtype=float)).all():
            bad = frame[numeric_fields].columns[~np.isfinite(frame[numeric_fields].to_numpy(dtype=float)).all(axis=0)].tolist()
            raise InferenceInputError("Dữ liệu forecast thiếu/không hợp lệ ở biến: " + ", ".join(bad))
        return frame

    def predict_next_hour(self) -> tuple[list[dict[str, Any]], datetime, datetime]:
        raw = self._fetch_inputs()
        input_datetime = pd.Timestamp.now(tz=TIMEZONE).floor("h")
        raw = raw.loc[raw["datetime"] <= input_datetime].copy()
        if raw.empty or raw["datetime"].max() != input_datetime:
            raise InferenceInputError(f"Không có đầu vào đầy đủ cho giờ {input_datetime.isoformat()}.")
        raw = raw.sort_values(["location_id", "datetime"]).reset_index(drop=True)
        raw = create_wind_direction_features(raw)
        raw = collapse_duplicate_grids(raw)
        raw = create_time_features(raw)
        raw = create_rainfall_features(raw)
        raw["target_datetime"] = raw["datetime"] + pd.Timedelta(hours=1)

        # Future rows were cut off before lag/rolling feature generation, so
        # no value after the input hour can influence the model features.
        target_datetime = input_datetime + pd.Timedelta(hours=1)
        with contextlib.redirect_stdout(io.StringIO()):
            engineered = sm.add_features(raw, "live_ecmwf_inference")
        selected = engineered.loc[engineered["datetime"] == input_datetime].copy()
        if selected.empty:
            raise InferenceInputError("Không tạo được feature ở giờ dự báo hiện tại.")
        missing = [column for column in ALL_FEATURE_COLUMNS if column not in selected]
        if missing:
            raise InferenceInputError("Thiếu feature của model: " + ", ".join(missing))
        sm.validate_features(selected, ALL_FEATURE_COLUMNS, "live inference", require_target=False)
        x = selected[ALL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
        classes = np.asarray(self.classifier.classes_)
        wet_positions = np.flatnonzero(classes == 1)
        if len(wet_positions) != 1:
            raise InferenceInputError("Stage 1 không có lớp mưa để lấy xác suất.")
        wet_probability = self.classifier.predict_proba(x)[:, int(wet_positions[0])]
        log_amount = np.asarray(self.regressor.predict(x), dtype=float)
        amount = np.maximum(np.expm1(log_amount), 0.0)
        final_amount = np.where(wet_probability >= self.threshold, amount, 0.0)
        if not (np.isfinite(wet_probability).all() and np.isfinite(final_amount).all()):
            raise InferenceInputError("Model trả kết quả không hữu hạn.")
        predictions = []
        for position, (_, row) in enumerate(selected.iterrows()):
            predictions.append({
                "grid_id": row["grid_id"],
                "latitude": float(row["grid_latitude"]),
                "longitude": float(row["grid_longitude"]),
                "predicted_rain_mm_h": float(final_amount[position]),
                "wet_probability": float(wet_probability[position]),
                "predicted_wet": bool(wet_probability[position] >= self.threshold),
            })
        if len(predictions) != 6:
            raise InferenceInputError(f"Model cần đúng 6 grid; hiện nhận được {len(predictions)}.")
        return predictions, input_datetime.to_pydatetime(), target_datetime.to_pydatetime()
