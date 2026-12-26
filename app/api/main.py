"""FastAPI endpoints for rainfall inference and dashboard data."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import os
import logging
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from app.database.connection import Base, engine, get_db, session_local
from app.database import models as _models  # noqa: F401
from app.database.models import DataCollectionLog, ForecastRun, Location, RainfallAlert, RainfallPrediction, WeatherData
from app.config.locations import LOCATIONS
from app.collector.api_client import OpenMeteoClient
from app.collector.validator import WeatherDataValidator
from app.repositories.rainfall_repository import RainfallRepository
from app.repositories.weather_repository import WeatherRepository
from app.api.inference import MODEL_VERSION, RainfallInference, InferenceInputError

app = FastAPI(title="Da Nang Rainfall API", version="1.0.0")
logger = logging.getLogger(__name__)
forecast_scheduler: BackgroundScheduler | None = None
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("WEB_ORIGINS", "http://localhost:5173").split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

inference = RainfallInference()
LOCAL_TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")
DEFAULT_WEATHER_MODEL = "ecmwf_ifs"


def parse_datetime_bound(value: str | None, field_name: str) -> datetime | None:
    if value is None:
        return None
    try:
        if len(value) == 10:
            parsed_date = date.fromisoformat(value)
            parsed = datetime.combine(parsed_date, time.min if field_name == "start_date" else time.max)
        else:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"{field_name} phải là YYYY-MM-DD hoặc ISO datetime.") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=LOCAL_TIMEZONE)
    return parsed


def resolve_date_window(
    start_date: str | None,
    end_date: str | None,
    *,
    default_days: int,
) -> tuple[datetime | None, datetime | None]:
    start_at = parse_datetime_bound(start_date, "start_date")
    end_at = parse_datetime_bound(end_date, "end_date")
    if start_at is None and end_at is None:
        end_at = datetime.now(timezone.utc)
        start_at = end_at - timedelta(days=default_days)
    if start_at is not None and end_at is None:
        end_at = datetime.now(timezone.utc)
    if end_at is not None and start_at is not None and start_at > end_at:
        raise HTTPException(status_code=422, detail="start_date phải nhỏ hơn hoặc bằng end_date.")
    return start_at, end_at


def area_names_for_grid(grid_id: str) -> list[str]:
    return [location["display_name"] for location in LOCATIONS if location["grid_id"] == grid_id]


@app.on_event("startup")
def create_tables() -> None:
    global forecast_scheduler
    Base.metadata.create_all(bind=engine)
    if os.getenv("ENABLE_FORECAST_SCHEDULER", "true").lower() not in {"1", "true", "yes", "on"}:
        return
    forecast_scheduler = BackgroundScheduler(timezone=ZoneInfo("Asia/Ho_Chi_Minh"))
    forecast_scheduler.add_job(
        run_scheduled_forecast,
        trigger=CronTrigger(minute=5, timezone=ZoneInfo("Asia/Ho_Chi_Minh")),
        id="hourly_rainfall_forecast",
        name="Hourly rainfall forecast",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=900,
        replace_existing=True,
    )
    forecast_scheduler.start()


@app.on_event("shutdown")
def stop_scheduler() -> None:
    if forecast_scheduler and forecast_scheduler.running:
        forecast_scheduler.shutdown(wait=False)


def run_scheduled_forecast() -> None:
    """Run and persist one forecast from the hourly background task."""
    db = session_local()
    try:
        run_prediction(db)
    except Exception:
        logger.exception("Scheduled rainfall forecast failed")
    finally:
        db.close()


def prediction_payload(row: RainfallPrediction) -> dict:
    return {
        "id": row.id,
        "run_id": row.run_id,
        "grid_id": row.grid_id,
        "area_names": area_names_for_grid(row.grid_id),
        "latitude": row.grid_latitude,
        "longitude": row.grid_longitude,
        "input_datetime": row.input_datetime.isoformat(),
        "target_datetime": row.target_datetime.isoformat(),
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "predicted_rain_mm_h": row.predicted_rain_mm_h,
        "wet_probability": row.wet_probability,
        "predicted_wet": row.predicted_wet,
        "model_version": row.model_version,
        "data_source": row.data_source,
        "intensity": intensity(row.predicted_rain_mm_h),
    }


def intensity(rain: float) -> str:
    if rain < 0.1:
        return "Không mưa"
    if rain < 2.5:
        return "Mưa nhỏ"
    if rain < 7.5:
        return "Mưa vừa"
    if rain < 20:
        return "Mưa lớn"
    return "Mưa rất lớn"


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/api/areas")
def areas() -> dict:
    """Return the eight named map points and their frozen training-grid link."""
    return {"items": [{
        "name": location["display_name"],
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "grid_id": location["grid_id"],
    } for location in LOCATIONS]}


@app.get("/api/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db)) -> dict:
    repository = RainfallRepository(db)
    latest_run = repository.latest_run()
    latest_predictions = repository.latest_predictions()
    latest_prediction = None
    if latest_predictions:
        first = latest_predictions[0]
        latest_prediction = {
            "run_id": first.run_id,
            "created_at": first.created_at.isoformat() if first.created_at else None,
            "input_datetime": first.input_datetime.isoformat(),
            "target_datetime": first.target_datetime.isoformat(),
            "model_version": first.model_version,
            "predictions": [prediction_payload(row) for row in latest_predictions],
        }
    wet_predictions = [row for row in latest_predictions if row.predicted_wet]
    highest = max(latest_predictions, key=lambda row: row.predicted_rain_mm_h, default=None)
    latest_archive_log = repository.latest_collection_log()
    return {
        "system_status": "degraded" if latest_run and latest_run.status == "FAILED" else "online",
        "forecast_run_status": latest_run.status if latest_run else "NO_RUN",
        "forecast_run_started_at": latest_run.started_at.isoformat() if latest_run else None,
        "forecast_run_error": latest_run.error_message if latest_run and latest_run.status == "FAILED" else None,
        "latest_prediction": latest_prediction,
        "grid_count": len(latest_predictions),
        "wet_grid_count": len(wet_predictions),
        "dry_grid_count": len(latest_predictions) - len(wet_predictions),
        "max_predicted_rain_mm_h": highest.predicted_rain_mm_h if highest else None,
        "highest_grid_id": highest.grid_id if highest else None,
        "highest_area_names": area_names_for_grid(highest.grid_id) if highest else [],
        "latest_run_alert_count": repository.alert_count_for_run(latest_predictions[0].run_id) if latest_predictions else 0,
        "model_version": latest_predictions[0].model_version if latest_predictions else MODEL_VERSION,
        "latest_prediction_created_at": latest_predictions[0].created_at.isoformat() if latest_predictions and latest_predictions[0].created_at else None,
        "latest_collection_at": latest_archive_log.completed_at.isoformat() if latest_archive_log and latest_archive_log.completed_at else None,
        "collection_status": latest_archive_log.status if latest_archive_log else "NO_RUN",
        "forecast_scheduler_enabled": os.getenv("ENABLE_FORECAST_SCHEDULER", "true").lower() in {"1", "true", "yes", "on"},
    }


@app.get("/api/weather/history")
def weather_history(
    grid_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    days: int = Query(30, ge=1, le=3650),
    model: str = Query(DEFAULT_WEATHER_MODEL, min_length=1, max_length=50),
    limit: int = Query(500, ge=1, le=2000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    start_at, end_at = resolve_date_window(start_date, end_date, default_days=days)
    records, total_count = WeatherRepository(db).grid_history(
        start_at=start_at,
        end_at=end_at,
        grid_id=grid_id,
        model=model,
        limit=limit,
        offset=offset,
    )
    return {
        "data_kind": "weather_model_archive",
        "is_independent_observation": False,
        "source_model": model,
        "grid_id": grid_id,
        "start_date": start_at.isoformat() if start_at else None,
        "end_date": end_at.isoformat() if end_at else None,
        "total_count": total_count,
        "limit": limit,
        "offset": offset,
        "has_more": offset + len(records) < total_count,
        "note": "weather_data hiện lưu dữ liệu archive ECMWF IFS từ Open-Meteo, không phải phép đo độc lập tại trạm. Giá trị mưa null được giữ nguyên, không đổi thành 0.",
        "items": [{
            **record,
            "datetime": record["datetime"].isoformat(),
            "area_names": area_names_for_grid(record["grid_id"]),
        } for record in records],
    }


@app.get("/api/grids/{grid_id}")
def grid_detail(grid_id: str, db: Session = Depends(get_db)) -> dict:
    valid_grid_ids = {location["grid_id"] for location in LOCATIONS}
    if grid_id not in valid_grid_ids:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy grid {grid_id}.")
    repository = RainfallRepository(db)
    prediction = repository.prediction_for_grid(grid_id)
    archive_items, _ = WeatherRepository(db).grid_history(
        start_at=datetime(2000, 1, 1, tzinfo=timezone.utc),
        end_at=datetime.now(timezone.utc),
        grid_id=grid_id,
        model=DEFAULT_WEATHER_MODEL,
        limit=1,
        offset=0,
    )
    related_alerts, alert_count = repository.alerts(
        grid_id=grid_id,
        severity=None,
        start_at=None,
        end_at=None,
        limit=20,
        offset=0,
    )
    now = datetime.now(timezone.utc)
    return {
        "grid_id": grid_id,
        "area_names": area_names_for_grid(grid_id),
        "latitude": float(grid_id.split(",")[0]),
        "longitude": float(grid_id.split(",")[1]),
        "latest_prediction": prediction_payload(prediction) if prediction else None,
        "latest_weather_archive": ({
            **archive_items[0],
            "datetime": archive_items[0]["datetime"].isoformat(),
            "data_kind": "weather_model_archive",
        } if archive_items else None),
        "actual_rain_mm_h": None,
        "actual_rain_status": "independent_observation_unavailable",
        "alerts": [{
            "id": alert.id,
            "severity": alert.severity,
            "message": alert.message,
            "target_datetime": alert.target_datetime.isoformat(),
            "created_at": alert.created_at.isoformat() if alert.created_at else None,
            "status": "active" if _utc_datetime(alert.target_datetime) >= now else "expired",
        } for alert in related_alerts],
        "alert_total_count": alert_count,
    }


@app.get("/api/predictions/compare")
def compare_predictions(
    grid_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    days: int = Query(30, ge=1, le=3650),
    limit: int = Query(500, ge=1, le=2000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    start_at, end_at = resolve_date_window(start_date, end_date, default_days=days)
    predictions, total_count = RainfallRepository(db).prediction_history_rows(
        start_at=start_at,
        end_at=end_at,
        grid_id=grid_id,
        model_version=None,
        limit=limit,
        offset=offset,
    )
    archive_by_key = {}
    if predictions:
        earliest = min(row.target_datetime for row in predictions)
        latest = max(row.target_datetime for row in predictions)
        archive_items, _ = WeatherRepository(db).grid_history(
            start_at=earliest,
            end_at=latest,
            grid_id=grid_id,
            model=DEFAULT_WEATHER_MODEL,
            # A page can contain 2,000 predictions; one timestamp may cover all six grids.
            limit=12000,
            offset=0,
        )
        archive_by_key = {(
            row["grid_id"], _utc_datetime(row["datetime"])
        ): row["rain_mm_h"] for row in archive_items}
    items = []
    for prediction in predictions:
        archive_rain = archive_by_key.get((prediction.grid_id, _utc_datetime(prediction.target_datetime)))
        has_archive_value = archive_rain is not None
        items.append({
            "run_id": prediction.run_id,
            "grid_id": prediction.grid_id,
            "area_names": area_names_for_grid(prediction.grid_id),
            "target_datetime": prediction.target_datetime.isoformat(),
            "prediction_created_at": prediction.created_at.isoformat() if prediction.created_at else None,
            "predicted_rain_mm_h": prediction.predicted_rain_mm_h,
            "actual_rain_mm_h": None,
            "weather_archive_rain_mm_h": archive_rain,
            "absolute_error_mm_h": None,
            "archive_difference_mm_h": abs(prediction.predicted_rain_mm_h - archive_rain) if has_archive_value else None,
            "evaluation_status": "archive_available_not_observation" if has_archive_value else "awaiting_archive_data",
            "status": "archive_available_not_observation" if has_archive_value else "awaiting_archive_data",
            "is_independent_observation": False,
        })
    return {
        "comparison_source": "weather_data archive, model=ecmwf_ifs",
        "is_independent_observation": False,
        "total_count": total_count,
        "limit": limit,
        "offset": offset,
        "has_more": offset + len(items) < total_count,
        "note": "weather_data hiện là ECMWF IFS archive, không phải quan trắc độc lập. API không gán archive vào actual_rain_mm_h và không tính sai số thực tế; archive_difference_mm_h chỉ là chênh lệch với chuỗi model archive.",
        "items": items,
    }


def _utc_datetime(value: datetime) -> datetime:
    """Normalize aware and SQLite-naive timestamps for exact archive matching."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def backfill_latest_elapsed_forecast_archive(db: Session) -> dict:
    """Fetch archive values for the latest forecast target that has already elapsed.

    A newly created forecast targets the next hour, which is still in the future and
    cannot be returned by the Historical Weather API. On a later inference call, fetch
    the now elapsed target hour and store normalized ECMWF IFS rows using the existing
    weather_data schema. This remains model archive data, not an independent gauge.
    """
    now = datetime.now(timezone.utc)
    target_at = (
        db.query(func.max(RainfallPrediction.target_datetime))
        .filter(RainfallPrediction.target_datetime <= now)
        .scalar()
    )
    if target_at is None:
        return {"status": "waiting_for_target_hour", "records_saved": 0}
    target_at = _utc_datetime(target_at)

    locations = (
        db.query(Location)
        .filter(Location.name.in_([item["name"] for item in LOCATIONS]))
        .order_by(Location.id)
        .all()
    )
    if not locations:
        return {"status": "locations_not_initialized", "target_datetime": target_at.isoformat(), "records_saved": 0}

    existing_ids = {
        row[0]
        for row in db.query(WeatherData.location_id)
        .filter(
            WeatherData.location_id.in_([location.id for location in locations]),
            WeatherData.datetime == target_at,
            WeatherData.model == DEFAULT_WEATHER_MODEL,
        )
        .all()
    }
    missing = [location for location in locations if location.id not in existing_ids]
    if not missing:
        return {"status": "already_present", "target_datetime": target_at.isoformat(), "records_saved": 0}

    local_date = target_at.astimezone(LOCAL_TIMEZONE).date()
    client = OpenMeteoClient(model=DEFAULT_WEATHER_MODEL)
    repository = WeatherRepository(db)
    records_to_save = []
    try:
        for location in missing:
            response = client.get_hourly_weather(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=local_date,
                end_date=local_date,
            )
            normalized = WeatherDataValidator.validate_and_transform(
                api_response=response,
                location_id=location.id,
                model=DEFAULT_WEATHER_MODEL,
            )
            records_to_save.extend(record for record in normalized if record["datetime"] == target_at)
        saved = repository.upsert_weather_records(records_to_save)
        db.commit()
        return {
            "status": "SUCCESS" if records_to_save else "target_hour_unavailable",
            "target_datetime": target_at.isoformat(),
            "locations_requested": len(missing),
            "records_saved": saved,
            "data_kind": "ecmwf_historical_archive_not_observation",
        }
    except Exception:
        db.rollback()
        raise
    finally:
        client.close()


@app.post("/api/predictions/run")
def run_prediction(db: Session = Depends(get_db)) -> dict:
    """Fetch a coherent ECMWF forecast snapshot, infer one hour, and persist it."""
    run_id = str(uuid4())
    run_log = ForecastRun(
        run_id=run_id,
        started_at=datetime.now(timezone.utc),
        status="RUNNING",
        model_version=MODEL_VERSION,
        data_source="open-meteo-ecmwf-ifs-forecast",
    )
    db.add(run_log)
    db.commit()
    try:
        predictions, input_datetime, target_datetime = inference.predict_next_hour()
    except InferenceInputError as error:
        run_log.status = "FAILED"
        run_log.completed_at = datetime.now(timezone.utc)
        run_log.error_message = str(error)[:4000]
        db.commit()
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        run_log.status = "FAILED"
        run_log.completed_at = datetime.now(timezone.utc)
        run_log.error_message = str(error)[:4000]
        db.commit()
        raise HTTPException(status_code=502, detail=f"Không lấy được dữ liệu forecast hoặc inference thất bại: {error}") from error

    rows: list[RainfallPrediction] = []
    alerts: list[RainfallAlert] = []
    for result in predictions:
        record = RainfallPrediction(
            run_id=run_id,
            grid_id=result["grid_id"],
            grid_latitude=result["latitude"],
            grid_longitude=result["longitude"],
            input_datetime=input_datetime,
            target_datetime=target_datetime,
            predicted_rain_mm_h=result["predicted_rain_mm_h"],
            wet_probability=result["wet_probability"],
            predicted_wet=result["predicted_wet"],
            model_version=MODEL_VERSION,
        )
        rows.append(record)
        rain = result["predicted_rain_mm_h"]
        if rain >= 2.5:
            severity = "warning" if rain < 7.5 else "high" if rain < 20 else "very_high"
            alerts.append(RainfallAlert(
                run_id=run_id,
                grid_id=result["grid_id"],
                target_datetime=target_datetime,
                predicted_rain_mm_h=rain,
                threshold_mm_h=2.5,
                severity=severity,
                message=(
                    f"Dự báo {intensity(rain).lower()} {rain:.1f} mm/h tại "
                    + " - ".join(
                        location["display_name"]
                        for location in LOCATIONS
                        if location["grid_id"] == result["grid_id"]
                    )
                    + "."
                ),
            ))
    try:
        db.add_all(rows + alerts)
        run_log.status = "SUCCESS"
        run_log.completed_at = datetime.now(timezone.utc)
        run_log.predictions_saved = len(rows)
        db.commit()
    except Exception as error:
        db.rollback()
        failed_run = db.query(ForecastRun).filter(ForecastRun.run_id == run_id).one_or_none()
        if failed_run:
            failed_run.status = "FAILED"
            failed_run.completed_at = datetime.now(timezone.utc)
            failed_run.error_message = str(error)[:4000]
            db.commit()
        raise
    try:
        archive_update = backfill_latest_elapsed_forecast_archive(db)
    except Exception as error:
        logger.exception("Unable to backfill elapsed forecast target from ECMWF archive")
        archive_update = {"status": "FAILED", "error": str(error)[:1000], "records_saved": 0}
    return {
        "run_id": run_id,
        "input_datetime": input_datetime.isoformat(),
        "target_datetime": target_datetime.isoformat(),
        "model_version": MODEL_VERSION,
        "data_source": "Open-Meteo ECMWF IFS forecast",
        "archive_update": archive_update,
        "predictions": [prediction_payload(row) for row in rows],
        "alerts": [{"grid_id": item.grid_id, "severity": item.severity, "message": item.message} for item in alerts],
    }


@app.get("/api/predictions/latest")
def latest_predictions(db: Session = Depends(get_db)) -> dict:
    rows = RainfallRepository(db).latest_predictions()
    if not rows:
        return {"run_id": None, "predictions": [], "model_version": MODEL_VERSION}
    latest = rows[0]
    return {
        "run_id": latest.run_id,
        "created_at": latest.created_at.isoformat() if latest.created_at else None,
        "input_datetime": latest.input_datetime.isoformat(),
        "target_datetime": latest.target_datetime.isoformat(),
        "model_version": latest.model_version,
        "predictions": [prediction_payload(row) for row in rows],
    }


@app.get("/api/history")
def prediction_history(
    days: int = Query(7, ge=1, le=365),
    grid_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    model_version: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    if start_date or end_date:
        start_at, end_at = resolve_date_window(start_date, end_date, default_days=days)
    else:
        end_at = datetime.now(timezone.utc) + timedelta(hours=1)
        start_at = end_at - timedelta(days=days)
    repository = RainfallRepository(db)
    run_ids, total_count = repository.history_runs(
        start_at=start_at,
        end_at=end_at,
        grid_id=grid_id,
        model_version=model_version,
        limit=limit,
        offset=offset,
    )
    rows = repository.predictions_for_runs(run_ids, grid_id=grid_id)
    grouped: dict[str, list[RainfallPrediction]] = {run_id: [] for run_id in run_ids}
    for row in rows:
        grouped[row.run_id].append(row)
    runs = []
    for run_id in run_ids:
        run_rows = grouped[run_id]
        if not run_rows:
            continue
        first = run_rows[0]
        runs.append({
            "run_id": run_id,
            "created_at": first.created_at.isoformat() if first.created_at else None,
            "input_datetime": first.input_datetime.isoformat(),
            "target_datetime": first.target_datetime.isoformat(),
            "model_version": first.model_version,
            "predictions": [prediction_payload(row) for row in run_rows],
        })
    now = datetime.now(timezone.utc)
    return {
        "days": days,
        "start_date": start_at.isoformat() if start_at else None,
        "end_date": end_at.isoformat() if end_at else None,
        "window_end": now.isoformat(),
        "grid_id": grid_id,
        "model_version": model_version,
        "total_count": total_count,
        "limit": limit,
        "offset": offset,
        "has_more": offset + len(runs) < total_count,
        "run_count": len(runs),
        "grid_prediction_count": len(rows),
        "note": "Mỗi run là một lần dự báo cho giờ target_datetime và gồm tối đa 6 grid. Đây là lượng mưa dự báo mm/h, không phải tổng lượng mưa trong ngày. days lọc theo target_datetime; start_date/end_date cũng lọc theo giờ mục tiêu.",
        "items": runs,
    }


@app.get("/api/alerts")
def alert_history(
    grid_id: str | None = None,
    severity: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    valid_severities = {"warning", "high", "very_high"}
    if severity and severity not in valid_severities:
        raise HTTPException(status_code=422, detail=f"severity phải thuộc {sorted(valid_severities)}.")
    start_at, end_at = resolve_date_window(start_date, end_date, default_days=3650)
    rows, total_count = RainfallRepository(db).alerts(
        grid_id=grid_id,
        severity=severity,
        start_at=start_at,
        end_at=end_at,
        limit=limit,
        offset=offset,
    )
    now = datetime.now(timezone.utc)
    return {"total_count": total_count, "limit": limit, "offset": offset, "has_more": offset + len(rows) < total_count, "items": [{
        "id": row.id,
        "run_id": row.run_id,
        "grid_id": row.grid_id,
        "area_names": area_names_for_grid(row.grid_id),
        "target_datetime": row.target_datetime.isoformat(),
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "predicted_rain_mm_h": row.predicted_rain_mm_h,
        "threshold_mm_h": row.threshold_mm_h,
        "severity": row.severity,
        "message": row.message,
        "status": "active" if _utc_datetime(row.target_datetime) >= now else "expired",
    } for row in rows]}


@app.get("/api/runs")
def forecast_runs(limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)) -> dict:
    rows = db.query(ForecastRun).order_by(desc(ForecastRun.started_at)).limit(limit).all()
    return {"items": [{
        "run_id": row.run_id,
        "started_at": row.started_at.isoformat(),
        "completed_at": row.completed_at.isoformat() if row.completed_at else None,
        "status": row.status,
        "model_version": row.model_version,
        "data_source": row.data_source,
        "predictions_saved": row.predictions_saved,
        "error_message": row.error_message,
    } for row in rows]}


@app.get("/api/status")
def system_status(db: Session = Depends(get_db)) -> dict:
    repository = RainfallRepository(db)
    last_predictions = repository.latest_predictions()
    last_prediction = last_predictions[0] if last_predictions else None
    last_collection = repository.latest_collection_log()
    last_run = repository.latest_run()
    return {
        "model_version": MODEL_VERSION,
        "latest_prediction_at": last_prediction.created_at.isoformat() if last_prediction and last_prediction.created_at else None,
        "latest_input_datetime": last_prediction.input_datetime.isoformat() if last_prediction else None,
        "latest_collection_at": last_collection.completed_at.isoformat() if last_collection and last_collection.completed_at else None,
        "collection_status": last_collection.status if last_collection else "NO_RUN",
        "collection_source": last_collection.source if last_collection else None,
        "latest_forecast_run_at": last_run.started_at.isoformat() if last_run else None,
        "forecast_run_status": last_run.status if last_run else "NO_RUN",
        "forecast_error": last_run.error_message if last_run and last_run.status == "FAILED" else None,
        "forecast_scheduler_enabled": os.getenv("ENABLE_FORECAST_SCHEDULER", "true").lower() in {"1", "true", "yes", "on"},
    }
