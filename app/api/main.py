"""FastAPI endpoints for rainfall inference and dashboard data."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import logging
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.database.connection import Base, engine, get_db, session_local
from app.database import models as _models  # noqa: F401
from app.database.models import DataCollectionLog, ForecastRun, RainfallAlert, RainfallPrediction
from app.config.locations import LOCATIONS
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
    if rain < 5:
        return "Mưa nhỏ"
    if rain < 10:
        return "Mưa vừa"
    if rain < 25:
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
        if rain >= 5:
            severity = "warning" if rain < 10 else "high" if rain < 25 else "very_high"
            alerts.append(RainfallAlert(
                run_id=run_id,
                grid_id=result["grid_id"],
                target_datetime=target_datetime,
                predicted_rain_mm_h=rain,
                threshold_mm_h=5.0,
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
    return {
        "run_id": run_id,
        "input_datetime": input_datetime.isoformat(),
        "target_datetime": target_datetime.isoformat(),
        "model_version": MODEL_VERSION,
        "data_source": "Open-Meteo ECMWF IFS forecast",
        "predictions": [prediction_payload(row) for row in rows],
        "alerts": [{"grid_id": item.grid_id, "severity": item.severity, "message": item.message} for item in alerts],
    }


@app.get("/api/predictions/latest")
def latest_predictions(db: Session = Depends(get_db)) -> dict:
    latest = db.query(RainfallPrediction).order_by(desc(RainfallPrediction.created_at)).first()
    if latest is None:
        return {"run_id": None, "predictions": [], "model_version": MODEL_VERSION}
    rows = db.query(RainfallPrediction).filter(RainfallPrediction.run_id == latest.run_id).order_by(RainfallPrediction.grid_id).all()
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
    db: Session = Depends(get_db),
) -> dict:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    query = db.query(RainfallPrediction).filter(RainfallPrediction.created_at >= since)
    if grid_id:
        query = query.filter(RainfallPrediction.grid_id == grid_id)
    rows = query.order_by(
        RainfallPrediction.created_at.asc(),
        RainfallPrediction.grid_id.asc(),
    ).limit(5000).all()
    grouped: dict[str, list[RainfallPrediction]] = {}
    for row in rows:
        grouped.setdefault(row.run_id, []).append(row)
    runs = []
    for run_id, run_rows in grouped.items():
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
        "window_start": since.isoformat(),
        "window_end": now.isoformat(),
        "run_count": len(runs),
        "grid_prediction_count": len(rows),
        "note": "Mỗi run là một lần dự báo cho giờ target_datetime và gồm tối đa 6 grid. Đây là lượng mưa dự báo mm/h, không phải tổng lượng mưa trong ngày. days chỉ lọc các run đã lưu theo created_at; không tạo lại dữ liệu lịch sử.",
        "items": runs,
    }


@app.get("/api/alerts")
def alert_history(limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)) -> dict:
    rows = db.query(RainfallAlert).order_by(desc(RainfallAlert.created_at)).limit(limit).all()
    return {"items": [{
        "id": row.id,
        "run_id": row.run_id,
        "grid_id": row.grid_id,
        "target_datetime": row.target_datetime.isoformat(),
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "predicted_rain_mm_h": row.predicted_rain_mm_h,
        "threshold_mm_h": row.threshold_mm_h,
        "severity": row.severity,
        "message": row.message,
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
    last_prediction = db.query(RainfallPrediction).order_by(desc(RainfallPrediction.created_at)).first()
    last_collection = db.query(DataCollectionLog).order_by(desc(DataCollectionLog.started_at)).first()
    last_run = db.query(ForecastRun).order_by(desc(ForecastRun.started_at)).first()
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
