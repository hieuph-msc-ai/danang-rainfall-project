"""Database queries for forecast runs, predictions and rainfall alerts."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.models import DataCollectionLog, ForecastRun, RainfallAlert, RainfallPrediction


class RainfallRepository:
    def __init__(self, db: Session):
        self.db = db

    def latest_run(self) -> ForecastRun | None:
        return (
            self.db.query(ForecastRun)
            .order_by(ForecastRun.started_at.desc())
            .first()
        )

    def latest_collection_log(self) -> DataCollectionLog | None:
        return (
            self.db.query(DataCollectionLog)
            .order_by(DataCollectionLog.started_at.desc())
            .first()
        )

    def latest_predictions(self) -> list[RainfallPrediction]:
        latest = (
            self.db.query(RainfallPrediction.run_id)
            .order_by(RainfallPrediction.created_at.desc())
            .first()
        )
        if latest is None:
            return []
        return self.predictions_for_run(latest[0])

    def predictions_for_run(self, run_id: str, grid_id: str | None = None) -> list[RainfallPrediction]:
        query = self.db.query(RainfallPrediction).filter(RainfallPrediction.run_id == run_id)
        if grid_id:
            query = query.filter(RainfallPrediction.grid_id == grid_id)
        return query.order_by(RainfallPrediction.grid_id.asc()).all()

    def prediction_for_grid(self, grid_id: str) -> RainfallPrediction | None:
        return (
            self.db.query(RainfallPrediction)
            .filter(RainfallPrediction.grid_id == grid_id)
            .order_by(RainfallPrediction.created_at.desc())
            .first()
        )

    def prediction_history_rows(
        self,
        *,
        start_at: datetime | None,
        end_at: datetime | None,
        grid_id: str | None,
        model_version: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[RainfallPrediction], int]:
        query = self.db.query(RainfallPrediction)
        if start_at is not None:
            query = query.filter(RainfallPrediction.target_datetime >= start_at)
        if end_at is not None:
            query = query.filter(RainfallPrediction.target_datetime <= end_at)
        if grid_id:
            query = query.filter(RainfallPrediction.grid_id == grid_id)
        if model_version:
            query = query.filter(RainfallPrediction.model_version == model_version)
        total_count = query.count()
        rows = (
            query.order_by(RainfallPrediction.target_datetime.desc(), RainfallPrediction.grid_id.asc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return rows, total_count

    def history_runs(
        self,
        *,
        start_at: datetime | None,
        end_at: datetime | None,
        grid_id: str | None,
        model_version: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[str], int]:
        query = self.db.query(
            RainfallPrediction.run_id.label("run_id"),
            func.max(RainfallPrediction.target_datetime).label("target_datetime"),
        )
        if start_at is not None:
            query = query.filter(RainfallPrediction.target_datetime >= start_at)
        if end_at is not None:
            query = query.filter(RainfallPrediction.target_datetime <= end_at)
        if grid_id:
            query = query.filter(RainfallPrediction.grid_id == grid_id)
        if model_version:
            query = query.filter(RainfallPrediction.model_version == model_version)
        grouped = query.group_by(RainfallPrediction.run_id)
        total_count = grouped.count()
        page = grouped.order_by(func.max(RainfallPrediction.target_datetime).desc()).offset(offset).limit(limit).all()
        return [row.run_id for row in page], total_count

    def predictions_for_runs(
        self,
        run_ids: list[str],
        grid_id: str | None = None,
    ) -> list[RainfallPrediction]:
        if not run_ids:
            return []
        query = self.db.query(RainfallPrediction).filter(RainfallPrediction.run_id.in_(run_ids))
        if grid_id:
            query = query.filter(RainfallPrediction.grid_id == grid_id)
        return query.order_by(
            RainfallPrediction.target_datetime.desc(),
            RainfallPrediction.grid_id.asc(),
        ).all()

    def prediction_count_for_run(self, run_id: str) -> int:
        return self.db.query(RainfallPrediction).filter(RainfallPrediction.run_id == run_id).count()

    def alert_count_for_run(self, run_id: str) -> int:
        return self.db.query(RainfallAlert).filter(RainfallAlert.run_id == run_id).count()

    def alerts(
        self,
        *,
        grid_id: str | None,
        severity: str | None,
        start_at: datetime | None,
        end_at: datetime | None,
        limit: int,
        offset: int,
    ) -> tuple[list[RainfallAlert], int]:
        query = self.db.query(RainfallAlert)
        if grid_id:
            query = query.filter(RainfallAlert.grid_id == grid_id)
        if severity:
            query = query.filter(RainfallAlert.severity == severity)
        if start_at is not None:
            query = query.filter(RainfallAlert.created_at >= start_at)
        if end_at is not None:
            query = query.filter(RainfallAlert.created_at <= end_at)
        total_count = query.count()
        rows = query.order_by(RainfallAlert.created_at.desc()).offset(offset).limit(limit).all()
        return rows, total_count
