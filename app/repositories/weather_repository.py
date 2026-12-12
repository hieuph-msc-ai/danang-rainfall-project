"""Repository for managing weather data queries."""

from sqlalchemy import bindparam, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from app.database.models import WeatherData
from app.utils.constant import HOURLY_VARIABLES


class WeatherRepository:
    """define WeatherRepository"""

    def __init__(self, db: Session):
        self.db = db

    def upsert_weather_records(
        self, records: list[dict], batch_size: int = 1000
    ) -> int:
        """Insert or update weather data."""

        if not records:
            return 0

        if batch_size <= 0:
            raise ValueError("batch_size phải lớn hơn 0")

        total_processed = 0

        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]

            stmt = insert(WeatherData).values(batch)

            update_values = {
                field: getattr(stmt.excluded, field) for field in HOURLY_VARIABLES
            }

            stmt = stmt.on_conflict_do_update(
                index_elements=[
                    WeatherData.location_id,
                    WeatherData.datetime,
                    WeatherData.model,
                ],
                set_=update_values,
            )

            result = self.db.execute(stmt)
            total_processed += result.rowcount or 0

        return total_processed

    def update_existing_weather_fields(
        self,
        records: list[dict],
        fields: list[str],
        batch_size: int = 1000,
    ) -> int:
        """Update selected columns on existing location/time/model rows only."""
        if not records:
            return 0
        if batch_size <= 0:
            raise ValueError("batch_size phải lớn hơn 0")

        allowed_fields = set(HOURLY_VARIABLES)
        unknown_fields = set(fields) - allowed_fields
        if unknown_fields:
            raise ValueError(f"Unknown weather fields: {sorted(unknown_fields)}")

        table = WeatherData.__table__
        statement = (
            update(table)
            .where(
                table.c.location_id == bindparam("key_location_id"),
                table.c.datetime == bindparam("key_datetime"),
                table.c.model == bindparam("key_model"),
            )
            .values(
                {
                    field: bindparam(f"value_{field}")
                    for field in fields
                }
            )
        )

        total_updated = 0
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            parameters = []
            for record in batch:
                item = {
                    "key_location_id": record["location_id"],
                    "key_datetime": record["datetime"],
                    "key_model": record["model"],
                }
                item.update({f"value_{field}": record[field] for field in fields})
                parameters.append(item)
            result = self.db.execute(statement, parameters)
            total_updated += result.rowcount or 0

        return total_updated

    def count_by_location(self, location_id: int) -> int:
        """Count records for a location."""

        return (
            self.db.query(WeatherData)
            .filter(WeatherData.location_id == location_id)
            .count()
        )

    def get_by_location(self, location_id: int, limit: int = 100) -> list[WeatherData]:
        """Get the latest data for a location."""

        return (
            self.db.query(WeatherData)
            .filter(WeatherData.location_id == location_id)
            .order_by(WeatherData.datetime.desc())
            .limit(limit)
            .all()
        )

    def get_by_date_range(
        self, location_id: int, start_date, end_date
    ) -> list[WeatherData]:
        """Get data within a date range."""

        return (
            self.db.query(WeatherData)
            .filter(
                WeatherData.location_id == location_id,
                WeatherData.datetime >= start_date,
                WeatherData.datetime <= end_date,
            )
            .order_by(WeatherData.datetime.asc())
            .all()
        )

    def count_by_date_range(self, location_id: int, start_date, end_date) -> int:
        """Count records within a date range."""

        return (
            self.db.query(WeatherData)
            .filter(
                WeatherData.location_id == location_id,
                WeatherData.datetime >= start_date,
                WeatherData.datetime <= end_date,
            )
            .count()
        )
