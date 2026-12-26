"""Repository for managing collected weather data queries."""

from sqlalchemy import bindparam, case, func, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from app.database.models import Location, WeatherData
from app.config.locations import LOCATIONS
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
            .values({field: bindparam(f"value_{field}") for field in fields})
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

    def grid_history(
        self,
        *,
        start_at,
        end_at,
        grid_id: str | None,
        model: str,
        limit: int,
        offset: int,
    ) -> tuple[list[dict], int]:
        """Read archived weather_data grouped into the six training grids."""
        location_to_grid = {location["name"]: location["grid_id"] for location in LOCATIONS}
        grid_to_locations: dict[str, list[str]] = {}
        for location_name, location_grid in location_to_grid.items():
            grid_to_locations.setdefault(location_grid, []).append(location_name)
        if grid_id and grid_id not in grid_to_locations:
            return [], 0

        selected_names = grid_to_locations.get(grid_id, list(location_to_grid)) if grid_id else list(location_to_grid)
        grid_expression = case(location_to_grid, value=Location.name, else_=None)
        query = (
            self.db.query(
                grid_expression.label("grid_id"),
                WeatherData.datetime.label("datetime"),
                func.avg(WeatherData.rain).label("rain_mm_h"),
                func.avg(WeatherData.precipitation).label("precipitation_mm"),
                func.count(WeatherData.id).label("source_rows"),
            )
            .join(Location, Location.id == WeatherData.location_id)
            .filter(
                Location.name.in_(selected_names),
                WeatherData.model == model,
                WeatherData.datetime >= start_at,
                WeatherData.datetime <= end_at,
            )
            .group_by(grid_expression, WeatherData.datetime)
        )
        total_count = query.count()
        rows = (
            query.order_by(WeatherData.datetime.desc(), grid_expression.asc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return [{
            "grid_id": row.grid_id,
            "datetime": row.datetime,
            "rain_mm_h": row.rain_mm_h,
            "precipitation_mm": row.precipitation_mm,
            "source_rows": row.source_rows,
        } for row in rows], total_count
