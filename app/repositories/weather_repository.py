"""Repository quản lý thao tác truy vấn dữ liệu thời tiết."""
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from app.database.models import WeatherData

class WeatherRepository:
    """define WeatherRepository"""
    UPDATE_FIELDS = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "rain",
        "wind_speed_10m",
        "wind_direction_10m",
        "surface_pressure",
        "cloud_cover",
    ]

    def __init__(self, db: Session):
        self.db = db

    def upsert_weather_records(
        self,
        records: list[dict],
        batch_size: int = 1000
    ) -> int:
        """Insert hoặc update dữ liệu thời tiết."""

        if not records:
            return 0

        if batch_size <= 0:
            raise ValueError("batch_size phải lớn hơn 0")

        total_processed = 0

        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]

            stmt = insert(WeatherData).values(batch)

            update_values = {
                field: getattr(stmt.excluded, field)
                for field in self.UPDATE_FIELDS
            }

            stmt = stmt.on_conflict_do_update(
                index_elements=[
                    WeatherData.location_id,
                    WeatherData.datetime,
                    WeatherData.model,
                ],
                set_=update_values
            )

            result = self.db.execute(stmt)
            total_processed += result.rowcount or 0

        return total_processed

    def count_by_location(self, location_id: int) -> int:
        """Đếm số bản ghi của một location."""

        return (
            self.db.query(WeatherData)
            .filter(WeatherData.location_id == location_id)
            .count()
        )

    def get_by_location(
        self,
        location_id: int,
        limit: int = 100
    ) -> list[WeatherData]:
        """Lấy dữ liệu mới nhất của một location."""

        return (
            self.db.query(WeatherData)
            .filter(WeatherData.location_id == location_id)
            .order_by(WeatherData.datetime.desc())
            .limit(limit)
            .all()
        )

    def get_by_date_range(
        self,
        location_id: int,
        start_date,
        end_date
    ) -> list[WeatherData]:
        """Lấy dữ liệu trong khoảng thời gian."""

        return (
            self.db.query(WeatherData)
            .filter(
                WeatherData.location_id == location_id,
                WeatherData.datetime >= start_date,
                WeatherData.datetime <= end_date
            )
            .order_by(WeatherData.datetime.asc())
            .all()
        )

    def count_by_date_range(
        self,
        location_id: int,
        start_date,
        end_date
    ) -> int:
        """Đếm số bản ghi trong khoảng thời gian."""

        return (
            self.db.query(WeatherData)
            .filter(
                WeatherData.location_id == location_id,
                WeatherData.datetime >= start_date,
                WeatherData.datetime <= end_date
            )
            .count()
        )
