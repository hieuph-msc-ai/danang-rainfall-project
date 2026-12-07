"""Coordinate weather data collection from Open-Meteo and storage in PostgreSQL."""

from datetime import date
from sqlalchemy.orm import Session
from app.collector.api_client import OpenMeteoClient
from app.collector.validator import WeatherDataValidator
from app.database.models import Location
from app.repositories.weather_repository import WeatherRepository


class WeatherCollector:
    """
    Coordinate weather data collection from Open-Meteo
    and storage in PostgreSQL.
    """

    def __init__(self, db: Session, client: OpenMeteoClient | None = None):
        self.db = db
        self.client = client or OpenMeteoClient()
        self.repository = WeatherRepository(db)

    def collect_location(
        self, location: Location, start_date: date, end_date: date
    ) -> dict:
        """
        Collect data for a location over the specified date range.
        """

        if start_date > end_date:
            raise ValueError("start_date phải nhỏ hơn hoặc bằng end_date")

        try:
            print(f"\nCollecting: {location.name}")
            print(f"Date range: {start_date} -> {end_date}")

            # 1. Call the Open-Meteo API
            api_response = self.client.get_hourly_weather(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=start_date,
                end_date=end_date,
            )

            # 2. Update grid coordinates if returned by the API
            location.grid_latitude = api_response.get("latitude")
            location.grid_longitude = api_response.get("longitude")

            # 3. Validate and normalize the data
            records = WeatherDataValidator.validate_and_transform(
                api_response=api_response,
                location_id=location.id,
                model=self.client.model,
            )

            # 4. Upsert data into PostgreSQL
            processed = self.repository.upsert_weather_records(records)

            # 5. Commit transaction
            self.db.commit()

            result = {
                "location": location.name,
                "location_id": location.id,
                "records_fetched": len(records),
                "records_processed": processed,
                "status": "SUCCESS",
                "error": None,
            }

            print(f"Fetched: {len(records)}")
            print(f"Processed: {processed}")
            print("Status: SUCCESS")

            return result

        except Exception:
            self.db.rollback()
            raise

    def collect_all_locations(self, start_date: date, end_date: date) -> list[dict]:
        """
        Collect data for all active locations.
        Process each location in a separate transaction.
        """

        locations = (
            self.db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
            .all()
        )

        if not locations:
            raise ValueError("Không tìm thấy location đang hoạt động")

        results = []

        for location in locations:
            try:
                result = self.collect_location(
                    location=location, start_date=start_date, end_date=end_date
                )

            except Exception as error:
                result = {
                    "location": location.name,
                    "location_id": location.id,
                    "records_fetched": 0,
                    "records_processed": 0,
                    "status": "FAILED",
                    "error": str(error),
                }

                print(f"FAILED: {location.name}")
                print(f"Error: {error}")

            results.append(result)

        return results
