"""Script kiểm tra repository WeatherRepository."""
from datetime import date
from app.collector.api_client import OpenMeteoClient
from app.collector.validator import WeatherDataValidator
from app.repositories.weather_repository import WeatherRepository
from app.database.connection import session_local
from app.database.models import Location


def test_repository():
    """Kiểm tra repository WeatherRepository."""
    db = session_local()
    client = OpenMeteoClient()

    try:
        # 1. Lấy location đầu tiên
        location = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
            .first()
        )

        if not location:
            raise ValueError("Không tìm thấy location")

        start_date = date(2025, 1, 1)
        end_date = date(2025, 1, 7)

        print(f"Location: {location.name}")
        print(f"Date range: {start_date} -> {end_date}")

        # 2. Gọi API
        api_response = client.get_hourly_weather(
            latitude=location.latitude,
            longitude=location.longitude,
            start_date=start_date,
            end_date=end_date
        )

        # 3. Validate dữ liệu
        records = WeatherDataValidator.validate_and_transform(
            api_response=api_response,
            location_id=location.id,
            model=client.model
        )

        print(f"\nValidated records: {len(records)}")

        # 4. Lưu PostgreSQL
        repository = WeatherRepository(db)

        try:
            processed = repository.upsert_weather_records(records)

            db.commit()

            print(f"Processed records: {processed}")

        except Exception:
            db.rollback()
            raise

        # 5. Kiểm tra số lượng bản ghi
        total = repository.count_by_location(location.id)

        print(f"Total records in database: {total}")

        # 6. Kiểm tra một số bản ghi
        saved_records = repository.get_by_location(
            location_id=location.id,
            limit=5
        )

        print("\nLatest 5 records:")

        for record in saved_records:
            print(
                record.datetime,
                "| Rain:", record.rain,
                "| Temperature:", record.temperature_2m
            )

        print("\nREPOSITORY TEST PASSED")

    finally:
        client.close()
        db.close()


if __name__ == "__main__":
    test_repository()