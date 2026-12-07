"""Script kiểm tra validator WeatherDataValidator."""
from datetime import datetime, timedelta, timezone
from app.collector.api_client import OpenMeteoClient
from app.collector.validator import WeatherDataValidator
from app.database.connection import session_local
from app.database.models import Location


def test_validator():
    """Kiểm tra validator WeatherDataValidator."""
    db = session_local()
    client = OpenMeteoClient()

    try:
        # Lấy một location để kiểm thử
        location = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
            .first()
        )

        if not location:
            raise ValueError("Không tìm thấy location trong database")

        # Lấy dữ liệu 7 ngày gần nhất
        end_date = datetime.now(timezone.utc).date() - timedelta(days=7)
        start_date = end_date - timedelta(days=6)

        print(f"Testing location: {location.name}")
        print(f"Date range: {start_date} -> {end_date}")

        # Gọi Open-Meteo API
        api_response = client.get_hourly_weather(
            latitude=location.latitude,
            longitude=location.longitude,
            start_date=start_date,
            end_date=end_date
        )

        # Kiểm tra và chuẩn hóa dữ liệu
        records = WeatherDataValidator.validate_and_transform(
            api_response=api_response,
            location_id=location.id,
            model=client.model
        )

        # Thống kê kết quả
        print("\n========== VALIDATOR REPORT ==========")
        print(f"Location: {location.name}")
        print(f"Total records: {len(records)}")

        print("\nFirst record:")
        print(records[0])

        print("\nLast record:")
        print(records[-1])

        print("\nMissing values:")

        for variable in [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "rain",
            "wind_speed_10m",
            "wind_direction_10m",
            "surface_pressure",
            "cloud_cover",
        ]:
            missing_count = sum(
                record[variable] is None for record in records
            )

            print(f"{variable}: {missing_count}")

        print("\nVALIDATOR TEST PASSED")

    finally:
        client.close()
        db.close()


if __name__ == "__main__":
    test_validator()