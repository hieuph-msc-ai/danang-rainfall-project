"""Test the WeatherDataValidator."""

from datetime import datetime, timedelta, timezone
from app.collector.api_client import OpenMeteoClient
from app.collector.validator import WeatherDataValidator
from app.database.connection import session_local
from app.database.models import Location


def test_validator():
    """Test the WeatherDataValidator."""
    db = session_local()
    client = OpenMeteoClient()

    try:
        # Get a location for testing
        location = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
            .first()
        )

        if not location:
            raise ValueError("Không tìm thấy location trong database")

        # Get data for the most recent 7 days
        end_date = datetime.now(timezone.utc).date() - timedelta(days=7)
        start_date = end_date - timedelta(days=6)

        print(f"Testing location: {location.name}")
        print(f"Date range: {start_date} -> {end_date}")

        # Call the Open-Meteo API
        api_response = client.get_hourly_weather(
            latitude=location.latitude,
            longitude=location.longitude,
            start_date=start_date,
            end_date=end_date,
        )

        # Validate and normalize the data
        records = WeatherDataValidator.validate_and_transform(
            api_response=api_response, location_id=location.id, model=client.model
        )

        # Summarize the results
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
            missing_count = sum(record[variable] is None for record in records)

            print(f"{variable}: {missing_count}")

        print("\nVALIDATOR TEST PASSED")

    finally:
        client.close()
        db.close()


if __name__ == "__main__":
    test_validator()
