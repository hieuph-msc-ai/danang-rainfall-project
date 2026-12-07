"""Script kiểm tra API Open-Meteo cho tất cả các location trong cơ sở dữ liệu."""
from datetime import datetime, timedelta, timezone
import pandas as pd
from app.collector.api_client import OpenMeteoClient
from app.database.connection import session_local
from app.database.models import Location

def test_locations():
    """Kiểm tra API Open-Meteo cho tất cả các location trong cơ sở dữ liệu."""

    db = session_local()
    client = OpenMeteoClient()

    try:
        locations = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
            .all()
        )

        end_date = (
            datetime.now(timezone.utc).date()
            - timedelta(days=7)
        )

        start_date = end_date - timedelta(days=6)

        results = []

        for location in locations:

            print(f"\nTesting: {location.name}")

            try:
                data = client.get_hourly_weather(
                    latitude=location.latitude,
                    longitude=location.longitude,
                    start_date=start_date,
                    end_date=end_date
                )

                grid_lat = data.get("latitude")
                grid_lon = data.get("longitude")
                location.grid_latitude = grid_lat
                location.grid_longitude = grid_lon

                hourly = data["hourly"]

                record_count = len(hourly["time"])

                rain_missing = pd.Series(
                    hourly.get("rain", [])
                ).isna().sum()

                result = {
                    "location": location.name,
                    "requested_lat": location.latitude,
                    "requested_lon": location.longitude,
                    "grid_lat": grid_lat,
                    "grid_lon": grid_lon,
                    "records": record_count,
                    "rain_missing": int(rain_missing),
                    "status": "SUCCESS"
                }

                results.append(result)

                print("Grid:", grid_lat, grid_lon)
                print("Records:", record_count)
                print("Rain missing:", rain_missing)

            except Exception as error:

                print("ERROR:", error)

                results.append({
                    "location": location.name,
                    "status": "FAILED",
                    "error": str(error)
                })

        db.commit()

        report = pd.DataFrame(results)

        print("\n========== API TEST REPORT ==========")
        print(report.to_string(index=False))

        report.to_csv(
            "api_test_report.csv",
            index=False
        )

    finally:
        client.close()
        db.close()


if __name__ == "__main__":
    test_locations()
