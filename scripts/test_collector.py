"""Script kiểm thử Collector thu thập dữ liệu thời tiết từ Open-Meteo và lưu vào PostgreSQL."""
from datetime import date, datetime, timezone
from app.collector.api_client import OpenMeteoClient
from app.collector.collector import WeatherCollector
from app.database.connection import session_local
from app.database.models import Location
from app.repositories.weather_repository import WeatherRepository


def test_collector():
    """Kiểm thử Collector thu thập dữ liệu thời tiết từ Open-Meteo và lưu vào PostgreSQL."""
    db = session_local()
    client = OpenMeteoClient()

    try:
        # 1. Lấy một location
        location = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
            .first()
        )

        if not location:
            raise ValueError("Không tìm thấy location")

        # 2. Chọn khoảng thời gian kiểm thử cố định
        start_date = date(2025, 1, 1)
        end_date = date(2025, 1, 7)

        start_datetime = datetime(
            2025, 1, 1, 0, 0,
            tzinfo=timezone.utc
        )

        end_datetime = datetime(
            2025, 1, 7, 23, 0,
            tzinfo=timezone.utc
        )

        print("========== COLLECTOR TEST ==========")
        print(f"Location: {location.name}")

        # 3. Khởi tạo Collector
        collector = WeatherCollector(
            db=db,
            client=client
        )

        # 4. Thu thập dữ liệu
        result = collector.collect_location(
            location=location,
            start_date=start_date,
            end_date=end_date
        )

        # 5. Kiểm tra dữ liệu trong PostgreSQL
        repository = WeatherRepository(db)

        total_records = repository.count_by_date_range(
            location_id=location.id,
            start_date=start_datetime,
            end_date=end_datetime
        )

        print("\n========== DATABASE REPORT ==========")
        print(f"Fetched records: {result['records_fetched']}")
        print(f"Processed records: {result['records_processed']}")
        print(f"Records in database: {total_records}")

        assert result["status"] == "SUCCESS"
        assert result["records_fetched"] == 168
        assert total_records == 168

        print("\nCOLLECTOR TEST PASSED")

    finally:
        client.close()
        db.close()


if __name__ == "__main__":
    test_collector()
