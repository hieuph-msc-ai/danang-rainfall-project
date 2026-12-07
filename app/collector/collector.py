"""Module điều phối quá trình thu thập dữ liệu thời tiết từ Open-Meteo và lưu vào PostgreSQL."""
from datetime import date
from sqlalchemy.orm import Session
from app.collector.api_client import OpenMeteoClient
from app.collector.validator import WeatherDataValidator
from app.database.models import Location
from app.repositories.weather_repository import WeatherRepository


class WeatherCollector:
    """
    Điều phối quá trình thu thập dữ liệu thời tiết
    từ Open-Meteo và lưu vào PostgreSQL.
    """

    def __init__(
        self,
        db: Session,
        client: OpenMeteoClient | None = None
    ):
        self.db = db
        self.client = client or OpenMeteoClient()
        self.repository = WeatherRepository(db)

    def collect_location(
        self,
        location: Location,
        start_date: date,
        end_date: date
    ) -> dict:
        """
        Thu thập dữ liệu cho một location trong khoảng ngày chỉ định.
        """

        if start_date > end_date:
            raise ValueError("start_date phải nhỏ hơn hoặc bằng end_date")

        try:
            print(f"\nCollecting: {location.name}")
            print(f"Date range: {start_date} -> {end_date}")

            # 1. Gọi Open-Meteo API
            api_response = self.client.get_hourly_weather(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=start_date,
                end_date=end_date
            )

            # 2. Cập nhật tọa độ grid nếu API trả về
            location.grid_latitude = api_response.get("latitude")
            location.grid_longitude = api_response.get("longitude")

            # 3. Validate và chuẩn hóa dữ liệu
            records = WeatherDataValidator.validate_and_transform(
                api_response=api_response,
                location_id=location.id,
                model=self.client.model
            )

            # 4. UPSERT vào PostgreSQL
            processed = self.repository.upsert_weather_records(records)

            # 5. Commit transaction
            self.db.commit()

            result = {
                "location": location.name,
                "location_id": location.id,
                "records_fetched": len(records),
                "records_processed": processed,
                "status": "SUCCESS",
                "error": None
            }

            print(f"Fetched: {len(records)}")
            print(f"Processed: {processed}")
            print("Status: SUCCESS")

            return result

        except Exception:
            self.db.rollback()
            raise

    def collect_all_locations(
        self,
        start_date: date,
        end_date: date
    ) -> list[dict]:
        """
        Thu thập dữ liệu cho tất cả location đang hoạt động.
        Mỗi location được xử lý trong transaction riêng.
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
                    location=location,
                    start_date=start_date,
                    end_date=end_date
                )

            except Exception as error:
                result = {
                    "location": location.name,
                    "location_id": location.id,
                    "records_fetched": 0,
                    "records_processed": 0,
                    "status": "FAILED",
                    "error": str(error)
                }

                print(f"FAILED: {location.name}")
                print(f"Error: {error}")

            results.append(result)

        return results
