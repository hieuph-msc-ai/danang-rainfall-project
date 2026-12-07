""" Validator cho dữ liệu thời tiết."""
from datetime import datetime, timezone
from math import isfinite
from typing import Any

# Các biến thời tiết cần thu thập từ Open-Meteo
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
]

class WeatherDataValidator:
    """
    Kiểm tra và chuẩn hóa dữ liệu thời tiết trả về từ Open-Meteo.
    Không thực hiện thao tác lưu database.
    """

    @staticmethod
    def _parse_datetime(value: Any) -> datetime:
        """Chuyển timestamp API thành datetime có timezone UTC."""

        if not isinstance(value, str):
            raise ValueError(f"Timestamp không hợp lệ: {value}")

        try:
            # Hỗ trợ cả dạng có Z, có offset và dạng không có timezone.
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))

            # API được gọi với timezone=UTC.
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)

            return parsed.astimezone(timezone.utc)

        except ValueError as error:
            raise ValueError(
                f"Không thể chuyển timestamp '{value}' thành datetime"
            ) from error

    @staticmethod
    def _parse_numeric(value: Any, variable: str, timestamp: str):
        """
        Chuyển giá trị thời tiết thành số thực.

        None/NaN được giữ thành None để lưu SQL NULL.
        Giá trị không phải số hoặc vô hạn sẽ báo lỗi.
        """

        if value is None:
            return None

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Giá trị không hợp lệ: {variable}={value}, "
                f"timestamp={timestamp}"
            )

        value = float(value)

        if value != value:  # Kiểm tra NaN
            return None

        if not isfinite(value):
            raise ValueError(
                f"Giá trị vô hạn: {variable}={value}, "
                f"timestamp={timestamp}"
            )

        return value

    @classmethod
    def validate_and_transform(
        cls,
        api_response: dict,
        location_id: int,
        model: str
    ) -> list[dict]:
        """
        Kiểm tra response API và chuyển thành danh sách records
        có cấu trúc tương thích với bảng weather_data.
        """

        # 1. Kiểm tra cấu trúc response
        if not isinstance(api_response, dict):
            raise ValueError("API response phải là dictionary")

        if api_response.get("error"):
            raise ValueError(
                f"Open-Meteo API error: {api_response.get('reason')}"
            )

        hourly = api_response.get("hourly")

        if not isinstance(hourly, dict):
            raise ValueError("API response không có dữ liệu hourly")

        # 2. Kiểm tra trường thời gian
        timestamps = hourly.get("time")

        if not isinstance(timestamps, list) or not timestamps:
            raise ValueError("Không có dữ liệu hourly.time")

        # 3. Kiểm tra các biến thời tiết
        for variable in HOURLY_VARIABLES:
            if variable not in hourly:
                raise ValueError(
                    f"API response thiếu biến thời tiết: {variable}"
                )

            if not isinstance(hourly[variable], list):
                raise ValueError(
                    f"Dữ liệu {variable} không phải danh sách"
                )

            if len(hourly[variable]) != len(timestamps):
                raise ValueError(
                    f"Số lượng dữ liệu {variable} không khớp với time"
                )

        # 4. Chuyển đổi và kiểm tra timestamp
        parsed_timestamps = [
            cls._parse_datetime(value) for value in timestamps
        ]

        if len(set(parsed_timestamps)) != len(parsed_timestamps):
            raise ValueError("Phát hiện timestamp bị trùng lặp")

        if parsed_timestamps != sorted(parsed_timestamps):
            raise ValueError("Timestamp không theo thứ tự tăng dần")

        # 5. Chuẩn hóa thành records
        records = []

        for index, timestamp in enumerate(parsed_timestamps):
            record = {
                "location_id": location_id,
                "datetime": timestamp,
                "model": model,
            }

            for variable in HOURLY_VARIABLES:
                record[variable] = cls._parse_numeric(
                    hourly[variable][index],
                    variable,
                    timestamps[index]
                )

            records.append(record)

        return records