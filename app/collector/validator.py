"""Validator for weather data."""

from datetime import datetime, timezone
from math import isfinite
from typing import Any
from app.utils.constant import HOURLY_VARIABLES, LOCAL_TIMEZONE


class WeatherDataValidator:
    """
    Validate and normalize weather data returned by Open-Meteo.
    Does not perform database writes.
    """

    @staticmethod
    def _parse_datetime(value: Any) -> datetime:
        """Convert an API timestamp to a UTC-aware datetime."""

        if not isinstance(value, str):
            raise ValueError(f"Timestamp không hợp lệ: {value}")

        try:
            # Support Z suffixes, explicit offsets, and timestamps without a timezone.
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))

            # Open-Meteo returns local timestamps when timezone=Asia/Ho_Chi_Minh.
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=LOCAL_TIMEZONE)

            # Normalize all timestamps to UTC before storing in PostgreSQL.
            return parsed.astimezone(timezone.utc)

        except ValueError as error:
            raise ValueError(
                f"Không thể chuyển timestamp '{value}' thành datetime"
            ) from error

    @staticmethod
    def _parse_numeric(value: Any, variable: str, timestamp: str):
        """
        Convert a weather value to a float.

        Preserve None/NaN as None so they can be stored as SQL NULL.
        Raise an error for non-numeric or infinite values.
        """

        if value is None:
            return None

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Giá trị không hợp lệ: {variable}={value}, timestamp={timestamp}"
            )

        value = float(value)

        if value != value:  # Check for NaN
            return None

        if not isfinite(value):
            raise ValueError(
                f"Giá trị vô hạn: {variable}={value}, timestamp={timestamp}"
            )

        return value

    @classmethod
    def validate_and_transform(
        cls,
        api_response: dict,
        location_id: int,
        model: str,
        variables: list[str] | None = None,
    ) -> list[dict]:
        """
        Validate the API response and convert it to a list of records
        compatible with the weather_data table.
        """

        # 1. Validate the response structure
        if not isinstance(api_response, dict):
            raise ValueError("API response phải là dictionary")

        if api_response.get("error"):
            raise ValueError(f"Open-Meteo API error: {api_response.get('reason')}")

        hourly = api_response.get("hourly")
        variables = variables or HOURLY_VARIABLES

        if not isinstance(hourly, dict):
            raise ValueError("API response không có dữ liệu hourly")

        # 2. Validate the time field
        timestamps = hourly.get("time")

        if not isinstance(timestamps, list) or not timestamps:
            raise ValueError("Không có dữ liệu hourly.time")

        # 3. Validate the weather variables
        for variable in variables:
            if variable not in hourly:
                raise ValueError(f"API response thiếu biến thời tiết: {variable}")

            if not isinstance(hourly[variable], list):
                raise ValueError(f"Dữ liệu {variable} không phải danh sách")

            if len(hourly[variable]) != len(timestamps):
                raise ValueError(f"Số lượng dữ liệu {variable} không khớp với time")

        # 4. Convert and validate timestamps
        parsed_timestamps = [cls._parse_datetime(value) for value in timestamps]

        if len(set(parsed_timestamps)) != len(parsed_timestamps):
            raise ValueError("Phát hiện timestamp bị trùng lặp")

        if parsed_timestamps != sorted(parsed_timestamps):
            raise ValueError("Timestamp không theo thứ tự tăng dần")

        # 5. Normalize into records
        records = []

        for index, timestamp in enumerate(parsed_timestamps):
            record = {
                "location_id": location_id,
                "datetime": timestamp,
                "model": model,
            }

            for variable in variables:
                record[variable] = cls._parse_numeric(
                    hourly[variable][index], variable, timestamps[index]
                )

            records.append(record)

        return records
