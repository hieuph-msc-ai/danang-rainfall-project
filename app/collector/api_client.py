"""Client để gọi API từ Open-Meteo."""
from datetime import date
import requests


BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover"
]


class OpenMeteoClient:
    """Client để gọi API từ Open-Meteo."""

    def __init__(self, model="ecmwf_ifs"):
        self.model = model
        self.session = requests.Session()

    def get_hourly_weather(
        self,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date
    ):
        """Lấy dữ liệu thời tiết hàng giờ từ Open-Meteo API."""
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": ",".join(HOURLY_VARIABLES),
            "models": self.model,
            "timezone": "UTC",
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            "cell_selection": "land"
        }

        response = self.session.get(
            BASE_URL,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        data = response.json()

        if data.get("error"):
            raise ValueError(data.get("reason"))

        if "hourly" not in data:
            raise ValueError("API response does not contain hourly data")

        return data

    def close(self):
        """Đóng session khi không còn sử dụng."""
        self.session.close()
