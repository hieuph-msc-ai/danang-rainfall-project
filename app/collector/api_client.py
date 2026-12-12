"""Client for calling the Open-Meteo API."""

from datetime import date
import requests
from app.utils.constant import HOURLY_VARIABLES, BASE_URL


class OpenMeteoClient:
    """Client for calling the Open-Meteo API."""

    def __init__(self, model="ecmwf_ifs"):
        self.model = model
        self.session = requests.Session()

    def get_hourly_weather(
        self,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
        hourly_variables: list[str] | None = None,
    ):
        """Fetch hourly weather data from the Open-Meteo API."""
        variables = hourly_variables or HOURLY_VARIABLES
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": ",".join(variables),
            "models": self.model,
            "timezone": "Asia/Ho_Chi_Minh",
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            "cell_selection": "land",
        }

        response = self.session.get(BASE_URL, params=params, timeout=120)

        response.raise_for_status()

        data = response.json()

        if data.get("error"):
            raise ValueError(data.get("reason"))

        if "hourly" not in data:
            raise ValueError("API response does not contain hourly data")

        return data

    def close(self):
        """Close the session when it is no longer in use."""
        self.session.close()
