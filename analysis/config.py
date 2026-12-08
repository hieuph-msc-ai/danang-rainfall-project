"""Configuration for exploratory data analysis."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "analysis" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WEATHER_MODEL = "ecmwf_ifs"
WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
]

RAINFALL_THRESHOLDS = [1, 10, 25, 50]

CORRELATION_VARIABLES = [
    "rain",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure",
    "cloud_cover",
    "wind_direction_sin",
    "wind_direction_cos",
]

