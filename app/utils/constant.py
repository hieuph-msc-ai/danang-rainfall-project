from zoneinfo import ZoneInfo

LOCAL_TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

BASE_HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
]

# Additional historical ECMWF IFS variables for next-hour rainfall experiments.
ADDITIONAL_HOURLY_VARIABLES = [
    "dew_point_2m",
    "vapour_pressure_deficit",
    "pressure_msl",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "wind_speed_100m",
    "wind_direction_100m",
    "wind_gusts_10m",
    "boundary_layer_height",
    "total_column_integrated_water_vapour",
]

HOURLY_VARIABLES = BASE_HOURLY_VARIABLES + ADDITIONAL_HOURLY_VARIABLES
