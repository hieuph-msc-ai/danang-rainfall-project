"""Load weather data from PostgreSQL for EDA."""

import pandas as pd
from sqlalchemy import text
from app.database.connection import engine
from analysis.config import WEATHER_MODEL


def load_weather_data() -> pd.DataFrame:
    query = text("""
        SELECT
            w.id,
            w.location_id,
            l.name AS location_name,
            l.latitude,
            l.longitude,
            l.grid_latitude,
            l.grid_longitude,
            l.elevation,
            w.datetime,
            w.temperature_2m,
            w.relative_humidity_2m,
            w.precipitation,
            w.rain,
            w.wind_speed_10m,
            w.wind_direction_10m,
            w.surface_pressure,
            w.cloud_cover,
            w.dew_point_2m,
            w.vapour_pressure_deficit,
            w.pressure_msl,
            w.cloud_cover_low,
            w.cloud_cover_mid,
            w.cloud_cover_high,
            w.wind_speed_100m,
            w.wind_direction_100m,
            w.wind_gusts_10m,
            w.boundary_layer_height,
            w.total_column_integrated_water_vapour,
            w.model
        FROM weather_data w
        JOIN locations l
            ON l.id = w.location_id
        WHERE w.model = :model
        ORDER BY w.location_id, w.datetime
    """)

    with engine.connect() as connection:
        df = pd.read_sql(
            query,
            connection,
            params={"model": WEATHER_MODEL},
        )

    if df.empty:
        raise ValueError("No weather data found in database.")

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
    ).dt.tz_convert("Asia/Ho_Chi_Minh")

    return df
