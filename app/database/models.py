"""Database models implemented with SQLAlchemy ORM."""

from sqlalchemy import (
    Column,
    Integer,
    BigInteger,
    String,
    Float,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    UniqueConstraint,
    Index,
    Text,
    text,
)
from sqlalchemy.orm import relationship
from app.database.connection import Base


class Location(Base):
    """Model representing a location in the database."""

    __tablename__ = "locations"

    id = Column(Integer, primary_key=True, index=True)

    name = Column(String(100), unique=True, nullable=False)

    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

    # Actual model grid coordinates returned by API
    grid_latitude = Column(Float, nullable=True)
    grid_longitude = Column(Float, nullable=True)

    is_active = Column(Boolean, default=True, nullable=False)
    elevation = Column(Float, nullable=True)

    created_at = Column(
        DateTime(timezone=True), server_default=text("CURRENT_TIMESTAMP")
    )

    weather_records = relationship("WeatherData", back_populates="location")


class WeatherData(Base):
    """Model representing hourly weather data for a location."""

    __tablename__ = "weather_data"

    id = Column(BigInteger, primary_key=True, autoincrement=True)

    location_id = Column(
        Integer, ForeignKey("locations.id", ondelete="CASCADE"), nullable=False
    )

    datetime = Column(DateTime(timezone=True), nullable=False)

    temperature_2m = Column(Float, nullable=True)
    relative_humidity_2m = Column(Float, nullable=True)

    precipitation = Column(Float, nullable=True)
    rain = Column(Float, nullable=True)

    wind_speed_10m = Column(Float, nullable=True)
    wind_direction_10m = Column(Float, nullable=True)

    surface_pressure = Column(Float, nullable=True)
    cloud_cover = Column(Float, nullable=True)

    dew_point_2m = Column(Float, nullable=True)
    vapour_pressure_deficit = Column(Float, nullable=True)
    pressure_msl = Column(Float, nullable=True)
    cloud_cover_low = Column(Float, nullable=True)
    cloud_cover_mid = Column(Float, nullable=True)
    cloud_cover_high = Column(Float, nullable=True)
    wind_speed_100m = Column(Float, nullable=True)
    wind_direction_100m = Column(Float, nullable=True)
    wind_gusts_10m = Column(Float, nullable=True)
    boundary_layer_height = Column(Float, nullable=True)
    total_column_integrated_water_vapour = Column(Float, nullable=True)

    model = Column(String(50), nullable=False)

    created_at = Column(
        DateTime(timezone=True), server_default=text("CURRENT_TIMESTAMP")
    )

    updated_at = Column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP"),
    )

    location = relationship("Location", back_populates="weather_records")

    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "datetime",
            "model",
            name="uq_weather_location_datetime_model",
        ),
        Index("idx_weather_location_datetime", "location_id", "datetime"),
    )


class DataCollectionLog(Base):
    """Model representing a weather data collection log."""

    __tablename__ = "data_collection_logs"

    id = Column(BigInteger, primary_key=True, autoincrement=True)

    location_id = Column(
        Integer, ForeignKey("locations.id", ondelete="SET NULL"), nullable=True
    )

    source = Column(String(100), nullable=False, default="open-meteo-archive")

    model = Column(String(50), nullable=True)

    requested_start_date = Column(Date, nullable=True)
    requested_end_date = Column(Date, nullable=True)

    started_at = Column(
        DateTime(timezone=True), server_default=text("CURRENT_TIMESTAMP")
    )

    completed_at = Column(DateTime(timezone=True), nullable=True)

    status = Column(String(30), nullable=False)

    records_fetched = Column(Integer, nullable=False, default=0)

    error_message = Column(Text, nullable=True)


class RainfallPrediction(Base):
    """Persisted next-hour prediction produced by a frozen model bundle."""

    __tablename__ = "rainfall_predictions"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    run_id = Column(String(36), nullable=False, index=True)
    grid_id = Column(String(80), nullable=False, index=True)
    grid_latitude = Column(Float, nullable=False)
    grid_longitude = Column(Float, nullable=False)
    input_datetime = Column(DateTime(timezone=True), nullable=False)
    target_datetime = Column(DateTime(timezone=True), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), server_default=text("CURRENT_TIMESTAMP"), nullable=False)
    predicted_rain_mm_h = Column(Float, nullable=False)
    wet_probability = Column(Float, nullable=False)
    predicted_wet = Column(Boolean, nullable=False)
    model_version = Column(String(100), nullable=False)
    data_source = Column(String(100), nullable=False, default="open-meteo-ecmwf-ifs-forecast")

    __table_args__ = (
        Index("idx_rainfall_prediction_grid_target", "grid_id", "target_datetime"),
    )


class RainfallAlert(Base):
    """Rain threshold alerts generated from persisted predictions."""

    __tablename__ = "rainfall_alerts"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    run_id = Column(String(36), nullable=False, index=True)
    grid_id = Column(String(80), nullable=False, index=True)
    target_datetime = Column(DateTime(timezone=True), nullable=False)
    predicted_rain_mm_h = Column(Float, nullable=False)
    threshold_mm_h = Column(Float, nullable=False)
    severity = Column(String(20), nullable=False)
    message = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=text("CURRENT_TIMESTAMP"), nullable=False)


class ForecastRun(Base):
    """Operational log for manual or scheduled inference runs."""

    __tablename__ = "forecast_runs"

    run_id = Column(String(36), primary_key=True)
    started_at = Column(DateTime(timezone=True), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    status = Column(String(20), nullable=False, index=True)
    model_version = Column(String(100), nullable=False)
    data_source = Column(String(100), nullable=False, default="open-meteo-ecmwf-ifs-forecast")
    predictions_saved = Column(Integer, nullable=False, default=0)
    error_message = Column(Text, nullable=True)
