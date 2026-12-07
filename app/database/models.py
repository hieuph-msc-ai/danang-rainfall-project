"""Module chứa các mô hình cơ sở dữ liệu sử dụng SQLAlchemy ORM."""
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
    text
)
from sqlalchemy.orm import relationship
from app.database.connection import Base


class Location(Base):
    """Model đại diện cho một location trong cơ sở dữ liệu."""
    __tablename__ = "locations"

    id = Column(Integer, primary_key=True, index=True)

    name = Column(
        String(100),
        unique=True,
        nullable=False
    )

    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

    # Actual model grid coordinates returned by API
    grid_latitude = Column(Float, nullable=True)
    grid_longitude = Column(Float, nullable=True)

    is_active = Column(Boolean, default=True, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP")
    )

    weather_records = relationship(
        "WeatherData",
        back_populates="location"
    )


class WeatherData(Base):
    """Model đại diện cho dữ liệu thời tiết hàng giờ cho một location."""
    __tablename__ = "weather_data"

    id = Column(BigInteger, primary_key=True, autoincrement=True)

    location_id = Column(
        Integer,
        ForeignKey("locations.id", ondelete="CASCADE"),
        nullable=False
    )

    datetime = Column(
        DateTime(timezone=True),
        nullable=False
    )

    temperature_2m = Column(Float, nullable=True)
    relative_humidity_2m = Column(Float, nullable=True)

    precipitation = Column(Float, nullable=True)
    rain = Column(Float, nullable=True)

    wind_speed_10m = Column(Float, nullable=True)
    wind_direction_10m = Column(Float, nullable=True)

    surface_pressure = Column(Float, nullable=True)
    cloud_cover = Column(Float, nullable=True)

    model = Column(
        String(50),
        nullable=False
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP")
    )

    updated_at = Column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP")
    )

    location = relationship(
        "Location",
        back_populates="weather_records"
    )

    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "datetime",
            "model",
            name="uq_weather_location_datetime_model"
        ),
        Index(
            "idx_weather_location_datetime",
            "location_id",
            "datetime"
        )
    )


class DataCollectionLog(Base):
    """Model đại diện cho log của quá trình thu thập dữ liệu thời tiết."""
    __tablename__ = "data_collection_logs"

    id = Column(BigInteger, primary_key=True, autoincrement=True)

    location_id = Column(
        Integer,
        ForeignKey("locations.id", ondelete="SET NULL"),
        nullable=True
    )

    source = Column(
        String(100),
        nullable=False,
        default="open-meteo-archive"
    )

    model = Column(String(50), nullable=True)

    requested_start_date = Column(Date, nullable=True)
    requested_end_date = Column(Date, nullable=True)

    started_at = Column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP")
    )

    completed_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    status = Column(
        String(30),
        nullable=False
    )

    records_fetched = Column(
        Integer,
        nullable=False,
        default=0
    )

    error_message = Column(Text, nullable=True)
