"""Add extra hourly ECMWF IFS weather columns to weather_data."""

from sqlalchemy import text

from app.database.connection import engine
from app.utils.constant import ADDITIONAL_HOURLY_VARIABLES


def migrate() -> None:
    """Add nullable columns; safe to run more than once on PostgreSQL."""
    with engine.begin() as connection:
        for field in ADDITIONAL_HOURLY_VARIABLES:
            connection.execute(
                text(
                    f'ALTER TABLE weather_data ADD COLUMN IF NOT EXISTS "{field}" FLOAT'
                )
            )
    print(f"Added/verified columns on weather_data: {ADDITIONAL_HOURLY_VARIABLES}")


if __name__ == "__main__":
    migrate()
