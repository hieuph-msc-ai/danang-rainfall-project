"""Script để seed dữ liệu vị trí vào cơ sở dữ liệu."""

from sqlalchemy.dialects.postgresql import insert
from app.database.connection import session_local
from app.database.models import Location
from app.config.locations import LOCATIONS


def seed_locations():
    """Seed dữ liệu vị trí vào cơ sở dữ liệu."""
    db = session_local()

    try:
        for location in LOCATIONS:
            statement = insert(Location).values(
                name=location["name"],
                latitude=location["latitude"],
                longitude=location["longitude"],
                is_active=True,
            )

            statement = statement.on_conflict_do_update(
                index_elements=["name"],
                set_={
                    "latitude": statement.excluded.latitude,
                    "longitude": statement.excluded.longitude,
                    "is_active": True,
                },
            )

            db.execute(statement)

        db.commit()

        print("Locations seeded successfully!")

    except Exception as error:
        db.rollback()
        print(f"Error seeding locations: {error}")
        raise

    finally:
        db.close()


if __name__ == "__main__":
    seed_locations()
