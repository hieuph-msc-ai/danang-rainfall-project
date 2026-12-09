"""Fetch elevation data for a given latitude and longitude."""

import requests

from app.database.connection import session_local
from app.database.models import Location


API_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_elevation(latitude: float, longitude: float) -> float:
    response = requests.get(
        API_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "surface_pressure",
            "timezone": "Asia/Ho_Chi_Minh",
        },
        timeout=30,
    )
    response.raise_for_status()

    data = response.json()
    elevation = data.get("elevation")

    if elevation is None:
        raise ValueError("Open-Meteo did not return elevation.")

    return float(elevation)


def update_location_elevations():
    db = session_local()

    try:
        locations = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .all()
        )

        for location in locations:
            try:
                elevation = fetch_elevation(
                    location.latitude,
                    location.longitude,
                )

                location.elevation = elevation

                print(f"{location.name}: {elevation:.1f} m")

            except Exception as error:
                print(f"Failed - {location.name}: {error}")


        db.commit()
        print("Elevation data committed successfully.")

    except Exception as error:
        db.rollback()
        raise error

    finally:
        db.close()

if __name__ == "__main__":
    update_location_elevations()
