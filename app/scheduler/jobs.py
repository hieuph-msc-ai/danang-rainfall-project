"""Daily job for collecting weather data from Open-Meteo and storing it in PostgreSQL."""

import logging
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from app.collector.api_client import OpenMeteoClient
from app.collector.collector import WeatherCollector
from app.database.connection import session_local
from app.database.models import Location, DataCollectionLog
from app.utils.constant import LOCAL_TIMEZONE

logger = logging.getLogger(__name__)


def save_collection_log(
    db,
    location: Location,
    model: str,
    start_date: date,
    end_date: date,
    started_at: datetime,
    status: str,
    records_fetched: int,
    error_message: str | None = None,
):
    """Save the history for one data collection run."""

    log = DataCollectionLog(
        location_id=location.id,
        source="open-meteo-archive",
        model=model,
        requested_start_date=start_date,
        requested_end_date=end_date,
        started_at=started_at,
        completed_at=datetime.now(timezone.utc),
        status=status,
        records_fetched=records_fetched,
        error_message=error_message,
    )

    db.add(log)
    db.commit()


def run_daily_collection():
    """
    Daily weather data collection job.

    Collect the most recent 7 days, ending before the current date.
    The 7-day window helps limit the impact of API delays.
    """

    db = session_local()
    client = OpenMeteoClient()

    try:
        # 1. Determine the date range
        today = datetime.now(LOCAL_TIMEZONE).date()

        # Fetch data for the previous day only
        start_date = today - timedelta(days=1)
        end_date = start_date

        logger.info("Starting daily collection: %s -> %s", start_date, end_date)

        # 2. Get the list of locations
        locations = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
            .all()
        )

        if not locations:
            raise ValueError("No active locations found")

        # 3. Initialize the collector
        collector = WeatherCollector(db=db, client=client)

        success_count = 0
        failed_count = 0
        total_records = 0

        # 4. Collect data for each location
        for location in locations:
            started_at = datetime.now(timezone.utc)

            try:
                result = collector.collect_location(
                    location=location, start_date=start_date, end_date=end_date
                )

                records_fetched = result["records_fetched"]

                if records_fetched == 0:
                    raise ValueError("API returned zero weather records")

                # Record success
                save_collection_log(
                    db=db,
                    location=location,
                    model=client.model,
                    start_date=start_date,
                    end_date=end_date,
                    started_at=started_at,
                    status="SUCCESS",
                    records_fetched=records_fetched,
                )

                success_count += 1
                total_records += records_fetched

                logger.info("SUCCESS | %s | records=%s", location.name, records_fetched)

            except Exception as error:
                db.rollback()

                error_message = str(error)

                logger.exception("FAILED | location=%s", location.name)

                # Record failure
                try:
                    save_collection_log(
                        db=db,
                        location=location,
                        model=client.model,
                        start_date=start_date,
                        end_date=end_date,
                        started_at=started_at,
                        status="FAILED",
                        records_fetched=0,
                        error_message=error_message,
                    )
                except Exception:
                    db.rollback()
                    logger.exception("Cannot save failure log for %s", location.name)

                failed_count += 1

        # 5. Print the summary
        logger.info(
            "DAILY COLLECTION COMPLETED | success=%s | failed=%s | records=%s",
            success_count,
            failed_count,
            total_records,
        )

    finally:
        client.close()
        db.close()
