"""Scheduler for daily Open-Meteo weather collection jobs stored in PostgreSQL."""

import argparse
import logging
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from app.scheduler.jobs import run_daily_collection
from app.utils.constant import LOCAL_TIMEZONE as TIMEZONE


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def create_scheduler():
    """Create a scheduler for daily weather collection jobs."""
    scheduler = BlockingScheduler(timezone=TIMEZONE)

    scheduler.add_job(
        func=run_daily_collection,
        trigger=CronTrigger(
            hour=8,
            minute=17,
            timezone=TIMEZONE,
        ),
        id="daily_weather_collection",
        name="Daily Weather Collection",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=3600,
        replace_existing=True,
    )

    return scheduler


def main():
    """Run the scheduler for daily weather data collection."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Run collection immediately and exit",
    )

    args = parser.parse_args()

    if args.run_once:
        logging.info("Running weather collection once...")
        run_daily_collection()
        return

    scheduler = create_scheduler()

    logging.info("Starting daily weather scheduler...")
    scheduler.start()


if __name__ == "__main__":
    main()
