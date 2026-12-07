"""Scheduler để chạy job thu thập dữ liệu thời tiết hằng ngày từ Open-Meteo và lưu vào PostgreSQL."""
import argparse
import logging
from zoneinfo import ZoneInfo
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from app.scheduler.jobs import run_daily_collection

TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger(__name__)


def create_scheduler() -> BlockingScheduler:
    """Tạo scheduler để chạy job thu thập dữ liệu thời tiết hằng ngày."""
    scheduler = BlockingScheduler(
        timezone=TIMEZONE
    )

    scheduler.add_job(
        func=run_daily_collection,
        trigger=CronTrigger(
            hour=8,
            minute=0,
            timezone=TIMEZONE
        ),
        id="daily_weather_collection",
        name="Daily Weather Collection",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=3600,
        replace_existing=True
    )

    return scheduler


def main():
    """Chạy scheduler để thu thập dữ liệu thời tiết hằng ngày."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Chạy job một lần để kiểm thử"
    )

    args = parser.parse_args()

    if args.run_once:
        logger.info("Running collection job once...")
        run_daily_collection()
        return

    scheduler = create_scheduler()

    logger.info(
        "Weather Scheduler started. "
        "Next execution: every day at 08:00 Asia/Ho_Chi_Minh"
    )

    try:
        scheduler.start()

    except (KeyboardInterrupt, SystemExit):
        logger.info("Weather Scheduler stopped.")

        if scheduler.running:
            scheduler.shutdown()


if __name__ == "__main__":
    main()
