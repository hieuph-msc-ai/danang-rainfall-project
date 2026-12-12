"""Backfill newly added hourly weather fields without rewriting existing data.

Default range: 2022-01-01 through 2026-12-11, inclusive.
Run the schema migration first with ``python -m scripts.migrate_add_weather_fields``.
"""

import argparse
import calendar
from datetime import date, datetime, timedelta, timezone

from app.collector.api_client import OpenMeteoClient
from app.collector.validator import WeatherDataValidator
from app.database.connection import session_local
from app.database.models import DataCollectionLog, Location
from app.repositories.weather_repository import WeatherRepository
from app.utils.constant import ADDITIONAL_HOURLY_VARIABLES, LOCAL_TIMEZONE


DEFAULT_START_DATE = date(2022, 1, 1)
DEFAULT_END_DATE = date(2026, 12, 11)


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"Ngày không hợp lệ: {value}. Dùng định dạng YYYY-MM-DD."
        ) from error


def month_ranges(start_date: date, end_date: date) -> list[tuple[date, date]]:
    if start_date > end_date:
        raise ValueError("start_date phải nhỏ hơn hoặc bằng end_date")
    ranges = []
    current = start_date
    while current <= end_date:
        month_end = date(
            current.year,
            current.month,
            calendar.monthrange(current.year, current.month)[1],
        )
        chunk_end = min(month_end, end_date)
        ranges.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)
    return ranges


def save_log(
    db,
    location: Location,
    model: str,
    start_date: date,
    end_date: date,
    started_at: datetime,
    status: str,
    updated_rows: int,
    error_message: str | None = None,
) -> None:
    db.add(
        DataCollectionLog(
            location_id=location.id,
            source="open-meteo-archive-additional-fields",
            model=model,
            requested_start_date=start_date,
            requested_end_date=end_date,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            status=status,
            records_fetched=updated_rows,
            error_message=error_message,
        )
    )
    db.commit()


def backfill(
    start_date: date,
    end_date: date,
    location_limit: int | None = None,
    month_limit: int | None = None,
) -> dict[str, int]:
    db = session_local()
    client = OpenMeteoClient()
    try:
        location_query = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
        )
        if location_limit is not None:
            location_query = location_query.limit(location_limit)
        locations = location_query.all()
        if not locations:
            raise ValueError("Không tìm thấy location đang hoạt động")

        chunks = month_ranges(start_date, end_date)
        if month_limit is not None:
            chunks = chunks[:month_limit]

        task_count = len(locations) * len(chunks)
        print(f"Model: {client.model}")
        print(f"Locations: {len(locations)} | Monthly chunks: {len(chunks)}")
        print(f"Requests planned: {task_count}")
        print(f"Date range: {start_date} -> {end_date} (inclusive)")
        print(f"Fields: {', '.join(ADDITIONAL_HOURLY_VARIABLES)}")

        repository = WeatherRepository(db)
        succeeded = failed = partial = total_updated = task = 0

        for chunk_start, chunk_end in chunks:
            for location in locations:
                task += 1
                started_at = datetime.now(timezone.utc)
                print(
                    f"[{task}/{task_count}] {location.name}: "
                    f"{chunk_start} -> {chunk_end}",
                    flush=True,
                )
                try:
                    response = client.get_hourly_weather(
                        latitude=location.latitude,
                        longitude=location.longitude,
                        start_date=chunk_start,
                        end_date=chunk_end,
                        hourly_variables=ADDITIONAL_HOURLY_VARIABLES,
                    )
                    records = WeatherDataValidator.validate_and_transform(
                        api_response=response,
                        location_id=location.id,
                        model=client.model,
                        variables=ADDITIONAL_HOURLY_VARIABLES,
                    )
                    updated = repository.update_existing_weather_fields(
                        records,
                        fields=ADDITIONAL_HOURLY_VARIABLES,
                    )
                    db.commit()

                    status = "SUCCESS" if updated == len(records) else "PARTIAL"
                    message = None
                    if status == "PARTIAL":
                        message = (
                            f"API rows={len(records)}, existing DB rows updated={updated}; "
                            "timestamps missing from weather_data were not inserted."
                        )
                        partial += 1
                        print(f"  PARTIAL: {message}")
                    else:
                        succeeded += 1
                    total_updated += updated
                    save_log(
                        db,
                        location,
                        client.model,
                        chunk_start,
                        chunk_end,
                        started_at,
                        status,
                        updated,
                        message,
                    )
                except Exception as error:
                    db.rollback()
                    failed += 1
                    error_message = str(error)
                    print(f"  FAILED: {error_message}")
                    try:
                        save_log(
                            db,
                            location,
                            client.model,
                            chunk_start,
                            chunk_end,
                            started_at,
                            "FAILED",
                            0,
                            error_message,
                        )
                    except Exception as log_error:
                        db.rollback()
                        print(f"  Could not save failure log: {log_error}")

        summary = {
            "tasks": task_count,
            "succeeded": succeeded,
            "partial": partial,
            "failed": failed,
            "updated_rows": total_updated,
        }
        print("\nBackfill summary:")
        for key, value in summary.items():
            print(f"{key}: {value}")
        return summary
    finally:
        client.close()
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill new Open-Meteo hourly variables into existing rows."
    )
    parser.add_argument("--start-date", type=parse_date, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=parse_date, default=DEFAULT_END_DATE)
    parser.add_argument("--location-limit", type=int, default=None)
    parser.add_argument("--month-limit", type=int, default=None)
    args = parser.parse_args()
    if args.location_limit is not None and args.location_limit <= 0:
        parser.error("--location-limit must be greater than 0")
    if args.month_limit is not None and args.month_limit <= 0:
        parser.error("--month-limit must be greater than 0")
    backfill(
        args.start_date,
        args.end_date,
        location_limit=args.location_limit,
        month_limit=args.month_limit,
    )


if __name__ == "__main__":
    main()
