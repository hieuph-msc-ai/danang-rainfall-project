
"""Backfill historical weather data and additional hourly fields.

Collects the core weather variables first, then updates additional variables
for the same location and date range.

Default start date: 2022-01-01.
If --end-date is omitted, the latest available date is detected automatically.
"""

import argparse
import calendar
from datetime import date, datetime, timedelta, timezone

from app.collector.api_client import OpenMeteoClient, HOURLY_VARIABLES
from app.collector.collector import WeatherCollector
from app.collector.validator import WeatherDataValidator
from app.database.connection import session_local
from app.database.models import DataCollectionLog, Location
from app.repositories.weather_repository import WeatherRepository
from app.utils.constant import ADDITIONAL_HOURLY_VARIABLES, LOCAL_TIMEZONE


DEFAULT_START_DATE = date(2022, 1, 1)


def parse_date(value: str) -> date:
    """Convert a YYYY-MM-DD string to a date."""
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"Ngày không hợp lệ: {value}. Dùng định dạng YYYY-MM-DD."
        ) from error


def generate_month_ranges(
    start_date: date,
    end_date: date,
) -> list[tuple[date, date]]:
    """Split an inclusive date range into monthly intervals."""
    if start_date > end_date:
        raise ValueError("start_date phải nhỏ hơn hoặc bằng end_date")

    ranges = []
    current = start_date

    while current <= end_date:
        last_day = calendar.monthrange(current.year, current.month)[1]
        month_end = date(current.year, current.month, last_day)
        chunk_end = min(month_end, end_date)

        ranges.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)

    return ranges


def has_weather_data(api_response: dict) -> bool:
    """Check whether the API returns at least one core weather value."""
    hourly = api_response.get("hourly") or {}

    for variable in HOURLY_VARIABLES:
        values = hourly.get(variable) or []
        if any(value is not None for value in values):
            return True

    return False


def find_latest_available_date(
    client: OpenMeteoClient,
    location: Location,
    max_lookback_days: int = 30,
) -> date:
    """Find the latest date with available data in the Archive API."""
    today = datetime.now(LOCAL_TIMEZONE).date()

    for days_ago in range(1, max_lookback_days + 1):
        candidate = today - timedelta(days=days_ago)

        try:
            response = client.get_hourly_weather(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=candidate,
                end_date=candidate,
            )

            if has_weather_data(response):
                print(f"Latest available date found: {candidate}")
                return candidate

        except Exception as error:
            print(f"Cannot check {candidate}: {error}")

    raise RuntimeError(
        "Không tìm thấy ngày có dữ liệu trong "
        f"{max_lookback_days} ngày gần nhất. "
        "Hãy kiểm tra API hoặc truyền --end-date thủ công."
    )


def save_log(
    db,
    location: Location,
    model: str,
    start_date: date,
    end_date: date,
    started_at: datetime,
    source: str,
    status: str,
    records_fetched: int,
    error_message: str | None = None,
) -> None:
    """Save a collection log."""
    db.add(
        DataCollectionLog(
            location_id=location.id,
            source=source,
            model=model,
            requested_start_date=start_date,
            requested_end_date=end_date,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            status=status,
            records_fetched=records_fetched,
            error_message=error_message,
        )
    )
    db.commit()


def collect_core_fields(
    db,
    collector: WeatherCollector,
    client: OpenMeteoClient,
    location: Location,
    start_date: date,
    end_date: date,
    started_at: datetime,
) -> int:
    """Collect and upsert the core hourly weather variables."""
    result = collector.collect_location(
        location=location,
        start_date=start_date,
        end_date=end_date,
    )

    records_fetched = result["records_fetched"]

    save_log(
        db=db,
        location=location,
        model=client.model,
        start_date=start_date,
        end_date=end_date,
        started_at=started_at,
        source="open-meteo-archive",
        status="SUCCESS",
        records_fetched=records_fetched,
    )

    return records_fetched


def collect_additional_fields(
    db,
    client: OpenMeteoClient,
    repository: WeatherRepository,
    location: Location,
    start_date: date,
    end_date: date,
    started_at: datetime,
) -> tuple[int, str]:
    """Fetch additional variables and update existing weather records."""
    response = client.get_hourly_weather(
        latitude=location.latitude,
        longitude=location.longitude,
        start_date=start_date,
        end_date=end_date,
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

    if updated == len(records):
        status = "SUCCESS"
        message = None
    else:
        status = "PARTIAL"
        message = (
            f"API rows={len(records)}, existing DB rows updated={updated}; "
            "timestamps missing from weather_data were not inserted."
        )

    save_log(
        db=db,
        location=location,
        model=client.model,
        start_date=start_date,
        end_date=end_date,
        started_at=started_at,
        source="open-meteo-archive-additional-fields",
        status=status,
        records_fetched=updated,
        error_message=message,
    )

    return updated, status


def backfill(
    start_date: date,
    end_date: date,
    location_limit: int | None = None,
    month_limit: int | None = None,
) -> dict[str, int]:
    """Backfill core and additional hourly weather variables."""
    if start_date > end_date:
        raise ValueError("start_date phải nhỏ hơn hoặc bằng end_date")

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

        chunks = generate_month_ranges(start_date, end_date)

        if month_limit is not None:
            chunks = chunks[:month_limit]

        total_tasks = len(locations) * len(chunks)

        print("\n========== BACKFILL CONFIGURATION ==========")
        print(f"Start date: {start_date}")
        print(f"End date: {end_date}")
        print(f"Locations: {len(locations)}")
        print(f"Monthly chunks: {len(chunks)}")
        print(f"Total tasks: {total_tasks}")
        print(f"Model: {client.model}")
        print(f"Core fields: {', '.join(HOURLY_VARIABLES)}")
        print(
            "Additional fields: "
            f"{', '.join(ADDITIONAL_HOURLY_VARIABLES)}"
        )

        collector = WeatherCollector(db=db, client=client)
        repository = WeatherRepository(db)

        primary_success = 0
        primary_failed = 0
        additional_success = 0
        additional_partial = 0
        additional_failed = 0

        total_core_records = 0
        total_additional_updated = 0
        task_number = 0

        for chunk_start, chunk_end in chunks:
            print("\n" + "=" * 60)
            print(f"MONTH: {chunk_start} -> {chunk_end}")
            print("=" * 60)

            for location in locations:
                task_number += 1

                print(
                    f"\n[{task_number}/{total_tasks}] "
                    f"Location: {location.name}",
                    flush=True,
                )

                # STEP 1: Collect core weather fields.
                core_started_at = datetime.now(timezone.utc)

                try:
                    core_records = collect_core_fields(
                        db=db,
                        collector=collector,
                        client=client,
                        location=location,
                        start_date=chunk_start,
                        end_date=chunk_end,
                        started_at=core_started_at,
                    )

                    primary_success += 1
                    total_core_records += core_records

                    print(
                        f"  CORE SUCCESS: {core_records} records fetched"
                    )

                except Exception as error:
                    db.rollback()
                    primary_failed += 1

                    error_message = str(error)
                    print(f"  CORE FAILED: {error_message}")

                    try:
                        save_log(
                            db=db,
                            location=location,
                            model=client.model,
                            start_date=chunk_start,
                            end_date=chunk_end,
                            started_at=core_started_at,
                            source="open-meteo-archive",
                            status="FAILED",
                            records_fetched=0,
                            error_message=error_message,
                        )
                    except Exception as log_error:
                        db.rollback()
                        print(f"  Cannot save core failure log: {log_error}")

                    # Do not fetch additional fields if core collection failed.
                    continue

                # STEP 2: Fetch and update additional weather fields.
                additional_started_at = datetime.now(timezone.utc)

                try:
                    updated, status = collect_additional_fields(
                        db=db,
                        client=client,
                        repository=repository,
                        location=location,
                        start_date=chunk_start,
                        end_date=chunk_end,
                        started_at=additional_started_at,
                    )

                    total_additional_updated += updated

                    if status == "SUCCESS":
                        additional_success += 1
                        print(
                            f"  ADDITIONAL SUCCESS: {updated} rows updated"
                        )
                    else:
                        additional_partial += 1
                        print(
                            f"  ADDITIONAL PARTIAL: {updated} rows updated"
                        )

                except Exception as error:
                    db.rollback()
                    additional_failed += 1

                    error_message = str(error)
                    print(f"  ADDITIONAL FAILED: {error_message}")

                    try:
                        save_log(
                            db=db,
                            location=location,
                            model=client.model,
                            start_date=chunk_start,
                            end_date=chunk_end,
                            started_at=additional_started_at,
                            source="open-meteo-archive-additional-fields",
                            status="FAILED",
                            records_fetched=0,
                            error_message=error_message,
                        )
                    except Exception as log_error:
                        db.rollback()
                        print(
                            "  Cannot save additional failure log: "
                            f"{log_error}"
                        )

        summary = {
            "tasks": total_tasks,
            "core_success": primary_success,
            "core_failed": primary_failed,
            "additional_success": additional_success,
            "additional_partial": additional_partial,
            "additional_failed": additional_failed,
            "core_records_fetched": total_core_records,
            "additional_rows_updated": total_additional_updated,
        }

        print("\n========== BACKFILL SUMMARY ==========")

        for key, value in summary.items():
            print(f"{key}: {value}")

        print("\nBACKFILL COMPLETED")

        return summary

    finally:
        client.close()
        db.close()


def main() -> None:
    """Parse arguments and execute the weather backfill."""
    parser = argparse.ArgumentParser(
        description=(
            "Backfill core and additional Open-Meteo hourly "
            "weather variables into PostgreSQL."
        )
    )

    parser.add_argument(
        "--start-date",
        type=parse_date,
        default=DEFAULT_START_DATE,
        help="Ngày bắt đầu, mặc định 2022-01-01.",
    )

    parser.add_argument(
        "--end-date",
        type=parse_date,
        default=None,
        help="Ngày kết thúc. Nếu bỏ trống, tự dò ngày mới nhất có dữ liệu.",
    )

    parser.add_argument(
        "--location-limit",
        type=int,
        default=None,
        help="Giới hạn số location khi kiểm thử.",
    )

    parser.add_argument(
        "--month-limit",
        type=int,
        default=None,
        help="Giới hạn số tháng khi kiểm thử.",
    )

    args = parser.parse_args()

    if args.location_limit is not None and args.location_limit <= 0:
        parser.error("--location-limit phải lớn hơn 0")

    if args.month_limit is not None and args.month_limit <= 0:
        parser.error("--month-limit phải lớn hơn 0")

    db = session_local()
    client = OpenMeteoClient()

    try:
        end_date = args.end_date

        if end_date is None:
            location = (
                db.query(Location)
                .filter(Location.is_active.is_(True))
                .order_by(Location.id)
                .first()
            )

            if location is None:
                raise ValueError("Không tìm thấy location đang hoạt động")

            end_date = find_latest_available_date(
                client=client,
                location=location,
            )
    finally:
        client.close()
        db.close()

    backfill(
        start_date=args.start_date,
        end_date=end_date,
        location_limit=args.location_limit,
        month_limit=args.month_limit,
    )


if __name__ == "__main__":
    main()
