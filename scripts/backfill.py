
"""Script backfill dữ liệu thời tiết từ Open-Meteo Archive API vào PostgreSQL."""
import argparse
import calendar
from datetime import date, datetime, timedelta, timezone
from app.collector.api_client import OpenMeteoClient, HOURLY_VARIABLES
from app.collector.collector import WeatherCollector
from app.database.connection import session_local
from app.database.models import Location, DataCollectionLog


def parse_date(value: str) -> date:
    """Chuyển chuỗi YYYY-MM-DD thành date."""
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"Ngày không hợp lệ: {value}. Định dạng yêu cầu YYYY-MM-DD"
        ) from error


def generate_month_ranges(
    start_date: date,
    end_date: date
) -> list[tuple[date, date]]:
    """
    Chia khoảng thời gian thành các khoảng theo tháng.
    Ngày đầu và cuối được tính inclusive.
    """

    if start_date > end_date:
        raise ValueError("start_date phải nhỏ hơn hoặc bằng end_date")

    ranges = []
    current = start_date

    while current <= end_date:
        last_day = calendar.monthrange(
            current.year,
            current.month
        )[1]

        month_end = date(
            current.year,
            current.month,
            last_day
        )

        chunk_end = min(month_end, end_date)

        ranges.append((current, chunk_end))

        current = chunk_end + timedelta(days=1)

    return ranges


def has_weather_data(api_response: dict) -> bool:
    """Kiểm tra API có trả về ít nhất một giá trị thời tiết hay không."""

    hourly = api_response.get("hourly", {})

    for variable in HOURLY_VARIABLES:
        values = hourly.get(variable, [])

        if any(value is not None for value in values):
            return True

    return False


def find_latest_available_date(
    client: OpenMeteoClient,
    location: Location,
    max_lookback_days: int = 30
) -> date:
    """
    Tìm ngày gần nhất mà Open-Meteo Archive API có dữ liệu.

    Kiểm tra từng ngày lùi dần từ hôm qua.
    """

    today = datetime.now(timezone.utc).date()

    for days_ago in range(1, max_lookback_days + 1):
        candidate = today - timedelta(days=days_ago)

        try:
            response = client.get_hourly_weather(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=candidate,
                end_date=candidate
            )

            if has_weather_data(response):
                print(
                    f"Latest available date found: {candidate}"
                )
                return candidate

        except Exception as error:
            print(
                f"Cannot check {candidate}: {error}"
            )

    raise RuntimeError(
        "Không tìm thấy ngày có dữ liệu trong "
        f"{max_lookback_days} ngày gần nhất. "
        "Hãy kiểm tra API hoặc truyền --end-date thủ công."
    )


def save_collection_log(
    db,
    location: Location,
    model: str,
    start_date: date,
    end_date: date,
    started_at: datetime,
    status: str,
    records_fetched: int,
    error_message: str | None = None
):
    """Lưu kết quả một lần thu thập vào data_collection_logs."""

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
        error_message=error_message
    )

    db.add(log)
    db.commit()


def run_backfill(
    start_date: date,
    end_date: date,
    location_limit: int | None = None,
    month_limit: int | None = None
):
    """Chạy backfill dữ liệu thời tiết từ Open-Meteo Archive API vào PostgreSQL."""
    db = session_local()
    client = OpenMeteoClient()

    try:
        # 1. Lấy danh sách location
        query = (
            db.query(Location)
            .filter(Location.is_active.is_(True))
            .order_by(Location.id)
        )

        if location_limit is not None:
            query = query.limit(location_limit)

        locations = query.all()

        if not locations:
            raise ValueError(
                "Không tìm thấy location đang hoạt động"
            )

        # 2. Chia khoảng thời gian theo tháng
        month_ranges = generate_month_ranges(
            start_date,
            end_date
        )

        if month_limit is not None:
            month_ranges = month_ranges[:month_limit]

        total_tasks = len(month_ranges) * len(locations)

        print("\n========== BACKFILL CONFIGURATION ==========")
        print(f"Start date: {start_date}")
        print(f"End date: {end_date}")
        print(f"Locations: {len(locations)}")
        print(f"Months: {len(month_ranges)}")
        print(f"Total tasks: {total_tasks}")
        print(f"Model: {client.model}")

        # 3. Khởi tạo Collector
        collector = WeatherCollector(
            db=db,
            client=client
        )

        success_count = 0
        failed_count = 0
        total_records = 0
        task_number = 0

        # 4. Thu thập từng tháng, từng location
        for month_start, month_end in month_ranges:

            print("\n" + "=" * 55)
            print(f"MONTH: {month_start} -> {month_end}")
            print("=" * 55)

            for location in locations:
                task_number += 1

                print(
                    f"\nTask {task_number}/{total_tasks}"
                )

                started_at = datetime.now(timezone.utc)

                try:
                    result = collector.collect_location(
                        location=location,
                        start_date=month_start,
                        end_date=month_end
                    )

                    records_fetched = result["records_fetched"]

                    save_collection_log(
                        db=db,
                        location=location,
                        model=client.model,
                        start_date=month_start,
                        end_date=month_end,
                        started_at=started_at,
                        status="SUCCESS",
                        records_fetched=records_fetched
                    )

                    success_count += 1
                    total_records += records_fetched

                except Exception as error:
                    db.rollback()

                    error_message = str(error)

                    try:
                        save_collection_log(
                            db=db,
                            location=location,
                            model=client.model,
                            start_date=month_start,
                            end_date=month_end,
                            started_at=started_at,
                            status="FAILED",
                            records_fetched=0,
                            error_message=error_message
                        )
                    except Exception as log_error:
                        db.rollback()
                        print(f"Cannot save failure log: {log_error}")

                    failed_count += 1

                    print(
                        f"BACKFILL FAILED: {location.name}"
                    )
                    print(f"Error: {error_message}")

        # 5. Tổng kết
        print("\n========== BACKFILL SUMMARY ==========")
        print(f"Total tasks: {total_tasks}")
        print(f"Successful tasks: {success_count}")
        print(f"Failed tasks: {failed_count}")
        print(f"Total records fetched: {total_records}")

        print("\nBACKFILL COMPLETED")

    finally:
        client.close()
        db.close()


def main():
    """"Chạy script backfill dữ liệu thời tiết từ Open-Meteo Archive API vào PostgreSQL."""
    parser = argparse.ArgumentParser(
        description="Open-Meteo historical weather backfill"
    )

    parser.add_argument(
        "--start-date",
        type=parse_date,
        default=date(2022, 1, 1),
        help="Ngày bắt đầu, mặc định 2022-01-01"
    )

    parser.add_argument(
        "--end-date",
        type=parse_date,
        default=None,
        help="Ngày kết thúc. Nếu bỏ trống, tự dò ngày API có dữ liệu."
    )

    parser.add_argument(
        "--location-limit",
        type=int,
        default=None,
        help="Giới hạn số location, dùng khi kiểm thử."
    )

    parser.add_argument(
        "--month-limit",
        type=int,
        default=None,
        help="Giới hạn số tháng, dùng khi kiểm thử."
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
                raise ValueError(
                    "Không tìm thấy location đang hoạt động"
                )

            end_date = find_latest_available_date(
                client=client,
                location=location
            )

    finally:
        client.close()
        db.close()

    run_backfill(
        start_date=args.start_date,
        end_date=end_date,
        location_limit=args.location_limit,
        month_limit=args.month_limit
    )


if __name__ == "__main__":
    main()
