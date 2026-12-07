"""Test Open-Meteo timezone conversion and weather validation."""

from datetime import date

from app.collector.api_client import OpenMeteoClient
from app.collector.validator import WeatherDataValidator


def main():
    client = OpenMeteoClient(model="ecmwf_ifs")

    try:
        print("========== API TIMEZONE TEST ==========")

        response = client.get_hourly_weather(
            latitude=16.0471,
            longitude=108.2068,
            start_date=date(2022, 1, 1),
            end_date=date(2022, 1, 1),
        )

        print("API timezone:", response.get("timezone"))
        print("API UTC offset:", response.get("utc_offset_seconds"))

        records = WeatherDataValidator.validate_and_transform(
            api_response=response,
            location_id=1,
            model="ecmwf_ifs",
        )

        print("\n========== VALIDATOR REPORT ==========")
        print("Total records:", len(records))

        print("\nFirst record:")
        print(records[0])

        print("\nLast record:")
        print(records[-1])

        print("\n========== TIMESTAMP CHECK ==========")

        first_time = records[0]["datetime"]
        last_time = records[-1]["datetime"]

        print("First timestamp (UTC):", first_time)
        print("Last timestamp (UTC):", last_time)

        print("\n========== VALIDATION RESULT ==========")

        expected_first = "2021-12-31 17:00:00+00:00"
        expected_last = "2022-01-01 16:00:00+00:00"

        assert len(records) == 24, f"Expected 24 records, got {len(records)}"

        assert str(first_time) == expected_first, (
            f"Incorrect first timestamp: {first_time}"
        )

        assert str(last_time) == expected_last, f"Incorrect last timestamp: {last_time}"

        print("PASS: All timezone checks passed!")

    finally:
        client.close()


if __name__ == "__main__":
    main()
