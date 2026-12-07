"""Descriptive statistical analysis for weather data."""

import pandas as pd
from app.utils.constant import WEATHER_VARIABLES
from analysis.config import OUTPUT_DIR
from analysis.data_loader import load_weather_data

def generate_descriptive_statistics(
    df: pd.DataFrame,
) -> None:
    """Generate descriptive statistics for weather variables."""

    statistics = df[WEATHER_VARIABLES].describe().T

    statistics["median"] = df[WEATHER_VARIABLES].median()

    statistics = statistics[
        [
            "count",
            "mean",
            "median",
            "std",
            "min",
            "25%",
            "50%",
            "75%",
            "max",
        ]
    ]

    statistics = statistics.round(3)

    statistics.to_csv(
        OUTPUT_DIR / "descriptive_statistics.csv",
        encoding="utf-8-sig",
    )

    print("\n========== DESCRIPTIVE STATISTICS ==========")
    print(statistics)


def generate_rainfall_statistics(
    df: pd.DataFrame,
) -> None:
    """Analyze rainfall distribution and occurrence."""

    total_records = len(df)

    no_rain = (df["rain"] == 0).sum()

    rainy_records = (df["rain"] > 0).sum()

    rainfall_statistics = {
        "total_records": total_records,
        "no_rain_records": int(no_rain),
        "rainy_records": int(rainy_records),
        "no_rain_percentage": no_rain / total_records * 100,
        "rainy_percentage": rainy_records / total_records * 100,
        "mean_rainfall": df["rain"].mean(),
        "median_rainfall": df["rain"].median(),
        "max_rainfall": df["rain"].max(),
        "total_rainfall": df["rain"].sum(),
    }

    result = pd.DataFrame(
        [rainfall_statistics]
    ).round(3)

    result.to_csv(
        OUTPUT_DIR / "rainfall_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== RAINFALL STATISTICS ==========")
    print(result.T)


def generate_location_statistics(
    df: pd.DataFrame,
) -> None:
    """Compare descriptive statistics across locations."""

    result = (
        df.groupby("location_name")["rain"]
        .agg(
            total_records="count",
            mean="mean",
            median="median",
            std="std",
            min="min",
            max="max",
            total_rainfall="sum",
        )
        .round(3)
    )

    result.to_csv(
        OUTPUT_DIR / "rainfall_by_location.csv",
        encoding="utf-8-sig",
    )

    print("\n========== RAINFALL BY LOCATION ==========")
    print(result)


def main():
    """Run descriptive analysis."""

    df = load_weather_data()

    print(f"Total records: {len(df):,}")
    print(f"Locations: {df['location_id'].nunique()}")
    print(f"Start: {df['datetime'].min()}")
    print(f"End: {df['datetime'].max()}")

    generate_descriptive_statistics(df)
    generate_rainfall_statistics(df)
    generate_location_statistics(df)


if __name__ == "__main__":
    main()