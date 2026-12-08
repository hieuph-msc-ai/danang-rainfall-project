"""Temporal analysis for weather data."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis.config import OUTPUT_DIR
from analysis.data_loader import load_weather_data


def prepare_temporal_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare time-related features."""
    df = df.copy()

    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.day_of_week
    df["day_name"] = df["datetime"].dt.day_name()
    df["month"] = df["datetime"].dt.month
    df["year"] = df["datetime"].dt.year

    # Meteorological seasons in Da Nang
    df["season"] = df["month"].map(
        lambda month: (
            "Dry season" if month in [1, 2, 3, 4, 5, 6, 7, 8]
            else "Rainy season"
        )
    )

    return df


def analyze_rainfall_by_hour(df: pd.DataFrame):
    result = df.groupby("hour")["rain"].agg(
        mean_rain="mean",
        max_rain="max",
        rainy_records=lambda x: (x > 0).sum(),
    )

    result.to_csv(OUTPUT_DIR / "rainfall_by_hour.csv")
    print("\n========== RAINFALL BY HOUR ==========")
    print(result.round(3))

    return result


def analyze_rainfall_by_day_of_week(df: pd.DataFrame):
    result = df.groupby("day_of_week")["rain"].agg(
        mean_rain="mean",
        max_rain="max",
        rainy_records=lambda x: (x > 0).sum(),
    )

    result.index = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday",
    ]

    result.to_csv(OUTPUT_DIR / "rainfall_by_day_of_week.csv")
    print("\n========== RAINFALL BY DAY OF WEEK ==========")
    print(result.round(3))

    return result


def analyze_rainfall_by_month(df: pd.DataFrame):
    result = df.groupby("month")["rain"].agg(
        mean_rain="mean",
        max_rain="max",
        rainy_records=lambda x: (x > 0).sum(),
    )

    result.to_csv(OUTPUT_DIR / "rainfall_by_month.csv")
    print("\n========== RAINFALL BY MONTH ==========")
    print(result.round(3))

    return result


def analyze_rainfall_by_season(df: pd.DataFrame):
    result = df.groupby("season")["rain"].agg(
        mean_rain="mean",
        max_rain="max",
        rainy_records=lambda x: (x > 0).sum(),
    )

    result.to_csv(OUTPUT_DIR / "rainfall_by_season.csv")
    print("\n========== RAINFALL BY SEASON ==========")
    print(result.round(3))

    return result


def analyze_rainfall_by_year(df: pd.DataFrame):
    result = df.groupby("year")["rain"].agg(
        mean_rain="mean",
        max_rain="max",
        rainy_records=lambda x: (x > 0).sum(),
    )

    result.to_csv(OUTPUT_DIR / "rainfall_by_year.csv")
    print("\n========== RAINFALL BY YEAR ==========")
    print(result.round(3))

    return result


def plot_temporal_analysis(
    hourly: pd.DataFrame,
    monthly: pd.DataFrame,
    seasonal: pd.DataFrame,
    yearly: pd.DataFrame,
):
    sns.set_theme(style="whitegrid")

    # Hourly rainfall
    plt.figure(figsize=(12, 5))
    sns.barplot(x=hourly.index, y=hourly["mean_rain"])
    plt.title("Average Rainfall by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Average Rainfall (mm)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rainfall_by_hour.png", dpi=300)
    plt.close()

    # Monthly rainfall
    plt.figure(figsize=(12, 5))
    sns.barplot(x=monthly.index, y=monthly["mean_rain"])
    plt.title("Average Rainfall by Month")
    plt.xlabel("Month")
    plt.ylabel("Average Rainfall (mm)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rainfall_by_month.png", dpi=300)
    plt.close()

    # Seasonal rainfall
    plt.figure(figsize=(8, 5))
    sns.barplot(x=seasonal.index, y=seasonal["mean_rain"])
    plt.title("Average Rainfall by Season")
    plt.xlabel("Season")
    plt.ylabel("Average Rainfall (mm)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rainfall_by_season.png", dpi=300)
    plt.close()

    # Yearly rainfall
    plt.figure(figsize=(12, 5))
    sns.lineplot(
        x=yearly.index,
        y=yearly["mean_rain"],
        marker="o",
    )
    plt.title("Average Rainfall by Year")
    plt.xlabel("Year")
    plt.ylabel("Average Rainfall (mm)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rainfall_by_year.png", dpi=300)
    plt.close()


def analyze_monthly_rainfall_accumulation(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze monthly accumulated rainfall by location."""
    # Calculate monthly rainfall for each location separately
    location_monthly = (
        df.groupby(
            ["year", "month", "location_id", "location_name"]
        )
        .agg(
            rainfall_mm=("rain", "sum"),
            observed_hours=("rain", "count"),
        )
        .reset_index()
    )

    # Calculate average monthly accumulation across locations
    result = (
        location_monthly.groupby(["year", "month"])
        .agg(
            mean_rainfall_mm=("rainfall_mm", "mean"),
            min_location_rainfall_mm=("rainfall_mm", "min"),
            max_location_rainfall_mm=("rainfall_mm", "max"),
            location_count=("location_id", "nunique"),
            mean_observed_hours=("observed_hours", "mean"),
        )
        .reset_index()
    )

    result["period"] = pd.to_datetime(
        dict(
            year=result["year"],
            month=result["month"],
            day=1,
        )
    )

    result.to_csv(
        OUTPUT_DIR / "monthly_rainfall_accumulation.csv",
        index=False,
    )

    print("\n========== MONTHLY RAINFALL ACCUMULATION ==========")
    print(
        result.drop(columns=["period"])
        .round(2)
        .to_string(index=False)
    )

    return result


def analyze_yearly_rainfall_accumulation(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze yearly accumulated rainfall by location."""
    # Calculate yearly rainfall for each location separately
    location_yearly = (
        df.groupby(["year", "location_id", "location_name"])
        .agg(
            rainfall_mm=("rain", "sum"),
            observed_hours=("rain", "count"),
        )
        .reset_index()
    )

    # Calculate average yearly accumulation across locations
    result = (
        location_yearly.groupby("year")
        .agg(
            mean_rainfall_mm=("rainfall_mm", "mean"),
            min_location_rainfall_mm=("rainfall_mm", "min"),
            max_location_rainfall_mm=("rainfall_mm", "max"),
            location_count=("location_id", "nunique"),
            mean_observed_hours=("observed_hours", "mean"),
        )
        .reset_index()
    )


    result.to_csv(
        OUTPUT_DIR / "yearly_rainfall_accumulation.csv",
        index=False,
    )

    print("\n========== YEARLY RAINFALL ACCUMULATION ==========")
    print(result.round(2).to_string(index=False))

    return result


def plot_rainfall_accumulation(
    monthly: pd.DataFrame,
    yearly: pd.DataFrame,
):
    """Plot monthly and yearly accumulated rainfall."""
    sns.set_theme(style="whitegrid")

    # Monthly accumulated rainfall
    plt.figure(figsize=(14, 5))
    sns.lineplot(
        data=monthly,
        x="period",
        y="mean_rainfall_mm",
        marker="o",
    )
    plt.title("Monthly Accumulated Rainfall")
    plt.xlabel("Month")
    plt.ylabel("Average Rainfall Accumulation (mm)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "monthly_rainfall_accumulation.png",
        dpi=300,
    )
    plt.close()

    # Yearly accumulated rainfall
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=yearly,
        x="year",
        y="mean_rainfall_mm",
    )
    plt.title("Yearly Accumulated Rainfall")
    plt.xlabel("Year")
    plt.ylabel("Average Rainfall Accumulation (mm)")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "yearly_rainfall_accumulation.png",
        dpi=300,
    )
    plt.close()


def main():
    df = load_weather_data()
    df = prepare_temporal_data(df)

    print(f"Total records: {len(df):,}")
    print(
        f"Date range: {df['datetime'].min()} "
        f"-> {df['datetime'].max()}"
    )

    hourly = analyze_rainfall_by_hour(df)
    analyze_rainfall_by_day_of_week(df)
    monthly = analyze_rainfall_by_month(df)
    seasonal = analyze_rainfall_by_season(df)
    yearly = analyze_rainfall_by_year(df)
    monthly_accumulation = analyze_monthly_rainfall_accumulation(df)
    yearly_accumulation = analyze_yearly_rainfall_accumulation(df)

    plot_rainfall_accumulation(
        monthly_accumulation,
        yearly_accumulation,
    )

    plot_temporal_analysis(
        hourly,
        monthly,
        seasonal,
        yearly,
    )

    print("\nTemporal analysis completed.")


if __name__ == "__main__":
    main()
