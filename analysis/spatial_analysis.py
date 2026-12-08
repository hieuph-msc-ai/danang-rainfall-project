
"""Spatial analysis of rainfall across Da Nang locations."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis.config import OUTPUT_DIR, RAINFALL_THRESHOLDS
from analysis.data_loader import load_weather_data


def prepare_spatial_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare rainfall data and temporal features for spatial analysis."""
    df = df.copy()

    df["datetime"] = pd.to_datetime(df["datetime"])

    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month

    # Exploratory seasonal grouping:
    # Dry season: January-August
    # Rainy season: September-December
    df["season"] = df["month"].apply(
        lambda month: "Rainy season" if month >= 9 else "Dry season"
    )

    return df


def analyze_rainfall_by_location(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare rainfall characteristics across locations."""
    result = (
        df.groupby(
            [
                "location_id",
                "location_name",
                "latitude",
                "longitude",
                "elevation",
            ],
            as_index=False,
        )
        .agg(
            observed_hours=("rain", "count"),
            total_rainfall_mm=("rain", "sum"),
            mean_hourly_rainfall_mm=("rain", "mean"),
            max_hourly_rainfall_mm=("rain", "max"),
            median_hourly_rainfall_mm=("rain", "median"),
            p95_hourly_rainfall_mm=(
                "rain",
                lambda values: values.quantile(0.95),
            ),
            rainy_hours=("rain", lambda values: (values > 0).sum()),
        )
    )

    result["rainy_hour_percentage"] = (
        result["rainy_hours"] / result["observed_hours"] * 100
    )

    result["mean_rainfall_when_raining_mm"] = (
        result["total_rainfall_mm"] / result["rainy_hours"]
    )

    return result.sort_values(
        "mean_hourly_rainfall_mm",
        ascending=False,
    )


def analyze_monthly_rainfall_by_location(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze average hourly rainfall by month and location."""
    result = (
        df.groupby(
            ["location_id", "location_name", "month"],
            as_index=False,
        )
        .agg(
            mean_hourly_rainfall_mm=("rain", "mean"),
            total_rainfall_mm=("rain", "sum"),
            observed_hours=("rain", "count"),
        )
    )

    return result


def analyze_seasonal_rainfall_by_location(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare dry and rainy season rainfall across locations."""
    result = (
        df.groupby(
            ["location_id", "location_name", "season"],
            as_index=False,
        )
        .agg(
            mean_hourly_rainfall_mm=("rain", "mean"),
            total_rainfall_mm=("rain", "sum"),
            observed_hours=("rain", "count"),
            rainy_hours=("rain", lambda values: (values > 0).sum()),
        )
    )

    result["rainy_hour_percentage"] = (
        result["rainy_hours"] / result["observed_hours"] * 100
    )

    return result


def analyze_rainfall_thresholds_by_location(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Count rainfall events exceeding configured thresholds."""
    results = []

    for location, group in df.groupby("location_name"):
        for threshold in RAINFALL_THRESHOLDS:
            results.append(
                {
                    "location_name": location,
                    "threshold_mm": threshold,
                    "record_count": len(group),
                    "exceedance_hours": (group["rain"] >= threshold).sum(),
                    "exceedance_percentage": (
                        (group["rain"] >= threshold).sum()
                        / len(group)
                        * 100
                    ),
                }
            )

    return pd.DataFrame(results)


def plot_location_rainfall(
    location_stats: pd.DataFrame,
) -> None:
    """Plot average hourly rainfall by location."""
    plot_df = location_stats.sort_values(
        "mean_hourly_rainfall_mm",
        ascending=True,
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=plot_df,
        x="mean_hourly_rainfall_mm",
        y="location_name",
        hue="location_name",
        palette="Blues_r",
        legend=False,
    )

    plt.xlabel("Mean hourly rainfall (mm)")
    plt.ylabel("Location")
    plt.title("Average Hourly Rainfall by Location")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "spatial_mean_rainfall.png",
        dpi=300,
    )
    plt.close()


def plot_monthly_rainfall_heatmap(
    monthly_stats: pd.DataFrame,
) -> None:
    """Plot monthly average hourly rainfall by location."""
    pivot = monthly_stats.pivot(
        index="location_name",
        columns="month",
        values="mean_hourly_rainfall_mm",
    )

    plt.figure(figsize=(13, 6))

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
    )

    plt.xlabel("Month")
    plt.ylabel("Location")
    plt.title("Monthly Average Hourly Rainfall by Location")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "spatial_monthly_rainfall_heatmap.png",
        dpi=300,
    )
    plt.close()


def plot_seasonal_rainfall(
    seasonal_stats: pd.DataFrame,
) -> None:
    """Plot seasonal average hourly rainfall by location."""
    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=seasonal_stats,
        x="location_name",
        y="mean_hourly_rainfall_mm",
        hue="season",
    )

    plt.xlabel("Location")
    plt.ylabel("Mean hourly rainfall (mm)")
    plt.title("Dry and Rainy Season Rainfall by Location")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "spatial_seasonal_rainfall.png",
        dpi=300,
    )
    plt.close()


def run_spatial_analysis() -> None:
    """Run spatial rainfall analysis."""
    print("Loading weather data...")

    df = load_weather_data()
    df = prepare_spatial_data(df)

    print(f"Total records: {len(df):,}")
    print(f"Locations: {df['location_name'].nunique()}")

    # 1. Overall rainfall by location
    location_stats = analyze_rainfall_by_location(df)

    location_stats.to_csv(
        OUTPUT_DIR / "spatial_location_summary.csv",
        index=False,
    )

    plot_location_rainfall(location_stats)

    # 2. Monthly rainfall by location
    monthly_stats = analyze_monthly_rainfall_by_location(df)

    monthly_stats.to_csv(
        OUTPUT_DIR / "spatial_monthly_rainfall.csv",
        index=False,
    )

    plot_monthly_rainfall_heatmap(monthly_stats)

    # 3. Seasonal rainfall by location
    seasonal_stats = analyze_seasonal_rainfall_by_location(df)

    seasonal_stats.to_csv(
        OUTPUT_DIR / "spatial_seasonal_rainfall.csv",
        index=False,
    )

    plot_seasonal_rainfall(seasonal_stats)

    # 4. Rainfall threshold analysis
    threshold_stats = analyze_rainfall_thresholds_by_location(df)

    threshold_stats.to_csv(
        OUTPUT_DIR / "spatial_rainfall_thresholds.csv",
        index=False,
    )

    print("\n========== RAINFALL BY LOCATION ==========")
    print(location_stats.round(3).to_string(index=False))

    print("\n========== SEASONAL RAINFALL BY LOCATION ==========")
    print(seasonal_stats.round(3).to_string(index=False))

    print("\n========== RAINFALL THRESHOLDS BY LOCATION ==========")
    print(threshold_stats.round(3).to_string(index=False))

    print("\nSpatial analysis completed.")


if __name__ == "__main__":
    run_spatial_analysis()
