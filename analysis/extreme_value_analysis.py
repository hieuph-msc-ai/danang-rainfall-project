"""Analyze extreme rainfall and surface pressure values."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.config import OUTPUT_DIR, RAINFALL_THRESHOLDS
from analysis.data_loader import load_weather_data


def analyze_rainfall_frequency(df: pd.DataFrame) -> None:
    """Summarize rainfall frequency at different hourly thresholds."""

    results = []

    for variable in ["precipitation", "rain"]:
        values = df[variable].dropna()
        total = len(values)

        results.append(
            {
                "variable": variable,
                "total_records": total,
                "zero_records": int((values == 0).sum()),
                "zero_percentage": (values == 0).mean() * 100,
                "positive_records": int((values > 0).sum()),
                "positive_percentage": (values > 0).mean() * 100,
                "mean_positive": values[values > 0].mean(),
                "maximum": values.max(),
            }
        )

        for threshold in RAINFALL_THRESHOLDS:
            count = int((values >= threshold).sum())

            results.append(
                {
                    "variable": f"{variable} >= {threshold} mm",
                    "total_records": total,
                    "zero_records": None,
                    "zero_percentage": None,
                    "positive_records": count,
                    "positive_percentage": count / total * 100,
                    "mean_positive": None,
                    "maximum": None,
                }
            )

    summary = pd.DataFrame(results)
    summary.to_csv(
        OUTPUT_DIR / "rainfall_frequency_summary.csv",
        index=False,
    )

    print("\n========== RAINFALL FREQUENCY ==========")
    print(summary.round(3).to_string(index=False))


def analyze_heavy_rainfall_records(df: pd.DataFrame) -> None:
    """Export records with the highest rainfall values."""

    columns = [
        "location_name",
        "datetime",
        "precipitation",
        "rain",
    ]

    for variable in ["precipitation", "rain"]:
        top_records = df.nlargest(20, variable)[columns].sort_values(
            variable, ascending=False
        )

        top_records.to_csv(
            OUTPUT_DIR / f"top_20_{variable}_records.csv",
            index=False,
        )

        print(f"\n========== TOP 20 {variable.upper()} ==========")
        print(top_records.to_string(index=False))


def plot_rainfall_extremes(df: pd.DataFrame) -> None:
    """Visualize positive rainfall distributions."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for index, variable in enumerate(["precipitation", "rain"]):
        positive_values = df.loc[df[variable] > 0, variable]

        sns.histplot(
            x=np.log1p(positive_values),
            bins=50,
            ax=axes[index],
        )

        axes[index].set_title(f"Log-transformed Positive {variable}")
        axes[index].set_xlabel("log(1 + rainfall in mm)")
        axes[index].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "rainfall_extreme_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def analyze_surface_pressure(df: pd.DataFrame) -> None:
    """Analyze global and location-level surface pressure outliers."""

    pressure = df["surface_pressure"].dropna()

    q1 = pressure.quantile(0.25)
    q3 = pressure.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    global_outliers = df[
        (df["surface_pressure"] < lower_bound) | (df["surface_pressure"] > upper_bound)
    ].copy()

    global_outliers = global_outliers.sort_values("surface_pressure")

    print("\n========== GLOBAL SURFACE PRESSURE ==========")
    print(f"Q1: {q1:.2f} hPa")
    print(f"Q3: {q3:.2f} hPa")
    print(f"IQR: {iqr:.2f} hPa")
    print(f"Lower bound: {lower_bound:.2f} hPa")
    print(f"Upper bound: {upper_bound:.2f} hPa")
    print(f"Outlier records: {len(global_outliers):,}")

    global_outliers.to_csv(
        OUTPUT_DIR / "surface_pressure_global_outliers.csv",
        index=False,
    )

    # Calculate pressure statistics and local IQR outliers
    # independently for each location.
    location_results = []

    for location_name, group in df.groupby("location_name"):
        values = group["surface_pressure"].dropna()

        location_q1 = values.quantile(0.25)
        location_q3 = values.quantile(0.75)
        location_iqr = location_q3 - location_q1

        location_lower = location_q1 - 1.5 * location_iqr
        location_upper = location_q3 + 1.5 * location_iqr

        local_outlier_count = int(
            ((values < location_lower) | (values > location_upper)).sum()
        )

        global_outlier_count = int(
            ((values < lower_bound) | (values > upper_bound)).sum()
        )

        location_results.append(
            {
                "location_name": location_name,
                "count": len(values),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std(),
                "min": values.min(),
                "max": values.max(),
                "global_iqr_outliers": global_outlier_count,
                "local_iqr_outliers": local_outlier_count,
                "local_lower_bound": location_lower,
                "local_upper_bound": location_upper,
            }
        )

    location_summary = pd.DataFrame(location_results)

    location_summary.to_csv(
        OUTPUT_DIR / "surface_pressure_by_location.csv",
        index=False,
    )

    print("\n========== SURFACE PRESSURE BY LOCATION ==========")
    print(location_summary.round(2).to_string(index=False))


def plot_surface_pressure(df: pd.DataFrame) -> None:
    """Visualize surface pressure globally and by location."""

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.histplot(
        data=df,
        x="surface_pressure",
        bins=60,
        ax=axes[0],
    )
    axes[0].set_title("Surface Pressure Distribution")
    axes[0].set_xlabel("Surface Pressure (hPa)")
    axes[0].set_ylabel("Frequency")

    sns.boxplot(
        data=df,
        x="location_name",
        y="surface_pressure",
        ax=axes[1],
    )
    axes[1].set_title("Surface Pressure by Location")
    axes[1].set_xlabel("Location")
    axes[1].set_ylabel("Surface Pressure (hPa)")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "surface_pressure_by_location.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def main() -> None:
    """Run extreme value analysis."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_weather_data()

    print("========== DATASET INFORMATION ==========")
    print(f"Total records: {len(df):,}")
    print(f"Locations: {df['location_name'].nunique()}")
    print(f"Start: {df['datetime'].min()}")
    print(f"End: {df['datetime'].max()}")

    analyze_rainfall_frequency(df)
    analyze_heavy_rainfall_records(df)
    plot_rainfall_extremes(df)

    analyze_surface_pressure(df)
    plot_surface_pressure(df)

    print("\nExtreme value analysis completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
