"""Analyze distributions of weather variables and detect statistical outliers."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math

from analysis.config import OUTPUT_DIR, WEATHER_VARIABLES
from analysis.data_loader import load_weather_data

"""
Wind direction is excluded from ordinary distribution & 
    IQR analysis because it is a circular variable.
"""


def plot_histograms(df: pd.DataFrame) -> None:
    """Plot histograms of weather variables."""

    # Exclude wind direction because it is a circular variable.
    variables = [
        column
        for column in WEATHER_VARIABLES
        if column not in {"wind_direction_10m", "wind_direction_100m"}
    ]

    columns = 2
    rows = math.ceil(len(variables) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(16, 4 * rows))
    axes = np.asarray(axes).reshape(-1)

    for index, column in enumerate(variables):
        sns.histplot(
            data=df,
            x=column,
            bins=50,
            kde=True,
            ax=axes[index],
        )

        axes[index].set_title(f"Distribution of {column}")
        axes[index].set_xlabel(column)
        axes[index].set_ylabel("Frequency")

    for axis in axes[len(variables) :]:
        axis.set_visible(False)

    axes[-1].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "weather_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_rainfall_distribution(df: pd.DataFrame) -> None:
    """Analyze rainfall distribution including and excluding zero values."""

    rainy_df = df[df["rain"] > 0].copy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Rainfall including zero values.
    sns.histplot(
        data=df,
        x="rain",
        bins=50,
        ax=axes[0],
    )

    axes[0].set_title("Rainfall Distribution (All Records)")
    axes[0].set_xlabel("Rainfall (mm)")
    axes[0].set_ylabel("Frequency")

    # 2. Positive rainfall only.
    sns.histplot(
        data=rainy_df,
        x="rain",
        bins=50,
        kde=True,
        ax=axes[1],
    )

    axes[1].set_title("Positive Rainfall Distribution")
    axes[1].set_xlabel("Rainfall (mm)")
    axes[1].set_ylabel("Frequency")

    # 3. Positive rainfall with log1p transformation.
    sns.histplot(
        x=np.log1p(rainy_df["rain"]),
        bins=50,
        kde=True,
        ax=axes[2],
    )

    axes[2].set_title("Log-transformed Positive Rainfall")
    axes[2].set_xlabel("log(1 + Rainfall)")
    axes[2].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "rainfall_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


"""
Rainfall is analyzed separately for IQR because it contains many zeros.
"""


def plot_boxplots(df: pd.DataFrame) -> None:
    """Plot boxplots of weather variables."""

    # Exclude wind direction because it is a circular variable.
    variables = [
        column
        for column in WEATHER_VARIABLES
        if column not in {"wind_direction_10m", "wind_direction_100m"}
    ]

    columns = 2
    rows = math.ceil(len(variables) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(16, 4 * rows))
    axes = np.asarray(axes).reshape(-1)

    for index, column in enumerate(variables):
        sns.boxplot(
            data=df,
            y=column,
            ax=axes[index],
        )

        axes[index].set_title(f"Boxplot of {column}")
        axes[index].set_ylabel(column)

    for axis in axes[len(variables) :]:
        axis.set_visible(False)

    axes[-1].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "weather_boxplots.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def calculate_iqr_outliers(
    df: pd.DataFrame,
    columns: list[str],
    dataset_name: str,
) -> list[dict]:
    """Calculate statistical outliers using the IQR method."""

    results = []

    for column in columns:
        series = df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (series < lower_bound) | (series > upper_bound)

        outlier_count = int(outlier_mask.sum())

        results.append(
            {
                "dataset": dataset_name,
                "variable": column,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "outlier_count": outlier_count,
                "outlier_percentage": (outlier_count / len(series) * 100),
            }
        )

    return results


def generate_iqr_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate IQR summary for weather variables and positive rainfall."""

    results = []

    # Exclude rainfall and wind direction from ordinary IQR analysis.
    iqr_variables = [
        column
        for column in WEATHER_VARIABLES
        if column not in ["rain", "wind_direction_10m", "wind_direction_100m"]
    ]

    results.extend(
        calculate_iqr_outliers(
            df=df,
            columns=iqr_variables,
            dataset_name="All records",
        )
    )

    # Analyze rainfall separately because it contains many zero values.
    rainy_df = df[df["rain"] > 0]

    results.extend(
        calculate_iqr_outliers(
            df=rainy_df,
            columns=["rain"],
            dataset_name="Positive rainfall only",
        )
    )

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT_DIR / "iqr_outlier_summary.csv",
        index=False,
    )

    return summary


def main() -> None:
    """Run distribution analysis."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_weather_data()

    print("========== DATASET INFORMATION ==========")
    print(f"Total records: {len(df):,}")
    print(f"Locations: {df['location_name'].nunique()}")
    print(f"Start: {df['datetime'].min()}")
    print(f"End: {df['datetime'].max()}")

    print("\n========== GENERATING DISTRIBUTION PLOTS ==========")

    plot_histograms(df)
    plot_rainfall_distribution(df)
    plot_boxplots(df)

    print("\n========== IQR OUTLIER ANALYSIS ==========")

    summary = generate_iqr_summary(df)
    print(summary.round(3).to_string(index=False))

    print("\nDistribution analysis completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
