"""Correlation analysis module for weather data."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

from analysis.data_loader import load_weather_data
from analysis.config import OUTPUT_DIR, CORRELATION_VARIABLES


def calculate_correlation(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Calculate correlation matrix using the specified method."""
    return df[CORRELATION_VARIABLES].corr(method=method)


def analyze_rain_correlation(
    df: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    """Analyze correlation between rainfall and weather variables."""
    correlation = (
        df[CORRELATION_VARIABLES]
        .corr(method=method)["rain"]
        .drop("rain")
        .sort_values(ascending=False)
    )

    return correlation.rename_axis("variable").reset_index(name=f"{method}_correlation")


def plot_correlation_heatmap(
    correlation: pd.DataFrame,
    title: str,
    filename: str,
) -> None:
    """Plot and save a correlation heatmap."""
    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
    )

    plt.title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()


def plot_rain_correlation(
    correlation: pd.DataFrame,
    method: str,
    filename: str,
) -> None:
    """Plot correlation between rainfall and weather variables."""
    correlation = correlation.sort_values(f"{method}_correlation")

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=correlation,
        x=f"{method}_correlation",
        y="variable",
        hue="variable",
        palette="coolwarm",
        legend=False,
    )

    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlim(-1, 1)
    plt.xlabel(f"{method.capitalize()} correlation with rain")
    plt.ylabel("Weather variables")
    plt.title(
        f"{method.capitalize()} Correlation with Rainfall",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()


def analyze_positive_rainfall(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze correlations using only records with positive rainfall."""
    rainy_df = df.loc[
        df["rain"] > 0,
        CORRELATION_VARIABLES,
    ]

    pearson = (
        rainy_df.corr(method="pearson")["rain"]
        .drop("rain")
        .rename("pearson_correlation")
    )

    spearman = (
        rainy_df.corr(method="spearman")["rain"]
        .drop("rain")
        .rename("spearman_correlation")
    )

    result = pd.concat([pearson, spearman], axis=1)
    result.index.name = "variable"

    return result.reset_index()


def analyze_correlation_by_location(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate rainfall correlations separately for each location."""
    results = []

    for location, group in df.groupby("location_name"):
        correlations = (
            group[CORRELATION_VARIABLES].corr(method="spearman")["rain"].drop("rain")
        )

        for variable, value in correlations.items():
            results.append(
                {
                    "location_name": location,
                    "variable": variable,
                    "spearman_correlation": value,
                }
            )

    return pd.DataFrame(results)


def transform_wind_direction(df: pd.DataFrame) -> pd.DataFrame:
    """Transform 10 m and 100 m wind directions into sine/cosine components."""
    df = df.copy()

    for height in ("10m", "100m"):
        angle = np.radians(df[f"wind_direction_{height}"])
        prefix = "wind_direction" if height == "10m" else f"wind_direction_{height}"
        df[f"{prefix}_sin"] = np.sin(angle)
        df[f"{prefix}_cos"] = np.cos(angle)

    return df


def run_correlation_analysis() -> None:
    """Run the complete correlation analysis."""
    print("Loading weather data...")

    df = load_weather_data()
    df = transform_wind_direction(df)

    print(f"Total records: {len(df):,}")
    print(f"Locations: {df['location_name'].nunique()}")

    analysis_df = df[CORRELATION_VARIABLES].dropna()

    print(f"Records used: {len(analysis_df):,}")

    # 1. Pearson correlation
    pearson = calculate_correlation(
        analysis_df,
        method="pearson",
    )

    pearson.to_csv(
        OUTPUT_DIR / "pearson_correlation.csv",
        index=True,
    )

    plot_correlation_heatmap(
        pearson,
        "Pearson Correlation Matrix",
        "pearson_heatmap.png",
    )

    # 2. Spearman correlation
    spearman = calculate_correlation(
        analysis_df,
        method="spearman",
    )

    spearman.to_csv(
        OUTPUT_DIR / "spearman_correlation.csv",
        index=True,
    )

    plot_correlation_heatmap(
        spearman,
        "Spearman Correlation Matrix",
        "spearman_heatmap.png",
    )

    # 3. Rainfall correlation summary
    pearson_rain = analyze_rain_correlation(
        analysis_df,
        method="pearson",
    )

    spearman_rain = analyze_rain_correlation(
        analysis_df,
        method="spearman",
    )

    rain_summary = pearson_rain.merge(
        spearman_rain,
        on="variable",
    )

    rain_summary.to_csv(
        OUTPUT_DIR / "rain_correlation_summary.csv",
        index=False,
    )

    plot_rain_correlation(
        rain_summary,
        "pearson",
        "rain_correlation.png",
    )

    # 4. Correlation using positive rainfall records only
    positive_rain = analyze_positive_rainfall(analysis_df)

    positive_rain.to_csv(
        OUTPUT_DIR / "rain_positive_correlation.csv",
        index=False,
    )

    # 5. Correlation by location
    location_correlation = analyze_correlation_by_location(df)

    location_correlation.to_csv(
        OUTPUT_DIR / "rain_correlation_by_location.csv",
        index=False,
    )

    print("\n========== PEARSON CORRELATION ==========")
    print(pearson.round(3).to_string())

    print("\n========== SPEARMAN CORRELATION ==========")
    print(spearman.round(3).to_string())

    print("\n========== RAINFALL CORRELATION ==========")
    print(rain_summary.round(3).to_string(index=False))

    print("\n========== POSITIVE RAINFALL CORRELATION ==========")
    print(positive_rain.round(3).to_string(index=False))

    print("\n========== CORRELATION BY LOCATION ==========")
    print(location_correlation.round(3).to_string(index=False))

    print("\nCorrelation analysis completed.")


if __name__ == "__main__":
    run_correlation_analysis()
