"""Analyze feature distribution shifts by month and location."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from ml.config import (
    TRAIN_END,
    VALIDATION_END,
    OUTPUT_DIR,
    WEATHER_FEATURES,
    WIND_FEATURES,
    RAINFALL_FEATURES,
)
from ml.feature_engineering import build_features


FEATURES = (
    WEATHER_FEATURES
    + WIND_FEATURES
    + RAINFALL_FEATURES
)

PLOT_FEATURES = [
    "relative_humidity_2m",
    "cloud_cover",
    "wind_speed_10m",
    "temperature_2m",
    "rain_rolling_mean_24h",
]

def load_datasets() -> pd.DataFrame:
    """Load feature data from PostgreSQL and create chronological splits."""
    print("Building features from PostgreSQL...")

    df = build_features()

    df["target_datetime"] = pd.to_datetime(
        df["target_datetime"]
    )

    train_end = pd.Timestamp(TRAIN_END, tz="Asia/Ho_Chi_Minh")
    validation_end = pd.Timestamp(
        VALIDATION_END,
        tz="Asia/Ho_Chi_Minh",
    )

    df["dataset"] = "test"

    df.loc[
        df["target_datetime"] < train_end,
        "dataset",
    ] = "train"

    df.loc[
        (df["target_datetime"] >= train_end)
        & (df["target_datetime"] < validation_end),
        "dataset",
    ] = "validation"

    if "location_name" not in df.columns:
        raise ValueError("Missing location_name in feature dataset.")

    # Standardize location column for analysis.
    df["location"] = df["location_name"]

    df["month"] = df["target_datetime"].dt.month

    print("\nDataset summary:")
    print(df.groupby("dataset").size())

    return df


def compare_distributions(
    baseline: pd.Series,
    comparison: pd.Series,
) -> dict:
    """Calculate distribution differences against a baseline."""
    baseline = pd.to_numeric(
        baseline,
        errors="coerce",
    ).dropna()

    comparison = pd.to_numeric(
        comparison,
        errors="coerce",
    ).dropna()

    if baseline.empty or comparison.empty:
        return {
            "baseline_mean": np.nan,
            "comparison_mean": np.nan,
            "smd": np.nan,
            "wasserstein_distance": np.nan,
        }

    baseline_std = baseline.std()

    smd = (
        (comparison.mean() - baseline.mean()) / baseline_std
        if baseline_std > 0
        else np.nan
    )

    distance = wasserstein_distance(
        baseline,
        comparison,
    )

    return {
        "baseline_mean": baseline.mean(),
        "comparison_mean": comparison.mean(),
        "smd": smd,
        "wasserstein_distance": distance,
    }


def analyze_group(
    dataframe: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """Compare Validation and Test with Train within matching groups."""
    results = []

    train = dataframe[dataframe["dataset"] == "train"]

    for split in ["validation", "test"]:
        comparison = dataframe[dataframe["dataset"] == split]

        baseline_groups = {
            key: group
            for key, group in train.groupby(
                group_columns,
                observed=True,
            )
        }

        comparison_groups = comparison.groupby(
            group_columns,
            observed=True,
        )

        for key, comparison_group in comparison_groups:
            if not isinstance(key, tuple):
                key = (key,)

            baseline_group = baseline_groups.get(key)

            if baseline_group is None:
                continue

            for feature in FEATURES:
                metrics = compare_distributions(
                    baseline_group[feature],
                    comparison_group[feature],
                )

                result = {
                    column: value
                    for column, value in zip(group_columns, key)
                }

                result.update(
                    {
                        "dataset": split,
                        "feature": feature,
                        "baseline_count": baseline_group[feature].count(),
                        "comparison_count": comparison_group[feature].count(),
                        **metrics,
                    }
                )

                results.append(result)

    return pd.DataFrame(results)


def save_monthly_statistics(dataframe: pd.DataFrame) -> None:
    """Save feature statistics grouped by dataset and calendar month."""
    results = []

    for (split, month), group in dataframe.groupby(
        ["dataset", "month"],
        observed=True,
    ):
        for feature in FEATURES:
            values = group[feature].dropna()

            results.append(
                {
                    "dataset": split,
                    "month": month,
                    "feature": feature,
                    "count": len(values),
                    "mean": values.mean(),
                    "median": values.median(),
                    "std": values.std(),
                    "p95": values.quantile(0.95),
                }
            )

    output = pd.DataFrame(results)
    path = OUTPUT_DIR / "feature_statistics_by_month.csv"
    output.to_csv(path, index=False)

    print(f"Monthly statistics saved: {path}")


def save_location_statistics(dataframe: pd.DataFrame) -> None:
    """Save feature statistics grouped by dataset and location."""
    results = []

    for (split, location), group in dataframe.groupby(
        ["dataset", "location"],
        observed=True,
    ):
        for feature in FEATURES:
            values = group[feature].dropna()

            results.append(
                {
                    "dataset": split,
                    "location": location,
                    "feature": feature,
                    "count": len(values),
                    "mean": values.mean(),
                    "median": values.median(),
                    "std": values.std(),
                    "p95": values.quantile(0.95),
                }
            )

    output = pd.DataFrame(results)
    path = OUTPUT_DIR / "feature_statistics_by_location.csv"
    output.to_csv(path, index=False)

    print(f"Location statistics saved: {path}")


def plot_monthly_shift(results: pd.DataFrame) -> None:
    """Plot monthly SMD for selected features."""
    features = [
        feature
        for feature in PLOT_FEATURES
        if feature in results["feature"].unique()
    ]

    fig, axes = plt.subplots(
        len(features),
        1,
        figsize=(12, len(features) * 3.5),
    )

    if len(features) == 1:
        axes = [axes]

    for ax, feature in zip(axes, features):
        subset = results[results["feature"] == feature]

        for split in ["validation", "test"]:
            split_data = subset[
                subset["dataset"] == split
            ].sort_values("month")

            ax.plot(
                split_data["month"],
                split_data["smd"],
                marker="o",
                label=split.capitalize(),
            )

        ax.axhline(0, linestyle="--", linewidth=1)
        ax.axhline(0.2, linestyle=":", linewidth=1)
        ax.axhline(-0.2, linestyle=":", linewidth=1)

        ax.set_title(feature)
        ax.set_xlabel("Month")
        ax.set_ylabel("SMD")
        ax.set_xticks(range(1, 13))
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Monthly Feature Distribution Shift vs Train",
        fontsize=15,
    )
    fig.tight_layout()

    path = OUTPUT_DIR / "feature_shift_by_month.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Monthly shift plot saved: {path}")


def plot_location_shift(results: pd.DataFrame) -> None:
    """Plot Test SMD by location for selected features."""
    features = [
        feature
        for feature in PLOT_FEATURES
        if feature in results["feature"].unique()
    ]

    test_results = results[
        results["dataset"] == "test"
    ]

    fig, axes = plt.subplots(
        len(features),
        1,
        figsize=(12, len(features) * 3.5),
    )

    if len(features) == 1:
        axes = [axes]

    for ax, feature in zip(axes, features):
        subset = test_results[
            test_results["feature"] == feature
        ].sort_values("location")

        ax.bar(
            subset["location"].astype(str),
            subset["smd"],
        )

        ax.axhline(0, linestyle="--", linewidth=1)
        ax.axhline(0.2, linestyle=":", linewidth=1)
        ax.axhline(-0.2, linestyle=":", linewidth=1)

        ax.set_title(feature)
        ax.set_xlabel("Location")
        ax.set_ylabel("SMD")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Test Feature Distribution Shift by Location vs Train",
        fontsize=15,
    )
    fig.tight_layout()

    path = OUTPUT_DIR / "feature_shift_by_location.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Location shift plot saved: {path}")


def main() -> None:
    """Run monthly and location-based feature shift analysis."""
    print("Loading datasets...")
    dataframe = load_datasets()

    print("\n========== DATASET SUMMARY ==========")
    print(
        dataframe.groupby("dataset", observed=True)
        .size()
        .to_string()
    )

    print("\nSaving monthly feature statistics...")
    save_monthly_statistics(dataframe)

    print("\nSaving location feature statistics...")
    save_location_statistics(dataframe)

    print("\nAnalyzing feature shift by month...")
    monthly_shift = analyze_group(
        dataframe,
        ["month"],
    )

    monthly_path = OUTPUT_DIR / "feature_shift_by_month.csv"
    monthly_shift.to_csv(monthly_path, index=False)
    print(f"Monthly shift saved: {monthly_path}")

    print("\nAnalyzing feature shift by location...")
    location_shift = analyze_group(
        dataframe,
        ["location"],
    )

    location_path = OUTPUT_DIR / "feature_shift_by_location.csv"
    location_shift.to_csv(location_path, index=False)
    print(f"Location shift saved: {location_path}")

    print("\nAnalyzing feature shift by month and location...")
    month_location_shift = analyze_group(
        dataframe,
        ["month", "location"],
    )

    month_location_path = (
        OUTPUT_DIR / "feature_shift_by_month_location.csv"
    )
    month_location_shift.to_csv(
        month_location_path,
        index=False,
    )
    print(f"Month-location shift saved: {month_location_path}")

    print("\nGenerating plots...")
    plot_monthly_shift(monthly_shift)
    plot_location_shift(location_shift)

    print("\n========== TEST MONTHLY SHIFT SUMMARY ==========")
    print(
        monthly_shift[
            monthly_shift["dataset"] == "test"
        ][["month", "feature", "smd"]]
        .sort_values(["month", "feature"])
        .to_string(index=False)
    )

    print("\n========== TEST LOCATION SHIFT SUMMARY ==========")
    print(
        location_shift[
            location_shift["dataset"] == "test"
        ][["location", "feature", "smd"]]
        .sort_values(["location", "feature"])
        .to_string(index=False)
    )

    print("\nFeature shift analysis completed.")


if __name__ == "__main__":
    main()