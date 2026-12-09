"""Analyze feature distribution across Train, Validation, and Test datasets."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from ml.config import (
    DATASET_SPLITS,
    OUTPUT_DIR,
    RAINFALL_FEATURES,
    WEATHER_FEATURES,
    WIND_FEATURES,
)


# Features used for distribution analysis.
DISTRIBUTION_FEATURES = (
    WEATHER_FEATURES
    + WIND_FEATURES
    + RAINFALL_FEATURES
)

# Features selected for visualization.
PLOT_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover",
    "rain_lag_1",
    "rain_lag_24",
    "rain_rolling_mean_24h",
]

# Rainfall features are highly skewed, so log1p is used for plotting.
LOG_FEATURES = {
    "precipitation",
    "rain",
    *RAINFALL_FEATURES,
}

DATASET_DIR = OUTPUT_DIR


def load_datasets() -> dict[str, pd.DataFrame]:
    """Load preprocessed datasets."""
    datasets = {}

    for split in DATASET_SPLITS:
        file_path = DATASET_DIR / f"{split}.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        datasets[split] = pd.read_csv(file_path)

    return datasets


def validate_features(
    datasets: dict[str, pd.DataFrame],
) -> list[str]:
    """Validate required features and return available features."""
    missing_features = {}

    for split, dataframe in datasets.items():
        missing = [
            feature
            for feature in DISTRIBUTION_FEATURES
            if feature not in dataframe.columns
        ]

        if missing:
            missing_features[split] = missing

    if missing_features:
        raise ValueError(
            f"Missing features in datasets: {missing_features}"
        )

    return DISTRIBUTION_FEATURES


def calculate_statistics(
    datasets: dict[str, pd.DataFrame],
    features: list[str],
) -> pd.DataFrame:
    """Calculate descriptive statistics for each feature and dataset."""
    results = []

    for split, dataframe in datasets.items():
        for feature in features:
            values = pd.to_numeric(
                dataframe[feature],
                errors="coerce",
            ).dropna()

            results.append(
                {
                    "dataset": split,
                    "feature": feature,
                    "count": len(values),
                    "mean": values.mean(),
                    "median": values.median(),
                    "std": values.std(),
                    "min": values.min(),
                    "p05": values.quantile(0.05),
                    "p25": values.quantile(0.25),
                    "p75": values.quantile(0.75),
                    "p95": values.quantile(0.95),
                    "max": values.max(),
                    "zero_ratio": (values == 0).mean() * 100,
                }
            )

    return pd.DataFrame(results)


def calculate_distribution_shift(
    datasets: dict[str, pd.DataFrame],
    features: list[str],
) -> pd.DataFrame:
    """Compare Validation and Test distributions against Train."""
    train = datasets["train"]
    results = []

    for split in ["validation", "test"]:
        comparison = datasets[split]

        for feature in features:
            train_values = pd.to_numeric(
                train[feature],
                errors="coerce",
            ).dropna()

            comparison_values = pd.to_numeric(
                comparison[feature],
                errors="coerce",
            ).dropna()

            train_std = train_values.std()

            # Standardized Mean Difference.
            if train_std == 0 or pd.isna(train_std):
                smd = np.nan
            else:
                smd = (
                    comparison_values.mean() - train_values.mean()
                ) / train_std

            # Wasserstein distance.
            distance = wasserstein_distance(
                train_values,
                comparison_values,
            )

            # Normalize distance by Train standard deviation.
            normalized_distance = (
                distance / train_std
                if train_std > 0
                else np.nan
            )

            results.append(
                {
                    "feature": feature,
                    "comparison": f"{split}_vs_train",
                    "train_mean": train_values.mean(),
                    "comparison_mean": comparison_values.mean(),
                    "smd": smd,
                    "wasserstein_distance": distance,
                    "normalized_wasserstein": normalized_distance,
                }
            )

    return pd.DataFrame(results)


def plot_feature_distributions(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """Plot feature distributions across the three datasets."""
    available_features = [
        feature
        for feature in PLOT_FEATURES
        if all(
            feature in dataframe.columns
            for dataframe in datasets.values()
        )
    ]

    columns = 2
    rows = int(np.ceil(len(available_features) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, rows * 4),
    )

    axes = np.array(axes).flatten()

    for index, feature in enumerate(available_features):
        ax = axes[index]

        for split, dataframe in datasets.items():
            values = pd.to_numeric(
                dataframe[feature],
                errors="coerce",
            ).dropna()

            if feature in LOG_FEATURES:
                values = np.log1p(values.clip(lower=0))
                xlabel = "log1p(value)"
            else:
                xlabel = feature

            ax.hist(
                values,
                bins=40,
                density=True,
                alpha=0.4,
                label=split.capitalize(),
            )

        ax.set_title(feature)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)

    for index in range(len(available_features), len(axes)):
        axes[index].set_visible(False)

    fig.suptitle(
        "Feature Distribution Across Datasets",
        fontsize=15,
    )
    fig.tight_layout()

    output_path = OUTPUT_DIR / "feature_distribution.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Distribution plot saved: {output_path}")


def main() -> None:
    """Run feature distribution analysis."""
    print("Loading datasets...")
    datasets = load_datasets()

    features = validate_features(datasets)

    print("\n========== DATASET SUMMARY ==========")
    for split, dataframe in datasets.items():
        print(f"{split.capitalize()}: {len(dataframe):,} records")

    print("\nCalculating descriptive statistics...")
    statistics = calculate_statistics(datasets, features)

    statistics_path = OUTPUT_DIR / "feature_statistics.csv"
    statistics.to_csv(statistics_path, index=False)

    print(f"Statistics saved: {statistics_path}")

    print("\nCalculating distribution shift...")
    shift = calculate_distribution_shift(datasets, features)

    shift_path = OUTPUT_DIR / "feature_distribution_shift.csv"
    shift.to_csv(shift_path, index=False)

    print(f"Distribution shift saved: {shift_path}")

    print("\nGenerating distribution plots...")
    plot_feature_distributions(datasets)

    print("\n========== DISTRIBUTION SHIFT SUMMARY ==========")

    summary_columns = [
        "feature",
        "comparison",
        "smd",
        "normalized_wasserstein",
    ]

    print(
        shift[summary_columns]
        .sort_values(
            ["comparison", "normalized_wasserstein"],
            ascending=[True, False],
        )
        .to_string(index=False)
    )

    print("\nFeature distribution analysis completed.")


if __name__ == "__main__":
    main()