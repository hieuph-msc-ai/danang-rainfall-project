"""Analyze target rainfall distribution across dataset splits."""

import matplotlib.pyplot as plt
import pandas as pd

from ml.config import (
    DATASET_SPLITS,
    DATASET_OUTPUT_DIR,
    EDA_OUTPUT_DIR,
    RAINFALL_THRESHOLDS,
    TARGET_COLUMN,
)


def load_target_data() -> dict[str, pd.Series]:
    """Load target values from train, validation, and test datasets."""

    target_data = {}

    for split_name in DATASET_SPLITS:
        file_path = DATASET_OUTPUT_DIR / f"{split_name}.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        df = pd.read_csv(file_path)

        if TARGET_COLUMN not in df.columns:
            raise ValueError(
                f"Target column '{TARGET_COLUMN}' not found in {file_path}"
            )

        target_data[split_name] = df[TARGET_COLUMN]

    return target_data


def calculate_statistics(
    target_data: dict[str, pd.Series],
) -> pd.DataFrame:
    """Calculate descriptive statistics for each dataset split."""

    results = []

    for split_name, target in target_data.items():
        total = len(target)
        no_rain = (target == 0).sum()
        rain = (target > 0).sum()

        results.append(
            {
                "dataset": split_name,
                "total_records": total,
                "no_rain_records": no_rain,
                "rain_records": rain,
                "no_rain_ratio": no_rain / total * 100,
                "rain_ratio": rain / total * 100,
                "mean": target.mean(),
                "median": target.median(),
                "std": target.std(),
                "min": target.min(),
                "max": target.max(),
                "p95": target.quantile(0.95),
                "p99": target.quantile(0.99),
            }
        )

    return pd.DataFrame(results)


def calculate_rainfall_thresholds(
    target_data: dict[str, pd.Series],
) -> pd.DataFrame:
    """Calculate rainfall frequency at different thresholds."""

    results = []

    for split_name, target in target_data.items():
        total = len(target)

        for threshold in RAINFALL_THRESHOLDS:
            count = (target >= threshold).sum()

            results.append(
                {
                    "dataset": split_name,
                    "threshold_mm": threshold,
                    "record_count": count,
                    "ratio": count / total * 100,
                }
            )

    return pd.DataFrame(results)


def plot_rainfall_ratio(statistics: pd.DataFrame) -> None:
    """Plot the proportion of rainy and non-rainy records."""

    plot_data = statistics.set_index("dataset")[["no_rain_ratio", "rain_ratio"]]

    ax = plot_data.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 5),
        width=0.6,
    )

    ax.set_title("Rainfall Distribution Across Dataset Splits")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 100)
    ax.legend(["No Rain", "Rain"])
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=0)
    plt.tight_layout()

    output_path = EDA_OUTPUT_DIR / "target_distribution.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved chart: {output_path}")


def plot_positive_rainfall(
    target_data: dict[str, pd.Series],
) -> None:
    """Plot the distribution of positive rainfall values."""

    plt.figure(figsize=(9, 5))

    for split_name, target in target_data.items():
        positive_rain = target[target > 0]

        plt.hist(
            positive_rain,
            bins=50,
            alpha=0.4,
            label=split_name,
        )

    plt.title("Positive Rainfall Distribution")
    plt.xlabel("Rainfall (mm/hour)")
    plt.ylabel("Frequency")
    plt.yscale("log")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = EDA_OUTPUT_DIR / "positive_rainfall_distribution.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved chart: {output_path}")


def main() -> None:
    """Run target distribution analysis."""

    print("Loading target datasets...")
    target_data = load_target_data()

    print("\n========== TARGET STATISTICS ==========")
    statistics = calculate_statistics(target_data)
    print(statistics.round(3).to_string(index=False))

    statistics.to_csv(
        EDA_OUTPUT_DIR / "target_statistics.csv",
        index=False,
    )

    print("\n========== RAINFALL THRESHOLDS ==========")
    thresholds = calculate_rainfall_thresholds(target_data)
    print(thresholds.round(3).to_string(index=False))

    thresholds.to_csv(
        EDA_OUTPUT_DIR / "rainfall_thresholds.csv",
        index=False,
    )

    plot_rainfall_ratio(statistics)
    plot_positive_rainfall(target_data)

    print("\nTarget distribution analysis completed.")


if __name__ == "__main__":
    main()
