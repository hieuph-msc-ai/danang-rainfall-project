"""Analyze monthly target rainfall distribution across dataset splits."""

import matplotlib.pyplot as plt
import pandas as pd

from ml.config import (
    DATASET_SPLITS,
    OUTPUT_DIR,
    TARGET_COLUMN,
    TIME_COLUMN,
)


def load_datasets() -> pd.DataFrame:
    """Load all dataset splits and combine them."""

    frames = []

    for split_name in DATASET_SPLITS:
        file_path = OUTPUT_DIR / f"{split_name}.csv"

        df = pd.read_csv(file_path)

        df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN])

        df["dataset"] = split_name

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def analyze_monthly_rainfall(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly rainfall statistics."""

    df["year_month"] = df[TIME_COLUMN].dt.strftime("%Y-%m")

    monthly = (
        df.groupby(["dataset", "year_month"])
        .agg(
            records=(TARGET_COLUMN, "count"),
            mean_rainfall=(TARGET_COLUMN, "mean"),
            rainy_hours=(TARGET_COLUMN, lambda x: (x > 0).sum()),
            heavy_rain_hours=(TARGET_COLUMN, lambda x: (x >= 10).sum()),
        )
        .reset_index()
    )

    monthly["rainy_ratio"] = (
        monthly["rainy_hours"] / monthly["records"] * 100
    )

    monthly["heavy_rain_ratio"] = (
        monthly["heavy_rain_hours"] / monthly["records"] * 100
    )

    return monthly


def plot_monthly_rainfall(monthly: pd.DataFrame) -> None:
    """Plot monthly mean rainfall for each dataset split."""

    plt.figure(figsize=(14, 6))

    for split_name in DATASET_SPLITS:
        subset = monthly[monthly["dataset"] == split_name]

        plt.plot(
            subset["year_month"],
            subset["mean_rainfall"],
            marker="o",
            label=split_name,
        )

    plt.title("Monthly Mean Rainfall Across Dataset Splits")
    plt.xlabel("Month")
    plt.ylabel("Mean Rainfall (mm/hour)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "monthly_target_distribution.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved chart: {output_path}")


def main() -> None:
    """Run monthly rainfall analysis."""

    print("Loading datasets...")
    df = load_datasets()

    monthly = analyze_monthly_rainfall(df)

    print("\n========== MONTHLY TARGET DISTRIBUTION ==========")

    print(
        monthly.round(3).to_string(index=False)
    )

    monthly.to_csv(
        OUTPUT_DIR / "monthly_target_statistics.csv",
        index=False,
    )

    plot_monthly_rainfall(monthly)

    print("\nMonthly target analysis completed.")


if __name__ == "__main__":
    main()
