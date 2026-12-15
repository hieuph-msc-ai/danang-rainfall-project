
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    DATASET_OUTPUT_DIR,
    TARGET_COLUMN,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASETS = {
    "Train": "train.csv",
    "Validation": "validation.csv",
    "Test": "test.csv",
}

RAIN_GROUPS = [
    "No rain",
    "Very light",
    "Light",
    "Moderate",
    "Heavy",
    "Very heavy",
]

OUTPUT_DIR = Path("ml/outputs/data_analysis")


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_dataset(
    dataset_name: str,
    filename: str,
) -> pd.DataFrame:

    file_path = Path(DATASET_OUTPUT_DIR) / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"{filename} is missing column: {TARGET_COLUMN}"
        )

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce",
    )

    invalid_count = int(
        df[TARGET_COLUMN].isna().sum()
    )

    if invalid_count:
        print(
            f"WARNING: {dataset_name} has "
            f"{invalid_count:,} invalid rainfall values."
        )

    return df


# ============================================================
# 3. CLASSIFY RAINFALL
# ============================================================

def classify_rainfall(
    rain: pd.Series,
) -> pd.Series:

    conditions = [
        rain == 0,

        (rain > 0) & (rain < 0.1),

        (rain >= 0.1) & (rain < 2.5),

        (rain >= 2.5) & (rain < 7.5),

        (rain >= 7.5) & (rain < 20),

        rain >= 20,
    ]

    return pd.Series(
        np.select(
            conditions,
            RAIN_GROUPS,
            default="Invalid",
        ),
        index=rain.index,
        name="rain_group",
    )


# ============================================================
# 4. DISTRIBUTION SUMMARY
# ============================================================

def calculate_distribution(
    df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    rain = df[TARGET_COLUMN].dropna()

    groups = classify_rainfall(rain)

    counts = (
        groups.value_counts()
        .reindex(RAIN_GROUPS, fill_value=0)
    )

    total = len(rain)

    summary = pd.DataFrame({
        "dataset": dataset_name,
        "rain_group": RAIN_GROUPS,
        "count": counts.values,
        "percentage": (
            counts.values / total * 100
            if total > 0
            else 0
        ),
    })

    return summary


# ============================================================
# 5. RAINFALL STATISTICS
# ============================================================

def calculate_statistics(
    df: pd.DataFrame,
    dataset_name: str,
) -> dict:

    rain = df[TARGET_COLUMN].dropna()

    stats = rain.describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            0.999,
        ]
    )

    result = {
        "dataset": dataset_name,
        "valid_count": int(len(rain)),
        "zero_count": int((rain == 0).sum()),
        "wet_count": int((rain > 0).sum()),
        "heavy_count": int((rain >= 7.5).sum()),
        "very_heavy_count": int((rain >= 20).sum()),
        "mean": stats["mean"],
        "std": stats["std"],
        "min": stats["min"],
        "median": stats["50%"],
        "p75": stats["75%"],
        "p90": stats["90%"],
        "p95": stats["95%"],
        "p99": stats["99%"],
        "p999": stats["99.9%"],
        "max": stats["max"],
    }

    result["zero_percentage"] = (
        result["zero_count"] / len(rain) * 100
        if len(rain) else 0
    )

    result["wet_percentage"] = (
        result["wet_count"] / len(rain) * 100
        if len(rain) else 0
    )

    result["heavy_percentage"] = (
        result["heavy_count"] / len(rain) * 100
        if len(rain) else 0
    )

    result["very_heavy_percentage"] = (
        result["very_heavy_count"] / len(rain) * 100
        if len(rain) else 0
    )

    return result


# ============================================================
# 6. MAIN
# ============================================================

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_distributions = []
    all_statistics = []

    print("\n" + "=" * 90)
    print("RAINFALL DISTRIBUTION ANALYSIS")
    print("=" * 90)

    for dataset_name, filename in DATASETS.items():

        print(f"\nAnalyzing {dataset_name}...")

        df = load_dataset(
            dataset_name,
            filename,
        )

        distribution = calculate_distribution(
            df,
            dataset_name,
        )

        statistics = calculate_statistics(
            df,
            dataset_name,
        )

        all_distributions.append(distribution)
        all_statistics.append(statistics)

        print(
            f"Rows: {len(df):,} | "
            f"Valid rainfall: {statistics['valid_count']:,}"
        )

    # --------------------------------------------------------
    # Combine results
    # --------------------------------------------------------

    distribution_df = pd.concat(
        all_distributions,
        ignore_index=True,
    )

    statistics_df = pd.DataFrame(
        all_statistics
    )

    distribution_pivot = (
        distribution_df
        .pivot(
            index="rain_group",
            columns="dataset",
            values="percentage",
        )
        .reindex(RAIN_GROUPS)
    )

    count_pivot = (
        distribution_df
        .pivot(
            index="rain_group",
            columns="dataset",
            values="count",
        )
        .reindex(RAIN_GROUPS)
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("RAINFALL DISTRIBUTION (%)")
    print("=" * 90)

    print(
        distribution_pivot.to_string(
            float_format=lambda x: f"{x:.4f}%"
        )
    )

    print("\n" + "=" * 90)
    print("RAINFALL COUNTS")
    print("=" * 90)

    print(count_pivot.to_string())

    print("\n" + "=" * 90)
    print("RAINFALL STATISTICS")
    print("=" * 90)

    print(
        statistics_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # --------------------------------------------------------
    # Save CSV outputs
    # --------------------------------------------------------

    distribution_df.to_csv(
        OUTPUT_DIR / "rainfall_distribution_long.csv",
        index=False,
    )

    distribution_pivot.to_csv(
        OUTPUT_DIR / "rainfall_distribution_percentage.csv"
    )

    count_pivot.to_csv(
        OUTPUT_DIR / "rainfall_distribution_counts.csv"
    )

    statistics_df.to_csv(
        OUTPUT_DIR / "rainfall_statistics.csv",
        index=False,
    )

    print("\n" + "=" * 90)
    print("ANALYSIS COMPLETED")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print("=" * 90)


if __name__ == "__main__":
    main()
