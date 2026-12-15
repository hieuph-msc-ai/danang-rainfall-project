"""Feature selection using correlation analysis."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from ml.config import (
    EDA_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    CORRELATION_THRESHOLD,
)
from ml.training.common import load_all_datasets


def main():
    print("Loading training dataset...")

    train_df, _, _ = load_all_datasets()

    feature_df = train_df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()

    print(f"Training records: {len(feature_df):,}")
    print(f"Features: {len(FEATURE_COLUMNS)}")

    print("\nCalculating feature correlation...")

    correlation = feature_df.corr(method="pearson")

    correlation.to_csv(EDA_OUTPUT_DIR / "feature_correlation.csv")

    # Identify highly correlated feature pairs.
    feature_corr = correlation.loc[
        FEATURE_COLUMNS,
        FEATURE_COLUMNS,
    ]

    pairs = []

    for i in range(len(FEATURE_COLUMNS)):
        for j in range(i + 1, len(FEATURE_COLUMNS)):
            feature_a = FEATURE_COLUMNS[i]
            feature_b = FEATURE_COLUMNS[j]

            corr_value = feature_corr.loc[
                feature_a,
                feature_b,
            ]

            if abs(corr_value) >= CORRELATION_THRESHOLD:
                pairs.append(
                    {
                        "feature_1": feature_a,
                        "feature_2": feature_b,
                        "correlation": corr_value,
                    }
                )

    pairs_df = pd.DataFrame(pairs)

    pairs_df.to_csv(
        EDA_OUTPUT_DIR / "high_correlation_pairs.csv",
        index=False,
    )

    print("\n========== HIGH CORRELATION PAIRS ==========")

    if pairs_df.empty:
        print("No highly correlated feature pairs.")
    else:
        print(
            pairs_df.sort_values(
                "correlation",
                key=abs,
                ascending=False,
            ).to_string(index=False)
        )

    # Correlation heatmap.
    plt.figure(figsize=(20, 16))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        annot=False,
    )

    plt.title("Feature Correlation Matrix")
    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT_DIR / "feature_correlation_heatmap.png",
        dpi=300,
    )

    plt.close()

    print("\nCorrelation analysis completed.")


if __name__ == "__main__":
    main()
