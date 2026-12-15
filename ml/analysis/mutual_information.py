"""Analyze feature relevance using Mutual Information."""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression

from ml.config import (
    EDA_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RANDOM_STATE,
)
from ml.training.common import load_datasets


def main():
    print("Loading training dataset...")

    train_df, _, _ = load_datasets()

    X = train_df[FEATURE_COLUMNS].copy()
    y = train_df[TARGET_COLUMN].copy()

    print(f"Training records: {len(X):,}")
    print(f"Features: {len(X.columns)}")

    print("\nCalculating Mutual Information...")

    mi_scores = mutual_info_regression(
        X,
        y,
        discrete_features=False,
        n_neighbors=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    result = pd.DataFrame(
        {
            "feature": X.columns,
            "mutual_information": mi_scores,
        }
    )

    result = result.sort_values(
        "mutual_information",
        ascending=False,
    ).reset_index(drop=True)

    result.to_csv(
        EDA_OUTPUT_DIR / "mutual_information.csv",
        index=False,
    )

    print("\n========== MUTUAL INFORMATION ==========")
    print(result.to_string(index=False))

    # Visualize feature relevance.
    plot_df = result.sort_values(
        "mutual_information",
        ascending=True,
    )

    plt.figure(figsize=(10, 9))

    plt.barh(
        plot_df["feature"],
        plot_df["mutual_information"],
    )

    plt.xlabel("Mutual Information Score")
    plt.ylabel("Feature")
    plt.title("Mutual Information - Feature Relevance")
    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT_DIR / "mutual_information.png",
        dpi=300,
    )

    plt.close()

    print("\nSaved:")
    print(EDA_OUTPUT_DIR / "mutual_information.csv")
    print(EDA_OUTPUT_DIR / "mutual_information.png")

    print("\nMutual Information analysis completed.")


if __name__ == "__main__":
    main()
