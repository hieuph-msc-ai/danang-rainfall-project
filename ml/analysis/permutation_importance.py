"""Evaluate feature importance using Permutation Importance."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from ml.config import (
    EDA_OUTPUT_DIR,
    RANDOM_FOREST_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RANDOM_STATE,
)
from ml.training.common import load_datasets


MODEL_PATH = RANDOM_FOREST_OUTPUT_DIR / "random_forest.joblib"


def main():
    print("Loading datasets and model...")

    _, validation_df, _ = load_datasets()

    X_val = validation_df[FEATURE_COLUMNS].copy()
    y_val = validation_df[TARGET_COLUMN].copy()

    model = joblib.load(MODEL_PATH)

    print(f"Validation records: {len(X_val):,}")
    print(f"Features: {len(FEATURE_COLUMNS)}")

    print("\nCalculating Permutation Importance...")

    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )

    importance_df = importance_df.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    importance_df.to_csv(
        EDA_OUTPUT_DIR / "permutation_importance.csv",
        index=False,
    )

    print("\n========== PERMUTATION IMPORTANCE ==========")
    print(importance_df.to_string(index=False))

    # Visualize feature importance.
    plot_df = importance_df.sort_values(
        "importance_mean",
        ascending=True,
    )

    plt.figure(figsize=(10, 9))

    plt.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
    )

    plt.axvline(x=0, linestyle="--", linewidth=1)
    plt.xlabel("Increase in MAE after permutation")
    plt.ylabel("Feature")
    plt.title("Permutation Importance - Random Forest")
    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT_DIR / "permutation_importance.png",
        dpi=300,
    )

    plt.close()

    print("\nSaved:")
    print(EDA_OUTPUT_DIR / "permutation_importance.csv")
    print(EDA_OUTPUT_DIR / "permutation_importance.png")

    print("\nPermutation Importance completed.")


if __name__ == "__main__":
    main()
