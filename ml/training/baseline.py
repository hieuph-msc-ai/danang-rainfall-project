"""Evaluate baseline models for next-hour rainfall prediction."""

import numpy as np
import pandas as pd

from ml.config import BASELINE_OUTPUT_DIR
from ml.training.common import (
    evaluate_model,
    load_datasets,
    print_results,
    prepare_features,
)


def main():
    print("Loading datasets...")

    train_df, validation_df, _ = load_datasets()

    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(validation_df):,}")

    X_train, y_train, X_validation, y_validation = prepare_features(
        train_df,
        validation_df,
    )

    # Persistence: use current-hour rainfall to predict next-hour rainfall.
    persistence_predictions = X_validation["rain"].clip(lower=0)

    # Dummy Mean: predict the mean rainfall from training data.
    mean_prediction = y_train.mean()
    mean_predictions = np.full(
        len(y_validation),
        mean_prediction,
    )

    # Dummy Median: predict the median rainfall from training data.
    median_prediction = y_train.median()
    median_predictions = np.full(
        len(y_validation),
        median_prediction,
    )

    experiments = {
        "persistence": persistence_predictions,
        "mean": mean_predictions,
        "median": median_predictions,
    }

    results = []

    print("\n========== BASELINE RESULTS ==========")

    for model_name, predictions in experiments.items():
        model_results = evaluate_model(
            model_name,
            y_validation,
            predictions,
        )

        results.append(model_results)
        print_results(model_results)

    import pandas as pd

    results_df = pd.DataFrame(results)

    output_path = BASELINE_OUTPUT_DIR / "baseline_results.csv"
    results_df.to_csv(output_path, index=False)

    print(f"\nSaved baseline results: {output_path}")
    print("\nBaseline evaluation completed successfully.")


if __name__ == "__main__":
    main()
