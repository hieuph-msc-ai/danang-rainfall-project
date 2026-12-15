"""Tune Random Forest hyperparameters using chronological cross-validation."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from ml.config import (
    RANDOM_FOREST_OUTPUT_DIR,
    TIME_COLUMN,
    RANDOM_STATE,
    N_SPLITS,
    N_ITER,
    RANDOM_FOREST_PARAM_DISTRIBUTIONS,
)
from ml.training.common import (
    create_predictions,
    evaluate_model,
    get_feature_importance,
    load_all_datasets,
    prepare_features,
    print_results,
    save_experiment_results,
)


MODEL_NAME = "random_forest_tuned"


def create_time_series_splits(
    train_df: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create chronological folds using unique timestamps."""
    # Convert timestamps to int64 nanoseconds. `np.isin` on timezone-aware
    # pandas object arrays becomes quadratic with many unique hourly values.
    time_values = pd.to_datetime(train_df[TIME_COLUMN], utc=True).astype("int64").to_numpy()
    if not np.all(time_values[:-1] <= time_values[1:]):
        raise ValueError("Training rows must be sorted by timestamp before CV.")
    unique_times = np.unique(time_values)

    splitter = TimeSeriesSplit(n_splits=N_SPLITS)
    cv_splits = []

    for fold, (train_time_idx, validation_time_idx) in enumerate(
        splitter.split(unique_times),
        start=1,
    ):
        fold_train_times = unique_times[train_time_idx]
        fold_validation_times = unique_times[validation_time_idx]

        # Rows are sorted by timestamp and each fold spans a contiguous time
        # range, so binary-search boundaries avoid repeated full-array scans.
        train_end = np.searchsorted(time_values, fold_train_times[-1], side="right")
        validation_start = np.searchsorted(
            time_values, fold_validation_times[0], side="left"
        )
        validation_end = np.searchsorted(
            time_values, fold_validation_times[-1], side="right"
        )
        fold_train_idx = np.arange(train_end)
        fold_validation_idx = np.arange(validation_start, validation_end)

        cv_splits.append((fold_train_idx, fold_validation_idx))

        print(
            f"Fold {fold}: "
            f"Train {len(fold_train_idx):,} records | "
            f"Validation {len(fold_validation_idx):,} records"
        )
        print(
            f"  Train period: "
            f"{train_df.iloc[fold_train_idx][TIME_COLUMN].min()} -> "
            f"{train_df.iloc[fold_train_idx][TIME_COLUMN].max()}"
        )
        print(
            f"  Validation period: "
            f"{train_df.iloc[fold_validation_idx][TIME_COLUMN].min()} -> "
            f"{train_df.iloc[fold_validation_idx][TIME_COLUMN].max()}"
        )

    return cv_splits


def main():
    print("Loading datasets...")

    train_df, validation_df, _ = load_all_datasets()

    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(validation_df):,}")

    X_train, y_train, X_validation, y_validation = prepare_features(
        train_df,
        validation_df,
    )

    print("\nCreating chronological cross-validation folds...")
    cv_splits = create_time_series_splits(train_df)

    base_model = RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=RANDOM_FOREST_PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring="neg_mean_absolute_error",
        cv=cv_splits,
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
        return_train_score=True,
    )

    print("\nStarting hyperparameter search...")
    search.fit(X_train, y_train)

    print("\n========== BEST PARAMETERS ==========")
    print(search.best_params_)
    print(f"Best CV MAE: {-search.best_score_:.4f}")

    best_model = search.best_estimator_

    print("\nEvaluating best model on Validation...")

    predictions = best_model.predict(X_validation)

    results = evaluate_model(
        MODEL_NAME,
        y_validation,
        predictions,
    )

    print_results(results)

    prediction_df = create_predictions(
        validation_df,
        y_validation,
        predictions,
    )

    importance_df = get_feature_importance(best_model)

    save_experiment_results(
        model=best_model,
        results=results,
        predictions=prediction_df,
        experiment_name=MODEL_NAME,
        output_dir=RANDOM_FOREST_OUTPUT_DIR,
        feature_importance=importance_df,
    )

    search_results = pd.DataFrame(search.cv_results_)
    search_results.to_csv(
        RANDOM_FOREST_OUTPUT_DIR / "random_forest_search_results.csv",
        index=False,
    )

    print("\nSaved search results:")
    print(RANDOM_FOREST_OUTPUT_DIR / "random_forest_search_results.csv")

    print("\nRandom Forest tuning completed successfully.")


if __name__ == "__main__":
    main()
