"""Shared utilities for machine learning experiments."""

import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
)


def load_datasets():
    """Load and sort train, validation, and test datasets."""
    train_df = pd.read_csv(DATASET_OUTPUT_DIR / "train.csv")
    validation_df = pd.read_csv(DATASET_OUTPUT_DIR / "validation.csv")
    test_df = pd.read_csv(DATASET_OUTPUT_DIR / "test.csv")

    for df in (train_df, validation_df, test_df):
        df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN], utc=True)

    train_df = train_df.sort_values(TIME_COLUMN).reset_index(drop=True)
    validation_df = (
        validation_df.sort_values(TIME_COLUMN).reset_index(drop=True)
    )
    test_df = test_df.sort_values(TIME_COLUMN).reset_index(drop=True)

    return train_df, validation_df, test_df

def inspect_dataset(name: str, df: pd.DataFrame) -> None:
    """Print dataset size, time range, and rainfall distribution."""
    print(f"\n========== {name.upper()} DATASET ==========")

    print(f"Records: {len(df):,}")
    print(f"Start: {df[TIME_COLUMN].min()}")
    print(f"End:   {df[TIME_COLUMN].max()}")

    rainfall = df[TARGET_COLUMN]

    print("\nRainfall statistics:")
    print(rainfall.describe().to_string())

    categories = pd.cut(
        rainfall,
        bins=[-float("inf"), 0.1, 2.5, 7.5, 20.0, float("inf")],
        right=False,
        labels=[
            "<0.1 mm",
            "0.1–2.5 mm",
            "2.5–7.5 mm",
            "7.5–20 mm",
            ">=20 mm",
        ],
    )

    distribution = categories.value_counts(sort=False)

    distribution_df = pd.DataFrame(
        {
            "count": distribution,
            "percentage": distribution / len(df) * 100,
        }
    )

    print("\nRainfall distribution:")
    print(distribution_df.to_string())

def prepare_features(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
):
    """Separate features and target for training and validation."""
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_validation = validation_df[FEATURE_COLUMNS]
    y_validation = validation_df[TARGET_COLUMN]

    return X_train, y_train, X_validation, y_validation

def validate_dataset_split(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Validate chronological separation between dataset splits."""
    train_end = train_df[TIME_COLUMN].max()
    validation_start = validation_df[TIME_COLUMN].min()
    validation_end = validation_df[TIME_COLUMN].max()
    test_start = test_df[TIME_COLUMN].min()

    print("\n========== DATASET SPLIT VALIDATION ==========")

    if train_end >= validation_start:
        raise ValueError(
            "Data leakage detected: Train overlaps Validation."
        )

    if validation_end >= test_start:
        raise ValueError(
            "Data leakage detected: Validation overlaps Test."
        )

    print("Train -> Validation: OK")
    print("Validation -> Test: OK")


def evaluate_model(
    model_name: str,
    y_true: pd.Series,
    y_pred,
) -> dict:
    """Calculate regression metrics, including metrics for rainy periods."""
    """Evaluate regression predictions using consistent array inputs."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true={len(y_true)}, "
            f"y_pred={len(y_pred)}"
        )

    if not np.all(np.isfinite(y_true)):
        raise ValueError("y_true contains NaN or infinite values.")

    if not np.all(np.isfinite(y_pred)):
        raise ValueError("y_pred contains NaN or infinite values.")

    y_pred = np.clip(y_pred, 0, None)
    wet_mask = y_true > 0

    results = {
        "model": model_name,
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
        "r2": r2_score(y_true, y_pred),
        "wet_mae": (
            mean_absolute_error(y_true[wet_mask], y_pred[wet_mask])
            if wet_mask.any()
            else float("nan")
        ),
        "wet_rmse": (
            mean_squared_error(
                y_true[wet_mask],
                y_pred[wet_mask],
            )
            ** 0.5
            if wet_mask.any()
            else float("nan")
        ),
    }

    return results


def save_experiment_results(
    model,
    results: dict,
    predictions: pd.DataFrame,
    experiment_name: str,
    output_dir,
    feature_importance: pd.DataFrame | None = None,
) -> None:
    """Save model, metrics, predictions, and optional feature importance."""
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([results]).to_csv(
        output_dir / f"{experiment_name}_results.csv",
        index=False,
    )

    predictions.to_csv(
        output_dir / f"{experiment_name}_validation_predictions.csv",
        index=False,
    )

    joblib.dump(
        model,
        output_dir / f"{experiment_name}.joblib",
    )

    if feature_importance is not None:
        feature_importance.to_csv(
            output_dir / f"{experiment_name}_feature_importance.csv",
            index=False,
        )


def create_predictions(validation_df, y_true, y_pred):
    """Create a DataFrame containing actual and predicted rainfall."""

    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true={len(y_true)}, "
            f"y_pred={len(y_pred)}"
        )

    predictions = np.clip(y_pred, 0, None)

    prediction_df = validation_df.copy()

    prediction_df["actual_rain"] = y_true
    prediction_df["predicted_rain"] = predictions

    return prediction_df

def get_feature_importance(model) -> pd.DataFrame | None:
    """Extract and sort feature importance when supported by the model."""
    if not hasattr(model, "feature_importances_"):
        return None

    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": model.feature_importances_,
        }
    )

    return importance.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)


def print_results(results: dict) -> None:
    """Print regression evaluation metrics."""
    print("\n========== MODEL RESULTS ==========")

    for metric, value in results.items():
        if metric == "model":
            print(f"Model: {value}")
        else:
            print(f"{metric}: {value:.4f}")


def main():
    """Inspect all datasets before machine learning experiments."""
    print("Loading all datasets...")

    train_df, validation_df, test_df = load_datasets()

    inspect_dataset("Train", train_df)
    inspect_dataset("Validation", validation_df)
    inspect_dataset("Test", test_df)

    validate_dataset_split(
        train_df,
        validation_df,
        test_df,
    )

    print("\nDataset inspection completed successfully.")


if __name__ == "__main__":
    main()