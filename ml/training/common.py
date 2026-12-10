"""Shared utilities for machine learning experiments."""

import joblib
import pandas as pd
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


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and sort training and validation datasets."""
    train_df = pd.read_csv(DATASET_OUTPUT_DIR / "train.csv")
    validation_df = pd.read_csv(DATASET_OUTPUT_DIR / "validation.csv")

    for df in (train_df, validation_df):
        df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN], utc=True)

    train_df = train_df.sort_values(TIME_COLUMN).reset_index(drop=True)
    validation_df = validation_df.sort_values(TIME_COLUMN).reset_index(drop=True)

    return train_df, validation_df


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


def evaluate_model(
    model_name: str,
    y_true: pd.Series,
    y_pred,
) -> dict:
    """Calculate regression metrics, including metrics for rainy periods."""
    y_pred = pd.Series(y_pred, index=y_true.index).clip(lower=0)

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


def create_predictions(
    validation_df: pd.DataFrame,
    y_true: pd.Series,
    y_pred,
) -> pd.DataFrame:
    """Create a consistent validation prediction dataset."""
    return pd.DataFrame(
        {
            TIME_COLUMN: validation_df[TIME_COLUMN],
            "location_id": validation_df["location_id"],
            "location_name": validation_df["location_name"],
            "actual_rain": y_true.to_numpy(),
            "predicted_rain": pd.Series(y_pred).clip(lower=0).to_numpy(),
        }
    )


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
