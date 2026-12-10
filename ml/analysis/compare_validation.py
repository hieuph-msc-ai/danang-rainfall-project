
"""Compare validation predictions across four rainfall models."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ml.config import OUTPUT_DIR
from ml.deep_learning.config import DL_OUTPUT_DIR


KEY_COLUMNS = ["location_id", "target_datetime"]

PREDICTION_FILES = {
    "random_forest": (
        OUTPUT_DIR / "random_forest_validation_predictions.csv"
    ),
    "xgboost": (
        OUTPUT_DIR / "xgboost_validation_predictions.csv"
    ),
    "lstm": (
        DL_OUTPUT_DIR / "lstm_validation_predictions.csv"
    ),
    "gru": (
        DL_OUTPUT_DIR / "gru_validation_predictions.csv"
    ),
}


def load_predictions(model_name: str, path) -> pd.DataFrame:
    """Load and normalize a model's validation predictions."""

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    required = [
        *KEY_COLUMNS,
        "actual_rain",
        "predicted_rain",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{model_name}: missing columns {sorted(missing)}"
        )

    df = df[required].copy()

    # Normalize keys to make comparisons consistent.
    df["location_id"] = df["location_id"].astype(str)
    df["target_datetime"] = pd.to_datetime(
        df["target_datetime"],
        utc=True,
    )

    if df.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            f"{model_name}: duplicated evaluation keys found."
        )

    df = df.rename(
        columns={
            "actual_rain": f"actual_{model_name}",
            "predicted_rain": f"predicted_{model_name}",
        }
    )

    return df


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Calculate metrics using clipped predictions."""

    y_pred = np.clip(y_pred, 0, None)

    wet_mask = y_true > 0

    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
        "wet_mae": (
            mean_absolute_error(y_true[wet_mask], y_pred[wet_mask])
            if wet_mask.any()
            else np.nan
        ),
        "wet_rmse": (
            np.sqrt(
                mean_squared_error(
                    y_true[wet_mask],
                    y_pred[wet_mask],
                )
            )
            if wet_mask.any()
            else np.nan
        ),
    }


def main() -> None:
    print("Loading validation predictions...")

    merged = None

    for model_name, path in PREDICTION_FILES.items():
        df = load_predictions(model_name, path)

        print(f"{model_name}: {len(df):,} samples")

        if merged is None:
            merged = df
            continue

        merged = merged.merge(
            df,
            on=KEY_COLUMNS,
            how="outer",
            validate="one_to_one",
            indicator=True,
        )

        unmatched = merged["_merge"] != "both"

        if unmatched.any():
            print(
                f"\nERROR: {model_name} does not have the same "
                "evaluation samples."
            )
            print(merged.loc[unmatched, KEY_COLUMNS + ["_merge"]].head(10))
            raise ValueError(
                f"{model_name}: validation sample keys do not match."
            )

        merged = merged.drop(columns="_merge")

    print("\nAll four models have identical evaluation keys.")

    # Verify that actual rainfall values are identical.
    actual_columns = [
        f"actual_{name}" for name in PREDICTION_FILES
    ]

    reference = merged[actual_columns[0]].to_numpy()

    for column in actual_columns[1:]:
        values = merged[column].to_numpy()

        if not np.allclose(
            reference,
            values,
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError(
                f"Actual rainfall mismatch: {column}"
            )

    print("Actual rainfall values are identical.")

    # Recalculate all metrics on exactly the same samples.
    y_true = reference

    results = []

    for model_name in PREDICTION_FILES:
        y_pred = merged[
            f"predicted_{model_name}"
        ].to_numpy()

        metrics = calculate_metrics(y_true, y_pred)

        results.append({
            "model": model_name,
            **metrics,
        })

    results_df = pd.DataFrame(results)

    print("\n========== FAIR VALIDATION COMPARISON ==========")
    print(f"Common samples: {len(merged):,}")
    print(f"Locations: {merged['location_id'].nunique()}")
    print(
        "Target range:",
        merged["target_datetime"].min(),
        "->",
        merged["target_datetime"].max(),
    )

    print("\n", results_df.to_string(index=False))

    output_path = (
        DL_OUTPUT_DIR / "validation_model_comparison.csv"
    )

    results_df.to_csv(output_path, index=False)

    print(f"\nComparison saved: {output_path}")


if __name__ == "__main__":
    main()
