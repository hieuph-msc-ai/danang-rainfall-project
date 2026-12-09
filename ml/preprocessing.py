"""Prepare features and split datasets for machine learning."""

import pandas as pd

from ml.config import (
    FEATURE_COLUMNS,
    OUTPUT_DIR,
    TARGET_COLUMN,
    TIME_COLUMN,
    TIMEZONE,
    TRAIN_END,
    VALIDATION_END,
)
from ml.feature_engineering import build_features


TRAIN_END_TIMESTAMP = pd.Timestamp(TRAIN_END, tz=TIMEZONE)
VALIDATION_END_TIMESTAMP = pd.Timestamp(
    VALIDATION_END,
    tz=TIMEZONE,
)

def split_dataset(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split data chronologically into train, validation, and test sets."""

    train_df = df[
        df[TIME_COLUMN] < TRAIN_END_TIMESTAMP
    ].copy()

    validation_df = df[
        (df[TIME_COLUMN] >= TRAIN_END_TIMESTAMP)
        & (df[TIME_COLUMN] < VALIDATION_END_TIMESTAMP)
    ].copy()

    test_df = df[
        df[TIME_COLUMN] >= VALIDATION_END_TIMESTAMP
    ].copy()

    return {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }

def validate_dataset(df: pd.DataFrame) -> None:
    """Validate required columns and missing values."""

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN, TIME_COLUMN]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not df[TIME_COLUMN].is_monotonic_increasing:
        raise ValueError("Dataset must be sorted by target_datetime.")


def save_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Save the prepared datasets to CSV files."""

    metadata_columns = ["location_id", "location_name"]

    output_columns = (
        [TIME_COLUMN]
        + metadata_columns
        + FEATURE_COLUMNS
        + [TARGET_COLUMN]
    )

    for name, split_df in splits.items():
        output_path = OUTPUT_DIR / f"{name}.csv"

        split_df[output_columns].to_csv(
            output_path,
            index=False,
        )

        print(f"{name.capitalize()}: {len(split_df):,} records")
        print(f"Saved: {output_path}")

def main() -> None:
    """Run the preprocessing pipeline."""

    print("Loading feature dataset...")
    df = build_features()

    print(f"Total records: {len(df):,}")

    df = df.sort_values(TIME_COLUMN).reset_index(drop=True)

    validate_dataset(df)

    print("\nSplitting dataset...")
    splits = split_dataset(df)

    if any(split.empty for split in splits.values()):
        raise ValueError("One or more dataset splits are empty.")

    print("\n========== DATASET SPLIT ==========")

    for name, split_df in splits.items():
        print(
            f"{name.capitalize():12}: "
            f"{split_df[TIME_COLUMN].min()} -> "
            f"{split_df[TIME_COLUMN].max()}"
        )

    print("\n========== RECORD COUNTS ==========")
    save_splits(splits)

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()
