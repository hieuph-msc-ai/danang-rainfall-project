"""Shared utilities for machine learning experiments."""
import pandas as pd
from ml.config import DATASET_OUTPUT_DIR, TIME_COLUMN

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
