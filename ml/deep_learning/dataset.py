"""Build 24-hour sequences for LSTM and GRU."""

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from ml.feature_engineering import build_features

from ml.config import (
    DL_FEATURE_COLUMNS,
    DEEP_LEARNING_OUTPUT_DIR,
    DEEP_LEARNING_SCALER_OUTPUT_DIR,
    LOOKBACK,
    TARGET_COLUMN,
    TIME_COLUMN,
    TRAIN_END_TIMESTAMP,
    VALIDATION_END_TIMESTAMP,
)


def load_dl_data() -> pd.DataFrame:
    """Load engineered weather data and retain DL features."""

    df = build_features()

    required_columns = [
        TIME_COLUMN,
        "location_id",
        "location_name",
        *DL_FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df[required_columns].copy()
    df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN])

    df = df.sort_values(["location_id", TIME_COLUMN]).reset_index(drop=True)

    if df[required_columns].isnull().any().any():
        raise ValueError("DL dataset contains missing values.")

    return df


def fit_scaler(df: pd.DataFrame) -> StandardScaler:
    """Fit scaler using training-period observations only."""

    # A row's features describe the weather at target_datetime - 1 hour.
    # Include target_datetime == TRAIN_END because that row represents
    # the final observed hour before the validation period begins.
    train_observations = df[df[TIME_COLUMN] <= TRAIN_END_TIMESTAMP]

    if train_observations.empty:
        raise ValueError("No training observations available for scaler.")

    scaler = StandardScaler()
    scaler.fit(train_observations[DL_FEATURE_COLUMNS])

    scaler_path = DEEP_LEARNING_SCALER_OUTPUT_DIR / "standard_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    print(f"Scaler fitted on {len(train_observations):,} observations.")
    print(f"Scaler saved: {scaler_path}")

    return scaler


def create_sequences(
    df: pd.DataFrame,
    scaler: StandardScaler,
) -> dict[str, dict[str, np.ndarray]]:
    """Create independent 24-hour sequences for each location."""

    scaled_features = scaler.transform(df[DL_FEATURE_COLUMNS])

    df = df.copy()
    df["_row_index"] = np.arange(len(df))

    results = {
        "train": {"X": [], "y": [], "metadata": []},
        "validation": {"X": [], "y": [], "metadata": []},
        "test": {"X": [], "y": [], "metadata": []},
    }

    for location_id, group in df.groupby("location_id", sort=False):
        group = group.sort_values(TIME_COLUMN).reset_index(drop=True)

        row_indices = group["_row_index"].to_numpy()
        timestamps = group[TIME_COLUMN].reset_index(drop=True)

        for end_idx in range(LOOKBACK - 1, len(group)):
            start_idx = end_idx - LOOKBACK + 1

            window_times = timestamps.iloc[start_idx : end_idx + 1]

            # Every adjacent observation must be exactly one hour apart.
            time_differences = window_times.diff().dropna()

            if not (time_differences == pd.Timedelta(hours=1)).all():
                continue

            target_datetime = timestamps.iloc[end_idx]

            if target_datetime < TRAIN_END_TIMESTAMP:
                split_name = "train"
            elif target_datetime < VALIDATION_END_TIMESTAMP:
                split_name = "validation"
            else:
                split_name = "test"

            global_indices = row_indices[start_idx : end_idx + 1]

            sequence = scaled_features[global_indices]
            target = group[TARGET_COLUMN].iloc[end_idx]

            results[split_name]["X"].append(sequence)
            results[split_name]["y"].append(float(target))
            results[split_name]["metadata"].append(
                {
                    "location_id": location_id,
                    "location_name": group["location_name"].iloc[end_idx],
                    "input_start": (timestamps.iloc[start_idx] - pd.Timedelta(hours=1)),
                    "input_end": (timestamps.iloc[end_idx] - pd.Timedelta(hours=1)),
                    "target_datetime": target_datetime,
                }
            )

    # Convert lists to NumPy arrays.
    for split_name, split_data in results.items():
        split_data["X"] = np.asarray(split_data["X"], dtype=np.float32).reshape(
            -1, LOOKBACK, len(DL_FEATURE_COLUMNS)
        )

        split_data["y"] = np.asarray(split_data["y"], dtype=np.float32)

        split_data["metadata"] = pd.DataFrame(split_data["metadata"])

    return results


def main() -> None:
    """Prepare sequence datasets for deep learning."""

    print("Loading data...")
    df = load_dl_data()

    print(f"Total records: {len(df):,}")
    print(f"Locations: {df['location_id'].nunique()}")
    print(f"Features: {len(DL_FEATURE_COLUMNS)}")
    print(f"Lookback: {LOOKBACK} hours")

    print("\nFitting scaler...")
    scaler = fit_scaler(df)

    print("\nCreating sequences...")
    datasets = create_sequences(df, scaler)

    print("\n========== SEQUENCE DATASETS ==========")

    for split_name, split_data in datasets.items():
        X = split_data["X"]
        y = split_data["y"]
        metadata = split_data["metadata"]

        print(f"\n{split_name.upper()}")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")

        if not metadata.empty:
            print(
                "Target range:",
                metadata["target_datetime"].min(),
                "->",
                metadata["target_datetime"].max(),
            )

    # Save metadata for traceability.
    for split_name, split_data in datasets.items():
        metadata_path = DEEP_LEARNING_OUTPUT_DIR / f"{split_name}_sequence_metadata.csv"
        split_data["metadata"].to_csv(metadata_path, index=False)

    print("\nSequence preparation completed successfully.")


if __name__ == "__main__":
    main()
