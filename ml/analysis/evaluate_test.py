"""Evaluate all trained rainfall models on the held-out test dataset."""

import joblib
import numpy as np
import pandas as pd
import xgboost
import torch
from ml.deep_learning.trainer import create_model

from ml.config import (
    BATCH_SIZE,
    DATASET_OUTPUT_DIR,
    DEEP_LEARNING_MODEL_OUTPUT_DIR,
    DEEP_LEARNING_SCALER_OUTPUT_DIR,
    DL_FEATURE_COLUMNS,
    EVALUATION_KEY_COLUMNS,
    FEATURE_COLUMNS,
    LOOKBACK,
    TEST_EVALUATION_OUTPUT_DIR,
    TEST_TREE_MODEL_PATHS,
    TARGET_COLUMN,
    TIME_COLUMN,
)
from ml.analysis.compare_validation import calculate_metrics
from ml.deep_learning.dataset import create_sequences


def load_test_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load frozen validation and test datasets."""

    validation_df = pd.read_csv(
        DATASET_OUTPUT_DIR / "validation.csv"
    )

    test_df = pd.read_csv(
        DATASET_OUTPUT_DIR / "test.csv"
    )

    for df in (validation_df, test_df):
        df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN])

    required_columns = [
        TIME_COLUMN,
        "location_id",
        "location_name",
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    for name, df in [
        ("validation", validation_df),
        ("test", test_df),
    ]:
        missing = set(required_columns) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}.csv is missing columns: {sorted(missing)}"
            )

        if df[required_columns].isnull().any().any():
            raise ValueError(f"{name}.csv contains missing values.")

    validation_df = validation_df[required_columns].copy()
    test_df = test_df[required_columns].copy()

    test_df = test_df.sort_values(EVALUATION_KEY_COLUMNS).reset_index(drop=True)

    print(f"Validation records: {len(validation_df):,}")
    print(f"Test records: {len(test_df):,}")

    return validation_df, test_df


def load_dl_test_sequences(
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """Create DL test sequences using the saved training scaler."""

    scaler_path = (
        DEEP_LEARNING_SCALER_OUTPUT_DIR / "standard_scaler.joblib"
    )

    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")

    scaler = joblib.load(scaler_path)

    required_columns = [
        TIME_COLUMN,
        "location_id",
        "location_name",
        *DL_FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    # Keep the 24-hour history immediately before the test period.
    combined_df = pd.concat(
        [validation_df[required_columns], test_df[required_columns]],
        ignore_index=True,
    )

    combined_df = combined_df.sort_values(
        EVALUATION_KEY_COLUMNS
    ).reset_index(drop=True)

    if combined_df.duplicated(EVALUATION_KEY_COLUMNS).any():
        raise ValueError("Duplicate location/time records detected.")

    datasets = create_sequences(combined_df, scaler)

    test_data = datasets["test"]

    if len(test_data["y"]) == 0:
        raise ValueError("No test sequences were generated.")

    print(f"DL test sequences: {len(test_data['y']):,}")
    print(f"Sequence shape: {test_data['X'].shape}")
    print(f"Lookback: {LOOKBACK} hours")

    return test_data


def predict_deep_learning(
    model_name: str,
    X: np.ndarray,
) -> np.ndarray:
    """Load a saved checkpoint and predict without training."""

    # from ml.deep_learning.trainer import create_model

    checkpoint_path = (
        DEEP_LEARNING_MODEL_OUTPUT_DIR / f"{model_name}_best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = create_model(model_name).to(device)

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    predictions = []

    with torch.inference_mode():
        for start in range(0, len(X), BATCH_SIZE):
            end = start + BATCH_SIZE

            X_batch = torch.from_numpy(X[start:end]).to(device)

            outputs = model(X_batch)

            predictions.append(outputs.cpu().numpy())

    return np.concatenate(predictions)


def create_prediction_frame(
    metadata: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Build a consistent prediction dataframe."""

    result = metadata[
        ["location_id", "location_name", TIME_COLUMN]
    ].copy()

    result["actual_rain"] = y_true
    result["predicted_rain"] = np.clip(y_pred, 0, None)

    return result.sort_values(EVALUATION_KEY_COLUMNS).reset_index(drop=True)


def validate_predictions(
    reference_df: pd.DataFrame,
    prediction_df: pd.DataFrame,
    model_name: str,
) -> None:
    """Ensure every model uses identical test samples and targets."""

    if prediction_df.duplicated(EVALUATION_KEY_COLUMNS).any():
        raise ValueError(
            f"{model_name} contains duplicate evaluation keys."
        )

    reference = reference_df[
        [*EVALUATION_KEY_COLUMNS, "actual_rain"]
    ].rename(columns={"actual_rain": "reference_actual_rain"})

    predicted = prediction_df[
        [*EVALUATION_KEY_COLUMNS, "actual_rain"]
    ].rename(columns={"actual_rain": "prediction_actual_rain"})

    comparison = reference.merge(
        predicted,
        on=EVALUATION_KEY_COLUMNS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    if not (comparison["_merge"] == "both").all():
        raise ValueError(
            f"{model_name} does not use the same test samples."
        )

    if not np.allclose(
        comparison["reference_actual_rain"].to_numpy(),
        comparison["prediction_actual_rain"].to_numpy(),
        equal_nan=False,
    ):
        raise ValueError(
            f"{model_name} has different actual rainfall values."
        )


def evaluate_tree_models(
    test_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Evaluate saved Random Forest and XGBoost models."""

    results = {}

    X_test = test_df[FEATURE_COLUMNS]

    for model_name, model_path in TEST_TREE_MODEL_PATHS.items():
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        model = joblib.load(model_path)

        predictions = model.predict(X_test)
        
        prediction_df = create_prediction_frame(
            test_df,
            test_df[TARGET_COLUMN].to_numpy(),
            predictions,
        )

        results[model_name] = prediction_df

        print(f"{model_name}: prediction completed.")

    return results


def evaluate_dl_models(
    test_data: dict,
) -> dict[str, pd.DataFrame]:
    """Evaluate saved LSTM and GRU checkpoints."""

    results = {}

    X_test = test_data["X"]
    y_test = test_data["y"]
    metadata = test_data["metadata"]

    for model_name in ("lstm", "gru"):
        predictions = predict_deep_learning(
            model_name,
            X_test,
        )

        prediction_df = create_prediction_frame(
            metadata,
            y_test,
            predictions,
        )

        results[model_name] = prediction_df

        print(f"{model_name}: prediction completed.")

    return results


def save_results(
    predictions: dict[str, pd.DataFrame],
) -> None:
    """Calculate metrics and save all test predictions."""

    metrics_results = []
    combined_predictions = None

    reference_df = predictions["random_forest"]

    for model_name, prediction_df in predictions.items():
        validate_predictions(
            reference_df,
            prediction_df,
            model_name,
        )

        metrics = calculate_metrics(
            prediction_df["actual_rain"].to_numpy(),
            prediction_df["predicted_rain"].to_numpy(),
        )

        metrics_results.append({
            "model": model_name,
            **metrics,
        })

        model_predictions = prediction_df[
            [*EVALUATION_KEY_COLUMNS, "predicted_rain"]
        ].rename(
            columns={"predicted_rain": f"{model_name}_prediction"}
        )

        if combined_predictions is None:
            combined_predictions = reference_df[
                [*EVALUATION_KEY_COLUMNS, "location_name", "actual_rain"]
            ].copy()

        combined_predictions = combined_predictions.merge(
            model_predictions,
            on=EVALUATION_KEY_COLUMNS,
            how="inner",
            validate="one_to_one",
        )

    metrics_df = pd.DataFrame(metrics_results)

    metrics_df = metrics_df.sort_values(
        "rmse"
    ).reset_index(drop=True)

    metrics_path = TEST_EVALUATION_OUTPUT_DIR / "test_model_comparison.csv"
    predictions_path = TEST_EVALUATION_OUTPUT_DIR / "test_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    combined_predictions.to_csv(predictions_path, index=False)

    print("\n========== TEST RESULTS ==========")
    print(metrics_df.to_string(index=False))

    print(f"\nMetrics saved: {metrics_path}")
    print(f"Predictions saved: {predictions_path}")


def main() -> None:
    """Run final test evaluation for all five models."""

    print("Loading frozen datasets...")
    validation_df, test_df = load_test_data()

    print("\nEvaluating Random Forest and XGBoost...")
    predictions = evaluate_tree_models(test_df)

    print("\nPreparing LSTM and GRU test sequences...")
    test_data = load_dl_test_sequences(
        validation_df,
        test_df,
    )

    print("\nEvaluating LSTM and GRU...")
    predictions.update(evaluate_dl_models(test_data))

    print("\nValidating common test samples...")
    save_results(predictions)

    print("\nTest evaluation completed successfully.")


if __name__ == "__main__":
    main()
