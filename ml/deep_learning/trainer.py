"""Shared training pipeline for LSTM and GRU rainfall models."""

import argparse
import copy
import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.config import (
    BATCH_SIZE,
    DL_FEATURE_COLUMNS,
    DEEP_LEARNING_MODEL_OUTPUT_DIR,
    DEEP_LEARNING_OUTPUT_DIR,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    HIDDEN_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    NUM_LAYERS,
    RANDOM_SEED,
)
from ml.deep_learning.dataset import (
    create_sequences,
    fit_scaler,
    load_dl_data,
)
from ml.deep_learning.models.gru import GRURegressor
from ml.deep_learning.models.lstm import LSTMRegressor


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Select the best available training device."""

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Training device: {device}")
    return device


def create_model(model_name: str) -> nn.Module:
    """Create the requested deep learning model."""

    input_size = len(DL_FEATURE_COLUMNS)

    if model_name == "lstm":
        return LSTMRegressor(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
        )

    if model_name == "gru":
        return GRURegressor(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
        )

    raise ValueError(f"Unsupported model: {model_name}")


def create_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Convert NumPy arrays into a PyTorch DataLoader."""

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
    )


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate a model and return loss, predictions, and targets."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    predictions = []
    targets = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            batch_size = y_batch.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions.append(outputs.cpu().numpy())
            targets.append(y_batch.cpu().numpy())

    avg_loss = total_loss / total_samples

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    return avg_loss, predictions, targets


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate rainfall regression metrics."""

    # Rainfall cannot be negative.
    y_pred = np.clip(y_pred, 0, None)

    metrics = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }

    # Evaluate only samples with actual rainfall.
    wet_mask = y_true > 0

    if wet_mask.any():
        metrics["wet_mae"] = mean_absolute_error(
            y_true[wet_mask],
            y_pred[wet_mask],
        )
        metrics["wet_rmse"] = np.sqrt(
            mean_squared_error(
                y_true[wet_mask],
                y_pred[wet_mask],
            )
        )
    else:
        metrics["wet_mae"] = float("nan")
        metrics["wet_rmse"] = float("nan")

    return metrics


def train_model(model_name: str) -> None:
    """Train one model using the shared training pipeline."""

    set_seed()

    device = get_device()

    print("\nLoading engineered data...")
    df = load_dl_data()

    print(f"Records: {len(df):,}")
    print(f"Locations: {df['location_id'].nunique()}")

    print("\nFitting scaler...")
    scaler = fit_scaler(df)

    print("\nCreating sequences...")
    datasets = create_sequences(df, scaler)

    train_data = datasets["train"]
    validation_data = datasets["validation"]

    print("\nPreparing DataLoaders...")

    train_loader = create_dataloader(
        train_data["X"],
        train_data["y"],
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    validation_loader = create_dataloader(
        validation_data["X"],
        validation_data["y"],
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Train samples: {len(train_data['y']):,}")
    print(f"Validation samples: {len(validation_data['y']):,}")

    model = create_model(model_name).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_val_mae = float("inf")
    best_state = None
    epochs_without_improvement = 0

    checkpoint_path = DEEP_LEARNING_MODEL_OUTPUT_DIR / f"{model_name}_best.pth"

    print(f"\n========== TRAINING {model_name.upper()} ==========")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        total_train_loss = 0.0
        total_train_samples = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            loss.backward()
            optimizer.step()

            batch_size = y_batch.size(0)
            total_train_loss += loss.item() * batch_size
            total_train_samples += batch_size

        train_loss = total_train_loss / total_train_samples

        val_loss, val_predictions, val_targets = evaluate(
            model,
            validation_loader,
            device,
            criterion,
        )

        val_metrics = calculate_metrics(
            val_targets,
            val_predictions,
        )

        val_mae = val_metrics["mae"]
        scheduler.step(val_mae)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch:03d}/{MAX_EPOCHS}] "
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_loss:.5f} | "
            f"Val MAE: {val_mae:.5f} | "
            f"LR: {current_lr:.6f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0

            torch.save(best_state, checkpoint_path)
            print("  -> Best model checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)

    print("\nEvaluating best model on Validation...")
    _, predictions, targets = evaluate(
        model,
        validation_loader,
        device,
        criterion,
    )

    metrics = calculate_metrics(targets, predictions)

    print("\n========== VALIDATION RESULTS ==========")
    print(f"Model: {model_name}")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    # Save validation metrics.
    metrics_path = DEEP_LEARNING_OUTPUT_DIR / f"{model_name}_validation_metrics.csv"

    pd.DataFrame([metrics]).to_csv(
        metrics_path,
        index=False,
    )

    # Save predictions with their corresponding metadata.
    metadata = validation_data["metadata"].copy()
    metadata["actual_rain"] = targets
    metadata["predicted_rain"] = np.clip(predictions, 0, None)

    predictions_path = (
        DEEP_LEARNING_OUTPUT_DIR / f"{model_name}_validation_predictions.csv"
    )

    metadata.to_csv(predictions_path, index=False)

    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"\n{model_name.upper()} training completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train LSTM or GRU rainfall prediction model."
    )

    parser.add_argument(
        "model",
        choices=["lstm", "gru"],
        help="Model to train.",
    )

    args = parser.parse_args()
    train_model(args.model)


if __name__ == "__main__":
    main()
