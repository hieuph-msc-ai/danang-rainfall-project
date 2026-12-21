"""
Analyze saved Stage 2 Huber/Gamma predictions on 2024 only.
No training, tuning, threshold recalibration, or test.csv access.

Run from project root:
    python -m ml.analysis.analyze_stage2_errors_2024
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, median_absolute_error,
    r2_score, precision_score, recall_score, f1_score,
)

from ml.config import TARGET_COLUMN, TIME_COLUMN, RAINFALL_OUTPUT_DIR
from ml.training import selected_models as sm


WET_THRESHOLD = 0.1
STAGE2_DIR = Path(RAINFALL_OUTPUT_DIR) / "stage2_rainfall_regression"
OUTPUT_DIR = Path(RAINFALL_OUTPUT_DIR) / "stage2_error_analysis_2024"

MODEL_FILES = {
    "LGBM_HUBER": "lgbm_huber_predictions_2024.csv",
    "LGBM_GAMMA": "lgbm_gamma_predictions_2024.csv",
}

BINS = [0.1, 2.5, 7.5, 20.0, np.inf]
BIN_LABELS = [
    "Light [0.1, 2.5)",
    "Moderate [2.5, 7.5)",
    "Heavy [7.5, 20)",
    "Very heavy >=20",
]

GRID_NAMES = {
    "1": "Hai Chau / Son Tra",
    "3": "Cam Le / Ngu Hanh Son",
    "4": "Lien Chieu",
    "6": "Hoa Vang",
    "7": "Hoa Vang West",
    "8": "Hoa Vang South",
}


def regression_metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    e = p - y
    return {
        "n": len(y),
        "mae_mm_h": mean_absolute_error(y, p),
        "rmse_mm_h": np.sqrt(mean_squared_error(y, p)),
        "r2": r2_score(y, p) if len(y) >= 2 else np.nan,
        "median_ae_mm_h": median_absolute_error(y, p),
        "bias_mm_h": np.mean(e),
        "underprediction_rate": np.mean(e < 0),
        "overprediction_rate": np.mean(e > 0),
        "mean_actual_mm_h": np.mean(y),
        "mean_predicted_mm_h": np.mean(p),
    }


def event_metrics(y, p, threshold):
    actual = np.asarray(y) >= threshold
    predicted = np.asarray(p) >= threshold
    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    return {
        "threshold_mm_h": threshold,
        "actual_event_n": int(actual.sum()),
        "predicted_event_n": int(predicted.sum()),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "csi": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
    }


def recover_2024_metadata():
    # load_datasets reads train.csv + validation.csv only; never test.csv.
    _, validation = sm.load_datasets()
    engineered = sm.add_features(validation, "stage2_error_analysis_2024")
    evaluation = engineered.loc[
        engineered[TIME_COLUMN].dt.year == 2024
    ].copy().reset_index(drop=True)

    if evaluation.empty:
        raise ValueError("No 2024 evaluation rows found.")

    if "grid_id" in evaluation.columns:
        grid_id = evaluation["grid_id"].astype(str)
    elif "location_id" in evaluation.columns:
        grid_id = evaluation["location_id"].astype(str)
    elif {"grid_latitude", "grid_longitude"}.issubset(evaluation.columns):
        grid_id = (
            evaluation["grid_latitude"].round(5).astype(str)
            + "_" + evaluation["grid_longitude"].round(5).astype(str)
        )
    else:
        raise ValueError(
            "Cannot recover grid identity: missing grid_id/location_id/coordinates."
        )

    metadata = pd.DataFrame({
        TIME_COLUMN: evaluation[TIME_COLUMN],
        "grid_id": grid_id,
        "actual_from_validation": pd.to_numeric(
            evaluation[TARGET_COLUMN], errors="raise"
        ),
    })

    if "grid_latitude" in evaluation.columns:
        metadata["grid_latitude"] = evaluation["grid_latitude"].to_numpy()
    if "grid_longitude" in evaluation.columns:
        metadata["grid_longitude"] = evaluation["grid_longitude"].to_numpy()

    metadata["grid_name"] = metadata["grid_id"].map(GRID_NAMES).fillna(
        metadata["grid_id"]
    )
    return metadata.reset_index(drop=True)


def load_predictions(model_name, filename, metadata):
    path = STAGE2_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the Stage 2 script first to create saved 2024 predictions."
        )

    pred = pd.read_csv(path)
    if not {TIME_COLUMN, "actual_rain"}.issubset(pred.columns):
        raise ValueError(f"{filename} must contain {TIME_COLUMN} and actual_rain.")

    amount_col = f"{model_name}_amount_prediction"
    if amount_col not in pred.columns:
        candidates = [c for c in pred.columns if c.endswith("_amount_prediction")]
        if len(candidates) != 1:
            raise ValueError(
                f"Cannot identify prediction column in {filename}: {candidates}"
            )
        amount_col = candidates[0]

    if len(pred) != len(metadata):
        raise ValueError(
            f"{model_name}: prediction rows ({len(pred)}) != metadata rows "
            f"({len(metadata)}); refusing unsafe grid alignment."
        )

    pred_time = pd.to_datetime(
        pred[TIME_COLUMN], errors="raise", utc=True
    )

    meta_time = pd.to_datetime(
        metadata[TIME_COLUMN], errors="raise", utc=True
    )

    print(f"\n[{model_name}] TIMESTAMP DIAGNOSTICS")
    print("-" * 70)

    print("Prediction rows:", len(pred_time))
    print("Metadata rows  :", len(meta_time))

    print("Prediction timezone:", pred_time.dt.tz)
    print("Metadata timezone  :", meta_time.dt.tz)

    print("Same order:", pred_time.reset_index(drop=True).equals(
        meta_time.reset_index(drop=True)
    ))

    print("Same timestamp distribution:", 
        pred_time.value_counts().sort_index().equals(
            meta_time.value_counts().sort_index()
        ))

    mismatch = pred_time.reset_index(drop=True) != meta_time.reset_index(drop=True)

    print("Mismatched positions:", int(mismatch.sum()))

    if mismatch.any():
        positions = np.flatnonzero(mismatch.to_numpy())[:10]

        print("\nFirst mismatches:")
        for i in positions:
            print(
                f"Row {i}: "
                f"prediction={pred_time.iloc[i]}, "
                f"metadata={meta_time.iloc[i]}"
            )

    actual_saved = pd.to_numeric(pred["actual_rain"], errors="raise").to_numpy(float)
    actual_rebuilt = metadata["actual_from_validation"].to_numpy(float)
    if not np.allclose(actual_saved, actual_rebuilt, rtol=0, atol=1e-8):
        raise ValueError(
            f"{model_name}: saved actual_rain does not match validation.csv."
        )

    amount = pd.to_numeric(pred[amount_col], errors="raise").to_numpy(float)
    if not np.isfinite(amount).all():
        raise ValueError(f"{model_name}: non-finite predictions found.")

    frame = metadata.copy()
    frame["model"] = model_name
    frame["actual_rain"] = actual_saved
    frame["prediction"] = np.maximum(amount, 0.0)
    frame["error"] = frame["prediction"] - frame["actual_rain"]
    frame["absolute_error"] = frame["error"].abs()

    # Stage 2 conditional evaluation: actual rainfall strictly > 0.1 mm/h.
    frame = frame.loc[frame["actual_rain"] > WET_THRESHOLD].copy()
    frame["intensity_group"] = pd.cut(
        frame["actual_rain"],
        bins=BINS,
        labels=BIN_LABELS,
        right=False,
        include_lowest=True,
    )
    return frame.reset_index(drop=True)


def grouped_metrics(frame, group_columns):
    rows = []
    for keys, group in frame.groupby(group_columns, observed=True, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        row.update(regression_metrics(group["actual_rain"], group["prediction"]))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 100)
    print("STAGE 2 ERROR ANALYSIS - EVALUATION 2024")
    print("Conditional domain: actual target_rain > 0.1 mm/h")
    print("No training | No tuning | No threshold recalibration | test.csv NOT loaded")
    print("=" * 100)

    metadata = recover_2024_metadata()
    all_frames = []

    for model_name, filename in MODEL_FILES.items():
        frame = load_predictions(model_name, filename, metadata)
        all_frames.append(frame)
        print(f"{model_name}: {len(frame):,} wet samples; row alignment verified.")

    data = pd.concat(all_frames, ignore_index=True)

    summary = grouped_metrics(data, ["model"])
    by_intensity = grouped_metrics(data, ["model", "intensity_group"])
    by_grid = grouped_metrics(data, ["model", "grid_id", "grid_name"])

    events = []
    for model_name, group in data.groupby("model", sort=False):
        for threshold in (7.5, 20.0):
            row = {"model": model_name}
            row.update(event_metrics(
                group["actual_rain"], group["prediction"], threshold
            ))
            events.append(row)
    events = pd.DataFrame(events)

    summary.to_csv(OUTPUT_DIR / "conditional_summary_2024.csv", index=False)
    by_intensity.to_csv(OUTPUT_DIR / "error_by_intensity_2024.csv", index=False)
    by_grid.to_csv(OUTPUT_DIR / "error_by_grid_2024.csv", index=False)
    events.to_csv(OUTPUT_DIR / "heavy_rain_event_metrics_2024.csv", index=False)
    data.to_csv(OUTPUT_DIR / "wet_sample_errors_2024.csv", index=False)

    plot_dir = OUTPUT_DIR / "plots"
    plot_dir.mkdir(exist_ok=True)

    # Actual vs predicted.
    fig, ax = plt.subplots(figsize=(8, 7))
    upper = max(data["actual_rain"].max(), data["prediction"].max())
    for name, group in data.groupby("model", sort=False):
        ax.scatter(group["actual_rain"], group["prediction"],
                   alpha=0.22, s=10, label=name)
    ax.plot([0, upper], [0, upper], "--", linewidth=1)
    ax.set(xlabel="Actual rainfall (mm/h)", ylabel="Predicted rainfall (mm/h)",
           title="Stage 2 actual vs predicted - wet samples, 2024")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "actual_vs_predicted_2024.png", dpi=180)
    plt.close(fig)

    # Bias by intensity.
    bias_pivot = by_intensity.pivot(
        index="intensity_group", columns="model", values="bias_mm_h"
    )
    ax = bias_pivot.plot(kind="bar", figsize=(10, 6))
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set(ylabel="Bias (prediction - actual), mm/h",
           xlabel="Actual rainfall intensity",
           title="Stage 2 bias by rainfall intensity - 2024")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(plot_dir / "bias_by_intensity_2024.png", dpi=180)
    plt.close()

    # MAE by grid.
    grid_pivot = by_grid.pivot(
        index="grid_name", columns="model", values="mae_mm_h"
    )
    ax = grid_pivot.plot(kind="bar", figsize=(11, 6))
    ax.set(ylabel="MAE (mm/h)", xlabel="Grid",
           title="Stage 2 MAE by grid - wet samples, 2024")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(plot_dir / "mae_by_grid_2024.png", dpi=180)
    plt.close()

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    for title, table in [
        ("1. CONDITIONAL SUMMARY", summary),
        ("2. ERROR BY RAINFALL INTENSITY", by_intensity),
        ("3. ERROR BY GRID", by_grid),
        ("4. HEAVY-RAIN EVENT METRICS", events),
    ]:
        print("\\n" + "=" * 100)
        print(title)
        print("=" * 100)
        print(table.to_string(index=False))

    print("\\nSaved analysis to:", OUTPUT_DIR)
    print("Plots saved to:", plot_dir)


if __name__ == "__main__":
    main()
