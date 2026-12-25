
"""
Stage 2 - Final Error Analysis (2024)

Primary model:
    LGBM_GAMMA_WEIGHTED_LOG1P
Evaluation:
    1. Conditional Stage 2: actual_rain > 0.1
    2. Integrated Stage 1 + Stage 2: all 2024 samples
    3. Rainfall intensity analysis
    4. Heavy rainfall event metrics
    5. Prediction bias and quantile analysis

IMPORTANT:
    - Uses saved prediction CSVs only.
    - Does not train models.
    - Does not recalibrate thresholds.
    - Does not load test.csv.
    - Uses saved integrated predictions from Stage 1 + Stage 2.
    - Does not attempt spatial analysis because current prediction
      CSVs do not contain a reliable grid identifier.

Run:
    python -m ml.analysis.analyze_stage2_errors_2024
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
)

from ml.config import RAINFALL_OUTPUT_DIR


# ============================================================
# 1. CONFIGURATION
# ============================================================

WET_THRESHOLD = 0.1
HEAVY_THRESHOLD = 7.5
VERY_HEAVY_THRESHOLD = 20.0

PRIMARY_MODEL = "LGBM_GAMMA_WEIGHTED_LOG1P"

MODEL_FILES = {
    "LGBM_GAMMA_WEIGHTED_LOG1P":
        "lgbm_gamma_weighted_log1p_predictions_2024.csv",
}

STAGE2_DIR = (
    Path(RAINFALL_OUTPUT_DIR)
    / "stage2_rainfall_regression"
)

OUTPUT_DIR = (
    Path(RAINFALL_OUTPUT_DIR)
    / "stage2_error_analysis_2024"
)

PLOT_DIR = OUTPUT_DIR / "plots"

BINS = [
    0.1,
    2.5,
    7.5,
    20.0,
    np.inf,
]

BIN_LABELS = [
    "Light [0.1, 2.5)",
    "Moderate [2.5, 7.5)",
    "Heavy [7.5, 20)",
    "Very heavy >=20",
]


# ============================================================
# 2. METRICS
# ============================================================

def regression_metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) == 0:
        return {}

    error = y_pred - y_true

    return {
        "n": len(y_true),

        "mae_mm_h": mean_absolute_error(
            y_true,
            y_pred,
        ),

        "rmse_mm_h": np.sqrt(
            mean_squared_error(
                y_true,
                y_pred,
            )
        ),

        "r2": (
            r2_score(y_true, y_pred)
            if len(y_true) >= 2
            else np.nan
        ),

        "median_ae_mm_h": median_absolute_error(
            y_true,
            y_pred,
        ),

        "bias_mm_h": np.mean(error),

        "underprediction_rate": np.mean(
            error < 0
        ),

        "overprediction_rate": np.mean(
            error > 0
        ),

        "mean_actual_mm_h": np.mean(y_true),

        "mean_predicted_mm_h": np.mean(y_pred),
    }


def event_metrics(y_true, y_pred, threshold):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    actual_event = y_true >= threshold
    predicted_event = y_pred >= threshold

    tp = int(
        np.sum(actual_event & predicted_event)
    )

    fp = int(
        np.sum(~actual_event & predicted_event)
    )

    fn = int(
        np.sum(actual_event & ~predicted_event)
    )

    return {
        "threshold_mm_h": threshold,

        "actual_event_n": int(
            actual_event.sum()
        ),

        "predicted_event_n": int(
            predicted_event.sum()
        ),

        "precision": precision_score(
            actual_event,
            predicted_event,
            zero_division=0,
        ),

        "recall": recall_score(
            actual_event,
            predicted_event,
            zero_division=0,
        ),

        "f1": f1_score(
            actual_event,
            predicted_event,
            zero_division=0,
        ),

        "csi": (
            tp / (tp + fp + fn)
            if tp + fp + fn > 0
            else 0.0
        ),

        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# ============================================================
# 3. LOAD SAVED PREDICTIONS
# ============================================================

def load_model_predictions(model_name, filename):

    path = STAGE2_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found:\n{path}"
        )

    df = pd.read_csv(path)

    amount_col = (
        f"{model_name}_amount_prediction"
    )

    integrated_col = (
        f"{model_name}_integrated_prediction"
    )

    required_columns = {
        "actual_rain",
        amount_col,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )

    if integrated_col not in df.columns:
        raise ValueError(
            f"{filename} does not contain {integrated_col}.\n"
            "Integrated evaluation requires the saved Stage 1 + "
            "Stage 2 predictions. Do not reconstruct them using "
            "a newly calibrated threshold."
        )

    actual = pd.to_numeric(
        df["actual_rain"],
        errors="raise",
    ).to_numpy(dtype=float)

    amount = pd.to_numeric(
        df[amount_col],
        errors="raise",
    ).to_numpy(dtype=float)

    integrated = pd.to_numeric(
        df[integrated_col],
        errors="raise",
    ).to_numpy(dtype=float)

    if not (
        np.isfinite(actual).all()
        and np.isfinite(amount).all()
        and np.isfinite(integrated).all()
    ):
        raise ValueError(
            f"{model_name}: non-finite values found."
        )

    if len(df) == 0:
        raise ValueError(
            f"{model_name}: prediction file is empty."
        )

    if "timestamp" in df.columns:
        timestamp_col = "timestamp"
    elif "time" in df.columns:
        timestamp_col = "time"
    else:
        timestamp_col = None

    if timestamp_col is not None:

        timestamps = pd.to_datetime(
            df[timestamp_col],
            errors="raise",
            utc=True,
        )

        years = timestamps.dt.year.unique()

        if len(years) != 1 or years[0] != 2024:
            raise ValueError(
                f"{model_name}: expected only 2024 predictions, "
                f"found years {years.tolist()}."
            )

    frame = pd.DataFrame({

        "model": model_name,

        "actual_rain": actual,

        "stage2_prediction": np.maximum(
            amount,
            0.0,
        ),

        "integrated_prediction": np.maximum(
            integrated,
            0.0,
        ),

    })

    frame["stage2_error"] = (
        frame["stage2_prediction"]
        - frame["actual_rain"]
    )

    frame["integrated_error"] = (
        frame["integrated_prediction"]
        - frame["actual_rain"]
    )

    frame["absolute_stage2_error"] = (
        frame["stage2_error"].abs()
    )

    frame["absolute_integrated_error"] = (
        frame["integrated_error"].abs()
    )

    frame["actual_wet"] = (
        frame["actual_rain"] > WET_THRESHOLD
    ).astype(int)

    frame["intensity_group"] = pd.cut(
        frame["actual_rain"],
        bins=BINS,
        labels=BIN_LABELS,
        right=False,
        include_lowest=True,
    )

    print(
        f"{model_name}: {len(frame):,} rows loaded."
    )

    return frame


# ============================================================
# 4. CONDITIONAL STAGE 2 ANALYSIS
# ============================================================

def build_conditional_summary(data):

    wet = data.loc[
        data["actual_rain"] > WET_THRESHOLD
    ].copy()

    rows = []

    for model_name, group in wet.groupby(
        "model",
        sort=False,
    ):

        rows.append({
            "model": model_name,

            "role": (
                "PRIMARY"
                if model_name == PRIMARY_MODEL
                else "COMPARATOR"
            ),

            **regression_metrics(
                group["actual_rain"],
                group["stage2_prediction"],
            ),
        })

    return pd.DataFrame(rows)


def build_intensity_analysis(data):

    wet = data.loc[
        data["actual_rain"] > WET_THRESHOLD
    ].copy()

    rows = []

    for model_name, group in wet.groupby(
        "model",
        sort=False,
    ):

        for intensity, subset in group.groupby(
            "intensity_group",
            observed=True,
            sort=False,
        ):

            rows.append({
                "model": model_name,
                "intensity_group": str(intensity),

                **regression_metrics(
                    subset["actual_rain"],
                    subset["stage2_prediction"],
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# 5. INTEGRATED STAGE 1 + STAGE 2 ANALYSIS
# ============================================================

def build_integrated_summary(data):

    rows = []

    for model_name, group in data.groupby(
        "model",
        sort=False,
    ):

        rows.append({
            "model": model_name,

            "role": (
                "PRIMARY"
                if model_name == PRIMARY_MODEL
                else "COMPARATOR"
            ),

            **regression_metrics(
                group["actual_rain"],
                group["integrated_prediction"],
            ),
        })

    return pd.DataFrame(rows)


def build_integrated_by_intensity(data):

    wet = data.loc[
        data["actual_rain"] > WET_THRESHOLD
    ].copy()

    rows = []

    for model_name, group in wet.groupby(
        "model",
        sort=False,
    ):

        for intensity, subset in group.groupby(
            "intensity_group",
            observed=True,
            sort=False,
        ):

            rows.append({
                "model": model_name,
                "intensity_group": str(intensity),

                **regression_metrics(
                    subset["actual_rain"],
                    subset["integrated_prediction"],
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# 6. HEAVY RAIN EVENT ANALYSIS
# ============================================================

def build_event_analysis(data):

    rows = []

    for model_name, group in data.groupby(
        "model",
        sort=False,
    ):

        for scope, prediction_column in [
            (
                "Stage2_all_samples",
                "stage2_prediction",
            ),
            (
                "Integrated_all_samples",
                "integrated_prediction",
            ),
        ]:

            for threshold in [
                HEAVY_THRESHOLD,
                VERY_HEAVY_THRESHOLD,
            ]:

                rows.append({
                    "model": model_name,
                    "scope": scope,

                    **event_metrics(
                        group["actual_rain"],
                        group[prediction_column],
                        threshold,
                    ),
                })

    return pd.DataFrame(rows)


# ============================================================
# 7. QUANTILE ANALYSIS
# ============================================================

def build_quantile_analysis(data):

    wet = data.loc[
        data["actual_rain"] > WET_THRESHOLD
    ].copy()

    rows = []

    for model_name, group in wet.groupby(
        "model",
        sort=False,
    ):

        group = group.copy()

        group["quantile_group"] = pd.qcut(
            group["actual_rain"],
            q=5,
            duplicates="drop",
        )

        for quantile, subset in group.groupby(
            "quantile_group",
            observed=True,
            sort=False,
        ):

            rows.append({
                "model": model_name,
                "quantile_group": str(quantile),

                **regression_metrics(
                    subset["actual_rain"],
                    subset["stage2_prediction"],
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# 8. PRIMARY MODEL COMPARISON
# ============================================================

def build_primary_comparison(
    conditional,
    integrated,
):

    left = conditional.rename(
        columns={
            "mae_mm_h": "conditional_mae",
            "rmse_mm_h": "conditional_rmse",
            "r2": "conditional_r2",
            "bias_mm_h": "conditional_bias",
        }
    )

    right = integrated.rename(
        columns={
            "mae_mm_h": "integrated_mae",
            "rmse_mm_h": "integrated_rmse",
            "r2": "integrated_r2",
            "bias_mm_h": "integrated_bias",
        }
    )

    columns_left = [
        "model",
        "role",
        "conditional_mae",
        "conditional_rmse",
        "conditional_r2",
        "conditional_bias",
    ]

    columns_right = [
        "model",
        "integrated_mae",
        "integrated_rmse",
        "integrated_r2",
        "integrated_bias",
    ]

    result = left[columns_left].merge(
        right[columns_right],
        on="model",
        how="inner",
        validate="one_to_one",
    )

    result["is_primary"] = (
        result["model"] == PRIMARY_MODEL
    )

    return result.sort_values(
        "is_primary",
        ascending=False,
    ).reset_index(drop=True)


# ============================================================
# 9. PLOTS
# ============================================================

def create_plots(
    data,
    intensity,
    integrated_summary,
    events,
):

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 9.1 Actual vs predicted - primary model
    # --------------------------------------------------------

    primary = data.loc[
        data["model"] == PRIMARY_MODEL
    ].copy()

    fig, ax = plt.subplots(figsize=(8, 7))

    upper = max(
        primary["actual_rain"].max(),
        primary["stage2_prediction"].max(),
    )

    ax.scatter(
        primary["actual_rain"],
        primary["stage2_prediction"],
        alpha=0.2,
        s=9,
    )

    ax.plot(
        [0, upper],
        [0, upper],
        "--",
        linewidth=1,
    )

    ax.set(
        xlabel="Actual rainfall (mm/h)",
        ylabel="Predicted rainfall (mm/h)",
        title=f"{PRIMARY_MODEL} - Conditional Stage 2",
    )

    ax.grid(alpha=0.25)
    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "primary_actual_vs_predicted.png",
        dpi=180,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 9.2 MAE by rainfall intensity
    # --------------------------------------------------------

    pivot = intensity.pivot(
        index="intensity_group",
        columns="model",
        values="mae_mm_h",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
    )

    ax.set(
        ylabel="MAE (mm/h)",
        xlabel="Rainfall intensity",
        title="Conditional MAE by rainfall intensity",
    )

    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "mae_by_intensity.png",
        dpi=180,
    )

    plt.close()

    # --------------------------------------------------------
    # 9.3 Bias by rainfall intensity
    # --------------------------------------------------------

    pivot = intensity.pivot(
        index="intensity_group",
        columns="model",
        values="bias_mm_h",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6),
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set(
        ylabel="Bias (mm/h)",
        xlabel="Rainfall intensity",
        title="Conditional prediction bias by intensity",
    )

    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "bias_by_intensity.png",
        dpi=180,
    )

    plt.close()

    # --------------------------------------------------------
    # 9.4 Integrated MAE / RMSE
    # --------------------------------------------------------

    plot_df = integrated_summary.set_index(
        "model"
    )[["mae_mm_h", "rmse_mm_h"]]

    ax = plot_df.plot(
        kind="bar",
        figsize=(10, 6),
    )

    ax.set(
        ylabel="Error (mm/h)",
        xlabel="Model",
        title="Integrated Stage 1 + Stage 2 error - all 2024 samples",
    )

    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "integrated_error_comparison.png",
        dpi=180,
    )

    plt.close()

    # --------------------------------------------------------
    # 9.5 Heavy event F1
    # --------------------------------------------------------

    plot_df = events.loc[
        events["scope"] == "Integrated_all_samples"
    ].copy()

    plot_df["event"] = plot_df[
        "threshold_mm_h"
    ].map({
        7.5: "Heavy >= 7.5",
        20.0: "Very heavy >= 20",
    })

    pivot = plot_df.pivot(
        index="model",
        columns="event",
        values="f1",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
    )

    ax.set(
        ylabel="F1",
        xlabel="Model",
        title="Integrated heavy rainfall event F1",
    )

    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "integrated_heavy_event_f1.png",
        dpi=180,
    )

    plt.close()


# ============================================================
# 10. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 110)
    print("STAGE 2 - FINAL MODEL ANALYSIS (2024)")
    print("=" * 110)

    print(f"Primary model : {PRIMARY_MODEL}")
    print("Wet threshold : target_rain > 0.1 mm/h")
    print("Heavy         : >= 7.5 mm/h")
    print("Very heavy    : >= 20 mm/h")
    print("Training      : DISABLED")
    print("Threshold     : NOT recalibrated")
    print("test.csv      : NOT LOADED")

    # --------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------

    all_frames = []

    for model_name, filename in MODEL_FILES.items():

        frame = load_model_predictions(
            model_name,
            filename,
        )

        all_frames.append(frame)

    data = pd.concat(
        all_frames,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Validate sample counts
    # --------------------------------------------------------

    print("\nSample counts:")

    for model_name, group in data.groupby(
        "model",
        sort=False,
    ):

        wet_count = int(
            (group["actual_rain"] > WET_THRESHOLD).sum()
        )

        dry_count = len(group) - wet_count

        print(
            f"{model_name}: "
            f"total={len(group):,}, "
            f"wet={wet_count:,}, "
            f"dry={dry_count:,}"
        )

    # --------------------------------------------------------
    # Generate analysis
    # --------------------------------------------------------

    conditional = build_conditional_summary(data)

    intensity = build_intensity_analysis(data)

    integrated = build_integrated_summary(data)

    integrated_intensity = (
        build_integrated_by_intensity(data)
    )

    events = build_event_analysis(data)

    quantiles = build_quantile_analysis(data)

    comparison = build_primary_comparison(
        conditional,
        integrated,
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    tables = {
        "primary_model_comparison_2024.csv": comparison,

        "conditional_summary_2024.csv": conditional,

        "integrated_summary_2024.csv": integrated,

        "error_by_intensity_2024.csv": intensity,

        "integrated_error_by_intensity_2024.csv":
            integrated_intensity,

        "heavy_rain_event_metrics_2024.csv": events,

        "error_by_quantile_2024.csv": quantiles,
    }

    for filename, table in tables.items():

        table.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    data.to_csv(
        OUTPUT_DIR / "all_model_predictions_2024.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Generate plots
    # --------------------------------------------------------

    create_plots(
        data,
        intensity,
        integrated,
        events,
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    pd.set_option(
        "display.max_columns",
        None,
    )

    pd.set_option(
        "display.width",
        240,
    )

    pd.set_option(
        "display.float_format",
        lambda x: f"{x:.4f}",
    )

    print("\n" + "=" * 120)
    print("1. PRIMARY MODEL COMPARISON")
    print("=" * 120)

    print(
        comparison.to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("2. CONDITIONAL STAGE 2 - WET SAMPLES ONLY")
    print("=" * 120)

    print(
        conditional.to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("3. INTEGRATED STAGE 1 + STAGE 2 - ALL SAMPLES")
    print("=" * 120)

    print(
        integrated.to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("4. CONDITIONAL ERROR BY RAINFALL INTENSITY")
    print("=" * 120)

    print(
        intensity.to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("5. INTEGRATED ERROR BY RAINFALL INTENSITY")
    print("=" * 120)

    print(
        integrated_intensity.to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("6. HEAVY RAIN EVENT METRICS - ALL SAMPLES")
    print("=" * 120)

    print(
        events.to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("7. ERROR BY ACTUAL RAINFALL QUANTILE")
    print("=" * 120)

    print(
        quantiles.to_string(index=False)
    )

    print("\n" + "=" * 110)
    print("ANALYSIS COMPLETED")
    print("=" * 110)

    print("\nPrimary model:", PRIMARY_MODEL)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nPlot directory:")
    print(PLOT_DIR)


if __name__ == "__main__":
    main()
