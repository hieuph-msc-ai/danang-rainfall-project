
"""
R3 FEATURE SELECTION
====================
Purpose:
    Analyze the exact 42 features used by R3.
    Generate feature candidates for R4 and R5.

R3: 42 features
R4: 41 features - remove precipitation
R5: 38 features - remove precipitation + 3 least important features

IMPORTANT:
    - Reuse feature engineering from ml.training.selected_models.
    - Use TRAIN and VALIDATION only.
    - NEVER load test.csv during feature selection.
"""

import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

from ml.config import (
    EDA_OUTPUT_DIR,
    TARGET_COLUMN,
)

from ml.training.selected_models import (
    load_datasets,
    add_features,
    R3_FEATURES,
    BASE_FEATURES,
    TEMPORAL_FEATURES,
    SPATIAL_FEATURES,
)


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = Path(EDA_OUTPUT_DIR) / "feature_selection_r3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Random Forest used only for feature-importance analysis.
RF_CONFIG = {
    "n_estimators": 150,
    "max_depth": 18,
    "min_samples_leaf": 5,
    "max_features": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Sampling limits to reduce computation time.
TRAIN_SAMPLE_SIZE = 100_000
VALIDATION_SAMPLE_SIZE = 30_000

PERMUTATION_REPEATS = 5

# Correlation threshold for detecting redundant features.
HIGH_CORRELATION_THRESHOLD = 0.95

# R4 always removes this feature.
R4_REMOVE_FEATURES = [
    "precipitation",
]

# R5 removes these features in addition to R4 removals.
R5_EXTRA_REMOVE_COUNT = 3


# ============================================================
# VALIDATION
# ============================================================

def validate_feature_definition():
    """Validate that the imported R3 feature definition is correct."""

    expected_count = 42

    if len(R3_FEATURES) != expected_count:
        raise ValueError(
            f"Expected {expected_count} R3 features, "
            f"but received {len(R3_FEATURES)}."
        )

    if len(set(R3_FEATURES)) != len(R3_FEATURES):
        raise ValueError("Duplicate features detected in R3_FEATURES.")

    missing_base = [
        feature for feature in BASE_FEATURES
        if feature not in R3_FEATURES
    ]

    if missing_base:
        raise ValueError(
            f"Base features missing from R3: {missing_base}"
        )

    missing_temporal = [
        feature for feature in TEMPORAL_FEATURES
        if feature not in R3_FEATURES
    ]

    missing_spatial = [
        feature for feature in SPATIAL_FEATURES
        if feature not in R3_FEATURES
    ]

    if missing_temporal or missing_spatial:
        raise ValueError(
            f"Missing temporal features: {missing_temporal}\n"
            f"Missing spatial features: {missing_spatial}"
        )

    for feature in R4_REMOVE_FEATURES:
        if feature not in R3_FEATURES:
            raise ValueError(
                f"R4 removal feature '{feature}' is not in R3."
            )

    print("=" * 80)
    print("R3 FEATURE DEFINITION")
    print("=" * 80)
    print(f"Base features     : {len(BASE_FEATURES)}")
    print(f"Temporal features : {len(TEMPORAL_FEATURES)}")
    print(f"Spatial features  : {len(SPATIAL_FEATURES)}")
    print(f"Total R3 features : {len(R3_FEATURES)}")


# ============================================================
# DATA CLEANING
# ============================================================

def clean_dataset(
    frame: pd.DataFrame,
    feature_columns: list,
    target_column: str,
    dataset_name: str,
) -> pd.DataFrame:
    """Keep required columns and remove invalid rows."""

    required_columns = feature_columns + [target_column]

    missing_columns = [
        column for column in required_columns
        if column not in frame.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: Missing columns: {missing_columns}"
        )

    result = frame[required_columns].copy()

    result = result.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    before = len(result)

    result = result.dropna(
        subset=required_columns
    )

    after = len(result)

    print(
        f"{dataset_name}: {before:,} -> {after:,} rows "
        f"(removed {before - after:,})"
    )

    if after == 0:
        raise ValueError(
            f"{dataset_name} has no valid rows."
        )

    return result


def sample_dataset(
    frame: pd.DataFrame,
    sample_size: int,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Deterministic random sampling."""

    if len(frame) <= sample_size:
        return frame.copy()

    return frame.sample(
        n=sample_size,
        random_state=random_state,
    ).copy()


# ============================================================
# SAVE HELPERS
# ============================================================

def save_json(data: dict, filename: str):
    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print(f"Saved: {path}")


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def analyze_feature_correlation(
    train_df: pd.DataFrame,
    feature_columns: list,
):
    """
    Analyze Pearson correlation between features.

    Uses training data only.
    """

    print("\n" + "=" * 80)
    print("FEATURE CORRELATION ANALYSIS")
    print("=" * 80)

    correlation = train_df[feature_columns].corr(
        method="pearson"
    )

    correlation.to_csv(
        OUTPUT_DIR / "feature_correlation_matrix.csv"
    )

    # Heatmap
    plt.figure(figsize=(22, 18))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.2,
        cbar_kws={
            "label": "Pearson correlation",
        },
    )

    plt.title(
        "R3 Feature Correlation Matrix",
        fontsize=16,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_correlation_heatmap.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close()

    # Find highly correlated pairs.
    high_corr_pairs = []

    for feature_a, feature_b in combinations(
        feature_columns,
        2,
    ):
        value = correlation.loc[
            feature_a,
            feature_b,
        ]

        if abs(value) >= HIGH_CORRELATION_THRESHOLD:
            high_corr_pairs.append({
                "feature_1": feature_a,
                "feature_2": feature_b,
                "correlation": float(value),
                "absolute_correlation": float(abs(value)),
            })

    high_corr_df = pd.DataFrame(high_corr_pairs)

    if not high_corr_df.empty:
        high_corr_df = high_corr_df.sort_values(
            "absolute_correlation",
            ascending=False,
        )

    high_corr_df.to_csv(
        OUTPUT_DIR / "high_correlation_pairs.csv",
        index=False,
    )

    print(
        f"High-correlation pairs "
        f"(threshold >= {HIGH_CORRELATION_THRESHOLD}): "
        f"{len(high_corr_df)}"
    )

    if not high_corr_df.empty:
        print(high_corr_df.to_string(index=False))

    return correlation, high_corr_df


# ============================================================
# FEATURE-TARGET CORRELATION
# ============================================================

def analyze_target_correlation(
    train_df: pd.DataFrame,
    feature_columns: list,
    target_column: str,
):
    """Calculate Pearson correlation between each feature and target."""

    print("\n" + "=" * 80)
    print("FEATURE-TARGET CORRELATION")
    print("=" * 80)

    correlations = (
        train_df[feature_columns + [target_column]]
        .corr(method="pearson")[target_column]
        .drop(target_column)
    )

    result = pd.DataFrame({
        "feature": correlations.index,
        "target_correlation": correlations.values,
    })

    result["absolute_correlation"] = (
        result["target_correlation"].abs()
    )

    result = result.sort_values(
        "absolute_correlation",
        ascending=False,
    )

    result.to_csv(
        OUTPUT_DIR / "feature_target_correlation.csv",
        index=False,
    )

    print(result.to_string(index=False))

    plt.figure(figsize=(12, 14))

    plot_data = result.sort_values(
        "target_correlation",
        ascending=True,
    )

    sns.barplot(
        data=plot_data,
        x="target_correlation",
        y="feature",
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.title(
        "Feature Correlation with Next-Hour Rainfall",
        fontsize=15,
    )

    plt.xlabel("Pearson correlation")
    plt.ylabel("Feature")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_target_correlation.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close()

    return result


# ============================================================
# PERMUTATION IMPORTANCE
# ============================================================

def analyze_permutation_importance(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    feature_columns: list,
    target_column: str,
):
    """
    Train a Random Forest analysis model and calculate
    permutation importance on validation data.

    This model is used only for feature analysis.
    It is NOT the final rainfall prediction model.
    """

    print("\n" + "=" * 80)
    print("PERMUTATION IMPORTANCE")
    print("=" * 80)

    train_sample = sample_dataset(
        train_df,
        TRAIN_SAMPLE_SIZE,
    )

    validation_sample = sample_dataset(
        validation_df,
        VALIDATION_SAMPLE_SIZE,
    )

    X_train = train_sample[feature_columns]
    y_train = train_sample[target_column]

    X_validation = validation_sample[feature_columns]
    y_validation = validation_sample[target_column]

    print(f"Training sample   : {len(X_train):,}")
    print(f"Validation sample : {len(X_validation):,}")
    print(f"Feature count     : {len(feature_columns)}")

    model = RandomForestRegressor(
        **RF_CONFIG
    )

    print("\nFitting Random Forest analysis model...")

    model.fit(
        X_train,
        y_train,
    )

    validation_predictions = model.predict(
        X_validation
    )

    baseline_mae = mean_absolute_error(
        y_validation,
        validation_predictions,
    )

    print(f"Validation MAE: {baseline_mae:.6f}")

    print("\nCalculating permutation importance...")

    importance = permutation_importance(
        estimator=model,
        X=X_validation,
        y=y_validation,
        scoring="neg_mean_absolute_error",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    result = pd.DataFrame({
        "feature": feature_columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    })

    result = result.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    result["importance_rank"] = (
        np.arange(1, len(result) + 1)
    )

    result.to_csv(
        OUTPUT_DIR / "permutation_importance.csv",
        index=False,
    )

    print("\nPermutation importance ranking:")
    print(result.to_string(index=False))

    # Plot
    plot_data = result.sort_values(
        "importance_mean",
        ascending=True,
    )

    plt.figure(figsize=(12, 14))

    plt.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
        capsize=2,
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.title(
        "R3 Feature Permutation Importance",
        fontsize=15,
    )

    plt.xlabel(
        "Increase in MAE after permutation "
        "(higher means more important)"
    )

    plt.ylabel("Feature")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "permutation_importance.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close()

    return result


# ============================================================
# GENERATE R4 AND R5
# ============================================================

def generate_feature_candidates(
    importance_df: pd.DataFrame,
):
    """
    R4:
        R3 - precipitation

    R5:
        R4 - 3 least important remaining features.

    The 3 features are selected using permutation importance.
    """

    print("\n" + "=" * 80)
    print("GENERATING R4 AND R5 FEATURE SETS")
    print("=" * 80)

    # --------------------------------------------------------
    # R4
    # --------------------------------------------------------

    R4_FEATURES = [
        feature
        for feature in R3_FEATURES
        if feature not in R4_REMOVE_FEATURES
    ]

    if len(R4_FEATURES) != 41:
        raise ValueError(
            f"Expected 41 R4 features, got {len(R4_FEATURES)}."
        )

    # --------------------------------------------------------
    # R5
    # --------------------------------------------------------

    importance_without_r4_removed = importance_df[
        ~importance_df["feature"].isin(R4_REMOVE_FEATURES)
    ].copy()

    importance_without_r4_removed = (
        importance_without_r4_removed.sort_values(
            "importance_mean",
            ascending=True,
        )
    )

    extra_removed_features = (
        importance_without_r4_removed
        .head(R5_EXTRA_REMOVE_COUNT)["feature"]
        .tolist()
    )

    R5_REMOVE_FEATURES = (
        R4_REMOVE_FEATURES + extra_removed_features
    )

    R5_FEATURES = [
        feature
        for feature in R3_FEATURES
        if feature not in R5_REMOVE_FEATURES
    ]

    if len(R5_FEATURES) != 38:
        raise ValueError(
            f"Expected 38 R5 features, got {len(R5_FEATURES)}."
        )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(f"\nR3 feature count: {len(R3_FEATURES)}")

    print(f"\nR4 feature count: {len(R4_FEATURES)}")
    print("R4 removed features:")
    for feature in R4_REMOVE_FEATURES:
        print(f"  - {feature}")

    print(f"\nR5 feature count: {len(R5_FEATURES)}")
    print("R5 removed features:")

    for feature in R5_REMOVE_FEATURES:
        print(f"  - {feature}")

    # --------------------------------------------------------
    # Save feature sets
    # --------------------------------------------------------

    feature_sets = {
        "R3": R3_FEATURES,
        "R4": R4_FEATURES,
        "R5": R5_FEATURES,
    }

    save_json(
        feature_sets,
        "selected_features.json",
    )

    # --------------------------------------------------------
    # Save removal report
    # --------------------------------------------------------

    removal_records = []

    for feature in R4_REMOVE_FEATURES:
        row = importance_df[
            importance_df["feature"] == feature
        ]

        importance_value = (
            float(row.iloc[0]["importance_mean"])
            if not row.empty else None
        )

        removal_records.append({
            "experiment": "R4",
            "removed_feature": feature,
            "reason": "Predefined removal",
            "importance_mean": importance_value,
        })

    for feature in extra_removed_features:
        row = importance_df[
            importance_df["feature"] == feature
        ]

        removal_records.append({
            "experiment": "R5",
            "removed_feature": feature,
            "reason": "Lowest permutation importance among R4 features",
            "importance_mean": float(
                row.iloc[0]["importance_mean"]
            ),
        })

    removal_df = pd.DataFrame(removal_records)

    removal_df.to_csv(
        OUTPUT_DIR / "feature_removal_report.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save feature-set summary
    # --------------------------------------------------------

    summary = pd.DataFrame([
        {
            "experiment": "R3",
            "feature_count": len(R3_FEATURES),
            "removed_features": "",
        },
        {
            "experiment": "R4",
            "feature_count": len(R4_FEATURES),
            "removed_features": ", ".join(R4_REMOVE_FEATURES),
        },
        {
            "experiment": "R5",
            "feature_count": len(R5_FEATURES),
            "removed_features": ", ".join(R5_REMOVE_FEATURES),
        },
    ])

    summary.to_csv(
        OUTPUT_DIR / "feature_set_summary.csv",
        index=False,
    )

    print("\nFeature-set summary:")
    print(summary.to_string(index=False))

    return feature_sets, removal_df


def analyze_perfect_correlation(
    correlation: pd.DataFrame,
    threshold: float = 0.999999,
):
    """
    Find feature pairs with near-perfect correlation.
    Only analyze feature-to-feature correlation.
    """

    print("\n" + "=" * 80)
    print("PERFECT / NEAR-PERFECT FEATURE CORRELATION")
    print("=" * 80)

    pairs = []

    features = correlation.columns.tolist()

    for feature_a, feature_b in combinations(features, 2):
        value = correlation.loc[feature_a, feature_b]

        if abs(value) >= threshold:
            pairs.append({
                "feature_1": feature_a,
                "feature_2": feature_b,
                "correlation": float(value),
                "absolute_correlation": float(abs(value)),
            })

    result = pd.DataFrame(pairs)

    if result.empty:
        print("No near-perfect correlation pairs found.")
    else:
        result = result.sort_values(
            "absolute_correlation",
            ascending=False,
        )

        print(result.to_string(index=False))

    result.to_csv(
        OUTPUT_DIR / "perfect_correlation_pairs.csv",
        index=False,
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("#" * 80)
    print("R3 FEATURE SELECTION PIPELINE")
    print("#" * 80)

    # --------------------------------------------------------
    # 1. Validate feature definitions
    # --------------------------------------------------------

    validate_feature_definition()

    # --------------------------------------------------------
    # 2. Load TRAIN and VALIDATION
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("LOADING TRAIN AND VALIDATION DATA")
    print("=" * 80)

    # This function loads train.csv and validation.csv only.
    # It does NOT load test.csv.
    train_df, validation_df = load_datasets()

    print(f"Raw train rows      : {len(train_df):,}")
    print(f"Raw validation rows: {len(validation_df):,}")

    # --------------------------------------------------------
    # 3. Recreate exact R3 features
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("RECREATING EXACT R3 FEATURES")
    print("=" * 80)

    # Reuse canonical R3 feature engineering.
    # Do not duplicate temporal/spatial formulas here.
    train_df = add_features(
        train_df,
        "train",
    )

    validation_df = add_features(
        validation_df,
        "validation",
    )

    # --------------------------------------------------------
    # 4. Validate all 42 features
    # --------------------------------------------------------

    required_columns = R3_FEATURES + [TARGET_COLUMN]

    for dataset_name, frame in [
        ("Train", train_df),
        ("Validation", validation_df),
    ]:
        missing = [
            column
            for column in required_columns
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{dataset_name}: Missing R3 columns: {missing}"
            )

        values = frame[R3_FEATURES].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"{dataset_name}: R3 features contain NaN or infinity."
            )

    # Keep only R3 features and target for analysis.
    train_df = clean_dataset(
        train_df,
        R3_FEATURES,
        TARGET_COLUMN,
        "Train",
    )

    validation_df = clean_dataset(
        validation_df,
        R3_FEATURES,
        TARGET_COLUMN,
        "Validation",
    )

    print("\nFinal dataset:")
    print(f"Train      : {len(train_df):,}")
    print(f"Validation : {len(validation_df):,}")
    print(f"R3 features: {len(R3_FEATURES)}")

    # --------------------------------------------------------
    # 5. Correlation analysis
    # --------------------------------------------------------

    correlation, high_corr_df = (
        analyze_feature_correlation(
            train_df,
            R3_FEATURES,
        )
    )

    # --------------------------------------------------------
    # 6. Feature-target correlation
    # --------------------------------------------------------

    target_corr_df = analyze_target_correlation(
        train_df,
        R3_FEATURES,
        TARGET_COLUMN,
    )

    # --------------------------------------------------------
    # 7. Permutation importance
    # --------------------------------------------------------

    importance_df = analyze_permutation_importance(
        train_df,
        validation_df,
        R3_FEATURES,
        TARGET_COLUMN,
    )

    # --------------------------------------------------------
    # 8. Generate R4 and R5
    # --------------------------------------------------------

    feature_sets, removal_df = (
        generate_feature_candidates(
            importance_df,
        )
    )

    # --------------------------------------------------------
    # 9. Save analysis metadata
    # --------------------------------------------------------

    metadata = {
        "feature_selection_version": "R3",
        "base_feature_count": len(BASE_FEATURES),
        "temporal_feature_count": len(TEMPORAL_FEATURES),
        "spatial_feature_count": len(SPATIAL_FEATURES),
        "r3_feature_count": len(R3_FEATURES),
        "r4_feature_count": len(feature_sets["R4"]),
        "r5_feature_count": len(feature_sets["R5"]),
        "train_rows": len(train_df),
        "validation_rows": len(validation_df),
        "test_loaded": False,
        "random_forest_config": RF_CONFIG,
        "train_sample_size": min(
            len(train_df),
            TRAIN_SAMPLE_SIZE,
        ),
        "validation_sample_size": min(
            len(validation_df),
            VALIDATION_SAMPLE_SIZE,
        ),
        "permutation_repeats": PERMUTATION_REPEATS,
        "high_correlation_threshold": HIGH_CORRELATION_THRESHOLD,
        "r4_removed_features": R4_REMOVE_FEATURES,
        "r5_extra_removed_features": (
            removal_df[
                removal_df["experiment"] == "R5"
            ]["removed_feature"].tolist()
        ),
    }

    save_json(
        metadata,
        "feature_selection_metadata.json",
    )

    # --------------------------------------------------------
    # 10. Final summary
    # --------------------------------------------------------

    print("\n")
    print("#" * 80)
    print("FEATURE SELECTION COMPLETED")
    print("#" * 80)

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file():
            print(f"  - {path.name}")

    print("\nFinal feature counts:")
    print(f"  R3: {len(feature_sets['R3'])}")
    print(f"  R4: {len(feature_sets['R4'])}")
    print(f"  R5: {len(feature_sets['R5'])}")

    print("\nRemember:")
    print(
        "Permutation importance is a feature-selection signal, "
        "not proof that removing a feature improves the final model."
    )

    print(
        "Retrain the same R3 model architecture with R4 and R5 "
        "features, then compare on validation data."
    )

    print(
        "Keep test.csv untouched until the final model has been selected."
    )


if __name__ == "__main__":
    main()
