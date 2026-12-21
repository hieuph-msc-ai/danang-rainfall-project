
"""
Final test evaluation for selected rainfall experiments.

Experiments:
    R0, R3, R8, R9, R12, R18,
    LGBM_R18_REG,
    LGBM_R18_TWEEDIE,
    LGBM_R18_HURDLE

Uses saved models/configs only.
Does NOT train models or recalibrate prediction thresholds.

Train       : 2017-2022
Calibration : 2023
Validation  : 2024
Final test  : 2025-2026

Run from project root:
    python -m ml.testing.test_all_selected_models
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ml.config import (
    DATASET_OUTPUT_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    RAINFALL_OUTPUT_DIR,
)

from ml.training.random_forest import (
    HEAVY_RAIN_THRESHOLD,
    WET_RAIN_THRESHOLD,
)


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"

TEST_START_YEAR = 2025
TEST_END_YEAR = 2026

OUTPUT_DIR = (
    Path(RAINFALL_OUTPUT_DIR)
    / "test_final_selected_models"
)

MODEL_DIR_CANDIDATES = [
    Path(RAINFALL_OUTPUT_DIR) / "selected_models_final",
    Path(RAINFALL_OUTPUT_DIR) / "selected_models",
    Path(RAINFALL_OUTPUT_DIR) / "selected_models_r9_r14",
    Path(RAINFALL_OUTPUT_DIR) / "lightgbm_experiments",
]

EXPERIMENTS = [
    "R0",
    "R3",
    "R8",
    "R9",
    "R12",
    "R18",
    "LGBM_R18_REG",
    "LGBM_R18_TWEEDIE",
    "LGBM_R18_HURDLE",
]

LIGHTGBM_EXPERIMENTS = {
    "LGBM_R18_REG",
    "LGBM_R18_TWEEDIE",
    "LGBM_R18_HURDLE",
}


# =============================================================================
# 2. FEATURE DEFINITIONS
# =============================================================================

BASE_FEATURES = list(FEATURE_COLUMNS)

TEMPORAL_FEATURES = [
    "rain_delta_1h",
    "rain_delta_3h",
    "rain_recent_vs_previous_3h",
]

SPATIAL_FEATURES = [
    "spatial_rain_mean_other_grids",
    "spatial_rain_max_other_grids",
    "spatial_rain_std_other_grids",
    "spatial_rain_nearest_1",
    "spatial_rain_nearest_2",
    "spatial_precip_mean_other_grids",
    "spatial_precip_max_other_grids",
]

TEMPERATURE_DYNAMICS_FEATURES = [
    "temperature_change_1h",
    "temperature_change_3h",
]

HUMIDITY_DYNAMICS_FEATURES = [
    "humidity_change_1h",
    "humidity_change_3h",
]

SPATIAL_DYNAMICS_FEATURES = [
    "spatial_rain_contrast_mean",
    "spatial_rain_contrast_max",
    "spatial_rain_cv",
    "spatial_nearest_gradient",
    "spatial_nearest_gap",
    "spatial_precip_contrast_mean",
]

R3_FEATURES = (
    BASE_FEATURES
    + TEMPORAL_FEATURES
    + SPATIAL_FEATURES
)

R8_FEATURES = (
    R3_FEATURES
    + SPATIAL_DYNAMICS_FEATURES
)

R9_FEATURES = (
    R3_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
)

R12_FEATURES = (
    R3_FEATURES
    + TEMPERATURE_DYNAMICS_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
)

R18_FEATURES = (
    R3_FEATURES
    + SPATIAL_DYNAMICS_FEATURES
    + TEMPERATURE_DYNAMICS_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
)

ALL_ENGINEERED_FEATURES = list(dict.fromkeys(
    TEMPORAL_FEATURES
    + SPATIAL_FEATURES
    + TEMPERATURE_DYNAMICS_FEATURES
    + HUMIDITY_DYNAMICS_FEATURES
    + SPATIAL_DYNAMICS_FEATURES
))


# =============================================================================
# 3. DATA LOADING
# =============================================================================

def prepare_dataframe(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    frame = frame.copy()

    timestamp = pd.to_datetime(
        frame[TIME_COLUMN],
        utc=True,
        errors="raise",
    )

    frame[TIME_COLUMN] = timestamp.dt.tz_convert(
        LOCAL_TIMEZONE
    )

    return (
        frame.sort_values(
            [TIME_COLUMN]
        )
        .reset_index(drop=True)
    )


def load_test_data() -> pd.DataFrame:

    path = Path(DATASET_OUTPUT_DIR) / "test.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find test dataset: {path}"
        )

    print(f"Loading test data: {path}")

    frame = prepare_dataframe(
        pd.read_csv(path)
    )

    required = [
        TIME_COLUMN,
        TARGET_COLUMN,
        *BASE_FEATURES,
    ]

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"test.csv is missing required columns: {missing}"
        )

    years = set(
        frame[TIME_COLUMN].dt.year.unique().tolist()
    )

    unexpected = sorted(
        year
        for year in years
        if year < TEST_START_YEAR
        or year > TEST_END_YEAR
    )

    if unexpected:
        raise ValueError(
            f"test.csv contains years outside "
            f"{TEST_START_YEAR}-{TEST_END_YEAR}: {unexpected}"
        )

    if (
        TEST_START_YEAR not in years
        or TEST_END_YEAR not in years
    ):
        raise ValueError(
            f"Expected test data to include both "
            f"{TEST_START_YEAR} and {TEST_END_YEAR}; "
            f"found {sorted(years)}"
        )

    numeric = frame[
        [*BASE_FEATURES, TARGET_COLUMN]
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if not np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all():

        bad = [
            column
            for column in numeric.columns
            if not np.isfinite(
                numeric[column].to_numpy(dtype=float)
            ).all()
        ]

        raise ValueError(
            f"test.csv contains NaN/inf in base columns: {bad}"
        )

    if (numeric[TARGET_COLUMN] < 0).any():
        raise ValueError(
            "test.csv contains negative target rainfall values."
        )

    return frame


# =============================================================================
# 4. SPATIAL HELPERS
# =============================================================================

def get_grid_keys(
    frame: pd.DataFrame,
) -> pd.Series:

    if "grid_id" in frame.columns:
        return frame["grid_id"].astype(str)

    if {
        "grid_latitude",
        "grid_longitude",
    }.issubset(frame.columns):

        return (
            frame["grid_latitude"].round(5).astype(str)
            + "_"
            + frame["grid_longitude"].round(5).astype(str)
        )

    if "location_id" in frame.columns:
        return frame["location_id"].astype(str)

    raise ValueError(
        "Spatial features require grid_id, "
        "grid coordinates, or location_id."
    )


def get_grid_coordinates(
    frame: pd.DataFrame,
    grid_columns: list,
) -> tuple[np.ndarray, np.ndarray]:

    if {
        "grid_latitude",
        "grid_longitude",
    }.issubset(frame.columns):

        coords = (
            frame.groupby("_grid_key")[
                ["grid_latitude", "grid_longitude"]
            ]
            .median()
            .reindex(grid_columns)
        )

        lat = coords[
            "grid_latitude"
        ].to_numpy(dtype=float)

        lon = coords[
            "grid_longitude"
        ].to_numpy(dtype=float)

        if (
            np.isfinite(lat).all()
            and np.isfinite(lon).all()
        ):
            return lat, lon

    raise ValueError(
        "Cannot calculate nearest-grid features: "
        "valid grid coordinates are unavailable."
    )


def haversine_matrix(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> np.ndarray:

    lat = np.radians(latitudes)
    lon = np.radians(longitudes)

    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]

    hav = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat[:, None])
        * np.cos(lat[None, :])
        * np.sin(dlon / 2) ** 2
    )

    return 2 * np.arcsin(
        np.sqrt(
            np.clip(hav, 0, 1)
        )
    )


# =============================================================================
# 5. FEATURE ENGINEERING
# =============================================================================

def add_temporal_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    result = frame.copy()

    required = [
        "rain",
        "rain_lag_1",
        "rain_lag_3",
        "rain_rolling_sum_3h",
        "rain_rolling_sum_6h",
    ]

    missing = [
        column
        for column in required
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot build temporal features; missing columns: {missing}"
        )

    result["rain_delta_1h"] = (
        result["rain"]
        - result["rain_lag_1"]
    )

    result["rain_delta_3h"] = (
        result["rain"]
        - result["rain_lag_3"]
    )

    result["rain_recent_vs_previous_3h"] = (
        result["rain_rolling_sum_3h"]
        - (
            result["rain_rolling_sum_6h"]
            - result["rain_rolling_sum_3h"]
        )
    )

    return result


def add_spatial_features(
    frame: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:

    result = frame.copy()

    for column in ("rain", "precipitation"):
        if column not in result:
            raise ValueError(
                f"Spatial features require {column}."
            )

    result["_grid_key"] = (
        get_grid_keys(result).to_numpy()
    )

    # Ensure there is only one observation per grid/time.
    duplicated = result.duplicated(
        subset=[TIME_COLUMN, "_grid_key"],
        keep=False,
    )

    if duplicated.any():
        raise ValueError(
            f"{dataset_name}: duplicate rows found "
            "for the same timestamp and grid. "
            "Check grid mapping before spatial feature generation."
        )

    for source, prefix in (
        ("rain", "spatial_rain"),
        ("precipitation", "spatial_precip"),
    ):

        pivot = result.pivot(
            index=TIME_COLUMN,
            columns="_grid_key",
            values=source,
        )

        grid_columns = list(pivot.columns)

        matrix = (
            pivot.reindex(
                pd.Index(result[TIME_COLUMN])
            )
            .to_numpy(dtype=float)
        )

        key_to_col = {
            str(key): index
            for index, key in enumerate(grid_columns)
        }

        own_indices = (
            result["_grid_key"]
            .map(key_to_col)
            .to_numpy(dtype=int)
        )

        masked = matrix.copy()

        masked[
            np.arange(len(result)),
            own_indices,
        ] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                category=RuntimeWarning,
            )

            result[
                f"{prefix}_mean_other_grids"
            ] = np.nanmean(
                masked,
                axis=1,
            )

            result[
                f"{prefix}_max_other_grids"
            ] = np.nanmax(
                masked,
                axis=1,
            )

            if source == "rain":
                result[
                    "spatial_rain_std_other_grids"
                ] = np.nanstd(
                    masked,
                    axis=1,
                )

    # Nearest one and nearest two grid rainfall.
    rain_pivot = result.pivot(
        index=TIME_COLUMN,
        columns="_grid_key",
        values="rain",
    )

    grid_columns = list(rain_pivot.columns)

    aligned_rain = (
        rain_pivot.reindex(
            pd.Index(result[TIME_COLUMN])
        )
        .to_numpy(dtype=float)
    )

    key_to_col = {
        str(key): index
        for index, key in enumerate(grid_columns)
    }

    own_indices = (
        result["_grid_key"]
        .map(key_to_col)
        .to_numpy(dtype=int)
    )

    latitudes, longitudes = get_grid_coordinates(
        result,
        grid_columns,
    )

    distances = haversine_matrix(
        latitudes,
        longitudes,
    )

    nearest_indices = np.argsort(
        distances,
        axis=1,
    )

    nearest_values = np.full(
        (len(result), 2),
        np.nan,
        dtype=float,
    )

    for row_index, own_index in enumerate(own_indices):

        neighbours = [
            index
            for index in nearest_indices[own_index]
            if index != own_index
        ][:2]

        if neighbours:
            nearest_values[
                row_index,
                :len(neighbours),
            ] = aligned_rain[
                row_index,
                neighbours,
            ]

    result["spatial_rain_nearest_1"] = (
        nearest_values[:, 0]
    )

    result["spatial_rain_nearest_2"] = (
        nearest_values[:, 1]
    )

    # Fill missing spatial values using corresponding means.
    for column in SPATIAL_FEATURES:

        fill_column = (
            "spatial_rain_mean_other_grids"
            if "rain" in column
            else "spatial_precip_mean_other_grids"
        )

        result[column] = result[column].fillna(
            result[fill_column]
        )

    values = result[
        SPATIAL_FEATURES
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        bad = [
            column
            for column in SPATIAL_FEATURES
            if not np.isfinite(
                result[column].to_numpy(dtype=float)
            ).all()
        ]

        raise ValueError(
            f"{dataset_name}: spatial features contain "
            f"NaN/inf: {bad}; check grid coverage."
        )

    return result.drop(
        columns=["_grid_key"]
    )


def add_weather_dynamics_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    result = frame.copy()

    weather_columns = {
        "temperature_2m": "temperature",
        "relative_humidity_2m": "humidity",
    }

    missing = [
        column
        for column in weather_columns
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Weather dynamics missing source columns: {missing}"
        )

    result["_grid_key"] = (
        get_grid_keys(result).to_numpy()
    )

    result["_row_order"] = np.arange(len(result))

    result = result.sort_values(
        ["_grid_key", TIME_COLUMN]
    ).copy()

    for source, prefix in weather_columns.items():

        grouped = result.groupby(
            "_grid_key",
            sort=False,
        )[source]

        result[
            f"{prefix}_change_1h"
        ] = (
            result[source] - grouped.shift(1)
        ).fillna(0.0)

        result[
            f"{prefix}_change_3h"
        ] = (
            result[source] - grouped.shift(3)
        ).fillna(0.0)

    return (
        result.sort_values("_row_order")
        .drop(
            columns=["_grid_key", "_row_order"]
        )
        .reset_index(drop=True)
    )


def add_spatial_dynamics_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    result = frame.copy()

    required = [
        "rain",
        "precipitation",
        "spatial_rain_mean_other_grids",
        "spatial_rain_max_other_grids",
        "spatial_rain_std_other_grids",
        "spatial_rain_nearest_1",
        "spatial_rain_nearest_2",
        "spatial_precip_mean_other_grids",
    ]

    missing = [
        column
        for column in required
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Spatial dynamics missing columns: {missing}"
        )

    eps = 1e-6

    result["spatial_rain_contrast_mean"] = (
        result["rain"]
        - result["spatial_rain_mean_other_grids"]
    )

    result["spatial_rain_contrast_max"] = (
        result["spatial_rain_max_other_grids"]
        - result["rain"]
    )

    result["spatial_rain_cv"] = (
        result["spatial_rain_std_other_grids"]
        / (
            result["spatial_rain_mean_other_grids"].abs()
            + eps
        )
    )

    result["spatial_nearest_gradient"] = (
        result["spatial_rain_nearest_1"]
        - result["rain"]
    )

    result["spatial_nearest_gap"] = (
        result["spatial_rain_nearest_1"]
        - result["spatial_rain_nearest_2"]
    )

    result["spatial_precip_contrast_mean"] = (
        result["precipitation"]
        - result["spatial_precip_mean_other_grids"]
    )

    return result


def add_all_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    print(
        "Engineering temporal, spatial, "
        "temperature, humidity and spatial dynamics..."
    )

    result = add_temporal_features(frame)

    result = add_spatial_features(
        result,
        "test",
    )

    result = add_weather_dynamics_features(
        result,
    )

    result = add_spatial_dynamics_features(
        result,
    )

    missing = [
        column
        for column in ALL_ENGINEERED_FEATURES
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Failed to create engineered features: {missing}"
        )

    values = result[
        ALL_ENGINEERED_FEATURES
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        bad = [
            column
            for column in ALL_ENGINEERED_FEATURES
            if not np.isfinite(
                result[column].to_numpy(dtype=float)
            ).all()
        ]

        raise ValueError(
            f"Engineered features contain NaN/inf: {bad}"
        )

    return result


# =============================================================================
# 6. MODEL AND CONFIG DISCOVERY
# =============================================================================

def experiment_file_names(
    experiment: str,
) -> tuple[str, str]:

    name = experiment.lower()

    return (
        f"{name}_model.joblib",
        f"{name}_config.json",
    )


def find_model_config(
    experiment: str,
) -> tuple[Path, Path]:

    model_name, config_name = experiment_file_names(
        experiment
    )

    searched: list[Path] = []

    # Search configured directories.
    for directory in MODEL_DIR_CANDIDATES:

        searched.append(directory)

        # For LightGBM models, files may be nested inside
        # experiment-specific folders.
        if experiment in LIGHTGBM_EXPERIMENTS:

            nested = directory / name_to_folder(experiment)

            candidates = [
                nested,
                directory,
            ]

        else:
            candidates = [directory]

        for candidate in candidates:

            model_path = candidate / model_name
            config_path = candidate / config_name

            if (
                model_path.exists()
                and config_path.exists()
            ):
                return model_path, config_path

    # Fallback: recursively search under rainfall output.
    root = Path(RAINFALL_OUTPUT_DIR)

    matches: list[tuple[Path, Path]] = []

    if root.exists():

        for model_path in root.rglob(model_name):

            config_path = model_path.with_name(
                config_name
            )

            if config_path.exists():
                matches.append(
                    (model_path, config_path)
                )

    # Remove duplicate resolved paths.
    unique_matches = {}

    for model_path, config_path in matches:

        key = (
            str(model_path.resolve()),
            str(config_path.resolve()),
        )

        unique_matches[key] = (
            model_path,
            config_path,
        )

    matches = list(
        unique_matches.values()
    )

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:

        choices = "\n".join(
            f"- {model_path.parent}"
            for model_path, _ in matches
        )

        raise FileExistsError(
            f"Multiple saved model pairs found for {experiment}:\n"
            f"{choices}\n"
            "Please remove ambiguous directories or adjust "
            "MODEL_DIR_CANDIDATES."
        )

    raise FileNotFoundError(
        f"Could not find {model_name} and {config_name}.\n"
        f"Searched directories:\n"
        + "\n".join(
            f"- {directory}"
            for directory in searched
        )
    )


def name_to_folder(
    experiment: str,
) -> str:

    return experiment.lower()


def find_hurdle_classifier(
    model_path: Path,
) -> Path | None:

    candidates = [
        model_path.with_name("wet_classifier.joblib"),
        model_path.parent / "wet_classifier.joblib",
        model_path.parent / "classifier.joblib",
    ]

    for path in candidates:
        if path.exists():
            return path

    return None


def load_saved_model(
    experiment: str,
) -> tuple[Any, dict[str, Any], list[str], Path]:

    model_path, config_path = find_model_config(
        experiment
    )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = json.load(file)

    configured_name = str(
        config.get("experiment", experiment)
    ).upper()

    if configured_name != experiment.upper():
        raise ValueError(
            f"Config {config_path} does not belong to "
            f"{experiment}. Found: {configured_name}"
        )

    features = config.get("features")

    if (
        not isinstance(features, list)
        or not features
    ):
        raise ValueError(
            f"Config {config_path} has no valid features list."
        )

    threshold = config.get(
        "prediction_threshold_mm"
    )

    if threshold is None or not np.isfinite(
        float(threshold)
    ):
        raise ValueError(
            f"Config {config_path} has no valid "
            "'prediction_threshold_mm'."
        )

    model = joblib.load(model_path)

    print(
        f"{experiment}: loaded {model_path.parent}"
        f" | features={len(features)}"
        f" | heavy threshold={float(threshold):.3f}"
    )

    return model, config, features, model_path


# =============================================================================
# 7. PREDICTION HELPERS
# =============================================================================

def get_wet_probability_threshold(
    config: dict[str, Any],
) -> float:

    """
    Retrieve the wet-classification threshold calibrated on 2023.

    Supports several possible config layouts:
        config["wet_probability_threshold"]
        config["metadata"]["wet_probability_threshold"]
        config["training_metadata"]["wet_probability_threshold"]
    """

    candidates = [
        config.get("wet_probability_threshold"),
    ]

    for key in (
        "metadata",
        "training_metadata",
        "extra",
    ):

        section = config.get(key)

        if isinstance(section, dict):
            candidates.append(
                section.get("wet_probability_threshold")
            )

    for value in candidates:

        if value is None:
            continue

        threshold = float(value)

        if (
            np.isfinite(threshold)
            and 0.0 <= threshold <= 1.0
        ):
            return threshold

    raise ValueError(
        "LGBM_R18_HURDLE config is missing a valid "
        "'wet_probability_threshold'. "
        "Save the 2023-calibrated threshold during training."
    )


def resolve_hurdle_models(
    model: Any,
    model_path: Path,
) -> tuple[Any, Any]:

    """
    Supported formats:

    Format A:
        model.joblib = {
            "wet_classifier": classifier,
            "amount_regressor": regressor
        }

    Format B:
        model.joblib = amount regressor
        wet_classifier.joblib = classifier

    Format C:
        model.joblib = {
            "classifier": classifier,
            "regressor": regressor
        }
    """

    if isinstance(model, dict):

        classifier = (
            model.get("wet_classifier")
            or model.get("classifier")
            or model.get("classifier_model")
        )

        regressor = (
            model.get("amount_regressor")
            or model.get("regressor")
            or model.get("regression_model")
            or model.get("model")
        )

        if classifier is None or regressor is None:
            raise ValueError(
                "Hurdle model dictionary must contain "
                "wet_classifier and amount_regressor "
                "(or classifier and regressor)."
            )

        return classifier, regressor

    classifier_path = find_hurdle_classifier(
        model_path
    )

    if classifier_path is None:
        raise FileNotFoundError(
            "Hurdle classifier file not found. "
            "Expected wet_classifier.joblib beside model.joblib."
        )

    classifier = joblib.load(
        classifier_path
    )

    # In this format, model.joblib is the amount regressor.
    return classifier, model


def predict_hurdle(
    model: Any,
    model_path: Path,
    config: dict[str, Any],
    x_test: pd.DataFrame,
) -> tuple[np.ndarray, float]:

    classifier, regressor = resolve_hurdle_models(
        model,
        model_path,
    )

    wet_probability_threshold = (
        get_wet_probability_threshold(config)
    )

    if not hasattr(classifier, "predict_proba"):
        raise TypeError(
            "Hurdle wet classifier does not support predict_proba()."
        )

    probabilities = classifier.predict_proba(
        x_test
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError(
            "Hurdle classifier returned an invalid probability array."
        )

    # Use probability for positive/wet class.
    classes = getattr(
        classifier,
        "classes_",
        None,
    )

    if classes is not None:

        classes = np.asarray(classes)

        positive_indices = np.where(
            classes == 1
        )[0]

        if len(positive_indices) != 1:
            raise ValueError(
                f"Cannot identify wet class in classifier classes: {classes}"
            )

        wet_probability = probabilities[
            :,
            positive_indices[0],
        ]

    else:
        wet_probability = probabilities[:, 1]

    predicted_amount = np.asarray(
        regressor.predict(x_test),
        dtype=float,
    ).reshape(-1)

    predicted_amount = np.maximum(
        predicted_amount,
        0.0,
    )

    # Important:
    # Do NOT multiply probability by amount.
    # Use calibrated wet probability as a gate.
    predictions = np.where(
        wet_probability >= wet_probability_threshold,
        predicted_amount,
        0.0,
    )

    return predictions, wet_probability_threshold


def predict_saved_experiment(
    experiment: str,
    model: Any,
    model_path: Path,
    config: dict[str, Any],
    x_test: pd.DataFrame,
) -> tuple[np.ndarray, float | None]:

    if experiment == "LGBM_R18_HURDLE":

        predictions, wet_threshold = predict_hurdle(
            model=model,
            model_path=model_path,
            config=config,
            x_test=x_test,
        )

        return predictions, wet_threshold

    # REG and TWEEDIE are single regressors.
    predictions = np.asarray(
        model.predict(x_test),
        dtype=float,
    ).reshape(-1)

    return predictions, None


# =============================================================================
# 8. MODEL INPUT VALIDATION
# =============================================================================

def validate_model_input(
    frame: pd.DataFrame,
    features: list[str],
    experiment: str,
) -> pd.DataFrame:

    missing = [
        column
        for column in features
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{experiment}: test data is missing "
            f"configured features: {missing}"
        )

    x = frame[features].apply(
        pd.to_numeric,
        errors="coerce",
    )

    values = x.to_numpy(dtype=float)

    if not np.isfinite(values).all():

        bad = [
            column
            for column in features
            if not np.isfinite(
                x[column].to_numpy(dtype=float)
            ).all()
        ]

        raise ValueError(
            f"{experiment}: model input has NaN/inf in {bad}"
        )

    return x


# =============================================================================
# 9. METRICS
# =============================================================================

def rain_class(
    values: np.ndarray,
) -> np.ndarray:

    return np.select(
        [
            values < WET_RAIN_THRESHOLD,
            values < 2.5,
            values < HEAVY_RAIN_THRESHOLD,
        ],
        [
            0,
            1,
            2,
        ],
        default=3,
    ).astype(int)


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:

    wet = y_true >= WET_RAIN_THRESHOLD
    heavy = y_true >= HEAVY_RAIN_THRESHOLD

    return {
        "mae_mm": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),

        "rmse_mm": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        ),

        "r2": float(
            r2_score(
                y_true,
                y_pred,
            )
        ),

        "wet_mae_mm": (
            float(
                mean_absolute_error(
                    y_true[wet],
                    y_pred[wet],
                )
            )
            if wet.any()
            else float("nan")
        ),

        "heavy_mae_mm": (
            float(
                mean_absolute_error(
                    y_true[heavy],
                    y_pred[heavy],
                )
            )
            if heavy.any()
            else float("nan")
        ),
    }


def detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> dict[str, Any]:

    actual = (
        y_true >= HEAVY_RAIN_THRESHOLD
    )

    predicted = (
        y_pred >= threshold
    )

    tp = int(
        np.logical_and(
            actual,
            predicted,
        ).sum()
    )

    fp = int(
        np.logical_and(
            ~actual,
            predicted,
        ).sum()
    )

    fn = int(
        np.logical_and(
            actual,
            ~predicted,
        ).sum()
    )

    tn = int(
        np.logical_and(
            ~actual,
            ~predicted,
        ).sum()
    )

    precision = (
        tp / (tp + fp)
        if tp + fp
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    csi = (
        tp / (tp + fp + fn)
        if tp + fp + fn
        else 0.0
    )

    far = (
        fp / (tp + fp)
        if tp + fp
        else 0.0
    )

    return {
        "prediction_threshold_mm": float(threshold),
        "heavy_precision": precision,
        "heavy_recall": recall,
        "heavy_f1": f1,
        "heavy_csi": csi,
        "heavy_far": far,
        "heavy_tp": tp,
        "heavy_fp": fp,
        "heavy_fn": fn,
        "heavy_tn": tn,
    }


# =============================================================================
# 10. SAVE INDIVIDUAL RESULTS
# =============================================================================

def save_one_result(
    experiment: str,
    frame: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    features: list[str],
    config: dict[str, Any],
    model_path: Path,
    wet_probability_threshold: float | None = None,
) -> dict[str, Any]:

    y_pred = np.maximum(
        np.asarray(y_pred, dtype=float),
        0.0,
    )

    metrics = {
        "experiment": experiment,
        "feature_count": len(features),
        "model_directory": str(model_path.parent),

        **regression_metrics(
            y_true,
            y_pred,
        ),

        **detection_metrics(
            y_true,
            y_pred,
            threshold,
        ),
    }

    if wet_probability_threshold is not None:
        metrics["wet_probability_threshold"] = (
            float(wet_probability_threshold)
        )

    # Save individual predictions.
    metadata = [
        column
        for column in (
            TIME_COLUMN,
            "grid_id",
            "location_id",
            "grid_latitude",
            "grid_longitude",
        )
        if column in frame.columns
    ]

    pred_df = frame[metadata].copy()

    pred_df["y_true_mm"] = y_true
    pred_df["y_pred_mm"] = y_pred

    pred_df["actual_heavy"] = (
        y_true >= HEAVY_RAIN_THRESHOLD
    )

    pred_df["predicted_heavy"] = (
        y_pred >= threshold
    )

    pred_df["prediction_threshold_mm"] = (
        threshold
    )

    if wet_probability_threshold is not None:
        pred_df["wet_probability_threshold"] = (
            wet_probability_threshold
        )

    pred_df.to_csv(
        OUTPUT_DIR
        / f"{experiment.lower()}_predictions_2025_2026.csv",
        index=False,
    )

    # Four-class confusion matrix.
    y_true_class = rain_class(y_true)
    y_pred_class = rain_class(y_pred)

    labels = [0, 1, 2, 3]

    names = [
        "No Rain",
        "Light Rain",
        "Moderate Rain",
        "Heavy Rain",
    ]

    cm = confusion_matrix(
        y_true_class,
        y_pred_class,
        labels=labels,
    )

    pd.DataFrame(
        cm,
        index=names,
        columns=names,
    ).to_csv(
        OUTPUT_DIR
        / f"{experiment.lower()}_confusion_matrix_4class.csv"
    )

    report = classification_report(
        y_true_class,
        y_pred_class,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(
        report
    ).transpose().to_csv(
        OUTPUT_DIR
        / f"{experiment.lower()}_classification_report_4class.csv"
    )

    # Save model/config provenance.
    provenance = {
        "experiment": experiment,
        "model_path": str(model_path),
        "model_config": config,
        "test_period": f"{TEST_START_YEAR}-{TEST_END_YEAR}",
        "heavy_threshold_used_without_recalibration": float(threshold),
        "wet_probability_threshold_used": (
            float(wet_probability_threshold)
            if wet_probability_threshold is not None
            else None
        ),
        "test_rows": int(len(frame)),
        "features_used": features,
    }

    with (
        OUTPUT_DIR
        / f"{experiment.lower()}_test_run_info.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            provenance,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    return metrics


# =============================================================================
# 11. MAIN
# =============================================================================

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 120)
    print("FINAL SELECTED MODEL TEST")
    print("Experiments:")
    for experiment in EXPERIMENTS:
        print(f"  - {experiment}")
    print("=" * 120)

    # -------------------------------------------------------------------------
    # Load test data.
    # -------------------------------------------------------------------------

    test_df = load_test_data()

    print(f"\nTest rows       : {len(test_df):,}")
    print(
        f"Test date range : "
        f"{test_df[TIME_COLUMN].min()} -> "
        f"{test_df[TIME_COLUMN].max()}"
    )
    print(
        f"Test years      : "
        f"{sorted(test_df[TIME_COLUMN].dt.year.unique().tolist())}"
    )

    # -------------------------------------------------------------------------
    # Feature engineering.
    # -------------------------------------------------------------------------

    test_engineered = add_all_features(
        test_df
    )

    y_true = pd.to_numeric(
        test_engineered[TARGET_COLUMN],
        errors="raise",
    ).to_numpy(dtype=float)

    print("\nFeature engineering completed.")

    print(f"Base features : {len(BASE_FEATURES)}")
    print(f"R3 features   : {len(R3_FEATURES)}")
    print(f"R8 features   : {len(R8_FEATURES)}")
    print(f"R9 features   : {len(R9_FEATURES)}")
    print(f"R12 features  : {len(R12_FEATURES)}")
    print(f"R18 features  : {len(R18_FEATURES)}")

    # -------------------------------------------------------------------------
    # Evaluate saved models.
    # -------------------------------------------------------------------------

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for experiment in EXPERIMENTS:

        print("\n" + "=" * 110)
        print(f"FINAL TEST: {experiment}")
        print("=" * 110)

        try:

            model, config, features, model_path = (
                load_saved_model(experiment)
            )

            x_test = validate_model_input(
                test_engineered,
                features,
                experiment,
            )

            predictions, wet_threshold = (
                predict_saved_experiment(
                    experiment=experiment,
                    model=model,
                    model_path=model_path,
                    config=config,
                    x_test=x_test,
                )
            )

            predictions = np.asarray(
                predictions,
                dtype=float,
            ).reshape(-1)

            if len(predictions) != len(y_true):
                raise ValueError(
                    f"{experiment}: prediction count "
                    "differs from test target count."
                )

            if not np.isfinite(predictions).all():
                raise ValueError(
                    f"{experiment}: predictions contain NaN/inf."
                )

            predictions = np.maximum(
                predictions,
                0.0,
            )

            # Use saved 2023-calibrated heavy threshold.
            # Never recalibrate on test data.
            threshold = float(
                config["prediction_threshold_mm"]
            )

            result = save_one_result(
                experiment=experiment,
                frame=test_engineered,
                y_true=y_true,
                y_pred=predictions,
                threshold=threshold,
                features=features,
                config=config,
                model_path=model_path,
                wet_probability_threshold=wet_threshold,
            )

            results.append(result)

            print(f"\nFeatures  : {len(features)}")

            print(
                f"Heavy threshold : {threshold:.3f} mm/h "
                "(saved calibration)"
            )

            if wet_threshold is not None:
                print(
                    f"Wet probability threshold : "
                    f"{wet_threshold:.3f} "
                    "(saved calibration)"
                )

            print(f"MAE       : {result['mae_mm']:.6f}")
            print(f"RMSE      : {result['rmse_mm']:.6f}")
            print(f"R2        : {result['r2']:.6f}")
            print(f"Heavy P   : {result['heavy_precision']:.6f}")
            print(f"Heavy R   : {result['heavy_recall']:.6f}")
            print(f"Heavy F1  : {result['heavy_f1']:.6f}")
            print(f"Heavy CSI : {result['heavy_csi']:.6f}")
            print(f"Heavy FAR : {result['heavy_far']:.6f}")

        except Exception as exc:

            failures.append({
                "experiment": experiment,
                "error": str(exc),
            })

            print(
                f"\nFAILED {experiment}: {exc}"
            )

    # -------------------------------------------------------------------------
    # Final comparison.
    # -------------------------------------------------------------------------

    if results:

        summary = pd.DataFrame(
            results
        ).sort_values(
            [
                "heavy_f1",
                "heavy_csi",
                "mae_mm",
            ],
            ascending=[
                False,
                False,
                True,
            ],
        ).reset_index(drop=True)

        summary.insert(
            0,
            "rank",
            np.arange(1, len(summary) + 1),
        )

        summary.to_csv(
            OUTPUT_DIR
            / "final_test_comparison_2025_2026.csv",
            index=False,
        )

        display_cols = [
            "rank",
            "experiment",
            "feature_count",
            "mae_mm",
            "rmse_mm",
            "r2",
            "prediction_threshold_mm",
            "heavy_precision",
            "heavy_recall",
            "heavy_f1",
            "heavy_csi",
            "heavy_far",
            "heavy_tp",
            "heavy_fp",
            "heavy_fn",
        ]

        if "wet_probability_threshold" in summary.columns:
            display_cols.insert(
                7,
                "wet_probability_threshold",
            )

        display_cols = [
            column
            for column in display_cols
            if column in summary.columns
        ]

        print("\n" + "=" * 180)
        print("FINAL TEST COMPARISON - 2025-2026")
        print("=" * 180)

        print(
            summary[display_cols].to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

        print("\nBest model by Heavy F1:")
        best = summary.iloc[0]

        print(
            f"{best['experiment']} "
            f"| F1 = {best['heavy_f1']:.6f} "
            f"| CSI = {best['heavy_csi']:.6f}"
        )

        # Also save a compact comparison.
        summary[
            display_cols
        ].to_csv(
            OUTPUT_DIR
            / "final_test_comparison_compact.csv",
            index=False,
        )

        # Save ranking by regression MAE.
        regression_summary = summary.sort_values(
            "mae_mm",
            ascending=True,
        ).reset_index(drop=True)

        regression_summary.insert(
            0,
            "mae_rank",
            np.arange(1, len(regression_summary) + 1),
        )

        regression_summary.to_csv(
            OUTPUT_DIR
            / "final_test_comparison_by_mae.csv",
            index=False,
        )

    else:
        print(
            "\nNo experiment completed successfully."
        )

    # -------------------------------------------------------------------------
    # Save failures.
    # -------------------------------------------------------------------------

    if failures:

        pd.DataFrame(
            failures
        ).to_csv(
            OUTPUT_DIR / "failed_experiments.csv",
            index=False,
        )

        print("\nFailed experiments:")

        for item in failures:
            print(
                f"- {item['experiment']}: {item['error']}"
            )

    # -------------------------------------------------------------------------
    # Finish.
    # -------------------------------------------------------------------------

    print("\n" + "=" * 120)
    print("FINAL TEST EVALUATION FINISHED")
    print("=" * 120)

    print(
        f"Successful : {len(results)}/{len(EXPERIMENTS)}"
    )

    print(
        f"Failed     : {len(failures)}/{len(EXPERIMENTS)}"
    )

    print(
        f"Output     : {OUTPUT_DIR.resolve()}"
    )

    print(
        "No model training or threshold recalibration was performed."
    )

    print("=" * 120)


if __name__ == "__main__":
    main()
