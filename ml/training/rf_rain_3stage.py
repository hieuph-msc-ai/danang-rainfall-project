"""Rain nowcast, split into 3 small problems (v2: calibrated + exceedance chain).

    Bài 1  Có mưa hay không?                      (phân lớp 2 lớp)
    Bài 2  Nếu có mưa: nhẹ / vừa / to / rất to?   (phân lớp 4 lớp, chỉ giờ ướt)
    Bài 3  Với mỗi loại mưa: bao nhiêu mm/giờ?    (hồi quy)

Chỉ số báo cáo:
    Bài 1, 2 :  precision, recall, F1
    Bài 3    :  MAE, RMSE, R2
    Sự kiện  :  AP, Brier skill, POD, FAR, CSI (+ khoảng tin cậy bootstrap theo ngày)

Chạy:
    python -m ml.training.rf_rain_3stage                  # Random Forest
    python -m ml.training.rf_rain_3stage --model xgb      # XGBoost, cùng 3 bài
    python -m ml.training.rf_rain_3stage --model both     # chạy cả hai + bảng so sánh
    python -m ml.training.rf_rain_3stage --quick          # thử nhanh
    python -m ml.training.rf_rain_3stage --no-calibration # tắt hiệu chỉnh (để so sánh)

Thay đổi so với bản cũ
----------------------
1. Xác suất được HIỆU CHỈNH (Platt) trên dự báo out-of-fold chia theo tháng.
   Bản cũ dùng class weight (lũy thừa 0.5) làm odds phồng ~1.6-1.7 lần, nên bảng
   độ tin cậy luôn báo thừa. Nay mặc định không tăng trọng số lớp
   (CLASS_WEIGHT_POWER = 0); ngưỡng quyết định chọn riêng, không làm méo xác suất.
2. Bài 2 không còn là softmax 4 lớp mà là CHUỖI nhị phân có điều kiện
       P(>0.1), P(>2.5 | >0.1), P(>5 | >2.5), P(>15 | >5)
   mỗi mô hình chỉ train trên các giờ đã vượt mức trước đó. Xác suất tích lũy là
   tích các xác suất có điều kiện nên tự đơn điệu: P(>0.1) >= P(>2.5) >= ...
   Loại mưa dự báo = mức cao nhất mà các xác suất có điều kiện liên tiếp vượt
   ngưỡng riêng (chọn theo macro-F1 của 4 loại, out-of-fold).
3. Lượng mưa có thêm hai cách tính:
       hồi quy chung : một regressor log1p trên mọi giờ ướt (có hiệu chỉnh Duan),
                       nhân xác suất có mưa (là kỳ vọng thật E[mưa]).
       Tweedie       : (chỉ XGBoost) một mô hình reg:tweedie trên mọi giờ.
   Cách tính cũ (chọn 1 loại / kỳ vọng cứng / mềm) vẫn giữ để so sánh.
4. Thêm bảng sự kiện (mưa > 0.1 / 2.5 / 5 / 15 mm/giờ): AP, Brier skill score,
   POD, FAR, CSI so với "đoán đơn giản", kèm khoảng tin cậy bootstrap theo ngày,
   và ma trận nhầm lẫn từ đầu đến cuối (có cả lớp "không mưa").
   Ngưỡng báo của từng mức chọn theo CSI out-of-fold trên tập train, nên
   tập validation không dùng để tune.

Dữ liệu được đọc trực tiếp từ các file train.csv, validation.csv và test.csv
được tạo bởi ml.preprocessing. Không truy vấn PostgreSQL và không chạy lại
feature engineering trong script này.
Đặt target_rain là lượng mưa của GIỜ TIẾP THEO, rain là lượng mưa hiện tại.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import TimeSeriesSplit




# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "ml" / "outputs" / "datasets"
OUTPUT_DIR = PROJECT_ROOT / "ml" / "outputs" / "rf_3stage"
LOCAL_TIMEZONE = "Asia/Ho_Chi_Minh"

SPLIT_FILES = {
    "train": DATASET_DIR / "train.csv",
    "validation": DATASET_DIR / "validation.csv",
    "test": DATASET_DIR / "test.csv",
}

METADATA_COLUMNS = {
    "location_id",
    "location_name",
    "grid_id",
    "target_datetime",
    "target_rain",
}

WET_MM = 0.1                       # > 0.1 mm/giờ mới tính là "có mưa"

# Cận trên (mm/giờ) của: nhẹ, vừa, to. Lớn hơn cận cuối là "rất to".
CLASS_UPPER_EDGES = (2.5, 5.0, 15.0)
CLASS_NAMES = ("nhẹ", "vừa", "to", "rất to")

# Các mức vượt ngưỡng của chuỗi: mức 0 = có mưa, mức k = vượt CLASS_UPPER_EDGES[k-1].
LEVEL_EDGES = (WET_MM,) + CLASS_UPPER_EDGES
N_LEVELS = len(LEVEL_EDGES)
EDGE_KEYS = tuple(f"{edge:g}" for edge in CLASS_UPPER_EDGES)   # "2.5", "5", "15"
PROB_COLUMNS = ("p_wet",) + tuple(f"p_gt_{key}" for key in EDGE_KEYS)
COND_COLUMNS = tuple(f"c_gt_{key}" for key in EDGE_KEYS)
ALERT_COLUMNS = ("alert_wet",) + tuple(f"alert_gt_{key}" for key in EDGE_KEYS)
BASE_RATE_COLUMNS = ("base_rate_wet",) + tuple(
    f"base_rate_gt_{key}" for key in EDGE_KEYS
)

FILL_VALUE = -999.0                # cây coi "thiếu dữ liệu" là một nhánh riêng

# 0 = không tăng trọng số lớp (xác suất sát thực tế nhất, nên dùng cùng hiệu
# chỉnh); 1 = cân bằng hoàn toàn. Bản cũ dùng 0.5 và làm xác suất báo thừa.
CLASS_WEIGHT_POWER = 0.0
USE_CALIBRATION = True
RANDOM_STATE = 42

# (max_depth, min_samples_leaf) cho từng mức của chuỗi. Mức hiếm: nông hơn.
LEVEL_PARAMS = {0: (14, 20), 1: (12, 5), 2: (8, 5), 3: (6, 5)}
STAGE3_PARAMS = (10, 3)

MIN_FIT_POSITIVES = 8              # ít hơn thì dùng xác suất hằng số
MIN_CAL_POSITIVES = 10             # ít hơn thì không hiệu chỉnh mức đó
MIN_THRESHOLD_POSITIVES = 5
THRESHOLD_GRID = np.round(np.arange(0.02, 0.96, 0.01), 2)
THRESHOLD_WINDOWS = {0: 5, 1: 5, 2: 7, 3: 11}   # làm mịn đường F1/CSI
SMEAR_BOUNDS = (1.0, 3.0)
BOOTSTRAP_RESAMPLES = 300

# Cột lượng mưa dùng trong bảng cho người dùng cuối.
REPORT_AMOUNT_COLUMN = "pred_amount_soft_mm_h"

BASELINE_NAME = "Đoán đơn giản (giờ sau = giờ này)"
MODEL_LABELS = {"rf": "Random Forest", "xgb": "XGBoost"}

VARIANT_ONE = "chọn 1 loại"
VARIANT_HARD = "kỳ vọng (cứng)"
VARIANT_SOFT = "kỳ vọng (mềm)"
VARIANT_SHARED = "hồi quy chung"
VARIANT_TWEEDIE = "Tweedie"
ALL_VARIANTS = (
    VARIANT_ONE, VARIANT_HARD, VARIANT_SOFT, VARIANT_SHARED, VARIANT_TWEEDIE,
)


# ---------------------------------------------------------------------------
# Nhãn
# ---------------------------------------------------------------------------

def rain_class(rain: np.ndarray) -> np.ndarray:
    """0..3 = nhẹ, vừa, to, rất to (chỉ có ý nghĩa với giờ có mưa)."""

    return np.searchsorted(np.array(CLASS_UPPER_EDGES), rain, side="left")


def class_weights(labels: np.ndarray, classes) -> dict:
    """Trọng số lớp = (n / (K * n_k)) ** CLASS_WEIGHT_POWER."""

    counts = np.array([(labels == c).sum() for c in classes], dtype=float)
    counts = np.maximum(counts, 1.0)

    weights = (len(labels) / (len(classes) * counts)) ** CLASS_WEIGHT_POWER

    return {c: float(w) for c, w in zip(classes, weights)}


def level_rows(y: np.ndarray, level: int) -> np.ndarray:
    """Các giờ dùng để train mức `level`: đã vượt mức trước đó."""

    if level == 0:
        return np.ones(len(y), dtype=bool)

    return y > LEVEL_EDGES[level - 1]


def level_label(y: np.ndarray, level: int) -> np.ndarray:
    return (y > LEVEL_EDGES[level]).astype(int)


# ---------------------------------------------------------------------------
# Mô hình
# ---------------------------------------------------------------------------

class ConstantProbability:
    """Thay thế khi một mức quá ít mẫu dương/âm để train."""

    def __init__(self, probability: float):
        self.probability = float(probability)

    def predict_proba(self, x) -> np.ndarray:
        n = len(x)

        return np.column_stack(
            [np.full(n, 1.0 - self.probability), np.full(n, self.probability)]
        )


def fit_classifier(
    kind: str,
    params: tuple,
    trees: int,
    x: pd.DataFrame,
    y: np.ndarray,
    n_classes: int,
):
    """Phân lớp 0..n_classes-1 (nhãn đã mã hóa liên tục)."""

    depth, leaf = params
    weights = class_weights(y, tuple(range(n_classes)))

    if kind == "rf":
        model = Pipeline(
            [
                (
                    "fill",
                    SimpleImputer(strategy="constant", fill_value=FILL_VALUE),
                ),
                (
                    "forest",
                    RandomForestClassifier(
                        n_estimators=trees,
                        max_depth=depth,
                        min_samples_leaf=leaf,
                        max_features="sqrt",
                        class_weight=weights,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        model.fit(x, y)

        return model

    model = XGBClassifier(
        n_estimators=trees,
        max_depth=max(3, depth // 2),
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=max(1, leaf // 5),
        reg_lambda=5.0,
        objective="binary:logistic" if n_classes == 2 else "multi:softprob",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(x, y, sample_weight=np.array([weights[v] for v in y]))

    return model


def make_regressor(kind: str, trees: int):
    depth, leaf = STAGE3_PARAMS

    if kind == "rf":
        return Pipeline(
            [
                (
                    "fill",
                    SimpleImputer(strategy="constant", fill_value=FILL_VALUE),
                ),
                (
                    "forest",
                    RandomForestRegressor(
                        n_estimators=trees,
                        max_depth=depth,
                        min_samples_leaf=leaf,
                        max_features=0.33,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    return XGBRegressor(
        n_estimators=trees,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=3,
        reg_lambda=5.0,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )


def make_direct_regressor(kind: str, trees: int):
    """Tweedie trên mọi giờ (dữ liệu nhiều số 0, đuôi dài). Chỉ XGBoost."""

    if kind != "xgb":
        return None

    return XGBRegressor(
        n_estimators=trees,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=3,
        reg_lambda=5.0,
        objective="reg:tweedie",
        tweedie_variance_power=1.5,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )


# ---------------------------------------------------------------------------
# Chuỗi vượt ngưỡng có điều kiện
# ---------------------------------------------------------------------------

def fit_level_model(kind, level, trees, x, label):
    positives = int(label.sum())
    negatives = len(label) - positives

    if positives < MIN_FIT_POSITIVES or negatives < MIN_FIT_POSITIVES:
        return ConstantProbability(positives / max(len(label), 1))

    return fit_classifier(kind, LEVEL_PARAMS[level], trees, x, label, 2)


def fit_chain(kind, trees, x, y):
    """Một mô hình cho mỗi mức, mỗi mô hình chỉ train trên giờ đã vượt mức trước."""

    models = []

    for level in range(N_LEVELS):
        rows = level_rows(y, level)
        models.append(
            fit_level_model(
                kind, level, trees, x[rows], level_label(y, level)[rows]
            )
        )

    return models


def raw_chain(models, x) -> np.ndarray:
    """Xác suất CÓ ĐIỀU KIỆN chưa hiệu chỉnh, (n, N_LEVELS)."""

    return np.column_stack([m.predict_proba(x)[:, 1] for m in models])

def expanding_time_splits(timestamps, n_splits: int):
    """Yield forward-chaining row indices; equal timestamps never cross folds.

    The split is built from unique timestamps rather than rows, because one
    timestamp can contain multiple grid cells. Every validation block is later
    than its training block, and the training window expands at each fold.
    """

    time_values = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)

    if time_values.empty:
        raise ValueError("Cannot create time-series folds from an empty timestamp array.")
    if time_values.isna().any():
        bad_count = int(time_values.isna().sum())
        raise ValueError(f"Found {bad_count} missing timestamps; clean them before CV.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2 for expanding-window CV.")

    unique_times = pd.Index(time_values.drop_duplicates()).sort_values()
    if len(unique_times) <= n_splits:
        raise ValueError(
            f"Not enough unique timestamps ({len(unique_times)}) for {n_splits} folds."
        )

    splitter = TimeSeriesSplit(n_splits=n_splits)
    for fold, (train_time_idx, valid_time_idx) in enumerate(
        splitter.split(unique_times), start=1
    ):
        train_times = unique_times[train_time_idx]
        valid_times = unique_times[valid_time_idx]
        train_idx = np.flatnonzero(time_values.isin(train_times).to_numpy())
        valid_idx = np.flatnonzero(time_values.isin(valid_times).to_numpy())

        if not len(train_idx) or not len(valid_idx):
            raise ValueError(f"Fold {fold} has an empty train or validation partition.")
        if time_values.iloc[train_idx].max() >= time_values.iloc[valid_idx].min():
            raise AssertionError(
                f"Temporal leakage detected in fold {fold}: train is not before validation."
            )
        if set(time_values.iloc[train_idx]).intersection(
            set(time_values.iloc[valid_idx])
        ):
            raise AssertionError(
                f"Timestamp grouping failed in fold {fold}: a timestamp crosses partitions."
            )

        yield train_idx, valid_idx

def oof_chain(kind, trees, x, y, timestamps, n_splits):
    """Return chronological OOF probabilities and a mask of rows actually predicted."""

    oof = np.full((len(y), N_LEVELS), np.nan, dtype=float)
    valid_oof = np.zeros(len(y), dtype=bool)

    for fold, (fit_index, hold_index) in enumerate(
        expanding_time_splits(timestamps, n_splits), start=1
    ):
        if not len(fit_index) or not len(hold_index):
            continue
        models = fit_chain(kind, trees, x.iloc[fit_index], y[fit_index])
        oof[hold_index] = raw_chain(models, x.iloc[hold_index])
        valid_oof[hold_index] = True
        print(
            f"  OOF fold {fold}: train={len(fit_index):,}, "
            f"validation={len(hold_index):,}"
        )

    if not valid_oof.any():
        raise ValueError("Expanding-window CV did not produce any OOF predictions.")

    return oof, valid_oof

def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)

    return np.log(p / (1 - p))


def fit_platt(probability: np.ndarray, target: np.ndarray):
    target = np.asarray(target).astype(int)
    positives = int(target.sum())

    if positives < MIN_CAL_POSITIVES or len(target) - positives < MIN_CAL_POSITIVES:
        return None

    return LogisticRegression(C=1e4, max_iter=1000).fit(
        _logit(probability).reshape(-1, 1), target
    )


def apply_platt(model, probability: np.ndarray) -> np.ndarray:
    if model is None:
        return np.asarray(probability, dtype=float)

    return model.predict_proba(_logit(probability).reshape(-1, 1))[:, 1]

def fit_calibrators(
    oof_raw: np.ndarray,
    y: np.ndarray,
    valid_oof: np.ndarray,
) -> list:
    """Fit Platt chỉ trên các dòng OOF hợp lệ và thuộc tập train của mức."""

    oof_raw = np.asarray(oof_raw, dtype=float)
    valid_oof = np.asarray(valid_oof, dtype=bool)

    if oof_raw.shape != (len(y), N_LEVELS):
        raise ValueError(
            f"Invalid OOF shape: {oof_raw.shape}, "
            f"expected ({len(y)}, {N_LEVELS})."
        )

    if len(valid_oof) != len(y):
        raise ValueError("valid_oof length does not match y.")

    calibrators = []

    for level in range(N_LEVELS):
        if not USE_CALIBRATION:
            calibrators.append(None)
            continue

        rows = (
            level_rows(y, level)
            & valid_oof
            & np.isfinite(oof_raw[:, level])
        )

        if not rows.any():
            calibrators.append(None)
            continue

        calibrators.append(
            fit_platt(
                oof_raw[rows, level],
                level_label(y, level)[rows],
            )
        )

    return calibrators

def calibrate_chain(calibrators: list, raw: np.ndarray) -> np.ndarray:
    """Hiệu chỉnh chuỗi xác suất, giữ NaN ở các dòng chưa có OOF."""

    raw = np.asarray(raw, dtype=float)

    calibrated = np.full(raw.shape, np.nan, dtype=float)
    valid = np.isfinite(raw).all(axis=1)

    if not valid.any():
        raise ValueError("No valid OOF probabilities available for calibration.")

    for level in range(N_LEVELS):
        calibrated[valid, level] = apply_platt(
            calibrators[level],
            raw[valid, level],
        )

    return calibrated


def class_from_conditional(cond: np.ndarray, thresholds) -> np.ndarray:
    """Loại mưa 0..3: mức cao nhất mà các xác suất có điều kiện liên tiếp vượt ngưỡng."""

    passed = cond[:, 1:] >= np.asarray(thresholds)[1:]

    return np.cumprod(passed.astype(int), axis=1).sum(axis=1)


def class_probabilities_from_conditional(cond: np.ndarray) -> np.ndarray:
    """P(loại | có mưa), cột = nhẹ, vừa, to, rất to."""

    c1, c2, c3 = cond[:, 1], cond[:, 2], cond[:, 3]

    return np.column_stack(
        [1 - c1, c1 * (1 - c2), c1 * c2 * (1 - c3), c1 * c2 * c3]
    )


# ---------------------------------------------------------------------------
# Chọn ngưỡng
# ---------------------------------------------------------------------------

def _score_curve(probability, truth, metric: str) -> np.ndarray:
    truth = np.asarray(truth).astype(bool)
    scores = []

    for threshold in THRESHOLD_GRID:
        alert = probability >= threshold
        tp = np.sum(alert & truth)
        fp = np.sum(alert & ~truth)
        fn = np.sum(~alert & truth)

        if metric == "f1":
            denominator = 2 * tp + fp + fn
            scores.append(2 * tp / denominator if denominator else 0.0)
        else:
            denominator = tp + fp + fn
            scores.append(tp / denominator if denominator else 0.0)

    return np.array(scores)


def choose_threshold(probability, truth, metric: str, window: int) -> float:
    """Ngưỡng làm lớn nhất đường F1/CSI đã làm mịn (không chọn đỉnh nhiễu)."""

    if int(np.sum(truth)) < MIN_THRESHOLD_POSITIVES:
        return 0.5

    scores = _score_curve(probability, truth, metric)
    smooth = (
        pd.Series(scores).rolling(window, center=True, min_periods=1).mean().to_numpy()
    )

    return float(THRESHOLD_GRID[int(np.argmax(smooth))])


def choose_class_thresholds(
    cond: np.ndarray, labels: np.ndarray, passes: int = 2
) -> np.ndarray:
    """Ba ngưỡng có điều kiện (mức >2.5, >5, >15) làm lớn nhất macro-F1 của 4 loại.

    `cond` (n, N_LEVELS) và `labels` (0..3) chỉ gồm các giờ thật sự có mưa.
    Tối ưu từng ngưỡng một (coordinate ascent) vì F1 của riêng lớp dương sẽ đẩy
    mọi dự báo về loại cao khi lớp đó khá phổ biến.
    """

    thresholds = np.full(N_LEVELS, 0.5)
    classes = list(range(len(CLASS_NAMES)))

    if len(labels) == 0:
        return thresholds

    grid = THRESHOLD_GRID[::2]

    def macro_f1(values: np.ndarray) -> float:
        predicted = class_from_conditional(cond, values)

        return float(
            precision_recall_fscore_support(
                labels, predicted, labels=classes, average="macro",
                zero_division=0,
            )[2]
        )

    best = macro_f1(thresholds)

    for _ in range(passes):
        for level in range(1, N_LEVELS):
            for candidate in grid:
                trial = thresholds.copy()
                trial[level] = candidate
                score = macro_f1(trial)

                if score > best + 1e-9:
                    best, thresholds = score, trial

    return thresholds


# ---------------------------------------------------------------------------
# Huấn luyện
# ---------------------------------------------------------------------------

def fit_shared_regressor(kind, trees, x_wet, y_wet, timestamps_wet, n_splits):
    """Fit log1p regressor and estimate Duan smearing from chronological OOF residuals."""

    target = np.log1p(y_wet)

    model = make_regressor(kind, trees)
    model.fit(x_wet, target)

    residual = np.full(len(target), np.nan, dtype=float)
    for fit_index, hold_index in expanding_time_splits(timestamps_wet, n_splits):
        fold = make_regressor(kind, trees)
        fold.fit(x_wet.iloc[fit_index], target[fit_index])
        residual[hold_index] = target[hold_index] - fold.predict(
            x_wet.iloc[hold_index]
        )

    valid_residual = np.isfinite(residual)
    if not valid_residual.any():
        raise ValueError("No chronological OOF residuals available for Duan correction.")

    # Clip residual trước exp để tránh overflow nếu một fold có dự báo rất lệch.
    smearing_values = np.exp(np.clip(residual[valid_residual], -20.0, 20.0))
    factor = float(np.clip(np.mean(smearing_values), *SMEAR_BOUNDS))

    return model, factor

def fit_three_stage(
    train: pd.DataFrame,
    features: list[str],
    quick: bool,
    threshold: float | None,
    kind: str = "rf",
    amounts: bool = True,
) -> dict:
    trees = (150 if kind == "xgb" else 100) if quick else 300
    n_splits = 3 if quick else 5

    x = train[features].astype(float)
    y = train["target_rain"].to_numpy()
    groups = train["target_datetime"].dt.strftime("%Y-%m").to_numpy()

    wet = y > WET_MM
    labels = rain_class(y)

    print(f"\n##### {MODEL_LABELS[kind]} #####")
    print(f"\nBài 1: có mưa hay không ({int(wet.sum()):,} giờ mưa / {len(wet):,})")
    print("\nBài 2: loại mưa (chỉ giờ có mưa)")

    for k, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {int(((labels == k) & wet).sum()):,} giờ")

    # --- Bài 1 + 2: chuỗi xác suất, hiệu chỉnh và ngưỡng -----------------------
    print(f"\nOut-of-fold chuỗi vượt ngưỡng ({n_splits} fold, chia theo tháng) ...")
    # oof_chain trả về 2 giá trị: xác suất OOF và valid mask.
    oof_raw, valid_oof = oof_chain(
        kind, trees, x, y, groups, n_splits
    )

    calibrators = fit_calibrators(
        oof_raw,
        y,
        valid_oof,
    )

    oof_cond = calibrate_chain(calibrators, oof_raw)
    oof_cum = np.cumprod(oof_cond, axis=1)

    valid_count = int(valid_oof.sum())
    warmup_count = len(valid_oof) - valid_count

    print(
        f"  OOF hợp lệ: {valid_count:,} rows | "
        f"Warm-up bị loại: {warmup_count:,} rows"
    )

    cond_thresholds = np.zeros(N_LEVELS)
    alert_thresholds = np.zeros(N_LEVELS)

    for level in range(N_LEVELS):

        # Chỉ sử dụng những dòng thực sự có dự đoán OOF.
        rows = (
            level_rows(y, level)
            & valid_oof
            & np.isfinite(oof_cond[:, level])
        )

        alert_rows = (
            valid_oof
            & np.isfinite(oof_cum[:, level])
        )

        if rows.any():
            truth = level_label(y, level)

            cond_thresholds[level] = choose_threshold(
                oof_cond[rows, level],
                truth[rows],
                "f1",
                THRESHOLD_WINDOWS[level],
            )
        else:
            cond_thresholds[level] = 0.5

        if alert_rows.any():
            alert_truth = y > LEVEL_EDGES[level]

            alert_thresholds[level] = choose_threshold(
                oof_cum[alert_rows, level],
                alert_truth[alert_rows],
                "csi",
                THRESHOLD_WINDOWS[level],
            )
        else:
            alert_thresholds[level] = 0.5

    
    # Loại mưa: chọn theo macro-F1 của 4 loại (giờ thật sự ướt, chưa qua bài 1).
    class_rows = wet & valid_oof & np.isfinite(oof_cond).all(axis=1)

    if class_rows.any():
        cond_thresholds[1:] = choose_class_thresholds(
            oof_cond[class_rows],
            labels[class_rows],
        )[1:]
    else:
        print("  WARNING: Không có OOF hợp lệ cho bài toán phân loại loại mưa.")

        if threshold is not None:
            print(f"  Ngưỡng 'có mưa' cố định: {threshold:.2f}")
            cond_thresholds[0] = threshold
        else:
            print(f"  Ngưỡng 'có mưa' chọn theo F1 out-of-fold: {cond_thresholds[0]:.2f}")

    print(
        "  Ngưỡng có điều kiện (loại mưa, theo macro-F1): "
        + ", ".join(
            f">{edge:g}: {t:.2f}"
            for edge, t in zip(CLASS_UPPER_EDGES, cond_thresholds[1:])
        )
    )
    print(
        "  Ngưỡng báo theo CSI (tích lũy): "
        + ", ".join(
            f">{edge:g}: {t:.2f}" for edge, t in zip(LEVEL_EDGES, alert_thresholds)
        )
    )

    models = fit_chain(kind, trees, x, y)

    stage3, shared, smear, direct = {}, None, 1.0, None

    if amounts:
        # --- Bài 3a: mỗi loại một regressor (để đo riêng bước hồi quy) --------------
        print("\nBài 3: lượng mưa theo từng loại")
        for k, name in enumerate(CLASS_NAMES):
            rows = wet & (labels == k)

            if rows.sum() < 10:
                print(f"  {name}: quá ít mẫu ({int(rows.sum())}), dùng trung bình")
                stage3[k] = float(y[rows].mean()) if rows.any() else CLASS_UPPER_EDGES[
                    min(k, len(CLASS_UPPER_EDGES) - 1)
                ]
                continue

            regressor = make_regressor(kind, trees)
            regressor.fit(x[rows], y[rows])
            stage3[k] = regressor

        # --- Bài 3b: một regressor chung trên mọi giờ ướt ---------------------------
        print("  Hồi quy chung (log1p, mọi giờ ướt) ...")
        shared, smear = fit_shared_regressor(
            kind, trees, x[wet], y[wet], groups[wet], n_splits
        )
        print(f"  Hệ số hiệu chỉnh Duan: {smear:.3f}")

        # --- Bài 3c: Tweedie trên mọi giờ (chỉ XGBoost) -----------------------------
        direct = make_direct_regressor(kind, trees)

        if direct is not None:
            print("  Tweedie (mọi giờ) ...")
            direct.fit(x, y)

    return {
        "kind": kind,
        "amounts": amounts,
        "features": features,
        "threshold": float(cond_thresholds[0]),
        "cond_thresholds": cond_thresholds,
        "alert_thresholds": alert_thresholds,
        "base_rates": [float((y > edge).mean()) for edge in LEVEL_EDGES],
        "calibrators": calibrators,
        "models": models,
        "stage3": stage3,
        "shared": shared,
        "smear": smear,
        "direct": direct,
    }


# ---------------------------------------------------------------------------
# Dự báo
# ---------------------------------------------------------------------------

def predict_regressor(model, x: pd.DataFrame) -> np.ndarray:
    if isinstance(model, float):
        return np.full(len(x), model)

    return np.clip(model.predict(x), 0.0, None)


def predict_shared(bundle: dict, x: pd.DataFrame) -> np.ndarray:
    pred = bundle["smear"] * np.exp(bundle["shared"].predict(x)) - 1.0

    return np.clip(pred, 0.0, None)


def predict_three_stage(bundle: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Dự báo đầy đủ: có mưa? -> loại mưa -> lượng mưa (mm/giờ)."""

    x = data[bundle["features"]].astype(float)

    raw = raw_chain(bundle["models"], x)
    cond = calibrate_chain(bundle["calibrators"], raw)
    cumulative = np.cumprod(cond, axis=1)

    p_wet = cumulative[:, 0]
    is_wet = p_wet >= bundle["cond_thresholds"][0]

    class_index = class_from_conditional(cond, bundle["cond_thresholds"])
    probability = class_probabilities_from_conditional(cond)

    output = pd.DataFrame(index=data.index)
    output["p_wet"] = p_wet

    for k, key in enumerate(EDGE_KEYS):
        output[f"p_gt_{key}"] = cumulative[:, k + 1]
        output[f"c_gt_{key}"] = cond[:, k + 1]

    # Cờ báo và tỷ lệ nền theo từng mức (mỗi bundle có ngưỡng riêng, nên lưu
    # cùng dự báo để pooled-cv ghép nhiều fold vẫn đúng).
    for level in range(N_LEVELS):
        output[ALERT_COLUMNS[level]] = (
            cumulative[:, level] >= bundle["alert_thresholds"][level]
        )
        output[BASE_RATE_COLUMNS[level]] = bundle["base_rates"][level]

    output["pred_wet"] = is_wet.astype(int)
    output["class_if_wet"] = class_index
    output["pred_class"] = np.where(is_wet, class_index, -1)
    output["pred_class_name"] = [
        CLASS_NAMES[c] if c >= 0 else "không mưa" for c in output["pred_class"]
    ]

    for k, name in enumerate(CLASS_NAMES):
        output[f"p_class_{name}"] = probability[:, k]

    if not bundle.get("amounts", True):
        return output

    # Lượng mưa nếu thuộc từng loại, tính cho mọi giờ.
    by_class = np.column_stack(
        [
            predict_regressor(bundle["stage3"][k], x)
            for k in range(len(CLASS_NAMES))
        ]
    )

    expected = (probability * by_class).sum(axis=1)
    chosen = by_class[np.arange(len(x)), class_index]
    shared = predict_shared(bundle, x)

    output["pred_amount_mm_h"] = np.where(is_wet, chosen, 0.0)
    output["pred_amount_expected_mm_h"] = np.where(is_wet, expected, 0.0)
    output["pred_amount_soft_mm_h"] = p_wet * expected
    output["pred_amount_shared_soft_mm_h"] = p_wet * shared

    if bundle["direct"] is not None:
        output["pred_amount_tweedie_mm_h"] = np.clip(
            bundle["direct"].predict(x), 0.0, None
        )

    return output


# ---------------------------------------------------------------------------
# Chỉ số
# ---------------------------------------------------------------------------

def classification_rows(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int],
    names: list[str],
) -> list[dict]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    rows = [
        {
            "Mô hình": model_name,
            "Lớp": name,
            "Precision": p,
            "Recall": r,
            "F1": f,
            "Số giờ thực tế": int(s),
        }
        for name, p, r, f, s in zip(names, precision, recall, f1, support)
    ]

    rows.append(
        {
            "Mô hình": model_name,
            "Lớp": "Trung bình các lớp",
            "Precision": float(precision.mean()),
            "Recall": float(recall.mean()),
            "F1": float(f1.mean()),
            "Số giờ thực tế": int(support.sum()),
        }
    )

    return rows


def regression_row(
    model_name: str,
    scope: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    variant: str = "",
) -> dict:
    if len(y_true) == 0:
        return {}

    return {
        "Mô hình": model_name,
        "Cách tính": variant,
        "Phạm vi": scope,
        "Số giờ": int(len(y_true)),
        "MAE (mm/giờ)": float(mean_absolute_error(y_true, y_pred)),
        "RMSE (mm/giờ)": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
    }


def unconditional_class_probability(predictions: pd.DataFrame) -> np.ndarray:
    """P(giờ sau thuộc từng loại mưa) = P(>mức k) - P(>mức k+1)."""

    cumulative = predictions[list(PROB_COLUMNS)].to_numpy()
    following = np.column_stack(
        [cumulative[:, 1:], np.zeros(len(cumulative))]
    )

    return cumulative - following


def probability_above(predictions: pd.DataFrame, edge_index: int) -> np.ndarray:
    """P(mưa > CLASS_UPPER_EDGES[edge_index])."""

    return predictions[f"p_gt_{EDGE_KEYS[edge_index]}"].to_numpy()


def reliability_table(
    data: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Khi mô hình báo xác suất p, thực tế xảy ra bao nhiêu % số lần?

    Nếu hai cột gần nhau: xác suất đáng tin. Nếu cột mô hình cao hơn hẳn:
    mô hình báo thừa.
    """

    y = data["target_rain"].to_numpy()

    events = {
        f"Có mưa (> {WET_MM:g} mm/giờ)": (
            predictions["p_wet"].to_numpy(), y > WET_MM
        ),
    }

    for index, edge in enumerate(CLASS_UPPER_EDGES):
        events[f"Mưa > {edge:g} mm/giờ"] = (
            probability_above(predictions, index), y > edge
        )

    bins = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0001)]
    rows = []

    for name, (probability, happened) in events.items():
        for low, high in bins:
            mask = (probability >= low) & (probability < high)

            if not mask.any():
                continue

            rows.append(
                {
                    "Sự kiện": name,
                    "Mô hình báo xác suất": f"{low:.0%} - {min(high, 1.0):.0%}",
                    "Số giờ": int(mask.sum()),
                    "Xác suất mô hình TB": float(probability[mask].mean()),
                    "Thực tế xảy ra": float(happened[mask].mean()),
                }
            )

    return pd.DataFrame(rows)


def _day_counts(codes, n_days, alert, truth, mask=None) -> np.ndarray:
    """(n_days, 3): hits, misses, false alarms theo từng ngày (tuỳ chọn: chỉ trong `mask`)."""

    counts = np.zeros((n_days, 3))

    for column, part in enumerate((alert & truth, ~alert & truth, alert & ~truth)):
        if mask is not None:
            part = part & mask

        counts[:, column] = np.bincount(
            codes, weights=part.astype(float), minlength=n_days
        )

    return counts


def _skill(sums: np.ndarray) -> tuple:
    """POD, FAR, CSI từ (..., 3) = hits, misses, false alarms."""

    hits, misses, false_alarms = sums[..., 0], sums[..., 1], sums[..., 2]

    with np.errstate(divide="ignore", invalid="ignore"):
        pod = np.where(hits + misses > 0, hits / (hits + misses), np.nan)
        far = np.where(
            hits + false_alarms > 0, false_alarms / (hits + false_alarms), np.nan
        )
        csi = np.where(
            hits + misses + false_alarms > 0,
            hits / (hits + misses + false_alarms),
            np.nan,
        )

    return pod, far, csi


def _band(values) -> tuple[float, float]:
    if values is None or np.all(np.isnan(values)):
        return np.nan, np.nan

    low, high = np.nanpercentile(values, [2.5, 97.5])

    return float(low), float(high)


def _bootstrap_days(data: pd.DataFrame, n_boot: int):
    """Mã ngày của từng giờ, số ngày và ma trận chỉ số ngày bootstrap (hoặc None)."""

    codes, _ = pd.factorize(data["target_datetime"].dt.floor("D"))
    n_days = int(codes.max()) + 1

    boot = None

    if n_boot > 0:
        boot = np.random.default_rng(RANDOM_STATE).integers(
            0, n_days, size=(n_boot, n_days)
        )

    return codes, n_days, boot


def event_metrics(
    data: pd.DataFrame,
    predictions: pd.DataFrame,
    label: str,
    n_boot: int,
    thresholds=None,
) -> pd.DataFrame:
    """AP, Brier skill, POD, FAR, CSI cho từng mức; CI bootstrap theo ngày.

    Cờ báo và tỷ lệ nền lấy từ cột trong `predictions`, nên dùng được cho cả
    dự báo ghép từ nhiều fold (mỗi fold một ngưỡng).
    """

    y = data["target_rain"].to_numpy()
    current = data["rain"].to_numpy()

    codes, n_days, boot = _bootstrap_days(data, n_boot)

    rows = []

    for level, edge in enumerate(LEVEL_EDGES):
        truth = y > edge
        probability = predictions[PROB_COLUMNS[level]].to_numpy()
        alert = predictions[ALERT_COLUMNS[level]].to_numpy().astype(bool)
        naive = current > edge

        counts_model = _day_counts(codes, n_days, alert, truth)
        counts_naive = _day_counts(codes, n_days, naive, truth)

        pod_m, far_m, csi_m = _skill(counts_model.sum(axis=0))
        pod_n, far_n, csi_n = _skill(counts_naive.sum(axis=0))

        csi_boot_m = csi_boot_n = diff_boot = None

        if boot is not None:
            csi_boot_m = _skill(counts_model[boot].sum(axis=1))[2]
            csi_boot_n = _skill(counts_naive[boot].sum(axis=1))[2]
            diff_boot = csi_boot_m - csi_boot_n

        base_rate = float(predictions[BASE_RATE_COLUMNS[level]].mean())
        brier = float(np.mean((probability - truth) ** 2))
        brier_ref = float(np.mean((base_rate - truth) ** 2))

        average_precision = (
            float(average_precision_score(truth, probability))
            if 0 < truth.sum() < len(truth)
            else np.nan
        )

        lo_m, hi_m = _band(csi_boot_m)
        lo_n, hi_n = _band(csi_boot_n)
        lo_d, hi_d = _band(diff_boot)

        common = {
            "Mức": f"Mưa > {edge:g} mm/giờ",
            "Số giờ thực tế": int(truth.sum()),
        }
        threshold = (
            float(thresholds[level]) if thresholds is not None else np.nan
        )

        rows.append(
            {
                **common, "Mô hình": label, "Ngưỡng báo": threshold,
                "AP": average_precision,
                "Brier skill": 1.0 - brier / brier_ref if brier_ref > 0 else np.nan,
                "POD": float(pod_m), "FAR": float(far_m),
                "CSI": float(csi_m), "CSI thấp": lo_m, "CSI cao": hi_m,
            }
        )
        rows.append(
            {
                **common, "Mô hình": BASELINE_NAME, "Ngưỡng báo": np.nan,
                "AP": np.nan, "Brier skill": np.nan,
                "POD": float(pod_n), "FAR": float(far_n),
                "CSI": float(csi_n), "CSI thấp": lo_n, "CSI cao": hi_n,
            }
        )
        rows.append(
            {
                **common, "Mô hình": "Chênh lệch CSI (mô hình - đoán đơn giản)",
                "Ngưỡng báo": np.nan, "AP": np.nan, "Brier skill": np.nan,
                "POD": np.nan, "FAR": np.nan,
                "CSI": float(csi_m - csi_n), "CSI thấp": lo_d, "CSI cao": hi_d,
            }
        )

    return pd.DataFrame(rows)


def stratified_metrics(
    data: pd.DataFrame,
    predictions: pd.DataFrame,
    label: str,
    n_boot: int,
) -> pd.DataFrame:
    """Tách từng mức thành KHỞI PHÁT (giờ này chưa vượt mức) và DUY TRÌ (đã vượt).

    "Đoán đơn giản" không bao giờ báo khởi phát (POD = 0 ở giai đoạn khởi phát)
    và luôn báo duy trì, nên bảng này cho thấy mô hình thắng ở đâu.
    """

    y = data["target_rain"].to_numpy()
    current = data["rain"].to_numpy()

    codes, n_days, boot = _bootstrap_days(data, n_boot)
    rows = []

    for level, edge in enumerate(LEVEL_EDGES):
        truth = y > edge
        alert = predictions[ALERT_COLUMNS[level]].to_numpy().astype(bool)
        naive = current > edge

        strata = (
            (f"Khởi phát (giờ này ≤ {edge:g})", current <= edge),
            (f"Duy trì (giờ này > {edge:g})", current > edge),
        )

        for stage_name, mask in strata:
            counts_model = _day_counts(codes, n_days, alert, truth, mask)
            counts_naive = _day_counts(codes, n_days, naive, truth, mask)

            pod_m, far_m, csi_m = _skill(counts_model.sum(axis=0))
            pod_n, far_n, csi_n = _skill(counts_naive.sum(axis=0))

            csi_boot_m = csi_boot_n = diff_boot = None

            if boot is not None:
                csi_boot_m = _skill(counts_model[boot].sum(axis=1))[2]
                csi_boot_n = _skill(counts_naive[boot].sum(axis=1))[2]
                diff_boot = csi_boot_m - csi_boot_n

            lo_m, hi_m = _band(csi_boot_m)
            lo_d, hi_d = _band(diff_boot)

            rows.append(
                {
                    "Mức": f"Mưa > {edge:g} mm/giờ",
                    "Giai đoạn": stage_name,
                    "Số giờ": int(mask.sum()),
                    "Số giờ thực tế": int((truth & mask).sum()),
                    "POD mô hình": float(pod_m),
                    "FAR mô hình": float(far_m),
                    "CSI mô hình": float(csi_m),
                    "CSI thấp": lo_m,
                    "CSI cao": hi_m,
                    "POD đoán đơn giản": float(pod_n),
                    "FAR đoán đơn giản": float(far_n),
                    "CSI đoán đơn giản": float(csi_n),
                    "Chênh CSI": float(csi_m - csi_n),
                    "Chênh thấp": lo_d,
                    "Chênh cao": hi_d,
                }
            )

    return pd.DataFrame(rows)


def end_to_end_confusion(
    data: pd.DataFrame, predictions: pd.DataFrame
) -> pd.DataFrame:
    """Ma trận nhầm lẫn 5 lớp (có cả 'không mưa') cho cả chuỗi dự báo."""

    names = ("không mưa",) + CLASS_NAMES
    y = data["target_rain"].to_numpy()

    true_index = np.where(y > WET_MM, rain_class(y), -1) + 1
    pred_index = predictions["pred_class"].to_numpy().astype(int) + 1

    matrix = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(matrix, (true_index, pred_index), 1)

    table = pd.DataFrame(matrix, index=names, columns=names)
    table.index.name = "thực tế \\ dự báo"

    return table


def build_forecast_report(
    data: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Bảng cho người dùng cuối: xác suất từng loại thay vì một nhãn cứng."""

    uncond = unconditional_class_probability(predictions)

    report = data[["grid_id", "target_datetime"]].copy()

    report["p_co_mua"] = predictions["p_wet"].to_numpy()

    for k, name in enumerate(CLASS_NAMES):
        report[f"p_mua_{name}"] = uncond[:, k]

    for index, edge in enumerate(CLASS_UPPER_EDGES):
        report[f"p_tren_{edge:g}mm"] = probability_above(predictions, index)

    report["loai_du_bao"] = predictions["pred_class_name"].to_numpy()
    report["luong_mua_ky_vong_mm_h"] = predictions[REPORT_AMOUNT_COLUMN].to_numpy()

    edge_a, edge_b = CLASS_UPPER_EDGES[1], CLASS_UPPER_EDGES[2]
    p_a = report[f"p_tren_{edge_a:g}mm"].to_numpy()
    p_b = report[f"p_tren_{edge_b:g}mm"].to_numpy()

    messages = []

    for p, label, pa, pb, amount in zip(
        report["p_co_mua"], report["loai_du_bao"], p_a, p_b,
        report["luong_mua_ky_vong_mm_h"],
    ):
        if label == "không mưa":
            messages.append(f"Khả năng có mưa {p:.0%}. Dự báo không mưa.")
        else:
            messages.append(
                f"Khả năng có mưa {p:.0%}, nhiều khả năng mưa {label}. "
                f"Xác suất mưa trên {edge_a:g} mm/giờ: {pa:.0%}, "
                f"trên {edge_b:g} mm/giờ: {pb:.0%}. "
                f"Lượng mưa kỳ vọng khoảng {amount:.1f} mm/giờ."
            )

    report["thong_diep"] = messages

    return report


def classification_tables(
    label: str, data: pd.DataFrame, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bài 1, bài 2 và ma trận nhầm lẫn bài 2 (dùng chung cho validation và pooled-cv)."""

    y = data["target_rain"].to_numpy()
    current = data["rain"].to_numpy()

    wet = (y > WET_MM).astype(int)
    labels = rain_class(y)
    wet_rows = wet == 1

    naive_wet = (current > WET_MM).astype(int)

    stage1 = pd.DataFrame(
        classification_rows(
            label, wet, predictions["pred_wet"].to_numpy(),
            [0, 1], ["Không mưa", "Có mưa"],
        )
        + classification_rows(
            BASELINE_NAME, wet, naive_wet, [0, 1], ["Không mưa", "Có mưa"]
        )
    )

    # Bài 2: chỉ giờ thực sự có mưa, bài 1 không can thiệp.
    class_pred = predictions["class_if_wet"].to_numpy()[wet_rows]

    naive_class = np.where(
        current[wet_rows] > WET_MM, rain_class(current[wet_rows]), 0
    )

    stage2 = pd.DataFrame(
        classification_rows(
            label, labels[wet_rows], class_pred,
            list(range(len(CLASS_NAMES))), list(CLASS_NAMES),
        )
        + classification_rows(
            BASELINE_NAME, labels[wet_rows], naive_class,
            list(range(len(CLASS_NAMES))), list(CLASS_NAMES),
        )
    )

    confusion = pd.crosstab(
        pd.Series(labels[wet_rows], name="thực tế").map(dict(enumerate(CLASS_NAMES))),
        pd.Series(class_pred, name="dự báo").map(dict(enumerate(CLASS_NAMES))),
    )

    return stage1, stage2, confusion


def evaluate(
    bundle: dict,
    data: pd.DataFrame,
    predictions: pd.DataFrame,
    n_boot: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, pd.DataFrame]:
    label = MODEL_LABELS[bundle["kind"]]

    y = data["target_rain"].to_numpy()
    current = data["rain"].to_numpy()

    wet = (y > WET_MM).astype(int)
    labels = rain_class(y)
    x = data[bundle["features"]].astype(float)

    stage1, stage2, confusion = classification_tables(label, data, predictions)

    wet_rows = wet == 1

    # ---- Bài 3: mỗi loại mưa, dùng đúng loại thật để đo riêng bài hồi quy ----
    rows = []

    for k, name in enumerate(CLASS_NAMES):
        mask = wet_rows & (labels == k)

        if not mask.any():
            continue

        rows.append(
            regression_row(
                label, f"Mưa {name}", y[mask],
                predict_regressor(bundle["stage3"][k], x[mask]),
                "biết đúng loại",
            )
        )
        rows.append(
            regression_row(
                label, f"Mưa {name}", y[mask],
                predict_shared(bundle, x[mask]),
                "hồi quy chung",
            )
        )

    stage3 = pd.DataFrame([r for r in rows if r])

    # ---- Tổng hợp 3 bước (dùng loại do mô hình tự đoán) ----------------------
    variants = [
        (VARIANT_ONE, "pred_amount_mm_h"),
        (VARIANT_HARD, "pred_amount_expected_mm_h"),
        (VARIANT_SOFT, "pred_amount_soft_mm_h"),
        (VARIANT_SHARED, "pred_amount_shared_soft_mm_h"),
        (VARIANT_TWEEDIE, "pred_amount_tweedie_mm_h"),
    ]

    rows = []

    for variant, column in variants:
        if column not in predictions:
            continue

        predicted = predictions[column].to_numpy()

        rows.append(regression_row(label, "Mọi giờ", y, predicted, variant))
        rows.append(
            regression_row(
                label, "Chỉ giờ có mưa thật", y[wet_rows],
                predicted[wet_rows], variant,
            )
        )

    rows.append(regression_row(BASELINE_NAME, "Mọi giờ", y, current, "-"))
    rows.append(
        regression_row(
            BASELINE_NAME, "Chỉ giờ có mưa thật", y[wet_rows],
            current[wet_rows], "-",
        )
    )

    return {
        "bai1": stage1,
        "bai2": stage2,
        "bai2_confusion": confusion,
        "bai3": stage3,
        "tong_hop": pd.DataFrame([r for r in rows if r]),
        "do_tin_cay": reliability_table(data, predictions),
        "su_kien": event_metrics(
            data, predictions, label, n_boot, bundle["alert_thresholds"]
        ),
        "khoi_phat": stratified_metrics(data, predictions, label, n_boot),
        "confusion_tong": end_to_end_confusion(data, predictions),
    }


def show(title: str, table: pd.DataFrame, note: str = "") -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

    if note:
        print(note + "\n")

    print(table.round(3).to_string(index=False))


def print_results(results: dict[str, pd.DataFrame], bundle: dict) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    show(
        "BÀI 1: CÓ MƯA HAY KHÔNG?",
        results["bai1"],
        "Precision: trong các lần báo, đúng bao nhiêu %. "
        "Recall: trong các giờ thật, bắt được bao nhiêu %.\n"
        "F1: gộp cả hai (1 là hoàn hảo). "
        f"Ngưỡng báo 'có mưa' = {bundle['threshold']:.2f}.",
    )
    show(
        "BÀI 2: NẾU CÓ MƯA, LOẠI MƯA NÀO? (chỉ tính giờ thật sự có mưa)",
        results["bai2"],
        "Nhẹ ≤ 2.5, vừa 2.5-5, to 5-15, rất to > 15 mm/giờ. "
        "Loại = mức cao nhất mà xác suất có điều kiện liên tiếp vượt ngưỡng riêng.",
    )
    show(
        "BÀI 3: LƯỢNG MƯA THEO TỪNG LOẠI (biết đúng loại, đo riêng bước hồi quy)",
        results["bai3"],
        "MAE/RMSE: sai số trung bình (mm/giờ), RMSE phạt nặng sai số lớn. "
        "R2: 1 là hoàn hảo, 0 là bằng đoán trung bình, âm là tệ hơn đoán trung bình.\n"
        "Trong một loại mưa, lượng mưa nằm trong khoảng hẹp nên R2 thường thấp. "
        "'hồi quy chung' là một mô hình cho mọi loại, đo trên từng loại.",
    )
    show(
        "TỔNG HỢP CẢ 3 BƯỚC (mô hình tự đoán có mưa -> loại -> lượng)",
        results["tong_hop"],
        "'hồi quy chung' = xác suất có mưa x lượng mưa kỳ vọng khi ướt (hiệu chỉnh Duan). "
        "'Tweedie' chỉ có với XGBoost.",
    )
    show(
        "XÁC SUẤT BÁO RA CÓ ĐÁNG TIN KHÔNG? (sau hiệu chỉnh)"
        if USE_CALIBRATION
        else "XÁC SUẤT BÁO RA CÓ ĐÁNG TIN KHÔNG? (chưa hiệu chỉnh)",
        results["do_tin_cay"],
        "Hai cột cuối gần nhau là tốt. 'Xác suất mô hình TB' cao hơn hẳn "
        "'Thực tế xảy ra' nghĩa là mô hình báo thừa. "
        "Các khoảng chỉ có vài chục giờ thì chưa kết luận được.",
    )
    show(
        "CHỈ SỐ SỰ KIỆN (ngưỡng báo chọn theo CSI out-of-fold trên train)",
        results["su_kien"],
        "POD: bắt được bao nhiêu % giờ thật. FAR: bao nhiêu % lần báo là báo sai. "
        "CSI = hits / (hits + bỏ sót + báo sai). "
        "CSI thấp/cao: khoảng 95% bootstrap theo ngày. "
        "Dòng 'Chênh lệch' có khoảng chứa 0 nghĩa là chưa chứng minh hơn đoán đơn giản.",
    )

    show(
        "KHỞI PHÁT vs DUY TRÌ (mô hình thắng 'đoán đơn giản' ở đâu?)",
        results["khoi_phat"],
        "Khởi phát: giờ này CHƯA vượt mức, giờ sau vượt (đoán đơn giản không bao giờ báo được, POD = 0). "
        "Duy trì: giờ này ĐÃ vượt mức (đoán đơn giản luôn báo 'tiếp tục'). "
        "Cột 'Chênh CSI' có khoảng chứa 0 là chưa phân biệt được với đoán đơn giản.",
    )

    print("\n" + "=" * 78)
    print("MA TRẬN NHẦM LẪN TỪ ĐẦU ĐẾN CUỐI (hàng = thực tế, cột = dự báo)")
    print("=" * 78)
    print(results["confusion_tong"].to_string())


def summarize(results_by_kind: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Một bảng gọn: mô hình x cách tính lượng mưa, trên mọi giờ."""

    rows = []
    first = next(iter(results_by_kind.values()))

    def pick(table, model, lop):
        found = table[(table["Mô hình"] == model) & (table["Lớp"] == lop)]

        return float(found.iloc[0]["F1"]) if len(found) else np.nan

    def amount(table, model, variant):
        found = table[
            (table["Mô hình"] == model)
            & (table["Cách tính"] == variant)
            & (table["Phạm vi"] == "Mọi giờ")
        ]

        return found.iloc[0] if len(found) else None

    for kind, results in results_by_kind.items():
        label = MODEL_LABELS[kind]

        for variant in ALL_VARIANTS:
            row = amount(results["tong_hop"], label, variant)

            if row is None:
                continue

            rows.append(
                {
                    "Mô hình": label,
                    "Cách tính lượng mưa": variant,
                    "F1 bài 1 (có mưa)": pick(results["bai1"], label, "Có mưa"),
                    "F1 bài 2 (TB các loại)": pick(
                        results["bai2"], label, "Trung bình các lớp"
                    ),
                    "MAE": row["MAE (mm/giờ)"],
                    "RMSE": row["RMSE (mm/giờ)"],
                    "R2": row["R2"],
                }
            )

    naive = amount(first["tong_hop"], BASELINE_NAME, "-")

    if naive is not None:
        rows.append(
            {
                "Mô hình": BASELINE_NAME,
                "Cách tính lượng mưa": "-",
                "F1 bài 1 (có mưa)": pick(first["bai1"], BASELINE_NAME, "Có mưa"),
                "F1 bài 2 (TB các loại)": pick(
                    first["bai2"], BASELINE_NAME, "Trung bình các lớp"
                ),
                "MAE": naive["MAE (mm/giờ)"],
                "RMSE": naive["RMSE (mm/giờ)"],
                "R2": naive["R2"],
            }
        )

    return pd.DataFrame(rows)


def pooled_blocked_cv(
    frame: pd.DataFrame,
    features: list[str],
    kind: str,
    quick: bool,
    n_folds: int,
    n_boot: int,
) -> dict[str, pd.DataFrame]:
    """Expanding-window CV trên nhiều năm (chỉ phần xác suất/loại mưa).

    Mỗi fold chỉ huấn luyện trên thời gian đứng trước validation. Các grid tại
    cùng timestamp luôn được giữ chung. Giai đoạn khởi tạo không có dự đoán
    OOF bị loại khỏi metric, không điền xác suất giả.
    """

    label = MODEL_LABELS[kind]
    timestamps = frame["target_datetime"].to_numpy()
    parts = []

    for fold, (fit_index, hold_index) in enumerate(
        expanding_time_splits(timestamps, n_folds), start=1
    ):
        print(
            f"\n##### Pooled CV {label}: fold {fold}/{n_folds} "
            f"(train={len(fit_index):,}, validation={len(hold_index):,}) #####"
        )
        bundle = fit_three_stage(
            frame.iloc[fit_index], features, quick, None, kind, amounts=False
        )
        fold_predictions = predict_three_stage(bundle, frame.iloc[hold_index])
        fold_predictions.index = frame.index[hold_index]
        parts.append(fold_predictions)

    if not parts:
        raise ValueError("Pooled expanding-window CV produced no predictions.")

    predictions = pd.concat(parts).sort_index()
    evaluated_frame = frame.loc[predictions.index].copy()
    predictions = predictions.reindex(evaluated_frame.index)

    stage1, stage2, _ = classification_tables(label, evaluated_frame, predictions)

    return {
        "bai1": stage1,
        "bai2": stage2,
        "su_kien": event_metrics(evaluated_frame, predictions, label, n_boot),
        "khoi_phat": stratified_metrics(evaluated_frame, predictions, label, n_boot),
    }

# ---------------------------------------------------------------------------
# Đọc dữ liệu đã preprocessing
# ---------------------------------------------------------------------------

def load_preprocessed_splits() -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Đọc train/validation/test CSV; không tạo lại feature hoặc chia lại dữ liệu."""

    splits: dict[str, pd.DataFrame] = {}

    for split_name, file_path in SPLIT_FILES.items():
        if not file_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {file_path}. "
                "Hãy chạy `python -m ml.preprocessing` trước."
            )

        frame = pd.read_csv(file_path)
        required = {"target_datetime", "grid_id", "target_rain", "rain"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{file_path.name} thiếu các cột bắt buộc: "
                f"{', '.join(sorted(missing))}"
            )

        frame["target_datetime"] = (
            pd.to_datetime(frame["target_datetime"], utc=True, errors="raise")
            .dt.tz_convert(LOCAL_TIMEZONE)
        )
        frame["target_rain"] = pd.to_numeric(
            frame["target_rain"], errors="raise"
        )
        frame["rain"] = pd.to_numeric(frame["rain"], errors="raise")
        frame["grid_id"] = frame["grid_id"].astype(str)

        if frame.empty:
            raise ValueError(f"Tập {split_name} không có dữ liệu: {file_path}")

        if frame[["target_datetime", "grid_id", "target_rain", "rain"]].isna().any().any():
            raise ValueError(
                f"Tập {split_name} có giá trị NULL ở cột thời gian/định danh/mục tiêu/mưa hiện tại."
            )

        # Chỉ lấy các cột số làm đầu vào. Loại metadata, timestamp và target
        # để tránh đưa định danh hoặc nhãn cần dự đoán vào feature.
        frame = frame.sort_values(
            ["target_datetime", "grid_id"]
        ).reset_index(drop=True)
        splits[split_name] = frame

    train_columns = splits["train"].columns
    features = [
        column
        for column in train_columns
        if column not in METADATA_COLUMNS
        and pd.api.types.is_numeric_dtype(splits["train"][column])
    ]

    if not features:
        raise ValueError("Không tìm thấy feature dạng số trong train.csv.")

    # Bảo đảm ba file có cùng schema feature và dữ liệu đầu vào đầy đủ.
    for split_name, frame in splits.items():
        missing_features = set(features) - set(frame.columns)
        if missing_features:
            raise ValueError(
                f"Tập {split_name} thiếu feature: "
                f"{', '.join(sorted(missing_features))}"
            )

        for column in features:
            frame[column] = pd.to_numeric(frame[column], errors="raise")

        if frame[features].isna().any().any():
            missing_counts = frame[features].isna().sum()
            missing_counts = missing_counts[missing_counts > 0]
            raise ValueError(
                f"Tập {split_name} có NULL trong feature:\n"
                f"{missing_counts.to_string()}"
            )

    if "rain" not in features:
        raise ValueError(
            "Feature `rain` không có trong CSV. Script cần lượng mưa hiện tại "
            "để tính baseline và các chỉ số sự kiện."
        )

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    if train["target_datetime"].max() >= validation["target_datetime"].min():
        raise ValueError("Train và validation bị chồng lấn thời gian.")
    if validation["target_datetime"].max() >= test["target_datetime"].min():
        raise ValueError("Validation và test bị chồng lấn thời gian.")

    print("\n========== PREPROCESSED DATASETS ==========")
    for split_name, frame in splits.items():
        print(
            f"{split_name.capitalize():12}: {len(frame):,} rows | "
            f"{frame['target_datetime'].min()} -> "
            f"{frame['target_datetime'].max()}"
        )
    print(f"Features: {len(features)}")
    print(f"Feature columns: {features}")

    return splits, features


# ---------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Ít cây, ít fold.")
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=None,
        help="0 = không tăng trọng số lớp hiếm (mặc định, xác suất sát thực tế "
        "nhất), 1 = cân bằng hoàn toàn (bắt được nhiều mưa to hơn nhưng làm "
        "xác suất báo thừa; hiệu chỉnh sẽ sửa phần lớn độ lệch này).",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Tắt hiệu chỉnh Platt (để so sánh bảng độ tin cậy).",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=None,
        help=f"Số lần bootstrap theo ngày cho CSI (mặc định {BOOTSTRAP_RESAMPLES}, "
        "0 = bỏ qua).",
    )
    parser.add_argument(
        "--pooled-cv",
        action="store_true",
        help="Thêm cross-validation theo khối tháng trên train+validation "
        "(chậm: mỗi fold huấn luyện lại cả chuỗi). Dùng để kết luận mức >15.",
    )
    parser.add_argument(
        "--pooled-folds", type=int, default=None,
        help="Số fold của pooled-cv (mặc định 5, --quick: 3).",
    )
    parser.add_argument(
        "--model",
        choices=("rf", "xgb", "both"),
        default="rf",
        help="Random Forest, XGBoost, hoặc cả hai (có bảng so sánh).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ngưỡng 'có mưa' cố định; mặc định chọn theo F1 out-of-fold.",
    )

    return parser.parse_args()


def main() -> None:
    global CLASS_WEIGHT_POWER, USE_CALIBRATION

    args = parse_args()

    if args.class_weight_power is not None:
        CLASS_WEIGHT_POWER = args.class_weight_power

    if args.no_calibration:
        USE_CALIBRATION = False

    n_boot = (
        args.bootstrap
        if args.bootstrap is not None
        else (100 if args.quick else BOOTSTRAP_RESAMPLES)
    )

    print(f"Trọng số lớp hiếm (lũy thừa): {CLASS_WEIGHT_POWER}")
    print(f"Hiệu chỉnh xác suất: {'bật' if USE_CALIBRATION else 'tắt'}")
    print(f"Dataset directory: {DATASET_DIR}")

    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Đọc đúng ba tập đã được preprocessing chia theo thời gian.
    splits, features = load_preprocessed_splits()
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    y_train = train["target_rain"].to_numpy(dtype=float)
    wet_train = y_train > WET_MM

    if not wet_train.any() or wet_train.all():
        raise ValueError(
            "Training data phải có cả giờ mưa và giờ không mưa."
        )

    print(f"\nTrain rainy-hour ratio: {wet_train.mean():.4f}")
    print(
        "Validation rainy-hour ratio: "
        f"{(validation['target_rain'] > WET_MM).mean():.4f}"
    )
    print(
        "Test rainy-hour ratio: "
        f"{(test['target_rain'] > WET_MM).mean():.4f}"
    )

    kinds = ("rf", "xgb") if args.model == "both" else (args.model,)
    validation_results_by_kind = {}
    test_results_by_kind = {}

    for kind in kinds:
        kind_dir = out_dir if kind == "rf" else out_dir / "xgb"
        kind_dir.mkdir(parents=True, exist_ok=True)

        # Fit chỉ trên train. Ngưỡng được chọn bằng OOF bên trong train.
        bundle = fit_three_stage(
            train, features, args.quick, args.threshold, kind
        )

        # Validation dùng để đánh giá trong giai đoạn phát triển.
        validation_predictions = predict_three_stage(bundle, validation)
        validation_results = evaluate(
            bundle, validation, validation_predictions, n_boot
        )
        validation_results_by_kind[kind] = validation_results

        print_results(validation_results, bundle)

        for name, table in validation_results.items():
            table.to_csv(
                kind_dir / f"validation_{name}.csv",
                index=name in ("bai2_confusion", "confusion_tong"),
            )

        validation_keep = validation[
            ["grid_id", "target_datetime", "target_rain", "rain"]
        ]
        validation_keep.join(validation_predictions).to_csv(
            kind_dir / "validation_predictions.csv", index=False
        )
        build_forecast_report(validation, validation_predictions).to_csv(
            kind_dir / "validation_forecast_report.csv", index=False
        )

        # Test chỉ được mở ở bước đánh giá cuối; không chọn threshold hay feature.
        test_predictions = predict_three_stage(bundle, test)
        test_results = evaluate(bundle, test, test_predictions, n_boot)
        test_results_by_kind[kind] = test_results

        print("\n" + "=" * 90)
        print(f"FINAL TEST RESULTS - {MODEL_LABELS[kind]}")
        print("=" * 90)
        print_results(test_results, bundle)

        for name, table in test_results.items():
            table.to_csv(
                kind_dir / f"test_{name}.csv",
                index=name in ("bai2_confusion", "confusion_tong"),
            )

        test_keep = test[["grid_id", "target_datetime", "target_rain", "rain"]]
        test_keep.join(test_predictions).to_csv(
            kind_dir / "test_predictions.csv", index=False
        )
        build_forecast_report(test, test_predictions).to_csv(
            kind_dir / "test_forecast_report.csv", index=False
        )

        with open(kind_dir / "thresholds.json", "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "cond_thresholds": [float(t) for t in bundle["cond_thresholds"]],
                    "alert_thresholds": [float(t) for t in bundle["alert_thresholds"]],
                    "levels_mm_h": list(LEVEL_EDGES),
                    "threshold_selection": "out-of-fold on training set only",
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )

        joblib.dump(bundle, kind_dir / f"{kind}_3stage_bundle.joblib")

        # Pooled CV chỉ dùng train + validation; tuyệt đối không đưa test vào.
        if args.pooled_cv:
            pooled_frame = pd.concat(
                [train, validation],
                ignore_index=True,
            ).sort_values("target_datetime").reset_index(drop=True)
            print(
                f"\nPooled CV trên {len(pooled_frame):,} giờ "
                "(train + validation; không sử dụng test)"
            )
            pooled = pooled_blocked_cv(
                pooled_frame,
                features,
                kind,
                args.quick,
                args.pooled_folds or (3 if args.quick else 5),
                n_boot,
            )

            show("POOLED CV: BÀI 1", pooled["bai1"])
            show("POOLED CV: BÀI 2", pooled["bai2"])
            show(
                "POOLED CV: CHỈ SỐ SỰ KIỆN",
                pooled["su_kien"],
                "Mỗi fold tự chọn ngưỡng trên phần train của fold đó.",
            )
            show("POOLED CV: KHỞI PHÁT vs DUY TRÌ", pooled["khoi_phat"])

            for name, table in pooled.items():
                table.to_csv(kind_dir / f"pooled_{name}.csv", index=False)

    # Bảng so sánh RF/XGBoost được tạo riêng cho validation và test.
    validation_comparison = summarize(validation_results_by_kind)
    validation_comparison.to_csv(
        out_dir / "validation_comparison.csv", index=False
    )
    show(
        "SO SÁNH VALIDATION",
        validation_comparison,
        "Validation phục vụ đánh giá trong quá trình phát triển mô hình.",
    )

    test_comparison = summarize(test_results_by_kind)
    test_comparison.to_csv(out_dir / "test_comparison.csv", index=False)
    show(
        "SO SÁNH FINAL TEST",
        test_comparison,
        "Kết quả test cuối cùng; không dùng tập này để điều chỉnh mô hình.",
    )

    print(f"\nĐã lưu kết quả vào: {out_dir}")


if __name__ == "__main__":
    main()
