from __future__ import annotations

import importlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.research.walk_forward import assert_chronological_partitions

CLASSES = ("BUY", "NO_TRADE", "SELL")


@dataclass(frozen=True)
class TrainingReport:
    artifact_dir: str
    rows: int
    train_rows: int
    meta_rows: int
    calibration_rows: int
    test_rows: int
    class_counts: dict[str, int]
    accuracy: float
    balanced_accuracy: float
    log_loss: float
    multiclass_brier: float
    threshold: float
    coverage: float
    accepted_precision: float | None
    temperature: float
    promoted: bool
    promotion_blockers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_model_features(table: pd.DataFrame, point: float) -> pd.DataFrame:
    """Create scale-aware features without absolute gold price levels."""
    result: dict[str, pd.Series] = {}
    for prefix in ("m15", "h1", "h4"):
        close = table["close"] if prefix == "m15" else table[f"{prefix}_close"]
        atr = table[f"{prefix}_atr_14"].replace(0, np.nan)
        result[f"{prefix}_ema20_50_atr"] = (
            table[f"{prefix}_ema_20"] - table[f"{prefix}_ema_50"]
        ) / atr
        result[f"{prefix}_ema50_200_atr"] = (
            table[f"{prefix}_ema_50"] - table[f"{prefix}_ema_200"]
        ) / atr
        result[f"{prefix}_close_ema20_atr"] = (close - table[f"{prefix}_ema_20"]) / atr
        result[f"{prefix}_macd_atr"] = table[f"{prefix}_macd"] / atr
        result[f"{prefix}_macd_hist_atr"] = table[f"{prefix}_macd_hist"] / atr
        result[f"{prefix}_slope_atr"] = table[f"{prefix}_ema_20_slope"] / atr
        result[f"{prefix}_support_distance_atr"] = (close - table[f"{prefix}_support_20"]) / atr
        result[f"{prefix}_resistance_distance_atr"] = (
            table[f"{prefix}_resistance_20"] - close
        ) / atr
        result[f"{prefix}_rsi"] = table[f"{prefix}_rsi_14"] / 100.0
    decision_time = pd.to_datetime(table["decision_time"], utc=True)
    hour_angle = 2 * np.pi * decision_time.dt.hour / 24.0
    weekday_angle = 2 * np.pi * decision_time.dt.dayofweek / 7.0
    result["hour_sin"] = pd.Series(np.sin(hour_angle), index=table.index)
    result["hour_cos"] = pd.Series(np.cos(hour_angle), index=table.index)
    result["weekday_sin"] = pd.Series(np.sin(weekday_angle), index=table.index)
    result["weekday_cos"] = pd.Series(np.cos(weekday_angle), index=table.index)
    result["spread_atr"] = table["spread"] * point / table["m15_atr_14"].replace(0, np.nan)
    result["tick_volume_log"] = np.log1p(table["tick_volume"].clip(lower=0))
    m15_atr = table["m15_atr_14"].replace(0, np.nan)
    candle_top = table[["open", "close"]].max(axis=1)
    candle_bottom = table[["open", "close"]].min(axis=1)
    result["m15_body_atr"] = (table["close"] - table["open"]) / m15_atr
    result["m15_range_atr"] = (table["high"] - table["low"]) / m15_atr
    result["m15_upper_wick_atr"] = (table["high"] - candle_top) / m15_atr
    result["m15_lower_wick_atr"] = (candle_bottom - table["low"]) / m15_atr
    for periods in (1, 4, 16):
        result[f"m15_change_{periods}_atr"] = table["close"].diff(periods) / m15_atr
    result["m15_rsi_slope_3"] = table["m15_rsi_14"].diff(3) / 100.0
    result["m15_macd_hist_change_3_atr"] = table["m15_macd_hist"].diff(3) / m15_atr
    result["m15_atr_ratio_20"] = m15_atr / m15_atr.rolling(20, min_periods=20).median()
    result["m15_atr_ratio_100"] = m15_atr / m15_atr.rolling(100, min_periods=50).median()
    volume_mean = table["tick_volume"].rolling(50, min_periods=20).mean()
    volume_std = table["tick_volume"].rolling(50, min_periods=20).std().replace(0, np.nan)
    result["tick_volume_z50"] = (table["tick_volume"] - volume_mean) / volume_std
    h4_trend = np.sign(table["h4_ema_20"] - table["h4_ema_50"])
    h1_trend = np.sign(table["h1_ema_20"] - table["h1_ema_50"])
    result["h4_h1_trend_agreement"] = pd.Series(h4_trend * h1_trend, index=table.index)
    return pd.DataFrame(result, index=table.index).replace([np.inf, -np.inf], np.nan)


class HybridTrainer:
    """XGBoost + LightGBM stacking with disjoint temperature calibration."""

    def __init__(self, artifact_root: Path, random_state: int = 42) -> None:
        self._artifact_root = artifact_root
        self._random_state = random_state

    def train(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        snapshot_id: str,
        gap: int = 24,
        threshold: float = 0.60,
    ) -> TrainingReport:
        valid = features.notna().all(axis=1) & labels.isin(CLASSES)
        x = features.loc[valid].reset_index(drop=True)
        y_text = labels.loc[valid].reset_index(drop=True)
        mapping = {name: index for index, name in enumerate(CLASSES)}
        y = y_text.map(mapping).to_numpy(dtype=int)
        if set(np.unique(y)) != set(range(len(CLASSES))):
            raise ValueError("training data must contain BUY, NO_TRADE, and SELL labels")

        slices = self._partitions(len(x), gap)
        x_train, y_train = x.iloc[slices["train"]], y[slices["train"]]
        x_meta, y_meta = x.iloc[slices["meta"]], y[slices["meta"]]
        x_cal, y_cal = x.iloc[slices["calibration"]], y[slices["calibration"]]
        x_test, y_test = x.iloc[slices["test"]], y[slices["test"]]

        xgboost = importlib.import_module("xgboost")
        lightgbm = importlib.import_module("lightgbm")
        linear_model = importlib.import_module("sklearn.linear_model")
        metrics = importlib.import_module("sklearn.metrics")
        class_weight = importlib.import_module("sklearn.utils.class_weight")
        scipy_optimize = importlib.import_module("scipy.optimize")
        joblib = importlib.import_module("joblib")

        weights = class_weight.compute_sample_weight(class_weight="balanced", y=y_train)
        xgb = xgboost.XGBClassifier(
            objective="multi:softprob",
            n_estimators=350,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_weight=5,
            reg_lambda=2.0,
            eval_metric="mlogloss",
            n_jobs=2,
            random_state=self._random_state,
        )
        lgbm = lightgbm.LGBMClassifier(
            objective="multiclass",
            n_estimators=350,
            max_depth=5,
            num_leaves=24,
            learning_rate=0.04,
            subsample=0.80,
            colsample_bytree=0.80,
            reg_lambda=2.0,
            n_jobs=2,
            random_state=self._random_state,
            verbosity=-1,
        )
        xgb.fit(x_train, y_train, sample_weight=weights)
        lgbm.fit(x_train, y_train, sample_weight=weights)

        meta_x = self._stack_inputs(xgb, lgbm, x_meta)
        stacker = linear_model.LogisticRegression(
            class_weight="balanced",
            max_iter=2_000,
            random_state=self._random_state,
        )
        stacker.fit(meta_x, y_meta)

        calibration_probabilities = stacker.predict_proba(self._stack_inputs(xgb, lgbm, x_cal))
        temperature_result = scipy_optimize.minimize_scalar(
            lambda value: self._negative_log_likelihood(
                self._temperature_scale(calibration_probabilities, float(value)), y_cal
            ),
            bounds=(0.25, 5.0),
            method="bounded",
        )
        temperature = float(temperature_result.x)
        probabilities = self._temperature_scale(
            stacker.predict_proba(self._stack_inputs(xgb, lgbm, x_test)),
            temperature,
        )
        predictions = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        accepted = confidence >= threshold

        artifact_dir = self._artifact_root / (
            f"{snapshot_id}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_challenger"
        )
        artifact_dir.mkdir(parents=True)
        joblib.dump(xgb, artifact_dir / "xgboost.joblib")
        joblib.dump(lgbm, artifact_dir / "lightgbm.joblib")
        joblib.dump(stacker, artifact_dir / "stacker.joblib")

        one_hot = np.eye(len(CLASSES))[y_test]
        report = TrainingReport(
            artifact_dir=str(artifact_dir),
            rows=len(x),
            train_rows=len(x_train),
            meta_rows=len(x_meta),
            calibration_rows=len(x_cal),
            test_rows=len(x_test),
            class_counts={name: int((y_text == name).sum()) for name in CLASSES},
            accuracy=round(float(metrics.accuracy_score(y_test, predictions)), 5),
            balanced_accuracy=round(float(metrics.balanced_accuracy_score(y_test, predictions)), 5),
            log_loss=round(float(metrics.log_loss(y_test, probabilities)), 5),
            multiclass_brier=round(
                float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))), 5
            ),
            threshold=threshold,
            coverage=round(float(accepted.mean()), 5),
            accepted_precision=(
                round(float((predictions[accepted] == y_test[accepted]).mean()), 5)
                if accepted.any()
                else None
            ),
            temperature=round(temperature, 5),
            promoted=False,
            promotion_blockers=(
                "requires a cost-aware model-signal backtest",
                "requires sustained real-time paper trading",
            ),
        )
        metadata = {
            "report": report.to_dict(),
            "classes": CLASSES,
            "features": list(x.columns),
            "temperature": temperature,
            "snapshot_id": snapshot_id,
        }
        (artifact_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return report

    @staticmethod
    def _partitions(size: int, gap: int) -> dict[str, np.ndarray]:
        train_end = int(size * 0.55)
        meta_start, meta_end = train_end + gap, int(size * 0.72)
        cal_start, cal_end = meta_end + gap, int(size * 0.84)
        test_start = cal_end + gap
        partitions = {
            "train": np.arange(0, train_end),
            "meta": np.arange(meta_start, meta_end),
            "calibration": np.arange(cal_start, cal_end),
            "test": np.arange(test_start, size),
        }
        if any(len(value) < 100 for value in partitions.values()):
            raise ValueError("not enough samples for disjoint train/meta/calibration/test sets")
        assert_chronological_partitions(partitions, minimum_gap=gap)
        return partitions

    @staticmethod
    def _stack_inputs(first: Any, second: Any, features: pd.DataFrame) -> np.ndarray:
        return np.asarray(
            np.hstack((first.predict_proba(features), second.predict_proba(features))),
            dtype=float,
        )

    @staticmethod
    def _temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
        logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
        logits -= logits.max(axis=1, keepdims=True)
        exponent = np.exp(logits)
        return np.asarray(exponent / exponent.sum(axis=1, keepdims=True), dtype=float)

    @staticmethod
    def _negative_log_likelihood(probabilities: np.ndarray, labels: np.ndarray) -> float:
        selected = probabilities[np.arange(len(labels)), labels]
        return float(-np.log(np.clip(selected, 1e-12, 1.0)).mean())
