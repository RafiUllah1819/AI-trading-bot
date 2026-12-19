from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from goldbot.phase3.model_diagnostics import (
    calibration_table,
    drift_report,
    normalized_feature_importance,
)
from goldbot.research.evaluation import moving_block_bootstrap_intervals
from goldbot.research.walk_forward import purged_event_walk_forward


class BinaryEstimator(Protocol):
    def fit(self, x: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> Any: ...
    def predict_proba(self, x: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class CandidatePanel:
    features: pd.DataFrame
    outcome: pd.Series
    result_r: pd.Series
    sample_time: pd.Series
    event_end_time: pd.Series
    outcome_kind: pd.Series
    direction: pd.Series


def _expected_calibration_error(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    total = len(y)
    value = 0.0
    for lower in np.linspace(0.0, 1.0, bins, endpoint=False):
        upper = lower + 1.0 / bins
        mask = (probability >= lower) & (probability < upper if upper < 1 else probability <= upper)
        if mask.any():
            value += float(mask.mean()) * abs(
                float(y[mask].mean()) - float(probability[mask].mean())
            )
    return value if total else 0.0


def _platt_calibrate(raw: np.ndarray, y: np.ndarray) -> tuple[Any, np.ndarray]:
    linear = importlib.import_module("sklearn.linear_model")
    calibrator = linear.LogisticRegression(max_iter=2_000, random_state=42)
    clipped = np.clip(raw, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    calibrator.fit(logits, y)
    return calibrator, logits


def _apply_calibrator(calibrator: Any, raw: np.ndarray) -> np.ndarray:
    clipped = np.clip(raw, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    result: np.ndarray = calibrator.predict_proba(logits)[:, 1]
    return result


def _performance(values: np.ndarray) -> dict[str, Any]:
    gains = float(values[values > 0].sum()) if len(values) else 0.0
    losses = abs(float(values[values < 0].sum())) if len(values) else 0.0
    equity = np.concatenate(([0.0], values.cumsum())) if len(values) else np.array([0.0])
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": len(values),
        "expectancy_r": round(float(values.mean()), 6) if len(values) else None,
        "profit_factor": round(gains / losses, 6) if losses else None,
        "maximum_drawdown_r": round(float(drawdown.max()), 6),
        "win_rate": round(float((values > 0).mean()), 6) if len(values) else None,
        "confidence_intervals": moving_block_bootstrap_intervals(values),
    }


def _non_overlapping_mask(
    eligible: np.ndarray,
    probabilities: np.ndarray,
    sample_times: pd.Series,
    event_end_times: pd.Series,
) -> np.ndarray:
    selected = np.zeros(len(eligible), dtype=bool)
    samples = pd.to_datetime(sample_times, utc=True)
    ends = pd.to_datetime(event_end_times, utc=True)
    active_until: pd.Timestamp | None = None
    for timestamp in samples.drop_duplicates():
        candidates = np.flatnonzero(eligible & (samples == timestamp).to_numpy())
        if not len(candidates):
            continue
        if active_until is not None and timestamp < active_until:
            continue
        best = int(candidates[np.argmax(probabilities[candidates])])
        selected[best] = True
        active_until = pd.Timestamp(ends.iloc[best])
    return selected


class CandidateQualityExperiment:
    """Purged development-only comparison. It never promotes or executes a model."""

    def __init__(self, artifact_root: Path, random_state: int = 42) -> None:
        self._artifact_root = artifact_root
        self._random_state = random_state

    def evaluate(
        self,
        panel: CandidatePanel,
        *,
        snapshot_id: str,
        minimum_train: int = 300,
        calibration_size: int = 100,
        test_size: int = 100,
        embargo_size: int = 24,
        acceptance_threshold: float = 0.55,
        supplemental_diagnostics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        valid = (
            panel.features.notna().all(axis=1)
            & panel.outcome.isin((0, 1))
            & panel.result_r.notna()
            & pd.to_datetime(panel.event_end_time, utc=True).notna()
        )
        x = panel.features.loc[valid].reset_index(drop=True)
        y = panel.outcome.loc[valid].astype(int).reset_index(drop=True)
        result_r = panel.result_r.loc[valid].astype(float).reset_index(drop=True)
        samples = panel.sample_time.loc[valid].reset_index(drop=True)
        ends = panel.event_end_time.loc[valid].reset_index(drop=True)
        kinds = panel.outcome_kind.loc[valid].reset_index(drop=True)
        directions = panel.direction.loc[valid].reset_index(drop=True)
        folds = purged_event_walk_forward(
            samples,
            ends,
            minimum_train=minimum_train,
            calibration_size=calibration_size,
            test_size=test_size,
            embargo_size=embargo_size,
        )
        predictions: dict[str, list[float]] = {
            name: [] for name in ("logistic", "xgboost", "lightgbm")
        }
        actual: list[int] = []
        returns: list[float] = []
        outcome_kinds: list[str] = []
        test_strategies: list[str] = []
        test_directions: list[str] = []
        test_times: list[str] = []
        test_end_times: list[str] = []
        feature_importance: dict[str, list[list[dict[str, Any]]]] = {
            name: [] for name in predictions
        }
        fold_reports: list[dict[str, Any]] = []
        metrics_module = importlib.import_module("sklearn.metrics")
        strategy_columns = [
            str(column) for column in x.columns if str(column).startswith("strategy_")
        ]
        for fold_number, fold in enumerate(folds):
            models = self._models()
            fold_probabilities: dict[str, np.ndarray] = {}
            y_train = y.iloc[fold.train].to_numpy()
            weights_module = importlib.import_module("sklearn.utils.class_weight")
            weights = weights_module.compute_sample_weight(class_weight="balanced", y=y_train)
            if len(np.unique(y_train)) < 2 or len(np.unique(y.iloc[fold.calibration])) < 2:
                raise ValueError("every training and calibration fold must contain both outcomes")
            for name, model in models.items():
                model.fit(x.iloc[fold.train], y_train, sample_weight=weights)
                raw_cal = model.predict_proba(x.iloc[fold.calibration])[:, 1]
                calibrator, _ = _platt_calibrate(raw_cal, y.iloc[fold.calibration].to_numpy())
                raw_test = model.predict_proba(x.iloc[fold.test])[:, 1]
                probability = _apply_calibrator(calibrator, raw_test)
                predictions[name].extend(probability.tolist())
                fold_probabilities[name] = probability
                feature_importance[name].append(
                    normalized_feature_importance(model, list(x.columns))
                )
            fold_y = y.iloc[fold.test].to_numpy()
            actual.extend(fold_y.tolist())
            returns.extend(result_r.iloc[fold.test].tolist())
            outcome_kinds.extend(kinds.iloc[fold.test].astype(str).tolist())
            test_strategies.extend(self._strategy_labels(x.iloc[fold.test], strategy_columns))
            test_directions.extend(directions.iloc[fold.test].astype(str).tolist())
            test_times.extend(samples.iloc[fold.test].astype(str).tolist())
            test_end_times.extend(ends.iloc[fold.test].astype(str).tolist())
            fold_reports.append(
                {
                    "fold": fold_number,
                    "train_rows_after_event_purge": len(fold.train),
                    "calibration_rows_after_event_purge": len(fold.calibration),
                    "test_rows": len(fold.test),
                    "test_start": pd.Timestamp(samples.iloc[fold.test[0]]).isoformat(),
                    "test_end": pd.Timestamp(samples.iloc[fold.test[-1]]).isoformat(),
                    "base_rate": round(float(fold_y.mean()), 6),
                    "feature_drift": drift_report(x.iloc[fold.train], x.iloc[fold.test]),
                    "models": {
                        name: {
                            "brier": round(
                                float(metrics_module.brier_score_loss(fold_y, probability)),
                                6,
                            ),
                            "log_loss": round(
                                float(metrics_module.log_loss(fold_y, probability)),
                                6,
                            ),
                            "calibration": calibration_table(fold_y, probability),
                        }
                        for name, probability in fold_probabilities.items()
                    },
                }
            )
        y_array = np.asarray(actual, dtype=int)
        returns_array = np.asarray(returns, dtype=float)
        kind_array = np.asarray(outcome_kinds, dtype=str)
        strategy_array = np.asarray(test_strategies, dtype=str)
        test_time_series = pd.Series(pd.to_datetime(test_times, utc=True))
        test_end_series = pd.Series(pd.to_datetime(test_end_times, utc=True))
        overlap_frame = pd.DataFrame(
            {
                "time": test_times,
                "strategy": test_strategies,
                "direction": test_directions,
            }
        )
        model_reports: dict[str, dict[str, Any]] = {}
        probability_arrays = {key: np.asarray(value) for key, value in predictions.items()}
        for name, probability in probability_arrays.items():
            candidate_accepted = probability >= acceptance_threshold
            accepted = _non_overlapping_mask(
                candidate_accepted,
                probability,
                test_time_series,
                test_end_series,
            )
            accepted_returns = returns_array[accepted]
            rejected_returns = returns_array[~candidate_accepted]
            model_reports[name] = {
                "brier": round(float(metrics_module.brier_score_loss(y_array, probability)), 6),
                "log_loss": round(float(metrics_module.log_loss(y_array, probability)), 6),
                "roc_auc": round(float(metrics_module.roc_auc_score(y_array, probability)), 6)
                if len(np.unique(y_array)) == 2
                else None,
                "expected_calibration_error": round(
                    _expected_calibration_error(y_array, probability), 6
                ),
                "candidate_threshold_passes": int(candidate_accepted.sum()),
                "accepted": int(accepted.sum()),
                "accepted_performance": _performance(accepted_returns),
                "rejected_performance": _performance(rejected_returns),
                "calibration": calibration_table(y_array, probability),
                "feature_importance": self._mean_feature_importance(feature_importance[name]),
                "shap_status": (
                    "not run: native attribution is reported; SHAP remains optional "
                    "and is not used for selection"
                ),
                "performance_by_strategy": {
                    strategy: {
                        "all_candidates": _performance(returns_array[strategy_array == strategy]),
                        "accepted_candidates": _performance(
                            returns_array[(strategy_array == strategy) & accepted]
                        ),
                    }
                    for strategy in sorted(set(strategy_array))
                },
            }
        stacked = np.column_stack(list(probability_arrays.values()))
        ensemble = stacked.mean(axis=1)
        uncertainty = stacked.std(axis=1, ddof=1)
        conservative = ensemble - 1.96 * uncertainty
        ensemble_candidate_accepted = (ensemble >= acceptance_threshold) & (conservative >= 0.50)
        accepted = _non_overlapping_mask(
            ensemble_candidate_accepted,
            ensemble,
            test_time_series,
            test_end_series,
        )
        accepted_returns = returns_array[accepted]
        report: dict[str, Any] = {
            "schema_version": 1,
            "scope": (
                "development walk-forward only; Phase 2 final period excluded from fresh testing"
            ),
            "snapshot_id": snapshot_id,
            "rows": len(x),
            "test_observations": len(y_array),
            "outcome_definition": (
                "next-bar corrected-v2 execution; TARGET, STOP/GAP, and TIME_EXIT are retained"
            ),
            "outcomes": {
                kind: {
                    "count": int((kind_array == kind).sum()),
                    "mean_result_r": round(float(returns_array[kind_array == kind].mean()), 6),
                }
                for kind in sorted(set(kind_array))
            },
            "folds": fold_reports,
            "no_ml_baseline": {
                "accepted": len(returns_array),
                "outcome_rate": round(float(y_array.mean()), 6),
                "performance": _performance(returns_array),
            },
            "models": model_reports,
            "ensemble": {
                "candidate_threshold_passes": int(ensemble_candidate_accepted.sum()),
                "accepted": int(accepted.sum()),
                "accepted_performance": _performance(accepted_returns),
                "rejected_performance": _performance(returns_array[~ensemble_candidate_accepted]),
                "mean_probability": round(float(ensemble.mean()), 6),
                "mean_model_disagreement": round(float(uncertainty.mean()), 6),
                "pairwise_probability_correlation": pd.DataFrame(probability_arrays)
                .corr()
                .round(6)
                .to_dict(),
            },
            "strategy_overlap": {
                "decision_times_with_multiple_candidates": int(
                    (overlap_frame.groupby("time").size() > 1).sum()
                ),
                "decision_times_with_direction_conflict": int(
                    (overlap_frame.groupby("time")["direction"].nunique() > 1).sum()
                ),
                "candidate_pairs": (
                    overlap_frame.groupby("time")["strategy"]
                    .apply(lambda values: " + ".join(sorted(values)))
                    .value_counts()
                    .to_dict()
                ),
            },
            "complexity_assessment": self._complexity_assessment(model_reports),
            "supplemental_diagnostics": supplemental_diagnostics or {},
            "status": "INCONCLUSIVE",
            "promoted": False,
            "blockers": [
                "development-fold evidence cannot promote a model",
                "a new, untouched future evaluation period is required",
                "sustained event-driven paper observation is required",
            ],
        }
        encoded = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
        version = hashlib.sha256(encoded).hexdigest()[:16]
        report["model_version"] = f"phase3-candidate-quality-{version}"
        destination = self._artifact_root / snapshot_id / f"{version}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            existing = json.loads(destination.read_text(encoding="utf-8"))
            if existing != report:
                raise RuntimeError("immutable Phase 3 artifact collision")
        else:
            destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["artifact"] = str(destination)
        return report

    @staticmethod
    def _strategy_labels(frame: pd.DataFrame, columns: list[str]) -> list[str]:
        labels: list[str] = []
        for _, row in frame[columns].iterrows():
            active = [column.removeprefix("strategy_") for column in columns if row[column] > 0]
            labels.append(active[0] if active else "UNKNOWN")
        return labels

    @staticmethod
    def _mean_feature_importance(
        folds: list[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        values: dict[str, list[float]] = {}
        methods: dict[str, str] = {}
        for fold in folds:
            for item in fold:
                feature = str(item["feature"])
                values.setdefault(feature, []).append(float(item["importance"]))
                methods[feature] = str(item["method"])
        return sorted(
            (
                {
                    "feature": feature,
                    "mean_importance": round(float(np.mean(scores)), 8),
                    "method": methods[feature],
                    "folds_present": len(scores),
                }
                for feature, scores in values.items()
            ),
            key=lambda item: float(str(item["mean_importance"])),
            reverse=True,
        )[:20]

    @staticmethod
    def _complexity_assessment(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
        logistic = models["logistic"]
        trees = [models["xgboost"], models["lightgbm"]]
        simpler_better = all(
            float(logistic["brier"]) < float(tree["brier"])
            and float(logistic["log_loss"]) < float(tree["log_loss"])
            for tree in trees
        )
        return {
            "measured": (
                "logistic has lower Brier and log loss than both tree models"
                if simpler_better
                else "logistic does not dominate both tree models on calibration loss"
            ),
            "decision": (
                "retain logistic as the simplest challenger; do not auto-ensemble"
                if simpler_better
                else "no model is selected; independent evidence remains insufficient"
            ),
            "hypotheses_not_established": [
                "tree-model overfitting",
                "regime non-stationarity",
                "insufficient candidate sample per nonlinear interaction",
            ],
        }

    def _models(self) -> dict[str, BinaryEstimator]:
        linear = importlib.import_module("sklearn.linear_model")
        xgboost = importlib.import_module("xgboost")
        lightgbm = importlib.import_module("lightgbm")
        return {
            "logistic": linear.LogisticRegression(max_iter=2_000, random_state=self._random_state),
            "xgboost": xgboost.XGBClassifier(
                objective="binary:logistic",
                n_estimators=160,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                n_jobs=2,
                random_state=self._random_state,
            ),
            "lightgbm": lightgbm.LGBMClassifier(
                objective="binary",
                n_estimators=160,
                max_depth=4,
                num_leaves=16,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                verbosity=-1,
                n_jobs=2,
                random_state=self._random_state,
            ),
        }
