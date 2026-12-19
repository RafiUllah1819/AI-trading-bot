from __future__ import annotations

import importlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.backtest.engine import RuleBacktester
from goldbot.domain import Decision
from goldbot.ml.training import HybridTrainer, make_model_features
from goldbot.research.walk_forward import assert_chronological_partitions


@dataclass(frozen=True)
class DirectionQualityReport:
    direction: str
    active: bool
    blocker: str | None
    candidates: int
    train_rows: int
    meta_rows: int
    calibration_rows: int
    test_rows: int
    test_base_rate: float | None
    roc_auc: float | None
    log_loss: float | None
    brier: float | None
    threshold: float | None
    accepted: int
    accepted_precision: float | None
    accepted_expectancy_r: float | None


@dataclass(frozen=True)
class CandidateQualityReport:
    artifact_dir: str
    research_rows: int
    total_candidates: int
    direction_reports: tuple[DirectionQualityReport, ...]
    accepted_test_trades: int
    wins: int
    losses: int
    win_rate: float
    expectancy_r: float | None
    profit_factor: float | None
    total_r: float
    maximum_drawdown_r: float
    backtest_gate_passed: bool
    promoted: bool
    blockers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InsufficientCandidateData(ValueError):
    pass


def build_candidate_events(table: pd.DataFrame, engine: RuleBacktester) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for signal_row in range(len(table) - 2):
        direction = engine.candidate(table.iloc[signal_row])
        if direction is None:
            continue
        trade, exit_row = engine.simulate(table, signal_row, direction)
        rows.append(
            {
                "signal_row": signal_row,
                "exit_row": exit_row,
                "direction": direction.value,
                "target_hit": int(trade.reason == "TARGET"),
                "result_r": trade.result_r,
                "signal_time": trade.signal_time,
            }
        )
    if not rows:
        raise ValueError("technical rules generated no candidate events")
    return pd.DataFrame(rows)


class CandidateQualityTrainer:
    """Separate BUY/SELL quality ensembles evaluated on one common untouched period."""

    def __init__(self, artifact_root: Path, random_state: int = 42) -> None:
        self._artifact_root = artifact_root
        self._random_state = random_state

    def train(
        self,
        table: pd.DataFrame,
        point: float,
        snapshot_id: str,
        reward_risk: float = 1.5,
        max_spread_points: int = 80,
        gap_bars: int = 24,
    ) -> CandidateQualityReport:
        engine = RuleBacktester(
            point=point,
            reward_risk=reward_risk,
            max_spread_points=max_spread_points,
        )
        events = build_candidate_events(table, engine)
        features = make_model_features(table, point)
        boundaries = self._boundaries(len(table), gap_bars)
        artifact_dir = self._artifact_root / (
            f"{snapshot_id}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_candidate_quality"
        )
        artifact_dir.mkdir(parents=True)

        accepted_test: list[dict[str, Any]] = []
        reports: list[DirectionQualityReport] = []
        model_metadata: dict[str, Any] = {}
        for direction in (Decision.BUY, Decision.SELL):
            try:
                report, accepted, metadata = self._train_direction(
                    direction,
                    events,
                    features,
                    boundaries,
                    artifact_dir,
                )
            except InsufficientCandidateData as exc:
                report = self._inactive_report(direction, events, boundaries, str(exc))
                accepted = []
                metadata = {"active": False, "blocker": str(exc)}
            reports.append(report)
            accepted_test.extend(accepted)
            model_metadata[direction.value] = metadata

        selected = self._non_overlapping(accepted_test)
        results = np.array([float(item["result_r"]) for item in selected], dtype=float)
        wins = int((results > 0).sum()) if len(results) else 0
        losses = int((results < 0).sum()) if len(results) else 0
        gains = float(results[results > 0].sum()) if wins else 0.0
        losses_total = abs(float(results[results < 0].sum())) if losses else 0.0
        equity = np.concatenate(([0.0], results.cumsum())) if len(results) else np.array([0.0])
        drawdown = np.maximum.accumulate(equity) - equity
        expectancy = float(results.mean()) if len(results) else None
        profit_factor = gains / losses_total if losses_total else None
        gate_passed = bool(
            len(results) >= 50
            and expectancy is not None
            and expectancy > 0.05
            and profit_factor is not None
            and profit_factor > 1.10
            and float(drawdown.max()) <= 15.0
        )
        blockers: list[str] = []
        if not gate_passed:
            blockers.append("candidate model did not pass the cost-aware holdout gate")
        inactive = [report.direction for report in reports if not report.active]
        if inactive:
            blockers.append(
                "inactive directions due to insufficient recent holdout candidates: "
                + ", ".join(inactive)
            )
        blockers.append("sustained real-time paper trading is still required")

        final_report = CandidateQualityReport(
            artifact_dir=str(artifact_dir),
            research_rows=len(table),
            total_candidates=len(events),
            direction_reports=tuple(reports),
            accepted_test_trades=len(results),
            wins=wins,
            losses=losses,
            win_rate=round(wins / len(results), 5) if len(results) else 0.0,
            expectancy_r=round(expectancy, 5) if expectancy is not None else None,
            profit_factor=round(profit_factor, 5) if profit_factor is not None else None,
            total_r=round(float(results.sum()), 5) if len(results) else 0.0,
            maximum_drawdown_r=round(float(drawdown.max()), 5),
            backtest_gate_passed=gate_passed,
            promoted=False,
            blockers=tuple(blockers),
        )
        metadata = {
            "report": final_report.to_dict(),
            "snapshot_id": snapshot_id,
            "features": list(features.columns),
            "models": model_metadata,
        }
        (artifact_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return final_report

    def _train_direction(
        self,
        direction: Decision,
        events: pd.DataFrame,
        features: pd.DataFrame,
        boundaries: dict[str, tuple[int, int]],
        artifact_dir: Path,
    ) -> tuple[DirectionQualityReport, list[dict[str, Any]], dict[str, Any]]:
        subset = events.loc[events["direction"] == direction.value].copy()
        partitions: dict[str, pd.DataFrame] = {}
        for name, (start, end) in boundaries.items():
            partitions[name] = subset.loc[
                (subset["signal_row"] >= start) & (subset["signal_row"] < end)
            ].copy()
        if any(len(frame) < 75 for frame in partitions.values()):
            raise InsufficientCandidateData(
                f"insufficient {direction.value} candidates in a chronological partition"
            )

        xgboost = importlib.import_module("xgboost")
        lightgbm = importlib.import_module("lightgbm")
        linear_model = importlib.import_module("sklearn.linear_model")
        metrics = importlib.import_module("sklearn.metrics")
        class_weight = importlib.import_module("sklearn.utils.class_weight")
        scipy_optimize = importlib.import_module("scipy.optimize")
        joblib = importlib.import_module("joblib")

        x: dict[str, pd.DataFrame] = {}
        y: dict[str, np.ndarray] = {}
        for name, frame in partitions.items():
            row_ids = frame["signal_row"].to_numpy(dtype=int)
            x[name] = features.iloc[row_ids].reset_index(drop=True)
            y[name] = frame["target_hit"].to_numpy(dtype=int)
            if set(np.unique(y[name])) != {0, 1}:
                raise ValueError(f"{direction.value} {name} partition lacks both outcomes")

        weights = class_weight.compute_sample_weight(class_weight="balanced", y=y["train"])
        xgb = xgboost.XGBClassifier(
            objective="binary:logistic",
            n_estimators=300,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_weight=5,
            reg_lambda=2.0,
            eval_metric="logloss",
            n_jobs=2,
            random_state=self._random_state,
        )
        lgbm = lightgbm.LGBMClassifier(
            objective="binary",
            n_estimators=300,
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
        xgb.fit(x["train"], y["train"], sample_weight=weights)
        lgbm.fit(x["train"], y["train"], sample_weight=weights)
        stacker = linear_model.LogisticRegression(
            class_weight="balanced", max_iter=2_000, random_state=self._random_state
        )
        stacker.fit(self._stack_inputs(xgb, lgbm, x["meta"]), y["meta"])

        calibration_raw = stacker.predict_proba(self._stack_inputs(xgb, lgbm, x["calibration"]))
        temperature_result = scipy_optimize.minimize_scalar(
            lambda value: HybridTrainer._negative_log_likelihood(
                HybridTrainer._temperature_scale(calibration_raw, float(value)),
                y["calibration"],
            ),
            bounds=(0.25, 5.0),
            method="bounded",
        )
        temperature = float(temperature_result.x)
        calibration_probability = HybridTrainer._temperature_scale(calibration_raw, temperature)[
            :, 1
        ]
        calibration_results = partitions["calibration"]["result_r"].to_numpy(dtype=float)
        threshold = self._select_threshold(calibration_probability, calibration_results)

        test_probability = HybridTrainer._temperature_scale(
            stacker.predict_proba(self._stack_inputs(xgb, lgbm, x["test"])), temperature
        )[:, 1]
        test_events = partitions["test"].copy()
        test_events["probability"] = test_probability
        accepted_frame = test_events.loc[test_events["probability"] >= threshold]
        accepted = [
            {str(key): value for key, value in record.items()}
            for record in accepted_frame.to_dict(orient="records")
        ]
        accepted_results = accepted_frame["result_r"].to_numpy(dtype=float)

        prefix = direction.value.lower()
        joblib.dump(xgb, artifact_dir / f"{prefix}_xgboost.joblib")
        joblib.dump(lgbm, artifact_dir / f"{prefix}_lightgbm.joblib")
        joblib.dump(stacker, artifact_dir / f"{prefix}_stacker.joblib")

        report = DirectionQualityReport(
            direction=direction.value,
            active=True,
            blocker=None,
            candidates=len(subset),
            train_rows=len(partitions["train"]),
            meta_rows=len(partitions["meta"]),
            calibration_rows=len(partitions["calibration"]),
            test_rows=len(partitions["test"]),
            test_base_rate=round(float(y["test"].mean()), 5),
            roc_auc=round(float(metrics.roc_auc_score(y["test"], test_probability)), 5),
            log_loss=round(float(metrics.log_loss(y["test"], test_probability)), 5),
            brier=round(float(np.mean((test_probability - y["test"]) ** 2)), 5),
            threshold=round(threshold, 5),
            accepted=len(accepted_frame),
            accepted_precision=(
                round(float(accepted_frame["target_hit"].mean()), 5)
                if len(accepted_frame)
                else None
            ),
            accepted_expectancy_r=(
                round(float(accepted_results.mean()), 5) if len(accepted_results) else None
            ),
        )
        metadata = {"temperature": temperature, "threshold": threshold}
        return report, accepted, metadata

    @staticmethod
    def _inactive_report(
        direction: Decision,
        events: pd.DataFrame,
        boundaries: dict[str, tuple[int, int]],
        blocker: str,
    ) -> DirectionQualityReport:
        subset = events.loc[events["direction"] == direction.value]
        counts = {
            name: int(((subset["signal_row"] >= start) & (subset["signal_row"] < end)).sum())
            for name, (start, end) in boundaries.items()
        }
        return DirectionQualityReport(
            direction=direction.value,
            active=False,
            blocker=blocker,
            candidates=len(subset),
            train_rows=counts["train"],
            meta_rows=counts["meta"],
            calibration_rows=counts["calibration"],
            test_rows=counts["test"],
            test_base_rate=None,
            roc_auc=None,
            log_loss=None,
            brier=None,
            threshold=None,
            accepted=0,
            accepted_precision=None,
            accepted_expectancy_r=None,
        )

    @staticmethod
    def _boundaries(size: int, gap: int) -> dict[str, tuple[int, int]]:
        train_end = int(size * 0.55)
        meta_start, meta_end = train_end + gap, int(size * 0.72)
        cal_start, cal_end = meta_end + gap, int(size * 0.84)
        test_start = cal_end + gap
        if test_start >= size:
            raise ValueError("not enough research rows for candidate-quality partitions")
        boundaries = {
            "train": (0, train_end),
            "meta": (meta_start, meta_end),
            "calibration": (cal_start, cal_end),
            "test": (test_start, size),
        }
        arrays = {name: np.arange(start, end) for name, (start, end) in boundaries.items()}
        assert_chronological_partitions(arrays, minimum_gap=gap)
        return boundaries

    @staticmethod
    def _stack_inputs(first: Any, second: Any, features: pd.DataFrame) -> np.ndarray:
        return np.asarray(
            np.hstack((first.predict_proba(features), second.predict_proba(features))),
            dtype=float,
        )

    @staticmethod
    def _select_threshold(probabilities: np.ndarray, results_r: np.ndarray) -> float:
        minimum = max(20, int(np.ceil(len(probabilities) * 0.05)))
        best_threshold = 1.01
        best_lower_bound = 0.0
        for threshold in np.arange(0.50, 0.851, 0.025):
            selected = results_r[probabilities >= threshold]
            if len(selected) < minimum:
                continue
            lower_bound = float(
                selected.mean() - 1.28 * selected.std(ddof=1) / np.sqrt(len(selected))
            )
            if lower_bound > best_lower_bound:
                best_threshold = float(threshold)
                best_lower_bound = lower_bound
        return best_threshold

    @staticmethod
    def _non_overlapping(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        next_available = -1
        for event in sorted(events, key=lambda item: int(item["signal_row"])):
            signal_row = int(event["signal_row"])
            if signal_row < next_available:
                continue
            selected.append(event)
            next_available = int(event["exit_row"])
        return selected
