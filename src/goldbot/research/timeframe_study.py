from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from goldbot.analysis.scoring import direction_score, entry_score
from goldbot.backtest.corrected_engine import CorrectedRuleBacktester
from goldbot.backtest.engine import BacktestReport
from goldbot.data.integrity import require_complete_history
from goldbot.domain import Decision, Timeframe
from goldbot.features.indicators import add_features
from goldbot.phase2.regime import DeterministicRegimeClassifier
from goldbot.research.dataset import FEATURE_COLUMNS
from goldbot.research.evaluation import moving_block_bootstrap_intervals
from goldbot.research.walk_forward import WalkForwardFold, purged_event_walk_forward


@dataclass(frozen=True)
class TimeframeStudyConfig:
    point: float
    tick_size: float
    stops_level_points: int
    reward_risk: float
    maximum_spread_points: int
    slippage_points: float
    maximum_entry_gap_atr: float
    holding_hours: int = 6


class M5ConfirmedCorrectedBacktester(CorrectedRuleBacktester):
    def candidate(self, row: pd.Series) -> Decision | None:
        direction = super().candidate(row)
        if direction is None:
            return None
        try:
            confirmation = entry_score(row, "confirm")
        except (KeyError, TypeError, ValueError):
            return None
        required_sign = 1 if direction == Decision.BUY else -1
        if abs(confirmation) < 0.20 or int(np.sign(confirmation)) != required_sign:
            return None
        return direction


class OptionalH1MomentumBacktester(CorrectedRuleBacktester):
    """Primary M15/M30 momentum; H1 is intentionally not an entry veto."""

    def candidate(self, row: pd.Series) -> Decision | None:
        if float(row["spread"]) > self._max_spread:
            return None
        values = {
            name: float(row[name])
            for name in (
                "m15_close",
                "m15_ema_20",
                "m15_ema_50",
                "m15_macd_hist",
                "m15_rsi_14",
                "m15_adx_14",
                "m15_atr_14",
            )
        }
        if not all(np.isfinite(value) for value in values.values()):
            return None
        direction: Decision | None = None
        if (
            values["m15_close"] > values["m15_ema_20"] > values["m15_ema_50"]
            and values["m15_macd_hist"] > 0
            and 52 <= values["m15_rsi_14"] <= 72
            and values["m15_adx_14"] >= 18
        ):
            direction = Decision.BUY
        elif (
            values["m15_close"] < values["m15_ema_20"] < values["m15_ema_50"]
            and values["m15_macd_hist"] < 0
            and 28 <= values["m15_rsi_14"] <= 48
            and values["m15_adx_14"] >= 18
        ):
            direction = Decision.SELL
        if direction is None or values["m15_atr_14"] <= 0:
            return None
        close = values["m15_close"]
        atr_risk = self._stop_atr * values["m15_atr_14"]
        if direction == Decision.BUY:
            stop = min(close - atr_risk, float(row["m15_swing_low_5"]))
            risk = close - stop
            level = self._nearest_level(row, "prior_resistance_20", above=close)
            if level is not None and (level - close) / risk < self._reward_risk:
                return None
        else:
            stop = max(close + atr_risk, float(row["m15_swing_high_5"]))
            risk = stop - close
            level = self._nearest_level(row, "prior_support_20", below=close)
            if level is not None and (close - level) / risk < self._reward_risk:
                return None
        if risk < self._minimum_stop_distance:
            return None
        return direction


class StrictH1MomentumBacktester(OptionalH1MomentumBacktester):
    """Same primary momentum candidate with H1 direction as an additional hard gate."""

    def candidate(self, row: pd.Series) -> Decision | None:
        direction = super().candidate(row)
        if direction is None:
            return None
        try:
            h1_score = direction_score(row, "h1")
        except (KeyError, TypeError, ValueError):
            return None
        expected = 1 if direction == Decision.BUY else -1
        if abs(h1_score) < 0.20 or int(np.sign(h1_score)) != expected:
            return None
        return direction


def _resample_complete_m5(frame: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes == 5:
        return frame.copy().reset_index(drop=True)
    indexed = frame.copy()
    indexed["time"] = pd.to_datetime(indexed["time"], utc=True)
    indexed = indexed.set_index("time").sort_index()
    expected = minutes // 5
    index = pd.DatetimeIndex(indexed.index)
    indexed["aligned"] = (index.minute % 5 == 0) & (index.second == 0)
    grouped = indexed.resample(f"{minutes}min", label="left", closed="left")
    result = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        tick_volume=("tick_volume", "sum"),
        spread=("spread", "last"),
    )
    result["count"] = grouped["close"].count()
    result["aligned"] = grouped["aligned"].all()
    return (
        result[(result["count"] == expected) & result["aligned"]]
        .drop(columns=["count", "aligned"])
        .reset_index()
    )


def _context(frame: pd.DataFrame, prefix: str, duration: pd.Timedelta) -> pd.DataFrame:
    enriched = add_features(frame)
    columns = ["time", "close", *FEATURE_COLUMNS]
    result = enriched[columns].copy()
    result["available_time"] = pd.to_datetime(result["time"], utc=True) + duration
    result = result.drop(columns="time")
    return result.rename(columns={name: f"{prefix}_{name}" for name in ("close", *FEATURE_COLUMNS)})


def build_primary_table(
    bars: dict[Timeframe, pd.DataFrame],
    primary: Timeframe | str,
    *,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    name = primary.value if isinstance(primary, Timeframe) else str(primary)
    if name not in {"M1", "M5", "M15", "M30"}:
        raise ValueError("primary timeframe must be M1, M5, M15 or M30")
    required = {Timeframe.M5, Timeframe.H1, Timeframe.H4}
    if name == "M1":
        required.add(Timeframe.M1)
    missing = required.difference(bars)
    if missing:
        raise ValueError(f"missing timeframes: {sorted(item.value for item in missing)}")
    reference = as_of.to_pydatetime()
    m5 = require_complete_history(bars[Timeframe.M5], Timeframe.M5, now=reference)
    m1 = (
        require_complete_history(bars[Timeframe.M1], Timeframe.M1, now=reference)
        if name == "M1"
        else None
    )
    h1 = require_complete_history(bars[Timeframe.H1], Timeframe.H1, now=reference)
    h4 = require_complete_history(bars[Timeframe.H4], Timeframe.H4, now=reference)
    minutes = {"M1": 1, "M5": 5, "M15": 15, "M30": 30}[name]
    primary_source = m1 if m1 is not None else _resample_complete_m5(m5, minutes)
    primary_frame = add_features(primary_source)
    raw = ["time", "open", "high", "low", "close", "tick_volume", "spread"]
    table = primary_frame[[*raw, *FEATURE_COLUMNS]].copy()
    table["decision_time"] = pd.to_datetime(table["time"], utc=True) + pd.Timedelta(minutes=minutes)
    table["primary_timeframe"] = name
    # Explicit primary names are authoritative.  The historical m15_* aliases below
    # remain for compatibility with frozen strategy and benchmark artifacts.
    aliases: dict[str, pd.Series] = {}
    for column in (*raw[1:], *FEATURE_COLUMNS):
        aliases[f"primary_{column}"] = table[column]
        aliases[f"{name.lower()}_{column}"] = table[column]
    for column in ("close", *FEATURE_COLUMNS):
        aliases[f"m15_{column}"] = table[column]
    table = pd.concat([table, pd.DataFrame(aliases, index=table.index)], axis=1)
    for timeframe, frame, duration in (
        ("h1", h1, pd.Timedelta(hours=1)),
        ("h4", h4, pd.Timedelta(hours=4)),
    ):
        context = _context(frame, timeframe, duration).sort_values("available_time")
        table = pd.merge_asof(
            table.sort_values("decision_time"),
            context,
            left_on="decision_time",
            right_on="available_time",
            direction="backward",
            allow_exact_matches=True,
        )
        if (table["available_time"] > table["decision_time"]).any():
            raise AssertionError(f"future {timeframe} candle leaked")
        table = table.drop(columns="available_time")
    if name == "M15":
        confirmation = _context(m5, "confirm", pd.Timedelta(minutes=5)).sort_values(
            "available_time"
        )
        table = pd.merge_asof(
            table.sort_values("decision_time"),
            confirmation,
            left_on="decision_time",
            right_on="available_time",
            direction="backward",
            allow_exact_matches=True,
        )
        if (table["available_time"] > table["decision_time"]).any():
            raise AssertionError("future M5 confirmation leaked")
        table = table.drop(columns="available_time")
    if name in {"M1", "M5"}:
        m15_context = _context(
            _resample_complete_m5(m5, 15), "context_m15", pd.Timedelta(minutes=15)
        ).sort_values("available_time")
        table = pd.merge_asof(
            table.sort_values("decision_time"),
            m15_context,
            left_on="decision_time",
            right_on="available_time",
            direction="backward",
            allow_exact_matches=True,
        )
        if (table["available_time"] > table["decision_time"]).any():
            raise AssertionError("future M15 context leaked")
        table = table.drop(columns="available_time")
    if name == "M1":
        m5_context = _context(m5, "context_m5", pd.Timedelta(minutes=5)).sort_values(
            "available_time"
        )
        table = pd.merge_asof(
            table.sort_values("decision_time"),
            m5_context,
            left_on="decision_time",
            right_on="available_time",
            direction="backward",
            allow_exact_matches=True,
        )
        if (table["available_time"] > table["decision_time"]).any():
            raise AssertionError("future M5 context leaked")
        table = table.drop(columns="available_time")
    required_columns = [
        "primary_atr_14",
        "primary_swing_low_5",
        "primary_swing_high_5",
        "h1_close",
        "h4_close",
        "h1_ema_200",
        "h4_ema_200",
    ]
    if name == "M15":
        required_columns.extend(["confirm_rsi_14", "confirm_macd_hist"])
    if name == "M1":
        required_columns.extend(["context_m5_atr_14", "context_m15_atr_14"])
    result = table.dropna(subset=required_columns).reset_index(drop=True)
    result["market_regime"] = DeterministicRegimeClassifier(3).classify_sequence(result)
    return result


def _metrics(values: np.ndarray) -> dict[str, float | int | None]:
    gains = float(values[values > 0].sum()) if len(values) else 0.0
    losses = abs(float(values[values < 0].sum())) if len(values) else 0.0
    equity = np.concatenate(([0.0], values.cumsum())) if len(values) else np.array([0.0])
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(values)),
        "expectancy_r": float(values.mean()) if len(values) else 0.0,
        "profit_factor": gains / losses if losses else None,
        "maximum_drawdown_r": float(drawdown.max()),
        "win_rate": float((values > 0).mean()) if len(values) else 0.0,
    }


def _evaluate(
    table: pd.DataFrame,
    folds: list[WalkForwardFold],
    engine_factory: Callable[[], CorrectedRuleBacktester],
) -> dict[str, Any]:
    trades: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    exposure_seconds = 0.0
    available_seconds = 0.0
    for number, fold in enumerate(folds):
        test = table.iloc[fold.test].reset_index(drop=True)
        report: BacktestReport = engine_factory().run(test)
        values = np.asarray([trade.result_r for trade in report.trades_detail], dtype=float)
        fold_row = _metrics(values)
        fold_row["fold"] = number
        fold_metrics.append(fold_row)
        if len(test):
            available_seconds += (
                pd.Timestamp(test.iloc[-1]["decision_time"])
                - pd.Timestamp(test.iloc[0]["decision_time"])
            ).total_seconds()
        lookup = table.set_index(table["decision_time"].map(pd.Timestamp))["market_regime"]
        for trade in report.trades_detail:
            start = pd.Timestamp(trade.entry_time)
            end = pd.Timestamp(trade.exit_time)
            exposure_seconds += max(0.0, (end - start).total_seconds())
            trades.append(
                {
                    "result_r": trade.result_r,
                    "signal_time": trade.signal_time,
                    "entry_time": trade.entry_time,
                    "exit_time": trade.exit_time,
                    "regime": str(lookup.get(pd.Timestamp(trade.signal_time), "UNCERTAIN")),
                }
            )
    values = np.asarray([row["result_r"] for row in trades], dtype=float)
    result: dict[str, Any] = dict(_metrics(values))
    result["trade_frequency_per_1000_bars"] = round(
        len(values) / sum(len(fold.test) for fold in folds) * 1_000, 5
    )
    result["exposure"] = round(
        exposure_seconds / available_seconds if available_seconds else 0.0, 5
    )
    result["confidence_intervals"] = moving_block_bootstrap_intervals(values)
    result["folds"] = fold_metrics
    result["by_regime"] = {
        regime: _metrics(np.asarray([row["result_r"] for row in trades if row["regime"] == regime]))
        for regime in sorted({row["regime"] for row in trades})
    }
    result["trade_diagnostics"] = trades
    return result


def run_timeframe_study(
    bars: dict[Timeframe, pd.DataFrame],
    *,
    as_of: pd.Timestamp,
    selection_end: pd.Timestamp,
    config: TimeframeStudyConfig,
) -> dict[str, Any]:
    tables = {name: build_primary_table(bars, name, as_of=as_of) for name in ("M5", "M15", "M30")}
    common_start = max(pd.Timestamp(table.iloc[0]["decision_time"]) for table in tables.values())
    results: dict[str, Any] = {}
    for name, full_table in tables.items():
        table = full_table[
            (full_table["decision_time"] >= common_start)
            & (full_table["decision_time"] < selection_end)
        ].reset_index(drop=True)
        minutes = {"M5": 5, "M15": 15, "M30": 30}[name]
        horizon = config.holding_hours * 60 // minutes
        events = table["decision_time"] + pd.Timedelta(hours=config.holding_hours)
        size = len(table)
        folds = purged_event_walk_forward(
            table["decision_time"],
            events,
            minimum_train=max(500, int(size * 0.40)),
            calibration_size=max(200, int(size * 0.10)),
            test_size=max(200, int(size * 0.10)),
            embargo_size=horizon,
        )

        def factory(horizon_bars: int = horizon) -> CorrectedRuleBacktester:
            return CorrectedRuleBacktester(
                point=config.point,
                tick_size=config.tick_size,
                stops_level_points=config.stops_level_points,
                slippage_points=config.slippage_points,
                maximum_entry_gap_atr=config.maximum_entry_gap_atr,
                reward_risk=config.reward_risk,
                stop_atr=1.25,
                horizon=horizon_bars,
                max_spread_points=config.maximum_spread_points,
            )

        results[name] = _evaluate(table, folds, factory)
        results[name]["rows"] = size
        results[name]["fold_count"] = len(folds)
        results[name]["horizon_bars"] = horizon
        if name == "M15":

            def confirmation_factory(horizon_bars: int = horizon) -> CorrectedRuleBacktester:
                return M5ConfirmedCorrectedBacktester(
                    point=config.point,
                    tick_size=config.tick_size,
                    stops_level_points=config.stops_level_points,
                    slippage_points=config.slippage_points,
                    maximum_entry_gap_atr=config.maximum_entry_gap_atr,
                    reward_risk=config.reward_risk,
                    stop_atr=1.25,
                    horizon=horizon_bars,
                    max_spread_points=config.maximum_spread_points,
                )

            results["M15_M5_CONFIRM"] = _evaluate(table, folds, confirmation_factory)
            results["M15_M5_CONFIRM"]["rows"] = size
            results["M15_M5_CONFIRM"]["fold_count"] = len(folds)
            results["M15_M5_CONFIRM"]["horizon_bars"] = horizon
    conclusive = []
    for name, result in results.items():
        interval = result["confidence_intervals"].get("expectancy_r", {})
        if result["trades"] >= 30 and (interval.get("lower_95") or -1.0) > 0:
            conclusive.append(name)
    recommendation = max(
        conclusive, key=lambda name: float(results[name]["expectancy_r"]), default=None
    )
    return {
        "schema_version": 1,
        "status": "SUPPORTED" if recommendation else "INCONCLUSIVE",
        "recommendation": recommendation,
        "selection_period": {
            "start": common_start.isoformat(),
            "end_exclusive": selection_end.isoformat(),
            "previously_inspected_final_period_excluded": True,
        },
        "assumptions": asdict(config),
        "results": results,
        "feature_flags_default": "disabled",
        "orders_available": False,
        "methodology": (
            "Closed M5 bars are resampled into complete M15/M30 groups; H1/H4 values join "
            "only at their close availability. All variants use corrected_v2 next-bar bid/ask, "
            "spread, slippage, adverse-gap, tick-size, broker-stop and stop-first assumptions. "
            "Walk-forward partitions are purged by a six-hour event end and embargoed by the "
            "equivalent number of primary bars. Moving-block bootstrap intervals preserve "
            "short-range trade dependence. No previously inspected final-period data selects "
            "the recommendation."
        ),
    }


def run_h1_confirmation_study(
    bars: dict[Timeframe, pd.DataFrame],
    *,
    as_of: pd.Timestamp,
    selection_end: pd.Timestamp,
    fresh_start: pd.Timestamp,
    config: TimeframeStudyConfig,
) -> dict[str, Any]:
    """Compare identical momentum rules with H1 strict versus warning-only."""

    variants: dict[str, type[CorrectedRuleBacktester]] = {
        "strict_h1": StrictH1MomentumBacktester,
        "optional_h1": OptionalH1MomentumBacktester,
    }
    results: dict[str, Any] = {}
    for timeframe in ("M15", "M30"):
        full = build_primary_table(bars, timeframe, as_of=as_of)
        development = full[full["decision_time"] < selection_end].reset_index(drop=True)
        fresh = full[full["decision_time"] > fresh_start].reset_index(drop=True)
        minutes = 15 if timeframe == "M15" else 30
        horizon = config.holding_hours * 60 // minutes
        event_ends = development["decision_time"] + pd.Timedelta(hours=config.holding_hours)
        size = len(development)
        folds = purged_event_walk_forward(
            development["decision_time"],
            event_ends,
            minimum_train=max(500, int(size * 0.40)),
            calibration_size=max(200, int(size * 0.10)),
            test_size=max(200, int(size * 0.10)),
            embargo_size=horizon,
        )

        def factory(
            engine_type: type[CorrectedRuleBacktester],
            selected_horizon: int = horizon,
        ) -> CorrectedRuleBacktester:
            return engine_type(
                point=config.point,
                tick_size=config.tick_size,
                stops_level_points=config.stops_level_points,
                slippage_points=config.slippage_points,
                maximum_entry_gap_atr=config.maximum_entry_gap_atr,
                reward_risk=config.reward_risk,
                stop_atr=1.25,
                horizon=selected_horizon,
                max_spread_points=config.maximum_spread_points,
            )

        for name, engine_type in variants.items():

            def chosen_factory(
                selected: type[CorrectedRuleBacktester] = engine_type,
            ) -> CorrectedRuleBacktester:
                return factory(selected)

            development_report = _evaluate(development, folds, chosen_factory)
            fresh_report = factory(engine_type).run(fresh)
            fresh_values = np.asarray(
                [trade.result_r for trade in fresh_report.trades_detail], dtype=float
            )
            results[f"{timeframe}_{name}"] = {
                "development_walk_forward": development_report,
                "fresh_chronological": {
                    **_metrics(fresh_values),
                    "confidence_intervals": moving_block_bootstrap_intervals(fresh_values),
                    "rows": len(fresh),
                },
            }
    supported = [
        name
        for name, report in results.items()
        if name.endswith("optional_h1")
        and report["development_walk_forward"]["trades"] >= 30
        and (
            report["development_walk_forward"]["confidence_intervals"]
            .get("expectancy_r", {})
            .get("lower_95", -1.0)
            > 0
        )
        and report["fresh_chronological"]["trades"] >= 20
        and report["fresh_chronological"]["expectancy_r"] > 0
    ]
    return {
        "schema_version": 1,
        "status": "SUPPORTED" if supported else "INCONCLUSIVE",
        "supported_optional_h1_variants": supported,
        "selection_end_exclusive": selection_end.isoformat(),
        "fresh_start_exclusive": fresh_start.isoformat(),
        "assumptions": asdict(config),
        "results": results,
        "methodology": (
            "Strict and optional-H1 variants share identical primary momentum, spread, "
            "stop, support/resistance, reward/risk and corrected_v2 execution rules. Only "
            "the H1 veto changes. Development uses purged/embargoed walk-forward folds; "
            "fresh chronological data is reported without tuning."
        ),
        "feature_flags_default": "disabled",
        "orders_available": False,
    }
