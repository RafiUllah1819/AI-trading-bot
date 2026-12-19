from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import pandas as pd

from goldbot.backtest.engine import BacktestTrade, RuleBacktester
from goldbot.domain import Decision
from goldbot.phase2.domain import (
    MarketRegime,
    RoutedDecision,
    StrategyCandidate,
    StructureEvent,
)


class CandidateRouter(Protocol):
    def route(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> RoutedDecision: ...


@dataclass(frozen=True)
class Phase2Trade:
    strategy_id: str
    strategy_version: str
    regime: MarketRegime
    execution: BacktestTrade

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Phase2BacktestReport:
    trades: int
    wins: int
    losses: int
    win_rate: float
    expectancy_r: float
    profit_factor: float | None
    maximum_drawdown_r: float
    total_r: float
    rejected_decisions: int
    trades_detail: tuple[Phase2Trade, ...]


class StrategyExecutionBacktester:
    """Execute routed strategy proposals with corrected-v2 broker assumptions."""

    def __init__(
        self,
        router: CandidateRouter,
        *,
        point: float,
        tick_size: float,
        stops_level_points: int = 0,
        slippage_points: float = 0.0,
        maximum_entry_gap_atr: float = 1.0,
    ) -> None:
        self._router = router
        self._point = point
        self._tick_size = tick_size
        self._minimum_stop_distance = stops_level_points * point
        self._slippage = slippage_points * point
        self._maximum_entry_gap_atr = maximum_entry_gap_atr

    def run(
        self, table: pd.DataFrame, *, decision_limit: int | None = None,
    ) -> Phase2BacktestReport:
        trades: list[Phase2Trade] = []
        rejected = 0
        index = 0
        end = len(table) - 2
        if decision_limit is not None:
            end = min(end, decision_limit)
        while index < end:
            row = table.iloc[index]
            regime = MarketRegime(str(row["market_regime"]))
            events_value = row.get("structure_events", ())
            events = events_value if isinstance(events_value, tuple) else ()
            routed = self._router.route(row, regime, events)
            if routed.selected is None:
                rejected += 1
                index += 1
                continue
            trade, exit_index = self._simulate(table, index, routed.selected)
            if trade is not None:
                trades.append(
                    Phase2Trade(
                        strategy_id=routed.selected.strategy_id,
                        strategy_version=routed.selected.strategy_version,
                        regime=regime,
                        execution=trade,
                    )
                )
            index = exit_index + 1
        return self._report(trades, rejected)

    def _simulate(
        self,
        table: pd.DataFrame,
        signal_index: int,
        candidate: StrategyCandidate,
    ) -> tuple[BacktestTrade | None, int]:
        assert candidate.direction is not None
        assert candidate.entry is not None
        assert candidate.stop is not None
        assert candidate.target is not None
        direction = candidate.direction
        entry_index = signal_index + 1
        signal_row = table.iloc[signal_index]
        entry_row = table.iloc[entry_index]
        atr = float(signal_row["m15_atr_14"])
        bid_open = float(entry_row["open"])
        if abs(bid_open - candidate.entry) / atr > self._maximum_entry_gap_atr:
            return None, entry_index
        spread = float(entry_row["spread"]) * self._point
        entry = (
            bid_open + spread + self._slippage
            if direction == Decision.BUY
            else bid_open - self._slippage
        )
        stop = self._price(candidate.stop)
        target = self._price(candidate.target)
        risk = entry - stop if direction == Decision.BUY else stop - entry
        if risk <= 0 or risk < self._minimum_stop_distance:
            return None, entry_index
        if (direction == Decision.BUY and target <= entry) or (
            direction == Decision.SELL and target >= entry
        ):
            return None, entry_index

        end = min(
            len(table) - 1,
            entry_index + candidate.expected_holding_bars,
        )
        exit_index = end
        exit_price: float | None = None
        reason = "TIME_EXIT"
        for cursor in range(entry_index, end + 1):
            row = table.iloc[cursor]
            current_spread = float(row["spread"]) * self._point
            bid_open = float(row["open"])
            ask_open = bid_open + current_spread
            if direction == Decision.BUY:
                if bid_open <= stop:
                    exit_price = min(stop, bid_open - self._slippage)
                    reason = "ADVERSE_GAP_STOP" if bid_open < stop else "STOP"
                    exit_index = cursor
                    break
                stop_hit = float(row["low"]) <= stop
                target_hit = float(row["high"]) >= target
                if stop_hit:
                    exit_price = stop - self._slippage
                elif target_hit:
                    exit_price = target
            else:
                if ask_open >= stop:
                    exit_price = max(stop, ask_open + self._slippage)
                    reason = "ADVERSE_GAP_STOP" if ask_open > stop else "STOP"
                    exit_index = cursor
                    break
                stop_hit = float(row["high"]) + current_spread >= stop
                target_hit = float(row["low"]) + current_spread <= target
                if stop_hit:
                    exit_price = stop + self._slippage
                elif target_hit:
                    exit_price = target
            if exit_price is not None:
                exit_index = cursor
                reason = (
                    "AMBIGUOUS_STOP_FIRST"
                    if stop_hit and target_hit
                    else ("STOP" if stop_hit else "TARGET")
                )
                break
        if exit_price is None:
            row = table.iloc[exit_index]
            current_spread = float(row["spread"]) * self._point
            exit_price = (
                float(row["close"]) - self._slippage
                if direction == Decision.BUY
                else float(row["close"]) + current_spread + self._slippage
            )
        exit_price = self._price(exit_price)
        result_r = (
            (exit_price - entry) / risk
            if direction == Decision.BUY
            else (entry - exit_price) / risk
        )
        return (
            BacktestTrade(
                direction=direction,
                signal_time=pd.Timestamp(signal_row["decision_time"]).isoformat(),
                entry_time=pd.Timestamp(entry_row["time"]).isoformat(),
                exit_time=pd.Timestamp(table.iloc[exit_index]["time"]).isoformat(),
                entry=self._price(entry),
                stop=stop,
                target=target,
                exit_price=exit_price,
                result_r=round(result_r, 5),
                reason=reason,
            ),
            exit_index,
        )

    def simulate_candidate(
        self,
        table: pd.DataFrame,
        signal_index: int,
        candidate: StrategyCandidate,
    ) -> tuple[BacktestTrade | None, int]:
        """Public research hook using the exact corrected-v2 execution assumptions."""
        return self._simulate(table, signal_index, candidate)

    def _price(self, value: float) -> float:
        digits = max(0, int(round(-math.log10(self._tick_size))))
        return round(round(value / self._tick_size) * self._tick_size, digits)

    @staticmethod
    def _report(trades: list[Phase2Trade], rejected: int) -> Phase2BacktestReport:
        executions = [trade.execution for trade in trades]
        baseline_report = RuleBacktester._report(executions)
        return Phase2BacktestReport(
            trades=baseline_report.trades,
            wins=baseline_report.wins,
            losses=baseline_report.losses,
            win_rate=baseline_report.win_rate,
            expectancy_r=baseline_report.expectancy_r,
            profit_factor=baseline_report.profit_factor,
            maximum_drawdown_r=baseline_report.maximum_drawdown_r,
            total_r=baseline_report.total_r,
            rejected_decisions=rejected,
            trades_detail=tuple(trades),
        )
