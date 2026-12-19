from __future__ import annotations

import math

import numpy as np
import pandas as pd

from goldbot.analysis.scoring import direction_score, entry_score
from goldbot.backtest.engine import BacktestReport, BacktestTrade, RuleBacktester
from goldbot.domain import Decision


class CorrectedRuleBacktester(RuleBacktester):
    """Versioned challenger with point-in-time scoring and execution-aware fills.

    The historical ``RuleBacktester`` is intentionally unchanged and remains the frozen
    baseline. This corrected engine must only be selected by an explicit feature flag.
    """

    def __init__(
        self,
        point: float,
        *,
        tick_size: float,
        stops_level_points: int = 0,
        slippage_points: float = 0.0,
        maximum_entry_gap_atr: float = 1.0,
        reward_risk: float = 1.5,
        stop_atr: float = 1.25,
        horizon: int = 24,
        max_spread_points: int = 80,
    ) -> None:
        super().__init__(
            point=point,
            reward_risk=reward_risk,
            stop_atr=stop_atr,
            horizon=horizon,
            max_spread_points=max_spread_points,
        )
        if tick_size <= 0 or slippage_points < 0 or stops_level_points < 0:
            raise ValueError("execution constraints must be non-negative and tick size positive")
        self._tick_size = tick_size
        self._minimum_stop_distance = stops_level_points * point
        self._slippage = slippage_points * point
        self._maximum_entry_gap_atr = maximum_entry_gap_atr

    def run(self, table: pd.DataFrame) -> BacktestReport:
        trades: list[BacktestTrade] = []
        index = 0
        while index < len(table) - 2:
            direction = self.candidate(table.iloc[index])
            if direction is None:
                index += 1
                continue
            trade, exit_index = self.simulate(table, index, direction)
            if trade.reason not in {"ENTRY_GAP_REJECTED", "BROKER_STOP_DISTANCE"}:
                trades.append(trade)
            index = exit_index + 1
        return self._report(trades)

    def candidate(self, row: pd.Series) -> Decision | None:
        if float(row["spread"]) > self._max_spread:
            return None
        try:
            h4 = direction_score(row, "h4")
            h1 = direction_score(row, "h1")
            m15 = entry_score(row, "m15")
        except (KeyError, TypeError, ValueError):
            return None
        combined = 0.45 * h4 + 0.35 * h1 + 0.20 * m15
        if np.sign(h4) != np.sign(h1) or abs(h4) < 0.25:
            return None
        if abs(m15) < 0.20 or np.sign(m15) != np.sign(combined):
            return None
        if abs(combined) < 0.35:
            return None
        direction = Decision.BUY if combined > 0 else Decision.SELL
        close = float(row["m15_close"])
        atr_risk = self._stop_atr * float(row["m15_atr_14"])
        if not np.isfinite(atr_risk) or atr_risk <= 0:
            return None
        if direction == Decision.BUY:
            stop = min(close - atr_risk, float(row["m15_swing_low_5"]))
            risk = close - stop
            resistance = self._nearest_level(row, "prior_resistance_20", above=close)
            if resistance is not None and (resistance - close) / risk < self._reward_risk:
                return None
        else:
            stop = max(close + atr_risk, float(row["m15_swing_high_5"]))
            risk = stop - close
            support = self._nearest_level(row, "prior_support_20", below=close)
            if support is not None and (close - support) / risk < self._reward_risk:
                return None
        if risk < self._minimum_stop_distance:
            return None
        return direction

    def simulate(
        self,
        table: pd.DataFrame,
        signal_index: int,
        direction: Decision,
    ) -> tuple[BacktestTrade, int]:
        entry_index = signal_index + 1
        signal_row = table.iloc[signal_index]
        entry_row = table.iloc[entry_index]
        signal_close = float(signal_row["m15_close"])
        bid_open = float(entry_row["open"])
        signal_atr = float(signal_row["m15_atr_14"])
        gap_atr = abs(bid_open - signal_close) / signal_atr
        if gap_atr > self._maximum_entry_gap_atr:
            return (
                self._rejected_gap_trade(table, signal_index, entry_index, direction),
                entry_index,
            )

        entry_spread = float(entry_row["spread"]) * self._point
        entry = (
            bid_open + entry_spread + self._slippage
            if direction == Decision.BUY
            else bid_open - self._slippage
        )
        atr_risk = self._stop_atr * signal_atr
        if direction == Decision.BUY:
            stop = min(entry - atr_risk, float(signal_row["m15_swing_low_5"]))
            risk = entry - stop
            target = entry + risk * self._reward_risk
        else:
            stop = max(entry + atr_risk, float(signal_row["m15_swing_high_5"]))
            risk = stop - entry
            target = entry - risk * self._reward_risk
        stop = self._price(stop)
        target = self._price(target)
        if risk < self._minimum_stop_distance:
            return self._rejected_gap_trade(
                table, signal_index, entry_index, direction, "BROKER_STOP_DISTANCE"
            ), entry_index

        end = min(len(table) - 1, entry_index + self._horizon)
        exit_index = end
        exit_price: float | None = None
        reason = "TIME_EXIT"
        for cursor in range(entry_index, end + 1):
            row = table.iloc[cursor]
            spread = float(row["spread"]) * self._point
            bid_open = float(row["open"])
            ask_open = bid_open + spread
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
                stop_hit = float(row["high"]) + spread >= stop
                target_hit = float(row["low"]) + spread <= target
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
            spread = float(row["spread"]) * self._point
            exit_price = (
                float(row["close"]) - self._slippage
                if direction == Decision.BUY
                else float(row["close"]) + spread + self._slippage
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

    def _price(self, value: float) -> float:
        digits = max(0, int(round(-math.log10(self._tick_size))))
        return round(round(value / self._tick_size) * self._tick_size, digits)

    @staticmethod
    def _rejected_gap_trade(
        table: pd.DataFrame,
        signal_index: int,
        entry_index: int,
        direction: Decision,
        reason: str = "ENTRY_GAP_REJECTED",
    ) -> BacktestTrade:
        price = float(table.iloc[entry_index]["open"])
        return BacktestTrade(
            direction=direction,
            signal_time=pd.Timestamp(table.iloc[signal_index]["decision_time"]).isoformat(),
            entry_time=pd.Timestamp(table.iloc[entry_index]["time"]).isoformat(),
            exit_time=pd.Timestamp(table.iloc[entry_index]["time"]).isoformat(),
            entry=price,
            stop=price,
            target=price,
            exit_price=price,
            result_r=0.0,
            reason=reason,
        )
