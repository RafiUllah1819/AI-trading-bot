from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from goldbot.domain import Decision


@dataclass(frozen=True)
class BacktestTrade:
    direction: Decision
    signal_time: str
    entry_time: str
    exit_time: str
    entry: float
    stop: float
    target: float
    exit_price: float
    result_r: float
    reason: str


@dataclass(frozen=True)
class BacktestReport:
    trades: int
    wins: int
    losses: int
    win_rate: float
    expectancy_r: float
    profit_factor: float | None
    maximum_drawdown_r: float
    total_r: float
    trades_detail: tuple[BacktestTrade, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RuleBacktester:
    """One-position-at-a-time bar backtester with conservative ambiguous fills."""

    def __init__(
        self,
        point: float,
        reward_risk: float = 1.5,
        stop_atr: float = 1.25,
        horizon: int = 24,
        max_spread_points: int = 80,
    ) -> None:
        self._point = point
        self._reward_risk = reward_risk
        self._stop_atr = stop_atr
        self._horizon = horizon
        self._max_spread = max_spread_points

    def run(self, table: pd.DataFrame) -> BacktestReport:
        trades: list[BacktestTrade] = []
        index = 0
        while index < len(table) - 2:
            direction = self.candidate(table.iloc[index])
            if direction is None:
                index += 1
                continue
            trade, exit_index = self.simulate(table, index, direction)
            trades.append(trade)
            index = exit_index + 1
        return self._report(trades)

    def candidate(self, row: pd.Series) -> Decision | None:
        if float(row["spread"]) > self._max_spread:
            return None
        h4 = self._direction_score(row, "h4")
        h1 = self._direction_score(row, "h1")
        m15 = self._entry_score(row)
        combined = 0.45 * h4 + 0.35 * h1 + 0.20 * m15
        if np.sign(h4) != np.sign(h1) or abs(h4) < 0.25:
            return None
        if abs(m15) < 0.20 or np.sign(m15) != np.sign(combined):
            return None
        if abs(combined) < 0.35:
            return None
        direction = Decision.BUY if combined > 0 else Decision.SELL
        close = float(row["close"])
        atr_risk = self._stop_atr * float(row["m15_atr_14"])
        if direction == Decision.BUY:
            stop = min(close - atr_risk, float(row["m15_swing_low_5"]))
            risk = close - stop
            resistance = self._nearest_level(
                row,
                "prior_resistance_20",
                above=close,
            )
            if resistance is not None and (resistance - close) / risk < self._reward_risk:
                return None
        else:
            stop = max(close + atr_risk, float(row["m15_swing_high_5"]))
            risk = stop - close
            support = self._nearest_level(row, "prior_support_20", below=close)
            if support is not None and (close - support) / risk < self._reward_risk:
                return None
        return direction

    @staticmethod
    def _nearest_level(
        row: pd.Series,
        suffix: str,
        *,
        above: float | None = None,
        below: float | None = None,
    ) -> float | None:
        levels = [float(row[f"{prefix}_{suffix}"]) for prefix in ("m15", "h1", "h4")]
        if above is not None:
            candidates = [level for level in levels if level > above]
            return min(candidates, default=None)
        candidates = [level for level in levels if below is not None and level < below]
        return max(candidates, default=None)

    @staticmethod
    def _direction_score(row: pd.Series, prefix: str) -> float:
        score = 0.0
        score += 0.35 if row[f"{prefix}_ema_20"] > row[f"{prefix}_ema_50"] else -0.35
        score += 0.25 if row[f"{prefix}_ema_50"] > row[f"{prefix}_ema_200"] else -0.25
        score += 0.15 if row["close"] > row[f"{prefix}_ema_20"] else -0.15
        score += 0.15 if row[f"{prefix}_ema_20_slope"] > 0 else -0.15
        score += 0.10 if row[f"{prefix}_macd_hist"] > 0 else -0.10
        return float(np.clip(score, -1, 1))

    @staticmethod
    def _entry_score(row: pd.Series) -> float:
        score = 0.0
        score += 0.30 if row["close"] > row["m15_ema_20"] else -0.30
        score += 0.25 if row["m15_macd_hist"] > 0 else -0.25
        score += 0.20 if row["m15_ema_20_slope"] > 0 else -0.20
        if 52 <= row["m15_rsi_14"] <= 72:
            score += 0.25
        elif 28 <= row["m15_rsi_14"] <= 48:
            score -= 0.25
        return float(np.clip(score, -1, 1))

    def simulate(
        self,
        table: pd.DataFrame,
        signal_index: int,
        direction: Decision,
    ) -> tuple[BacktestTrade, int]:
        entry_index = signal_index + 1
        entry_row = table.iloc[entry_index]
        spread_cost = float(entry_row["spread"]) * self._point
        bid_open = float(entry_row["open"])
        entry = bid_open + spread_cost if direction == Decision.BUY else bid_open
        signal_row = table.iloc[signal_index]
        atr_risk = self._stop_atr * float(signal_row["m15_atr_14"])
        if direction == Decision.BUY:
            stop = min(entry - atr_risk, float(signal_row["m15_swing_low_5"]))
            risk = entry - stop
        else:
            stop = max(entry + atr_risk, float(signal_row["m15_swing_high_5"]))
            risk = stop - entry
        target = (
            entry + risk * self._reward_risk
            if direction == Decision.BUY
            else entry - risk * self._reward_risk
        )
        end = min(len(table) - 1, entry_index + self._horizon)
        exit_index = end
        exit_price: float | None = None
        result_r = 0.0
        reason = "TIME_EXIT"

        for cursor in range(entry_index, end + 1):
            row = table.iloc[cursor]
            current_spread = float(row["spread"]) * self._point
            if direction == Decision.BUY:
                stop_hit = float(row["low"]) <= stop
                target_hit = float(row["high"]) >= target
            else:
                stop_hit = float(row["high"]) + current_spread >= stop
                target_hit = float(row["low"]) + current_spread <= target
            if stop_hit:
                exit_index, exit_price, result_r = cursor, stop, -1.0
                reason = "STOP" if not target_hit else "AMBIGUOUS_STOP_FIRST"
                break
            if target_hit:
                exit_index, exit_price, result_r = cursor, target, self._reward_risk
                reason = "TARGET"
                break

        if exit_price is None:
            row = table.iloc[exit_index]
            spread_cost = float(row["spread"]) * self._point
            exit_price = float(row["close"])
            if direction == Decision.SELL:
                exit_price += spread_cost
            result_r = (
                (exit_price - entry) / risk
                if direction == Decision.BUY
                else (entry - exit_price) / risk
            )

        return (
            BacktestTrade(
                direction=direction,
                signal_time=pd.Timestamp(table.iloc[signal_index]["decision_time"]).isoformat(),
                entry_time=pd.Timestamp(entry_row["time"]).isoformat(),
                exit_time=pd.Timestamp(table.iloc[exit_index]["time"]).isoformat(),
                entry=round(entry, 5),
                stop=round(stop, 5),
                target=round(target, 5),
                exit_price=round(exit_price, 5),
                result_r=round(result_r, 5),
                reason=reason,
            ),
            exit_index,
        )

    @staticmethod
    def _report(trades: list[BacktestTrade]) -> BacktestReport:
        results = np.array([trade.result_r for trade in trades], dtype=float)
        wins = int((results > 0).sum()) if len(results) else 0
        losses = int((results < 0).sum()) if len(results) else 0
        gains = float(results[results > 0].sum()) if wins else 0.0
        losses_total = abs(float(results[results < 0].sum())) if losses else 0.0
        cumulative = results.cumsum() if len(results) else np.array([0.0])
        equity = np.concatenate(([0.0], cumulative))
        running_peak = np.maximum.accumulate(equity)
        drawdown = running_peak - equity
        return BacktestReport(
            trades=len(trades),
            wins=wins,
            losses=losses,
            win_rate=round(wins / len(trades), 5) if trades else 0.0,
            expectancy_r=round(float(results.mean()), 5) if trades else 0.0,
            profit_factor=round(gains / losses_total, 5) if losses_total else None,
            maximum_drawdown_r=round(float(drawdown.max()), 5),
            total_r=round(float(results.sum()), 5) if trades else 0.0,
            trades_detail=tuple(trades),
        )
