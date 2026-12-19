from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from goldbot.backtest.engine import BacktestTrade
from goldbot.domain import Decision
from goldbot.risk.profit import price_distance_for_profit


@dataclass(frozen=True)
class FixedTargetReport:
    target_usd: float
    volume_lots: float
    target_points: float
    target_distance: float
    horizon_bars: int
    horizon_hours: float
    evaluated_trades: int
    reached_target_within_horizon: int
    target_reach_rate: float
    reached_target_before_stop: int
    before_stop_rate: float
    stopped_before_target: int
    time_exits: int
    median_minutes_to_target: float | None
    net_result_usd: float
    profit_factor: float | None
    maximum_drawdown_usd: float
    average_stopped_loss_usd: float | None
    methodology: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FixedDollarTargetStudy:
    """Re-evaluate baseline entries with a broker-specific fixed USD target."""

    def __init__(
        self,
        *,
        point: float,
        tick_size: float,
        tick_value: float,
        volume_lots: float = 0.01,
        target_usd: float = 8.0,
        horizon_bars: int = 24,
    ) -> None:
        if min(point, tick_size, tick_value, volume_lots, target_usd) <= 0:
            raise ValueError("point, tick values, volume, and target must be positive")
        self._point = point
        self._tick_size = tick_size
        self._tick_value = tick_value
        self._volume = volume_lots
        self._target_usd = target_usd
        self._horizon = horizon_bars
        self._target_distance = price_distance_for_profit(
            target_profit=target_usd,
            volume_lots=volume_lots,
            tick_size=tick_size,
            tick_value=tick_value,
        )

    def run(
        self,
        table: pd.DataFrame,
        trades: tuple[BacktestTrade, ...],
    ) -> FixedTargetReport:
        times = pd.to_datetime(table["time"], utc=True)
        index_by_time = {timestamp: index for index, timestamp in enumerate(times)}
        results: list[float] = []
        target_minutes: list[float] = []
        reached_anytime = 0
        reached_before_stop = 0
        stopped_before_target = 0
        stopped_losses: list[float] = []
        time_exits = 0

        for trade in trades:
            entry_time = pd.Timestamp(trade.entry_time)
            if entry_time.tzinfo is None:
                entry_time = entry_time.tz_localize("UTC")
            entry_index = index_by_time.get(entry_time.tz_convert("UTC"))
            if entry_index is None:
                continue
            end = min(len(table) - 1, entry_index + self._horizon)
            target = (
                trade.entry + self._target_distance
                if trade.direction == Decision.BUY
                else trade.entry - self._target_distance
            )
            first_target_index: int | None = None
            first_result: float | None = None

            for cursor in range(entry_index, end + 1):
                row = table.iloc[cursor]
                spread_cost = float(row["spread"]) * self._point
                if trade.direction == Decision.BUY:
                    target_hit = float(row["high"]) >= target
                    stop_hit = float(row["low"]) <= trade.stop
                else:
                    target_hit = float(row["low"]) + spread_cost <= target
                    stop_hit = float(row["high"]) + spread_cost >= trade.stop

                if target_hit and first_target_index is None:
                    first_target_index = cursor
                if first_result is None and stop_hit:
                    loss = self._profit_usd(trade.direction, trade.entry, trade.stop)
                    first_result = loss
                    stopped_before_target += 1
                    stopped_losses.append(loss)
                elif first_result is None and target_hit:
                    first_result = self._target_usd
                    reached_before_stop += 1

            if first_target_index is not None:
                reached_anytime += 1
                target_minutes.append((first_target_index - entry_index + 1) * 15.0)

            if first_result is None:
                exit_row = table.iloc[end]
                exit_price = float(exit_row["close"])
                if trade.direction == Decision.SELL:
                    exit_price += float(exit_row["spread"]) * self._point
                first_result = self._profit_usd(trade.direction, trade.entry, exit_price)
                time_exits += 1
            results.append(first_result)

        values = np.asarray(results, dtype=float)
        gains = float(values[values > 0].sum()) if len(values) else 0.0
        losses = abs(float(values[values < 0].sum())) if len(values) else 0.0
        equity = np.concatenate(([0.0], values.cumsum())) if len(values) else np.array([0.0])
        drawdown = np.maximum.accumulate(equity) - equity
        evaluated = len(results)
        return FixedTargetReport(
            target_usd=self._target_usd,
            volume_lots=self._volume,
            target_points=round(self._target_distance / self._point, 2),
            target_distance=round(self._target_distance, 5),
            horizon_bars=self._horizon,
            horizon_hours=self._horizon * 0.25,
            evaluated_trades=evaluated,
            reached_target_within_horizon=reached_anytime,
            target_reach_rate=round(reached_anytime / evaluated, 5) if evaluated else 0.0,
            reached_target_before_stop=reached_before_stop,
            before_stop_rate=round(reached_before_stop / evaluated, 5) if evaluated else 0.0,
            stopped_before_target=stopped_before_target,
            time_exits=time_exits,
            median_minutes_to_target=(
                round(float(np.median(target_minutes)), 2) if target_minutes else None
            ),
            net_result_usd=round(float(values.sum()), 2) if len(values) else 0.0,
            profit_factor=round(gains / losses, 5) if losses else None,
            maximum_drawdown_usd=round(float(drawdown.max()), 2),
            average_stopped_loss_usd=(
                round(float(np.mean(stopped_losses)), 2) if stopped_losses else None
            ),
            methodology=(
                "Replays every trade from the conservative baseline. The fixed target is "
                "derived from the saved broker tick size/value and 0.01 lot. Spread is "
                "applied at entry and to SELL exits. Target/stop collisions in one M15 bar "
                "are counted stop-first; unresolved trades exit after six hours. The "
                "target-touch count separately shows hindsight touches even after a stop."
            ),
        )

    def _profit_usd(self, direction: Decision, entry: float, exit_price: float) -> float:
        price_move = exit_price - entry
        if direction == Decision.SELL:
            price_move = -price_move
        ticks = price_move / self._tick_size
        return ticks * self._tick_value * self._volume
