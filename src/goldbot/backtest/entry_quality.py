from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from goldbot.domain import Decision


@dataclass(frozen=True)
class HorizonQuality:
    bars: int
    hours: float
    observations: int
    wins: int
    losses: int
    win_rate: float
    mean_return_atr: float
    median_return_atr: float
    profit_factor: float | None
    mean_favorable_excursion_atr: float
    mean_adverse_excursion_atr: float
    p95_adverse_excursion_atr: float
    maximum_adverse_excursion_atr: float


@dataclass(frozen=True)
class EntryQualityReport:
    signals: int
    buy_signals: int
    sell_signals: int
    horizons: tuple[HorizonQuality, ...]
    methodology: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EntryQualityStudy:
    """Evaluate entries without stop/target exits using fixed future horizons."""

    def __init__(
        self,
        point: float,
        max_spread_points: int = 80,
        horizons: tuple[int, ...] = (4, 8, 16, 24),
        cooldown_bars: int = 4,
        require_volume_confirmation: bool = False,
    ) -> None:
        self._point = point
        self._max_spread = max_spread_points
        self._horizons = horizons
        self._cooldown = cooldown_bars
        self._require_volume_confirmation = require_volume_confirmation

    def run(self, table: pd.DataFrame) -> EntryQualityReport:
        max_horizon = max(self._horizons)
        events: list[dict[str, float | Decision]] = []
        next_signal = 0
        for index in range(len(table) - max_horizon - 1):
            if index < next_signal:
                continue
            direction = self.candidate(table.iloc[index])
            if direction is None:
                continue
            entry_row = table.iloc[index + 1]
            spread = float(entry_row["spread"]) * self._point
            bid_entry = float(entry_row["open"])
            entry = bid_entry + spread if direction == Decision.BUY else bid_entry
            atr = float(table.iloc[index]["m15_atr_14"])
            event: dict[str, float | Decision] = {"direction": direction, "atr": atr}
            for horizon in self._horizons:
                future = table.iloc[index + 1 : index + horizon + 2]
                exit_row = table.iloc[index + horizon + 1]
                exit_spread = float(exit_row["spread"]) * self._point
                if direction == Decision.BUY:
                    exit_price = float(exit_row["close"])
                    raw_return = exit_price - entry
                    favorable = float(future["high"].max()) - entry
                    adverse = entry - float(future["low"].min())
                else:
                    exit_price = float(exit_row["close"]) + exit_spread
                    raw_return = entry - exit_price
                    favorable = entry - (float(future["low"].min()) + exit_spread)
                    adverse = float(future["high"].max()) + exit_spread - entry
                event[f"return_{horizon}"] = raw_return / atr
                event[f"mfe_{horizon}"] = max(0.0, favorable / atr)
                event[f"mae_{horizon}"] = max(0.0, adverse / atr)
            events.append(event)
            next_signal = index + self._cooldown

        horizons = tuple(self._summarize(events, horizon) for horizon in self._horizons)
        return EntryQualityReport(
            signals=len(events),
            buy_signals=sum(event["direction"] == Decision.BUY for event in events),
            sell_signals=sum(event["direction"] == Decision.SELL for event in events),
            horizons=horizons,
            methodology=(
                "Signals use closed H4/H1/M15 confluence plus prior support/resistance "
                "pullback or breakout context. Entry is the next M15 open with spread. "
                "No stop-loss or take-profit is applied; exits are fixed observation horizons."
            ),
        )

    def candidate(self, row: pd.Series) -> Decision | None:
        if float(row["spread"]) > self._max_spread:
            return None
        h4 = self._direction_score(row, "h4")
        h1 = self._direction_score(row, "h1")
        m15 = self._entry_score(row)
        combined = 0.45 * h4 + 0.35 * h1 + 0.20 * m15
        if np.sign(h4) != np.sign(h1) or abs(h4) < 0.25:
            return None
        if abs(m15) < 0.20 or np.sign(m15) != np.sign(combined) or abs(combined) < 0.35:
            return None
        direction = Decision.BUY if combined > 0 else Decision.SELL
        return (
            direction
            if self._has_structure_context(
                row, direction, volume_only=self._require_volume_confirmation
            )
            else None
        )

    @staticmethod
    def _has_structure_context(
        row: pd.Series, direction: Decision, *, volume_only: bool = False
    ) -> bool:
        close = float(row["close"])
        atr = float(row["m15_atr_14"])
        support_suffix = "high_volume_support_40" if volume_only else "prior_support_20"
        resistance_suffix = "high_volume_resistance_40" if volume_only else "prior_resistance_20"
        supports = [
            float(row[f"{prefix}_{support_suffix}"])
            for prefix in ("m15", "h1", "h4")
            if pd.notna(row[f"{prefix}_{support_suffix}"])
        ]
        resistances = [
            float(row[f"{prefix}_{resistance_suffix}"])
            for prefix in ("m15", "h1", "h4")
            if pd.notna(row[f"{prefix}_{resistance_suffix}"])
        ]
        if direction == Decision.BUY:
            pullback = any(-0.15 <= (close - level) / atr <= 0.75 for level in supports)
            breakout = any(0 < (close - level) / atr <= 0.50 for level in resistances)
            return pullback or breakout
        pullback = any(-0.15 <= (level - close) / atr <= 0.75 for level in resistances)
        breakout = any(0 < (level - close) / atr <= 0.50 for level in supports)
        return pullback or breakout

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

    @staticmethod
    def _summarize(events: list[dict[str, float | Decision]], horizon: int) -> HorizonQuality:
        returns = np.array([float(event[f"return_{horizon}"]) for event in events])
        mfe = np.array([float(event[f"mfe_{horizon}"]) for event in events])
        mae = np.array([float(event[f"mae_{horizon}"]) for event in events])
        wins = int((returns > 0).sum()) if len(returns) else 0
        losses = int((returns < 0).sum()) if len(returns) else 0
        gains = float(returns[returns > 0].sum()) if wins else 0.0
        losses_total = abs(float(returns[returns < 0].sum())) if losses else 0.0
        return HorizonQuality(
            bars=horizon,
            hours=horizon * 0.25,
            observations=len(returns),
            wins=wins,
            losses=losses,
            win_rate=round(wins / len(returns), 5) if len(returns) else 0.0,
            mean_return_atr=round(float(returns.mean()), 5) if len(returns) else 0.0,
            median_return_atr=round(float(np.median(returns)), 5) if len(returns) else 0.0,
            profit_factor=round(gains / losses_total, 5) if losses_total else None,
            mean_favorable_excursion_atr=round(float(mfe.mean()), 5) if len(mfe) else 0.0,
            mean_adverse_excursion_atr=round(float(mae.mean()), 5) if len(mae) else 0.0,
            p95_adverse_excursion_atr=round(float(np.quantile(mae, 0.95)), 5) if len(mae) else 0.0,
            maximum_adverse_excursion_atr=round(float(mae.max()), 5) if len(mae) else 0.0,
        )
