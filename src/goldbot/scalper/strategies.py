from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime, StrategyCandidate, StructureEvent
from goldbot.phase2.strategies import IndependentStrategy, primary_value


def _context_direction(row: pd.Series, prefix: str = "context_m15") -> Decision | None:
    names = ("close", "ema_20", "ema_50", "macd_hist", "adx_14")
    try:
        close, ema20, ema50, macd, adx = (float(row[f"{prefix}_{name}"]) for name in names)
    except (KeyError, TypeError, ValueError):
        return None
    if not all(np.isfinite(value) for value in (close, ema20, ema50, macd, adx)):
        return None
    if close > ema20 > ema50 and macd > 0 and adx >= 16:
        return Decision.BUY
    if close < ema20 < ema50 and macd < 0 and adx >= 16:
        return Decision.SELL
    return None


def _regime_opposes(regime: MarketRegime, direction: Decision) -> bool:
    return (direction == Decision.BUY and regime == MarketRegime.TRENDING_DOWN) or (
        direction == Decision.SELL and regime == MarketRegime.TRENDING_UP
    )


class ScalperM5TrendPullbackStrategy(IndependentStrategy):
    """Closed-M5 pullback with closed-M15 directional context.

    H1/H4 are intentionally not universal gates. Their disagreement is emitted
    later by the feed as a visible risk warning.
    """

    strategy_id = "scalper_m5_trend_pullback"
    version = "2.0.0-research"

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        direction = _context_direction(row)
        rejections: list[str] = []
        if direction is None:
            rejections.append("closed M15 trend context is incomplete")

        close = primary_value(row, "close")
        open_price = primary_value(row, "open")
        high = primary_value(row, "high")
        low = primary_value(row, "low")
        ema20 = primary_value(row, "ema_20")
        ema50 = primary_value(row, "ema_50")
        slope = primary_value(row, "ema_20_slope")
        macd = primary_value(row, "macd_hist")
        rsi = primary_value(row, "rsi_14")
        atr = primary_value(row, "atr_14")
        volume_ratio = primary_value(row, "tick_volume_ratio")
        volatility = primary_value(row, "atr_percentile_100")

        finite = (
            all(
                np.isfinite(value)
                for value in (
                    close,
                    open_price,
                    high,
                    low,
                    ema20,
                    ema50,
                    slope,
                    macd,
                    rsi,
                    atr,
                    volume_ratio,
                    volatility,
                )
            )
            and atr > 0
        )
        if not finite:
            rejections.append("M5 indicators are invalid or uninitialized")

        trigger = False
        if finite and direction == Decision.BUY:
            trigger = (
                ema20 > ema50
                and slope > 0
                and macd > 0
                and low <= ema20 + 0.15 * atr
                and close > ema20
                and close > open_price
                and 48 <= rsi <= 72
            )
        elif finite and direction == Decision.SELL:
            trigger = (
                ema20 < ema50
                and slope < 0
                and macd < 0
                and high >= ema20 - 0.15 * atr
                and close < ema20
                and close < open_price
                and 28 <= rsi <= 52
            )
        if not trigger:
            rejections.append("closed M5 candle did not confirm the EMA20 pullback rejection")
        if finite and volume_ratio < 0.75:
            rejections.append("M5 tick-volume participation is below 0.75x")
        if finite and not 0.10 <= volatility <= 0.95:
            rejections.append("M5 volatility is outside the configured operating band")
        if direction is not None and _regime_opposes(regime, direction):
            rejections.append("persistent market regime opposes the pullback")

        return self._proposal(
            row,
            regime,
            direction,
            eligible=direction is not None and not _regime_opposes(regime, direction),
            entry_ok=trigger and finite and volume_ratio >= 0.75 and 0.10 <= volatility <= 0.95,
            eligibility=(
                "closed M15 EMA20/50, MACD and ADX directional context",
                "persistent regime must not strongly oppose the direction",
                "H1/H4 disagreement is a warning rather than a universal veto",
            ),
            conditions=(
                "closed M5 wick tests EMA20 and closes back in direction",
                "M5 EMA slope, MACD, RSI, volume and volatility confirm",
            ),
            invalidation=("M5 closes through EMA50 or the proposed swing/ATR stop",),
            rejections=rejections,
            holding_bars=24,
        )


class ScalperM5BreakoutRetestStrategy(IndependentStrategy):
    """Causal breakout/retest continuation using state created by prior bars."""

    strategy_id = "scalper_m5_breakout_retest"
    version = "2.0.0-research"

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        raw_direction = int(row.get("retest_direction", 0))
        direction = (
            Decision.BUY if raw_direction == 1 else Decision.SELL if raw_direction == -1 else None
        )
        reference = float(row.get("retest_reference_price", np.nan))
        breakout_time = row.get("retest_breakout_time")
        close = primary_value(row, "close")
        open_price = primary_value(row, "open")
        low = primary_value(row, "low")
        high = primary_value(row, "high")
        atr = primary_value(row, "atr_14")
        macd = primary_value(row, "macd_hist")
        volume_ratio = primary_value(row, "tick_volume_ratio")
        volatility = primary_value(row, "atr_percentile_100")
        finite = (
            all(
                np.isfinite(value)
                for value in (
                    reference,
                    close,
                    open_price,
                    low,
                    high,
                    atr,
                    macd,
                    volume_ratio,
                    volatility,
                )
            )
            and atr > 0
        )
        rejections: list[str] = []
        if direction is None or not finite or pd.isna(breakout_time):
            rejections.append("no causal breakout followed by a later closed-candle retest")

        trigger = False
        if finite and direction == Decision.BUY:
            trigger = low <= reference < close and close > open_price and macd > 0
        elif finite and direction == Decision.SELL:
            trigger = high >= reference > close and close < open_price and macd < 0
        if direction is not None and not trigger:
            rejections.append("retest candle did not close with directional momentum")
        if finite and volume_ratio < 0.80:
            rejections.append("breakout/retest participation is below 0.80x")
        if finite and not 0.15 <= volatility <= 0.96:
            rejections.append("breakout volatility is outside the configured operating band")
        if direction is not None and _regime_opposes(regime, direction):
            rejections.append("persistent market regime opposes the breakout")

        candidate = self._proposal(
            row,
            regime,
            direction,
            eligible=(direction is not None and finite and not _regime_opposes(regime, direction)),
            entry_ok=trigger and volume_ratio >= 0.80 and 0.15 <= volatility <= 0.96,
            eligibility=(
                "breakout is recorded on an earlier closed M5 candle",
                "retest occurs within six later closed M5 candles",
                "persistent regime must not strongly oppose the direction",
            ),
            conditions=(
                "retest trades through the reference and closes back beyond it",
                "M5 candle body, MACD, volume and volatility confirm",
            ),
            invalidation=("M5 closes back through the retested breakout reference",),
            rejections=rejections,
            holding_bars=24,
        )
        if candidate.accepted and candidate.entry is not None and candidate.direction is not None:
            buffer = 0.15 * atr
            stop = (
                min(reference - buffer, low - 0.05 * atr)
                if candidate.direction == Decision.BUY
                else max(reference + buffer, high + 0.05 * atr)
            )
            risk = abs(candidate.entry - stop)
            target = (
                candidate.entry + risk * self.reward_risk
                if candidate.direction == Decision.BUY
                else candidate.entry - risk * self.reward_risk
            )
            candidate = replace(candidate, stop=stop, target=target)
        return candidate


def scalper_v2_strategies(reward_risk: float = 1.5) -> tuple[IndependentStrategy, ...]:
    return (
        ScalperM5TrendPullbackStrategy(reward_risk),
        ScalperM5BreakoutRetestStrategy(reward_risk),
    )
