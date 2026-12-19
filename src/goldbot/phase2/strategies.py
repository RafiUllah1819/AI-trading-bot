from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.domain import Decision
from goldbot.phase2.domain import (
    MarketRegime,
    StrategyCandidate,
    StructureEvent,
    StructureEventType,
)


def primary_value(row: pd.Series, name: str) -> float:
    """Read the explicit primary-timeframe value with legacy fallback.

    Frozen Phase 1/2 datasets expose their primary candle as ``m15_*``. New
    scalper tables expose ``primary_*`` so M1/M5 code cannot accidentally read
    a higher-timeframe context column with a misleading historical name.
    """
    explicit = f"primary_{name}"
    legacy = f"m15_{name}"
    return float(row[explicit] if explicit in row.index else row[legacy])


class IndependentStrategy(ABC):
    strategy_id: str
    version = "1.0.0"

    def __init__(self, reward_risk: float = 1.5, stop_atr: float = 1.25) -> None:
        self.reward_risk = reward_risk
        self.stop_atr = stop_atr

    @abstractmethod
    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate: ...

    def _proposal(
        self,
        row: pd.Series,
        regime: MarketRegime,
        direction: Decision | None,
        *,
        eligible: bool,
        entry_ok: bool,
        eligibility: tuple[str, ...],
        conditions: tuple[str, ...],
        invalidation: tuple[str, ...],
        rejections: list[str],
        event_ids: tuple[str, ...] = (),
        holding_bars: int = 24,
    ) -> StrategyCandidate:
        close = primary_value(row, "close")
        atr = primary_value(row, "atr_14")
        if not np.isfinite(atr) or atr <= 0:
            rejections.append("primary-timeframe ATR is invalid")
        entry: float | None = None
        stop: float | None = None
        target: float | None = None
        if direction is not None and np.isfinite(atr) and atr > 0:
            entry = close
            if direction == Decision.BUY:
                stop = min(
                    close - self.stop_atr * atr,
                    primary_value(row, "swing_low_5"),
                )
                target = close + (close - stop) * self.reward_risk
            else:
                stop = max(
                    close + self.stop_atr * atr,
                    primary_value(row, "swing_high_5"),
                )
                target = close - (stop - close) * self.reward_risk
        accepted = eligible and entry_ok and not rejections and direction is not None
        return StrategyCandidate(
            strategy_id=self.strategy_id,
            strategy_version=self.version,
            eligible=eligible,
            accepted=accepted,
            direction=direction,
            entry=entry,
            stop=stop,
            target=target,
            expected_holding_bars=holding_bars,
            eligibility_requirements=eligibility,
            entry_conditions=conditions,
            invalidation_conditions=invalidation,
            rejection_reasons=tuple(rejections),
            regime=regime,
            structure_event_ids=event_ids,
        )


class TrendFollowingStrategy(IndependentStrategy):
    strategy_id = "trend_following"

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        eligibility = (
            "regime is TRENDING_UP or TRENDING_DOWN",
            "H1 ADX is at least 20",
            "H4 and H1 directional evidence agrees",
        )
        eligible = regime in {MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN}
        direction = (
            Decision.BUY
            if regime == MarketRegime.TRENDING_UP
            else Decision.SELL
            if regime == MarketRegime.TRENDING_DOWN
            else None
        )
        rejections: list[str] = []
        if not eligible:
            rejections.append("trend regime is not active")
        momentum = (
            direction == Decision.BUY
            and row["m15_close"] > row["m15_ema_20"]
            and row["m15_macd_hist"] > 0
            and 52 <= row["m15_rsi_14"] <= 72
        ) or (
            direction == Decision.SELL
            and row["m15_close"] < row["m15_ema_20"]
            and row["m15_macd_hist"] < 0
            and 28 <= row["m15_rsi_14"] <= 48
        )
        if not momentum:
            rejections.append("M15 momentum does not confirm the trend")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=eligible,
            entry_ok=momentum,
            eligibility=eligibility,
            conditions=("M15 close, MACD histogram and RSI confirm direction",),
            invalidation=("M15 closes through the proposed ATR/swing stop",),
            rejections=rejections,
        )


class TrendPullbackStrategy(IndependentStrategy):
    strategy_id = "trend_pullback"

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        eligible = regime in {MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN}
        direction = (
            Decision.BUY
            if regime == MarketRegime.TRENDING_UP
            else Decision.SELL
            if regime == MarketRegime.TRENDING_DOWN
            else None
        )
        atr = float(row["m15_atr_14"])
        ema = float(row["m15_ema_20"])
        close = float(row["m15_close"])
        rejections: list[str] = []
        if not eligible:
            rejections.append("trend regime is not active")
        pullback = (
            direction == Decision.BUY
            and float(row["low"]) <= ema + 0.20 * atr
            and close > ema
            and close > float(row["open"])
        ) or (
            direction == Decision.SELL
            and float(row["high"]) >= ema - 0.20 * atr
            and close < ema
            and close < float(row["open"])
        )
        if not pullback:
            rejections.append("no closed-candle EMA pullback rejection")
        opposing_choch = any(
            event.event_type == StructureEventType.CHOCH and event.direction != direction
            for event in events
        )
        if opposing_choch:
            rejections.append("active CHOCH opposes the pullback direction")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=eligible,
            entry_ok=pullback and not opposing_choch,
            eligibility=("persistent trending regime", "no active opposing CHOCH"),
            conditions=("M15 trades into EMA20 and closes back with the trend",),
            invalidation=("close beyond the pullback swing/ATR stop",),
            rejections=rejections,
            event_ids=tuple(
                event.event_id for event in events if event.event_type == StructureEventType.CHOCH
            ),
        )


class BreakoutRetestStrategy(IndependentStrategy):
    strategy_id = "breakout_retest"

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        eligible = regime in {
            MarketRegime.TRENDING_UP,
            MarketRegime.TRENDING_DOWN,
            MarketRegime.VOLATILITY_EXPANSION,
        }
        retests = [event for event in events if event.event_type == StructureEventType.RETEST]
        latest = retests[-1] if retests else None
        direction = latest.direction if latest is not None else None
        rejections: list[str] = []
        if not eligible:
            rejections.append("regime does not allow breakout/retest entries")
        if latest is None:
            rejections.append("no active confirmed breakout retest")
        if direction == Decision.BUY and regime == MarketRegime.TRENDING_DOWN:
            rejections.append("bullish retest conflicts with downtrend regime")
        if direction == Decision.SELL and regime == MarketRegime.TRENDING_UP:
            rejections.append("bearish retest conflicts with uptrend regime")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=eligible,
            entry_ok=latest is not None,
            eligibility=("trend or volatility-expansion regime",),
            conditions=("confirmed breakout followed by a closed-candle retest",),
            invalidation=("close back through the breakout level",),
            rejections=rejections,
            event_ids=(latest.event_id,) if latest is not None else (),
            holding_bars=16,
        )


class RangeReversalStrategy(IndependentStrategy):
    strategy_id = "range_reversal"

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        eligible = regime == MarketRegime.RANGING
        sweeps = [
            event for event in events if event.event_type == StructureEventType.LIQUIDITY_SWEEP
        ]
        latest = sweeps[-1] if sweeps else None
        direction = latest.direction if latest is not None else None
        rsi = float(row["m15_rsi_14"])
        oscillator_ok = (direction == Decision.BUY and rsi <= 45) or (
            direction == Decision.SELL and rsi >= 55
        )
        rejections: list[str] = []
        if not eligible:
            rejections.append("market is not classified as ranging")
        if latest is None:
            rejections.append("no active observable pivot sweep")
        if not oscillator_ok:
            rejections.append("RSI does not confirm range rejection")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=eligible,
            entry_ok=latest is not None and oscillator_ok,
            eligibility=("persistent RANGING regime",),
            conditions=("confirmed pivot sweep and RSI rejection",),
            invalidation=("close beyond the swept extreme/ATR stop",),
            rejections=rejections,
            event_ids=(latest.event_id,) if latest is not None else (),
            holding_bars=12,
        )


class FastScalperStrategy(IndependentStrategy):
    """Fast scalping strategy for quick profits in trending markets with tight stops."""
    strategy_id = "fast_scalper"
    version = "1.0.0"

    def __init__(
        self,
        reward_risk: float = 1.5,
        stop_atr: float = 1.25,
        profit_target_usd: float = 3.0,
        stop_loss_usd: float = 4.0,
        max_hold_seconds: int = 180,
        min_spread_points: int = 20,
        adx_threshold: float = 25.0,
    ) -> None:
        super().__init__(reward_risk, stop_atr)
        self.profit_target_usd = profit_target_usd
        self.stop_loss_usd = stop_loss_usd
        self.max_hold_seconds = max_hold_seconds
        self.min_spread_points = min_spread_points
        self.adx_threshold = adx_threshold

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        # Only trade in trending or volatility expansion regimes
        eligible = regime in {
            MarketRegime.TRENDING_UP,
            MarketRegime.TRENDING_DOWN,
            MarketRegime.VOLATILITY_EXPANSION,
        }

        # Direction follows regime
        direction = (
            Decision.BUY if regime in {MarketRegime.TRENDING_UP, MarketRegime.VOLATILITY_EXPANSION}
            else Decision.SELL if regime == MarketRegime.TRENDING_DOWN
            else None
        )

        # For VOLATILITY_EXPANSION, use momentum to determine direction
        if regime == MarketRegime.VOLATILITY_EXPANSION:
            macd_hist = float(row.get("m15_macd_hist", 0))
            direction = Decision.BUY if macd_hist > 0 else Decision.SELL

        rejections: list[str] = []
        if not eligible:
            rejections.append("regime not suitable for fast scalping")

        # Spread filter
        spread = float(row.get("spread", 0))
        if spread > self.min_spread_points:
            rejections.append(f"spread {spread:.0f} > max {self.min_spread_points}")

        # ADX filter
        adx = float(row.get("h1_adx_14", 0))
        if adx < self.adx_threshold:
            rejections.append(f"ADX {adx:.1f} < threshold {self.adx_threshold}")

        # Momentum confirmation
        macd_hist = float(row.get("m15_macd_hist", 0))
        rsi = float(row.get("m15_rsi_14", 50))
        momentum_ok = False
        if direction == Decision.BUY:
            momentum_ok = macd_hist > 0 and rsi > 50 and rsi < 80
        else:
            momentum_ok = macd_hist < 0 and rsi < 50 and rsi > 20
        if not momentum_ok:
            rejections.append("momentum does not confirm direction")

        # Use fixed USD targets converted to price distance
        close = primary_value(row, "close")
        atr = primary_value(row, "atr_14")

        # Convert USD to price distance (approximate: 1 USD ≈ 0.01 points for 0.01 lot)
        # This is a simplification - actual conversion depends on tick value
        point = float(row.get("m15_point", 0.01)) if "m15_point" in row.index else 0.01
        tick_value = 1.0  # Approximate
        target_distance = self.profit_target_usd / (0.01 * tick_value) * point
        stop_distance = self.stop_loss_usd / (0.01 * tick_value) * point

        # Fallback to ATR-based if USD conversion fails
        if not (target_distance > 0 and stop_distance > 0):
            target_distance = self.reward_risk * self.stop_atr * atr
            stop_distance = self.stop_atr * atr

        entry = close
        if direction == Decision.BUY:
            stop = close - stop_distance
            target = close + target_distance
        else:
            stop = close + stop_distance
            target = close - target_distance

        entry_ok = momentum_ok and eligible and spread <= self.min_spread_points and adx >= self.adx_threshold

        return self._proposal(
            row,
            regime,
            direction,
            eligible=eligible,
            entry_ok=entry_ok,
            eligibility=(
                f"regime is {regime.value}",
                f"ADX >= {self.adx_threshold}",
                f"spread <= {self.min_spread_points}",
                "momentum confirms direction",
            ),
            conditions=("MACD histogram and RSI confirm direction",),
            invalidation=(f"close beyond {self.stop_loss_usd} USD stop", f"max hold {self.max_hold_seconds}s"),
            rejections=rejections,
            holding_bars=min(12, max(1, self.max_hold_seconds // 60)),  # Convert seconds to M5 bars
        )


class QuickProfitStrategy(IndependentStrategy):
    """Quick profit booking - take partial profits early, trail the rest."""
    strategy_id = "quick_profit"
    version = "1.0.0"

    def __init__(
        self,
        reward_risk: float = 1.5,
        stop_atr: float = 1.25,
        target_r: float = 0.5,
        trailing_trigger_r: float = 0.3,
        trailing_step_r: float = 0.1,
        max_hold_minutes: int = 30,
    ) -> None:
        super().__init__(reward_risk, stop_atr)
        self.target_r = target_r
        self.trailing_trigger_r = trailing_trigger_r
        self.trailing_step_r = trailing_step_r
        self.max_hold_minutes = max_hold_minutes

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        # Works in any regime with sufficient momentum
        eligible = regime in {
            MarketRegime.TRENDING_UP,
            MarketRegime.TRENDING_DOWN,
            MarketRegime.VOLATILITY_EXPANSION,
            MarketRegime.RANGING,
        }

        # Direction from structure events or regime
        direction = None
        if regime == MarketRegime.TRENDING_UP:
            direction = Decision.BUY
        elif regime == MarketRegime.TRENDING_DOWN:
            direction = Decision.SELL
        elif regime == MarketRegime.VOLATILITY_EXPANSION:
            macd_hist = float(row.get("m15_macd_hist", 0))
            direction = Decision.BUY if macd_hist > 0 else Decision.SELL
        elif regime == MarketRegime.RANGING:
            # In ranging, use RSI for mean reversion
            rsi = float(row.get("m15_rsi_14", 50))
            if rsi < 40:
                direction = Decision.BUY
            elif rsi > 60:
                direction = Decision.SELL

        rejections: list[str] = []
        if direction is None:
            rejections.append("no clear direction from regime/RSI")

        # Momentum check
        macd_hist = float(row.get("m15_macd_hist", 0))
        if direction == Decision.BUY and macd_hist <= 0:
            rejections.append("MACD histogram not bullish for BUY")
        if direction == Decision.SELL and macd_hist >= 0:
            rejections.append("MACD histogram not bearish for SELL")

        close = primary_value(row, "close")
        atr = primary_value(row, "atr_14")

        if not np.isfinite(atr) or atr <= 0:
            rejections.append("ATR invalid")

        stop_distance = self.stop_atr * atr
        target_distance = self.target_r * stop_distance

        if direction == Decision.BUY:
            entry = close
            stop = close - stop_distance
            target = close + target_distance
        else:
            entry = close
            stop = close + stop_distance
            target = close - target_distance

        entry_ok = direction is not None and not rejections

        return self._proposal(
            row,
            regime,
            direction,
            eligible=eligible,
            entry_ok=entry_ok,
            eligibility=(
                f"regime is {regime.value}",
                "momentum confirms direction",
            ),
            conditions=(
                f"take profit at {self.target_r}R",
                f"trail stop after {self.trailing_trigger_r}R",
                f"trail step {self.trailing_step_r}R",
                f"max hold {self.max_hold_minutes} min",
            ),
            invalidation=("close beyond ATR stop",),
            rejections=rejections,
            holding_bars=min(24, self.max_hold_minutes // 15),  # M15 bars
        )


class MomentumBurstStrategy(IndependentStrategy):
    """Momentum burst scalper for explosive moves on M1 timeframe."""
    strategy_id = "momentum_burst"
    version = "1.0.0"

    def __init__(
        self,
        reward_risk: float = 1.5,
        stop_atr: float = 1.25,
        profit_target_usd: float = 5.0,
        stop_loss_usd: float = 5.0,
        adx_min: float = 30.0,
        max_hold_seconds: int = 120,
    ) -> None:
        super().__init__(reward_risk, stop_atr)
        self.profit_target_usd = profit_target_usd
        self.stop_loss_usd = stop_loss_usd
        self.adx_min = adx_min
        self.max_hold_seconds = max_hold_seconds

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        # Only in strong trending or volatility expansion
        eligible = regime in {
            MarketRegime.TRENDING_UP,
            MarketRegime.TRENDING_DOWN,
            MarketRegime.VOLATILITY_EXPANSION,
        }

        adx = float(row.get("h1_adx_14", 0))
        if adx < self.adx_min:
            eligible = False

        # Direction from regime + momentum
        direction = None
        macd_hist = float(row.get("m15_macd_hist", 0))
        rsi = float(row.get("m15_rsi_14", 50))

        if regime == MarketRegime.TRENDING_UP and macd_hist > 0 and rsi > 55:
            direction = Decision.BUY
        elif regime == MarketRegime.TRENDING_DOWN and macd_hist < 0 and rsi < 45:
            direction = Decision.SELL
        elif regime == MarketRegime.VOLATILITY_EXPANSION:
            direction = Decision.BUY if macd_hist > 0 else Decision.SELL

        rejections: list[str] = []
        if not eligible:
            rejections.append(f"regime not suitable or ADX {adx:.1f} < {self.adx_min}")
        if direction is None:
            rejections.append("no clear momentum direction")

        # Strong momentum required
        macd_hist_abs = abs(macd_hist)
        macd_threshold = float(row.get("m15_macd_hist_std", 0.1))  # Would need this feature
        if macd_hist_abs < 0.05:  # Placeholder threshold
            rejections.append("momentum too weak for burst entry")

        close = primary_value(row, "close")
        atr = primary_value(row, "atr_14")

        # USD to price distance (simplified)
        point = 0.01
        tick_value = 1.0
        target_distance = self.profit_target_usd / (0.01 * tick_value) * point
        stop_distance = self.stop_loss_usd / (0.01 * tick_value) * point

        if direction == Decision.BUY:
            entry = close
            stop = close - stop_distance
            target = close + target_distance
        else:
            entry = close
            stop = close + stop_distance
            target = close - target_distance

        entry_ok = eligible and direction is not None and not rejections

        return self._proposal(
            row,
            regime,
            direction,
            eligible=eligible,
            entry_ok=entry_ok,
            eligibility=(
                f"regime is {regime.value}",
                f"ADX >= {self.adx_min}",
                "strong momentum burst detected",
            ),
            conditions=(
                f"target {self.profit_target_usd} USD",
                f"stop {self.stop_loss_usd} USD",
                f"max hold {self.max_hold_seconds}s",
            ),
            invalidation=("momentum fades", "close beyond stop"),
            rejections=rejections,
            holding_bars=min(4, max(1, self.max_hold_seconds // 60)),  # M1 bars
        )


def default_strategies(
    reward_risk: float = 1.5,
    settings: Settings | None = None,
) -> tuple[IndependentStrategy, ...]:
    strategies = []

    if settings is None:
        # Backward compatibility - return all original strategies
        return (
            TrendFollowingStrategy(reward_risk),
            TrendPullbackStrategy(reward_risk),
            BreakoutRetestStrategy(reward_risk),
            RangeReversalStrategy(reward_risk),
        )

    # Only add enabled strategies
    if settings.phase2_trend_following_enabled:
        strategies.append(TrendFollowingStrategy(reward_risk))
    if settings.phase2_trend_pullback_enabled:
        strategies.append(TrendPullbackStrategy(reward_risk))
    if settings.phase2_breakout_retest_enabled:
        strategies.append(BreakoutRetestStrategy(reward_risk))
    if settings.phase2_range_reversal_enabled:
        strategies.append(RangeReversalStrategy(reward_risk))

    # NEW: Fast scalping strategies
    if settings.fast_scalper_enabled:
        strategies.append(FastScalperStrategy(
            reward_risk=reward_risk,
            profit_target_usd=settings.fast_scalper_profit_target_usd,
            stop_loss_usd=settings.fast_scalper_stop_loss_usd,
            max_hold_seconds=settings.fast_scalper_max_hold_seconds,
            min_spread_points=settings.fast_scalper_min_spread_points,
            adx_threshold=settings.fast_scalper_adx_threshold,
        ))

    if settings.quick_profit_enabled:
        strategies.append(QuickProfitStrategy(
            reward_risk=reward_risk,
            target_r=settings.quick_profit_target_r,
            trailing_trigger_r=settings.quick_profit_trailing_trigger_r,
            trailing_step_r=settings.quick_profit_trailing_step_r,
            max_hold_minutes=settings.quick_profit_max_hold_minutes,
        ))

    if settings.momentum_burst_enabled:
        strategies.append(MomentumBurstStrategy(
            reward_risk=reward_risk,
            profit_target_usd=settings.momentum_burst_profit_target_usd,
            stop_loss_usd=settings.momentum_burst_stop_loss_usd,
            adx_min=settings.momentum_burst_adx_min,
            max_hold_seconds=settings.momentum_burst_max_hold_seconds,
        ))

    return tuple(strategies)
