from __future__ import annotations

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime, StrategyCandidate, StructureEvent
from goldbot.phase2.strategies import (
    BreakoutRetestStrategy,
    FastScalperStrategy,
    IndependentStrategy,
    MomentumBurstStrategy,
    QuickProfitStrategy,
    RangeReversalStrategy,
    TrendFollowingStrategy,
    TrendPullbackStrategy,
    primary_value,
)


def _trend(row: pd.Series, prefix: str) -> int:
    if row[f"{prefix}_ema_20"] > row[f"{prefix}_ema_50"] and row[f"{prefix}_macd_hist"] > 0:
        return 1
    if row[f"{prefix}_ema_20"] < row[f"{prefix}_ema_50"] and row[f"{prefix}_macd_hist"] < 0:
        return -1
    return 0


class M5TrendPullbackStrategy(IndependentStrategy):
    strategy_id = "m5_ema_pullback"
    version = "1.0.0-experimental"

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        h1, m15 = _trend(row, "h1"), _trend(row, "context_m15")
        direction = Decision.BUY if h1 == m15 == 1 else Decision.SELL if h1 == m15 == -1 else None
        atr = primary_value(row, "atr_14")
        close = primary_value(row, "close")
        low = primary_value(row, "low")
        high = primary_value(row, "high")
        ema20 = primary_value(row, "ema_20")
        ema50 = primary_value(row, "ema_50")
        pullback = (
            direction == Decision.BUY and low <= ema20 + 0.15 * atr and close > ema20 > ema50
        ) or (direction == Decision.SELL and high >= ema20 - 0.15 * atr and close < ema20 < ema50)
        rejections: list[str] = []
        if direction is None:
            rejections.append("H1 and closed M15 trend do not agree")
        if not pullback:
            rejections.append("M5 did not reject EMA20 in trend direction")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=direction is not None,
            entry_ok=pullback,
            eligibility=("H1 and closed M15 EMA20/50 trend agree",),
            conditions=("closed M5 pullback rejects EMA20",),
            invalidation=("close through EMA50 or ATR stop",),
            rejections=rejections,
            holding_bars=48,
        )


class M5LiquiditySweepShiftStrategy(IndependentStrategy):
    strategy_id = "m5_liquidity_sweep_shift"
    version = "1.0.0-experimental"

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        close = primary_value(row, "close")
        low = primary_value(row, "low")
        high = primary_value(row, "high")
        support = primary_value(row, "prior_support_20")
        resistance = primary_value(row, "prior_resistance_20")
        bullish = (
            low < support
            and close > support
            and primary_value(row, "macd_hist") > 0
            and primary_value(row, "ema_20_slope") > 0
        )
        bearish = (
            high > resistance
            and close < resistance
            and primary_value(row, "macd_hist") < 0
            and primary_value(row, "ema_20_slope") < 0
        )
        direction = Decision.BUY if bullish else Decision.SELL if bearish else None
        reasons = [] if direction else ["no closed-candle sweep plus momentum structure shift"]
        return self._proposal(
            row,
            regime,
            direction,
            eligible=regime != MarketRegime.UNCERTAIN,
            entry_ok=direction is not None,
            eligibility=("classified non-uncertain regime",),
            conditions=("wick through prior 20-bar level, close back inside, MACD/slope shift",),
            invalidation=("close beyond swept extreme",),
            rejections=reasons,
            holding_bars=36,
        )


class M5OpeningRangeBreakoutStrategy(IndependentStrategy):
    strategy_id = "m5_opening_range_breakout"
    version = "1.0.0-experimental"
    range_prefix = "opening_range"

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        close = primary_value(row, "close")
        high, low = (
            float(row.get(f"{self.range_prefix}_high", np.nan)),
            float(row.get(f"{self.range_prefix}_low", np.nan)),
        )
        vol = primary_value(row, "atr_percentile_100")
        active = bool(row.get(f"{self.range_prefix}_active", False))
        direction = (
            Decision.BUY
            if active and close > high
            else Decision.SELL
            if active and close < low
            else None
        )
        reasons: list[str] = []
        if not active:
            reasons.append("outside London/New York opening-range window")
        if vol < 0.60:
            reasons.append("volatility confirmation below 60th percentile")
        if direction is None:
            reasons.append("opening range not broken on a closed M5 candle")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=active and vol >= 0.60,
            entry_ok=direction is not None,
            eligibility=(
                "first two hours after a completed 30-minute London/New York opening range",
                "ATR percentile >= 0.60",
            ),
            conditions=("closed M5 breakout beyond opening range",),
            invalidation=("close back inside range",),
            rejections=reasons,
            holding_bars=36,
        )


class M5LocalOpenRangeBreakoutStrategy(M5OpeningRangeBreakoutStrategy):
    """Shadow-only challenger: the same breakout rule on the real London/New York opens.

    The original builds its ranges at fixed 07:00 and 13:00 UTC, which match the opens only
    in summer. This variant anchors them to London 08:00 and New York 09:30 local time, so
    they follow daylight saving. Entry, stop, target and filters are unchanged.
    """

    strategy_id = "m5_opening_range_breakout_local_open"
    version = "1.0.0-shadow-local-open"
    range_prefix = "opening_range_local"


class M5BreakoutRetestStrategy(IndependentStrategy):
    strategy_id = "m5_breakout_retest_continuation"
    version = "1.0.0-experimental"

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        direction_value = int(row.get("retest_direction", 0))
        direction = (
            Decision.BUY
            if direction_value == 1
            else Decision.SELL
            if direction_value == -1
            else None
        )
        allowed = regime in {
            MarketRegime.TRENDING_UP,
            MarketRegime.TRENDING_DOWN,
            MarketRegime.VOLATILITY_EXPANSION,
        }
        reasons: list[str] = []
        if not allowed:
            reasons.append("regime does not permit continuation")
        if direction is None:
            reasons.append("no confirmed breakout followed by closed-candle retest")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=allowed,
            entry_ok=direction is not None,
            eligibility=("trend or volatility-expansion regime",),
            conditions=("prior closed breakout and later M5 retest holds level",),
            invalidation=("close back through breakout level",),
            rejections=reasons,
            holding_bars=48,
        )


class M5RangeMeanReversionStrategy(IndependentStrategy):
    strategy_id = "m5_range_mean_reversion"
    version = "1.0.0-experimental"

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        close = primary_value(row, "close")
        atr = primary_value(row, "atr_14")
        rsi = primary_value(row, "rsi_14")
        support = primary_value(row, "prior_support_20")
        resistance = primary_value(row, "prior_resistance_20")
        direction = (
            Decision.BUY
            if abs(close - support) <= 0.25 * atr and rsi <= 35
            else Decision.SELL
            if abs(resistance - close) <= 0.25 * atr and rsi >= 65
            else None
        )
        reasons: list[str] = []
        if regime != MarketRegime.RANGING:
            reasons.append("confirmed persistent ranging regime is absent")
        if direction is None:
            reasons.append("price/RSI is not at a confirmed range extreme")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=regime == MarketRegime.RANGING,
            entry_ok=direction is not None,
            eligibility=("persistent RANGING regime only",),
            conditions=("M5 at 20-bar range extreme with RSI exhaustion",),
            invalidation=("close outside range extreme",),
            rejections=reasons,
            holding_bars=24,
        )


class EMACrossoverStrategy(IndependentStrategy):
    """9/21 EMA crossover strategy.

    The actual crossover is computed once per closed bar in the feature table
    (``ema_9_cross_up`` / ``ema_9_cross_down``) and read here. Because a
    crossover is a single-bar event, the same crossover can never be signalled
    twice. The ADX floor filters low-momentum conditions.
    """

    strategy_id = "m5_ema_crossover"
    version = "1.0.0-experimental"
    holding_bars = 48

    def __init__(
        self,
        reward_risk: float = 1.5,
        stop_atr: float = 1.25,
        minimum_adx: float = 18.0,
        maximum_volatility_percentile: float = 0.97,
        *,
        shadow_cross_only: bool = False,
    ) -> None:
        super().__init__(reward_risk, stop_atr)
        self.minimum_adx = minimum_adx
        self.maximum_volatility_percentile = maximum_volatility_percentile
        self.shadow_cross_only = shadow_cross_only
        if shadow_cross_only:
            self.version = "2.0.0-shadow-cross-only"

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        up, down = row.get("ema_9_cross_up"), row.get("ema_9_cross_down")
        cross_up = isinstance(up, (bool, np.bool_)) and bool(up)
        cross_down = isinstance(down, (bool, np.bool_)) and bool(down)
        direction = Decision.BUY if cross_up else Decision.SELL if cross_down else None
        atr = primary_value(row, "atr_14")

        reasons: list[str] = []
        if direction is None:
            reasons.append("no confirmed 9/21 EMA crossover on the closed bar")
        eligibility: tuple[str, ...] = ("closed-bar 9/21 EMA crossover",)
        eligible = direction is not None
        if not self.shadow_cross_only:
            adx = primary_value(row, "adx_14")
            volatility = primary_value(row, "atr_percentile_100")
            if direction is not None and np.isfinite(adx) and adx < self.minimum_adx:
                reasons.append(f"ADX {adx:.1f} below {self.minimum_adx} momentum floor")
            if np.isfinite(volatility) and volatility > self.maximum_volatility_percentile:
                reasons.append("abnormal volatility percentile")
            eligibility = (*eligibility, f"ADX >= {self.minimum_adx}")
            eligible = eligible and adx >= self.minimum_adx
        if not np.isfinite(atr) or atr <= 0:
            reasons.append("primary-timeframe ATR is invalid")

        return self._proposal(
            row,
            regime,
            direction,
            eligible=eligible,
            entry_ok=direction is not None,
            eligibility=eligibility,
            conditions=(
                "9 EMA crosses above 21 EMA for BUY",
                "9 EMA crosses below 21 EMA for SELL",
            ),
            invalidation=("close through the proposed ATR stop",),
            rejections=reasons,
            holding_bars=self.holding_bars,
        )


def experimental_m5_strategies(
    reward_risk: float = 1.5,
    *,
    include_ema_crossover: bool = False,
    ema_crossover_minimum_adx: float = 18.0,
) -> tuple[IndependentStrategy, ...]:
    strategies: list[IndependentStrategy] = [
        M5TrendPullbackStrategy(reward_risk),
        M5LiquiditySweepShiftStrategy(reward_risk),
        M5OpeningRangeBreakoutStrategy(reward_risk),
        M5BreakoutRetestStrategy(reward_risk),
        M5RangeMeanReversionStrategy(reward_risk),
    ]
    if include_ema_crossover:
        strategies.append(
            EMACrossoverStrategy(reward_risk, minimum_adx=ema_crossover_minimum_adx)
        )
    return tuple(strategies)


def default_strategies(
    reward_risk: float = 1.5,
    settings: Settings | None = None,
) -> tuple[IndependentStrategy, ...]:
    strategies: list[IndependentStrategy] = []

    if settings is None:
        return (
            TrendFollowingStrategy(reward_risk),
            TrendPullbackStrategy(reward_risk),
            BreakoutRetestStrategy(reward_risk),
            RangeReversalStrategy(reward_risk),
        )

    if settings.phase2_trend_following_enabled:
        strategies.append(TrendFollowingStrategy(reward_risk))
    if settings.phase2_trend_pullback_enabled:
        strategies.append(TrendPullbackStrategy(reward_risk))
    if settings.phase2_breakout_retest_enabled:
        strategies.append(BreakoutRetestStrategy(reward_risk))
    if settings.phase2_range_reversal_enabled:
        strategies.append(RangeReversalStrategy(reward_risk))
    if settings.phase2_ema_crossover_enabled:
        strategies.append(EMACrossoverStrategy(reward_risk))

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
