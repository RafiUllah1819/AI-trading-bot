from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime, StrategyCandidate, StructureEvent
from goldbot.phase2.strategies import IndependentStrategy, primary_value


def _momentum_check(row: pd.Series) -> tuple[Decision | None, list[str]]:
    names = ("close", "ema_20", "ema_50", "macd_hist", "rsi_14", "adx_14")
    values = [primary_value(row, name) for name in names]
    missing = [name for name, value in zip(names, values, strict=True) if not np.isfinite(value)]
    if missing:
        return None, ["missing indicator data: " + ", ".join(missing)]
    close, ema20, ema50, macd, rsi, adx = values
    if close > ema20 > ema50:
        side, lower, upper = Decision.BUY, 52, 72
    elif close < ema20 < ema50:
        side, lower, upper = Decision.SELL, 28, 48
    else:
        return None, ["close and EMA20/50 do not align"]
    reasons = []
    if (macd <= 0 if side == Decision.BUY else macd >= 0):
        reasons.append(f"MACD histogram does not confirm {side.value}")
    if not lower <= rsi <= upper:
        reasons.append(f"RSI outside {lower}–{upper} for {side.value}")
    if adx < 18:
        reasons.append("ADX below 18")
    return (None if reasons else side), reasons


def momentum_direction(row: pd.Series) -> Decision | None:
    """Return closed-primary-candle momentum without consulting H1/H4."""
    return _momentum_check(row)[0]


M15_EXTENSION_LIMIT_ATR = 2.0


class IntradayMomentumStrategy(IndependentStrategy):
    version = "1.0.0-experimental"

    def __init__(self, timeframe: str, reward_risk: float = 1.5) -> None:
        super().__init__(reward_risk)
        if timeframe not in {"M15", "M30"}:
            raise ValueError("intraday momentum timeframe must be M15 or M30")
        self.timeframe = timeframe
        self.strategy_id = f"{timeframe.lower()}_momentum_optional_h1"

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        del events
        direction, failures = _momentum_check(row)
        rejections = [f"closed {self.timeframe} {reason}" for reason in failures]
        conditions = (f"{self.timeframe} momentum closes with trend",)
        if self.strategy_id == "m15_momentum_optional_h1":
            conditions += (f"M15 close less than {M15_EXTENSION_LIMIT_ATR:.2f} ATR from EMA20",)
            atr = primary_value(row, "atr_14")
            if direction is not None and np.isfinite(atr) and atr > 0:
                distance = abs(primary_value(row, "close") - primary_value(row, "ema_20"))
                if distance >= M15_EXTENSION_LIMIT_ATR * atr:
                    rejections.append(
                        f"M15 {direction.value} skipped: close is {distance / atr:.3f} ATR "
                        f"from EMA20 (limit {M15_EXTENSION_LIMIT_ATR:.2f}). "
                        "Wait for a new M15 close closer to EMA20."
                    )
        return self._proposal(
            row,
            regime,
            direction,
            eligible=direction is not None,
            entry_ok=direction is not None,
            eligibility=(
                f"closed {self.timeframe} EMA20/50 trend",
                f"closed {self.timeframe} MACD, RSI and ADX momentum",
                "H1/H4 alignment is a warning, not an entry gate",
            ),
            conditions=conditions,
            invalidation=(f"{self.timeframe} closes through EMA50 or the proposed ATR/swing stop",),
            rejections=rejections,
            holding_bars=16 if self.timeframe == "M15" else 8,
        )


EXIT_VARIANT_VERSION = "1.0.0-shadow-exit-variant"


class ExitVariantIntradayMomentumStrategy(IntradayMomentumStrategy):
    """Shadow-only exit experiments on the unchanged momentum entry.

    ``target075`` takes profit at 0.75R. ``trail`` has a far 20R target and relies on the
    shadow engine's 1R trailing stop (see ``shadow_setups.TRAIL_SUFFIX``). The entry,
    initial stop and 4-hour expiry are identical to the base strategy, so the comparison
    isolates the exit rule.
    """

    REWARD_RISK = {"target075": 0.75, "trail": 20.0}

    def __init__(self, timeframe: str, variant: str) -> None:
        if variant not in self.REWARD_RISK:
            raise ValueError("exit variant must be target075 or trail")
        super().__init__(timeframe, self.REWARD_RISK[variant])
        self.strategy_id = f"{timeframe.lower()}_momentum_optional_h1_{variant}"
        self.version = EXIT_VARIANT_VERSION


class ConfirmedIntradayMomentumStrategy(IntradayMomentumStrategy):
    """Shadow-only challenger to ``IntradayMomentumStrategy``.

    The base rule re-signals on every closed bar of a trend, and its first bar lost in
    the 2-15 Dec shadow sample while later bars won. This variant only accepts a signal
    when the immediately preceding closed bar already satisfied the same momentum rule
    in the same direction, and optionally only inside a UTC session window. Neither
    condition looks ahead: both use bars that are closed at decision time.
    """

    SESSION_UTC_HOURS = (8, 20)

    def __init__(
        self, timeframe: str, reward_risk: float = 1.5, *, session_only: bool = False,
    ) -> None:
        super().__init__(timeframe, reward_risk)
        self.session_only = session_only
        suffix = "_confirmed_session" if session_only else "_confirmed"
        self.strategy_id = f"{timeframe.lower()}_momentum{suffix}"
        self.version = "1.0.0-shadow-challenger"

    def evaluate_confirmed(
        self,
        row: pd.Series,
        previous: pd.Series | None,
        regime: MarketRegime,
    ) -> StrategyCandidate:
        candidate = self.evaluate(row, regime, ())
        if candidate.direction is None:
            return candidate
        reasons = list(candidate.rejection_reasons)
        minutes = 15 if self.timeframe == "M15" else 30
        consecutive = False
        if previous is not None:
            gap = pd.Timestamp(row["decision_time"]) - pd.Timestamp(previous["decision_time"])
            consecutive = (
                gap == pd.Timedelta(minutes=minutes)
                and momentum_direction(previous) == candidate.direction
            )
        if not consecutive:
            reasons.append("previous closed bar did not confirm the same momentum")
        if self.session_only:
            stamp = pd.Timestamp(row["decision_time"])
            hour = (stamp.tz_convert("UTC") if stamp.tzinfo else stamp).hour
            low, high = self.SESSION_UTC_HOURS
            if not low <= hour < high:
                reasons.append("outside the 08:00-20:00 UTC session window")
        if len(reasons) == len(candidate.rejection_reasons):
            return candidate
        return replace(candidate, accepted=False, rejection_reasons=tuple(reasons))


class M15M30MomentumConfluenceStrategy(IndependentStrategy):
    strategy_id = "m15_m30_momentum_confluence_optional_h1"
    version = "1.0.0-experimental"

    def evaluate_pair(
        self,
        m15_row: pd.Series,
        m30_row: pd.Series,
        regime: MarketRegime,
    ) -> StrategyCandidate:
        m15_direction = momentum_direction(m15_row)
        m30_direction = momentum_direction(m30_row)
        direction = m15_direction if m15_direction == m30_direction else None
        rejections: list[str] = []
        if m15_direction is None:
            rejections.append("closed M15 momentum conditions are incomplete")
        if m30_direction is None:
            rejections.append("closed M30 momentum conditions are incomplete")
        if m15_direction is not None and m30_direction is not None and direction is None:
            rejections.append("M15 and M30 momentum disagree")
        return self._proposal(
            m15_row,
            regime,
            direction,
            eligible=direction is not None,
            entry_ok=direction is not None,
            eligibility=(
                "closed M15 and M30 momentum agree",
                "H1/H4 disagreement is reported as risk, not a veto",
            ),
            conditions=("M15 and M30 EMA/MACD/RSI/ADX momentum agree",),
            invalidation=("M15 closes through EMA50 or the proposed ATR/swing stop",),
            rejections=rejections,
            holding_bars=16,
        )

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        del events
        return self.evaluate_pair(row, row, regime)


def weighted_momentum_scores(row: pd.Series) -> tuple[float, float] | None:
    """Independent closed-candle evidence, not calibrated win probabilities.

    Scores are fractions of weighted bullish/bearish evidence, not predictions.
    No H1/H4 data is consulted. Non-finite or missing data fails closed.
    """
    try:
        close, ema20, ema50, macd, rsi, adx = (
            primary_value(row, name)
            for name in ("close", "ema_20", "ema_50", "macd_hist", "rsi_14", "adx_14")
        )
    except (KeyError, ValueError, TypeError):
        return None
    if (
        not all(np.isfinite(v) for v in (close, ema20, ema50, macd, rsi, adx))
        or not 0 <= rsi <= 100
        or adx < 0
    ):
        return None
    # Weights sum to 1.0. Trend/momentum direction is necessary but not sufficient.
    bullish = (
        0.35 * (close > ema20 > ema50)
        + 0.30 * (macd > 0)
        + 0.20 * (52 <= rsi <= 72)
        + 0.15 * (adx >= 18)
    )
    bearish = (
        0.35 * (close < ema20 < ema50)
        + 0.30 * (macd < 0)
        + 0.20 * (28 <= rsi <= 48)
        + 0.15 * (adx >= 18)
    )
    return round(float(bullish), 4), round(float(bearish), 4)


M5_WEIGHTED_FIXED_VERSION = "0.2.0-shadow-fixed-3-7"
M5_WEIGHTED_FIXED_TARGET = 3.0
M5_WEIGHTED_FIXED_STOP = 7.0


class WeightedIntradayMomentumStrategy(IndependentStrategy):
    """Research-only alternative to strict all-indicator momentum.

    A directional EMA or MACD trigger is mandatory; the score threshold is
    uncalibrated and must be evaluated on untouched historical/forward data.
    """

    version = "0.1.0-research"

    def __init__(
        self, timeframe: str, reward_risk: float = 1.5, threshold: float = 0.70, *,
        fixed_m5_exits: bool = False,
    ) -> None:
        super().__init__(reward_risk)
        if timeframe not in {"M5", "M15", "M30"}:
            raise ValueError("weighted timeframe must be M5, M15 or M30")
        if not 0.5 < threshold <= 1.0:
            raise ValueError("threshold must be in (0.5, 1.0]")
        self.timeframe = timeframe
        self.threshold = threshold
        self.strategy_id = f"{timeframe.lower()}_weighted_momentum_research"
        if timeframe == "M5" and fixed_m5_exits:
            self.version = M5_WEIGHTED_FIXED_VERSION

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        scores = weighted_momentum_scores(row)
        direction = None
        reasons: list[str] = []
        if scores is None:
            reasons.append("missing or invalid closed-candle indicators")
        else:
            buy, sell = scores
            if buy >= self.threshold and buy > sell:
                direction = Decision.BUY
            elif sell >= self.threshold and sell > buy:
                direction = Decision.SELL
            else:
                reasons.append(
                    "weighted evidence below threshold: "
                    f"BUY={buy:.2f}, SELL={sell:.2f}; required={self.threshold:.2f}"
                )
            # A directional EMA or MACD condition must be present even if
            # other indicators score well; avoid ADX/RSI-only entries.
            if direction is not None:
                close = primary_value(row, "close")
                ema20 = primary_value(row, "ema_20")
                ema50 = primary_value(row, "ema_50")
                macd = primary_value(row, "macd_hist")
                directional = (
                    (close > ema20 > ema50 or macd > 0)
                    if direction == Decision.BUY
                    else (close < ema20 < ema50 or macd < 0)
                )
                if not directional:
                    direction = None
                    reasons.append("no directional EMA/MACD trigger")
        proposal = self._proposal(
            row,
            regime,
            direction,
            eligible=direction is not None,
            entry_ok=direction is not None,
            eligibility=(
                f"{self.timeframe} weighted EMA/MACD/RSI/ADX evidence >= {self.threshold:.2f}",
                "independent primary timeframe; H1/H4 are context only",
            ),
            conditions=("closed-candle directional EMA or MACD trigger",),
            invalidation=("primary candle closes through EMA50 or ATR/swing stop",),
            rejections=reasons,
            holding_bars={"M5": 24, "M15": 16, "M30": 8}[self.timeframe],
        )
        if self.version != M5_WEIGHTED_FIXED_VERSION or proposal.entry is None:
            return proposal
        sign = 1 if direction == Decision.BUY else -1
        return replace(
            proposal,
            stop=proposal.entry - sign * M5_WEIGHTED_FIXED_STOP,
            target=proposal.entry + sign * M5_WEIGHTED_FIXED_TARGET,
            invalidation_conditions=("primary candle closes through EMA50 or fixed stop",),
        )


class RsiReversalStrategy(IndependentStrategy):
    """Closed-candle RSI recovery strategy for research/shadow evaluation.

    This intentionally implements a simple, reproducible RSI rule rather than
    describing an AI model.  A signal is available only after the second candle
    has closed, so an intra-candle touch of 30/70 can never qualify.
    """

    version = "0.1.0-shadow"

    def __init__(
        self,
        timeframe: str,
        reward_risk: float = 1.5,
        *,
        oversold: float = 30.0,
        overbought: float = 70.0,
        require_ema_trend: bool = False,
    ) -> None:
        super().__init__(reward_risk)
        if timeframe not in {"M5", "M15"}:
            raise ValueError("RSI reversal timeframe must be M5 or M15")
        if not 0.0 < oversold < 50.0 < overbought < 100.0:
            raise ValueError("RSI levels must satisfy 0 < oversold < 50 < overbought < 100")
        self.timeframe = timeframe
        self.oversold = oversold
        self.overbought = overbought
        self.require_ema_trend = require_ema_trend
        suffix = "_ema50" if require_ema_trend else ""
        self.strategy_id = f"{timeframe.lower()}_rsi14_reversal{suffix}_shadow"

    def evaluate_pair(
        self,
        previous: pd.Series,
        current: pd.Series,
        regime: MarketRegime,
    ) -> StrategyCandidate:
        reasons: list[str] = []
        direction: Decision | None = None
        try:
            previous_rsi = primary_value(previous, "rsi_14")
            current_rsi = primary_value(current, "rsi_14")
        except (KeyError, TypeError, ValueError):
            previous_rsi = current_rsi = float("nan")

        if (
            not np.isfinite(previous_rsi)
            or not np.isfinite(current_rsi)
            or not 0.0 <= previous_rsi <= 100.0
            or not 0.0 <= current_rsi <= 100.0
        ):
            reasons.append("closed-candle RSI values are missing or invalid")
        elif previous_rsi <= self.oversold < current_rsi:
            direction = Decision.BUY
        elif previous_rsi >= self.overbought > current_rsi:
            direction = Decision.SELL
        else:
            reasons.append(
                "no closed-candle RSI recovery cross: "
                f"previous={previous_rsi:.2f}, current={current_rsi:.2f}"
            )

        if direction is not None and self.require_ema_trend:
            close = primary_value(current, "close")
            ema50 = primary_value(current, "ema_50")
            trend_ok = (direction == Decision.BUY and close >= ema50) or (
                direction == Decision.SELL and close <= ema50
            )
            if not trend_ok:
                reasons.append("closed price does not confirm the optional EMA50 trend filter")
                direction = None

        return self._proposal(
            current,
            regime,
            direction,
            eligible=direction is not None,
            entry_ok=direction is not None,
            eligibility=(
                f"previous and current {self.timeframe} candles are fully closed",
                f"RSI(14) recovery through {self.oversold:.0f}/{self.overbought:.0f}",
                (
                    "closed price agrees with EMA50 direction"
                    if self.require_ema_trend
                    else "EMA trend filter is observation-only"
                ),
            ),
            conditions=(
                f"BUY: RSI(14) crosses above {self.oversold:.0f} after oversold",
                f"SELL: RSI(14) crosses below {self.overbought:.0f} after overbought",
            ),
            invalidation=(
                f"{self.timeframe} closes through the proposed ATR/swing stop",
            ),
            rejections=reasons,
            holding_bars=24 if self.timeframe == "M5" else 16,
        )

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        del events
        previous = row.copy()
        previous_key = (
            "primary_previous_rsi_14"
            if "primary_previous_rsi_14" in row.index
            else "m15_previous_rsi_14"
        )
        if previous_key not in row.index:
            return self._proposal(
                row,
                regime,
                None,
                eligible=False,
                entry_ok=False,
                eligibility=("two fully closed primary-timeframe candles",),
                conditions=("RSI(14) recovery cross",),
                invalidation=("primary candle closes through the ATR/swing stop",),
                rejections=["previous closed-candle RSI is unavailable"],
                holding_bars=24 if self.timeframe == "M5" else 16,
            )
        target_key = "primary_rsi_14" if "primary_rsi_14" in row.index else "m15_rsi_14"
        previous[target_key] = float(row[previous_key])
        return self.evaluate_pair(previous, row, regime)
