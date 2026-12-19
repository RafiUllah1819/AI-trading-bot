from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime, StrategyCandidate, StructureEvent
from goldbot.phase2.strategies import IndependentStrategy, primary_value


class M1MicroMomentumStrategy(IndependentStrategy):
    """Causal M1 micro-momentum trigger with closed-M5 context.

    This is a research candidate generator, not evidence of profitability and
    not authorization for broker execution.
    """

    strategy_id = "m1_micro_momentum"
    version = "0.1.0-research"

    def __init__(self, reward_risk: float = 1.5) -> None:
        super().__init__(reward_risk=reward_risk, stop_atr=0.55)

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        if str(row.get("primary_timeframe", "")) != "M1":
            raise ValueError("M1 micro momentum requires an M1 primary row")

        names = (
            "open",
            "high",
            "low",
            "close",
            "ema_20",
            "ema_50",
            "ema_20_slope",
            "macd_hist",
            "rsi_14",
            "atr_14",
            "tick_volume_ratio",
            "atr_percentile_100",
        )
        values = {name: primary_value(row, name) for name in names}
        context_names = ("close", "ema_20", "ema_50", "macd_hist", "adx_14")
        try:
            context = {name: float(row[f"context_m5_{name}"]) for name in context_names}
        except (KeyError, TypeError, ValueError):
            context = {name: np.nan for name in context_names}
        finite = all(np.isfinite(value) for value in (*values.values(), *context.values()))
        rejections: list[str] = []
        if not finite or values["atr_14"] <= 0:
            rejections.append("M1 or closed-M5 indicators are invalid")

        m5_buy = (
            finite
            and context["close"] > context["ema_20"] > context["ema_50"]
            and context["macd_hist"] > 0
            and context["adx_14"] >= 16
        )
        m5_sell = (
            finite
            and context["close"] < context["ema_20"] < context["ema_50"]
            and context["macd_hist"] < 0
            and context["adx_14"] >= 16
        )
        direction = Decision.BUY if m5_buy else Decision.SELL if m5_sell else None
        if direction is None:
            rejections.append("closed M5 trend context is incomplete")

        atr = values["atr_14"]
        body = abs(values["close"] - values["open"])
        participation = values["tick_volume_ratio"] >= 0.90
        volatility = 0.15 <= values["atr_percentile_100"] <= 0.92
        body_ok = finite and 0.20 * atr <= body <= 1.20 * atr
        trigger = False
        if finite and direction == Decision.BUY:
            trigger = (
                values["close"] > values["open"]
                and values["close"] > values["ema_20"] > values["ema_50"]
                and values["ema_20_slope"] > 0
                and values["macd_hist"] > 0
                and 52 <= values["rsi_14"] <= 70
            )
        elif finite and direction == Decision.SELL:
            trigger = (
                values["close"] < values["open"]
                and values["close"] < values["ema_20"] < values["ema_50"]
                and values["ema_20_slope"] < 0
                and values["macd_hist"] < 0
                and 30 <= values["rsi_14"] <= 48
            )
        if not trigger:
            rejections.append("closed M1 candle does not confirm micro momentum")
        if not body_ok:
            rejections.append("M1 candle body is too small or already overextended")
        if not participation:
            rejections.append("M1 tick-volume participation is below 0.90x")
        if not volatility:
            rejections.append("M1 volatility is outside the operating band")

        candidate = self._proposal(
            row,
            regime,
            direction,
            eligible=direction is not None,
            entry_ok=trigger and body_ok and participation and volatility,
            eligibility=("closed M5 EMA20/50, MACD and ADX trend context",),
            conditions=(
                "closed M1 body, EMA slope, MACD and RSI confirm direction",
                "M1 volume and volatility remain inside the operating band",
            ),
            invalidation=("M1 closes through the micro ATR stop",),
            rejections=rejections,
            holding_bars=3,
        )
        if candidate.accepted and candidate.entry is not None and direction is not None:
            stop = (
                candidate.entry - 0.55 * atr
                if direction == Decision.BUY
                else candidate.entry + 0.55 * atr
            )
            target = (
                candidate.entry + (candidate.entry - stop) * self.reward_risk
                if direction == Decision.BUY
                else candidate.entry - (stop - candidate.entry) * self.reward_risk
            )
            candidate = replace(candidate, stop=stop, target=target)
        return candidate


class M1EmaVwapPullbackStrategy(IndependentStrategy):
    """Closed-M1 trigger for an established closed-M5 EMA9/21/VWAP trend.

    The strategy consumes an M1-primary point-in-time row. Its ``context_m5``
    values are joined only after the source M5 candle has closed. Tick volume
    is treated as participation data, not institutional order flow.
    """

    strategy_id = "m5_ema9_21_vwap_m1_pullback"
    version = "0.1.0-research"

    def __init__(self, reward_risk: float = 1.5) -> None:
        super().__init__(reward_risk=reward_risk, stop_atr=0.65)

    def evaluate(
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> StrategyCandidate:
        del events
        if str(row.get("primary_timeframe", "")) != "M1":
            raise ValueError("EMA/VWAP pullback requires an M1 primary row")

        primary_names = (
            "open",
            "high",
            "low",
            "close",
            "ema_9",
            "ema_21",
            "atr_14",
            "tick_volume_ratio",
        )
        m5_names = (
            "close",
            "ema_9",
            "ema_21",
            "session_vwap",
            "atr_14",
            "prior_support_20",
            "prior_resistance_20",
        )
        try:
            primary = {name: primary_value(row, name) for name in primary_names}
            m5 = {name: float(row[f"context_m5_{name}"]) for name in m5_names}
        except (KeyError, TypeError, ValueError):
            primary = {name: np.nan for name in primary_names}
            m5 = {name: np.nan for name in m5_names}

        finite = all(np.isfinite(value) for value in (*primary.values(), *m5.values()))
        rejections: list[str] = []
        if not finite or primary["atr_14"] <= 0 or m5["atr_14"] <= 0:
            rejections.append("M1 or closed-M5 EMA/VWAP features are invalid")

        m5_buy = finite and m5["ema_9"] > m5["ema_21"] and m5["close"] > m5["session_vwap"]
        m5_sell = finite and m5["ema_9"] < m5["ema_21"] and m5["close"] < m5["session_vwap"]
        direction = Decision.BUY if m5_buy else Decision.SELL if m5_sell else None
        if direction is None:
            rejections.append("closed M5 EMA9/21 and session VWAP trend do not agree")

        trigger = False
        if finite and direction == Decision.BUY:
            trigger = (
                primary["low"] <= primary["ema_9"]
                and primary["close"] > primary["ema_9"] > primary["ema_21"]
                and primary["close"] > primary["open"]
            )
        elif finite and direction == Decision.SELL:
            trigger = (
                primary["high"] >= primary["ema_9"]
                and primary["close"] < primary["ema_9"] < primary["ema_21"]
                and primary["close"] < primary["open"]
            )
        if not trigger:
            rejections.append("closed M1 candle did not confirm the directional pullback")

        participation = finite and primary["tick_volume_ratio"] >= 0.75
        if not participation:
            rejections.append("M1 tick-volume participation is below 0.75x median")

        room_ok = False
        if finite and direction == Decision.BUY:
            room_ok = m5["prior_resistance_20"] - primary["close"] >= 0.35 * m5["atr_14"]
        elif finite and direction == Decision.SELL:
            room_ok = primary["close"] - m5["prior_support_20"] >= 0.35 * m5["atr_14"]
        if not room_ok:
            rejections.append("opposing M5 support/resistance leaves insufficient room")

        candidate = self._proposal(
            row,
            regime,
            direction,
            eligible=direction is not None,
            entry_ok=trigger and participation and room_ok,
            eligibility=(
                "closed M5 EMA9/21 direction agrees with closed M5 session VWAP",
                "H1/H4 disagreement is context, not a universal veto",
            ),
            conditions=(
                "closed M1 candle tests EMA9 and closes back in M5 direction",
                "M1 tick-volume participation is at least 0.75x median",
                "at least 0.35 M5 ATR remains before opposing support/resistance",
            ),
            invalidation=("M1 closes through EMA21 or the proposed 0.65 ATR stop",),
            rejections=rejections,
            holding_bars=5,
        )
        if candidate.accepted and candidate.entry is not None and direction is not None:
            atr = primary["atr_14"]
            stop = (
                min(primary["low"], candidate.entry - 0.65 * atr)
                if direction == Decision.BUY
                else max(primary["high"], candidate.entry + 0.65 * atr)
            )
            target = (
                candidate.entry + (candidate.entry - stop) * self.reward_risk
                if direction == Decision.BUY
                else candidate.entry - (stop - candidate.entry) * self.reward_risk
            )
            candidate = replace(candidate, stop=stop, target=target)
        return candidate
