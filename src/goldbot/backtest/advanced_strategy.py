from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from goldbot.backtest.engine import BacktestReport, RuleBacktester
from goldbot.domain import Decision


@dataclass(frozen=True)
class AdvancedStrategyComparison:
    strategy: str
    research_rows: int
    evaluation_rows: int
    baseline_full: BacktestReport
    advanced_full: BacktestReport
    baseline_evaluation: BacktestReport
    advanced_evaluation: BacktestReport
    promoted: bool
    blockers: tuple[str, ...]
    methodology: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdvancedRegimeBacktester(RuleBacktester):
    """Trend-strength, M30 VWAP, and M15 pullback/breakout challenger."""

    def candidate(self, row: pd.Series) -> Decision | None:
        if float(row["spread"]) > self._max_spread:  # noqa: SLF001
            return None
        volatility_rank = float(row["m15_atr_percentile_100"])
        if not 0.15 <= volatility_rank <= 0.90:
            return None

        h4_bull = (
            row["h4_close"] > row["h4_ema_200"]
            and row["h4_ema_50"] > row["h4_ema_200"]
            and row["h4_ema_20_slope"] > 0
        )
        h4_bear = (
            row["h4_close"] < row["h4_ema_200"]
            and row["h4_ema_50"] < row["h4_ema_200"]
            and row["h4_ema_20_slope"] < 0
        )
        if not h4_bull and not h4_bear:
            return None
        direction = Decision.BUY if h4_bull else Decision.SELL

        h1_strength = float(row["h1_adx_14"]) >= 18.0
        h1_bull = (
            row["h1_ema_20"] > row["h1_ema_50"]
            and row["h1_plus_di_14"] > row["h1_minus_di_14"]
            and row["h1_macd_hist"] > 0
        )
        h1_bear = (
            row["h1_ema_20"] < row["h1_ema_50"]
            and row["h1_minus_di_14"] > row["h1_plus_di_14"]
            and row["h1_macd_hist"] < 0
        )
        if (
            not h1_strength
            or (direction == Decision.BUY and not h1_bull)
            or (direction == Decision.SELL and not h1_bear)
        ):
            return None

        m30_bull = (
            row["m30_close"] > row["m30_ema_50"]
            and row["m30_close"] > row["m30_session_vwap"]
            and row["m30_plus_di_14"] > row["m30_minus_di_14"]
        )
        m30_bear = (
            row["m30_close"] < row["m30_ema_50"]
            and row["m30_close"] < row["m30_session_vwap"]
            and row["m30_minus_di_14"] > row["m30_plus_di_14"]
        )
        if (direction == Decision.BUY and not m30_bull) or (
            direction == Decision.SELL and not m30_bear
        ):
            return None

        close = float(row["close"])
        open_price = float(row["open"])
        atr_value = float(row["m15_atr_14"])
        ema_value = float(row["m15_ema_20"])
        if direction == Decision.BUY:
            pullback = (
                float(row["low"]) <= ema_value + 0.20 * atr_value
                and close > ema_value
                and close > open_price
                and row["m15_macd_hist"] > 0
                and 50 <= row["m15_rsi_14"] <= 72
            )
            breakout = (
                close > row["m15_prior_resistance_20"]
                and close > open_price
                and row["m15_tick_volume_ratio"] >= 1.0
            )
            if not pullback and not breakout:
                return None
            stop = min(close - self._stop_atr * atr_value, float(row["m15_swing_low_5"]))  # noqa: SLF001
            risk = close - stop
            resistance = self._nearest_level(row, "prior_resistance_20", above=close)
            if resistance is not None and (resistance - close) / risk < self._reward_risk:  # noqa: SLF001
                return None
        else:
            pullback = (
                float(row["high"]) >= ema_value - 0.20 * atr_value
                and close < ema_value
                and close < open_price
                and row["m15_macd_hist"] < 0
                and 28 <= row["m15_rsi_14"] <= 50
            )
            breakout = (
                close < row["m15_prior_support_20"]
                and close < open_price
                and row["m15_tick_volume_ratio"] >= 1.0
            )
            if not pullback and not breakout:
                return None
            stop = max(close + self._stop_atr * atr_value, float(row["m15_swing_high_5"]))  # noqa: SLF001
            risk = stop - close
            support = self._nearest_level(row, "prior_support_20", below=close)
            if support is not None and (close - support) / risk < self._reward_risk:  # noqa: SLF001
                return None
        return direction


def compare_advanced_strategy(
    table: pd.DataFrame,
    *,
    point: float,
    reward_risk: float,
    max_spread_points: int,
    evaluation_fraction: float = 0.30,
) -> AdvancedStrategyComparison:
    split = max(1, int(len(table) * (1 - evaluation_fraction)))
    evaluation = table.iloc[split:].reset_index(drop=True)
    baseline_engine = RuleBacktester(
        point=point,
        reward_risk=reward_risk,
        max_spread_points=max_spread_points,
    )
    advanced_engine = AdvancedRegimeBacktester(
        point=point,
        reward_risk=reward_risk,
        max_spread_points=max_spread_points,
    )
    baseline_full = baseline_engine.run(table)
    advanced_full = advanced_engine.run(table)
    baseline_evaluation = baseline_engine.run(evaluation)
    advanced_evaluation = advanced_engine.run(evaluation)

    blockers: list[str] = []
    if advanced_evaluation.trades < 30:
        blockers.append("fewer than 30 chronological evaluation trades")
    if advanced_evaluation.expectancy_r <= 0:
        blockers.append("evaluation expectancy is not positive")
    if (advanced_evaluation.profit_factor or 0.0) <= 1.05:
        blockers.append("evaluation profit factor is not above 1.05")
    if (advanced_evaluation.profit_factor or 0.0) <= (
        (baseline_evaluation.profit_factor or 0.0) + 0.05
    ):
        blockers.append("evaluation profit factor does not improve baseline by 0.05")
    if advanced_evaluation.maximum_drawdown_r > baseline_evaluation.maximum_drawdown_r:
        blockers.append("evaluation drawdown is worse than baseline")

    return AdvancedStrategyComparison(
        strategy="H4 trend + H1 ADX/DI + M30 EMA/VWAP + M15 pullback/breakout",
        research_rows=len(table),
        evaluation_rows=len(evaluation),
        baseline_full=baseline_full,
        advanced_full=advanced_full,
        baseline_evaluation=baseline_evaluation,
        advanced_evaluation=advanced_evaluation,
        promoted=not blockers,
        blockers=tuple(blockers),
        methodology=(
            "All features use closed candles. M30 bars are resampled from complete pairs of "
            "M15 bars and become available only after the M30 close. Parameters are fixed "
            "before testing. The final 30% of history is evaluated chronologically with "
            "next-bar entries, spread, one position at a time, and stop-first handling when "
            "a candle touches both stop and target."
        ),
    )
