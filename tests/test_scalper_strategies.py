from __future__ import annotations

import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime
from goldbot.phase5.evaluation import attach_intraday_state
from goldbot.phase5.router import ExperimentalM5Router
from goldbot.scalper.strategies import (
    ScalperM5BreakoutRetestStrategy,
    ScalperM5TrendPullbackStrategy,
)


def _row() -> pd.Series:
    return pd.Series(
        {
            "primary_timeframe": "M5",
            "primary_open": 100.7,
            "primary_high": 101.2,
            "primary_low": 100.4,
            "primary_close": 101.0,
            "primary_ema_20": 100.5,
            "primary_ema_50": 100.0,
            "primary_ema_20_slope": 0.1,
            "primary_macd_hist": 0.2,
            "primary_rsi_14": 58.0,
            "primary_atr_14": 1.0,
            "primary_atr_percentile_100": 0.5,
            "primary_tick_volume_ratio": 1.1,
            "primary_swing_low_5": 99.0,
            "primary_swing_high_5": 102.0,
            # Deliberately conflicting compatibility aliases prove explicit M5 fields win.
            "m15_close": 98.0,
            "m15_atr_14": 3.0,
            "m15_swing_low_5": 95.0,
            "m15_swing_high_5": 105.0,
            "context_m15_close": 102.0,
            "context_m15_ema_20": 101.0,
            "context_m15_ema_50": 100.0,
            "context_m15_macd_hist": 0.3,
            "context_m15_adx_14": 22.0,
            "h1_close": 98.0,
            "h1_ema_20": 99.0,
            "h1_ema_50": 100.0,
            "spread": 20.0,
        }
    )


def test_pullback_v2_uses_m5_primary_and_does_not_require_h1_alignment() -> None:
    candidate = ScalperM5TrendPullbackStrategy().evaluate(_row(), MarketRegime.UNCERTAIN, ())
    assert candidate.accepted
    assert candidate.direction == Decision.BUY
    assert candidate.entry == 101.0
    assert not any("H1" in reason for reason in candidate.rejection_reasons)


def test_breakout_v2_requires_prior_breakout_identity_and_valid_retest() -> None:
    row = _row()
    row["primary_low"] = 99.9
    row["retest_direction"] = 1
    row["retest_reference_price"] = 100.0
    row["retest_breakout_time"] = "2026-11-13T08:05:00+00:00"
    accepted = ScalperM5BreakoutRetestStrategy().evaluate(
        row, MarketRegime.VOLATILITY_EXPANSION, ()
    )
    assert accepted.accepted and accepted.direction == Decision.BUY
    assert accepted.stop is not None and accepted.stop < 100.0
    assert accepted.target is not None and accepted.target > accepted.entry

    row["retest_breakout_time"] = pd.NA
    rejected = ScalperM5BreakoutRetestStrategy().evaluate(
        row, MarketRegime.VOLATILITY_EXPANSION, ()
    )
    assert not rejected.accepted
    assert "no causal breakout" in " ".join(rejected.rejection_reasons)


def test_retest_state_records_only_an_earlier_breakout() -> None:
    times = pd.date_range("2026-11-13T08:00:00Z", periods=8, freq="5min")
    close = [99.5, 99.7, 100.4, 100.8, 100.3, 100.6, 100.7, 100.9]
    low = [99.2, 99.4, 100.1, 100.5, 99.9, 100.2, 100.4, 100.6]
    table = pd.DataFrame(
        {
            "decision_time": times + pd.Timedelta(minutes=5),
            "open": [value - 0.1 for value in close],
            "high": [value + 0.2 for value in close],
            "low": low,
            "close": close,
            "m15_prior_resistance_20": [100.0] * len(times),
            "m15_prior_support_20": [98.0] * len(times),
        }
    )
    result = attach_intraday_state(table)
    retest = result.loc[result["retest_direction"] == 1]
    assert len(retest) == 1
    assert retest.iloc[0]["retest_reference_price"] == 100.0
    assert pd.Timestamp(retest.iloc[0]["retest_breakout_time"]) < pd.Timestamp(
        retest.iloc[0]["decision_time"]
    )


def test_m5_router_accepts_versioned_scalper_strategy_ids() -> None:
    routed = ExperimentalM5Router((ScalperM5TrendPullbackStrategy(),)).route(
        _row(), MarketRegime.UNCERTAIN, ()
    )
    assert routed.selected is not None
    assert routed.selected.strategy_id == "scalper_m5_trend_pullback"
    assert routed.decision == Decision.BUY
