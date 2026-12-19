import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime
from goldbot.scalper.m1_strategy import M1EmaVwapPullbackStrategy


def _row(*, bullish: bool) -> pd.Series:
    if bullish:
        values = {
            "primary_open": 100.30,
            "primary_high": 100.80,
            "primary_low": 100.35,
            "primary_close": 100.70,
            "primary_ema_9": 100.50,
            "primary_ema_21": 100.20,
            "primary_swing_low_5": 99.90,
            "primary_swing_high_5": 100.90,
            "context_m5_close": 100.80,
            "context_m5_ema_9": 100.60,
            "context_m5_ema_21": 100.10,
            "context_m5_session_vwap": 100.00,
            "context_m5_prior_support_20": 98.00,
            "context_m5_prior_resistance_20": 102.00,
        }
    else:
        values = {
            "primary_open": 99.70,
            "primary_high": 99.65,
            "primary_low": 99.20,
            "primary_close": 99.30,
            "primary_ema_9": 99.50,
            "primary_ema_21": 99.80,
            "primary_swing_low_5": 99.10,
            "primary_swing_high_5": 100.10,
            "context_m5_close": 99.20,
            "context_m5_ema_9": 99.40,
            "context_m5_ema_21": 99.90,
            "context_m5_session_vwap": 100.00,
            "context_m5_prior_support_20": 98.00,
            "context_m5_prior_resistance_20": 102.00,
        }
    return pd.Series(
        {
            "primary_timeframe": "M1",
            "primary_atr_14": 0.40,
            "primary_tick_volume_ratio": 1.0,
            "context_m5_atr_14": 1.0,
            **values,
        }
    )


def test_ema_vwap_pullback_buy_and_sell_are_symmetric() -> None:
    strategy = M1EmaVwapPullbackStrategy(reward_risk=1.0)
    buy = strategy.evaluate(_row(bullish=True), MarketRegime.UNCERTAIN, ())
    sell = strategy.evaluate(_row(bullish=False), MarketRegime.UNCERTAIN, ())

    assert buy.accepted and buy.direction == Decision.BUY
    assert sell.accepted and sell.direction == Decision.SELL
    assert buy.entry is not None and buy.stop is not None and buy.target is not None
    assert sell.entry is not None and sell.stop is not None and sell.target is not None
    assert round(buy.target - buy.entry, 8) == round(buy.entry - buy.stop, 8)
    assert round(sell.entry - sell.target, 8) == round(sell.stop - sell.entry, 8)


def test_ema_vwap_pullback_rejects_m5_vwap_disagreement() -> None:
    row = _row(bullish=True)
    row["context_m5_session_vwap"] = 101.0
    result = M1EmaVwapPullbackStrategy().evaluate(row, MarketRegime.UNCERTAIN, ())

    assert not result.accepted
    assert result.direction is None
    assert "closed M5 EMA9/21 and session VWAP trend do not agree" in result.rejection_reasons


def test_ema_vwap_pullback_rejects_nearby_opposing_level() -> None:
    row = _row(bullish=True)
    row["context_m5_prior_resistance_20"] = 100.90
    result = M1EmaVwapPullbackStrategy().evaluate(row, MarketRegime.TRENDING_UP, ())

    assert not result.accepted
    assert "opposing M5 support/resistance leaves insufficient room" in result.rejection_reasons
