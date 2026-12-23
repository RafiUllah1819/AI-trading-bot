from __future__ import annotations

import pandas as pd
import pytest

from goldbot.domain import Decision
from goldbot.experimental.strategies import (
    ConfirmedIntradayMomentumStrategy,
    ExitVariantIntradayMomentumStrategy,
    IntradayMomentumStrategy,
    M15M30MomentumConfluenceStrategy,
    RsiReversalStrategy,
    WeightedIntradayMomentumStrategy,
    weighted_momentum_scores,
)
from goldbot.phase2.domain import MarketRegime


def _row(*, bullish: bool = True, h1_bearish: bool = True) -> pd.Series:
    close = 101.0 if bullish else 99.0
    return pd.Series(
        {
            "m15_close": close,
            "m15_ema_20": 100.5 if bullish else 99.5,
            "m15_ema_50": 100.0,
            "m15_macd_hist": 0.4 if bullish else -0.4,
            "m15_rsi_14": 60.0 if bullish else 40.0,
            "m15_adx_14": 24.0,
            "m15_atr_14": 1.0,
            "m15_swing_low_5": 98.0,
            "m15_swing_high_5": 102.0,
            "spread": 20.0,
            "h1_close": 99.0 if h1_bearish else 101.0,
            "h1_ema_20": 99.5 if h1_bearish else 100.5,
            "h1_ema_50": 100.0,
            "h1_ema_200": 100.5 if h1_bearish else 99.0,
        }
    )


def test_m15_momentum_can_qualify_without_h1_alignment() -> None:
    candidate = IntradayMomentumStrategy("M15").evaluate(
        _row(bullish=True, h1_bearish=True), MarketRegime.UNCERTAIN, ()
    )
    assert candidate.accepted
    assert candidate.direction == Decision.BUY
    assert not any("H1" in reason for reason in candidate.rejection_reasons)


def test_m15_m30_confluence_requires_both_primary_timeframes() -> None:
    strategy = M15M30MomentumConfluenceStrategy()
    accepted = strategy.evaluate_pair(
        _row(bullish=True), _row(bullish=True), MarketRegime.UNCERTAIN
    )
    rejected = strategy.evaluate_pair(
        _row(bullish=True), _row(bullish=False), MarketRegime.UNCERTAIN
    )
    assert accepted.accepted and accepted.direction == Decision.BUY
    assert not rejected.accepted
    assert "M15 and M30 momentum disagree" in rejected.rejection_reasons


def test_weighted_allows_three_indicators_with_weak_adx():
    row = _row()
    row["m15_adx_14"] = 12.0
    strict = IntradayMomentumStrategy("M15").evaluate(row, MarketRegime.UNCERTAIN, ())
    weighted = WeightedIntradayMomentumStrategy("M15").evaluate(row, MarketRegime.UNCERTAIN, ())
    assert not strict.accepted
    assert weighted.accepted and weighted.direction == Decision.BUY
    assert weighted.strategy_id != strict.strategy_id


def test_weighted_rejects_insufficient_evidence_and_missing_data():
    row = _row()
    row["m15_macd_hist"] = -0.4
    row["m15_adx_14"] = 12.0
    candidate = WeightedIntradayMomentumStrategy("M15").evaluate(row, MarketRegime.UNCERTAIN, ())
    assert not candidate.accepted
    row["m15_rsi_14"] = float("nan")
    assert weighted_momentum_scores(row) is None
    assert (
        not WeightedIntradayMomentumStrategy("M15")
        .evaluate(row, MarketRegime.UNCERTAIN, ())
        .accepted
    )


def test_weighted_timeframes_are_independent():
    for tf in ("M5", "M15", "M30"):
        candidate = WeightedIntradayMomentumStrategy(tf).evaluate(
            _row(h1_bearish=True), MarketRegime.UNCERTAIN, ()
        )
        assert candidate.accepted and candidate.direction == Decision.BUY


def test_weighted_m5_fixed_exits_are_symmetric_and_leave_m15_unchanged() -> None:
    m5 = WeightedIntradayMomentumStrategy("M5", fixed_m5_exits=True)
    buy = m5.evaluate(_row(), MarketRegime.UNCERTAIN, ())
    sell = m5.evaluate(_row(bullish=False), MarketRegime.UNCERTAIN, ())
    m15 = WeightedIntradayMomentumStrategy("M15", fixed_m5_exits=True).evaluate(
        _row(), MarketRegime.UNCERTAIN, (),
    )
    assert buy.accepted and (buy.entry, buy.stop, buy.target) == (101, 94, 104)
    assert sell.accepted and (sell.entry, sell.stop, sell.target) == (99, 106, 96)
    assert m15.reward_risk == 1.5


def test_rsi_reversal_uses_two_closed_candles_for_buy_and_sell() -> None:
    buy_previous, buy_current = _row(), _row()
    buy_previous["m15_rsi_14"] = 28.0
    buy_current["m15_rsi_14"] = 31.0
    buy = RsiReversalStrategy("M15").evaluate_pair(
        buy_previous, buy_current, MarketRegime.UNCERTAIN
    )
    assert buy.accepted and buy.direction == Decision.BUY

    sell_previous, sell_current = _row(bullish=False), _row(bullish=False)
    sell_previous["m15_rsi_14"] = 73.0
    sell_current["m15_rsi_14"] = 69.0
    sell = RsiReversalStrategy("M15").evaluate_pair(
        sell_previous, sell_current, MarketRegime.UNCERTAIN
    )
    assert sell.accepted and sell.direction == Decision.SELL


def test_rsi_reversal_rejects_touch_without_recovery_cross() -> None:
    previous, current = _row(), _row()
    previous["m15_rsi_14"] = 32.0
    current["m15_rsi_14"] = 28.0
    candidate = RsiReversalStrategy("M15").evaluate_pair(
        previous, current, MarketRegime.UNCERTAIN
    )
    assert not candidate.accepted
    assert candidate.direction is None
    assert "no closed-candle RSI recovery cross" in candidate.rejection_reasons[0]


def test_rsi_reversal_optional_ema_filter_is_independent() -> None:
    previous, current = _row(bullish=False), _row(bullish=False)
    previous["m15_rsi_14"] = 28.0
    current["m15_rsi_14"] = 31.0
    raw = RsiReversalStrategy("M15").evaluate_pair(
        previous, current, MarketRegime.UNCERTAIN
    )
    filtered = RsiReversalStrategy("M15", require_ema_trend=True).evaluate_pair(
        previous, current, MarketRegime.UNCERTAIN
    )
    assert raw.accepted and raw.direction == Decision.BUY
    assert not filtered.accepted and filtered.direction is None


def _timed(row: pd.Series, stamp: str) -> pd.Series:
    row = row.copy()
    row["decision_time"] = pd.Timestamp(stamp, tz="UTC")
    return row


def test_confirmed_momentum_needs_previous_bar_in_same_direction() -> None:
    strategy = ConfirmedIntradayMomentumStrategy("M15")
    now = _timed(_row(bullish=True), "2026-12-14 10:15")
    same = _timed(_row(bullish=True), "2026-12-14 10:00")
    opposite = _timed(_row(bullish=False), "2026-12-14 10:00")
    gap = _timed(_row(bullish=True), "2026-12-14 09:30")
    ok = strategy.evaluate_confirmed(now, same, MarketRegime.UNCERTAIN)
    assert strategy.strategy_id == "m15_momentum_confirmed"
    assert ok.accepted and ok.direction == Decision.BUY
    for previous in (None, opposite, gap):
        rejected = strategy.evaluate_confirmed(now, previous, MarketRegime.UNCERTAIN)
        assert not rejected.accepted
        assert "previous closed bar did not confirm the same momentum" in rejected.rejection_reasons


def test_confirmed_session_variant_rejects_asian_hours() -> None:
    strategy = ConfirmedIntradayMomentumStrategy("M15", session_only=True)
    assert strategy.strategy_id == "m15_momentum_confirmed_session"
    previous = _timed(_row(bullish=False), "2026-12-14 03:00")
    asian = strategy.evaluate_confirmed(
        _timed(_row(bullish=False), "2026-12-14 03:15"), previous, MarketRegime.UNCERTAIN,
    )
    london = strategy.evaluate_confirmed(
        _timed(_row(bullish=False), "2026-12-14 09:15"),
        _timed(_row(bullish=False), "2026-12-14 09:00"), MarketRegime.UNCERTAIN,
    )
    assert not asian.accepted
    assert "outside the 08:00-20:00 UTC session window" in asian.rejection_reasons
    assert london.accepted and london.direction == Decision.SELL


def test_exit_variants_keep_entry_and_stop_but_change_only_the_target() -> None:
    row = _row(bullish=True)
    base = IntradayMomentumStrategy("M30").evaluate(row, MarketRegime.UNCERTAIN, ())
    near = ExitVariantIntradayMomentumStrategy("M30", "target075").evaluate(
        row, MarketRegime.UNCERTAIN, (),
    )
    trail = ExitVariantIntradayMomentumStrategy("M30", "trail").evaluate(
        row, MarketRegime.UNCERTAIN, (),
    )
    assert near.strategy_id == "m30_momentum_optional_h1_target075"
    assert trail.strategy_id == "m30_momentum_optional_h1_trail"
    assert near.entry == trail.entry == base.entry and near.stop == trail.stop == base.stop
    risk = base.entry - base.stop
    assert near.target == pytest.approx(base.entry + 0.75 * risk)
    assert trail.target == pytest.approx(base.entry + 20 * risk)
    assert near.expected_holding_bars == base.expected_holding_bars


@pytest.mark.parametrize("bullish", [True, False])
def test_m15_rejects_extended_close_and_allows_new_pullback(bullish: bool) -> None:
    row = _row(bullish=bullish)
    strategy = IntradayMomentumStrategy("M15")
    row["m15_atr_14"] = 0.25
    blocked = strategy.evaluate(row, MarketRegime.UNCERTAIN, ())
    assert not blocked.accepted
    assert "2.000 ATR" in blocked.rejection_reasons[0]
    assert IntradayMomentumStrategy("M30").evaluate(row, MarketRegime.UNCERTAIN, ()).accepted
    row["m15_atr_14"] = 0.26
    assert strategy.evaluate(row, MarketRegime.UNCERTAIN, ()).accepted


def test_dec22_extended_sell_is_rejected_by_feed() -> None:
    from datetime import UTC, datetime

    from goldbot.experimental.feed import _serialize_candidate

    row = _row(bullish=False)
    row.update(pd.Series(dict(
        m15_close=3571.89, m15_ema_20=3589.351, m15_ema_50=3598.798,
        m15_macd_hist=-0.734, m15_rsi_14=28.209, m15_adx_14=19.006,
        m15_atr_14=6.731, m15_swing_high_5=3593.62,
    )))
    decision = datetime(2026, 12, 22, 13, tzinfo=UTC)
    candidate = IntradayMomentumStrategy("M15").evaluate(row, MarketRegime.TRENDING_DOWN, ())
    signal = _serialize_candidate(
        candidate, pipeline="INTRADAY_OPTIONAL_H1", timeframe="M15",
        decision_time=pd.Timestamp(decision), now=decision,
    )
    assert signal.direction == "SELL"
    assert signal.qualification_status == "REJECTED"
    assert "2.594 ATR" in signal.rejection_reasons[0]
