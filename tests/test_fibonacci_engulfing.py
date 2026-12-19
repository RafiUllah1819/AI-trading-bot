from datetime import UTC, datetime, timedelta

import pandas as pd

from goldbot.config import Settings
from goldbot.domain import Decision, Timeframe
from goldbot.experimental.fibonacci_engulfing import (
    backtest_engulfing_fibonacci,
    latest_engulfing_fibonacci_setup,
)


def _frame(
    timeframe: Timeframe,
    rows: list[tuple[float, float, float, float]],
    *,
    start: datetime = datetime(2026, 11, 19, 8, 0, tzinfo=UTC),
) -> pd.DataFrame:
    minutes = {
        Timeframe.M15: 15,
        Timeframe.M30: 30,
        Timeframe.H1: 60,
        Timeframe.H4: 240,
        Timeframe.D1: 1440,
    }[timeframe]
    return pd.DataFrame(
        {
            "time": [start + timedelta(minutes=minutes * i) for i in range(len(rows))],
            "open": [row[0] for row in rows],
            "high": [row[1] for row in rows],
            "low": [row[2] for row in rows],
            "close": [row[3] for row in rows],
            "tick_volume": [100] * len(rows),
            "spread": [50] * len(rows),
        }
    )


def test_bullish_engulfing_uses_closed_body_midpoint_and_waits_for_retracement() -> None:
    frame = _frame(
        Timeframe.M15,
        [
            (100.0, 100.5, 97.5, 98.0),
            (97.5, 101.5, 97.0, 101.0),
            (101.0, 101.2, 99.0, 100.0),
        ],
    )
    developing = latest_engulfing_fibonacci_setup(
        frame,
        Timeframe.M15,
        now=datetime(2026, 11, 19, 8, 30, tzinfo=UTC),
    )
    assert developing is not None
    assert developing.status == "DEVELOPING"
    assert developing.entry == 99.25
    qualified = latest_engulfing_fibonacci_setup(
        frame,
        Timeframe.M15,
        now=datetime(2026, 11, 19, 8, 45, tzinfo=UTC),
    )
    assert qualified is not None
    assert qualified.status == "QUALIFIED"
    assert qualified.direction == Decision.BUY
    assert qualified.stop == 97.0
    assert qualified.target == 102.625


def test_bearish_engulfing_is_exact_mirror() -> None:
    frame = _frame(
        Timeframe.M30,
        [
            (98.0, 100.5, 97.5, 100.0),
            (100.5, 101.0, 96.5, 97.0),
            (97.0, 99.0, 96.8, 98.0),
        ],
    )
    setup = latest_engulfing_fibonacci_setup(
        frame,
        Timeframe.M30,
        now=datetime(2026, 11, 19, 9, 30, tzinfo=UTC),
    )
    assert setup is not None
    assert setup.status == "QUALIFIED"
    assert setup.direction == Decision.SELL
    assert setup.entry == 98.75
    assert setup.stop == 101.0
    assert setup.target == 95.375


def test_future_bar_cannot_change_setup_at_earlier_as_of() -> None:
    frame = _frame(
        Timeframe.H1,
        [
            (100.0, 100.5, 97.5, 98.0),
            (97.5, 101.5, 97.0, 101.0),
            (101.0, 101.2, 99.0, 100.0),
        ],
    )
    now = datetime(2026, 11, 19, 11, 0, tzinfo=UTC)
    original = latest_engulfing_fibonacci_setup(frame, Timeframe.H1, now=now)
    future = _frame(
        Timeframe.H1,
        [(100.0, 100.5, 97.5, 98.0)],
        start=datetime(2026, 11, 19, 12, 0, tzinfo=UTC),
    )
    appended = latest_engulfing_fibonacci_setup(
        pd.concat([frame, future], ignore_index=True), Timeframe.H1, now=now
    )
    assert original is not None and appended is not None
    assert appended == original


def test_backtest_enters_only_after_engulfing_candle_and_prices_costs() -> None:
    frame = _frame(
        Timeframe.M15,
        [
            (100.0, 100.5, 97.5, 98.0),
            (97.5, 101.5, 97.0, 101.0),
            (101.0, 101.2, 99.0, 100.0),
            (100.0, 103.0, 99.5, 102.8),
        ],
    )
    trades = backtest_engulfing_fibonacci(frame, Timeframe.M15, point=0.01, slippage_points=5)
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["entry_time"] > trade["pattern_time"]
    assert trade["exit_reason"] == "TARGET"
    assert trade["gross_r"] == 1.5
    assert trade["net_r"] < trade["gross_r"]


def test_fibonacci_research_is_disabled_by_default() -> None:
    settings = Settings(_env_file=None)
    assert settings.fibonacci_engulfing_research_enabled is False


def test_breakeven_is_armed_only_after_trigger_candle_closes() -> None:
    frame = _frame(
        Timeframe.M15,
        [
            (100.0, 100.5, 97.5, 98.0),
            (97.5, 101.5, 97.0, 101.0),
            (100.5, 100.5, 99.0, 100.0),
            (100.0, 100.8, 99.2, 100.4),
        ],
    )
    trades = backtest_engulfing_fibonacci(
        frame,
        Timeframe.M15,
        reward_risk=1.0,
        breakeven_trigger_r=0.5,
        point=0.01,
        slippage_points=5,
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "BREAKEVEN"
    assert trade["gross_r"] == 0.0
    assert trade["net_r"] < 0.0


def test_fixed_dollar_target_uses_price_distance_not_wick_risk() -> None:
    frame = _frame(
        Timeframe.M15,
        [
            (100.0, 100.5, 97.5, 98.0),
            (97.5, 101.5, 97.0, 101.0),
            (101.0, 101.2, 99.0, 100.0),
        ],
    )
    trades = backtest_engulfing_fibonacci(
        frame,
        Timeframe.M15,
        target_distance=1.0,
        breakeven_trigger_distance=0.5,
        point=0.01,
        slippage_points=5,
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["entry"] == 99.25
    assert trade["target"] == 100.25
    assert trade["target_distance"] == 1.0
    assert trade["breakeven_trigger_distance"] == 0.5


def test_live_shadow_setup_can_propose_fixed_one_dollar_target() -> None:
    frame = _frame(
        Timeframe.M15,
        [
            (100.0, 100.5, 97.5, 98.0),
            (97.5, 101.5, 97.0, 101.0),
            (101.0, 101.2, 99.0, 100.0),
        ],
    )
    setup = latest_engulfing_fibonacci_setup(
        frame,
        Timeframe.M15,
        now=datetime(2026, 11, 19, 8, 45, tzinfo=UTC),
        target_distance=1.0,
    )
    assert setup is not None
    assert setup.target == setup.entry + 1.0
    assert setup.reward_risk == 1.0 / (setup.entry - setup.stop)


def test_d1_setup_uses_only_fully_closed_daily_candles() -> None:
    frame = _frame(
        Timeframe.D1,
        [
            (100.0, 100.5, 97.5, 98.0),
            (97.5, 101.5, 97.0, 101.0),
            (101.0, 101.2, 99.0, 100.0),
        ],
        start=datetime(2026, 11, 20, 0, 0, tzinfo=UTC),
    )
    before_retracement_close = latest_engulfing_fibonacci_setup(
        frame,
        Timeframe.D1,
        now=datetime(2026, 11, 22, 12, 0, tzinfo=UTC),
    )
    assert before_retracement_close is not None
    assert before_retracement_close.status == "DEVELOPING"
    after_retracement_close = latest_engulfing_fibonacci_setup(
        frame,
        Timeframe.D1,
        now=datetime(2026, 11, 23, 0, 0, tzinfo=UTC),
    )
    assert after_retracement_close is not None
    assert after_retracement_close.status == "QUALIFIED"
    assert after_retracement_close.direction == Decision.BUY
