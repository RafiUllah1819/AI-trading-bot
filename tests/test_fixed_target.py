from datetime import UTC

import pandas as pd

from goldbot.backtest.engine import BacktestTrade
from goldbot.backtest.fixed_target import FixedDollarTargetStudy
from goldbot.domain import Decision
from goldbot.risk.profit import price_distance_for_profit, profit_for_price_move


def _trade(direction: Decision, entry_time: str, entry: float, stop: float) -> BacktestTrade:
    return BacktestTrade(
        direction=direction,
        signal_time=entry_time,
        entry_time=entry_time,
        exit_time=entry_time,
        entry=entry,
        stop=stop,
        target=entry,
        exit_price=entry,
        result_r=0.0,
        reason="TEST",
    )


def test_xm_gold_eight_dollar_distance_for_point_zero_one_lot() -> None:
    distance = price_distance_for_profit(
        target_profit=8.0,
        volume_lots=0.01,
        tick_size=0.01,
        tick_value=1.0,
    )
    assert distance == 8.0
    assert (
        profit_for_price_move(
            price_move=distance,
            volume_lots=0.01,
            tick_size=0.01,
            tick_value=1.0,
        )
        == 8.0
    )


def test_fixed_target_counts_ambiguous_bar_stop_first() -> None:
    times = pd.date_range("2026-01-01", periods=4, freq="15min", tz=UTC)
    table = pd.DataFrame(
        {
            "time": times,
            "open": [100.0] * 4,
            "high": [109.0, 107.0, 100.0, 100.0],
            "low": [99.0, 91.0, 100.0, 100.0],
            "close": [100.0] * 4,
            "spread": [20.0] * 4,
        }
    )
    trades = (
        _trade(Decision.BUY, times[0].isoformat(), 100.0, 94.0),
        _trade(Decision.SELL, times[1].isoformat(), 100.0, 106.0),
    )
    report = FixedDollarTargetStudy(
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        volume_lots=0.01,
        target_usd=8.0,
        horizon_bars=2,
    ).run(table, trades)
    assert report.evaluated_trades == 2
    assert report.reached_target_within_horizon == 2
    assert report.reached_target_before_stop == 1
    assert report.stopped_before_target == 1
    assert report.time_exits == 0
