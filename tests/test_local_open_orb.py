from __future__ import annotations

import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime
from goldbot.phase5.evaluation import attach_intraday_state, local_open_starts
from goldbot.phase5.strategies import (
    M5LocalOpenRangeBreakoutStrategy,
    M5OpeningRangeBreakoutStrategy,
)


def _utc(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


def test_local_open_starts_follow_daylight_saving() -> None:
    winter = local_open_starts(pd.Timestamp("2026-12-14"))
    summer = local_open_starts(pd.Timestamp("2026-07-14"))
    assert winter == [_utc("2026-12-14 08:00"), _utc("2026-12-14 14:30")]
    assert summer == [_utc("2026-07-14 07:00"), _utc("2026-07-14 13:30")]


def _table(day: str) -> pd.DataFrame:
    # Flat 5-minute table from 13:00 to 17:00 UTC; the 14:30 range is 100-101,
    # then price breaks out at 15:05.
    times = pd.date_range(f"{day} 13:00", f"{day} 17:00", freq="5min", tz="UTC")
    rows = []
    for stamp in times:
        high, low = (101.0, 100.0) if _utc(f"{day} 14:30") < stamp <= _utc(f"{day} 15:00") else (
            (110.0, 109.0) if stamp >= _utc(f"{day} 15:05") else (105.0, 104.0)
        )
        rows.append({
            "decision_time": stamp, "high": high, "low": low, "close": (high + low) / 2,
            "m15_prior_resistance_20": 1e9, "m15_prior_support_20": -1e9,
        })
    return pd.DataFrame(rows)


def test_local_ranges_use_real_new_york_open_not_fixed_utc_hour() -> None:
    state = attach_intraday_state(_table("2026-12-14")).set_index("decision_time")
    after_range = state.loc[_utc("2026-12-14 15:25")]
    assert bool(after_range["opening_range_local_active"])
    assert (after_range["opening_range_local_low"], after_range["opening_range_local_high"]) == (
        100.0, 101.0,
    )
    # The legacy 13:00 UTC range is a different, pre-open range.
    assert bool(after_range["opening_range_active"])
    assert after_range["opening_range_high"] != after_range["opening_range_local_high"]


def test_local_open_strategy_reads_its_own_range_columns() -> None:
    row = pd.Series({
        "primary_timeframe": "M5", "primary_close": 102.0, "primary_atr_percentile_100": 0.9,
        "primary_atr_14": 1.0, "primary_swing_low_5": 99.0, "primary_swing_high_5": 103.0,
        "opening_range_local_high": 101.0, "opening_range_local_low": 100.0,
        "opening_range_local_active": True,
        "opening_range_high": 150.0, "opening_range_low": 140.0, "opening_range_active": False,
    })
    local = M5LocalOpenRangeBreakoutStrategy().evaluate(row, MarketRegime.UNCERTAIN, ())
    legacy = M5OpeningRangeBreakoutStrategy().evaluate(row, MarketRegime.UNCERTAIN, ())
    assert local.strategy_id == "m5_opening_range_breakout_local_open"
    assert local.direction == Decision.BUY
    assert legacy.direction is None


def test_range_uses_six_closes_after_open_and_rejects_missing_bar() -> None:
    bars = _table("2026-12-14")
    bars.loc[0, "high"] = 999
    bars.loc[6, "high"] = 125
    result = attach_intraday_state(bars)
    assert not result.loc[6, "opening_range_active"]
    assert result.loc[7, "opening_range_high"] == 125
    bars.loc[3, "decision_time"] = bars.loc[2, "decision_time"]
    assert not attach_intraday_state(bars).loc[7, "opening_range_active"]
