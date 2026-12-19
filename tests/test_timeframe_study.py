from datetime import UTC

import numpy as np
import pandas as pd
import pandas.testing as pdt

from goldbot.domain import Timeframe
from goldbot.phase5.evaluation import attach_intraday_state
from goldbot.research.timeframe_study import build_primary_table


def _bars(start: str, frequency: str, periods: int) -> pd.DataFrame:
    times = pd.date_range(start, periods=periods, freq=frequency, tz=UTC)
    sequence = np.arange(periods, dtype=float)
    close = 2_000.0 + sequence * 0.02 + np.sin(sequence * 0.008)
    return pd.DataFrame(
        {
            "time": times,
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "tick_volume": np.arange(periods) % 50 + 100,
            "spread": 20,
        }
    )


def _source(extra_m5: int = 0) -> dict[Timeframe, pd.DataFrame]:
    return {
        Timeframe.M5: _bars("2025-02-01", "5min", 2_000 + extra_m5),
        Timeframe.H1: _bars("2025-01-01", "1h", 1_000),
        Timeframe.H4: _bars("2025-01-01", "4h", 240),
    }


def _as_of(source: dict[Timeframe, pd.DataFrame]) -> pd.Timestamp:
    return max(pd.Timestamp(frame["time"].iloc[-1]) for frame in source.values()) + pd.Timedelta(
        hours=5
    )


def test_primary_m30_uses_only_complete_six_bar_groups() -> None:
    source = _source()
    missing_time = source[Timeframe.M5]["time"].iloc[-30]
    source[Timeframe.M5] = (
        source[Timeframe.M5]
        .loc[source[Timeframe.M5]["time"] != missing_time]
        .reset_index(drop=True)
    )

    table = build_primary_table(source, "M30", as_of=_as_of(source))
    affected_close = pd.Timestamp(missing_time).floor("30min") + pd.Timedelta(minutes=30)

    assert affected_close not in set(table["decision_time"])
    assert (table["decision_time"].dt.minute.isin([0, 30])).all()


def test_m5_strategy_legacy_columns_are_native_m5_not_m15_context() -> None:
    source = _source()
    table = build_primary_table(source, "M5", as_of=_as_of(source))

    assert (table["primary_timeframe"] == "M5").all()
    pdt.assert_series_equal(table["m15_close"], table["close"], check_names=False)
    # The last fully closed M15 candle remains separately and explicitly named.
    assert "context_m15_close" in table
    assert table["context_m15_close"].notna().all()


def test_appending_future_m5_cannot_change_prior_primary_features() -> None:
    original = _source()
    extended = _source(extra_m5=24)
    cutoff = pd.Timestamp(original[Timeframe.M5]["time"].iloc[-1]) + pd.Timedelta(minutes=5)
    before = build_primary_table(original, "M15", as_of=_as_of(original))
    after = build_primary_table(extended, "M15", as_of=_as_of(extended))
    columns = [
        "decision_time",
        "close",
        "m15_ema_50",
        "confirm_close",
        "h1_close",
        "h4_close",
    ]
    before = before.loc[before["decision_time"] <= cutoff, columns].reset_index(drop=True)
    after = after.loc[after["decision_time"] <= cutoff, columns].reset_index(drop=True)
    pdt.assert_frame_equal(before, after)


def test_appending_future_bars_cannot_change_intraday_structure_state() -> None:
    original = _source()
    extended = _source(extra_m5=24)
    cutoff = pd.Timestamp(original[Timeframe.M5]["time"].iloc[-1]) + pd.Timedelta(minutes=5)
    before = attach_intraday_state(build_primary_table(original, "M5", as_of=_as_of(original)))
    after = attach_intraday_state(build_primary_table(extended, "M5", as_of=_as_of(extended)))
    columns = [
        "decision_time",
        "opening_range_high",
        "opening_range_low",
        "opening_range_active",
        "retest_direction",
        "retest_reference_price",
        "retest_breakout_time",
    ]
    before = before.loc[before["decision_time"] <= cutoff, columns].reset_index(drop=True)
    after = after.loc[after["decision_time"] <= cutoff, columns].reset_index(drop=True)
    pdt.assert_frame_equal(before, after)
