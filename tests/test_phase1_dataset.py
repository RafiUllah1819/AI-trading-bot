from datetime import UTC

import numpy as np
import pandas as pd
import pandas.testing as pdt

from goldbot.domain import Timeframe
from goldbot.research.dataset import build_phase1_point_in_time_table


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
        Timeframe.M15: _bars("2025-01-01", "15min", 4_000),
        Timeframe.H1: _bars("2025-01-01", "1h", 1_000),
        Timeframe.H4: _bars("2025-01-01", "4h", 240),
    }


def _as_of(source: dict[Timeframe, pd.DataFrame]) -> pd.Timestamp:
    return max(pd.Timestamp(frame["time"].iloc[-1]) for frame in source.values()) + pd.Timedelta(
        hours=5
    )


def test_phase1_table_never_uses_unclosed_context() -> None:
    source = _source()
    table = build_phase1_point_in_time_table(source, as_of=_as_of(source))
    assert not table.empty
    for column in (
        "m5_available_time",
        "m15_available_time",
        "m30_available_time",
        "h1_available_time",
        "h4_available_time",
    ):
        assert (table[column] <= table["decision_time"]).all()
    assert (table["m30_available_time"].dt.minute.isin([0, 30])).all()


def test_appending_future_bars_cannot_mutate_earlier_features() -> None:
    original = _source()
    extended = _source(extra_m5=24)
    cutoff = pd.Timestamp(original[Timeframe.M5]["time"].iloc[-1]) + pd.Timedelta(minutes=5)
    before = build_phase1_point_in_time_table(original, as_of=_as_of(original))
    after = build_phase1_point_in_time_table(extended, as_of=_as_of(extended))
    columns = [
        "decision_time",
        "m5_close",
        "m5_ema_50",
        "m15_close",
        "m30_close",
        "h1_close",
        "h4_close",
        "h4_available_time",
    ]
    before = before.loc[before["decision_time"] <= cutoff, columns].reset_index(drop=True)
    after = after.loc[after["decision_time"] <= cutoff, columns].reset_index(drop=True)
    pdt.assert_frame_equal(before, after)


def test_incomplete_m30_groups_are_not_joined() -> None:
    source = _source()
    missing_time = source[Timeframe.M5]["time"].iloc[-30]
    source[Timeframe.M5] = (
        source[Timeframe.M5]
        .loc[source[Timeframe.M5]["time"] != missing_time]
        .reset_index(drop=True)
    )
    table = build_phase1_point_in_time_table(source, as_of=_as_of(source))
    affected_close = pd.Timestamp(missing_time).floor("30min") + pd.Timedelta(minutes=30)
    decisions = table.loc[
        (table["decision_time"] >= affected_close)
        & (table["decision_time"] < affected_close + pd.Timedelta(minutes=30))
    ]
    assert decisions.empty


def test_higher_timeframe_close_becomes_visible_exactly_at_boundary() -> None:
    source = _source()
    table = build_phase1_point_in_time_table(source, as_of=_as_of(source))
    boundary = table["h1_available_time"].iloc[-20]
    at_boundary = table.loc[table["decision_time"] == boundary].iloc[0]
    before_boundary = table.loc[table["decision_time"] == boundary - pd.Timedelta(minutes=5)].iloc[
        0
    ]
    assert at_boundary["h1_available_time"] == boundary
    assert at_boundary["h1_bar_time"] + pd.Timedelta(hours=1) == boundary
    assert before_boundary["h1_available_time"] < boundary
