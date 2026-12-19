from datetime import UTC, datetime

import pandas as pd
import pytest

from goldbot.data.integrity import (
    canonicalize_utc_times,
    inspect_bar_timeline,
    require_complete_history,
)
from goldbot.domain import Timeframe


def _bars(times: pd.DatetimeIndex | list[str]) -> pd.DataFrame:
    size = len(times)
    return pd.DataFrame(
        {
            "time": times,
            "open": [100.0] * size,
            "high": [101.0] * size,
            "low": [99.0] * size,
            "close": [100.5] * size,
            "tick_volume": [100] * size,
            "spread": [10] * size,
        }
    )


def test_timezone_offsets_across_dst_are_canonicalized_to_utc() -> None:
    frame = _bars(["2025-03-09T01:55:00-05:00", "2025-03-09T03:00:00-04:00"])
    result = canonicalize_utc_times(frame)
    assert result["time"].dt.tz is not None
    assert result["time"].iloc[1] - result["time"].iloc[0] == pd.Timedelta(minutes=5)


def test_naive_timestamps_are_rejected() -> None:
    with pytest.raises(ValueError, match="explicit timezone"):
        canonicalize_utc_times(_bars(["2025-01-01T00:00:00"]))


def test_duplicates_and_incomplete_bars_fail_closed() -> None:
    duplicate = _bars(pd.DatetimeIndex(["2025-01-01T00:00:00Z"] * 2))
    with pytest.raises(ValueError, match="duplicate"):
        inspect_bar_timeline(duplicate, Timeframe.M5)

    incomplete = _bars(pd.DatetimeIndex(["2025-01-01T00:00:00Z"]))
    with pytest.raises(ValueError, match="incomplete"):
        require_complete_history(
            incomplete,
            Timeframe.M5,
            now=datetime(2025, 1, 1, 0, 4, tzinfo=UTC),
        )


def test_missing_bars_and_weekend_closures_are_distinguished() -> None:
    missing = inspect_bar_timeline(
        _bars(pd.date_range("2025-01-06T00:00:00Z", periods=2, freq="10min")),
        Timeframe.M5,
        now=datetime(2025, 1, 6, 1, 0, tzinfo=UTC),
    )
    assert missing.gaps[0].category == "DATA_GAP"
    assert missing.gaps[0].missing_bars == 1

    weekend = inspect_bar_timeline(
        _bars(pd.DatetimeIndex(["2025-01-03T21:55:00Z", "2025-01-05T22:00:00Z"])),
        Timeframe.M5,
        now=datetime(2025, 1, 6, 0, 0, tzinfo=UTC),
    )
    assert weekend.gaps[0].category == "WEEKEND_OR_MARKET_CLOSURE"
