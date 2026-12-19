from datetime import UTC, datetime

import pandas as pd

from goldbot.data.validation import only_closed_bars
from goldbot.domain import Timeframe


def test_only_closed_bars_removes_open_candle() -> None:
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-01-01T10:00:00Z", "2026-01-01T10:15:00Z"]),
            "open": [1.0, 1.1],
            "high": [1.2, 1.3],
            "low": [0.9, 1.0],
            "close": [1.1, 1.2],
            "tick_volume": [10, 10],
            "spread": [5, 5],
        }
    )
    now = datetime(2026, 1, 1, 10, 29, tzinfo=UTC)
    result = only_closed_bars(frame, Timeframe.M15, now)
    assert len(result) == 1
    assert result.iloc[0]["close"] == 1.1
