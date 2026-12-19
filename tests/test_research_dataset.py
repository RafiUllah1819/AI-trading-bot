from datetime import UTC

import numpy as np
import pandas as pd

from goldbot.domain import Timeframe
from goldbot.research.dataset import build_multitimeframe_table


def bars(start: str, frequency: str, periods: int) -> pd.DataFrame:
    times = pd.date_range(start, periods=periods, freq=frequency, tz=UTC)
    close = np.linspace(100.0, 150.0, periods)
    return pd.DataFrame(
        {
            "time": times,
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "tick_volume": 100,
            "spread": 10,
        }
    )


def test_multitimeframe_table_uses_only_closed_context() -> None:
    source = {
        Timeframe.M15: bars("2025-01-01", "15min", 1000),
        Timeframe.H1: bars("2024-12-01", "1h", 1000),
        Timeframe.H4: bars("2024-01-01", "4h", 1000),
    }
    table = build_multitimeframe_table(source)
    assert not table.empty
    assert "h4_ema_200" in table.columns
    assert "h1_rsi_14" in table.columns
    assert (table["m15_close"] == table["close"]).all()
    assert "m30_session_vwap" in table.columns
    assert "m30_adx_14" in table.columns
    assert table["decision_time"].is_monotonic_increasing
