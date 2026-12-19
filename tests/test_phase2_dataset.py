from datetime import UTC

import numpy as np
import pandas as pd

from goldbot.domain import Timeframe
from goldbot.phase2.dataset import build_phase2_research_table


def _bars(frequency: str, periods: int = 260) -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=periods, freq=frequency, tz=UTC)
    close = 100 + np.sin(np.arange(periods) * 0.25) * 3 + np.arange(periods) * 0.01
    return pd.DataFrame(
        {
            "time": times,
            "open": close - 0.1,
            "high": close + 0.4,
            "low": close - 0.4,
            "close": close,
            "tick_volume": 100,
            "spread": 20,
        }
    )


def test_phase2_table_exposes_only_available_event_state() -> None:
    bars = {
        Timeframe.M15: _bars("15min"),
        Timeframe.H1: _bars("1h"),
        Timeframe.H4: _bars("4h"),
    }
    times = pd.date_range("2025-01-03", periods=40, freq="15min", tz=UTC)
    table = pd.DataFrame(
        {
            "decision_time": times,
            "h4_close": 120.0,
            "h4_ema_50": 110.0,
            "h4_ema_200": 100.0,
            "h1_adx_14": 25.0,
            "h1_plus_di_14": 30.0,
            "h1_minus_di_14": 15.0,
            "m15_atr_percentile_100": 0.5,
            "m15_atr_14": 2.0,
        }
    )
    result = build_phase2_research_table(table, bars)
    assert len(result) == len(table)
    assert "market_regime" in result
    for decision_time, events in zip(
        result["decision_time"], result["structure_events"], strict=True
    ):
        assert all(
            pd.Timestamp(event.availability_time) <= pd.Timestamp(decision_time) for event in events
        )
        assert all(
            event.invalidated_at is None
            or pd.Timestamp(event.invalidated_at) <= pd.Timestamp(decision_time)
            for event in events
        )
