from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import Timeframe


def test_bar_timestamp_offset_is_applied_before_closed_bar_validation() -> None:
    raw_epoch = int(pd.Timestamp("2026-11-13T17:35:00Z").timestamp())
    rates = np.array(
        [(raw_epoch, 1.0, 2.0, 0.5, 1.5, 100, 20)],
        dtype=[
            ("time", "i8"),
            ("open", "f8"),
            ("high", "f8"),
            ("low", "f8"),
            ("close", "f8"),
            ("tick_volume", "i8"),
            ("spread", "i8"),
        ],
    )
    fake = SimpleNamespace(
        TIMEFRAME_M1=1,
        TIMEFRAME_M5=5,
        TIMEFRAME_M15=15,
        TIMEFRAME_M30=30,
        TIMEFRAME_H1=60,
        TIMEFRAME_H4=240,
        TIMEFRAME_D1=1440,
        copy_rates_from_pos=lambda *_: rates,
    )
    gateway = ReadOnlyMT5Gateway(bar_timestamp_offset_seconds=7200)
    gateway._mt5 = fake  # type: ignore[assignment]
    frame = gateway.bars("GOLD", Timeframe.M5, 1)
    assert frame.iloc[0]["time"] == pd.Timestamp("2026-11-13T15:35:00Z")


def test_native_m1_mapping_is_available() -> None:
    raw_epoch = int(pd.Timestamp("2026-11-13T17:35:00Z").timestamp())
    rates = np.array(
        [(raw_epoch, 1.0, 2.0, 0.5, 1.5, 100, 20)],
        dtype=[
            ("time", "i8"),
            ("open", "f8"),
            ("high", "f8"),
            ("low", "f8"),
            ("close", "f8"),
            ("tick_volume", "i8"),
            ("spread", "i8"),
        ],
    )
    calls: list[int] = []

    def copy_rates(_symbol: str, timeframe: int, _position: int, _count: int) -> np.ndarray:
        calls.append(timeframe)
        return rates

    fake = SimpleNamespace(
        TIMEFRAME_M1=1,
        TIMEFRAME_M5=5,
        TIMEFRAME_M15=15,
        TIMEFRAME_M30=30,
        TIMEFRAME_H1=60,
        TIMEFRAME_H4=240,
        TIMEFRAME_D1=1440,
        copy_rates_from_pos=copy_rates,
    )
    gateway = ReadOnlyMT5Gateway()
    gateway._mt5 = fake  # type: ignore[assignment]
    gateway.bars("GOLD", Timeframe.M1, 1)
    assert calls == [1]


def test_bar_timestamp_offset_rejects_unreasonable_values() -> None:
    try:
        ReadOnlyMT5Gateway(bar_timestamp_offset_seconds=43201)
    except ValueError as exc:
        assert "offset" in str(exc)
    else:
        raise AssertionError("unreasonable broker bar offsets must fail closed")


def test_tick_history_query_and_results_use_explicit_broker_offset() -> None:
    raw_epoch_ms = int(pd.Timestamp("2026-11-13T17:35:00Z").timestamp() * 1000)
    ticks = np.array(
        [(raw_epoch_ms // 1000, 4000.0, 4000.5, raw_epoch_ms)],
        dtype=[("time", "i8"), ("bid", "f8"), ("ask", "f8"), ("time_msc", "i8")],
    )
    calls: list[tuple[datetime, datetime]] = []

    def copy_ticks(_symbol: str, start: datetime, end: datetime, _flags: int) -> np.ndarray:
        calls.append((start, end))
        return ticks

    fake = SimpleNamespace(COPY_TICKS_ALL=1, copy_ticks_range=copy_ticks)
    gateway = ReadOnlyMT5Gateway(tick_timestamp_offset_seconds=7200)
    gateway._mt5 = fake  # type: ignore[assignment]
    start = datetime(2026, 11, 13, 15, 34, tzinfo=UTC)
    end = datetime(2026, 11, 13, 15, 36, tzinfo=UTC)
    frame = gateway.ticks("GOLD", start, end)
    assert calls == [(start + pd.Timedelta(hours=2), end + pd.Timedelta(hours=2))]
    assert frame.iloc[0]["time"] == pd.Timestamp("2026-11-13T15:35:00Z")


def test_tick_timestamp_offset_rejects_unreasonable_values() -> None:
    try:
        ReadOnlyMT5Gateway(tick_timestamp_offset_seconds=-43201)
    except ValueError as exc:
        assert "offset" in str(exc)
    else:
        raise AssertionError("unreasonable broker tick offsets must fail closed")
