import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from goldbot.domain import SymbolSpec, Timeframe
from goldbot.experimental.dual_rsi import (
    dual_rsi_markout,
    dual_rsi_signal,
    read_dual_rsi,
    record_dual_rsi_history,
)

SPEC = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 1.0, 0.01, 0)


@pytest.mark.parametrize(
    ("slow", "previous_fast", "fast", "expected"),
    [
        (54, 60, 63, "BUY"),
        (46, 40, 37, "SELL"),
        (54, 61, 63, None),
        (46, 39, 37, None),
        (54, 58, 60, None),
        (46, 42, 40, None),
        (50, 58, 63, None),
        (46, 58, 63, None),
        (54, 42, 37, None),
        (float("nan"), 58, 63, None),
    ],
)
def test_dual_rsi_requires_a_fresh_cross_with_the_correct_trend(
    slow: float, previous_fast: float, fast: float, expected: str | None,
) -> None:
    assert dual_rsi_signal(slow, previous_fast, fast) == expected


def test_dual_rsi_history_settles_once_and_preserves_latest_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "signals.db"
    start = datetime(2026, 12, 1, tzinfo=UTC)
    bars = pd.DataFrame({
        "time": pd.date_range(start, periods=53, freq="h"), "open": 3640.,
        "close": [3640.] * 51 + [3643., 3644.], "spread": 50,
    })

    def fake_rsi(close: pd.Series, period: int) -> pd.Series:
        values = [55.] * len(close) if period == 50 else ([58.] * 50 + [63.] * len(close))
        return pd.Series(values[:len(close)], index=close.index)

    monkeypatch.setattr("goldbot.experimental.dual_rsi.rsi", fake_rsi)
    assert read_dual_rsi(path, "GOLD", since=start) == []
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE dual_rsi_signals (
            symbol TEXT, timeframe TEXT, candle_close TEXT, direction TEXT, pnl_1h REAL,
            pnl_2h REAL, PRIMARY KEY(symbol, timeframe, candle_close))""")
        db.execute("INSERT INTO dual_rsi_signals VALUES (?, ?, ?, ?, ?, ?)", (
            "GOLD", "H1", (start + timedelta(hours=51)).isoformat(), "BUY", 2.4, None,
        ))
    early = {Timeframe.H1: bars.iloc[:51]}
    record_dual_rsi_history(path, "GOLD", early, SPEC, 5., since=start)
    h1 = read_dual_rsi(path, "GOLD", since=start)[-1]
    assert h1["latest"]["direction"] == "BUY"
    assert h1["recent"][0]["pnl_1h"] == 2.4
    assert h1["recent"][0]["pnl_2h"] is None
    assert h1["recent"][0]["entry_price"] is None
    record_dual_rsi_history(path, "GOLD", {Timeframe.H1: bars}, SPEC, 5., since=start)
    record_dual_rsi_history(path, "GOLD", early, SPEC, 5., since=start)
    results = read_dual_rsi(path, "GOLD", since=start, today_since=start + timedelta(days=3))
    assert [row["timeframe"] for row in results] == ["M5", "M15", "M30", "H1"]
    h1 = results[-1]
    assert h1["latest"]["direction"] is None
    assert h1["summary"]["signals"] == 1
    assert h1["today"]["signals"] == 0
    assert h1["summary"]["pnl_1h"]["wins"] == 1
    assert h1["summary"]["pnl_1h"]["net_pnl"] == 2.4
    assert h1["summary"]["pnl_1h"]["gross_profit"] == 2.4
    assert h1["recent"][0]["pnl_2h"] == 3.4
    assert h1["recent"][0]["entry_price"] == 3640.55
    assert h1["recent"][0]["previous_rsi10"] == 58


def test_dual_rsi_sell_exit_uses_ask_and_skips_a_missing_bar() -> None:
    start = datetime(2026, 12, 1, tzinfo=UTC)
    bars = pd.DataFrame({
        "time": pd.date_range(start, periods=3, freq="h"), "open": 3640.,
        "close": [3640., 3637., 3636.], "spread": [50, 60, 70],
    })
    assert dual_rsi_markout(bars, 0, Timeframe.H1, "SELL", SPEC, 5., 1) == 2.3
    assert dual_rsi_markout(bars.drop(1), 0, Timeframe.H1, "SELL", SPEC, 5., 2) is None
