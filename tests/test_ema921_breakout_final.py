import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from goldbot.experimental.ema921_breakout_final import FINAL_RULE, pending_breakout
from goldbot.experimental.ema_retest_break import _tables
from goldbot.experimental.shadow_profit_portfolio import _sources
from goldbot.features.indicators import ema


def _bars(direction: int = 1) -> pd.DataFrame:
    base = np.r_[np.linspace(100, 120, 40), [121, 122, 123, 124, 125, 124.7, 124.4,
                                                   124.6, 124.8, 124.9]]
    close = base if direction == 1 else 200 - base
    opened = np.r_[close[0] - direction * 0.2, close[:-1]]
    return pd.DataFrame({
        "time": pd.date_range("2026-12-18T06:00:00Z", periods=len(close), freq="5min"),
        "open": opened,
        "high": np.maximum(opened, close) + 0.2,
        "low": np.minimum(opened, close) - 0.2,
        "close": close,
        "tick_volume": 100,
        "spread": 40,
    })


def test_alignment_pullback_is_enough_without_fresh_cross_or_ema_touch() -> None:
    bars = _bars()
    setup = pending_breakout(bars)
    assert setup is not None and setup.side == "BUY"
    fast, slow = ema(bars["close"], 9), ema(bars["close"], 21)
    # Alignment existed well before the pattern, so this is not a fresh-cross strategy.
    assert fast.iloc[-10] > slow.iloc[-10]
    # The pullback remained above both averages: touching an EMA is genuinely optional.
    assert bars["low"].iloc[-5:].min() > max(fast.iloc[-1], slow.iloc[-1])
    assert setup.level == bars["high"].iloc[-6]
    assert setup.stop == bars["low"].iloc[-5:].min() - 0.50


def test_sell_is_the_exact_mirror() -> None:
    setup = pending_breakout(_bars(-1))
    assert setup is not None and setup.side == "SELL"


def test_practice_can_read_final_but_xm_source_cannot(tmp_path: Path) -> None:
    path = tmp_path / "signals.sqlite"
    now = datetime(2026, 12, 18, 12, tzinfo=UTC)
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        _tables(db, "GOLD", now, FINAL_RULE)
        db.execute(f"""INSERT INTO {FINAL_RULE.trades}
            (symbol,opened,side,confirmed_at,entry,stop,target,cursor,looked_at)
            VALUES ('GOLD',?,'BUY',?,3700,3695,3705,?,?)""", (now.isoformat(),) * 4)
        practice_sql, practice_args = _sources(db, "GOLD", practice=True)
        xm_sql, xm_args = _sources(db, "GOLD", practice=False)
        assert any(
            row["strategy"] == FINAL_RULE.name
            for row in db.execute(f"SELECT * FROM ({practice_sql})", practice_args)
        )
        assert xm_sql == ""
        assert xm_args == []


def test_confirmation_uses_pullback_close_and_keeps_existing_pivot_key() -> None:
    bars = _bars()
    # The two highs tie in the fixture. The newest pivot is the 09:45 bar.
    setup = pending_breakout(bars)
    assert setup is not None
    assert setup.formed_at == bars.iloc[-4].time
    assert setup.confirmed_at == bars.iloc[-3].time

    # A higher earlier wick and a flat bar delay the first actual pullback.
    bars.loc[44, "high"] = 126
    bars.loc[45, "close"] = bars.loc[45, "open"]
    delayed = pending_breakout(bars)
    assert delayed is not None
    assert delayed.formed_at == bars.iloc[-5].time
    assert delayed.confirmed_at == bars.iloc[-3].time
