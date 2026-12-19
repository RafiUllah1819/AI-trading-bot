import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from goldbot.domain import SymbolSpec
from goldbot.experimental import video_cross_shadow as video
from goldbot.experimental.focused_trade_history import read_focused_trade_history
from goldbot.experimental.shadow_profit_portfolio import _sources

SPEC = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
MIDNIGHT = datetime(2026, 12, 8, tzinfo=UTC)


def _m5(direction: int = 1, *, recent_cross: bool = False) -> pd.DataFrame:
    """A long move one way until midnight, then a turn, cut at the candle after the cross."""
    moves = [1.0] * 40 + [-1.0] * 60
    if recent_cross:  # a short bounce crosses the averages about an hour before the real turn
        moves[-18:-8] = [4.0] * 10
        moves[-8:] = [-7.0] * 8
    moves += [1.5] * 40
    close = 3700 + direction * np.cumsum(moves)
    opened = np.r_[3700.0, close[:-1]]
    frame = pd.DataFrame({
        "time": pd.date_range(MIDNIGHT - timedelta(minutes=500), periods=len(close), freq="5min"),
        "open": opened, "high": np.maximum(opened, close) + 0.2,
        "low": np.minimum(opened, close) - 0.2, "close": close, "tick_volume": 100, "spread": 10,
    })
    fast, slow = (frame["close"].ewm(span=n, adjust=False).mean() for n in (9, 21))
    turned = (direction * (fast - slow) > 0) & (frame["time"] >= MIDNIGHT)
    return frame.iloc[: int(np.argmax(turned.to_numpy())) + 2].reset_index(drop=True)


class Gateway:
    """Serves the given ticks, one per minute, and the M1 bars that prove they are complete."""

    def __init__(self, start: datetime, prices: list[tuple[float, float]]) -> None:
        self.rows = [(start + timedelta(minutes=i, seconds=30), *p) for i, p in enumerate(prices)]

    def ticks(self, symbol: str, start: datetime, end: datetime, **_: Any) -> pd.DataFrame:
        rows = [row for row in self.rows if start <= row[0] <= end]
        return pd.DataFrame(rows, columns=["time", "bid", "ask"]) if rows else pd.DataFrame()

    def bars(self, symbol: str, timeframe: Any, count: int) -> pd.DataFrame:
        first = self.rows[0][0].replace(second=0)
        return pd.DataFrame({"time": [
            pd.Timestamp(first + timedelta(minutes=i)) for i in range(-5, len(self.rows))
        ]})


def _trades(path: Path) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("SELECT * FROM video_cross_trades ORDER BY opened")]


def _advance(
    path: Path, m5: pd.DataFrame, now: datetime, quote: tuple[datetime, float, float] | None,
    gateway: Gateway | None = None,
) -> None:
    video.advance_video_cross(
        path, gateway, "GOLD", m5, SPEC, now, quote,  # type: ignore[arg-type]
        max_spread_points=80, slippage_points=5,
    )


@pytest.mark.parametrize(("direction", "side"), [(1, "BUY"), (-1, "SELL")])
def test_a_confirmed_cross_gives_one_signal_with_its_stop_past_both_candles(
    direction: int, side: str,
) -> None:
    m5 = _m5(direction)
    signal = video.cross_signals(m5)[-1]
    last = m5.iloc[-2:]
    assert signal.side == side
    assert signal.confirmed_at == m5["time"].iloc[-1] + timedelta(minutes=5)
    assert signal.confirmed_at - signal.cross_at == timedelta(minutes=5)
    expected = last["low"].min() - 0.5 if side == "BUY" else last["high"].max() + 0.5
    assert signal.stop == pytest.approx(expected)
    # The cross alone is not enough: it needs the next candle.
    assert all(s.cross_at < signal.cross_at for s in video.cross_signals(m5.iloc[:-1]))


def test_another_cross_within_two_hours_blocks_the_signal() -> None:
    m5 = _m5(recent_cross=True)
    confirmed = m5["time"].iloc[-1] + timedelta(minutes=5)
    assert all(signal.confirmed_at != confirmed for signal in video.cross_signals(m5))


def test_balanced_variant_relaxes_only_frequency_filters() -> None:
    m5 = _m5()
    strict = video.cross_signals(m5)
    balanced = video.cross_signals(
        m5,
        quiet_candles=video.BALANCED_QUIET_CANDLES,
        min_slope_atr=video.BALANCED_MIN_SLOPE_ATR,
    )
    assert strict[-1] == balanced[-1]
    assert video.BALANCED_QUIET_CANDLES < video.QUIET_CANDLES
    assert video.BALANCED_MIN_SLOPE_ATR < video.MIN_SLOPE_ATR


def test_hour_research_is_separate_and_shadow_only(tmp_path: Path) -> None:
    path, m5 = tmp_path / "s.db", _m5()
    signal = video.cross_signals(
        m5, quiet_candles=video.BALANCED_QUIET_CANDLES,
        min_slope_atr=video.BALANCED_MIN_SLOPE_ATR,
    )[-1]
    now = signal.confirmed_at + timedelta(seconds=20)
    bid = float(m5["close"].iloc[-1])
    allowed = signal.confirmed_at.astimezone(video.PKT).hour in video.POSITIVE_HOURS_PKT
    video.advance_video_cross(
        path, Gateway(now, [(bid, bid + 0.3)]), "GOLD", m5, SPEC, now,
        (now, bid, bid + 0.3), max_spread_points=80, slippage_points=5,
        hour_filtered=True,
    )
    with closing(sqlite3.connect(path)) as db:
        count = db.execute("SELECT COUNT(*) FROM video_cross_positive_hours_trades").fetchone()[0]
    assert count == int(allowed)


def test_enters_once_at_the_live_quote_and_settles_at_the_target(tmp_path: Path) -> None:
    path, m5 = tmp_path / "s.db", _m5()
    signal = video.cross_signals(m5)[-1]
    now = signal.confirmed_at + timedelta(seconds=20)
    bid = float(m5["close"].iloc[-1])
    for _ in range(2):  # the same candle never opens a second trade
        _advance(path, m5, now, (now, bid, bid + 0.3), Gateway(now, [(bid, bid + 0.3)]))
    (trade,) = _trades(path)
    risk = trade["entry"] - trade["stop"]
    assert trade["entry"] == pytest.approx(bid + 0.3)
    assert trade["target"] - trade["entry"] == pytest.approx(2 * risk, abs=0.011)
    prices = [(bid + 1, bid + 1.3), (trade["target"] + 0.4, trade["target"] + 0.7)]
    later = now + timedelta(minutes=3)
    _advance(path, m5, later, None, Gateway(now + timedelta(seconds=5), prices))
    (trade,) = _trades(path)
    assert (trade["status"], trade["exit"]) == ("TP", trade["target"])
    assert trade["pnl"] == pytest.approx(2 * risk, abs=0.011)


def test_stop_is_booked_at_the_worse_price_with_slippage(tmp_path: Path) -> None:
    path, m5 = tmp_path / "s.db", _m5(-1)
    now = video.cross_signals(m5)[-1].confirmed_at + timedelta(seconds=20)
    bid = float(m5["close"].iloc[-1])
    _advance(path, m5, now, (now, bid, bid + 0.3))
    (trade,) = _trades(path)
    assert (trade["side"], trade["entry"]) == ("SELL", pytest.approx(bid))
    gap = trade["stop"] + 1.0
    _advance(path, m5, now + timedelta(minutes=2), None,
             Gateway(now + timedelta(seconds=5), [(gap - 0.3, gap)]))
    (trade,) = _trades(path)
    assert trade["status"] == "SL"
    assert trade["pnl"] == pytest.approx(trade["entry"] - gap - 0.05, abs=0.011)


@pytest.mark.parametrize(("delay", "spread", "waits"), [(130, 0.3, False), (20, 0.9, False),
                                                       (20, None, True)])
def test_late_or_costly_signals_are_missed_not_backfilled(
    tmp_path: Path, delay: int, spread: float | None, waits: bool,
) -> None:
    path, m5 = tmp_path / "s.db", _m5()
    now = video.cross_signals(m5)[-1].confirmed_at + timedelta(seconds=delay)
    bid = float(m5["close"].iloc[-1])
    _advance(path, m5, now, None if spread is None else (now, bid, bid + spread))
    assert _trades(path) == []
    with closing(sqlite3.connect(path)) as db:
        missed = db.execute("SELECT missed FROM video_cross_state").fetchone()[0]
    assert missed == (0 if waits else 1)
    _advance(path, m5, now + timedelta(seconds=5), (now, bid, bid + 0.3))
    assert len(_trades(path)) == int(waits)


def test_it_is_shown_but_cannot_reach_the_portfolio_or_the_trial(tmp_path: Path) -> None:
    path, m5 = tmp_path / "s.db", _m5()
    now = video.cross_signals(m5)[-1].confirmed_at + timedelta(seconds=20)
    bid = float(m5["close"].iloc[-1])
    video.advance_video_cross(
        path, Gateway(now, [(bid, bid + 0.3)]), "GOLD", m5, SPEC, now,  # type: ignore[arg-type]
        (now, bid, bid + 0.3), max_spread_points=80, slippage_points=5, balanced=True,
    )
    with closing(sqlite3.connect(path)) as db, db:
        queries, _ = _sources(db, "GOLD")
        assert "video" not in queries
        db.execute("UPDATE video_cross_balanced_trades SET closed=?,status='TP',pnl=9.5",
                   ((now + timedelta(minutes=9)).isoformat(),))
    history = read_focused_trade_history(path, "GOLD", now + timedelta(hours=1))
    shown = history["strategies"][video.VIDEO_CROSS_BALANCED]["limited"]
    assert shown["period"]["trades"] == 1 and shown["period"]["net_pnl"] == 9.5
    assert history["combined_days"] == {}
    assert history["entry_hours"] == {}
