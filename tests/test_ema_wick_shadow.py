from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from goldbot.domain import SymbolSpec, Timeframe
from goldbot.experimental import ema_wick_shadow
from goldbot.experimental.ema_wick_shadow import (
    Candle,
    Quote,
    Signal,
    continuation_signals,
)

BAR = timedelta(minutes=5)


def bars(prices: list[tuple[float, float, float, float]], sign: int = 1) -> list[Candle]:
    out = []
    for i, (op, high, low, close) in enumerate(prices):
        when = datetime(2026, 12, 10, tzinfo=UTC) + i * BAR
        a, b = (100 + sign * high, 100 + sign * low)
        fast = 100 if i == 0 else 100 + sign
        out.append(Candle(when, 100 + sign * op, max(a, b), min(a, b),
                          100 + sign * close, 10, fast, 100))
    return out


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("minutes", [3, 5])
def test_quote_breakout_and_two_candle_retest_are_independent(sign: int, minutes: int) -> None:
    duration = timedelta(minutes=minutes)
    candles = bars([
        (0, 1, -1, 0), (0, 2, -1, 1), (2, 6, 2, 5), (5, 5.5, 2, 3),
        (3, 3.4, -0.5, 0.25), (2, 5, 1.5, 4), (3, 5, 0.5, 4),
        (3, 5, 2, 4), (4, 5, 0.5, 1.5), (2, 5, 1.5, 4), (3, 8, 2, 4),
    ], sign)
    start = candles[0].time
    candles = [bar._replace(time=start + i * duration) for i, bar in enumerate(candles)]
    signals, pending, _ = continuation_signals(candles[:-1], duration)
    assert list(signals) == [candles[i].time + duration for i in (5, 9)]
    assert [s.level for s in signals.values()] == [100, 100 + sign]
    assert {s.kind for s in signals.values()} == {"EMA Retest"}
    assert {s.side for s in signals.values()} == {"BUY" if sign == 1 else "SELL"}
    assert {s.cross_at for s in signals.values()} == {candles[1].time + duration}
    assert pending is not None and pending.level == 100 + sign * 6
    after, pending, state = continuation_signals(candles, duration)
    assert after == signals
    assert pending is None and state["status"] == "BREAKOUT PASSED"
    for length in range(1, len(candles)):
        earlier, _, _ = continuation_signals(candles[:length], duration)
        assert earlier == {
            t: signal for t, signal in signals.items() if t <= candles[length - 1].time + duration
        }


def test_opposite_cross_cancels_both_pending_setups() -> None:
    candles = bars([
        (0, 1, -1, 0), (0, 2, -1, 1), (2, 6, 2, 5), (5, 5.5, 2, 3),
        (3, 4, 0, 0.5), (2, 5, 1.5, 4),
    ])
    signals, breakout, _ = continuation_signals(candles, BAR)
    assert signals and breakout
    cancelled, pending, state = continuation_signals(
        candles[:-1] + [candles[-1]._replace(fast=99)], BAR,
    )
    assert not cancelled and pending is None
    assert state["status"] == "INVALIDATED"
    assert state["cross_direction"] == "SELL"


def test_setup_expires_after_twelve_candles() -> None:
    candles = bars([
        (0, 1, -1, 0), (0, 2, -1, 1), (1, 5, 1, 4), (4, 4.2, 0, 2),
        *((2, 4, 0, 2),) * 12,
    ])
    signals, pending, state = continuation_signals(candles, BAR)
    assert pending is None
    assert all(signal.kind == "EMA Retest" for signal in signals.values())
    assert state["status"] == "EXPIRED"


@pytest.mark.parametrize("timeframe", [Timeframe.M3, Timeframe.M5])
@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_live_quote_entry_and_opening_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeframe: Timeframe, side: str,
) -> None:
    duration = timedelta(minutes=int(timeframe.value[1:]))
    sign = 1 if side == "BUY" else -1
    start = datetime(2026, 12, 10, tzinfo=UTC)
    opens = start + 301 * duration
    trigger = opens + timedelta(seconds=30)
    frame = pd.DataFrame([
        (start + i * duration, 3700, 3710, 3690, 3700, 10) for i in range(304)
    ], columns=["time", "open", "high", "low", "close", "spread"])
    signal = Signal(side, "Breakout", 3700, start, opens - duration, 3700 - sign * 4)
    next_retest = signal._replace(kind="EMA Retest", structure_at=opens + duration)
    monkeypatch.setattr(
        ema_wick_shadow, "continuation_signals",
        lambda *args: ({opens + duration: next_retest}, signal, {}),
    )
    path = tmp_path / "ema.db"
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    exit_tick = trigger + timedelta(seconds=1)
    bid = 3700 + sign * 0.25
    early_bad_bid = 3700 - sign * 10
    exit_bid = 3700 + sign * 6

    def poll(when: datetime, quote: Quote | None = None) -> dict[str, Any]:
        ema_wick_shadow.record_ema_wick_shadow(
            path, "GOLD", frame, spec, when, 80, 5, timeframe=timeframe, quote=quote,
            read_ticks=lambda *_: pd.DataFrame([
                (opens, early_bad_bid, early_bad_bid + 0.10),
                (exit_tick, exit_bid, exit_bid + 0.10),
            ], columns=["time", "bid", "ask"]),
        )
        journal = ema_wick_shadow.read_ema_wick_shadow(path, "GOLD")
        return next(track for track in journal["tracks"] if track["timeframe"] == timeframe.value)

    assert poll(opens)["state"]["breakout"]["status"] == "WAITING FOR QUOTE"
    stale = poll(trigger, Quote(opens, bid, bid + 0.10))
    assert stale["state"]["breakout"]["status"] == "WAITING FOR QUOTE" and not stale["trades"]
    touching = poll(trigger, Quote(trigger, 3700, 3700.10))
    assert touching["state"]["breakout"]["status"] == "WAITING FOR BREAKOUT"
    assert not touching["trades"]
    blocked = poll(trigger, Quote(trigger, bid, bid + 1))
    assert blocked["state"]["eligibility"] == "Spread too wide" and not blocked["trades"]
    assert blocked["state"]["breakout"]["last_attempt"]["reason"] == "Spread too wide"
    assert blocked["state"]["breakout"]["last_attempt"]["level"] == 3700
    first = poll(trigger, Quote(trigger, bid, bid + 0.10))
    assert first["entry_types"][0]["entries"] == first["entry_types"][0]["open"] == 1
    assert first["state"]["breakout"]["status"] == "SHADOW ENTRY"
    repeat = poll(trigger, Quote(trigger, bid, bid + 0.10))
    assert repeat["entry_types"][0]["entries"] == 1
    assert repeat["trades"] == first["trades"]
    assert repeat["state"]["breakout"]["status"] == "PROCESSED"
    assert repeat["state"]["breakout"]["last_attempt"]["at"] == trigger.isoformat()
    settled_at = opens + duration
    settled = poll(settled_at, Quote(settled_at, bid, bid + 0.10))
    breakout, ema_retest, _ = settled["entry_types"]
    assert (breakout["entries"], breakout["open"], breakout["closed"]) == (1, 0, 1)
    assert [p["net_pnl"] for p in breakout["plans"]] == [4, 5]
    assert ema_retest["entries"] == 1
    breakout_trades = [t for t in settled["trades"] if t["setup_type"] == "Breakout"]
    assert {t["closed_at"] for t in breakout_trades} == {exit_tick.isoformat()}
    focus = ema_wick_shadow.read_ema_wick_shadow(path, "GOLD", closed_since=start)["m5_retest_5"]
    assert focus["today"] == {"trades": 0, "net_pnl": None}
    if timeframe == Timeframe.M5:
        assert focus["latest"]["status"] == "OPEN"
        done = poll(settled_at + duration)
        [retest_five] = [
            trade for trade in done["trades"]
            if trade["setup_type"] == "EMA Retest" and trade["tp_cash"] == 5
        ]
        focus = ema_wick_shadow.read_ema_wick_shadow(
            path, "GOLD", closed_since=settled_at,
        )["m5_retest_5"]
        assert focus["today"] == {"trades": 1, "net_pnl": retest_five["pnl"]}
        assert focus["total"]["net_pnl"] == retest_five["pnl"]
        assert [row["pnl"] for row in focus["recent"]] == [retest_five["pnl"]]
    else:
        assert focus["latest"] is None


def test_shared_position_blocks_new_signal_on_other_timeframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = datetime(2026, 12, 10, tzinfo=UTC)
    now = start + 301 * BAR
    path = tmp_path / "ema.db"
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)

    def poll(timeframe: Timeframe, expiry: datetime, quote: Quote | None = None) -> None:
        duration = timedelta(minutes=int(timeframe.value[1:]))
        frame = pd.DataFrame([
            (now + i * duration, 3700, 3701, 3699, 3700, 10) for i in range(-301, 0)
        ], columns=["time", "open", "high", "low", "close", "spread"])
        ema_wick_shadow.record_ema_wick_shadow(
            path, "GOLD", frame, spec, expiry, 80, 5, timeframe=timeframe, quote=quote,
        )

    pending = Signal("BUY", "Breakout", 3700, start, now, 3696)
    monkeypatch.setattr(ema_wick_shadow, "continuation_signals", lambda *args: ({}, pending, {}))
    poll(Timeframe.M5, now)
    poll(Timeframe.M3, now)
    tick = now + timedelta(seconds=1)
    poll(Timeframe.M5, tick, Quote(tick, 3700.25, 3700.35))
    poll(Timeframe.M3, tick, Quote(tick, 3700.25, 3700.35))
    m3, m5 = ema_wick_shadow.read_ema_wick_shadow(path, "GOLD")["tracks"]
    assert m3["state"]["eligibility"] == "Open shadow position"
    assert m3["state"]["breakout"]["last_attempt"]["reason"] == "Open shadow position"
    assert not m3["trades"]
    assert m5["entry_types"][0]["entries"] == 1
