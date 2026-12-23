"""Forward-only M5 EMA 9/21 breakout-final shadow journal.

BUY and SELL are mirrors.  A fresh EMA cross is deliberately *not* required:

1. EMA 9 is on the directional side of EMA 21 throughout the pattern.
2. Price forms a local extreme and then completes at least one pullback candle.
   Touching either EMA is allowed, but is not required.
3. A fresh broker quote breaks the pre-pullback extreme.
4. Entry is at the executable quote, SL is $0.50 beyond the pullback swing,
   and TP is 1R.

This journal is available only to the shadow/practice portfolio.  The protected
XM portfolio source intentionally never reads it.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd

from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.experimental.ema_retest_break import Rule, _settle, _stamp, _tables
from goldbot.experimental.ema_wick_shadow import Quote
from goldbot.experimental.ema921_trend import BREAKOUTS, RETESTS, TrendStudy
from goldbot.features.indicators import ema

STRATEGY = "m5_ema9_21_breakout_final"
NAME = "EMA 9/21 Breakout Final"
FINAL_RULE = Rule(STRATEGY, "ema921_breakout_final", "ema921_final", "EMA21")
PATTERN_BARS = 12
STOP_BUFFER = 0.50
MAX_RISK = 20.0


@dataclass(frozen=True)
class PendingBreakout:
    side: Literal["BUY", "SELL"]
    level: float
    stop: float
    formed_at: datetime  # Stable pivot key used by existing journals and replay.
    confirmed_at: datetime


def pending_breakout(closed: pd.DataFrame) -> PendingBreakout | None:
    """Return the newest unbroken pullback structure using closed M5 bars only."""
    frame = closed.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    if len(frame) < 30:
        return None
    fast = ema(frame["close"].astype(float), 9).to_numpy()
    slow = ema(frame["close"].astype(float), 21).to_numpy()
    return _pending_breakout_at(frame, fast, slow, len(frame))


def _pending_breakout_at(
    frame: pd.DataFrame,
    fast: np.ndarray,
    slow: np.ndarray,
    end: int,
) -> PendingBreakout | None:
    """Fast replay form of :func:`pending_breakout`, ending before bar ``end``."""
    high = frame["high"].astype(float).to_numpy()
    low = frame["low"].astype(float).to_numpy()
    close = frame["close"].astype(float).to_numpy()
    opened = frame["open"].astype(float).to_numpy()
    times = pd.to_datetime(frame["time"], utc=True)
    return _pending_breakout_arrays(fast, slow, high, low, close, opened, times, end)


def _pending_breakout_arrays(
    fast: np.ndarray,
    slow: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    opened: np.ndarray,
    times: pd.Series,
    end: int,
) -> PendingBreakout | None:
    """Array form used by chronological replay without repeatedly copying the frame."""
    found: list[tuple[int, PendingBreakout]] = []
    for sign, side in ((1, "BUY"), (-1, "SELL")):
        for pivot in range(end - 2, max(2, end - PATTERN_BARS - 1), -1):
            # Alignment, not EMA colour and not a newly occurring cross, defines the trend.
            if not np.all(sign * (fast[pivot:end] - slow[pivot:end]) > 0):
                continue
            after = slice(pivot + 1, end)
            previous = slice(max(0, pivot - 2), pivot)
            if sign == 1:
                local_extreme = high[pivot] >= high[previous].max()
                pullbacks = (close[after] < opened[after]) | (np.diff(close[pivot:end]) < 0)
                still_unbroken = high[pivot + 1:end].max() <= high[pivot]
                level = high[pivot]
                stop = low[after].min() - STOP_BUFFER
            else:
                local_extreme = low[pivot] <= low[previous].min()
                pullbacks = (close[after] > opened[after]) | (np.diff(close[pivot:end]) > 0)
                still_unbroken = low[pivot + 1:end].min() >= low[pivot]
                level = low[pivot]
                stop = high[after].max() + STOP_BUFFER
            if not (local_extreme and pullbacks.any() and still_unbroken):
                continue
            first_pullback = pivot + 1 + int(np.argmax(pullbacks))
            formed = times.iloc[pivot + 1].to_pydatetime().astimezone(UTC)
            confirmed = times.iloc[first_pullback] + pd.Timedelta(minutes=5)
            typed_side = cast(Literal["BUY", "SELL"], side)
            found.append((pivot, PendingBreakout(
                typed_side, float(level), float(stop), formed, confirmed.to_pydatetime().astimezone(UTC),
            )))
            break
    return max(found, key=lambda item: item[0])[1] if found else None


def _trend_setup(closed: pd.DataFrame, rule: Rule, quote: Quote) -> PendingBreakout | None:
    if len(closed) < 30:
        return None
    study = TrendStudy(closed, slow_span=15 if rule.line == "EMA15" else 21)
    end = len(closed)
    confirmed = study.times.iloc[-1] + pd.Timedelta(minutes=5)
    age = quote.time - confirmed
    if age < pd.Timedelta(0) or age >= pd.Timedelta(minutes=5):
        return None
    if rule in BREAKOUTS:
        signal = study.breakout(end)
    elif rule in RETESTS and age <= pd.Timedelta(minutes=2):
        signal = next((item for i, item in study.retests() if i == end), None)
    else:
        return None
    if signal is None:
        return None
    return PendingBreakout(
        "BUY" if signal.sign == 1 else "SELL",
        signal.trigger if signal.trigger is not None else quote.bid,
        signal.stop, study.times.iloc[signal.cross].to_pydatetime(), confirmed.to_pydatetime(),
    )


def advance_breakout_final(
    path: Path,
    gateway: ReadOnlyMT5Gateway,
    symbol: str,
    m5: pd.DataFrame,
    spec: SymbolSpec,
    now: datetime,
    quote: Quote | None,
    *,
    max_spread_points: float,
    slippage_points: float,
    entries_only: bool = False,
    rule: Rule = FINAL_RULE,
) -> None:
    """Settle the open shadow trade, then record a fresh live breakout if eligible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        with db:
            _tables(db, symbol, now, rule)
        busy = db.execute(
            f"SELECT * FROM {rule.trades} WHERE symbol=? AND closed IS NULL",
            (symbol,),
        ).fetchone()
        if busy is not None:
            if entries_only:
                return
            with db:
                if _settle(
                    db, busy, gateway, spec, now, slippage_points * spec.point, rule,
                    trail=rule in RETESTS,
                ):
                    busy = None
        if busy is not None or quote is None:
            return
        closed = only_closed_bars(m5, Timeframe.M5, now=now)
        if rule == FINAL_RULE:
            setup = pending_breakout(closed)
        else:
            setup = _trend_setup(closed, rule, quote)
        if setup is None or quote.time < setup.confirmed_at:
            return
        handled = db.execute(
            f"SELECT last_candle FROM {rule.state} WHERE symbol=?", (symbol,),
        ).fetchone()[0]
        if handled is not None and datetime.fromisoformat(handled) >= setup.formed_at:
            return
        sign = 1 if setup.side == "BUY" else -1
        # The old high/low is broken by the live broker bid; no breakout candle close is required.
        if rule not in RETESTS and sign * (quote.bid - setup.level) <= 0:
            return
        spread = quote.ask - quote.bid
        entry = quote.ask if sign == 1 else quote.bid
        if rule not in RETESTS:
            entry += sign * slippage_points * spec.point
        risk = sign * (entry - setup.stop)
        if rule in RETESTS and np.isfinite(risk):
            risk = min(MAX_RISK, max(4.0, risk))
        minimum = spec.stops_level * spec.point
        reason = None
        if not 0 <= spread <= max_spread_points * spec.point:
            reason = "SPREAD"
        elif not np.isfinite(risk) or risk <= minimum:
            reason = "STOP_INVALID"
        elif risk > MAX_RISK:
            reason = "STRUCTURE_RISK_OVER_20"
        with db:
            if reason is None:
                db.execute(f"""INSERT INTO {rule.trades}
                    (symbol,opened,side,confirmed_at,entry,stop,target,cursor,looked_at)
                    VALUES (?,?,?,?,?,?,?,?,?)""", (
                        symbol, _stamp(quote.time), setup.side, _stamp(setup.confirmed_at), entry,
                        round(entry - sign * risk, spec.digits),
                        round(entry + sign * risk, spec.digits),
                        _stamp(quote.time), _stamp(quote.time),
                    ))
            db.execute(
                f"UPDATE {rule.state} SET last_candle=?,missed=missed+? WHERE symbol=?",
                (_stamp(setup.formed_at), int(reason is not None), symbol),
            )
