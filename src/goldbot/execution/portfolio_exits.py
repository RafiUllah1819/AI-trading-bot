"""The user's SL, TP and exit rules for XM portfolio copies, from 18 Dec 2026. Demo only.

All strategies (``demo_portfolio_structure_exits_enabled``):
1. SL goes $0.50 past the low or high of the last 20 closed M5 candles, $4 to $20 from the entry.
2. TP is 1:1 of that SL.
3. Once the trade has been $5 in profit, SL trails the last five closed M1 candles with a
   spread/0.20-ATR buffer. It moves only when that structure is already beyond entry.
4. After the trade has reached $5, a confirmed hard M5 reversal closes it while profit remains.
The copy then ends by its own SL or TP, or at the strategy's time limit, not with its shadow trade.

M5 EMA/VWAP only (``demo_vwap_reversal_exit_enabled``):
5. Within $1 of 1:1, SL locks half of the target and TP moves to 1:2.

The broker always holds an SL and a TP, so a stopped bot or a sleeping PC leaves the trade
protected. Shadow trades keep their original levels and exits.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from typing import Any

from goldbot.config import Settings
from goldbot.execution.portfolio_demo import PORTFOLIO_DEMO_MAGIC
from goldbot.experimental.forward_exits import VWAP

# Price distances. At the route's fixed 0.01 lot, $1 of gold price is $1 of profit.
LEVEL_CANDLES = 20
LEVEL_BUFFER = 0.50
MINIMUM_STOP, MAXIMUM_STOP = 4.0, 20.0
LOCK_FROM = 5.0
LOCK_STEP = 0.05  # smaller improvements are not worth an order to the broker
M1_TRAIL_CANDLES = 5
M1_ATR_CANDLES = 14
M1_TRAIL_ATR_BUFFER = 0.20
M1_MINIMUM_LOCK = 0.50
ARM_PROFIT = 5.0
MINIMUM_PROFIT = 0.50
CANDLE_BODY_ATR = 0.3
ATR_CANDLES = 14
EXTEND_WITHIN = 1.0
EXTENDED_LOCK = 0.5
EXTENDED_REWARD = 2.0
CANDLE_SECONDS = 300
# A candle is judged once, right after it closes.
CANDLE_FRESH_SECONDS = 60
MAX_M1_BARS = 5_000


def _closed_m5(mt5: Any, symbol: str, count: int, clock: float) -> list[Any]:
    rows = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, count + 2)
    return [
        bar for bar in (() if rows is None else rows) if int(bar["time"]) + CANDLE_SECONDS <= clock
    ][-count:]


def _closed_m1(mt5: Any, symbol: str, count: int, clock: float) -> list[Any]:
    rows = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, count + 2)
    return [
        bar for bar in (() if rows is None else rows) if int(bar["time"]) + 60 <= clock
    ][-count:]


def _m1_structure_lock(
    mt5: Any, symbol: str, position: Any, sign: int, clock: float,
) -> float | None:
    """Profit locked by a causal M1 swing trail, or None until structure is usable."""
    count = M1_ATR_CANDLES + 1
    closed = _closed_m1(mt5, symbol, count, clock)
    info, tick = mt5.symbol_info(symbol), mt5.symbol_info_tick(symbol)
    if len(closed) < count or info is None or tick is None:
        return None
    ranges = [
        max(float(bar["high"]), float(before["close"]))
        - min(float(bar["low"]), float(before["close"]))
        for before, bar in zip(closed, closed[1:], strict=False)
    ]
    atr = sum(ranges) / len(ranges)
    spread = max(0.0, float(tick.ask) - float(tick.bid))
    buffer = max(spread, M1_TRAIL_ATR_BUFFER * atr)
    recent = closed[-M1_TRAIL_CANDLES:]
    stop = (
        min(float(bar["low"]) for bar in recent) - buffer
        if sign == 1
        else max(float(bar["high"]) for bar in recent) + buffer
    )
    lock = sign * (stop - float(position.price_open))
    return lock if lock >= M1_MINIMUM_LOCK else None


def apply_structure_levels(
    settings: Settings, candidates: list[dict[str, Any]], *, mt5: Any,
) -> list[dict[str, Any]]:
    """Replace each candidate's SL and TP with the support/resistance SL and a 1:1 TP."""
    if not settings.demo_portfolio_structure_exits_enabled or not candidates:
        return candidates
    tick, info = mt5.symbol_info_tick(settings.symbol), mt5.symbol_info(settings.symbol)
    if tick is None or info is None:
        raise ValueError("XM quote unavailable for the support/resistance stop")
    bars = _closed_m5(mt5, settings.symbol, LEVEL_CANDLES, int(tick.time_msc) / 1000)
    if len(bars) < LEVEL_CANDLES:
        raise ValueError("not enough closed M5 candles for the support/resistance stop")
    support = min(float(bar["low"]) for bar in bars)
    resistance = max(float(bar["high"]) for bar in bars)
    changed = []
    for item in candidates:
        sign = 1 if item["direction"] == "BUY" else -1
        entry = float(item["entry"])
        level = support if sign == 1 else resistance
        distance = min(max(sign * (entry - level) + LEVEL_BUFFER, MINIMUM_STOP), MAXIMUM_STOP)
        changed.append({
            **item, "stop_loss": round(entry - sign * distance, int(info.digits)),
            "take_profit": round(entry + sign * distance, int(info.digits)), "reward_risk": 1.0,
        })
    return changed


def _copies(settings: Settings, mt5: Any) -> tuple[list[Any], set[int]]:
    """Open XM positions of the portfolio route, and which tickets copy M5 EMA/VWAP."""
    positions = [
        position for position in mt5.positions_get(symbol=settings.symbol) or ()
        if int(getattr(position, "magic", -1)) == PORTFOLIO_DEMO_MAGIC
    ]
    if not positions or not settings.demo_execution_db.exists():
        return positions, set()
    with closing(sqlite3.connect(
        settings.demo_execution_db.resolve().as_uri() + "?mode=ro", uri=True,
    )) as db:
        return positions, {row[0] for row in db.execute(
            "SELECT ticket FROM submissions WHERE status='FILLED' AND candidate_id LIKE ?",
            (f"fixed:{VWAP}:%",),
        )}


def _planned_reward(mt5: Any, position: Any, sign: int) -> float | None:
    """Distance from the fill to the TP the order was opened with."""
    orders = [
        order for order in mt5.history_orders_get(position=int(position.ticket)) or ()
        if float(order.tp) > 0
    ]
    if not orders:
        return None
    first = min(orders, key=lambda order: (int(order.time_setup), int(order.ticket)))
    return sign * (float(first.tp) - float(position.price_open))


def _best_profit(mt5: Any, symbol: str, position: Any, sign: int, clock: float) -> float:
    """Highest profit since entry, from M1 candles that began after the entry minute."""
    opened = int(position.time_msc) // 1000
    count = min(int(clock - opened) // 60 + 2, MAX_M1_BARS)
    bars = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, max(count, 1))
    point = float(mt5.symbol_info(symbol).point)
    entry = float(position.price_open)
    return max((
        float(bar["high"]) - entry if sign == 1
        else entry - float(bar["low"]) - float(bar["spread"]) * point
        for bar in (() if bars is None else bars) if int(bar["time"]) > opened
    ), default=0.0)


def _candle_against(mt5: Any, symbol: str, position: Any, sign: int, clock: float) -> bool:
    """Whether the M5 candle that just closed moved hard against the trade."""
    closed = _closed_m5(mt5, symbol, ATR_CANDLES + 1, clock)
    if len(closed) < ATR_CANDLES + 1:
        return False
    last, previous = closed[-1], closed[-2]
    ended = int(last["time"]) + CANDLE_SECONDS
    if clock - ended > CANDLE_FRESH_SECONDS or ended * 1000 <= int(position.time_msc):
        return False
    ranges = [
        max(float(bar["high"]), float(before["close"]))
        - min(float(bar["low"]), float(before["close"]))
        for before, bar in zip(closed, closed[1:], strict=False)
    ]
    average = sum(ranges) / len(ranges)
    body = sign * (float(last["close"]) - float(last["open"]))
    beyond = (
        float(last["close"]) < float(previous["low"]) if sign == 1
        else float(last["close"]) > float(previous["high"])
    )
    return average > 0 and body <= -CANDLE_BODY_ATR * average and beyond


def manage_portfolio_exits(
    settings: Settings, *, mt5: Any, now: datetime, peaks: dict[int, float],
) -> tuple[bool, list[dict[str, Any]]]:
    """Apply rules 3 to 5 to open copies. Returns whether any needs watching, and what was done.

    ``peaks`` keeps each trade's best profit between calls; M1 candles fill it after a restart.
    """
    from goldbot.execution.demo import close_demo_position, restore_demo_position_protection

    structure = settings.demo_portfolio_structure_exits_enabled
    if not (structure or settings.demo_vwap_reversal_exit_enabled):
        return False, []
    positions, vwap_tickets = _copies(settings, mt5)
    owned = settings.model_copy(update={"demo_magic_number": PORTFOLIO_DEMO_MAGIC})
    watched = False
    results: list[dict[str, Any]] = []
    for position in positions:
        ticket = int(position.ticket)
        vwap = settings.demo_vwap_reversal_exit_enabled and ticket in vwap_tickets
        if not (structure or vwap):
            continue
        watched = True
        tick, info = mt5.symbol_info_tick(settings.symbol), mt5.symbol_info(settings.symbol)
        sign = 1 if int(position.type) == int(mt5.ORDER_TYPE_BUY) else -1
        reward = _planned_reward(mt5, position, sign)
        if tick is None or info is None or reward is None or reward <= 0:
            continue
        entry, stop, target = (float(getattr(position, key)) for key in ("price_open", "sl", "tp"))
        if stop <= 0 or target <= 0 or sign * (target - entry) > 1.5 * reward:
            continue  # unprotected, or already running to 1:2 on the broker's own SL and TP
        locked = sign * (stop - entry)
        profit = sign * (float(tick.bid if sign == 1 else tick.ask) - entry)
        peaks[ticket] = max(peaks.get(ticket, 0.0), profit)

        def protect(step: str, lock: float, aim: float, *, _ticket: int = ticket,
                    _sign: int = sign, _entry: float = entry, _profit: float = profit,
                    _digits: int = int(info.digits)) -> None:
            result = restore_demo_position_protection(
                owned, position_ticket=_ticket, stop_loss=round(_entry + _sign * lock, _digits),
                take_profit=round(aim, _digits), mt5=mt5, now=now,
            )
            results.append({"step": step, "profit": round(_profit, 2), **result.to_dict()})

        if vwap and profit >= reward - EXTEND_WITHIN and profit > EXTENDED_LOCK * reward:
            protect("EXTENDED", max(EXTENDED_LOCK * reward, locked),
                    entry + sign * EXTENDED_REWARD * reward)
            continue
        clock = int(tick.time_msc) / 1000
        if (structure or vwap) and profit >= MINIMUM_PROFIT and _candle_against(
            mt5, settings.symbol, position, sign, clock,
        ):
            peaks[ticket] = max(
                peaks[ticket], _best_profit(mt5, settings.symbol, position, sign, clock),
            )
            if peaks[ticket] >= ARM_PROFIT:
                result = close_demo_position(
                    owned, position_ticket=ticket, reason="candle reversal", mt5=mt5, now=now,
                )
                results.append({
                    "step": "REVERSAL", "profit": round(profit, 2),
                    "best_profit": round(peaks[ticket], 2), **result.to_dict(),
                })
                continue
        if structure and peaks[ticket] >= LOCK_FROM < reward:
            lock = _m1_structure_lock(mt5, settings.symbol, position, sign, clock)
            if lock is not None and locked + LOCK_STEP <= lock < profit:
                protect("STRUCTURE_TRAIL", lock, target)
    return watched, results
