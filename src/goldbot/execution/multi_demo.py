"""Opt-in XM demo route that follows several strategies with more than one open trade.

Entries come from the shadow journals and only count if the running signal monitor found them
live. The broker's own open positions, not the journals, decide how many trades are open and how
much is at risk. Nothing here sends an entry order; ``attempt_demo_execution`` does that.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple

from goldbot.config import Settings
from goldbot.experimental.forward_exits import MINUTE, TREND, VWAP
from goldbot.experimental.shadow_watch import watched_live

MULTI_DEMO_PIPELINE = "MULTI_STRATEGY_DEMO"
# The journals fill at the quote; a market order can land slightly worse. The entry-gap check
# already limits how much worse, so only a clearly damaged reward/risk is refused here.
MULTI_MIN_LIVE_REWARD_RISK = 0.8
# One order per quarter hour and side across all strategies, whatever the shared setting says.
# Strategies often take the same trade, and the four-strategy test assumed this limit.
MULTI_DUPLICATE_WINDOW_SECONDS = 900


class MultiRule(NamedTuple):
    magic: int  # identifies the strategy on every broker position
    max_hold: timedelta | None  # the shadow trade's own time limit


MULTI_DEMO_RULES: dict[str, MultiRule] = {
    "m15_momentum_optional_h1": MultiRule(26011301, timedelta(hours=4)),
    "m30_weighted_momentum_research": MultiRule(26011302, timedelta(hours=4)),
    "m5_opening_range_breakout": MultiRule(26011303, timedelta(hours=3)),
    TREND: MultiRule(26011304, None),
    VWAP: MultiRule(26011305, None),
    "m5_ema_crossover": MultiRule(26011306, timedelta(hours=4)),
}
MULTI_DEMO_MAGICS = frozenset(rule.magic for rule in MULTI_DEMO_RULES.values())


def multi_demo_problem(settings: Settings) -> str | None:
    """Why this route may not run with these settings, or None."""
    names = settings.demo_multi_strategies
    if not names:
        return "no demo strategies are listed"
    if unknown := sorted(set(names) - set(MULTI_DEMO_RULES)):
        return f"unsupported demo strategies: {', '.join(unknown)}"
    if settings.demo_shadow_portfolio_enabled or settings.demo_shadow_pullbacks_enabled:
        return "turn off the other shadow demo routes first"
    if settings.demo_unprotected_test_mode:
        return "broker-attached stop loss and take profit are required"
    if not settings.demo_daily_loss_limit_enabled:
        return "the daily loss limit is required"
    if settings.demo_fixed_profit_target_usd is not None:
        return "a fixed dollar target would replace the strategies' own targets"
    if settings.demo_max_lot > 0.01:
        return "the maximum lot must be 0.01"
    if MULTI_DEMO_MAGICS & {settings.demo_magic_number, settings.hedging_v1_magic_number}:
        return "distinct order identifiers are required"
    return None


def multi_demo_candidates(
    settings: Settings, *, now: datetime, activated: datetime,
) -> list[dict[str, Any]]:
    """Open shadow trades that were entered live within the signal-age limit."""
    path = settings.experimental_signal_db
    if not settings.demo_multi_strategy_enabled or not path.exists():
        return []
    names = [name for name in settings.demo_multi_strategies if name in MULTI_DEMO_RULES]
    found: list[tuple[str, str, str, str, float, float, float, timedelta | None]] = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "setup_shadow_outcomes" in tables:
            for event_id, name, raw in db.execute("""
                SELECT event_id, json_extract(candidate,'$.strategy_name'), outcome
                FROM setup_shadow_outcomes WHERE closed_at IS NULL
            """):
                trade = json.loads(raw)
                # A missing mark means nobody knows how the entry was found, so it is refused.
                if name in names and trade["status"] == "OPEN" and trade.get("recovered") is False:
                    found.append((f"signal:{event_id}", name, trade["direction"],
                                  trade["entry_at"], trade["entry_price"], trade["stop"],
                                  trade["target"], None))
        pullbacks = {TREND, VWAP} & set(names)
        if pullbacks and "forward_exits" in tables and "recovered" in {
            row[1] for row in db.execute("PRAGMA table_info(forward_exits)")
        }:
            for name, opened, side, entry, stop, target in db.execute("""
                SELECT strategy, opened, side, entry, stop, target FROM forward_exits
                WHERE symbol=? AND variant='fixed' AND closed IS NULL AND recovered=0
                ORDER BY opened, strategy
            """, (settings.symbol,)):
                if name in pullbacks:
                    found.append((f"fixed:{name}:{opened}", name, side, opened, entry, stop,
                                  target, MINUTE))
        age = timedelta(seconds=settings.demo_max_signal_age_seconds)
        candidates = []
        for source_id, name, side, stamp, entry, stop, target, candle in found:
            if None in (stamp, entry, stop, target) or side not in ("BUY", "SELL"):
                continue
            opened_at = datetime.fromisoformat(stamp)
            if not max(activated, now - age) <= opened_at <= now or not watched_live(
                db, settings.symbol, opened_at, now, candle=candle,
            ):
                continue
            sign = 1 if side == "BUY" else -1
            risk, reward = sign * (entry - stop), sign * (target - entry)
            if risk <= 0 or reward <= 0:
                continue
            candidates.append({
                "event_id": source_id, "strategy_name": name,
                "pipeline": MULTI_DEMO_PIPELINE, "direction": side,
                "detection_timestamp": opened_at.isoformat(),
                "expiry": (opened_at + age).isoformat(),
                "entry": entry, "stop_loss": stop, "take_profit": target,
                "reward_risk": reward / risk, "qualification_status": "QUALIFIED",
                "execution_eligible": True,
            })
    return candidates


def open_stop_risk(positions: Any, *, tick_size: float, tick_value: float) -> float | None:
    """Money lost if every open position hits its stop; None if one has no stop."""
    total = 0.0
    for position in positions:
        stop, opened = float(position.sl), float(position.price_open)
        if stop <= 0:
            return None
        distance = opened - stop if int(position.type) == 0 else stop - opened
        total += max(0.0, distance) / tick_size * tick_value * float(position.volume)
    return total


def close_expired_multi_positions(
    settings: Settings, *, mt5: Any, now: datetime,
) -> list[dict[str, Any]]:
    """Close this route's positions at the time limit their shadow trades use."""
    from goldbot.execution.demo import close_demo_position

    offset = timedelta(seconds=settings.mt5_tick_timestamp_offset_seconds)
    limits = {rule.magic: (name, rule.max_hold) for name, rule in MULTI_DEMO_RULES.items()}
    results = []
    for position in mt5.positions_get(symbol=settings.symbol) or ():
        magic = int(position.magic)
        name, max_hold = limits.get(magic, (None, None))
        opened = datetime.fromtimestamp(int(position.time_msc) / 1000, UTC) - offset
        if name is None or max_hold is None or now - opened < max_hold:
            continue
        result = close_demo_position(
            settings.model_copy(update={"demo_magic_number": magic}),
            position_ticket=int(position.ticket), reason="time limit", mt5=mt5, now=now,
        )
        results.append({"strategy": name, **result.to_dict()})
    return results
