"""Mirror the selected shadow position through the protected XM demo executor."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from contextlib import closing, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from goldbot.config import Settings
from goldbot.experimental.ema_retest_break import RULES
from goldbot.experimental.forward_exits import TREND, VWAP
from goldbot.experimental.shadow_profit_portfolio import (
    ARM_CENTS,
    PAUSE_CENTS,
    PKT,
    TREND_TIMEOUT_MINUTES,
    _sources,
    _strategy_hour_blocked,
)
from goldbot.experimental.shadow_watch import watched_live

PORTFOLIO_DEMO_PIPELINE = "PORTFOLIO_DEMO"
PORTFOLIO_DEMO_MAGIC = 26011297
# The name of this route's on/off switch on the dashboard.
PORTFOLIO_DEMO_SWITCH = "shadow_portfolio"
# The portfolio's strategies choose their own targets, some smaller than their stops. The demo
# copies them, and refuses an entry only when the fill would spoil most of that trade's plan.
PORTFOLIO_KEPT_REWARD_RISK = 0.8
# How often to look for a new entry between the full checks, and to retry one that was refused.
PEEK_SECONDS = 5
RETRY_SECONDS = 15
# Entries this close together are one choice, decided by the order of the allowed strategies.
TOGETHER = timedelta(minutes=1)
# Keep the strategy's original 1.5R target, but protect a sufficiently developed move.
PORTFOLIO_BREAKEVEN_TRIGGER_R = 0.75
PORTFOLIO_BREAKEVEN_LOCK_USD = 0.10


def _ended(db: sqlite3.Connection, symbol: str, trade: sqlite3.Row, now: datetime) -> str | None:
    """When a journaled trade ended under the portfolio's own exits; None while it is open."""
    closed: str | None = trade["closed_at"]
    if trade["strategy"] != TREND or not trade["source_id"].startswith("fixed:"):
        return closed
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='shadow_profit_timeout'").fetchone():
        return closed
    row = db.execute(
        "SELECT started_at FROM shadow_profit_timeout WHERE symbol=?", (symbol,),
    ).fetchone()
    if row is None:
        return closed
    limit = max(
        datetime.fromisoformat(row[0]),
        datetime.fromisoformat(trade["opened_at"]) + timedelta(minutes=TREND_TIMEOUT_MINUTES),
    )
    if now < limit or (closed is not None and datetime.fromisoformat(closed) <= limit):
        return closed
    return limit.isoformat()


def _tried(path: Path, since: datetime) -> set[str]:
    """Trades the demo has already sent an order for, so a later entry cannot replace them."""
    if not path.exists():
        return set()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='submissions'").fetchone():
            return set()
        return {row[0] for row in db.execute(
            "SELECT candidate_id FROM submissions WHERE julianday(created_at)>=julianday(?)",
            (since.isoformat(),),
        )}


def _current_trade(db: sqlite3.Connection, symbol: str, allowed: tuple[str, ...],
                   now: datetime, started: datetime, tried: set[str],
                   blocked_hours: tuple[int, ...] = (),
                   strategy_blocked_hours: dict[str, tuple[int, ...]] | None = None,
                   loss_cooldown_minutes: int = 0) -> sqlite3.Row | None:
    """The trade the demo portfolio holds now, worked out from the shadow journals.

    One trade at a time from ``allowed``, whose order is the priority. Entries that open within a
    minute of each other count as one choice: the highest priority wins and the rest are skipped,
    so a BUY and a SELL from the same moment are never both offered. The signal monitor's own
    portfolio table is not used, because it lags and may still run with another list. Entries in
    ``blocked_hours`` (Pakistan time) are passed over. Nothing is written.
    """
    queries, args = _sources(db, symbol)
    if not queries:
        return db.execute(  # type: ignore[no-any-return]
            "SELECT * FROM shadow_profit_trades WHERE symbol=? AND closed_at IS NULL", (symbol,),
        ).fetchone()
    rows = [row for row in db.execute(f"""
        SELECT * FROM ({queries})
        WHERE julianday(opened_at)>=julianday(?) AND julianday(opened_at)<=julianday(?)
          AND entry IS NOT NULL AND stop IS NOT NULL AND target IS NOT NULL
        ORDER BY julianday(opened_at), julianday(signal_at), strategy, source_id
    """, (*args, started.isoformat(), now.isoformat()))
        if not allowed or row["strategy"] in allowed]
    for row in rows:
        if row["source_id"] in tried:
            ended = _ended(db, symbol, row, now)
            if ended is None:
                return row  # type: ignore[no-any-return]
            started = max(started, datetime.fromisoformat(ended))
    if blocked_hours:
        rows = [row for row in rows if datetime.fromisoformat(
            row["opened_at"]).astimezone(PKT).hour not in blocked_hours]
    strategy_blocked_hours = strategy_blocked_hours or {}
    rows = [row for row in rows if not _strategy_hour_blocked(
        row["strategy"], row["opened_at"], strategy_blocked_hours,
    )]
    loss_cooldown = timedelta(minutes=max(0, loss_cooldown_minutes))
    while rows := [row for row in rows if datetime.fromisoformat(row["opened_at"]) >= started]:
        first = datetime.fromisoformat(rows[0]["opened_at"])
        chosen = min(
            (row for row in rows if datetime.fromisoformat(row["opened_at"]) < first + TOGETHER),
            key=lambda row: allowed.index(row["strategy"]) if allowed else 0,
        )
        ended = _ended(db, symbol, chosen, now)
        if ended is None:
            return chosen  # type: ignore[no-any-return]
        # Entries from before this trade ended, or from the same choice, stay skipped.
        ended_at = datetime.fromisoformat(ended)
        if chosen["pnl"] is not None and float(chosen["pnl"]) < 0:
            ended_at += loss_cooldown
        started = max(ended_at, first + TOGETHER)
    return None


def portfolio_demo_candidates(
    settings: Settings, *, now: datetime, activated: datetime,
) -> list[dict[str, Any]]:
    path = settings.experimental_signal_db
    if not settings.demo_shadow_portfolio_enabled or not path.exists():
        return []
    if now.astimezone(PKT).hour in settings.demo_portfolio_blocked_hours:
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='shadow_profit_trades'",
        ).fetchone():
            return []
        db.row_factory = sqlite3.Row
        if db.execute(
            "SELECT 1 FROM shadow_profit_days WHERE symbol=? AND day=? AND paused_at IS NOT NULL",
            (settings.symbol, now.astimezone(PKT).date().isoformat()),
        ).fetchone():
            return []
        # A table from before recovered entries were marked cannot be trusted.
        if "recovered" not in {column[1] for column in db.execute(
            "PRAGMA table_info(shadow_profit_trades)"
        )}:
            return []
        row = _current_trade(db, settings.symbol, settings.demo_portfolio_strategies, now,
                             activated, _tried(settings.demo_execution_db, activated),
                             settings.demo_portfolio_blocked_hours,
                             settings.demo_portfolio_strategy_blocked_hours,
                             settings.demo_portfolio_loss_cooldown_minutes)
        # Found by replaying an outage, or written before that was recorded: shadow only.
        if row is None or "recovered" not in row.keys() or row["recovered"]:  # noqa: SIM118
            return []
        if "signal_at" in row.keys() and not watched_live(  # noqa: SIM118
            db, settings.symbol, datetime.fromisoformat(row["opened_at"]), now,
        ):
            return []
        if db.execute(
            "SELECT 1 FROM shadow_profit_trades WHERE symbol=? AND source_id=? AND recovered!=0",
            (settings.symbol, row["source_id"]),
        ).fetchone():
            return []
    allowed = settings.demo_portfolio_strategies
    if row["strategy"] in {rule.name for rule in RULES} or (
        allowed and row["strategy"] not in allowed
    ):
        return []  # the retest rules are for practice only, whatever the list says
    opened = datetime.fromisoformat(row["opened_at"])
    age = timedelta(seconds=settings.demo_max_signal_age_seconds)
    if not max(activated, now - age) <= opened <= now or row["side"] not in ("BUY", "SELL"):
        return []
    entry, stop, target = row["entry"], row["stop"], row["target"]
    sign = 1 if row["side"] == "BUY" else -1
    risk, reward = sign * (entry - stop), sign * (target - entry)
    if risk <= 0 or reward <= 0:
        return []
    return [{
        "event_id": row["source_id"], "strategy_name": row["strategy"],
        "pipeline": PORTFOLIO_DEMO_PIPELINE, "direction": row["side"],
        "detection_timestamp": opened.isoformat(), "expiry": (opened + age).isoformat(),
        "entry": entry, "stop_loss": stop, "take_profit": target,
        "reward_risk": reward / risk, "qualification_status": "QUALIFIED",
        "execution_eligible": True,
    }]


def wait_for_portfolio_entry(
    settings: Settings, seconds: float, *, activated: datetime, seen: set[str],
    watch: Callable[[], object] | None = None,
) -> None:
    """Wait until the next full check, or only until an entry appears that was not tried yet.

    ``watch`` looks after an open trade between the full checks. Its errors are left to them.
    """
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        time.sleep(min(PEEK_SECONDS, left))
        if watch is not None:
            with suppress(Exception):
                watch()
        # A busy or unreadable journal is reported by the next full check.
        with suppress(sqlite3.Error, ValueError):
            found = portfolio_demo_candidates(settings, now=datetime.now(UTC), activated=activated)
            if any(item["event_id"] not in seen for item in found):
                return


def _time_limit(db: sqlite3.Connection, row: sqlite3.Row) -> datetime | None:
    """The strategy's own time limit for a journaled trade, or None if it has none."""
    if row["strategy"] == TREND:
        return datetime.fromisoformat(row["opened_at"]) + timedelta(minutes=TREND_TIMEOUT_MINUTES)
    kind, _, event_id = row["source_id"].partition(":")
    if kind != "signal":
        return None
    saved = db.execute(
        "SELECT expiry FROM setup_shadow_outcomes WHERE event_id=?", (event_id,),
    ).fetchone()
    return datetime.fromisoformat(saved[0]) if saved else None


def _past_entry(position: Any, mt5: Any) -> bool:
    sign = 1 if int(position.type) == int(mt5.ORDER_TYPE_BUY) else -1
    return float(position.sl) > 0 and sign * (float(position.sl) - float(position.price_open)) > 0


def close_finished_portfolio_positions(
    settings: Settings, *, mt5: Any, now: datetime,
) -> list[dict[str, Any]]:
    """Close demo copies whose shadow trade has ended, such as at its time limit."""
    from goldbot.execution.demo import close_demo_position

    copies = [
        position for position in mt5.positions_get(symbol=settings.symbol) or ()
        if int(position.magic) == PORTFOLIO_DEMO_MAGIC
    ]
    if not copies or not settings.demo_execution_db.exists():
        return []
    with closing(sqlite3.connect(
        settings.demo_execution_db.resolve().as_uri() + "?mode=ro", uri=True,
    )) as db:
        sources = dict(db.execute("""
            SELECT ticket, candidate_id FROM submissions WHERE status='FILLED'
              AND ticket IS NOT NULL ORDER BY created_at
        """))
    results = []
    with closing(sqlite3.connect(
        settings.experimental_signal_db.resolve().as_uri() + "?mode=ro", uri=True,
    )) as db:
        db.row_factory = sqlite3.Row
        queries, args = _sources(db, settings.symbol)
        if not queries:
            return []
        for position in copies:
            row = db.execute(
                f"SELECT * FROM ({queries}) WHERE source_id=?",
                (*args, sources.get(int(position.ticket))),
            ).fetchone()
            if row is None:
                continue
            if settings.demo_portfolio_structure_exits_enabled:
                # These copies have their own SL and TP, so only the time limit ends them here.
                limit = _time_limit(db, row)
                if limit is None or now < limit:
                    continue
            elif _ended(db, settings.symbol, row, now) is None:
                continue
            elif (
                settings.demo_vwap_reversal_exit_enabled and row["strategy"] == VWAP
                and row["status"] == "TP" and _past_entry(position, mt5)
            ):
                continue  # moved on to its second target; the broker holds the locked profit
            result = close_demo_position(
                settings.model_copy(update={"demo_magic_number": PORTFOLIO_DEMO_MAGIC}),
                position_ticket=int(position.ticket), reason="portfolio exit", mt5=mt5, now=now,
            )
            results.append({
                "strategy": row["strategy"],
                "portfolio_exit": row["status"] if row["closed_at"] else "TIMED",
                **result.to_dict(),
            })
    return results


def protect_profitable_portfolio_positions(
    settings: Settings, *, mt5: Any, now: datetime,
) -> list[dict[str, Any]]:
    """Move the broker SL past entry after a portfolio copy reaches 0.75R, if switched on.

    R is measured from the broker-confirmed fill to the position's original broker SL. Positions
    already protected at or beyond entry are left unchanged. The existing protection helper keeps
    the TP, verifies the demo account and quote freshness, and fails closed on invalid geometry.
    """
    if not settings.demo_portfolio_breakeven_enabled:
        return []
    from goldbot.execution.demo import protect_demo_position_at_breakeven

    results: list[dict[str, Any]] = []
    tick = mt5.symbol_info_tick(settings.symbol)
    if tick is None:
        return results
    for position in mt5.positions_get(symbol=settings.symbol) or ():
        if int(getattr(position, "magic", -1)) != PORTFOLIO_DEMO_MAGIC:
            continue
        entry = float(getattr(position, "price_open", 0.0) or 0.0)
        stop = float(getattr(position, "sl", 0.0) or 0.0)
        is_buy = int(position.type) == int(mt5.ORDER_TYPE_BUY)
        already_protected = stop >= entry if is_buy else 0 < stop <= entry
        risk = entry - stop if is_buy else stop - entry
        favorable = float(tick.bid) - entry if is_buy else entry - float(tick.ask)
        if entry <= 0 or stop <= 0 or risk <= 0 or already_protected:
            continue
        if favorable + 1e-9 < PORTFOLIO_BREAKEVEN_TRIGGER_R * risk:
            continue
        result = protect_demo_position_at_breakeven(
            settings.model_copy(update={"demo_magic_number": PORTFOLIO_DEMO_MAGIC}),
            position_ticket=int(position.ticket),
            locked_profit_usd=PORTFOLIO_BREAKEVEN_LOCK_USD,
            mt5=mt5,
            now=now,
        )
        results.append({
            "trigger_r": PORTFOLIO_BREAKEVEN_TRIGGER_R,
            "original_risk_price": risk,
            "favorable_move_price": favorable,
            **result.to_dict(),
        })
    return results


def demo_portfolio_profit_pause(mt5: Any, settings: Settings, now: datetime) -> bool:
    """Replay today's broker-confirmed closes, including positions carried overnight."""
    start = now.astimezone(PKT).replace(hour=0, minute=0, second=0, microsecond=0)
    offset = timedelta(seconds=settings.mt5_tick_timestamp_offset_seconds)
    daily = mt5.history_deals_get(start.astimezone(UTC) + offset, now.astimezone(UTC) + offset)
    if daily is None:
        raise ValueError("XM deal history unavailable for portfolio profit protection")
    closed_positions = {
        deal.position_id for deal in daily
        if deal.symbol == settings.symbol and deal.type in (0, 1)
        and deal.entry in (1, 3) and deal.position_id
    }
    closes: list[tuple[datetime, int, int]] = []
    for position_id in closed_positions:
        history = mt5.history_deals_get(position=position_id)
        if not history:
            raise ValueError("XM position history unavailable for portfolio profit protection")
        fills = sorted((deal for deal in history if deal.type in (0, 1)),
                       key=lambda deal: (deal.time_msc, deal.ticket))
        if not fills or fills[0].entry != 0:
            raise ValueError("XM position is missing its opening deal")
        if fills[0].magic != PORTFOLIO_DEMO_MAGIC:
            continue
        opened = sum(deal.volume for deal in fills if deal.entry == 0)
        exits = [deal for deal in fills if deal.entry in (1, 3)]
        if not exits or sum(deal.volume for deal in exits) < opened - 1e-8:
            continue
        final = exits[-1]
        closed_at = datetime.fromtimestamp(final.time_msc / 1000, UTC) - offset
        if start <= closed_at <= now:
            pnl = sum(deal.profit + deal.commission + deal.swap + deal.fee for deal in fills)
            closes.append((closed_at, final.ticket, round(pnl * 100)))
    net = 0
    armed = False
    for _, _, pnl_cents in sorted(closes):
        net += pnl_cents
        armed = armed or net >= ARM_CENTS
        if armed and net <= PAUSE_CENTS:
            return True
    return False
