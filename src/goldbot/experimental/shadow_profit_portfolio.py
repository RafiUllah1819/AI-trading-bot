"""Forward-only shadow portfolio with a daily profit giveback limit.

With ``one_r_breakeven`` every new trade gets the user's test rule from 22 Dec 2026: the strategy's
own SL, a TP the same distance away, and SL at entry plus $0.10 once price is 75% of the way there.
Only this table follows it. The strategies' own records and the XM route keep their exits.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

import pandas as pd

from goldbot.domain import SymbolSpec
from goldbot.experimental.ema915_trend import EMA915_TREND_1R_BE5
from goldbot.experimental.ema921_breakout_final import FINAL_RULE
from goldbot.experimental.ema_retest_break import RULES
from goldbot.experimental.forward_exits import (
    TREND,
    VWAP,
    VWAP_PROFIT_LOCK_VARIANT,
    VWAP_SWING_VARIANT,
    settle_shadow_bar,
)
from goldbot.experimental.shadow_setups import (
    PORTFOLIO_BE075_LOCK_USD,
    PORTFOLIO_BE075_TRIGGER_R,
)
from goldbot.experimental.shadow_watch import watched_live

PKT = ZoneInfo("Asia/Karachi")
ARM_CENTS = 30_000
PAUSE_CENTS = 20_000
DAILY_TARGET_CENTS = 2_000
TREND_TIMEOUT_MINUTES = 120
MINUTE = timedelta(minutes=1)
# Exits a strategy made by moving its own SL. The 1:1 rule moves the SL itself, so it skips them.
MOVED_STOP_EXITS = {"BREAKEVEN", "BREAKEVEN_STOP", "PROFIT LOCK", "TRAILING_STOP"}


class PortfolioClose(NamedTuple):
    at: datetime
    pnl: float | None
    status: str


def _portfolio_exit(
    source: sqlite3.Row,
    timeout_started: datetime | None,
    m1: pd.DataFrame | None,
    spec: SymbolSpec | None,
    slippage_points: float,
) -> PortfolioClose | None:
    original = (
        PortfolioClose(
            datetime.fromisoformat(source["closed_at"]), source["pnl"], source["status"],
        )
        if source["closed_at"] is not None else None
    )
    if (
        timeout_started is None or m1 is None or spec is None or len(m1) < 2
        or source["strategy"] != TREND or not source["source_id"].startswith("fixed:")
        or spec.tick_size <= 0
    ):
        return original
    deadline = max(
        timeout_started,
        datetime.fromisoformat(source["opened_at"]) + timedelta(minutes=TREND_TIMEOUT_MINUTES),
    )
    times = pd.DatetimeIndex(pd.to_datetime(m1["time"], utc=True))
    i = int(times.searchsorted(deadline))
    if i < 1 or i >= len(times) or (original is not None and original.at <= times[i]):
        return original
    sign = 1 if source["side"] == "BUY" else -1
    spread = float(m1.iloc[i - 1]["spread"]) * spec.point
    bid = float(m1.iloc[i]["open"])
    if not (isfinite(bid) and bid > 0 and isfinite(spread) and spread >= 0):
        return original
    fill = bid + (spread if sign == -1 else 0) - sign * slippage_points * spec.point
    move = sign * (fill - source["entry"])
    tick_value = spec.tick_value_profit if move >= 0 else spec.tick_value_loss
    tick_value = tick_value or spec.tick_value
    if not isfinite(tick_value) or tick_value <= 0:
        return original
    pnl = round(move / spec.tick_size * tick_value * 0.01, 2)
    return PortfolioClose(times[i].to_pydatetime(), pnl, "TIMED")


def _one_r_exit(
    db: sqlite3.Connection, symbol: str, source: sqlite3.Row, base: PortfolioClose | None,
    m1: pd.DataFrame, spec: SymbolSpec, slippage_points: float, through: datetime,
) -> PortfolioClose | None:
    """Follow an open 1:1 trade over the M1 bars that ended by ``through``.

    ``base`` is how the strategy itself ended the trade. Its time limit, and an SL or TP its ticks
    saw first, still count. The moved SL and the last bar read are saved, so the next call goes on
    from there.
    """
    trade = db.execute("""
        SELECT side,entry,stop,target,initial_stop,checked_at FROM shadow_profit_trades
        WHERE symbol=? AND source_id=?
    """, (symbol, source["source_id"])).fetchone()
    sign = 1 if trade["side"] == "BUY" else -1
    gain = 0.01 * (spec.tick_value_profit or spec.tick_value) / spec.tick_size
    loss = 0.01 * (spec.tick_value_loss or spec.tick_value) / spec.tick_size
    entry, stop = float(trade["entry"]), float(trade["stop"])
    risk = sign * (entry - float(trade["initial_stop"]))
    armed = stop != float(trade["initial_stop"])
    if base is not None and base.status in MOVED_STOP_EXITS:
        base = None
    elif base is not None and base.status == "TP":
        # A shorter shadow TP does not prove the portfolio's own 1R was reached.
        # Keep following the closed bars independently after that source exits.
        target = float(trade["target"])
        if source["target"] is None or sign * (float(source["target"]) - target) < -1e-8:
            base = None
        else:
            base = base._replace(pnl=round(sign * (target - entry) * gain, 2))

    def strategy_ended(by: datetime) -> bool:
        return base is not None and base.at <= by and not (armed and base.status == "SL")

    checked = datetime.fromisoformat(trade["checked_at"])
    times = pd.DatetimeIndex(pd.to_datetime(m1["time"], utc=True))
    if times[0] > checked:
        # Bars are missing since the last look, so what happened in between is unknown.
        return base if strategy_ended(through) else PortfolioClose(checked, None, "DATA_GAP")
    result = None
    for index in range(int(times.searchsorted(checked)), len(times)):
        when = times[index].to_pydatetime()
        if when + MINUTE > through:
            break
        if strategy_ended(when):
            break
        bar = m1.iloc[index]
        opening, high, low, close = (float(bar[key]) for key in ("open", "high", "low", "close"))
        spread = float(bar["spread"]) * spec.point
        if not all(isfinite(v) and v > 0 for v in (opening, high, low, close)) or not (
            isfinite(spread) and spread >= 0
        ):
            raise ValueError("invalid M1 price for the 1:1 portfolio trade")
        outcome = settle_shadow_bar(
            {"side": trade["side"], "entry": entry, "stop": stop, "target": trade["target"],
             "deadline": None, "gain": gain, "loss": loss},
            when, (opening, high, low, close), spread, slippage_points * spec.point,
        )
        checked = when + MINUTE
        if outcome is not None:
            reason, pnl = outcome
            result = PortfolioClose(
                checked, pnl, "BREAKEVEN" if armed and reason == "SL" else reason,
            )
            break
        best = high if sign == 1 else low + spread
        if not armed and sign * (best - entry) >= PORTFOLIO_BE075_TRIGGER_R * risk - 1e-8:
            stop = round(entry + sign * PORTFOLIO_BE075_LOCK_USD / gain, spec.digits)
            armed = True
    db.execute("""
        UPDATE shadow_profit_trades SET stop=?, checked_at=? WHERE symbol=? AND source_id=?
    """, (stop, checked.isoformat(), symbol, source["source_id"]))
    if result is None and strategy_ended(through):
        return base
    return result


def _sources(
    db: sqlite3.Connection, symbol: str, *, practice: bool = False, original_stop: bool = False,
) -> tuple[str, list[str]]:
    """Recorded trades a portfolio may choose from.

    ``practice`` adds the journals kept for practice only. The XM route never asks for them.
    ``original_stop`` gives the SL a trade opened with, even after its strategy has moved it.
    """
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    queries = []
    args: list[str] = []
    if "setup_shadow_outcomes" in tables:
        queries.append("""
            SELECT 'signal:' || event_id AS source_id,
                   json_extract(candidate,'$.strategy_name') AS strategy,
                   json_extract(candidate,'$.direction') AS side,
                   json_extract(outcome,'$.entry_at') AS opened_at,
                   json_extract(candidate,'$.detection_timestamp') AS signal_at,
                   json_extract(outcome,'$.entry_price') AS entry,
                   json_extract(outcome,'$.stop') AS stop,
                   json_extract(outcome,'$.target') AS target,
                   closed_at, json_extract(outcome,'$.pnl') AS pnl,
                   json_extract(outcome,'$.status') AS status,
                   COALESCE(json_extract(outcome,'$.recovered'),0) AS recovered
            FROM setup_shadow_outcomes
            WHERE json_extract(candidate,'$.strategy_name') != 'm5_ema_pullback'
        """)
    if "forward_exits" in tables:
        # Only a saved 0 means the pullback was found live. NULL, or a table from before the
        # mark existed, is unknown and therefore counts as recovered.
        columns = {row[1] for row in db.execute("PRAGMA table_info(forward_exits)")}
        mark = "COALESCE(recovered,1)" if "recovered" in columns else "1"
        stop = (
            "COALESCE(initial_stop,stop)" if original_stop and "initial_stop" in columns else "stop"
        )
        forward_strategies = (TREND, VWAP) + ((EMA915_TREND_1R_BE5,) if practice else ())
        placeholders = ",".join("?" for _ in forward_strategies)
        source = (
            f"""(
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY symbol,strategy,opened
                    ORDER BY CASE variant WHEN '{VWAP_SWING_VARIANT}' THEN 0
                        WHEN '{VWAP_PROFIT_LOCK_VARIANT}' THEN 1 ELSE 2 END
                ) AS preferred
                FROM forward_exits
                WHERE symbol=? AND strategy IN ({placeholders})
                  AND variant IN ('fixed','{VWAP_PROFIT_LOCK_VARIANT}','{VWAP_SWING_VARIANT}')
            )"""
            if practice else "forward_exits"
        )
        preferred = "AND preferred=1" if practice else "AND variant='fixed'"
        queries.append(f"""
            SELECT 'fixed:' || strategy || ':' || opened AS source_id, strategy, side,
                   opened AS opened_at, opened AS signal_at,
                   entry, {stop} AS stop, target, closed AS closed_at, pnl,
                   COALESCE(reason,'OPEN') AS status,
                   {mark} AS recovered
            FROM {source}
            WHERE symbol=? AND strategy IN ({placeholders}) {preferred}
        """)
        args += [symbol, *forward_strategies] * (2 if practice else 1)
    if {"ema_wick_shadow_trade", "ema_wick_state"} <= tables:
        queries.append("""
            SELECT 'ema:' || symbol || ':' || opened_at AS source_id,
                   CASE setup_type WHEN 'Breakout' THEN 'm5_ema_breakout_5'
                        ELSE 'm5_ema_retest_5' END AS strategy,
                   side, opened_at, COALESCE(structure_at,opened_at) AS signal_at,
                   entry, stop, target, closed_at, pnl, status, 0 AS recovered
            FROM ema_wick_shadow_trade WHERE symbol=? AND setup_type IN ('Breakout','EMA Retest')
        """)
        args.append(f"{symbol}/M5/swing/5")
    for rule in RULES if practice else ():
        if rule.trades not in tables:
            continue
        queries.append(f"""
            SELECT '{rule.source}:' || opened AS source_id, '{rule.name}' AS strategy,
                   side, opened AS opened_at, confirmed_at AS signal_at,
                   entry, stop, target, closed AS closed_at, pnl, status, 0 AS recovered
            FROM {rule.trades} WHERE symbol=?
        """)
        args.append(symbol)
    if practice and FINAL_RULE.trades in tables:
        queries.append(f"""
            SELECT '{FINAL_RULE.source}:' || opened AS source_id,
                   '{FINAL_RULE.name}' AS strategy,
                   side, opened AS opened_at, confirmed_at AS signal_at,
                   entry, stop, target, closed AS closed_at, pnl, status, 0 AS recovered
            FROM {FINAL_RULE.trades} WHERE symbol=?
        """)
        args.append(symbol)
    return " UNION ALL ".join(queries), args


def _settled_through(
    db: sqlite3.Connection, symbol: str, active: str | None, allowed: tuple[str, ...],
) -> datetime | None:
    """Earliest time up to which the source journals have recorded every open and close.

    After an outage the setup journal replays one hour of ticks per cycle, so a trade that has
    already ended can still look open. Going past that point would skip the trades after it for
    good. Journals that cannot supply a trade are ignored. None means nothing holds it back.
    """
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def needed(prefix: str, *strategies: str) -> bool:
        return (
            not allowed or any(name in allowed for name in strategies)
            or (active is not None and active.startswith(prefix))
        )

    limits: list[datetime] = []
    if "setup_shadow_outcomes" in tables:
        for event_id, strategy, stamp in db.execute("""
            SELECT event_id, json_extract(candidate,'$.strategy_name'), cursor_at
            FROM setup_shadow_outcomes WHERE closed_at IS NULL
        """):
            if f"signal:{event_id}" == active or (
                strategy != "m5_ema_pullback" and (not allowed or strategy in allowed)
            ):
                limits.append(datetime.fromisoformat(stamp))
    if "forward_exits_cursor" in tables and needed(
        "fixed:", TREND, VWAP, EMA915_TREND_1R_BE5,
    ):
        for (candle,) in db.execute(
            "SELECT candle FROM forward_exits_cursor WHERE symbol=?", (symbol,),
        ):
            limits.append(datetime.fromisoformat(candle))
    if "ema_wick_shadow_cursor" in tables and needed(
        "ema:", "m5_ema_breakout_5", "m5_ema_retest_5",
    ):
        for (last_bar,) in db.execute(
            "SELECT last_bar FROM ema_wick_shadow_cursor WHERE symbol=?", (f"{symbol}/M5/swing",),
        ):
            # Exits are booked when an M5 bar ends, so the next unknown one ends two bars on.
            limits.append(
                datetime.fromisoformat(last_bar) + timedelta(minutes=10, microseconds=-1)
            )
    for rule in RULES:
        if rule.trades not in tables or not needed(f"{rule.source}:", rule.name):
            continue
        # New entries are saved at once, so only an open trade can still have an unseen exit.
        for (cursor,) in db.execute(
            f"SELECT cursor FROM {rule.trades} WHERE symbol=? AND closed IS NULL", (symbol,),
        ):
            limits.append(datetime.fromisoformat(cursor))
    if FINAL_RULE.trades in tables and needed(FINAL_RULE.source + ":", FINAL_RULE.name):
        for (cursor,) in db.execute(
            f"SELECT cursor FROM {FINAL_RULE.trades} WHERE symbol=? AND closed IS NULL",
            (symbol,),
        ):
            limits.append(datetime.fromisoformat(cursor))
    return min(limits, default=None)


def _day(stamp: str) -> str:
    return datetime.fromisoformat(stamp).astimezone(PKT).date().isoformat()


def _strategy_hour_blocked(
    strategy: str, opened_at: str, blocked: dict[str, tuple[int, ...]],
) -> bool:
    """Whether a strategy's PKT entry hour is excluded from portfolio selection."""
    hours = blocked.get(strategy, ())
    return bool(hours) and datetime.fromisoformat(opened_at).astimezone(PKT).hour in hours


def _settle(db: sqlite3.Connection, symbol: str, source_id: str, result: PortfolioClose) -> None:
    closed, pnl = result.at.isoformat(), result.pnl
    db.execute("""
        UPDATE shadow_profit_trades SET closed_at=?, pnl=?, status=?
        WHERE symbol=? AND source_id=?
    """, (closed, pnl, result.status, symbol, source_id))
    if pnl is None:
        return
    day = _day(closed)
    db.execute("""
        INSERT INTO shadow_profit_days(symbol,day,net_cents) VALUES (?,?,?)
        ON CONFLICT(symbol,day) DO UPDATE SET net_cents=net_cents+excluded.net_cents
    """, (symbol, day, round(pnl * 100)))
    db.execute("""
        UPDATE shadow_profit_days SET armed_at=COALESCE(armed_at,?)
        WHERE symbol=? AND day=? AND net_cents>=?
    """, (closed, symbol, day, ARM_CENTS))
    db.execute("""
        UPDATE shadow_profit_days SET paused_at=COALESCE(paused_at,?)
        WHERE symbol=? AND day=? AND armed_at IS NOT NULL AND net_cents<=?
    """, (closed, symbol, day, PAUSE_CENTS))


def advance_shadow_profit_portfolio(
    path: Path, symbol: str, now: datetime, *, m1: pd.DataFrame | None = None,
    spec: SymbolSpec | None = None, slippage_points: float = 5,
    allowed_strategies: tuple[str, ...] = (),
    strategy_blocked_hours: dict[str, tuple[int, ...]] | None = None,
    loss_cooldown_minutes: int = 0, one_r_breakeven: bool = False,
) -> None:
    """Admit recorded fills once, using a one-minute lag to let source journals settle.

    After an outage it waits for the journals it depends on to catch up before moving on.
    Entries found by that catch-up are marked ``recovered`` and stay out of the demo follower.
    A non-empty ``allowed_strategies`` admits only those strategies. A trade that is already
    open is always kept so it can settle normally. ``one_r_breakeven`` gives new trades a 1:1 TP
    and the breakeven step; each trade keeps to the end the rule it opened with.
    """
    strategy_blocked_hours = strategy_blocked_hours or {}
    loss_cooldown = timedelta(minutes=max(0, loss_cooldown_minutes))
    horizon = now.astimezone(UTC).replace(second=0, microsecond=0) - timedelta(minutes=1)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS shadow_profit_state (
                symbol TEXT PRIMARY KEY, started_at TEXT NOT NULL, cursor_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shadow_profit_days (
                symbol TEXT NOT NULL, day TEXT NOT NULL, net_cents INTEGER NOT NULL,
                armed_at TEXT, paused_at TEXT, PRIMARY KEY(symbol,day)
            );
            CREATE TABLE IF NOT EXISTS shadow_profit_timeout (
                symbol TEXT PRIMARY KEY, started_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shadow_profit_trades (
                symbol TEXT NOT NULL, source_id TEXT NOT NULL, strategy TEXT NOT NULL,
                side TEXT NOT NULL, opened_at TEXT NOT NULL, entry REAL NOT NULL,
                stop REAL NOT NULL, target REAL NOT NULL, closed_at TEXT, pnl REAL,
                status TEXT NOT NULL DEFAULT 'OPEN', recovered INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(symbol,source_id)
            );
            CREATE UNIQUE INDEX IF NOT EXISTS shadow_profit_one_open
                ON shadow_profit_trades(symbol) WHERE closed_at IS NULL;
        """)
        db.execute("BEGIN IMMEDIATE")
        if "recovered" not in {
            column[1] for column in db.execute("PRAGMA table_info(shadow_profit_trades)")
        }:
            db.execute(
                "ALTER TABLE shadow_profit_trades ADD COLUMN recovered INTEGER NOT NULL DEFAULT 0",
            )
            # How an already open trade was found is unknown, so keep it shadow-only.
            db.execute("UPDATE shadow_profit_trades SET recovered=1 WHERE closed_at IS NULL")
        # Both stay empty for trades that follow their strategy's own exit.
        for name, kind in (("initial_stop", "REAL"), ("checked_at", "TEXT")):
            if name not in {
                column[1] for column in db.execute("PRAGMA table_info(shadow_profit_trades)")
            }:
                db.execute(f"ALTER TABLE shadow_profit_trades ADD COLUMN {name} {kind}")
        started = now.astimezone(UTC).isoformat()
        db.execute("INSERT OR IGNORE INTO shadow_profit_state VALUES (?,?,?)",
                   (symbol, started, started))
        if m1 is not None and spec is not None:
            db.execute("INSERT OR IGNORE INTO shadow_profit_timeout VALUES (?,?)",
                       (symbol, started))
            m1 = m1.sort_values("time").drop_duplicates("time")
        timeout_row = db.execute(
            "SELECT started_at FROM shadow_profit_timeout WHERE symbol=?", (symbol,),
        ).fetchone()
        timeout_started = datetime.fromisoformat(timeout_row[0]) if timeout_row else None
        cursor = db.execute(
            "SELECT cursor_at FROM shadow_profit_state WHERE symbol=?", (symbol,),
        ).fetchone()[0]
        active_row = db.execute("""
            SELECT source_id,initial_stop FROM shadow_profit_trades
            WHERE symbol=? AND closed_at IS NULL
        """, (symbol,)).fetchone()
        active = active_row[0] if active_row else None
        if one_r_breakeven or (active_row and active_row["initial_stop"] is not None):
            # These exits come from closed M1 bars, so never look past the last one.
            if m1 is None or spec is None or m1.empty:
                return
            last_bar = pd.to_datetime(m1["time"], utc=True).iloc[-1].to_pydatetime()
            horizon = min(horizon, last_bar + MINUTE)
        settled = _settled_through(db, symbol, active, allowed_strategies)
        if settled is not None:
            horizon = min(horizon, settled.astimezone(UTC))
        if horizon <= datetime.fromisoformat(cursor):
            return
        queries, args = _sources(db, symbol, practice=True, original_stop=one_r_breakeven)
        if not queries:
            return
        candidates = db.execute(f"""
            SELECT * FROM ({queries})
            WHERE source_id=? OR (julianday(opened_at)>julianday(?)
              AND julianday(opened_at)<=julianday(?) AND entry IS NOT NULL
              AND stop IS NOT NULL AND target IS NOT NULL)
            ORDER BY julianday(opened_at), julianday(signal_at), strategy, source_id
        """, (*args, active, cursor, horizon.isoformat())).fetchall()
        if allowed_strategies:
            candidates = [
                row for row in candidates
                if row["source_id"] == active or row["strategy"] in allowed_strategies
            ]

        def exit_of(row: sqlite3.Row, managed: bool) -> PortfolioClose | None:
            own = _portfolio_exit(row, timeout_started, m1, spec, slippage_points)
            if not managed or m1 is None or spec is None:
                return own
            return _one_r_exit(db, symbol, row, own, m1, spec, slippage_points, horizon)

        source = next((row for row in candidates if row["source_id"] == active), None)
        pending = (
            exit_of(source, active_row["initial_stop"] is not None) if source is not None else None
        )
        last_closed = db.execute("""
            SELECT closed_at,pnl FROM shadow_profit_trades
            WHERE symbol=? AND closed_at IS NOT NULL
            ORDER BY julianday(closed_at) DESC LIMIT 1
        """, (symbol,)).fetchone()
        cooldown_until = (
            datetime.fromisoformat(last_closed["closed_at"]) + loss_cooldown
            if last_closed is not None and last_closed["pnl"] is not None
            and float(last_closed["pnl"]) < 0 and loss_cooldown_minutes > 0
            else None
        )
        for row in candidates:
            if row["source_id"] == active:
                continue
            opened = datetime.fromisoformat(row["opened_at"])
            if active is not None and pending is not None and pending.at <= opened:
                _settle(db, symbol, active, pending)
                cooldown_until = (
                    pending.at + loss_cooldown
                    if pending.pnl is not None and pending.pnl < 0 and loss_cooldown_minutes > 0
                    else None
                )
                pending = None
                active = None
            if active is not None:
                continue
            if cooldown_until is not None and opened < cooldown_until:
                continue
            if _strategy_hour_blocked(
                row["strategy"], row["opened_at"], strategy_blocked_hours,
            ):
                continue
            if db.execute("""
                SELECT 1 FROM shadow_profit_days WHERE symbol=? AND day=? AND paused_at IS NOT NULL
            """, (symbol, _day(row["opened_at"]))).fetchone():
                continue
            target, initial_stop, checked_at = row["target"], None, None
            risk = (1 if row["side"] == "BUY" else -1) * (row["entry"] - row["stop"])
            managed = one_r_breakeven and spec is not None and risk > 0
            if managed and spec is not None:
                target = round(
                    row["entry"] + (risk if row["side"] == "BUY" else -risk), spec.digits,
                )
                initial_stop = row["stop"]
                # The bar the entry fell in also holds earlier prices, so start with the next one.
                checked_at = pd.Timestamp(opened).ceil("min").isoformat()
            db.execute("""
                INSERT INTO shadow_profit_trades
                    (symbol,source_id,strategy,side,opened_at,entry,stop,target,recovered,
                     initial_stop,checked_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """, (symbol, *(row[key] for key in (
                "source_id", "strategy", "side", "opened_at", "entry", "stop",
            )), target, int(bool(row["recovered"]) or not watched_live(db, symbol, opened, now)),
                initial_stop, checked_at))
            active = row["source_id"]
            pending = exit_of(row, managed)
        if active is not None and pending is not None and pending.at <= horizon:
            _settle(db, symbol, active, pending)
        db.execute("UPDATE shadow_profit_state SET cursor_at=? WHERE symbol=?",
                   (horizon.isoformat(), symbol))


def read_shadow_profit_portfolio(
    db: sqlite3.Connection, symbol: str, now: datetime,
) -> dict[str, Any] | None:
    if not db.execute("""
        SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_profit_state'
    """).fetchone():
        return None
    state = db.execute(
        "SELECT started_at,cursor_at FROM shadow_profit_state WHERE symbol=?", (symbol,),
    ).fetchone()
    if state is None:
        return None
    columns = {column[1] for column in db.execute("PRAGMA table_info(shadow_profit_trades)")}
    initial_stop = "initial_stop" if "initial_stop" in columns else "NULL"
    recovery = "recovered" if "recovered" in columns else "NULL"
    timeout_enabled = db.execute("""
        SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_profit_timeout'
    """).fetchone() is not None and db.execute(
        "SELECT 1 FROM shadow_profit_timeout WHERE symbol=?", (symbol,),
    ).fetchone() is not None
    day = now.astimezone(PKT).date().isoformat()
    start = datetime.fromisoformat(day).replace(tzinfo=PKT).astimezone(UTC)
    daily = db.execute("""
        SELECT net_cents,armed_at,paused_at FROM shadow_profit_days WHERE symbol=? AND day=?
    """, (symbol, day)).fetchone()
    trades = db.execute(f"""
        SELECT source_id AS id,strategy,side,opened_at,entry,stop,target,closed_at,pnl,status,
            {initial_stop} AS initial_stop, {recovery} AS recovered
        FROM shadow_profit_trades WHERE symbol=? AND
            (closed_at IS NULL OR julianday(closed_at) BETWEEN julianday(?) AND julianday(?))
        ORDER BY julianday(opened_at) DESC
    """, (symbol, start.isoformat(), now.astimezone(UTC).isoformat())).fetchall()
    closes = sorted(
        (trade for trade in trades if trade["closed_at"] is not None and trade["pnl"] is not None),
        key=lambda trade: (
            datetime.fromisoformat(trade["closed_at"]), datetime.fromisoformat(trade["opened_at"]),
        ),
    )
    locked_cents = 0
    locked_at = None
    net_cents = daily["net_cents"] if daily else 0
    for trade in closes:
        locked_cents += round(trade["pnl"] * 100)
        if locked_cents >= DAILY_TARGET_CENTS:
            locked_at = trade["closed_at"]
            break
    return {
        **dict(state), "armed_at": daily["armed_at"] if daily else None,
        "paused_at": daily["paused_at"] if daily else None,
        "net_pnl": net_cents / 100,
        "daily_target_comparison": {
            "target": DAILY_TARGET_CENTS / 100,
            "stop_pnl": locked_cents / 100,
            "hit_at": locked_at,
            "after_hit_pnl": (net_cents - locked_cents) / 100 if locked_at else None,
        },
        "arm_profit": ARM_CENTS / 100, "pause_profit": PAUSE_CENTS / 100,
        "trend_timeout_minutes": TREND_TIMEOUT_MINUTES if timeout_enabled else None,
        "trades": [dict(trade) for trade in trades],
    }
