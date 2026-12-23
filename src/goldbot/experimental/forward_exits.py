"""Paired, read-only forward exit comparisons using XM candles."""

from __future__ import annotations

import sqlite3
from bisect import bisect_right
from contextlib import closing
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, TypedDict
from zoneinfo import ZoneInfo

import pandas as pd

from goldbot.config import Settings
from goldbot.domain import SymbolSpec
from goldbot.experimental.dual_rsi import dual_rsi_signal
from goldbot.experimental.ema915_base import (
    EMA915_ALL,
    EMA915_MODES,
    EMA915_TARGET_USD,
    ema915_base_signals,
)
from goldbot.experimental.ema915_trend import (
    EMA915_TREND_1R_BE5,
    EMA915_TREND_BE_TRIGGER_USD,
    ema915_trend_signals,
)
from goldbot.experimental.shadow_setups import (
    PORTFOLIO_BE075_LOCK_USD,
    PORTFOLIO_BE075_TRIGGER_R,
)
from goldbot.experimental.shadow_watch import watched_live
from goldbot.features.indicators import rsi
from goldbot.scalper.micro import price_distance_for_cash
from goldbot.scalper.micro_shadow import m1_trend_pullback, m5_ema_vwap_m1_pullback

MINUTE = timedelta(minutes=1)
PKT = ZoneInfo("Asia/Karachi")
DUAL = "dual_rsi_m5"
TREND = "m1_trend_pullback"
VWAP = "m5_ema9_21_vwap_m1_pullback"
VWAP_PROFIT_LOCK_VARIANT = "fixed_be5_lock5"
VWAP_BE_TRIGGER_USD = 5.0
VWAP_LOCK_TRIGGER_USD = 8.0
VWAP_LOCK_USD = 5.0
# Practice portfolio only. XM copies the "fixed" records, which this never changes.
VWAP_SWING_VARIANT = "fixed_swing20_1r"
VWAP_SWING_CANDLES = 20
VWAP_SWING_BUFFER = 0.50
VWAP_SWING_MIN_STOP, VWAP_SWING_MAX_STOP = 4.0, 20.0
PLANS = {
    VWAP: ("EMA 9/21 + VWAP M1 Pullback", 15, "Original TP/SL or 10 minutes"),
    TREND: ("M1 Trend Pullback", 15, "Original TP/SL or 10 minutes"),
    DUAL: ("Dual RSI 50–10 M5", 10, "Original 2-hour exit"),
}


class MicroInputs(TypedDict):
    now: datetime
    bid: float
    ask: float
    timestamp_offset_seconds: int
    stop_floor: float
    target_distance: float


def _stamp(value: object) -> datetime:
    return datetime.fromisoformat(str(value)).astimezone(UTC)


def settle_shadow_bar(
    leg: sqlite3.Row | dict[str, Any], when: datetime, bid: tuple[float, float, float, float],
    spread: float, slip: float, duration: timedelta = MINUTE, *,
    opening_spread: float | None = None,
) -> tuple[str, float] | None:
    sign = 1 if leg["side"] == "BUY" else -1
    mark = 0 if sign == 1 else spread
    op, high, low, close = (price + mark for price in bid)
    if sign == -1 and opening_spread is not None:
        op = bid[0] + opening_spread
    stop, target = leg["stop"], leg["target"]
    if stop is not None and sign * (op - stop) <= 1e-8:
        reason, fill = "SL", op - sign * slip
    elif target is not None and sign * (op - target) >= -1e-8:
        reason, fill = "TP", target
    elif stop is not None and sign * ((low if sign == 1 else high) - stop) <= 1e-8:
        reason, fill = "SL", stop - sign * slip
    elif target is not None and sign * ((high if sign == 1 else low) - target) >= -1e-8:
        reason, fill = "TP", target
    elif leg["deadline"] is not None and when + duration >= _stamp(leg["deadline"]):
        reason, fill = "TIMED", close - sign * slip
    else:
        return None
    move = sign * (fill - float(leg["entry"]))
    return reason, round(move * leg["gain" if move >= 0 else "loss"], 2)


def vwap_swing_distance(closed_m5: pd.DataFrame, side: str, entry: float) -> float:
    """Stop distance to just past the last 20 closed M5 candles, kept within $4-20."""
    recent = closed_m5.iloc[-VWAP_SWING_CANDLES:]
    distance = (
        entry - float(recent["low"].min()) if side == "BUY"
        else float(recent["high"].max()) - entry
    ) + VWAP_SWING_BUFFER
    return min(VWAP_SWING_MAX_STOP, max(VWAP_SWING_MIN_STOP, distance))


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)


def advance_forward_exits(
    settings: Settings, m1: pd.DataFrame, m5: pd.DataFrame, spec: SymbolSpec, now: datetime,
) -> None:
    """Evaluate newly closed M1 bars and keep both exits on a common entry."""
    m1 = m1.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    m5 = m5.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    times = [_stamp(value) for value in m1["time"]]
    m5_times = [_stamp(value) + 5 * MINUTE for value in m5["time"]]
    utc_now = now.astimezone(UTC)
    end = bisect_right(times, utc_now - MINUTE)
    if end < 101 or len(m5_times) < 80:
        return
    point, tick_size = spec.point, spec.tick_size
    gain = spec.tick_value_profit or spec.tick_value
    loss = spec.tick_value_loss or spec.tick_value
    stop_floor = price_distance_for_cash(
        settings.micro_scalper_emergency_stop_usd, volume=0.01,
        tick_size=tick_size, tick_value=loss,
    )
    micro_target = price_distance_for_cash(
        settings.micro_scalper_target_usd, volume=0.01, tick_size=tick_size, tick_value=gain,
    )
    gain, loss = 0.01 * gain / tick_size, 0.01 * loss / tick_size
    slip = settings.phase1_slippage_points * point
    raw1 = m1.assign(time=pd.to_datetime(m1["time"], utc=True).dt.as_unit("s").astype("int64"))
    raw5 = m5.assign(time=pd.to_datetime(m5["time"], utc=True).dt.as_unit("s").astype("int64"))
    fast, slow = rsi(m5["close"], 10), rsi(m5["close"], 50)
    path = settings.experimental_signal_db
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS forward_exits_cursor (
                symbol TEXT PRIMARY KEY, started TEXT NOT NULL, candle TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS forward_exits (
                symbol TEXT NOT NULL, strategy TEXT NOT NULL, opened TEXT NOT NULL,
                variant TEXT NOT NULL, side TEXT NOT NULL, entry REAL NOT NULL,
                stop REAL, target REAL, deadline TEXT, gain REAL NOT NULL, loss REAL NOT NULL,
                closed TEXT, reason TEXT, pnl REAL, recovered INTEGER,
                initial_stop REAL, breakeven_trigger_r REAL,
                breakeven_armed INTEGER NOT NULL DEFAULT 0,
                profit_lock_stage INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (symbol,strategy,opened,variant));
            CREATE INDEX IF NOT EXISTS forward_exits_pending
                ON forward_exits(symbol,strategy) WHERE closed IS NULL;
            CREATE TABLE IF NOT EXISTS ema915_shadow_start (
                symbol TEXT PRIMARY KEY, started TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS ema915_trend_shadow_start (
                symbol TEXT PRIMARY KEY, started TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS portfolio_be075_shadow_start (
                symbol TEXT PRIMARY KEY, started_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS vwap_profit_lock_shadow_start (
                symbol TEXT PRIMARY KEY, started_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS vwap_swing_exit_shadow_start (
                symbol TEXT PRIMARY KEY, started_at TEXT NOT NULL);
        """)
        db.execute("BEGIN IMMEDIATE")
        columns = {column[1] for column in db.execute("PRAGMA table_info(forward_exits)")}
        if "recovered" not in columns:
            # Left empty for existing rows: how they were found is unknown.
            db.execute("ALTER TABLE forward_exits ADD COLUMN recovered INTEGER")
        if "initial_stop" not in columns:
            db.execute("ALTER TABLE forward_exits ADD COLUMN initial_stop REAL")
        if "breakeven_trigger_r" not in columns:
            db.execute("ALTER TABLE forward_exits ADD COLUMN breakeven_trigger_r REAL")
        if "breakeven_armed" not in columns:
            db.execute(
                "ALTER TABLE forward_exits ADD COLUMN breakeven_armed INTEGER NOT NULL DEFAULT 0"
            )
        if "profit_lock_stage" not in columns:
            db.execute(
                "ALTER TABLE forward_exits ADD COLUMN profit_lock_stage INTEGER NOT NULL DEFAULT 0"
            )
        if settings.portfolio_breakeven_shadow_enabled:
            db.execute(
                "INSERT OR IGNORE INTO portfolio_be075_shadow_start VALUES (?,?)",
                (settings.symbol, utc_now.isoformat()),
            )
        be_started_row = db.execute(
            "SELECT started_at FROM portfolio_be075_shadow_start WHERE symbol=?",
            (settings.symbol,),
        ).fetchone()
        be_started = _stamp(be_started_row[0]) if be_started_row else None
        if settings.vwap_profit_lock_shadow_enabled:
            db.execute(
                "INSERT OR IGNORE INTO vwap_profit_lock_shadow_start VALUES (?,?)",
                (settings.symbol, utc_now.isoformat()),
            )
        lock_started_row = db.execute(
            "SELECT started_at FROM vwap_profit_lock_shadow_start WHERE symbol=?",
            (settings.symbol,),
        ).fetchone()
        lock_started = _stamp(lock_started_row[0]) if lock_started_row else None
        if settings.vwap_swing_exit_shadow_enabled:
            db.execute(
                "INSERT OR IGNORE INTO vwap_swing_exit_shadow_start VALUES (?,?)",
                (settings.symbol, utc_now.isoformat()),
            )
        swing_started_row = db.execute(
            "SELECT started_at FROM vwap_swing_exit_shadow_start WHERE symbol=?",
            (settings.symbol,),
        ).fetchone()
        swing_started = _stamp(swing_started_row[0]) if swing_started_row else None
        db.execute("INSERT OR IGNORE INTO ema915_shadow_start VALUES (?,?)",
                   (settings.symbol, utc_now.isoformat()))
        trend_enabled = EMA915_TREND_1R_BE5 in settings.shadow_portfolio_extra_strategies
        if trend_enabled:
            db.execute(
                "INSERT OR IGNORE INTO ema915_trend_shadow_start VALUES (?,?)",
                (settings.symbol, utc_now.isoformat()),
            )
        cursor = db.execute(
            "SELECT started,candle FROM forward_exits_cursor WHERE symbol=?", (settings.symbol,),
        ).fetchone()
        latest = times[end - 1]
        if cursor is None:
            db.execute("INSERT INTO forward_exits_cursor VALUES (?,?,?)",
                       (settings.symbol, utc_now.isoformat(), latest.isoformat()))
            return
        last = _stamp(cursor["candle"])
        if last >= latest:
            return
        first = bisect_right(times, last)
        if first < 100 or times[first - 1] != last:
            raise ValueError("M1 history is too short to resume the forward exit comparison")
        started = _stamp(cursor["started"])
        ema_started = _stamp(db.execute(
            "SELECT started FROM ema915_shadow_start WHERE symbol=?", (settings.symbol,),
        ).fetchone()[0])
        ema_signals = ema915_base_signals(
            m5.iloc[:bisect_right(m5_times, utc_now)], tick_size, spec.digits,
        )
        trend_started_row = db.execute(
            "SELECT started FROM ema915_trend_shadow_start WHERE symbol=?",
            (settings.symbol,),
        ).fetchone()
        trend_started = _stamp(trend_started_row[0]) if trend_started_row else None
        trend_signals = (
            ema915_trend_signals(
                m5.iloc[:bisect_right(m5_times, utc_now)], tick_size, spec.digits,
            )
            if trend_enabled else {}
        )
        for index in range(first, end):
            when = times[index]
            bar = m1.iloc[index]
            opening, high, low, close, spread_points = (
                float(bar[key]) for key in ("open", "high", "low", "close", "spread")
            )
            if not all(isfinite(v) and v > 0 for v in (opening, high, low, close)):
                raise ValueError("invalid M1 price in forward exit comparison")
            if not isfinite(spread_points) or spread_points < 0:
                raise ValueError("invalid M1 spread in forward exit comparison")
            spread = spread_points * point
            pending = db.execute(
                "SELECT * FROM forward_exits WHERE symbol=? AND closed IS NULL", (settings.symbol,),
            ).fetchall()
            # A wider swing stop can outlive the original exit. It must not delay the next entry,
            # because XM follows those original records.
            busy = {row["strategy"] for row in pending if row["variant"] != VWAP_SWING_VARIANT}
            if (
                when >= started and times[index - 1] + MINUTE == when
                and spread_points <= settings.max_spread_points
            ):
                m5_end = bisect_right(m5_times, when)
                inputs: MicroInputs = {
                    "now": when, "bid": opening, "ask": opening + spread,
                    "timestamp_offset_seconds": 0,
                    "stop_floor": stop_floor, "target_distance": micro_target,
                }
                signals: list[tuple[str, str, float, float | None, float | None, int]] = []
                if TREND not in busy:
                    result = m1_trend_pullback(raw1.iloc[index - 99:index], **inputs)
                    if result["status"] == "QUALIFIED":
                        signals.append((TREND, result["direction"], result["entry"],
                                        result["stop"], result["target"], 10))
                if VWAP not in busy and m5_end >= 80:
                    result = m5_ema_vwap_m1_pullback(
                        raw1.iloc[index - 99:index], raw5.iloc[max(0, m5_end - 288):m5_end], **inputs,
                    )
                    if result["status"] == "QUALIFIED":
                        signals.append((VWAP, result["direction"], result["entry"],
                                        result["stop"], result["target"], 10))
                if (
                    DUAL not in busy and settings.dual_rsi_research_enabled
                    and m5_end > 50 and m5_times[m5_end - 1] == when
                ):
                    dual_side = dual_rsi_signal(
                        float(slow.iloc[m5_end - 1]), float(fast.iloc[m5_end - 2]),
                        float(fast.iloc[m5_end - 1]),
                    )
                    if dual_side:
                        entry = opening + spread + slip if dual_side == "BUY" else opening - slip
                        signals.append((DUAL, dual_side, entry, None, None, 120))
                recovered = int(
                    not watched_live(db, settings.symbol, when, utc_now, candle=MINUTE)
                )
                for strategy, side, entry, sl, tp, minutes in signals:
                    sign = 1 if side == "BUY" else -1
                    cash = PLANS[strategy][1]
                    fixed_stop = round(entry - sign * cash / loss, spec.digits)
                    fixed_target = round(entry + sign * cash / gain, spec.digits)
                    variants = [
                        ("baseline", sl, tp, (when + minutes * MINUTE).isoformat()),
                        ("fixed", fixed_stop, fixed_target, None),
                    ]
                    if (
                        settings.portfolio_breakeven_shadow_enabled
                        and strategy in (TREND, VWAP) and be_started is not None
                        and when >= be_started
                    ):
                        variants.append(("fixed_be075", fixed_stop, fixed_target, None))
                    if (
                        settings.vwap_profit_lock_shadow_enabled and strategy == VWAP
                        and lock_started is not None and when >= lock_started
                    ):
                        variants.append(
                            (VWAP_PROFIT_LOCK_VARIANT, fixed_stop, fixed_target, None)
                        )
                    if (
                        settings.vwap_swing_exit_shadow_enabled and strategy == VWAP
                        and swing_started is not None and when >= swing_started
                    ):
                        distance = vwap_swing_distance(m5.iloc[:m5_end], side, entry)
                        variants.append((
                            VWAP_SWING_VARIANT, round(entry - sign * distance, spec.digits),
                            round(entry + sign * distance, spec.digits), None,
                        ))
                    for variant, stop, target, deadline in variants:
                        db.execute(
                            """INSERT INTO forward_exits
                               (symbol,strategy,opened,variant,side,entry,stop,target,deadline,
                                gain,loss,recovered,initial_stop,breakeven_trigger_r)
                               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (settings.symbol, strategy, when.isoformat(), variant, side, entry,
                             stop, target, deadline, gain, loss, recovered, stop,
                             PORTFOLIO_BE075_TRIGGER_R if variant == "fixed_be075" else
                             VWAP_BE_TRIGGER_USD / cash
                             if variant == VWAP_PROFIT_LOCK_VARIANT else None),
                        )
                if signals:
                    pending = db.execute(
                        "SELECT * FROM forward_exits WHERE symbol=? AND closed IS NULL",
                        (settings.symbol,),
                    ).fetchall()
            previous_spread = float(m1.iloc[index - 1]["spread"])
            ema_signal = ema_signals.get(when)
            if (
                ema_signal is not None and when >= ema_started
                and times[index - 1] + MINUTE == when
                and 0 < previous_spread <= settings.max_spread_points
            ):
                sign, stop = ema_signal
                entry = opening + (previous_spread * point if sign == 1 else 0) + sign * slip
                if sign * (entry - stop) > max(spec.stops_level * point, 1e-8):
                    target = round(
                        round((entry + sign * EMA915_TARGET_USD / gain) / tick_size) * tick_size,
                        spec.digits,
                    )
                    hour = when.astimezone(PKT).hour
                    modes = EMA915_MODES if 6 <= hour < 12 else (EMA915_ALL,)
                    for strategy in modes:
                        if strategy in busy:
                            continue
                        db.execute(
                            """INSERT INTO forward_exits
                               (symbol,strategy,opened,variant,side,entry,stop,target,gain,loss)
                               VALUES (?,?,?,'fixed',?,?,?,?,?,?)""",
                            (settings.symbol, strategy, when.isoformat(), "BUY" if sign == 1
                             else "SELL", entry, stop, target, gain, loss),
                        )
                    pending = db.execute(
                        "SELECT * FROM forward_exits WHERE symbol=? AND closed IS NULL",
                        (settings.symbol,),
                    ).fetchall()
            trend_signal = trend_signals.get(when)
            if (
                trend_signal is not None and trend_started is not None
                and when >= trend_started and EMA915_TREND_1R_BE5 not in busy
                and times[index - 1] + MINUTE == when
                and 0 < previous_spread <= settings.max_spread_points
            ):
                sign, stop = trend_signal
                entry = opening + (previous_spread * point if sign == 1 else 0) + sign * slip
                risk = sign * (entry - stop)
                if risk > max(spec.stops_level * point, 1e-8):
                    target = round(entry + sign * risk, spec.digits)
                    trigger_r = EMA915_TREND_BE_TRIGGER_USD / (risk * gain)
                    recovered = int(
                        not watched_live(db, settings.symbol, when, utc_now, candle=MINUTE)
                    )
                    db.execute(
                        """INSERT INTO forward_exits
                           (symbol,strategy,opened,variant,side,entry,stop,target,gain,loss,
                            recovered,initial_stop,breakeven_trigger_r)
                           VALUES (?,?,?,'fixed',?,?,?,?,?,?,?,?,?)""",
                        (settings.symbol, EMA915_TREND_1R_BE5, when.isoformat(),
                         "BUY" if sign == 1 else "SELL", entry, stop, target, gain, loss,
                         recovered, stop, trigger_r),
                    )
                    pending = db.execute(
                        "SELECT * FROM forward_exits WHERE symbol=? AND closed IS NULL",
                        (settings.symbol,),
                    ).fetchall()
            for leg in pending:
                if leg["strategy"] == DUAL and leg["variant"] == "baseline" and (
                    when != times[index - 1] + MINUTE
                ):
                    outcome: tuple[str, float | None] | None = ("DATA GAP", None)
                else:
                    outcome = settle_shadow_bar(
                        leg, when, (opening, high, low, close), spread, slip,
                        opening_spread=previous_spread * point
                        if leg["strategy"] in (*EMA915_MODES, EMA915_TREND_1R_BE5) else None,
                    )
                if outcome is not None:
                    if (
                        leg["variant"] == VWAP_PROFIT_LOCK_VARIANT
                        and leg["profit_lock_stage"] > 0
                    ):
                        reason, pnl = outcome
                        label = "PROFIT LOCK" if leg["profit_lock_stage"] >= 2 else "BREAKEVEN"
                        outcome = (label if reason == "SL" else reason, pnl)
                    elif leg["breakeven_trigger_r"] is not None and leg["breakeven_armed"]:
                        reason, pnl = outcome
                        outcome = ("BREAKEVEN" if reason == "SL" else reason, pnl)
                    db.execute(
                        """UPDATE forward_exits SET closed=?,reason=?,pnl=?
                           WHERE symbol=? AND strategy=? AND opened=? AND variant=?""",
                        ((when + MINUTE).isoformat(), *outcome, settings.symbol, leg["strategy"],
                         leg["opened"], leg["variant"]),
                    )
                elif leg["variant"] == VWAP_PROFIT_LOCK_VARIANT:
                    sign = 1 if leg["side"] == "BUY" else -1
                    best_mark = high if sign == 1 else low + spread
                    favorable_usd = sign * (best_mark - leg["entry"]) * leg["gain"]
                    stage = int(leg["profit_lock_stage"])
                    if favorable_usd >= VWAP_LOCK_TRIGGER_USD and stage < 2:
                        protected_stop = round(
                            leg["entry"] + sign * VWAP_LOCK_USD / leg["gain"], spec.digits,
                        )
                        db.execute(
                            """UPDATE forward_exits
                               SET stop=?,breakeven_armed=1,profit_lock_stage=2
                               WHERE symbol=? AND strategy=? AND opened=? AND variant=?""",
                            (protected_stop, settings.symbol, leg["strategy"], leg["opened"],
                             leg["variant"]),
                        )
                    elif favorable_usd >= VWAP_BE_TRIGGER_USD and stage < 1:
                        lock_distance = PORTFOLIO_BE075_LOCK_USD / leg["gain"]
                        protected_stop = round(leg["entry"] + sign * lock_distance, spec.digits)
                        db.execute(
                            """UPDATE forward_exits
                               SET stop=?,breakeven_armed=1,profit_lock_stage=1
                               WHERE symbol=? AND strategy=? AND opened=? AND variant=?""",
                            (protected_stop, settings.symbol, leg["strategy"], leg["opened"],
                             leg["variant"]),
                        )
                elif leg["breakeven_trigger_r"] is not None and not leg["breakeven_armed"]:
                    sign = 1 if leg["side"] == "BUY" else -1
                    risk = sign * (leg["entry"] - leg["initial_stop"])
                    best_mark = high if sign == 1 else low + spread
                    favorable = sign * (best_mark - leg["entry"])
                    if risk > 0 and favorable >= leg["breakeven_trigger_r"] * risk:
                        lock_distance = PORTFOLIO_BE075_LOCK_USD / leg["gain"]
                        protected_stop = round(leg["entry"] + sign * lock_distance, spec.digits)
                        db.execute(
                            """UPDATE forward_exits SET stop=?,breakeven_armed=1
                               WHERE symbol=? AND strategy=? AND opened=? AND variant=?""",
                            (protected_stop, settings.symbol, leg["strategy"], leg["opened"],
                             leg["variant"]),
                        )
        db.execute("UPDATE forward_exits_cursor SET candle=? WHERE symbol=?",
                   (latest.isoformat(), settings.symbol))


def read_forward_exits(
    path: Path, symbol: str, *, closed_since: datetime | None = None,
) -> dict[str, Any]:
    strategies: list[dict[str, Any]] = [{
        "id": key, "name": name, "cash": cash, "baseline": baseline,
        "entries": 0, "matched": 0, "original_pnl": None, "fixed_pnl": None, "recent": [],
    } for key, (name, cash, baseline) in PLANS.items()]
    status: dict[str, Any] = {"started": None, "last_candle": None, "strategies": strategies}
    if not path.exists():
        return status
    with closing(_read_only(path)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='forward_exits_cursor'",
        ).fetchone():
            return status
        cursor = db.execute(
            "SELECT started,candle FROM forward_exits_cursor WHERE symbol=?", (symbol,),
        ).fetchone()
        if cursor is None:
            return status
        status.update(
            started=cursor["started"], last_candle=(_stamp(cursor["candle"]) + MINUTE).isoformat(),
        )
        for item in strategies:
            joined = """
                FROM forward_exits a JOIN forward_exits b USING(symbol,strategy,opened)
                WHERE a.symbol=? AND a.strategy=? AND a.variant='baseline' AND b.variant='fixed'
            """
            arguments = (symbol, item["id"])
            summary = db.execute("""
                SELECT COUNT(*) AS entries, COUNT(CASE WHEN a.pnl IS NOT NULL THEN b.pnl END)
                AS matched, ROUND(SUM(CASE WHEN b.pnl IS NOT NULL THEN a.pnl END),2)
                AS original_pnl, ROUND(SUM(CASE WHEN a.pnl IS NOT NULL THEN b.pnl END),2)
                AS fixed_pnl
            """ + joined, arguments).fetchone()
            recent = db.execute("""
                SELECT a.opened,a.side,a.entry,a.pnl AS original_pnl,b.pnl AS fixed_pnl,
                       a.reason AS original_exit,b.reason AS fixed_exit
            """ + joined + " ORDER BY a.opened DESC LIMIT 12", arguments)
            item.update(dict(summary), recent=[dict(row) for row in recent])
            if closed_since is not None:
                fixed_recent = [dict(row) for row in db.execute("""
                    SELECT opened,side,entry,stop,target,closed,reason,pnl
                    FROM forward_exits WHERE symbol=? AND strategy=? AND variant='fixed'
                    ORDER BY closed IS NOT NULL, opened DESC LIMIT 12
                """, arguments)]
                fixed_today = db.execute("""
                    SELECT COUNT(pnl) AS trades, ROUND(SUM(pnl),2) AS net_pnl
                    FROM forward_exits WHERE symbol=? AND strategy=? AND variant='fixed'
                      AND closed>=?
                """, (*arguments, closed_since.astimezone(UTC).isoformat())).fetchone()
                item.update(
                    fixed_latest=fixed_recent[0] if fixed_recent else None,
                    fixed_recent=fixed_recent,
                    fixed_today=dict(fixed_today),
                )
    return status
