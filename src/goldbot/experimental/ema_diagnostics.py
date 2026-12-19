"""Independent, read-only M5 crossover journal and demo feasibility diagnostics."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import MT5UnavailableError, ReadOnlyMT5Gateway
from goldbot.data.quote_clock import validated_quote_age
from goldbot.domain import AccountSnapshot, SymbolSpec
from goldbot.features.indicators import atr, ema, ema_crossovers
from goldbot.phase5.strategies import EMACrossoverStrategy

EMA_STOP_ATR = 1.25
EMA_FOLLOW_THROUGH_BARS = 3


def m5_ema_observations(bars: pd.DataFrame) -> pd.DataFrame:
    """Calculate the XM close-price EMAs and one event per true cross."""
    frame = bars.sort_values("time").drop_duplicates("time").copy()
    frame["ema9"] = ema(frame["close"], 9)
    frame["ema21"] = ema(frame["close"], 21)
    frame["previous_ema9"] = frame["ema9"].shift()
    frame["previous_ema21"] = frame["ema21"].shift()
    up, down = ema_crossovers(frame["ema9"], frame["ema21"])
    frame["direction"] = pd.Series(None, index=frame.index, dtype=object)
    frame.loc[up, "direction"] = "BUY"
    frame.loc[down, "direction"] = "SELL"
    frame["closed_at"] = frame["time"] + pd.Timedelta(minutes=5)
    atr_distance = EMA_STOP_ATR * atr(frame)
    buy_distance = frame["close"] - frame["low"].rolling(5).min()
    sell_distance = frame["high"].rolling(5).max() - frame["close"]
    swing = buy_distance.where(up, sell_distance)
    frame["stop_distance"] = pd.concat([atr_distance, swing], axis=1).max(axis=1, skipna=False)
    return frame.dropna(subset=["ema9", "ema21", "previous_ema9", "previous_ema21"])


def ema_follow_through(
    by_close: pd.DataFrame, crossed_at: pd.Timestamp, direction: str,
) -> dict[str, Any]:
    """Find a close through both EMAs in the first three continuous M5 bars."""
    deadline = crossed_at + pd.Timedelta(minutes=5 * EMA_FOLLOW_THROUGH_BARS)
    for offset in range(1, EMA_FOLLOW_THROUGH_BARS + 1):
        expected_close = crossed_at + pd.Timedelta(minutes=5 * offset)
        if expected_close not in by_close.index:
            return {"status": "WATCHING" if expected_close > by_close.index[-1] else "GAP"}
        candle = by_close.loc[expected_close]
        price = float(candle["close"])
        fast, slow = float(candle["ema9"]), float(candle["ema21"])
        failed = price < min(fast, slow) if direction == "BUY" else price > max(fast, slow)
        if failed:
            return {
                "status": "FAILED", "candle_close": expected_close.isoformat(),
                "price": price, "ema9": fast, "ema21": slow,
            }
    return {"status": "HELD", "candle_close": deadline.isoformat()}


def _submission_exists(settings: Settings, account: AccountSnapshot, row: Any) -> bool:
    path = settings.demo_execution_db
    if not path.exists():
        return False
    window = int(row.closed_at.timestamp()) // settings.demo_duplicate_window_seconds
    key = hashlib.sha256(
        f"{account.login}|{settings.symbol}|{window}|{row.direction}".encode()
    ).hexdigest()
    with closing(sqlite3.connect(path)) as db:
        table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'submissions'"
        ).fetchone()
        return bool(table and db.execute("SELECT 1 FROM submissions WHERE id=?", (key,)).fetchone())


def _checks(
    settings: Settings, gateway: ReadOnlyMT5Gateway, account: AccountSnapshot, spec: SymbolSpec,
    tick: dict[str, float | int | str] | None, row: Any, now: datetime,
) -> dict[str, str]:
    age = (now - row.closed_at.to_pydatetime()).total_seconds()
    if not 0 <= age <= settings.demo_max_signal_age_seconds:
        return {
            "Freshness": f"Outside {settings.demo_max_signal_age_seconds}s entry window",
            **dict.fromkeys(
                ("Quote", "Spread", "Entry distance", "Risk", "Duplicate", "Positions"), "—",
            ),
        }
    checks = {"Freshness": "Pass"}
    checks.update({"Quote": "Broker quote unavailable", "Spread": "—", "Entry distance": "—"})
    if tick is not None:
        try:
            validated_quote_age(
                int(tick["time_msc"]), now, settings.mt5_tick_timestamp_offset_seconds,
                max_age=settings.demo_max_tick_age_seconds,
            )
            checks["Quote"] = "Pass"
        except ValueError:
            checks["Quote"] = "Broker quote is stale or its time is invalid"
        bid, ask = float(tick["bid"]), float(tick["ask"])
        if 0 < bid <= ask and spec.point > 0:
            spread = (ask - bid) / spec.point
            checks["Spread"] = "Pass" if spread <= settings.max_spread_points + 1e-8 else (
                f"{spread:.0f} points exceeds {settings.max_spread_points}"
            )
            gap = abs((ask if row.direction == "BUY" else bid) - row.close)
            max_gap = min(
                settings.demo_max_entry_gap_usd, settings.demo_max_entry_gap_r * row.stop_distance,
            )
            checks["Entry distance"] = (
                "Pass" if gap <= max_gap else f"{gap:.2f} from candle close (limit {max_gap:.2f})"
            )
        else:
            checks["Quote"] = "Broker quote is invalid"
    tick_value = spec.tick_value_loss or spec.tick_value
    budget = account.equity * settings.demo_risk_fraction
    if not (0 < spec.volume_min <= min(0.01, settings.demo_max_lot) and spec.tick_size > 0
            and tick_value > 0 and pd.notna(row.stop_distance)):
        checks["Risk"] = "Invalid risk data or broker minimum exceeds the lot cap"
    else:
        risk = row.stop_distance / spec.tick_size * tick_value * spec.volume_min
        checks["Risk"] = "Pass" if risk <= budget else (
            f"Minimum lot risks {risk:.2f} {account.currency}; budget {budget:.2f}"
        )
    checks["Duplicate"] = (
        "Order already reserved in this direction and time window"
        if _submission_exists(settings, account, row) else "Pass"
    )
    try:
        position_count = len(gateway.positions(settings.symbol))
        checks["Positions"] = "Pass" if position_count < settings.demo_max_open_positions else (
            f"{position_count} open positions meets the {settings.demo_max_open_positions} limit"
        )
    except MT5UnavailableError:
        checks["Positions"] = "Broker positions unavailable"
    return checks


def record_ema_diagnostics(
    settings: Settings, gateway: ReadOnlyMT5Gateway, account: AccountSnapshot,
    spec: SymbolSpec, tick: dict[str, float | int | str] | None,
    closed_bars: pd.DataFrame, now: datetime,
) -> None:
    # Discard the warmup tail near the EMA seed when backfilling old events.
    frame = m5_ema_observations(closed_bars).iloc[200:]
    if frame.empty:
        return
    path = settings.experimental_signal_db
    path.parent.mkdir(parents=True, exist_ok=True)
    latest: Any = next(frame.tail(1).itertuples(index=False))
    alignment = "BULLISH" if latest.ema9 > latest.ema21 else (
        "BEARISH" if latest.ema9 < latest.ema21 else "EQUAL"
    )
    snapshot = {
        "candle_close": latest.closed_at.isoformat(),
        "ema9": float(latest.ema9),
        "ema21": float(latest.ema21),
        "alignment": alignment,
    }
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS ema_m5_crosses (
                symbol TEXT NOT NULL, closed_at TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (symbol, closed_at)
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS ema_m5_alignment (
                symbol TEXT PRIMARY KEY, payload TEXT NOT NULL
            )
        """)
        recorded = dict(db.execute("""
            SELECT closed_at, json_extract(payload, '$.follow_through.status')
            FROM ema_m5_crosses WHERE symbol=? AND closed_at>=?""", (
            settings.symbol, pd.Timestamp(str(frame["closed_at"].iloc[0])).isoformat(),
        )))
        by_close = frame.set_index("closed_at")
        events = []
        for raw in frame.loc[frame["direction"].notna()].itertuples(index=False):
            row: Any = raw
            closed_at = row.closed_at.isoformat()
            previous = recorded.get(closed_at)
            if previous not in (None, "WATCHING", "GAP"):
                continue
            follow = ema_follow_through(by_close, row.closed_at, row.direction)
            if closed_at in recorded:
                if previous != follow["status"]:
                    db.execute("""UPDATE ema_m5_crosses
                        SET payload=json_set(payload, '$.follow_through', json(?))
                        WHERE symbol=? AND closed_at=?""", (
                        json.dumps(follow), settings.symbol, closed_at,
                    ))
                continue
            checks = _checks(settings, gateway, account, spec, tick, row, now)
            event = {
                "candle_open": row.time.isoformat(), "candle_close": closed_at,
                "direction": row.direction, "ema9": row.ema9, "ema21": row.ema21,
                "previous_ema9": row.previous_ema9, "previous_ema21": row.previous_ema21,
                "follow_through": follow,
                "observed_at": now.astimezone(UTC).isoformat(), "checks": checks,
                "status": "SHADOW ONLY",
                "reason": " · ".join(
                    f"{key} — {value}"
                    for key, value in checks.items() if value not in {"Pass", "—"}
                ) or "Checks passed at observation; EMA execution is disabled",
            }
            events.append((settings.symbol, closed_at, json.dumps(event)))
        db.executemany("INSERT OR IGNORE INTO ema_m5_crosses VALUES (?, ?, ?)", events)
        db.execute("INSERT OR REPLACE INTO ema_m5_alignment VALUES (?, ?)", (
            settings.symbol, json.dumps(snapshot),
        ))


def read_ema_diagnostics(
    path: Path, symbol: str, limit: int = 200, *,
    since: datetime | None = None,
) -> dict[str, Any]:
    if not path.exists():
        return {"alignment": None, "events": []}
    with closing(sqlite3.connect(path)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master")}
        if not {"ema_m5_crosses", "ema_m5_alignment"} <= tables:
            return {"alignment": None, "events": []}
        alignment = db.execute(
            "SELECT payload FROM ema_m5_alignment WHERE symbol=?", (symbol,),
        ).fetchone()
        events = db.execute("""
            SELECT payload FROM ema_m5_crosses WHERE symbol=? AND closed_at>=?
            ORDER BY closed_at DESC LIMIT ?
        """, (symbol, since.astimezone(UTC).isoformat() if since else "", limit)).fetchall()
    return {"alignment": json.loads(alignment[0]) if alignment else None,
            "events": [json.loads(row[0]) for row in events]}


def attach_ema_results(
    diagnostics: dict[str, Any], settings: Settings, since: datetime,
    broker_history: dict[str, Any],
) -> None:
    """Associate EMA fills with their recorded candle, direction, and candidate ID."""
    if not diagnostics["events"]:
        return
    by_cross = {}
    shadow = {}
    with closing(sqlite3.connect(settings.experimental_signal_db)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master")}
        if "experimental_signals" not in tables:
            return
        for event_id, raw in db.execute("""
            SELECT event_id, payload_json FROM experimental_signals WHERE detection_timestamp>=?
            AND json_extract(payload_json, '$.strategy_name')=?
        """, (since.astimezone(UTC).isoformat(), EMACrossoverStrategy.strategy_id)):
            p = json.loads(raw)
            if p.get("direction") not in ("BUY", "SELL"):
                continue
            stamp = datetime.fromisoformat(p["detection_timestamp"]).astimezone(UTC)
            by_cross[(stamp, p["direction"])] = event_id
        if "setup_shadow_outcomes" in tables and by_cross:
            ids = list(set(by_cross.values()))
            placeholders = ",".join("?" for _ in ids)
            shadow = {
                event_id: json.loads(raw) for event_id, raw in db.execute(
                    f"SELECT event_id, outcome FROM setup_shadow_outcomes "
                    f"WHERE event_id IN ({placeholders})",
                    ids,
                )
            }
    fills = {}
    if settings.demo_execution_db.exists():
        with closing(sqlite3.connect(settings.demo_execution_db)) as db:
            table = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='execution_cycles'",
            ).fetchone()
            if table:
                fills = dict(db.execute("""
                    SELECT candidate_id, ticket FROM execution_cycles
                    WHERE checked_at >= ? AND status='FILLED' AND ticket IS NOT NULL
                    AND json_extract(details_json, '$.strategy')=?
                """, (since.astimezone(UTC).isoformat(), EMACrossoverStrategy.strategy_id)))
    trades = {trade["ticket"]: trade for trade in broker_history.get("ema_trades", [])}
    tickets = set(fills.values())
    closed_results = [
        (ticket, trade["net_pnl"], broker_history.get("currency"))
        for ticket, trade in trades.items()
        if ticket in tickets and trade["net_pnl"] is not None
    ]
    saved = {}
    if tickets:
        ticket_placeholders = ",".join("?" for _ in tickets)
        with closing(sqlite3.connect(settings.experimental_signal_db)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS ema_closed_demo_results (
                    ticket INTEGER PRIMARY KEY, pnl REAL NOT NULL, currency TEXT
                )
            """)
            db.executemany("""
                INSERT INTO ema_closed_demo_results (ticket, pnl, currency) VALUES (?, ?, ?)
                ON CONFLICT(ticket) DO UPDATE SET pnl=excluded.pnl, currency=excluded.currency
                WHERE pnl IS NOT excluded.pnl OR currency IS NOT excluded.currency
            """, closed_results)
            saved = {
                ticket: (pnl, currency)
                for ticket, pnl, currency in db.execute(
                    "SELECT ticket, pnl, currency FROM ema_closed_demo_results "
                    f"WHERE ticket IN ({ticket_placeholders})",
                    tuple(tickets),
                )
            }
    for event in diagnostics["events"]:
        stamp = datetime.fromisoformat(event["candle_close"]).astimezone(UTC)
        event_id = by_cross.get((stamp, event["direction"]))
        if event_id in fills:
            ticket = fills[event_id]
            trade = trades.get(ticket)
            if ticket in saved:
                pnl, currency = saved[ticket]
                event["xm_result"] = {
                    "ticket": ticket, "state": "Closed", "pnl": pnl, "currency": currency,
                }
            else:
                event["xm_result"] = {
                    "ticket": ticket, "state": "Open" if trade else "Result unavailable",
                    "pnl": trade.get("floating_pnl") if trade else None,
                    "currency": broker_history.get("currency"),
                }
        if event_id in shadow:
            event["shadow_outcome"] = shadow[event_id]
