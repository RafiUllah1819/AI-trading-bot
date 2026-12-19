"""Persistent broker reconciliation and metrics for the demo micro-scalper."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from goldbot.execution.demo import ExecutionResult
from goldbot.scalper.sessions import SESSION_ORDER, pkt_session

PKT = ZoneInfo("Asia/Karachi")
EMA20_THREE_STEP = "m5_ema20_three_step"


def _normalized_broker_time(epoch: int | float, offset_seconds: int) -> str:
    return datetime.fromtimestamp(float(epoch) - offset_seconds, UTC).isoformat()


class MicroScalperAuditLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_signals (
                event_id TEXT PRIMARY KEY, detected_at TEXT NOT NULL,
                quote_time TEXT, direction TEXT NOT NULL,
                source_direction TEXT NOT NULL DEFAULT 'UNKNOWN',
                bid REAL NOT NULL, ask REAL NOT NULL,
                spread REAL NOT NULL, pressure REAL NOT NULL, price_move REAL NOT NULL,
                tick_samples INTEGER NOT NULL, m1_direction TEXT,
                m1_available_at TEXT, status TEXT NOT NULL, reason TEXT NOT NULL,
                ticket INTEGER, requested_entry REAL, requested_sl REAL, requested_tp REAL,
                execution_details_json TEXT)"""
            )
            signal_columns = {str(row[1]) for row in db.execute("PRAGMA table_info(micro_signals)")}
            if "source_direction" not in signal_columns:
                db.execute(
                    """ALTER TABLE micro_signals ADD COLUMN source_direction TEXT
                    NOT NULL DEFAULT 'UNKNOWN'"""
                )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_trades (
                position_id INTEGER PRIMARY KEY, event_id TEXT, direction TEXT NOT NULL,
                source_direction TEXT NOT NULL DEFAULT 'UNKNOWN',
                strategy TEXT NOT NULL DEFAULT 'tick_pressure_micro_scalper',
                volume REAL NOT NULL, opened_at TEXT NOT NULL, closed_at TEXT,
                requested_entry REAL, requested_sl REAL, requested_tp REAL,
                actual_entry REAL NOT NULL, actual_exit REAL,
                signal_bid REAL, signal_ask REAL, signal_spread REAL,
                entry_slippage REAL, exit_slippage REAL,
                commission REAL NOT NULL DEFAULT 0, swap REAL NOT NULL DEFAULT 0,
                fee REAL NOT NULL DEFAULT 0, gross_profit REAL,
                net_profit REAL, exit_reason TEXT, broker_sl_attached INTEGER NOT NULL,
                open_order INTEGER, close_order INTEGER, open_deal INTEGER, close_deal INTEGER)"""
            )
            trade_columns = {str(row[1]) for row in db.execute("PRAGMA table_info(micro_trades)")}
            if "mfe" not in trade_columns:
                db.execute("ALTER TABLE micro_trades ADD COLUMN mfe REAL")
            if "mae" not in trade_columns:
                db.execute("ALTER TABLE micro_trades ADD COLUMN mae REAL")
            if "source_direction" not in trade_columns:
                db.execute(
                    """ALTER TABLE micro_trades ADD COLUMN source_direction TEXT
                    NOT NULL DEFAULT 'UNKNOWN'"""
                )
            if "strategy" not in trade_columns:
                db.execute(
                    """ALTER TABLE micro_trades ADD COLUMN strategy TEXT
                    NOT NULL DEFAULT 'tick_pressure_micro_scalper'"""
                )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_skip_counts (
                day_key TEXT NOT NULL, reason TEXT NOT NULL, direction TEXT NOT NULL,
                count INTEGER NOT NULL, last_at TEXT NOT NULL,
                PRIMARY KEY(day_key, reason, direction))"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_quality_observations (
                day_key TEXT NOT NULL, reason TEXT NOT NULL, direction TEXT NOT NULL,
                count INTEGER NOT NULL, last_at TEXT NOT NULL,
                PRIMARY KEY(day_key, reason, direction))"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_runtime (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                updated_at TEXT NOT NULL, payload_json TEXT NOT NULL)"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_direction_control (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                buy_enabled INTEGER NOT NULL,
                sell_enabled INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                updated_by TEXT NOT NULL)"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_shadow_candidates (
                candidate_id TEXT PRIMARY KEY, strategy TEXT NOT NULL,
                strategy_version TEXT NOT NULL, created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL, direction TEXT, status TEXT NOT NULL,
                entry REAL, stop REAL, target REAL, reason TEXT NOT NULL,
                signature TEXT, context_json TEXT NOT NULL)"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_strategy_counts (
                day_key TEXT NOT NULL, strategy TEXT NOT NULL,
                evaluated INTEGER NOT NULL DEFAULT 0,
                directional INTEGER NOT NULL DEFAULT 0,
                qualified INTEGER NOT NULL DEFAULT 0,
                expired INTEGER NOT NULL DEFAULT 0,
                duplicate INTEGER NOT NULL DEFAULT 0,
                rejected INTEGER NOT NULL DEFAULT 0,
                blocked_by_position INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(day_key,strategy))"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_strategy_rejections (
                day_key TEXT NOT NULL, strategy TEXT NOT NULL, reason TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0, last_at TEXT NOT NULL,
                PRIMARY KEY(day_key,strategy,reason))"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_shadow_trades (
                candidate_id TEXT PRIMARY KEY, strategy TEXT NOT NULL,
                direction TEXT NOT NULL, entry REAL NOT NULL,
                stop REAL NOT NULL, target REAL NOT NULL,
                opened_at TEXT NOT NULL, close_after TEXT NOT NULL,
                status TEXT NOT NULL, exit_at TEXT, exit_price REAL,
                pnl REAL, exit_reason TEXT, mfe REAL NOT NULL DEFAULT 0,
                mae REAL NOT NULL DEFAULT 0)"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS micro_exit_experiments (
                candidate_id TEXT NOT NULL, variant TEXT NOT NULL,
                strategy TEXT NOT NULL, direction TEXT NOT NULL,
                entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL,
                opened_at TEXT NOT NULL, close_after TEXT NOT NULL,
                status TEXT NOT NULL, exit_at TEXT, exit_price REAL,
                pnl REAL, exit_reason TEXT, mfe REAL NOT NULL DEFAULT 0,
                mae REAL NOT NULL DEFAULT 0,
                PRIMARY KEY(candidate_id,variant))"""
            )
            db.execute("""CREATE TABLE IF NOT EXISTS micro_ema20_milestones (
                setup_key TEXT PRIMARY KEY, candidate_id TEXT NOT NULL UNIQUE,
                peak_profit REAL NOT NULL DEFAULT 0,
                reached_2_at TEXT, reached_4_at TEXT, reached_6_at TEXT,
                finished_at TEXT)""")
            db.execute("""CREATE INDEX IF NOT EXISTS micro_ema20_tracking
                ON micro_ema20_milestones(finished_at) WHERE finished_at IS NULL""")

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA busy_timeout=10000")
        db.row_factory = sqlite3.Row
        return db

    def record_skip(self, reason: str, now: datetime, direction: str = "NONE") -> None:
        if now.tzinfo is None:
            raise ValueError("skip timestamp must be timezone-aware")
        day = now.astimezone(PKT).date().isoformat()
        with self.connect() as db:
            db.execute(
                """INSERT INTO micro_skip_counts(day_key,reason,direction,count,last_at)
                VALUES(?,?,?,?,?) ON CONFLICT(day_key,reason,direction) DO UPDATE SET
                count=count+1,last_at=excluded.last_at""",
                (day, reason, direction, 1, now.astimezone(UTC).isoformat()),
            )

    def record_quality_observation(self, reason: str, now: datetime, direction: str) -> None:
        """Record an allowed entry warning without mislabeling it as a rejection."""
        if now.tzinfo is None:
            raise ValueError("quality-observation timestamp must be timezone-aware")
        day = now.astimezone(PKT).date().isoformat()
        with self.connect() as db:
            db.execute(
                """INSERT INTO micro_quality_observations(
                day_key,reason,direction,count,last_at) VALUES(?,?,?,?,?)
                ON CONFLICT(day_key,reason,direction) DO UPDATE SET
                count=count+1,last_at=excluded.last_at""",
                (day, reason, direction, 1, now.astimezone(UTC).isoformat()),
            )

    def record_attempt(
        self,
        candidate: dict[str, Any],
        execution: ExecutionResult,
        *,
        quote_time: datetime,
        bid: float,
        ask: float,
        pressure: float,
        price_move: float,
        tick_samples: int,
        context: dict[str, float | str],
    ) -> None:
        details = execution.details or {}
        with self.connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO micro_signals(
                event_id,detected_at,quote_time,direction,source_direction,
                bid,ask,spread,pressure,
                price_move,tick_samples,m1_direction,m1_available_at,status,reason,ticket,
                requested_entry,requested_sl,requested_tp,execution_details_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(candidate["event_id"]),
                    str(candidate["detection_timestamp"]),
                    quote_time.astimezone(UTC).isoformat(),
                    str(candidate["direction"]),
                    str(candidate.get("source_signal_direction") or candidate["direction"]),
                    bid,
                    ask,
                    ask - bid,
                    pressure,
                    price_move,
                    tick_samples,
                    str(context.get("direction") or "UNKNOWN"),
                    context.get("available_at"),
                    execution.status,
                    execution.reason,
                    execution.ticket,
                    float(candidate["entry"]),
                    float(details.get("stop_loss", candidate["stop_loss"])),
                    float(details.get("take_profit", candidate["take_profit"])),
                    json.dumps(details, sort_keys=True, default=str),
                ),
            )

    def heartbeat(self, now: datetime, payload: dict[str, Any]) -> None:
        with self.connect() as db:
            db.execute(
                """INSERT INTO micro_runtime(singleton,updated_at,payload_json) VALUES(1,?,?)
                ON CONFLICT(singleton) DO UPDATE SET
                updated_at=excluded.updated_at,payload_json=excluded.payload_json""",
                (now.astimezone(UTC).isoformat(), json.dumps(payload, sort_keys=True, default=str)),
            )

    def direction_controls(self, *, default_buy: bool, default_sell: bool) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute(
                """SELECT buy_enabled,sell_enabled,updated_at,updated_by
                FROM micro_direction_control WHERE singleton=1"""
            ).fetchone()
        if row is None:
            return {
                "buy_enabled": default_buy,
                "sell_enabled": default_sell,
                "updated_at": None,
                "updated_by": "environment-default",
            }
        return {
            "buy_enabled": bool(row["buy_enabled"]),
            "sell_enabled": bool(row["sell_enabled"]),
            "updated_at": str(row["updated_at"]),
            "updated_by": str(row["updated_by"]),
        }

    def set_direction_controls(
        self,
        *,
        buy_enabled: bool,
        sell_enabled: bool,
        now: datetime,
        updated_by: str,
    ) -> dict[str, Any]:
        if now.tzinfo is None:
            raise ValueError("direction-control timestamp must be timezone-aware")
        with self.connect() as db:
            db.execute(
                """INSERT INTO micro_direction_control(
                singleton,buy_enabled,sell_enabled,updated_at,updated_by)
                VALUES(1,?,?,?,?) ON CONFLICT(singleton) DO UPDATE SET
                buy_enabled=excluded.buy_enabled,
                sell_enabled=excluded.sell_enabled,
                updated_at=excluded.updated_at,
                updated_by=excluded.updated_by""",
                (
                    int(buy_enabled),
                    int(sell_enabled),
                    now.astimezone(UTC).isoformat(),
                    updated_by,
                ),
            )
        return self.direction_controls(default_buy=buy_enabled, default_sell=sell_enabled)

    def requested_protection(self, ticket: int) -> tuple[float, float] | None:
        with self.connect() as db:
            row = db.execute(
                """SELECT requested_sl,requested_tp FROM micro_signals
                WHERE ticket=? AND requested_sl>0 AND requested_tp>0""",
                (ticket,),
            ).fetchone()
        if row is None:
            return None
        return float(row["requested_sl"]), float(row["requested_tp"])

    def latest_stop_closed_at(self) -> datetime | None:
        """Return the most recent broker-confirmed stop timestamp, if any."""
        with self.connect() as db:
            row = db.execute(
                """SELECT closed_at FROM micro_trades
                WHERE exit_reason='STOP_LOSS' AND closed_at IS NOT NULL
                ORDER BY closed_at DESC LIMIT 1"""
            ).fetchone()
        if row is None:
            return None
        stamp = datetime.fromisoformat(str(row["closed_at"]))
        if stamp.tzinfo is None:
            raise ValueError("stored stop timestamp must be timezone-aware")
        return stamp.astimezone(UTC)

    def record_open_excursion(self, ticket: int, profit: float) -> None:
        """Persist broker-reported MFE/MAE for an open managed position."""
        if not math.isfinite(profit):
            raise ValueError("position profit must be finite")
        with self.connect() as db:
            db.execute(
                """UPDATE micro_trades SET
                mfe=CASE WHEN mfe IS NULL OR ?>mfe THEN ? ELSE mfe END,
                mae=CASE WHEN mae IS NULL OR ?<mae THEN ? ELSE mae END
                WHERE position_id=?""",
                (profit, profit, profit, profit, ticket),
            )

    def record_shadow_evaluation(
        self,
        evaluation: dict[str, Any],
        *,
        now: datetime,
        has_open_position: bool,
        duplicate_seconds: int,
        price_tolerance: float,
    ) -> str:
        strategy = str(evaluation["strategy"])
        direction = evaluation.get("direction")
        requested_status = str(evaluation["status"])
        status = requested_status
        reason = str(evaluation.get("reason") or "")
        entry = evaluation.get("entry")
        track_independently = False
        ema20_setup_key = None
        if strategy == EMA20_THREE_STEP and requested_status == "QUALIFIED":
            context = evaluation.get("context") or {}
            cross, pullback = context.get("cross_bar"), context.get("pullback_bar")
            if not cross or not pullback:
                raise ValueError("qualified EMA20 setup requires crossover and pullback candles")
            ema20_setup_key = json.dumps([direction, cross, pullback])
        day = now.astimezone(PKT).date().isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT OR IGNORE INTO micro_strategy_counts(day_key,strategy)
                VALUES(?,?)""",
                (day, strategy),
            )
            fields = {"evaluated": 1}
            if direction in ("BUY", "SELL"):
                fields["directional"] = 1
            if requested_status == "QUALIFIED":
                track_independently = True
                cutoff = (now - timedelta(seconds=duplicate_seconds)).astimezone(UTC).isoformat()
                duplicates = db.execute(
                    """SELECT strategy,entry FROM micro_shadow_candidates
                    WHERE created_at>=? AND direction=?
                    AND status IN ('QUALIFIED','BLOCKED_POSITION')""",
                    (cutoff, direction),
                ).fetchall()
                same_strategy_duplicate = any(row["strategy"] == strategy for row in duplicates)
                if ema20_setup_key is not None:
                    same_strategy_duplicate = db.execute(
                        "SELECT 1 FROM micro_ema20_milestones WHERE setup_key=?",
                        (ema20_setup_key,),
                    ).fetchone() is not None
                cross_strategy_duplicate = any(
                    row["strategy"] != strategy
                    and (
                        entry is not None
                        and row["entry"] is not None
                        and abs(float(row["entry"]) - float(entry)) <= price_tolerance
                    )
                    for row in duplicates
                )
                if same_strategy_duplicate or cross_strategy_duplicate:
                    status = "DUPLICATE"
                    reason = (
                        "EMA20 crossover and pullback already tracked"
                        if ema20_setup_key is not None and same_strategy_duplicate
                        else "same directional price movement already represented"
                    )
                    fields["duplicate"] = 1
                    if same_strategy_duplicate:
                        track_independently = False
                elif has_open_position:
                    status = "BLOCKED_POSITION"
                    reason = "existing GOLD position blocks shadow execution"
                    fields["blocked_by_position"] = 1
                else:
                    fields["qualified"] = 1
            elif requested_status == "REJECTED":
                fields["rejected"] = 1
                db.execute(
                    """INSERT INTO micro_strategy_rejections(
                    day_key,strategy,reason,count,last_at) VALUES(?,?,?,?,?)
                    ON CONFLICT(day_key,strategy,reason) DO UPDATE SET
                    count=count+1,last_at=excluded.last_at""",
                    (day, strategy, reason, 1, now.astimezone(UTC).isoformat()),
                )
            assignments = ",".join(f"{name}={name}+?" for name in fields)
            db.execute(
                f"UPDATE micro_strategy_counts SET {assignments} WHERE day_key=? AND strategy=?",
                (*fields.values(), day, strategy),
            )
            # Non-directional polling observations are aggregated above rather
            # than persisted individually, avoiding hundreds of thousands of
            # low-value rows per day.
            if direction in ("BUY", "SELL"):
                db.execute(
                    """INSERT OR REPLACE INTO micro_shadow_candidates(
                candidate_id,strategy,strategy_version,created_at,expires_at,direction,
                status,entry,stop,target,reason,signature,context_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        evaluation["candidate_id"],
                        strategy,
                        evaluation["strategy_version"],
                        now.astimezone(UTC).isoformat(),
                        evaluation["expires_at"],
                        direction,
                        status,
                        entry,
                        evaluation.get("stop"),
                        evaluation.get("target"),
                        reason,
                        evaluation.get("signature"),
                        json.dumps(evaluation.get("context", {}), sort_keys=True, default=str),
                    ),
                )
                if track_independently:
                    stop = evaluation.get("stop")
                    target = evaluation.get("target")
                    if entry is None or stop is None or target is None:
                        raise ValueError(
                            "qualified shadow candidate requires entry, stop and target"
                        )
                    db.execute(
                        """INSERT OR IGNORE INTO micro_shadow_trades(
                        candidate_id,strategy,direction,entry,stop,target,
                        opened_at,close_after,status) VALUES(?,?,?,?,?,?,?,?,?)""",
                        (
                            evaluation["candidate_id"],
                            strategy,
                            direction,
                            float(entry),
                            float(stop),
                            float(target),
                            now.astimezone(UTC).isoformat(),
                            (now + timedelta(minutes=10)).astimezone(UTC).isoformat(),
                            "OPEN",
                        ),
                    )
                    if ema20_setup_key is not None:
                        db.execute(
                            """INSERT INTO micro_ema20_milestones(setup_key,candidate_id)
                            VALUES(?,?)""",
                            (ema20_setup_key, evaluation["candidate_id"]),
                        )
                    for variant in (
                        "control_6_6",
                        "target_3_stop_6",
                        "breakeven_after_2",
                        "profit_lock_2_5_retrace_1",
                    ):
                        db.execute(
                            """INSERT OR IGNORE INTO micro_exit_experiments(
                            candidate_id,variant,strategy,direction,entry,stop,target,
                            opened_at,close_after,status) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                            (
                                evaluation["candidate_id"],
                                variant,
                                strategy,
                                direction,
                                float(entry),
                                float(stop),
                                float(target),
                                now.astimezone(UTC).isoformat(),
                                (now + timedelta(minutes=10)).astimezone(UTC).isoformat(),
                                "OPEN",
                            ),
                        )
        return status

    def update_shadow_trades(
        self,
        *,
        now: datetime,
        bid: float,
        ask: float,
        volume: float,
        tick_size: float,
        tick_value: float,
    ) -> int:
        """Advance virtual shadow trades using executable bid/ask prices."""
        if not all(
            math.isfinite(value) and value > 0
            for value in (bid, ask, volume, tick_size, tick_value)
        ):
            raise ValueError("invalid shadow mark inputs")
        closed = 0
        with self.connect() as db:
            self._advance_ema20_milestones(
                db, now.astimezone(UTC).isoformat(), bid, ask, volume * tick_value / tick_size,
            )
            rows = db.execute("SELECT * FROM micro_shadow_trades WHERE status='OPEN'").fetchall()
            for row in rows:
                direction = str(row["direction"])
                exit_price = bid if direction == "BUY" else ask
                move = (
                    exit_price - float(row["entry"])
                    if direction == "BUY"
                    else float(row["entry"]) - exit_price
                )
                pnl = move / tick_size * tick_value * volume
                mfe = max(float(row["mfe"]), pnl)
                mae = min(float(row["mae"]), pnl)
                reason = None
                if direction == "BUY" and bid >= float(row["target"]):
                    reason = "TARGET"
                elif direction == "BUY" and bid <= float(row["stop"]):
                    reason = "STOP"
                elif direction == "SELL" and ask <= float(row["target"]):
                    reason = "TARGET"
                elif direction == "SELL" and ask >= float(row["stop"]):
                    reason = "STOP"
                elif now.astimezone(UTC).isoformat() >= str(row["close_after"]):
                    reason = "TIME_EXIT"
                if reason is None:
                    db.execute(
                        "UPDATE micro_shadow_trades SET mfe=?,mae=? WHERE candidate_id=?",
                        (mfe, mae, row["candidate_id"]),
                    )
                    continue
                # A protective stop is conservatively filled at the observed
                # adverse executable quote. A take-profit is a limit-style
                # exit and receives no unearned favorable overshoot.
                if reason == "TARGET":
                    exit_price = float(row["target"])
                    move = (
                        exit_price - float(row["entry"])
                        if direction == "BUY"
                        else float(row["entry"]) - exit_price
                    )
                    pnl = move / tick_size * tick_value * volume
                db.execute(
                    """UPDATE micro_shadow_trades SET status='CLOSED',exit_at=?,
                    exit_price=?,pnl=?,exit_reason=?,mfe=?,mae=? WHERE candidate_id=?""",
                    (
                        now.astimezone(UTC).isoformat(),
                        exit_price,
                        pnl,
                        reason,
                        mfe,
                        mae,
                        row["candidate_id"],
                    ),
                )
                closed += 1
            experiment_rows = db.execute(
                "SELECT * FROM micro_exit_experiments WHERE status='OPEN'"
            ).fetchall()
            for row in experiment_rows:
                direction = str(row["direction"])
                exit_price = bid if direction == "BUY" else ask
                move = (
                    exit_price - float(row["entry"])
                    if direction == "BUY"
                    else float(row["entry"]) - exit_price
                )
                pnl = move / tick_size * tick_value * volume
                mfe = max(float(row["mfe"]), pnl)
                mae = min(float(row["mae"]), pnl)
                stop_hit = (direction == "BUY" and bid <= float(row["stop"])) or (
                    direction == "SELL" and ask >= float(row["stop"])
                )
                target_hit = (direction == "BUY" and bid >= float(row["target"])) or (
                    direction == "SELL" and ask <= float(row["target"])
                )
                variant = str(row["variant"])
                reason = None
                if stop_hit:
                    reason = "STOP"
                elif variant == "target_3_stop_6" and pnl >= 3.0:
                    reason = "TARGET_3"
                elif variant == "breakeven_after_2" and mfe >= 2.0 and pnl <= 0.0:
                    reason = "BREAKEVEN_AFTER_2"
                elif variant == "profit_lock_2_5_retrace_1" and mfe >= 2.5 and pnl <= mfe - 1.0:
                    reason = "PROFIT_LOCK"
                elif target_hit:
                    reason = "TARGET"
                elif now.astimezone(UTC).isoformat() >= str(row["close_after"]):
                    reason = "TIME_EXIT"
                if reason is None:
                    db.execute(
                        """UPDATE micro_exit_experiments SET mfe=?,mae=?
                        WHERE candidate_id=? AND variant=?""",
                        (mfe, mae, row["candidate_id"], variant),
                    )
                    continue
                db.execute(
                    """UPDATE micro_exit_experiments SET status='CLOSED',exit_at=?,
                    exit_price=?,pnl=?,exit_reason=?,mfe=?,mae=?
                    WHERE candidate_id=? AND variant=?""",
                    (
                        now.astimezone(UTC).isoformat(),
                        exit_price,
                        pnl,
                        reason,
                        mfe,
                        mae,
                        row["candidate_id"],
                        variant,
                    ),
                )
        return closed

    @staticmethod
    def _advance_ema20_milestones(
        db: sqlite3.Connection, stamp: str, bid: float, ask: float, cash_per_price_unit: float,
    ) -> None:
        rows = db.execute("""SELECT m.*, t.direction, t.entry, t.stop, t.close_after
            FROM micro_ema20_milestones m JOIN micro_shadow_trades t USING(candidate_id)
            WHERE m.finished_at IS NULL""").fetchall()
        for row in rows:
            if stamp > row["close_after"]:
                db.execute(
                    "UPDATE micro_ema20_milestones SET finished_at=? WHERE setup_key=?",
                    (row["close_after"], row["setup_key"]),
                )
                continue
            buy = row["direction"] == "BUY"
            stop_hit = bid <= row["stop"] if buy else ask >= row["stop"]
            move = bid - row["entry"] if buy else row["entry"] - ask
            peak = max(row["peak_profit"], round(move * cash_per_price_unit, 8))
            finished = stamp if stop_hit or stamp == row["close_after"] else None
            if peak == row["peak_profit"] and finished is None:
                continue
            db.execute("""UPDATE micro_ema20_milestones SET peak_profit=?, finished_at=?,
                reached_2_at=COALESCE(reached_2_at, ?),
                reached_4_at=COALESCE(reached_4_at, ?),
                reached_6_at=COALESCE(reached_6_at, ?)
                WHERE setup_key=? AND finished_at IS NULL""", (
                peak, finished, *(stamp if peak >= level else None for level in (2, 4, 6)),
                row["setup_key"],
            ))

    def expire_shadow_candidates(self, now: datetime) -> int:
        with self.connect() as db:
            rows = db.execute(
                """SELECT candidate_id,strategy FROM micro_shadow_candidates
                WHERE status IN ('QUALIFIED','BLOCKED_POSITION') AND expires_at<=?""",
                (now.astimezone(UTC).isoformat(),),
            ).fetchall()
            for row in rows:
                db.execute(
                    "UPDATE micro_shadow_candidates SET status='EXPIRED' WHERE candidate_id=?",
                    (row["candidate_id"],),
                )
                day = now.astimezone(PKT).date().isoformat()
                db.execute(
                    """UPDATE micro_strategy_counts SET expired=expired+1
                    WHERE day_key=? AND strategy=?""",
                    (day, row["strategy"]),
                )
        return len(rows)

    def backfill_demo_cycles(self, demo_db: Path) -> int:
        if not demo_db.exists():
            return 0
        imported = 0
        with sqlite3.connect(demo_db) as source, self.connect() as target:
            source.row_factory = sqlite3.Row
            tables = {
                str(row[0])
                for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "execution_cycles" not in tables:
                return 0
            for row in source.execute(
                """SELECT checked_at,status,reason,candidate_id,ticket,details_json
                FROM execution_cycles WHERE ticket IS NOT NULL ORDER BY cycle_id"""
            ):
                decoded = json.loads(str(row["details_json"] or "{}"))
                details = decoded if isinstance(decoded, dict) else {}
                if details.get("strategy") not in {
                    "tick_pressure_micro_scalper",
                    "reversed_tick_pressure_micro_scalper",
                }:
                    continue
                event_id = str(row["candidate_id"])
                exists = target.execute(
                    "SELECT 1 FROM micro_signals WHERE event_id=?", (event_id,)
                ).fetchone()
                if exists:
                    continue
                direction = str(details.get("direction") or "UNKNOWN")
                entry = float(details.get("entry_price") or 0.0)
                stop = float(details.get("stop_loss") or 0.0)
                target_price = float(details.get("take_profit") or 0.0)
                target.execute(
                    """INSERT INTO micro_signals(
                    event_id,detected_at,quote_time,direction,source_direction,
                    bid,ask,spread,pressure,
                    price_move,tick_samples,m1_direction,m1_available_at,status,reason,ticket,
                    requested_entry,requested_sl,requested_tp,execution_details_json)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        event_id,
                        str(row["checked_at"]),
                        None,
                        direction,
                        str(details.get("source_signal_direction") or direction),
                        entry,
                        entry,
                        0.0,
                        0.0,
                        0.0,
                        0,
                        "UNKNOWN",
                        None,
                        str(row["status"]),
                        str(row["reason"]),
                        int(row["ticket"]),
                        entry,
                        stop,
                        target_price,
                        json.dumps(details, sort_keys=True),
                    ),
                )
                imported += 1
        return imported

    def reconcile(self, mt5: Any, *, timestamp_offset_seconds: int) -> int:
        with self.connect() as db:
            signals = db.execute("SELECT * FROM micro_signals WHERE ticket IS NOT NULL").fetchall()
        reconciled = 0
        for signal in signals:
            ticket = int(signal["ticket"])
            deals = mt5.history_deals_get(position=ticket)
            orders = mt5.history_orders_get(position=ticket)
            if not deals:
                continue
            entry_deals = [deal for deal in deals if int(deal.entry) == 0]
            exit_deals = [deal for deal in deals if int(deal.entry) != 0]
            if not entry_deals:
                continue
            opened = entry_deals[0]
            closed = exit_deals[-1] if exit_deals else None
            opening_order = next(
                (order for order in (orders or []) if int(order.ticket) == ticket), None
            )
            direction = str(signal["direction"])
            source_direction = str(signal["source_direction"] or direction)
            decoded_details = json.loads(str(signal["execution_details_json"] or "{}"))
            execution_details = decoded_details if isinstance(decoded_details, dict) else {}
            strategy = str(execution_details.get("strategy") or "tick_pressure_micro_scalper")
            requested_entry = float(signal["requested_entry"] or opened.price)
            actual_entry = float(opened.price)
            entry_slippage = (
                actual_entry - requested_entry
                if direction == "BUY"
                else requested_entry - actual_entry
            )
            requested_tp = float(signal["requested_tp"] or 0.0)
            requested_sl = float(signal["requested_sl"] or 0.0)
            actual_exit = None if closed is None else float(closed.price)
            exit_slippage = None
            reason_codes = {4: "STOP_LOSS", 5: "TAKE_PROFIT"}
            exit_reason = None if closed is None else reason_codes.get(int(closed.reason), "OTHER")
            reference_exit = (
                requested_sl
                if exit_reason == "STOP_LOSS"
                else requested_tp
                if exit_reason == "TAKE_PROFIT"
                else 0.0
            )
            if closed is not None and reference_exit > 0:
                closed_price = float(closed.price)
                exit_slippage = (
                    reference_exit - closed_price
                    if direction == "BUY"
                    else closed_price - reference_exit
                )
            commission = sum(float(deal.commission) for deal in deals)
            swap = sum(float(deal.swap) for deal in deals)
            fee = sum(float(deal.fee) for deal in deals)
            gross = None if closed is None else sum(float(deal.profit) for deal in deals)
            net = None if gross is None else gross + commission + swap + fee
            sl_attached = bool(opening_order is not None and float(opening_order.sl) > 0)
            with self.connect() as db:
                db.execute(
                    """INSERT INTO micro_trades(
                    position_id,event_id,direction,source_direction,strategy,
                    volume,opened_at,closed_at,
                    requested_entry,requested_sl,requested_tp,actual_entry,actual_exit,
                    signal_bid,signal_ask,signal_spread,entry_slippage,exit_slippage,
                    commission,swap,fee,gross_profit,net_profit,exit_reason,
                    broker_sl_attached,open_order,close_order,open_deal,close_deal)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(position_id) DO UPDATE SET
                    source_direction=excluded.source_direction,
                    strategy=excluded.strategy,
                    closed_at=excluded.closed_at,actual_exit=excluded.actual_exit,
                    exit_slippage=excluded.exit_slippage,commission=excluded.commission,
                    swap=excluded.swap,fee=excluded.fee,gross_profit=excluded.gross_profit,
                    net_profit=excluded.net_profit,exit_reason=excluded.exit_reason,
                    broker_sl_attached=excluded.broker_sl_attached,
                    close_order=excluded.close_order,close_deal=excluded.close_deal""",
                    (
                        ticket,
                        signal["event_id"],
                        direction,
                        source_direction,
                        strategy,
                        float(opened.volume),
                        _normalized_broker_time(opened.time, timestamp_offset_seconds),
                        None
                        if closed is None
                        else _normalized_broker_time(closed.time, timestamp_offset_seconds),
                        requested_entry,
                        signal["requested_sl"],
                        requested_tp,
                        actual_entry,
                        actual_exit,
                        signal["bid"],
                        signal["ask"],
                        signal["spread"],
                        entry_slippage,
                        exit_slippage,
                        commission,
                        swap,
                        fee,
                        gross,
                        net,
                        exit_reason,
                        int(sl_attached),
                        int(opened.order),
                        None if closed is None else int(closed.order),
                        int(opened.ticket),
                        None if closed is None else int(closed.ticket),
                    ),
                )
                if net is not None:
                    db.execute(
                        """UPDATE micro_trades SET
                        mfe=CASE WHEN mfe IS NULL OR ?>mfe THEN ? ELSE mfe END,
                        mae=CASE WHEN mae IS NULL OR ?<mae THEN ? ELSE mae END
                        WHERE position_id=?""",
                        (net, net, net, net, ticket),
                    )
            reconciled += 1
        return reconciled

    def summary(self, *, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        today = now.astimezone(PKT).date().isoformat()
        with self.connect() as db:
            trades = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM micro_trades WHERE closed_at IS NOT NULL ORDER BY closed_at"
                )
            ]
            skips = [
                dict(row)
                for row in db.execute(
                    """SELECT reason,direction,count,last_at FROM micro_skip_counts
                    WHERE day_key=? ORDER BY count DESC""",
                    (today,),
                )
            ]
            quality_observations = [
                dict(row)
                for row in db.execute(
                    """SELECT reason,direction,count,last_at
                    FROM micro_quality_observations WHERE day_key=?
                    ORDER BY count DESC""",
                    (today,),
                )
            ]
            runtime = db.execute(
                "SELECT updated_at,payload_json FROM micro_runtime WHERE singleton=1"
            ).fetchone()
            strategy_counts = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM micro_strategy_counts WHERE day_key=? ORDER BY strategy",
                    (today,),
                )
            ]
            strategy_rejections = [
                dict(row)
                for row in db.execute(
                    """SELECT strategy,reason,count,last_at FROM micro_strategy_rejections
                    WHERE day_key=? ORDER BY count DESC""",
                    (today,),
                )
            ]
            shadow_candidates = [
                dict(row)
                for row in db.execute(
                    """SELECT candidate_id,strategy,strategy_version,created_at,expires_at,
                    direction,status,entry,stop,target,reason,context_json
                    FROM micro_shadow_candidates ORDER BY created_at DESC LIMIT 40"""
                )
            ]
            shadow_trades = [
                dict(row)
                for row in db.execute(
                    """SELECT * FROM micro_shadow_trades
                    ORDER BY opened_at DESC"""
                )
            ]
            exit_experiments = [
                dict(row)
                for row in db.execute(
                    """SELECT * FROM micro_exit_experiments
                    WHERE status='CLOSED' ORDER BY opened_at"""
                )
            ]
            milestone_counts = dict(db.execute("""SELECT COUNT(*) AS tracked,
                COUNT(reached_2_at) AS reached_2, COUNT(reached_4_at) AS reached_4,
                COUNT(reached_6_at) AS reached_6 FROM micro_ema20_milestones""").fetchone())
            milestone_recent = [dict(row) for row in db.execute("""
                SELECT m.candidate_id, m.peak_profit, m.reached_2_at, m.reached_4_at,
                m.reached_6_at, m.finished_at, t.opened_at, t.direction, t.pnl, t.exit_reason
                FROM micro_ema20_milestones m JOIN micro_shadow_trades t USING(candidate_id)
                ORDER BY t.opened_at DESC LIMIT 12""")]
        for item in shadow_candidates:
            item["context"] = json.loads(str(item.pop("context_json") or "{}"))
        overall = _performance(trades)
        by_direction = {
            direction: _performance([row for row in trades if row["direction"] == direction])
            for direction in ("BUY", "SELL")
        }
        by_execution_strategy = {
            strategy: _performance([row for row in trades if row.get("strategy") == strategy])
            for strategy in sorted({str(row.get("strategy")) for row in trades})
        }
        broker_session_performance = _broker_session_performance(trades)
        runtime_payload = None if runtime is None else json.loads(str(runtime["payload_json"]))
        shadow_performance = {
            strategy: _shadow_performance(
                [
                    row
                    for row in shadow_trades
                    if row["strategy"] == strategy and row["status"] == "CLOSED"
                ]
            )
            for strategy in sorted({str(row["strategy"]) for row in shadow_trades})
        }
        shadow_session_performance = _shadow_session_performance(shadow_trades)
        session_candidate_counts = _session_candidate_counts(shadow_candidates)
        exit_experiment_performance = {
            variant: _shadow_performance(
                [row for row in exit_experiments if row["variant"] == variant]
            )
            for variant in sorted({str(row["variant"]) for row in exit_experiments})
        }
        last_update = None if runtime is None else str(runtime["updated_at"])
        active = False
        if last_update is not None:
            elapsed = now - datetime.fromisoformat(last_update).astimezone(UTC)
            # Tick monitors heartbeat every two seconds; closed-candle monitors
            # deliberately poll less often.  Thirty seconds keeps both visible
            # without treating a stopped process as live for long.
            active = elapsed <= timedelta(seconds=30)
        return {
            "mode": "XM_DEMO_MICRO_SCALPER",
            "experimental": True,
            "performance": overall,
            "by_direction": by_direction,
            "by_execution_strategy": by_execution_strategy,
            "broker_session_performance": broker_session_performance,
            "recent_trades": list(reversed(trades[-20:])),
            "today_skip_counts": skips,
            "today_quality_observations": quality_observations,
            "runtime_active": active,
            "last_update": last_update,
            "runtime": runtime_payload,
            "strategy_counts": strategy_counts,
            "strategy_rejections": strategy_rejections,
            "shadow_candidates": shadow_candidates,
            "shadow_trades": shadow_trades[:30],
            "shadow_performance": shadow_performance,
            "ema20_profit_milestones": {**milestone_counts, "recent": milestone_recent},
            "shadow_session_performance": shadow_session_performance,
            "session_candidate_counts": session_candidate_counts,
            "exit_experiment_performance": exit_experiment_performance,
        }


def _evidence_status(metrics: dict[str, Any]) -> str:
    trades = int(metrics.get("trades") or 0)
    return "INCONCLUSIVE" if trades < 30 else "RESEARCH_ONLY"


def _broker_session_performance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for session in SESSION_ORDER:
        selected = [
            row
            for row in rows
            if row.get("opened_at") and pkt_session(str(row["opened_at"])) == session
        ]
        overall = _performance(selected)
        overall["status"] = _evidence_status(overall)
        by_direction: dict[str, Any] = {}
        for direction in ("BUY", "SELL"):
            metrics = _performance(
                [row for row in selected if str(row.get("direction")) == direction]
            )
            metrics["status"] = _evidence_status(metrics)
            by_direction[direction] = metrics
        by_strategy: dict[str, Any] = {}
        for strategy in sorted({str(row.get("strategy") or "UNKNOWN") for row in selected}):
            metrics = _performance(
                [row for row in selected if str(row.get("strategy") or "UNKNOWN") == strategy]
            )
            metrics["status"] = _evidence_status(metrics)
            by_strategy[strategy] = metrics
        result[session] = {
            "label": {
                "MORNING": "07:00–11:00 PKT",
                "AFTERNOON": "13:00–17:00 PKT",
                "EVENING": "18:00–22:00 PKT",
                "OUTSIDE": "Outside research windows",
            }[session],
            "overall": overall,
            "by_direction": by_direction,
            "by_strategy": by_strategy,
        }
    return result


def _shadow_session_performance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    closed = [row for row in rows if row.get("status") == "CLOSED"]
    for session in SESSION_ORDER:
        selected = [
            row
            for row in closed
            if row.get("opened_at") and pkt_session(str(row["opened_at"])) == session
        ]
        strategies: dict[str, Any] = {}
        for strategy in sorted({str(row["strategy"]) for row in selected}):
            by_direction: dict[str, Any] = {}
            for direction in ("BUY", "SELL"):
                metrics = _shadow_performance(
                    [
                        row
                        for row in selected
                        if row["strategy"] == strategy and row["direction"] == direction
                    ]
                )
                metrics["status"] = _evidence_status(metrics)
                by_direction[direction] = metrics
            overall = _shadow_performance([row for row in selected if row["strategy"] == strategy])
            overall["status"] = _evidence_status(overall)
            strategies[strategy] = {"overall": overall, "by_direction": by_direction}
        result[session] = strategies
    return result


def _session_candidate_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for session in SESSION_ORDER:
        selected = [
            row
            for row in rows
            if row.get("created_at") and pkt_session(str(row["created_at"])) == session
        ]
        result[session] = {
            "detected": len(selected),
            "qualified": sum(row.get("status") == "QUALIFIED" for row in selected),
            "expired": sum(row.get("status") == "EXPIRED" for row in selected),
            "rejected": sum(row.get("status") == "REJECTED" for row in selected),
        }
    return result


def _performance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(row["net_profit"]) for row in rows if row.get("net_profit") is not None]
    wins = [value for value in values if value > 0]
    losses = [value for value in values if value < 0]
    breakeven = [value for value in values if value == 0]
    commissions = [float(row.get("commission") or 0.0) for row in rows]
    swaps = [float(row.get("swap") or 0.0) for row in rows]
    fees = [float(row.get("fee") or 0.0) for row in rows]
    entry_slippage = [
        float(row["entry_slippage"]) for row in rows if row.get("entry_slippage") is not None
    ]
    exit_slippage = [
        float(row["exit_slippage"]) for row in rows if row.get("exit_slippage") is not None
    ]
    mfe = [float(row["mfe"]) for row in rows if row.get("mfe") is not None]
    mae = [float(row["mae"]) for row in rows if row.get("mae") is not None]
    holding_seconds: list[float] = []
    for row in rows:
        if row.get("opened_at") is None or row.get("closed_at") is None:
            continue
        opened_at = datetime.fromisoformat(str(row["opened_at"])).astimezone(UTC)
        closed_at = datetime.fromisoformat(str(row["closed_at"])).astimezone(UTC)
        holding_seconds.append(max(0.0, (closed_at - opened_at).total_seconds()))
    exit_reasons = Counter(str(row.get("exit_reason") or "UNKNOWN") for row in rows)
    equity = 0.0
    peak = 0.0
    drawdown = 0.0
    consecutive_losses = 0
    maximum_consecutive_losses = 0
    for value in values:
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
        consecutive_losses = consecutive_losses + 1 if value < 0 else 0
        maximum_consecutive_losses = max(maximum_consecutive_losses, consecutive_losses)
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    return {
        "trades": len(values),
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": len(breakeven),
        "win_rate": None if not values else len(wins) / len(values),
        "gross_profit": round(gross_profit, 4),
        "gross_loss": round(gross_loss, 4),
        "net_profit": round(sum(values), 4),
        "average_win": None if not wins else round(sum(wins) / len(wins), 4),
        "average_loss": None if not losses else round(sum(losses) / len(losses), 4),
        "profit_factor": None if gross_loss == 0 else round(gross_profit / gross_loss, 4),
        "expectancy": None if not values else round(sum(values) / len(values), 4),
        "maximum_drawdown": round(drawdown, 4),
        "maximum_consecutive_losses": maximum_consecutive_losses,
        "all_stops_attached": all(bool(row["broker_sl_attached"]) for row in rows),
        "total_commission": round(sum(commissions), 4),
        "total_swap": round(sum(swaps), 4),
        "total_fee": round(sum(fees), 4),
        "average_entry_slippage": (
            None if not entry_slippage else round(sum(entry_slippage) / len(entry_slippage), 5)
        ),
        "average_exit_slippage": (
            None if not exit_slippage else round(sum(exit_slippage) / len(exit_slippage), 5)
        ),
        "average_holding_seconds": (
            None if not holding_seconds else round(sum(holding_seconds) / len(holding_seconds), 2)
        ),
        "average_mfe": None if not mfe else round(sum(mfe) / len(mfe), 4),
        "average_mae": None if not mae else round(sum(mae) / len(mae), 4),
        "exit_reasons": dict(sorted(exit_reasons.items())),
    }


def _shadow_performance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    chronological = [row for row in reversed(rows) if row.get("pnl") is not None]
    raw_values = [float(row["pnl"]) for row in chronological]
    values: list[float] = []
    for row, raw in zip(chronological, raw_values, strict=True):
        adjusted = raw
        if row.get("exit_reason") == "TARGET" and raw > 0 and row.get("exit_price") is not None:
            target_move = abs(float(row["target"]) - float(row["entry"]))
            actual_move = abs(float(row["exit_price"]) - float(row["entry"]))
            if actual_move > target_move > 0:
                adjusted = raw * target_move / actual_move
        values.append(adjusted)
    wins = [value for value in values if value > 0]
    losses = [value for value in values if value < 0]
    equity = peak = drawdown = 0.0
    for value in values:
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    gross_profit, gross_loss = sum(wins), abs(sum(losses))
    return {
        "trades": len(values),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": None if not values else len(wins) / len(values),
        "net_profit": round(sum(values), 4),
        "raw_net_profit": round(sum(raw_values), 4),
        "target_overshoot_adjustment": round(sum(values) - sum(raw_values), 4),
        "profit_factor": None if gross_loss == 0 else round(gross_profit / gross_loss, 4),
        "expectancy": None if not values else round(sum(values) / len(values), 4),
        "maximum_drawdown": round(drawdown, 4),
    }


def finite_quote_time(time_msc: int, offset_seconds: int) -> datetime:
    value = datetime.fromtimestamp(time_msc / 1000 - offset_seconds, UTC)
    if not math.isfinite(value.timestamp()):
        raise ValueError("invalid normalized quote timestamp")
    return value
