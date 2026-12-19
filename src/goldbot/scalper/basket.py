from __future__ import annotations

import json
import math
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from goldbot.domain import SymbolSpec


@dataclass(frozen=True)
class BasketRules:
    fixed_lot: float = 0.01
    maximum_legs: int = 3
    profit_target_usd: float = 6.0
    profit_lock_trigger_usd: float = 4.0
    profit_retrace_usd: float = 1.5
    maximum_loss_usd: float = 10.0
    maximum_hold_minutes: int = 30
    add_step_usd: float = 0.75
    candidate_max_age_seconds: int = 90
    cooldown_minutes: int = 10
    maximum_daily_baskets: int = 6
    maximum_daily_loss_usd: float = 20.0

    def __post_init__(self) -> None:
        if self.fixed_lot != 0.01:
            raise ValueError("basket scalper is restricted to fixed 0.01-lot legs")
        if not 1 <= self.maximum_legs <= 3:
            raise ValueError("basket scalper supports one to three legs")
        if self.profit_lock_trigger_usd >= self.profit_target_usd:
            raise ValueError("profit lock must activate below the final target")
        if self.profit_retrace_usd <= 0 or self.maximum_loss_usd <= 0:
            raise ValueError("basket risk limits must be positive")
        if self.candidate_max_age_seconds <= 0 or self.cooldown_minutes < 0:
            raise ValueError("basket timing limits are invalid")
        if self.maximum_daily_baskets <= 0 or self.maximum_daily_loss_usd <= 0:
            raise ValueError("basket daily limits must be positive")


class BasketPaperLedger:
    """Persistent tick-driven basket simulation; contains no MT5 order functions."""

    def __init__(self, path: Path, rules: BasketRules) -> None:
        self.path = path
        self.rules = rules
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS baskets (
                basket_id TEXT PRIMARY KEY, setup_id TEXT NOT NULL,
                strategy_name TEXT NOT NULL, direction TEXT NOT NULL,
                status TEXT NOT NULL, opened_at TEXT NOT NULL, closed_at TEXT,
                peak_pnl REAL NOT NULL DEFAULT 0, realized_pnl REAL,
                close_reason TEXT)"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS basket_legs (
                leg_id INTEGER PRIMARY KEY AUTOINCREMENT, basket_id TEXT NOT NULL,
                entry REAL NOT NULL, volume REAL NOT NULL, stop REAL NOT NULL,
                target REAL NOT NULL, opened_at TEXT NOT NULL,
                FOREIGN KEY(basket_id) REFERENCES baskets(basket_id))"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS basket_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, basket_id TEXT NOT NULL,
                created_at TEXT NOT NULL, event_type TEXT NOT NULL,
                details_json TEXT NOT NULL)"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS basket_runtime (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                updated_at TEXT NOT NULL, payload_json TEXT NOT NULL)"""
            )

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA busy_timeout=10000")
        connection.row_factory = sqlite3.Row
        return connection

    def update(
        self,
        candidates: list[dict[str, Any]],
        *,
        bid: float,
        ask: float,
        point: float,
        max_spread_points: int,
        spec: SymbolSpec,
        now: datetime,
    ) -> dict[str, Any]:
        if now.tzinfo is None:
            raise ValueError("basket timestamp must be timezone-aware")
        if not all(math.isfinite(value) and value > 0 for value in (bid, ask, point)):
            raise ValueError("invalid basket quote")
        spread_points = (ask - bid) / point
        if ask < bid or spread_points > max_spread_points:
            return self.summary(bid=bid, ask=ask, spec=spec, action="SPREAD_BLOCKED")
        if not self._valid_spec(spec):
            raise ValueError("invalid broker tick-value specification")

        stamp = now.astimezone(UTC)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            basket = db.execute(
                "SELECT * FROM baskets WHERE status='OPEN' ORDER BY opened_at LIMIT 1"
            ).fetchone()
            action = "NO_ACTION"
            if basket is not None:
                legs = db.execute(
                    "SELECT * FROM basket_legs WHERE basket_id=? ORDER BY leg_id",
                    (basket["basket_id"],),
                ).fetchall()
                pnl = self._pnl(legs, str(basket["direction"]), bid, ask, spec)
                peak = max(float(basket["peak_pnl"]), pnl)
                db.execute(
                    "UPDATE baskets SET peak_pnl=? WHERE basket_id=?",
                    (peak, basket["basket_id"]),
                )
                reason = self._close_reason(basket, legs, pnl, peak, bid, ask, stamp)
                if reason is not None:
                    db.execute(
                        """UPDATE baskets SET status='CLOSED',closed_at=?,
                        realized_pnl=?,close_reason=? WHERE basket_id=?""",
                        (stamp.isoformat(), pnl, reason, basket["basket_id"]),
                    )
                    self._event(db, str(basket["basket_id"]), stamp, reason, {"pnl": pnl})
                    action = reason
                elif len(legs) < self.rules.maximum_legs:
                    candidate = self._candidate(
                        candidates,
                        now=stamp,
                        setup_id=str(basket["setup_id"]),
                    )
                    if candidate is not None and self._can_add(
                        legs, str(basket["direction"]), bid, ask, pnl
                    ):
                        self._insert_leg(db, str(basket["basket_id"]), candidate, bid, ask, stamp)
                        self._event(
                            db,
                            str(basket["basket_id"]),
                            stamp,
                            "LEG_ADDED",
                            {"leg_number": len(legs) + 1, "pnl_before_add": pnl},
                        )
                        action = "LEG_ADDED"
            else:
                used_setups = {
                    str(row[0]) for row in db.execute("SELECT setup_id FROM baskets").fetchall()
                }
                candidate = self._candidate(candidates, now=stamp, used_setups=used_setups)
                if candidate is not None:
                    entry_gate = self._entry_gate(db, stamp)
                    if entry_gate is not None:
                        action = entry_gate
                    else:
                        basket_id = uuid.uuid4().hex
                        setup_id = self._setup_id(candidate)
                        db.execute(
                            """INSERT INTO baskets (
                            basket_id,setup_id,strategy_name,direction,status,opened_at,peak_pnl
                            ) VALUES (?,?,?,?,?,?,0)""",
                            (
                                basket_id,
                                setup_id,
                                str(candidate.get("strategy_name") or "UNKNOWN"),
                                str(candidate["direction"]),
                                "OPEN",
                                stamp.isoformat(),
                            ),
                        )
                        self._insert_leg(db, basket_id, candidate, bid, ask, stamp)
                        self._event(db, basket_id, stamp, "BASKET_OPENED", {"setup_id": setup_id})
                        action = "BASKET_OPENED"
        result = self.summary(bid=bid, ask=ask, spec=spec, action=action)
        result["runtime_active"] = True
        result["last_cycle_at"] = stamp.isoformat()
        self._record_runtime(result, stamp)
        return result

    def summary(
        self,
        *,
        bid: float | None = None,
        ask: float | None = None,
        spec: SymbolSpec | None = None,
        action: str = "READ_ONLY",
    ) -> dict[str, Any]:
        with self.connect() as db:
            basket = db.execute(
                "SELECT * FROM baskets WHERE status='OPEN' ORDER BY opened_at LIMIT 1"
            ).fetchone()
            closed = db.execute(
                """SELECT COUNT(*) trades,COALESCE(SUM(realized_pnl),0) pnl,
                COALESCE(SUM(realized_pnl>0),0) wins FROM baskets WHERE status='CLOSED'"""
            ).fetchone()
            runtime = db.execute(
                "SELECT updated_at,payload_json FROM basket_runtime WHERE singleton=1"
            ).fetchone()
            active: dict[str, Any] | None = None
            if basket is not None:
                legs = db.execute(
                    "SELECT * FROM basket_legs WHERE basket_id=? ORDER BY leg_id",
                    (basket["basket_id"],),
                ).fetchall()
                unrealized = (
                    self._pnl(legs, str(basket["direction"]), bid, ask, spec)
                    if bid is not None and ask is not None and spec is not None
                    else None
                )
                active = {
                    "basket_id": basket["basket_id"],
                    "setup_id": basket["setup_id"],
                    "strategy_name": basket["strategy_name"],
                    "direction": basket["direction"],
                    "opened_at": basket["opened_at"],
                    "legs": len(legs),
                    "volume_lots": round(sum(float(leg["volume"]) for leg in legs), 2),
                    "peak_pnl": round(float(basket["peak_pnl"]), 2),
                    "unrealized_pnl": None if unrealized is None else round(unrealized, 2),
                }
        trades = int(closed["trades"])
        result: dict[str, Any] = {
            "mode": "BASKET_SCALPER_PAPER_ONLY",
            "orders_available": False,
            "action": action,
            "active": active,
            "closed_baskets": trades,
            "realized_pnl": round(float(closed["pnl"]), 2),
            "win_rate": round(float(closed["wins"]) / trades, 4) if trades else None,
            "rules": {
                "fixed_lot": self.rules.fixed_lot,
                "maximum_legs": self.rules.maximum_legs,
                "profit_target_usd": self.rules.profit_target_usd,
                "maximum_loss_usd": self.rules.maximum_loss_usd,
                "candidate_timeframe": "M5",
                "candidate_max_age_seconds": self.rules.candidate_max_age_seconds,
                "cooldown_minutes": self.rules.cooldown_minutes,
                "maximum_daily_baskets": self.rules.maximum_daily_baskets,
                "maximum_daily_loss_usd": self.rules.maximum_daily_loss_usd,
                "duplicate_setup_reentry": False,
                "no_adding_to_losers": True,
                "martingale": False,
            },
        }
        if runtime is not None:
            updated = datetime.fromisoformat(str(runtime["updated_at"])).astimezone(UTC)
            previous = json.loads(str(runtime["payload_json"]))
            result["last_cycle_at"] = updated.isoformat()
            result["last_action"] = previous.get("action")
            result["runtime_active"] = datetime.now(UTC) - updated <= timedelta(seconds=15)
            if bid is None and active is not None:
                previous_active = previous.get("active")
                if (
                    isinstance(previous_active, dict)
                    and previous_active.get("basket_id") == active["basket_id"]
                ):
                    active["unrealized_pnl"] = previous_active.get("unrealized_pnl")
        else:
            result.update({"runtime_active": False, "last_cycle_at": None, "last_action": None})
        return result

    def _record_runtime(self, payload: dict[str, Any], now: datetime) -> None:
        with self.connect() as db:
            db.execute(
                """INSERT INTO basket_runtime(singleton,updated_at,payload_json)
                VALUES(1,?,?) ON CONFLICT(singleton) DO UPDATE SET
                updated_at=excluded.updated_at,payload_json=excluded.payload_json""",
                (now.isoformat(), json.dumps(payload, sort_keys=True)),
            )

    @staticmethod
    def _valid_spec(spec: SymbolSpec) -> bool:
        return spec.tick_size > 0 and spec.tick_value > 0 and spec.volume_min <= 0.01

    def _pnl(
        self,
        legs: list[sqlite3.Row],
        direction: str,
        bid: float | None,
        ask: float | None,
        spec: SymbolSpec | None,
    ) -> float:
        if bid is None or ask is None or spec is None:
            return 0.0
        mark = bid if direction == "BUY" else ask
        total = 0.0
        for leg in legs:
            movement = mark - float(leg["entry"])
            if direction == "SELL":
                movement = -movement
            total += movement / spec.tick_size * spec.tick_value * float(leg["volume"])
        return round(total, 8)

    def _close_reason(
        self,
        basket: sqlite3.Row,
        legs: list[sqlite3.Row],
        pnl: float,
        peak: float,
        bid: float,
        ask: float,
        now: datetime,
    ) -> str | None:
        direction = str(basket["direction"])
        mark = bid if direction == "BUY" else ask
        stopped = any(
            mark <= float(leg["stop"]) if direction == "BUY" else mark >= float(leg["stop"])
            for leg in legs
        )
        if stopped:
            return "PROTECTIVE_STOP"
        if pnl <= -self.rules.maximum_loss_usd:
            return "HARD_BASKET_LOSS"
        if pnl >= self.rules.profit_target_usd:
            return "PROFIT_TARGET"
        if (
            peak >= self.rules.profit_lock_trigger_usd
            and pnl <= peak - self.rules.profit_retrace_usd
        ):
            return "PROFIT_RETRACE_LOCK"
        opened = datetime.fromisoformat(str(basket["opened_at"])).astimezone(UTC)
        if now >= opened + timedelta(minutes=self.rules.maximum_hold_minutes):
            return "TIME_EXIT"
        return None

    def _can_add(
        self,
        legs: list[sqlite3.Row],
        direction: str,
        bid: float,
        ask: float,
        pnl: float,
    ) -> bool:
        if pnl <= 0:
            return False
        last_entry = float(legs[-1]["entry"])
        mark = ask if direction == "BUY" else bid
        favorable = mark - last_entry if direction == "BUY" else last_entry - mark
        return favorable >= self.rules.add_step_usd

    def _candidate(
        self,
        candidates: list[dict[str, Any]],
        *,
        now: datetime,
        setup_id: str | None = None,
        used_setups: set[str] | None = None,
    ) -> dict[str, Any] | None:
        eligible = []
        for candidate in candidates:
            if candidate.get("qualification_status") != "QUALIFIED":
                continue
            if candidate.get("execution_eligible") is False:
                continue
            if candidate.get("execution_readiness") != "RECHECK_TRIGGER":
                continue
            if candidate.get("direction") not in {"BUY", "SELL"}:
                continue
            if str(candidate.get("source_timeframe") or "").upper() != "M5":
                continue
            candidate_setup = self._setup_id(candidate)
            if not candidate_setup:
                continue
            if setup_id is not None and candidate_setup != setup_id:
                continue
            if used_setups is not None and candidate_setup in used_setups:
                continue
            detected = self._timestamp(candidate.get("detection_timestamp"))
            if detected is None:
                continue
            age = (now - detected).total_seconds()
            if age < 0 or age > self.rules.candidate_max_age_seconds:
                continue
            values = [candidate.get(name) for name in ("stop_loss", "take_profit")]
            if any(value is None or not math.isfinite(float(value)) for value in values):
                continue
            eligible.append(candidate)
        if not eligible:
            return None
        return max(eligible, key=lambda item: str(item.get("detection_timestamp") or ""))

    def _entry_gate(self, db: sqlite3.Connection, now: datetime) -> str | None:
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        daily = db.execute(
            """SELECT COUNT(*) count,COALESCE(SUM(realized_pnl),0) pnl
            FROM baskets WHERE opened_at>=?""",
            (day_start,),
        ).fetchone()
        if int(daily["count"]) >= self.rules.maximum_daily_baskets:
            return "DAILY_BASKET_LIMIT"
        if float(daily["pnl"]) <= -self.rules.maximum_daily_loss_usd:
            return "DAILY_LOSS_LIMIT"
        latest = db.execute(
            """SELECT closed_at FROM baskets WHERE closed_at IS NOT NULL
            ORDER BY closed_at DESC LIMIT 1"""
        ).fetchone()
        if latest is not None:
            closed = datetime.fromisoformat(str(latest["closed_at"])).astimezone(UTC)
            if now < closed + timedelta(minutes=self.rules.cooldown_minutes):
                return "COOLDOWN_ACTIVE"
        return None

    @staticmethod
    def _timestamp(value: object) -> datetime | None:
        try:
            stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _setup_id(candidate: dict[str, Any]) -> str:
        return str(candidate.get("setup_group_id") or candidate.get("event_id") or "")

    def _insert_leg(
        self,
        db: sqlite3.Connection,
        basket_id: str,
        candidate: dict[str, Any],
        bid: float,
        ask: float,
        now: datetime,
    ) -> None:
        direction = str(candidate["direction"])
        entry = ask if direction == "BUY" else bid
        stop = float(candidate["stop_loss"])
        target = float(candidate["take_profit"])
        valid = stop < entry < target if direction == "BUY" else target < entry < stop
        if not valid:
            raise ValueError("basket candidate has invalid stop/target geometry")
        db.execute(
            """INSERT INTO basket_legs (
            basket_id,entry,volume,stop,target,opened_at
            ) VALUES (?,?,?,?,?,?)""",
            (
                basket_id,
                entry,
                self.rules.fixed_lot,
                stop,
                target,
                now.isoformat(),
            ),
        )

    @staticmethod
    def _event(
        db: sqlite3.Connection,
        basket_id: str,
        now: datetime,
        event_type: str,
        details: dict[str, Any],
    ) -> None:
        db.execute(
            """INSERT INTO basket_events (
            basket_id,created_at,event_type,details_json
            ) VALUES (?,?,?,?)""",
            (basket_id, now.isoformat(), event_type, json.dumps(details, sort_keys=True)),
        )
