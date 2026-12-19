"""Per-setup research outcomes, independent of the pooled virtual portfolio."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.tick_coverage import Coverage, read_complete_ticks
from goldbot.domain import SymbolSpec
from goldbot.experimental.shadow_watch import record_poll
from goldbot.phase5.strategies import EMACrossoverStrategy

# Strategies whose name ends with this suffix are shadow-traded with a 1R trailing stop.
TRAIL_SUFFIX = "_trail"

# Monitor cycles to wait for ticks that MT5 has not supplied. A stretch with no bars either is
# then accepted as a market closure; a stretch that has bars ends the setup as DATA_GAP.
CLOSURE_RETRIES = 5
TICK_RETRIES = 15
# Ticks stamped just before a poll can arrive just after it. Later than this is a backfill.
LATE_TICKS = timedelta(seconds=10)
PORTFOLIO_BE075_SUFFIX = "_be075"
PORTFOLIO_BE075_TRIGGER_R = 0.75
PORTFOLIO_BE075_LOCK_USD = 0.10
PORTFOLIO_BE075_FEED_BASES = {
    "m5_opening_range_breakout",
    "m15_momentum_optional_h1",
}


@dataclass
class ShadowSetup:
    entry: float
    stop: float
    target: float
    direction: str
    tolerance: float
    max_spread: float
    expiry: str
    signal_at: str
    volume: float
    tick_size: float
    tick_value_profit: float
    tick_value_loss: float
    currency: str
    breakeven_distance: float = 0.0
    breakeven_trigger_r: float = 0.0
    breakeven_lock_distance: float = 0.0
    # Shadow-only trailing stop: once price has moved ``trail_distance`` in favour, the stop
    # follows the best price at that distance. 0 disables it.
    trail_distance: float = 0.0
    best_move: float = 0.0
    risk: float = 0.0
    status: str = "WAITING"
    entry_at: str | None = None
    entry_price: float | None = None
    entry_delay_seconds: float | None = None
    breakeven: bool = False
    last_mark_at: str | None = None
    last_mark: float | None = None
    closed_at: str | None = None
    exit_price: float | None = None
    pnl: float | None = None
    pnl_r: float | None = None
    tick_retries: int = 0
    recovered: bool = False  # entry found by backfill, so it stays shadow-only

    def observe(self, stamp: str, bid: float, ask: float) -> None:
        buy = self.direction == "BUY"
        sign = 1 if buy else -1
        entry_quote, mark = (ask, bid) if buy else (bid, ask)
        stop_hit = sign * (mark - self.stop) <= 0
        target_hit = sign * (mark - self.target) >= 0
        if self.entry_price is None:
            if stop_hit or target_hit:
                self.close("INVALIDATED", stamp, None)
                return
            gap = sign * (self.entry - entry_quote)
            if not (0 <= gap <= self.tolerance and ask - bid <= self.max_spread):
                return
            self.entry_at = stamp
            self.entry_price = entry_quote
            self.risk = abs(entry_quote - self.stop)
            self.entry_delay_seconds = (
                datetime.fromisoformat(stamp) - datetime.fromisoformat(self.signal_at)
            ).total_seconds()
            self.status = "OPEN"
        self.last_mark_at, self.last_mark = stamp, mark
        moved = sign * (mark - self.entry_price)
        if target_hit:
            self.close("TP", stamp, mark)
        elif stop_hit or (
            self.breakeven and self.breakeven_lock_distance <= 0 and moved <= 0
        ):
            if self.trail_distance > 0 and self.best_move >= self.trail_distance:
                status = "TRAILING_STOP"
            else:
                status = "BREAKEVEN_STOP" if self.breakeven else "SL"
            self.close(status, stamp, mark)
        else:
            trigger = (
                self.breakeven_trigger_r * self.risk
                if self.breakeven_trigger_r > 0 else self.breakeven_distance
            )
            if not self.breakeven and 0 < trigger <= moved:
                self.breakeven = True
                if self.breakeven_lock_distance > 0:
                    self.stop = self.entry_price + sign * self.breakeven_lock_distance
            if self.trail_distance > 0:
                self.best_move = max(self.best_move, moved)
                if self.best_move >= self.trail_distance:
                    level = self.entry_price + sign * (self.best_move - self.trail_distance)
                    if sign * (level - self.stop) > 0:
                        self.stop = level

    def close(self, status: str, stamp: str, mark: float | None) -> None:
        self.status, self.closed_at, self.exit_price = status, stamp, mark
        if self.entry_price is None or mark is None:
            return
        change = mark - self.entry_price if self.direction == "BUY" else self.entry_price - mark
        self.pnl_r = round(change / (self.risk or abs(self.entry_price - self.stop)), 4)
        self.pnl = self.cash_pnl(mark)

    def cash_pnl(self, mark: float | None) -> float | None:
        if self.entry_price is None or mark is None:
            return None
        change = mark - self.entry_price if self.direction == "BUY" else self.entry_price - mark
        value = self.tick_value_profit if change >= 0 else self.tick_value_loss
        if self.currency and self.tick_size > 0 and value > 0:
            return round(change / self.tick_size * value * self.volume, 2)
        return None


def _stamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def portfolio_breakeven_comparison_candidates(
    signal_db: Path,
    candidates: list[dict[str, Any]],
    settings: Settings,
    spec: SymbolSpec,
    now: datetime,
) -> list[dict[str, Any]]:
    """Create forward-only, shadow-only 0.75R copies of the four portfolio candidates."""
    if not settings.portfolio_breakeven_shadow_enabled:
        return []
    signal_db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(signal_db)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS portfolio_be075_shadow_start (
            symbol TEXT PRIMARY KEY, started_at TEXT NOT NULL
        )""")
        started = _stamp(now)
        conn.execute(
            "INSERT OR IGNORE INTO portfolio_be075_shadow_start VALUES (?,?)",
            (settings.symbol, started),
        )
        started = conn.execute(
            "SELECT started_at FROM portfolio_be075_shadow_start WHERE symbol=?",
            (settings.symbol,),
        ).fetchone()[0]
    volume = settings.fixed_target_volume_lots
    tick_value = spec.tick_value_profit or spec.tick_value
    if volume <= 0 or spec.tick_size <= 0 or tick_value <= 0:
        return []
    lock_distance = PORTFOLIO_BE075_LOCK_USD * spec.tick_size / (volume * tick_value)
    allowed = set(settings.demo_portfolio_strategies) & PORTFOLIO_BE075_FEED_BASES
    copies: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("strategy_name") not in allowed:
            continue
        detected = candidate.get("detection_timestamp")
        detected_before_start = (
            not isinstance(detected, str)
            or datetime.fromisoformat(detected) < datetime.fromisoformat(started)
        )
        if detected_before_start:
            continue
        entry, stop = candidate.get("entry"), candidate.get("stop_loss")
        finite_geometry = all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in (entry, stop)
        )
        if not finite_geometry:
            continue
        copy = dict(candidate)
        copy["event_id"] = f"{candidate['event_id']}:be075"
        copy["strategy_name"] = f"{candidate['strategy_name']}{PORTFOLIO_BE075_SUFFIX}"
        copy["strategy_version"] = f"{candidate.get('strategy_version', 'unknown')}-be075"
        copy["pipeline"] = "PORTFOLIO_BE075_SHADOW"
        copy["research_only"] = True
        copy["orders_available"] = False
        copy["execution_eligible"] = False
        copy["virtual_breakeven_trigger_distance"] = None
        copy["virtual_breakeven_trigger_r"] = PORTFOLIO_BE075_TRIGGER_R
        copy["virtual_breakeven_lock_distance"] = lock_distance
        copies.append(copy)
    return copies


class ShadowSetupStore:
    def __init__(self, signal_db: Path) -> None:
        self.path = signal_db

    def register(
        self,
        candidates: list[dict[str, Any]],
        settings: Settings,
        spec: SymbolSpec,
        currency: str,
        now: datetime,
        *,
        quote: tuple[datetime, float, float] | None = None,
    ) -> None:
        rows = []
        for candidate in candidates:
            if (
                candidate["qualification_status"] != "QUALIFIED"
                or candidate["direction"] not in {"BUY", "SELL"}
                or candidate.get("historical_signal")
                or (
                    candidate["pipeline"] == "RSI_REVERSAL_SHADOW"
                    and settings.rsi_reversal_demo_enabled
                )
                or (
                    candidate["pipeline"] == "RSI_SWEEP_MSS_M5_BUY_SHADOW"
                    and settings.rsi_sweep_mss_demo_enabled
                )
                or (
                    candidate["strategy_name"] == EMACrossoverStrategy.strategy_id
                    and settings.ema_crossover_demo_enabled
                )
            ):
                continue
            signal_at = datetime.fromisoformat(candidate["detection_timestamp"])
            expiry = datetime.fromisoformat(candidate["expiry"])
            if not 0 <= (now - signal_at).total_seconds() <= settings.demo_max_signal_age_seconds:
                continue
            if expiry <= now:
                continue
            entry, stop, target = (candidate[k] for k in ("entry", "stop_loss", "take_profit"))
            if not all(
                isinstance(price, (float, int)) and math.isfinite(price)
                for price in (entry, stop, target)
            ):
                continue
            buy = candidate["direction"] == "BUY"
            if not (0 < stop < entry < target if buy else 0 < target < entry < stop):
                continue
            setup = ShadowSetup(
                entry=entry,
                stop=stop,
                target=target,
                direction=candidate["direction"],
                tolerance=min(
                    settings.demo_max_entry_gap_usd,
                    settings.demo_max_entry_gap_r * abs(entry - stop),
                ),
                max_spread=settings.max_spread_points * spec.point,
                expiry=_stamp(expiry),
                signal_at=_stamp(signal_at),
                volume=settings.fixed_target_volume_lots,
                tick_size=spec.tick_size,
                tick_value_profit=spec.tick_value_profit or spec.tick_value,
                tick_value_loss=spec.tick_value_loss or spec.tick_value,
                currency=currency,
                breakeven_distance=candidate.get("virtual_breakeven_trigger_distance") or 0.0,
                breakeven_trigger_r=candidate.get("virtual_breakeven_trigger_r") or 0.0,
                breakeven_lock_distance=(
                    candidate.get("virtual_breakeven_lock_distance") or 0.0
                ),
                trail_distance=(
                    abs(entry - stop) if str(candidate["strategy_name"]).endswith(TRAIL_SUFFIX)
                    else 0.0
                ),
            )
            if quote:
                stamp, bid, ask = quote
                if signal_at <= stamp <= now and 0 < bid <= ask < math.inf:
                    setup.observe(_stamp(stamp), bid, ask)
            rows.append((
                candidate["event_id"], _stamp(now), setup.expiry,
                json.dumps(candidate), json.dumps(asdict(setup)), setup.closed_at,
            ))
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS setup_shadow_outcomes (
                    event_id TEXT PRIMARY KEY,
                    cursor_at TEXT NOT NULL,
                    expiry TEXT NOT NULL,
                    candidate TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    closed_at TEXT
                )
            """)
            conn.executemany("""
                INSERT OR IGNORE INTO setup_shadow_outcomes
                    (event_id, cursor_at, expiry, candidate, outcome, closed_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, rows)

    def advance(
        self, gateway: ReadOnlyMT5Gateway, symbol: str, now: datetime, *, poll_seconds: int = 60,
    ) -> None:
        """Replay new ticks, never moving past a stretch whose ticks are not complete."""
        if not self.path.exists():
            return
        with closing(sqlite3.connect(self.path)) as conn, conn:
            if not self._exists(conn):
                return
            previous_poll = record_poll(conn, symbol, now, poll_seconds)
            pending = [
                (event_id, cursor, ShadowSetup(**json.loads(payload)))
                for event_id, cursor, payload in conn.execute("""
                    SELECT event_id, cursor_at, outcome FROM setup_shadow_outcomes
                    WHERE closed_at IS NULL ORDER BY cursor_at
                """)
            ]
            # Oldest first. Setups waiting for missing ticks do not hold back newer ones.
            for oldest in dict.fromkeys(cursor for _, cursor, _ in pending):
                start = datetime.fromisoformat(oldest)
                if start >= now:
                    return
                waiting = [row for row in pending if row[1] == oldest]
                window = read_complete_ticks(
                    gateway, symbol, start, min(now, start + timedelta(hours=1)), now,
                    accept_unusual_gap=all(
                        setup.tick_retries >= CLOSURE_RETRIES for _, _, setup in waiting
                    ),
                )
                if window.coverage in (Coverage.READY, Coverage.WAITING):
                    break
                for event_id, cursor, setup in waiting:
                    setup.tick_retries += 1
                    if (
                        window.coverage is Coverage.TICKS_MISSING
                        and setup.tick_retries >= TICK_RETRIES
                    ):
                        setup.close("DATA_GAP", cursor, None)
                    self._save(conn, event_id, cursor, cursor, setup)
            else:
                return
            if window.coverage is Coverage.WAITING:
                return
            ticks = [(_stamp(at), bid, ask) for at, bid, ask in window.ticks]
            cutoff = _stamp(window.through)
            for event_id, cursor, setup in pending:
                # Older setups still waiting for missing ticks must not skip ahead.
                if not oldest <= cursor < cutoff:
                    continue
                setup.tick_retries = 0
                was_waiting = setup.entry_at is None
                window_end = min(setup.expiry, cutoff)
                for stamp, bid, ask in ticks:
                    if stamp > window_end:
                        break
                    if stamp > cursor:
                        setup.observe(stamp, bid, ask)
                        if setup.closed_at:
                            break
                if was_waiting and setup.entry_at is not None and previous_poll is not None:
                    filled = datetime.fromisoformat(setup.entry_at)
                    setup.recovered = filled < previous_poll - LATE_TICKS
                if cutoff >= setup.expiry and not setup.closed_at:
                    status = "EXPIRED_NO_ENTRY" if setup.entry_at is None else "EXPIRED"
                    setup.close(status, setup.expiry, setup.last_mark)
                self._save(conn, event_id, cursor, cutoff, setup)

    @staticmethod
    def _save(
        conn: sqlite3.Connection, event_id: str, cursor: str, cutoff: str, setup: ShadowSetup,
    ) -> None:
        conn.execute("""
            UPDATE setup_shadow_outcomes SET cursor_at = ?, outcome = ?, closed_at = ?
            WHERE event_id = ? AND cursor_at = ? AND closed_at IS NULL
        """, (cutoff, json.dumps(asdict(setup)), setup.closed_at, event_id, cursor))

    def dashboard_records(self, now: datetime, limit: int) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(self.path)) as conn:
            if not self._exists(conn):
                return []
            rows = conn.execute("""
                SELECT candidate, outcome FROM setup_shadow_outcomes
                WHERE closed_at IS NULL OR MAX(closed_at, expiry) >= ?
                ORDER BY closed_at IS NOT NULL, expiry DESC, event_id LIMIT ?
            """, (_stamp(now - timedelta(hours=24)), limit)).fetchall()
        return [
            {**json.loads(candidate), "shadow_outcome": json.loads(outcome)}
            for candidate, outcome in rows
        ]

    def closed_performance(self, start: datetime, now: datetime) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            if not self._exists(conn):
                return {}
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                WITH closed AS (
                    SELECT json_extract(candidate,'$.strategy_name') AS strategy,
                           json_extract(outcome,'$.pnl') AS pnl
                    FROM setup_shadow_outcomes WHERE closed_at BETWEEN ? AND ?
                )
                SELECT strategy, COUNT(*) AS trades, ROUND(SUM(pnl),2) AS net_pnl
                FROM closed WHERE strategy IS NOT NULL AND pnl IS NOT NULL GROUP BY strategy
            """, (_stamp(start), _stamp(now)))
            return {
                row["strategy"]: {"trades": row["trades"], "net_pnl": row["net_pnl"]}
                for row in rows
            }

    def recent_trades(self, now: datetime, limit: int = 12) -> dict[str, list[dict[str, Any]]]:
        if not self.path.exists():
            return {}
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            if not self._exists(conn):
                return {}
            rows = conn.execute("""
                WITH fills AS (
                    SELECT event_id, json_extract(candidate,'$.strategy_name') AS strategy,
                           json_extract(outcome,'$.entry_at') AS opened, outcome, closed_at
                    FROM setup_shadow_outcomes
                    WHERE closed_at IS NULL OR closed_at >= ?
                ), ranked AS (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY strategy ORDER BY closed_at IS NOT NULL, opened DESC, event_id
                    ) AS position
                    FROM fills WHERE opened IS NOT NULL AND strategy IS NOT NULL
                )
                SELECT strategy,event_id,outcome FROM ranked
                WHERE position<=? ORDER BY strategy,position
            """, (_stamp(now - timedelta(days=7)), limit))
            result: dict[str, list[dict[str, Any]]] = {}
            for strategy, event_id, raw in rows:
                trade = ShadowSetup(**json.loads(raw))
                result.setdefault(strategy, []).append({
                    "id": event_id, "opened_at": trade.entry_at, "side": trade.direction,
                    "entry": trade.entry_price, "target": trade.target,
                    "stop": trade.entry_price if trade.breakeven else trade.stop,
                    "status": trade.status,
                    "pnl": trade.cash_pnl(trade.last_mark) if trade.status == "OPEN" else trade.pnl,
                })
            return result

    @staticmethod
    def _exists(conn: sqlite3.Connection) -> bool:
        return conn.execute("""
            SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'setup_shadow_outcomes'
        """).fetchone() is not None
