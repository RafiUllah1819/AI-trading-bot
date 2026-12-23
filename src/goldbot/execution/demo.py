"""Fail-closed MT5 demo execution of independently qualified research setups.

No execution is possible without BOTH a dedicated CLI command and a config opt-in.
Never import this module from the dashboard or read-only monitoring path.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any

from goldbot.config import Settings
from goldbot.data.quote_clock import validated_quote_age
from goldbot.domain import AccountSnapshot
from goldbot.execution.ema_demo import EMA_CROSSOVER_DEMO_MAGIC
from goldbot.execution.multi_demo import (
    MULTI_DEMO_PIPELINE,
    MULTI_DEMO_RULES,
    MULTI_DUPLICATE_WINDOW_SECONDS,
    MULTI_MIN_LIVE_REWARD_RISK,
    multi_demo_problem,
    open_stop_risk,
)
from goldbot.execution.portfolio_demo import (
    PORTFOLIO_DEMO_MAGIC,
    PORTFOLIO_DEMO_PIPELINE,
    PORTFOLIO_DEMO_SWITCH,
    PORTFOLIO_KEPT_REWARD_RISK,
    demo_portfolio_profit_pause,
)
from goldbot.execution.rsi_demo import (
    RSI_REVERSE_ATR_PIPELINE,
    RSI_REVERSE_ATR_REWARD_RISK,
    RSI_REVERSE_ATR_STRATEGY,
    RSI_REVERSE_M5_FIXED_STOP,
    RSI_REVERSE_M5_FIXED_STRATEGY,
    RSI_REVERSE_PIPELINE,
    RSI_REVERSE_STOP,
    RSI_REVERSE_TARGET,
)
from goldbot.execution.shadow_pullbacks import PULLBACK_DEMO_PIPELINE, PULLBACK_DEMO_STRATEGIES
from goldbot.execution.strategy_switches import switched_off
from goldbot.safety.demo_guard import DemoAccountGuard


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    reason: str
    candidate_id: str | None = None
    ticket: int | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "candidate_id": self.candidate_id,
            "ticket": self.ticket,
            "details": self.details,
        }


def _stamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("signal timestamp must include its UTC offset")
    return stamp.astimezone(UTC)


def _finite_positive(*values: float) -> bool:
    return all(math.isfinite(float(x)) and float(x) > 0 for x in values)


def close_demo_position(
    settings: Settings,
    *,
    position_ticket: int,
    reason: str,
    mt5: Any,
    now: datetime,
) -> ExecutionResult:
    """Close one GoldBot-owned position on the allowlisted DEMO account only."""
    if not settings.demo_auto_execution_enabled or settings.demo_unprotected_test_mode:
        return ExecutionResult("BLOCKED", "protected demo execution is required")
    account = mt5.account_info()
    snapshot = (
        None
        if account is None
        else AccountSnapshot(
            login=int(account.login),
            server=str(account.server),
            trade_mode=int(account.trade_mode),
            trade_allowed=bool(account.trade_allowed),
            trade_expert=bool(account.trade_expert),
            balance=float(account.balance),
            equity=float(account.equity),
            currency=str(account.currency),
        )
    )
    guard = DemoAccountGuard(
        settings.allowed_demo_logins, settings.allowed_demo_servers
    ).inspect_for_execution(snapshot)
    if not guard.allowed:
        return ExecutionResult("BLOCKED", "; ".join(guard.reasons))
    positions = mt5.positions_get(symbol=settings.symbol) or ()
    position = next((item for item in positions if int(item.ticket) == position_ticket), None)
    if position is None:
        return ExecutionResult("SKIPPED", "position is no longer open", ticket=position_ticket)
    if int(getattr(position, "magic", -1)) != settings.demo_magic_number:
        return ExecutionResult(
            "BLOCKED", "position is not owned by GoldBot", ticket=position_ticket
        )
    tick = mt5.symbol_info_tick(settings.symbol)
    info = mt5.symbol_info(settings.symbol)
    if tick is None or info is None:
        return ExecutionResult(
            "BLOCKED", "broker quote or symbol unavailable", ticket=position_ticket
        )
    try:
        validated_quote_age(
            int(tick.time_msc),
            now,
            settings.mt5_tick_timestamp_offset_seconds,
            max_age=settings.demo_max_tick_age_seconds,
            max_future=5,
        )
    except (TypeError, ValueError) as exc:
        return ExecutionResult(
            "BLOCKED", f"stale or invalid close quote: {exc}", ticket=position_ticket
        )
    is_buy = int(position.type) == int(mt5.ORDER_TYPE_BUY)
    price = float(tick.bid if is_buy else tick.ask)
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "position": position_ticket,
        "symbol": settings.symbol,
        "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
        "volume": float(position.volume),
        "price": round(price, int(info.digits)),
        "deviation": settings.demo_deviation_points,
        "magic": settings.demo_magic_number,
        "comment": f"GoldBot DEMO {reason}"[:31],
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    check = mt5.order_check(request)
    if check is None or int(check.retcode) != 0:
        return ExecutionResult("BLOCKED", "broker rejected close check", ticket=position_ticket)
    sent = mt5.order_send(request)
    if sent is None:
        return ExecutionResult("UNCERTAIN", "unknown close response", ticket=position_ticket)
    success = int(sent.retcode) == int(mt5.TRADE_RETCODE_DONE)
    return ExecutionResult(
        "CLOSED" if success else "REJECTED",
        reason if success else f"close retcode {int(sent.retcode)}",
        ticket=position_ticket,
        details={
            "close_price": float(getattr(sent, "price", 0.0) or price),
            "broker_order": int(getattr(sent, "order", 0) or 0),
            "broker_deal": int(getattr(sent, "deal", 0) or 0),
            "profit_before_close": float(position.profit),
        },
    )


def protect_demo_position_at_breakeven(
    settings: Settings,
    *,
    position_ticket: int,
    locked_profit_usd: float = 0.0,
    mt5: Any,
    now: datetime,
) -> ExecutionResult:
    """Advance one owned DEMO position's broker SL without removing its TP."""
    if not math.isfinite(locked_profit_usd) or locked_profit_usd < 0:
        return ExecutionResult(
            "BLOCKED", "locked profit must be finite and non-negative", ticket=position_ticket
        )
    positions = mt5.positions_get(symbol=settings.symbol) or ()
    position = next((item for item in positions if int(item.ticket) == position_ticket), None)
    if position is None:
        return ExecutionResult("SKIPPED", "position is no longer open", ticket=position_ticket)
    if int(getattr(position, "magic", -1)) != settings.demo_magic_number:
        return ExecutionResult(
            "BLOCKED", "position is not owned by GoldBot", ticket=position_ticket
        )
    entry = float(getattr(position, "price_open", 0.0) or 0.0)
    current_stop = float(getattr(position, "sl", 0.0) or 0.0)
    take_profit = float(getattr(position, "tp", 0.0) or 0.0)
    volume = float(getattr(position, "volume", 0.0) or 0.0)
    info = mt5.symbol_info(settings.symbol)
    if not _finite_positive(entry, take_profit, volume) or info is None:
        return ExecutionResult(
            "BLOCKED", "entry, volume, symbol or broker TP is unavailable", ticket=position_ticket
        )
    tick_size = float(info.trade_tick_size)
    tick_value = float(getattr(info, "trade_tick_value_profit", 0.0) or info.trade_tick_value)
    if not _finite_positive(tick_size, tick_value):
        return ExecutionResult(
            "BLOCKED", "broker tick value is unavailable", ticket=position_ticket
        )
    raw_distance = locked_profit_usd * tick_size / (volume * tick_value)
    distance = math.floor(raw_distance / tick_size + 1e-9) * tick_size
    is_buy = int(position.type) == int(mt5.ORDER_TYPE_BUY)
    protected_stop = entry + distance if is_buy else entry - distance
    protected_stop = round(protected_stop, int(info.digits))
    already_protected = (
        current_stop >= protected_stop if is_buy else 0 < current_stop <= protected_stop
    )
    if already_protected:
        return ExecutionResult(
            "PROTECTED",
            "broker SL is already at or beyond the requested profit floor",
            ticket=position_ticket,
            details={
                "stop_loss": current_stop,
                "take_profit": take_profit,
                "locked_profit_usd": locked_profit_usd,
            },
        )
    result = restore_demo_position_protection(
        settings,
        position_ticket=position_ticket,
        stop_loss=protected_stop,
        take_profit=take_profit,
        mt5=mt5,
        now=now,
    )
    if result.status != "PROTECTED":
        return result
    return ExecutionResult(
        "PROTECTED",
        (
            "broker SL moved to breakeven"
            if locked_profit_usd == 0
            else "broker SL advanced to a positive profit floor"
        ),
        ticket=position_ticket,
        details={
            "stop_loss": protected_stop,
            "take_profit": take_profit,
            "locked_profit_usd": locked_profit_usd,
        },
    )


def restore_demo_position_protection(
    settings: Settings,
    *,
    position_ticket: int,
    stop_loss: float,
    take_profit: float,
    mt5: Any,
    now: datetime,
) -> ExecutionResult:
    """Restore SL/TP on one GoldBot-owned position, fail-closed and DEMO-only."""
    if not settings.demo_auto_execution_enabled or settings.demo_unprotected_test_mode:
        return ExecutionResult("BLOCKED", "protected demo execution is required")
    account = mt5.account_info()
    snapshot = (
        None
        if account is None
        else AccountSnapshot(
            login=int(account.login),
            server=str(account.server),
            trade_mode=int(account.trade_mode),
            trade_allowed=bool(account.trade_allowed),
            trade_expert=bool(account.trade_expert),
            balance=float(account.balance),
            equity=float(account.equity),
            currency=str(account.currency),
        )
    )
    guard = DemoAccountGuard(
        settings.allowed_demo_logins, settings.allowed_demo_servers
    ).inspect_for_execution(snapshot)
    if not guard.allowed:
        return ExecutionResult("BLOCKED", "; ".join(guard.reasons), ticket=position_ticket)
    positions = mt5.positions_get(symbol=settings.symbol) or ()
    position = next((item for item in positions if int(item.ticket) == position_ticket), None)
    if position is None:
        return ExecutionResult("SKIPPED", "position is no longer open", ticket=position_ticket)
    if int(getattr(position, "magic", -1)) != settings.demo_magic_number:
        return ExecutionResult(
            "BLOCKED", "position is not owned by GoldBot", ticket=position_ticket
        )
    tick = mt5.symbol_info_tick(settings.symbol)
    info = mt5.symbol_info(settings.symbol)
    if tick is None or info is None:
        return ExecutionResult(
            "BLOCKED", "broker quote or symbol unavailable", ticket=position_ticket
        )
    try:
        validated_quote_age(
            int(tick.time_msc),
            now,
            settings.mt5_tick_timestamp_offset_seconds,
            max_age=settings.demo_max_tick_age_seconds,
            max_future=5,
        )
    except (TypeError, ValueError) as exc:
        return ExecutionResult(
            "BLOCKED", f"stale or invalid protection quote: {exc}", ticket=position_ticket
        )
    point = float(info.point)
    minimum = (float(info.trade_stops_level) + 2) * point
    is_buy = int(position.type) == int(mt5.ORDER_TYPE_BUY)
    geometry_valid = (
        stop_loss < float(tick.bid) - minimum and take_profit > float(tick.ask) + minimum
        if is_buy
        else stop_loss > float(tick.ask) + minimum and take_profit < float(tick.bid) - minimum
    )
    if not geometry_valid:
        return ExecutionResult(
            "BLOCKED", "stored SL/TP is no longer executable", ticket=position_ticket
        )
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": position_ticket,
        "symbol": settings.symbol,
        "sl": round(stop_loss, int(info.digits)),
        "tp": round(take_profit, int(info.digits)),
        "magic": settings.demo_magic_number,
        "comment": "GoldBot DEMO restore SL",
    }
    check = mt5.order_check(request)
    if check is None or int(check.retcode) != 0:
        return ExecutionResult(
            "BLOCKED", "broker rejected protection check", ticket=position_ticket
        )
    sent = mt5.order_send(request)
    if sent is None:
        return ExecutionResult("UNCERTAIN", "unknown protection response", ticket=position_ticket)
    success = int(sent.retcode) == int(mt5.TRADE_RETCODE_DONE)
    return ExecutionResult(
        "PROTECTED" if success else "REJECTED",
        "broker SL/TP restored" if success else f"protection retcode {int(sent.retcode)}",
        ticket=position_ticket,
        details={"stop_loss": stop_loss, "take_profit": take_profit},
    )


class DemoExecutionLedger:
    """Persist idempotency and daily equity reference across restarts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS submissions (
                id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL,
                status TEXT NOT NULL, created_at TEXT NOT NULL,
                ticket INTEGER, response TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS day_equity (
                day_key TEXT PRIMARY KEY, start_equity REAL NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS execution_cycles (
                cycle_id INTEGER PRIMARY KEY AUTOINCREMENT,
                checked_at TEXT NOT NULL, status TEXT NOT NULL,
                reason TEXT NOT NULL, candidate_id TEXT,
                ticket INTEGER, details_json TEXT)""")

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def reserve(
        self,
        key: str,
        candidate_id: str,
        now: datetime,
        *,
        equity: float,
        daily_limit: float,
        ignore_daily_limit: bool = False,
    ) -> tuple[bool, str]:
        # Atomic reservation BEFORE calling order_send: prevents two monitor processes
        # from submitting a duplicate order. On an ambiguous broker response, do not retry.
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            day_key = now.astimezone(UTC).date().isoformat()
            db.execute("INSERT OR IGNORE INTO day_equity VALUES (?, ?)", (day_key, equity))
            start = db.execute(
                "SELECT start_equity FROM day_equity WHERE day_key=?", (day_key,)
            ).fetchone()[0]
            if not ignore_daily_limit and equity <= start * (1 - daily_limit):
                return False, "daily equity drawdown limit reached"
            try:
                db.execute(
                    "INSERT INTO submissions(id,candidate_id,status,created_at) VALUES (?,?,?,?)",
                    (key, candidate_id, "RESERVED", now.isoformat()),
                )
            except sqlite3.IntegrityError:
                return False, "setup already submitted or reserved"
        return True, "reserved"

    def finish(
        self, key: str, status: str, response: dict[str, Any], ticket: int | None = None
    ) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE submissions SET status=?,response=?,ticket=? WHERE id=?",
                (status, json.dumps(response, default=str), ticket, key),
            )

    def record_cycle(self, result: ExecutionResult, checked_at: datetime) -> None:
        with self.connect() as db:
            db.execute(
                """INSERT INTO execution_cycles (
                    checked_at, status, reason, candidate_id, ticket, details_json
                ) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    checked_at.astimezone(UTC).isoformat(),
                    result.status,
                    result.reason,
                    result.candidate_id,
                    result.ticket,
                    json.dumps(result.details, default=str),
                ),
            )


def _account_snapshot(raw: Any) -> AccountSnapshot:
    return AccountSnapshot(
        login=int(raw.login),
        server=str(raw.server),
        trade_mode=int(raw.trade_mode),
        trade_allowed=bool(raw.trade_allowed),
        trade_expert=bool(raw.trade_expert),
        balance=float(raw.balance),
        equity=float(raw.equity),
        currency=str(raw.currency),
    )


def _select_candidate(
    qualified: list[dict[str, Any]], now: datetime, max_age_seconds: int
) -> list[dict[str, Any]]:
    """No promotional research gate is altered; select only recently closed signals."""
    eligible = []
    for item in qualified:
        if item.get("qualification_status") != "QUALIFIED":
            continue
        if item.get("execution_eligible") is False:
            continue
        pipeline = str(item.get("pipeline") or "").upper()
        if "RESEARCH" in pipeline or "SHADOW" in pipeline:
            # Defense in depth: stale journal payloads from explicitly
            # unpromoted pipelines must never reach broker execution.
            continue
        if item.get("direction") not in ("BUY", "SELL"):
            continue
        if not item.get("event_id"):
            continue
        try:
            detected, expiry = _stamp(item["detection_timestamp"]), _stamp(item["expiry"])
        except (KeyError, TypeError, ValueError):
            continue
        age = (now - detected).total_seconds()
        if age < 0 or age > max_age_seconds or expiry <= now:
            continue
        if not _finite_positive(
            *[item.get(k) or 0 for k in ("entry", "stop_loss", "take_profit", "reward_risk")]
        ):
            continue
        eligible.append(item)
    # Prefer an independent strategy over duplicates; no multiple orders per candle.
    return sorted(
        eligible, key=lambda item: (item["detection_timestamp"], item["event_id"]), reverse=True
    )


def attempt_demo_execution(
    settings: Settings,
    qualified: list[dict[str, Any]],
    *,
    mt5: Any | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
) -> ExecutionResult:
    """Attempt at most one new DEMO market order per cycle.

    Explicit demo_unprotected_test_mode is strictly for short-term broker plumbing
    verification: 0.01 lot, no broker-side SL, and no bot daily-loss veto.
    Never use it to infer profitability or with real accounts.

    The caller must be an explicitly invoked demo execution command. The original
    read-only gateway remains unchanged. An unknown order_send outcome is never retried.
    """
    if not settings.demo_auto_execution_enabled:
        return ExecutionResult("BLOCKED", "GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED is false")
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        return ExecutionResult("BLOCKED", "current time is not timezone-aware")
    candidates = _select_candidate(qualified, now, settings.demo_max_signal_age_seconds)
    portfolio_demo = settings.demo_shadow_portfolio_enabled
    multi_demo = settings.demo_multi_strategy_enabled
    if multi_demo:
        if problem := multi_demo_problem(settings):
            return ExecutionResult("BLOCKED", f"multi-strategy demo: {problem}")
        candidates = [
            item for item in candidates if item.get("pipeline") == MULTI_DEMO_PIPELINE
            and item.get("strategy_name") in settings.demo_multi_strategies
        ]
        off = switched_off(settings.demo_execution_db)
        allowed = [item for item in candidates if item["strategy_name"] not in off]
        if candidates and not allowed:
            names = ", ".join(sorted({item["strategy_name"] for item in candidates}))
            return ExecutionResult("SKIPPED", f"switched off on the dashboard: {names}")
        candidates = allowed
    elif portfolio_demo or settings.demo_shadow_pullbacks_enabled:
        if (
            settings.demo_unprotected_test_mode
            or not settings.demo_daily_loss_limit_enabled
            or settings.demo_fixed_profit_target_usd is not None
            or settings.demo_max_open_positions != 1
            or settings.demo_max_lot > 0.01
        ):
            return ExecutionResult("BLOCKED", "required shadow demo protections are not configured")
        if portfolio_demo:
            candidates = [
                item for item in candidates if item.get("pipeline") == PORTFOLIO_DEMO_PIPELINE
            ]
            if candidates and PORTFOLIO_DEMO_SWITCH in switched_off(settings.demo_execution_db):
                return ExecutionResult("SKIPPED", "switched off on the dashboard: portfolio")
        else:
            candidates = [
                item for item in candidates if item.get("pipeline") == PULLBACK_DEMO_PIPELINE
                and item.get("strategy_name") in PULLBACK_DEMO_STRATEGIES
            ]
    else:
        candidates = [
            item for item in candidates
            if item.get("pipeline") not in (
                PULLBACK_DEMO_PIPELINE, PORTFOLIO_DEMO_PIPELINE, MULTI_DEMO_PIPELINE,
            )
        ]
    if portfolio_demo and settings.demo_magic_number != PORTFOLIO_DEMO_MAGIC:
        return ExecutionResult("BLOCKED", "distinct portfolio demo order identifier required")
    if settings.rsi_reversed_m5_demo_only and candidates:
        active_pipeline, active_strategy = (
            (RSI_REVERSE_PIPELINE, RSI_REVERSE_M5_FIXED_STRATEGY)
            if settings.rsi_reverse_m5_fixed_demo_enabled
            else (RSI_REVERSE_ATR_PIPELINE, RSI_REVERSE_ATR_STRATEGY)
        )
        candidates = [
            item for item in candidates if item.get("pipeline") == active_pipeline
            and item.get("strategy_name") == active_strategy
        ]
        if not candidates:
            return ExecutionResult("SKIPPED", "only M5 Reversed RSI demo entries are enabled")
    if not candidates:
        counts = {
            "received": len(qualified),
            "fresh_qualified": 0,
            "buy": sum(c.get("direction") == "BUY" for c in qualified),
            "sell": sum(c.get("direction") == "SELL" for c in qualified),
        }
        return ExecutionResult(
            "SKIPPED",
            "no fresh qualified entry; check candle age, expiry and qualification",
            details=counts,
        )
    if mt5 is None:
        try:
            mt5 = importlib.import_module("MetaTrader5")
        except ImportError:
            return ExecutionResult("BLOCKED", "MetaTrader5 module not installed")
        initialized = (
            mt5.initialize(path=settings.mt5_path) if settings.mt5_path else mt5.initialize()
        )
        if not initialized:
            return ExecutionResult("BLOCKED", f"MT5 initialize failed: {mt5.last_error()}")
        owns_connection = True
    else:
        owns_connection = False
    try:
        raw_account = mt5.account_info()
        if raw_account is None:
            return ExecutionResult("BLOCKED", "MT5 account unavailable")
        account = _account_snapshot(raw_account)
        permission = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect_for_execution(account)
        if not permission.allowed:
            return ExecutionResult("BLOCKED", "; ".join(permission.reasons))
        terminal = mt5.terminal_info()
        if terminal is None or not bool(terminal.trade_allowed):
            return ExecutionResult("BLOCKED", "terminal Algo Trading disabled")
        if account.currency != "USD":
            return ExecutionResult("BLOCKED", "automated lot risk requires USD demo account")
        symbol = settings.symbol
        info = mt5.symbol_info(symbol)
        if info is None or not mt5.symbol_select(symbol, True):
            return ExecutionResult("BLOCKED", "symbol unavailable or not selectable")
        if int(info.trade_mode) != int(mt5.SYMBOL_TRADE_MODE_FULL):
            return ExecutionResult("BLOCKED", "broker symbol is not fully tradable")
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            return ExecutionResult("BLOCKED", "could not inspect broker positions")
        max_open = (
            settings.demo_multi_max_open if multi_demo else settings.demo_max_open_positions
        )
        if len(positions) >= max_open:
            return ExecutionResult("SKIPPED", "maximum open XAUUSD positions reached")
        if multi_demo and int(getattr(raw_account, "margin_mode", -1)) != int(
            mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING
        ):
            # A netting account would merge the strategies into one position.
            return ExecutionResult("BLOCKED", "multi-strategy demo requires a hedging account")
        if portfolio_demo:
            try:
                if demo_portfolio_profit_pause(mt5, settings, now):
                    return ExecutionResult(
                        "SKIPPED", "portfolio profit giveback pause until PKT midnight",
                    )
            except (AttributeError, ValueError, TypeError, RuntimeError) as exc:
                return ExecutionResult("BLOCKED", f"portfolio profit protection: {exc}")
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return ExecutionResult("BLOCKED", "no broker tick")
        bid, ask = float(tick.bid), float(tick.ask)
        point, tick_size = float(info.point), float(info.trade_tick_size)
        tick_value = float(info.trade_tick_value_loss or info.trade_tick_value)
        if not _finite_positive(bid, ask, point, tick_size, tick_value):
            return ExecutionResult("BLOCKED", "invalid broker quote or tick specification")
        try:
            validated_quote_age(
                int(tick.time_msc),
                now,
                settings.mt5_tick_timestamp_offset_seconds,
                max_age=settings.demo_max_tick_age_seconds,
                max_future=5,
            )
        except (TypeError, ValueError) as exc:
            return ExecutionResult("BLOCKED", str(exc))
        if (ask - bid) / point > settings.max_spread_points:
            return ExecutionResult("BLOCKED", "spread gate failed at execution")
        # Log all failed live-entry checks rather than hiding why an order did not open.
        skip_reasons: dict[str, int] = {}

        def skip(reason: str) -> None:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

        # One order per UTC M15 candle and direction, across all strategies.
        for item in candidates:
            if item.get("pipeline") == "EMA_CROSSOVER_DEMO" and not (
                settings.ema_crossover_demo_enabled
                and settings.phase2_ema_crossover_enabled
                and not settings.demo_unprotected_test_mode
                and settings.demo_daily_loss_limit_enabled
                and settings.demo_magic_number == EMA_CROSSOVER_DEMO_MAGIC
                and settings.demo_fixed_profit_target_usd is None
                and item.get("reprice_target_at_execution") is True
            ):
                skip("EMA crossover demo protections are not configured")
                continue
            reverse_rsi = item.get("pipeline") == RSI_REVERSE_PIPELINE
            reverse_fixed_m5 = (
                reverse_rsi and item.get("strategy_name") == RSI_REVERSE_M5_FIXED_STRATEGY
            )
            reverse_atr = item.get("pipeline") == RSI_REVERSE_ATR_PIPELINE
            reversed_rsi = reverse_rsi or reverse_atr
            if reversed_rsi and not (
                settings.rsi_reversal_demo_enabled
                and not settings.demo_unprotected_test_mode
                and settings.demo_fixed_profit_target_usd is None
                and item.get("demo_promotion_source") == "RSI_REVERSAL_SHADOW"
                and item.get("source_direction") in ("BUY", "SELL")
                and item["source_direction"] != item["direction"]
            ):
                skip("reversed RSI demo protections are not configured")
                continue
            if (reverse_rsi and not reverse_fixed_m5 and not settings.rsi_reverse_demo_enabled) or (
                reverse_fixed_m5 and not (
                    settings.rsi_reverse_m5_fixed_demo_enabled
                    and item.get("source_timeframe") == "M5"
                    and item.get("source_strategy_name") == "m5_rsi14_reversal_shadow"
                    and settings.demo_max_lot <= 0.01
                )
            ) or (
                reverse_atr and not (
                    settings.rsi_reverse_atr_demo_enabled
                    and item.get("source_timeframe") == "M5"
                    and item.get("source_strategy_name") == "m5_rsi14_reversal_shadow"
                    and item.get("strategy_name") == RSI_REVERSE_ATR_STRATEGY
                    and item.get("reprice_target_at_execution") is True
                    and item.get("reward_risk") == RSI_REVERSE_ATR_REWARD_RISK
                    and settings.demo_max_lot <= 0.01
                )
            ):
                skip("reversed RSI demo protections are not configured")
                continue
            multi_rule = MULTI_DEMO_RULES[item["strategy_name"]] if multi_demo else None
            if multi_rule is not None and sum(
                int(position.magic) == multi_rule.magic for position in positions
            ) >= settings.demo_multi_max_per_strategy:
                skip("strategy already has its maximum open trades")
                continue
            side = item["direction"]
            execution_price = ask if side == "BUY" else bid
            entry, sl, tp = map(float, (item["entry"], item["stop_loss"], item["take_profit"]))
            fixed_stop = RSI_REVERSE_M5_FIXED_STOP if reverse_fixed_m5 else RSI_REVERSE_STOP
            distance = fixed_stop if reverse_rsi else abs(entry - sl)
            max_gap = min(settings.demo_max_entry_gap_usd, settings.demo_max_entry_gap_r * distance)
            cross_only_ema = (
                item.get("pipeline") == "EMA_CROSSOVER_DEMO"
                and settings.ema_crossover_demo_cross_only
            )
            if cross_only_ema:
                sl = execution_price - distance if side == "BUY" else execution_price + distance
            elif abs(execution_price - entry) > max_gap:
                skip("quote moved beyond entry tolerance")
                continue
            target_repriced = not reverse_rsi and item.get("reprice_target_at_execution") is True
            if reverse_rsi:
                sign = 1 if side == "BUY" else -1
                sl = round(execution_price - sign * fixed_stop, int(info.digits))
                tp = round(execution_price + sign * RSI_REVERSE_TARGET, int(info.digits))
            if target_repriced:
                declared_rr = float(item["reward_risk"])
                if not math.isfinite(declared_rr) or declared_rr < settings.min_reward_risk:
                    skip("declared reward/risk is invalid for execution repricing")
                    continue
                sl = round(sl, int(info.digits))
                exact_entry, exact_sl = Decimal(str(execution_price)), Decimal(str(sl))
                live_risk = exact_entry - exact_sl if side == "BUY" else exact_sl - exact_entry
                if live_risk <= 0:
                    skip("stop invalid relative to current price")
                    continue
                price_tick = Decimal(str(tick_size))
                exact_target_ticks = Decimal(str(declared_rr)) * live_risk / price_tick
                target_ticks = exact_target_ticks.to_integral_value(rounding=ROUND_CEILING)
                distance_to_target = target_ticks * price_tick
                tp = float(
                    exact_entry + distance_to_target if side == "BUY"
                    else exact_entry - distance_to_target
                )
            correct = sl < execution_price < tp if side == "BUY" else tp < execution_price < sl
            if not correct:
                skip("stop/target invalid relative to current price")
                continue
            risk_distance = abs(execution_price - sl)
            structure_audit = {}
            if portfolio_demo and settings.demo_portfolio_structure_exits_enabled:
                # Validate the rounded request, not the older journal price. Never
                # move a structural stop or stretch the target to disguise a late entry.
                from goldbot.execution.portfolio_exits import MAXIMUM_STOP

                digits = int(info.digits)
                quote, stop, target = (
                    Decimal(str(round(price, digits))) for price in (execution_price, sl, tp)
                )
                quoted_risk = abs(quote - stop)
                if quoted_risk > Decimal(str(MAXIMUM_STOP)):
                    skip("portfolio quote exceeds structure stop cap")
                    continue
                structure_audit = {
                    "quoted_stop_distance": float(quoted_risk),
                    "quoted_target_distance": float(abs(target - quote)),
                    "quote_below_one_to_one": abs(target - quote) < quoted_risk,
                }
            minimum_rr = settings.min_reward_risk
            if multi_demo:
                minimum_rr = MULTI_MIN_LIVE_REWARD_RISK
            elif portfolio_demo:
                minimum_rr = PORTFOLIO_KEPT_REWARD_RISK * float(item["reward_risk"])
            rr_below_minimum = abs(execution_price - tp) / risk_distance < minimum_rr
            if target_repriced:
                rr_below_minimum = (
                    distance_to_target < Decimal(str(settings.min_reward_risk)) * live_risk
                )
            if (
                (rr_below_minimum and not reverse_rsi)
                or min(risk_distance, abs(execution_price - tp))
                <= (float(info.trade_stops_level) + 2) * point
            ):
                skip("live reward/risk or broker stop distance failed")
                continue
            # Research rules still require valid strategy SL/TP geometry to validate
            # candidate quality, even when demo test orders omit server-side SL.
            budget = account.equity * settings.demo_risk_fraction
            step, min_lot = float(info.volume_step), float(info.volume_min)
            if not _finite_positive(step, min_lot):
                return ExecutionResult("BLOCKED", "invalid broker lot specification")
            if settings.demo_unprotected_test_mode:
                # Explicit opt-in on an allowlisted DEMO account only.
                # Never size upward or open multiple positions for testing.
                volume = round(min_lot, 8)
                if volume > min(settings.demo_max_lot, float(info.volume_max)):
                    skip("broker minimum lot exceeds demo test maximum lot")
                    continue
            else:
                # Standard risk sizing. Never round UP to minimum broker volume.
                raw_volume = budget / (risk_distance / tick_size * tick_value)
                volume = (
                    math.floor(
                        min(raw_volume, float(info.volume_max), settings.demo_max_lot) / step + 1e-8
                    )
                    * step
                )
                volume = round(volume, 8)
                if volume < min_lot or volume * risk_distance / tick_size * tick_value > budget:
                    skip("broker minimum lot exceeds risk budget")
                    continue
            if multi_demo:
                open_risk = open_stop_risk(
                    positions, tick_size=tick_size, tick_value=tick_value,
                )
                if open_risk is None:
                    skip("an open position has no stop loss")
                    continue
                new_risk = volume * risk_distance / tick_size * tick_value
                limit = account.equity * settings.demo_multi_max_open_risk_fraction
                if open_risk + new_risk > limit:
                    skip("total open risk limit reached")
                    continue
            if settings.demo_fixed_profit_target_usd is not None:
                # Convert the requested account-currency profit into an executable
                # price distance for the volume selected above. This is DEMO-only;
                # the candidate's original SL remains mandatory and unchanged.
                profit_tick_value = float(
                    getattr(info, "trade_tick_value_profit", 0.0) or info.trade_tick_value
                )
                if not _finite_positive(profit_tick_value, volume):
                    skip("invalid broker profit tick value")
                    continue
                target_distance = (
                    settings.demo_fixed_profit_target_usd * tick_size / (volume * profit_tick_value)
                )
                ticks_to_target = math.ceil(target_distance / tick_size - 1e-9)
                target_distance = ticks_to_target * tick_size
                tp = (
                    execution_price + target_distance
                    if side == "BUY"
                    else execution_price - target_distance
                )
                if target_distance <= (float(info.trade_stops_level) + 2) * point:
                    skip("fixed profit target violates broker stop distance")
                    continue
            if dry_run:
                return ExecutionResult(
                    "READY_DEMO_ONLY",
                    "checks passed; dry run sent no order",
                    str(item["event_id"]),
                    details={
                        "direction": side,
                        "source_direction": item.get("source_direction") if reversed_rsi else None,
                        "symbol": symbol,
                        "volume": volume,
                        "quote": execution_price,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "risk_budget_usd": round(budget, 2),
                        "estimated_stop_risk_usd": round(
                            volume * risk_distance / tick_size * tick_value, 2
                        ),
                        **structure_audit,
                        "live_reward_risk": round(abs(execution_price - tp) / risk_distance, 3),
                        "fixed_profit_target_usd": settings.demo_fixed_profit_target_usd,
                        "target_repriced_at_execution": target_repriced,
                        "unprotected_demo_test": bool(settings.demo_unprotected_test_mode),
                        "broker_stop_loss_omitted": bool(settings.demo_unprotected_test_mode),
                    },
                )
            detected = _stamp(item["detection_timestamp"])
            window_seconds = (
                MULTI_DUPLICATE_WINDOW_SECONDS if multi_demo
                else settings.demo_duplicate_window_seconds
            )
            window = int(detected.timestamp()) // window_seconds
            signal_side = item["source_direction"] if reversed_rsi else side
            key = hashlib.sha256(
                f"{account.login}|{symbol}|{window}|{signal_side}".encode()
            ).hexdigest()
            ledger = DemoExecutionLedger(settings.demo_execution_db)
            ok, reason = ledger.reserve(
                key,
                str(item["event_id"]),
                now,
                equity=account.equity,
                daily_limit=settings.demo_daily_equity_loss_fraction,
                ignore_daily_limit=(
                    settings.demo_unprotected_test_mode
                    or not settings.demo_daily_loss_limit_enabled
                ),
            )
            if not ok and multi_demo:
                # Another strategy's fresh entry may still be allowed in this cycle.
                skip(reason)
                continue
            if not ok:
                return ExecutionResult("SKIPPED", reason, str(item["event_id"]))
            order = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "type": mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL,
                "volume": volume,
                "price": round(execution_price, int(info.digits)),
                "sl": 0.0 if settings.demo_unprotected_test_mode else round(sl, int(info.digits)),
                "tp": round(tp, int(info.digits)),
                "deviation": settings.demo_deviation_points,
                "magic": multi_rule.magic if multi_rule else settings.demo_magic_number,
                "comment": "GoldBot DEMO TEST UNSAFE"
                if settings.demo_unprotected_test_mode
                else "GoldBot DEMO validated",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            # Failed checks are permanent for this setup: next closed candle may
            # generate a new opportunity, but this one is not retried blindly.
            check = mt5.order_check(order)
            if check is None or int(check.retcode) not in (0,):
                response = {"check": None if check is None else int(check.retcode)}
                ledger.finish(key, "CHECK_FAILED", response)
                return ExecutionResult(
                    "BLOCKED", f"broker order_check rejected: {response}", str(item["event_id"])
                )
            try:
                sent = mt5.order_send(order)
            except Exception as exc:
                ledger.finish(key, "UNCERTAIN", {"error": repr(exc)})
                return ExecutionResult(
                    "UNCERTAIN",
                    "broker call failed; inspect MT5 before retrying",
                    str(item["event_id"]),
                )
            if sent is None:
                ledger.finish(key, "UNCERTAIN", {"last_error": str(mt5.last_error())})
                return ExecutionResult(
                    "UNCERTAIN", "unknown broker response; inspect MT5", str(item["event_id"])
                )
            retcode = int(sent.retcode)
            ticket = int(getattr(sent, "order", 0) or getattr(sent, "deal", 0) or 0)
            broker_fill_price = float(getattr(sent, "price", 0.0) or execution_price)
            adverse_entry_slippage = (
                broker_fill_price - execution_price
                if side == "BUY"
                else execution_price - broker_fill_price
            )
            success = retcode == int(mt5.TRADE_RETCODE_DONE)
            if structure_audit and success and getattr(sent, "price", 0.0):
                fill = Decimal(str(broker_fill_price))
                structure_audit.update({
                    "fill_stop_distance": float(abs(fill - stop)),
                    "fill_target_distance": float(abs(target - fill)),
                    "fill_above_stop_cap": abs(fill - stop) > Decimal(str(MAXIMUM_STOP)),
                })
            ledger.finish(
                key,
                "FILLED" if success else "NOT_FILLED",
                {
                    "retcode": retcode,
                    "ticket": ticket,
                    **structure_audit,
                    "deal": int(getattr(sent, "deal", 0) or 0),
                    "broker_fill_price": broker_fill_price,
                    "unprotected_demo_test": bool(settings.demo_unprotected_test_mode),
                },
                ticket or None,
            )
            return ExecutionResult(
                "FILLED" if success else "REJECTED",
                f"MT5 retcode {retcode}",
                str(item["event_id"]),
                ticket or None,
                details={
                    "strategy": item.get("strategy_name"),
                    "direction": side,
                    "source_direction": item.get("source_direction") if reversed_rsi else None,
                    "entry_price": execution_price,
                    "requested_entry_price": execution_price,
                    "broker_fill_price": broker_fill_price,
                    **structure_audit,
                    "entry_slippage": adverse_entry_slippage,
                    "broker_deal": int(getattr(sent, "deal", 0) or 0),
                    "broker_order": int(getattr(sent, "order", 0) or 0),
                    "volume": volume,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "fixed_profit_target_usd": settings.demo_fixed_profit_target_usd,
                    "target_repriced_at_execution": target_repriced,
                    "retcode": retcode,
                },
            )
        return ExecutionResult(
            "SKIPPED",
            "no candidate passes live entry/risk gates",
            details={
                "evaluated": len(candidates),
                "skip_reasons": skip_reasons,
                "symbol": symbol,
                "bid": bid,
                "ask": ask,
                "risk_fraction": settings.demo_risk_fraction,
            },
        )
    finally:
        if owns_connection:
            mt5.shutdown()
