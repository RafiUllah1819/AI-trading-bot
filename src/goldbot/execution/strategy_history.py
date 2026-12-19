"""Join XM demo deals to the strategy recorded at execution."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from contextlib import closing, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from goldbot.config import Settings
from goldbot.data.mt5_gateway import MT5UnavailableError, ReadOnlyMT5Gateway
from goldbot.execution.ema_demo import EMA_CROSSOVER_DEMO_MAGIC
from goldbot.execution.multi_demo import MULTI_DEMO_MAGICS
from goldbot.execution.portfolio_demo import PORTFOLIO_DEMO_MAGIC
from goldbot.execution.rsi_demo import RSI_REVERSE_ATR_STRATEGY, RSI_REVERSE_M5_FIXED_STRATEGY
from goldbot.phase5.strategies import EMACrossoverStrategy

PKT = ZoneInfo("Asia/Karachi")
UNKNOWN = "unattributed_demo"
# MT5 DEAL_REASON values: who closed the position.
CLOSED_BY = {0: "HAND", 1: "HAND", 2: "HAND", 3: "BOT", 4: "SL", 5: "TP"}


def _rows(path: Path, sql: str, start: datetime) -> list[tuple[Any, ...]]:
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql, (start.astimezone(UTC).isoformat(),)).fetchall()


def _strategies(settings: Settings, start: datetime) -> dict[tuple[int, int], str]:
    cycles = _rows(settings.demo_execution_db, """
        SELECT ticket, details_json FROM execution_cycles
        WHERE status = 'FILLED' AND checked_at >= ? AND ticket IS NOT NULL
    """, start)
    names = {}
    for ticket, raw in cycles:
        details = json.loads(raw or "{}") or {}
        if details.get("strategy") and details.get("broker_deal"):
            names[(details.get("broker_order") or ticket, details["broker_deal"])] = (
                details["strategy"]
            )
    micro = _rows(settings.micro_scalper_audit_db, """
        SELECT open_order, open_deal, strategy FROM micro_trades
        WHERE opened_at >= ? AND open_order IS NOT NULL AND open_deal IS NOT NULL
    """, start)
    for order, deal, name in micro:
        if name:
            names[(order, deal)] = name
    return names


def _closing(exits: list[Any], pnl: float, offset: timedelta) -> dict[str, Any]:
    last = exits[-1]
    by = CLOSED_BY.get(last.reason, "OTHER")
    volume = sum(deal.volume for deal in exits)
    return {
        "closed_at": (datetime.fromtimestamp(last.time_msc / 1000, UTC) - offset).isoformat(),
        "exit": sum(deal.price * deal.volume for deal in exits) / volume,
        # A stop that closed in profit had been moved up behind the price.
        "closed_by": "LOCK" if by == "SL" and pnl > 0 else by,
    }


def demo_strategy_history(
    gateway: ReadOnlyMT5Gateway, settings: Settings, now: datetime, currency: str,
) -> dict[str, Any]:
    start = now.astimezone(PKT).replace(hour=0, minute=0, second=0, microsecond=0)
    start -= timedelta(days=6)
    offset = timedelta(seconds=settings.mt5_tick_timestamp_offset_seconds)
    names = _strategies(settings, start - timedelta(hours=1))
    deals = gateway.deals(start.astimezone(UTC), now)
    bot_magics = {
        settings.demo_magic_number, EMA_CROSSOVER_DEMO_MAGIC, settings.hedging_v1_magic_number,
        PORTFOLIO_DEMO_MAGIC, *MULTI_DEMO_MAGICS,
    }
    groups: dict[int, list[Any]] = defaultdict(list)
    for deal in deals:
        # MT5 DEAL_TYPE_BUY and DEAL_TYPE_SELL.
        if deal.symbol == settings.symbol and deal.type in (0, 1) and deal.position_id:
            groups[deal.position_id].append(deal)

    trades = []
    for position_id, group in groups.items():
        group.sort(key=lambda deal: (deal.time_msc, deal.ticket))
        opening = group[0]
        opened_at = datetime.fromtimestamp(opening.time_msc / 1000, UTC) - offset
        # DEAL_ENTRY_IN starts the position. Ignore positions with missing opening history.
        if opening.entry != 0 or not start <= opened_at <= now:
            continue
        strategy = names.get((opening.order, opening.ticket))
        if not strategy and (opening.magic not in bot_magics or opening.reason != 3):
            continue
        # DEAL_ENTRY_OUT and DEAL_ENTRY_OUT_BY both reduce volume on a hedge account.
        entries = [deal for deal in group if deal.entry == 0]
        exits = [deal for deal in group if deal.entry in (1, 3)]
        volume = sum(deal.volume for deal in entries)
        if volume <= 0:
            continue
        closed = bool(exits) and sum(deal.volume for deal in exits) >= volume - 1e-8
        pnl = sum(
            deal.profit + deal.commission + deal.swap + deal.fee for deal in group
        ) if closed else None
        trades.append({
            "position_id": position_id,
            "ticket": opening.order,
            "strategy": strategy or UNKNOWN,
            "direction": "BUY" if opening.type == 0 else "SELL",
            "opened_at": opened_at.isoformat(),
            "volume": volume,
            "entry": sum(deal.price * deal.volume for deal in entries) / volume,
            "net_pnl": round(pnl, 2) if pnl is not None else None,
            "portfolio": opening.magic == PORTFOLIO_DEMO_MAGIC,
            **(_closing(exits, pnl, offset) if pnl is not None else {}),
        })
    if any(trade["net_pnl"] is None for trade in trades):
        with suppress(MT5UnavailableError):
            positions = {
                getattr(position, "identifier", position.ticket): position
                for position in gateway.positions(settings.symbol)
            }
            for trade in trades:
                position = positions.get(trade["position_id"])
                if trade["net_pnl"] is None and position is not None:
                    trade["floating_pnl"] = round(position.profit + position.swap, 2)
                    trade["stop"], trade["target"] = position.sl, position.tp

    results: dict[str, list[float | None]] = defaultdict(list)
    if settings.demo_auto_execution_enabled and settings.rsi_reverse_atr_demo_enabled:
        results[RSI_REVERSE_ATR_STRATEGY] = []
    if settings.demo_auto_execution_enabled and settings.rsi_reverse_m5_fixed_demo_enabled:
        results[RSI_REVERSE_M5_FIXED_STRATEGY] = []
    for trade in trades:
        results[trade["strategy"]].append(trade["net_pnl"])
    ema_trades = [
        dict(trade) for trade in trades if trade["strategy"] == EMACrossoverStrategy.strategy_id
    ]
    summary = []
    for name, outcomes in results.items():
        closed_pnl = [pnl for pnl in outcomes if pnl is not None]
        net = sum(closed_pnl)
        summary.append({
            "strategy": name,
            "closed": len(closed_pnl),
            "open": len(outcomes) - len(closed_pnl),
            "wins": sum(pnl > 0 for pnl in closed_pnl),
            "net_pnl": round(net, 2) if closed_pnl else None,
            "average_pnl": round(net / len(closed_pnl), 2) if closed_pnl else None,
        })
    return {
        "currency": currency,
        "ema_trades": ema_trades,
        "strategies": sorted(
            summary, key=lambda row: (row["strategy"] == UNKNOWN, row["strategy"]),
        ),
        "recent": sorted(trades, key=lambda row: row["opened_at"], reverse=True)[:40],
    }
