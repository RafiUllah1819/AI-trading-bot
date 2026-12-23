"""Daily, read-only trade histories for the focused Signals strategies."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from goldbot.experimental.demo_portfolio_view import PortfolioRules, net, share_one_account
from goldbot.experimental.ema915_base import EMA915_MODES
from goldbot.experimental.ema915_trend import EMA915_TREND_1R_BE5
from goldbot.experimental.ema921_breakout_final import FINAL_RULE
from goldbot.experimental.ema921_trend import BREAKOUTS, VARIANTS
from goldbot.experimental.ema_retest_break import EMA_RULE, RULES, VWAP_RULE, stop_now
from goldbot.experimental.forward_exits import TREND, VWAP
from goldbot.experimental.shadow_profit_portfolio import read_shadow_profit_portfolio
from goldbot.experimental.shadow_setups import (
    PORTFOLIO_BE075_LOCK_USD,
    PORTFOLIO_BE075_SUFFIX,
    PORTFOLIO_BE075_TRIGGER_R,
    ShadowSetup,
)
from goldbot.experimental.video_cross_shadow import (
    VIDEO_CROSS_BALANCED,
    VIDEO_CROSS_HOUR_RESEARCH,
)

PKT = ZoneInfo("Asia/Karachi")
FOCUS_DAYS = 15
ENTRY_HOUR_DAYS = 30
ENTRY_WINDOW_HOURS = 3
SHADOW_HOUR_TRIAL_START = datetime(2026, 12, 16, tzinfo=PKT)
SELECTED_ENTRY_HOURS = (12, 13, 21)
EMA_RETEST_5 = "m5_ema_retest_5"
EMA_BREAKOUT_5 = "m5_ema_breakout_5"
EMA20_PULLBACK = "m5_ema_pullback"
EMA_PROFIT_LEVELS = (2, 4, 5)
SETUPS = (
    "m15_momentum_optional_h1",
    "m5_opening_range_breakout",
    "m5_breakout_retest_continuation",
    "m30_weighted_momentum_research",
    "ict_high_volume_breakout_retest",
    "ict_liquidity_sweep_structure_shift",
    "m5_ema_crossover",
    EMA20_PULLBACK,
)
PORTFOLIO_BE075_BASES = (
    "m5_ema9_21_vwap_m1_pullback",
    "m5_opening_range_breakout",
    "m15_momentum_optional_h1",
    "m1_trend_pullback",
)
PORTFOLIO_BE075_SETUPS = tuple(f"{name}{PORTFOLIO_BE075_SUFFIX}" for name in PORTFOLIO_BE075_BASES)
TRACKED_SETUPS = (*SETUPS, *PORTFOLIO_BE075_SETUPS)


# The page shows at most this many open trades per strategy. Every trade is still recorded.
MAX_OPEN_PER_STRATEGY = 2
# How many closed shadow trades, of all strategies together, the page lists.
RECENT_TRADES = 120


def limit_open_trades(
    trades: list[dict[str, Any]], limit: int = MAX_OPEN_PER_STRATEGY,
) -> list[dict[str, Any]]:
    """Trades one strategy would have taken if it could hold only ``limit`` at a time."""
    taken: list[dict[str, Any]] = []
    closes: list[datetime | None] = []
    for trade in sorted(trades, key=lambda item: datetime.fromisoformat(item["opened_at"])):
        opened = datetime.fromisoformat(trade["opened_at"])
        closes = [closed for closed in closes if closed is None or closed > opened]
        if len(closes) >= limit:
            continue
        closed_at = trade["closed_at"]
        closes.append(datetime.fromisoformat(closed_at) if closed_at else None)
        taken.append(trade)
    return taken


def _period_quality(closed: list[dict[str, Any]]) -> dict[str, Any]:
    """How a strategy earned its result: wins, worst fall from a high, and its best day."""
    days: dict[str, float] = {}
    gains = losses = balance = peak = drop = 0.0
    for trade in sorted(closed, key=lambda item: datetime.fromisoformat(item["closed_at"])):
        pnl = trade["pnl"] or 0.0
        gains += max(0.0, pnl)
        losses -= min(0.0, pnl)
        balance += pnl
        peak = max(peak, balance)
        drop = max(drop, peak - balance)
        day = datetime.fromisoformat(trade["closed_at"]).astimezone(PKT).date().isoformat()
        days[day] = days.get(day, 0.0) + pnl
    return {
        "wins": sum((trade["pnl"] or 0) > 0 for trade in closed),
        "losses": sum((trade["pnl"] or 0) < 0 for trade in closed),
        "profit_factor": round(gains / losses, 2) if losses else None,
        "max_drop": round(drop, 2),
        "best_day": round(max(days.values()), 2) if days else None,
    }


def _limited_view(trades: list[dict[str, Any]], dates: list[str]) -> dict[str, Any]:
    def day(trade: dict[str, Any]) -> str:
        return datetime.fromisoformat(trade["closed_at"]).astimezone(PKT).date().isoformat()

    taken = limit_open_trades(trades)
    counted = {id(trade) for trade in taken}
    for trade in trades:
        trade["extra"] = id(trade) not in counted
    closed = [trade for trade in taken if trade["closed_at"] and day(trade) in dates]
    today = [trade for trade in closed if day(trade) == dates[0]]

    def net(rows: list[dict[str, Any]]) -> float | None:
        return round(sum(row["pnl"] or 0 for row in rows), 2) if rows else None

    return {
        "max_open": MAX_OPEN_PER_STRATEGY,
        "open_trades": [trade for trade in reversed(taken) if trade["closed_at"] is None],
        "last_trade": taken[-1] if taken else None,
        "skipped_open": sum(trade["closed_at"] is None for trade in trades)
        - sum(trade["closed_at"] is None for trade in taken),
        "today": {
            "trades": len(today), "net_pnl": net(today),
            "wins": sum((trade["pnl"] or 0) > 0 for trade in today),
            "losses": sum((trade["pnl"] or 0) < 0 for trade in today),
        },
        "period": {"trades": len(closed), "net_pnl": net(closed), **_period_quality(closed)},
    }


def _demo_portfolio(
    recorded: dict[str, list[dict[str, Any]]], rules: PortfolioRules, dates: list[str],
) -> dict[str, Any]:
    """The demo strategies sharing one account, by the day each trade closed."""
    taken = share_one_account(recorded, rules)
    by_day: dict[str, list[dict[str, Any]]] = {}
    for trade in taken:
        if trade["closed_at"]:
            closed = datetime.fromisoformat(trade["closed_at"]).astimezone(PKT)
            by_day.setdefault(closed.date().isoformat(), []).append(trade)
    closed_trades = [trade for day in dates for trade in by_day.get(day, ())]
    open_trades = [trade for trade in reversed(taken) if not trade["closed_at"]]
    today = sorted(by_day.get(dates[0], ()), key=lambda trade: trade["opened_at"], reverse=True)
    return {
        "strategies": list(rules.strategies), "per_strategy": rules.per_strategy,
        "total": rules.total, "daily_loss": rules.daily_loss,
        "days": {
            day: {"trades": len(by_day[day]), "net_pnl": net(by_day[day])}
            for day in dates if day in by_day
        },
        "period": {
            "trades": len(closed_trades), "net_pnl": net(closed_trades),
            **_period_quality(closed_trades),
        },
        "open_trades": open_trades, "closed_today": today,
    }


def _recorded_portfolio_days(
    db: sqlite3.Connection, symbol: str, dates: list[str],
) -> dict[str, dict[str, Any]]:
    """The recorded one-at-a-time portfolio, by the Pakistan day each trade closed."""
    days: dict[str, dict[str, Any]] = {}
    columns = {column[1] for column in db.execute("PRAGMA table_info(shadow_profit_trades)")}
    initial_stop = "initial_stop" if "initial_stop" in columns else "NULL"
    recovery = "recovered" if "recovered" in columns else "NULL"
    for row in db.execute(f"""
        SELECT source_id AS id, strategy, side, opened_at, entry, stop, target, closed_at, pnl,
               status, {initial_stop} AS initial_stop, {recovery} AS recovered
        FROM shadow_profit_trades WHERE symbol=? AND closed_at IS NOT NULL
        ORDER BY julianday(opened_at) DESC
    """, (symbol,)):
        trade = dict(row)
        closed = datetime.fromisoformat(trade["closed_at"]).astimezone(PKT)
        day = closed.date().isoformat()
        if day in dates:
            days.setdefault(day, {"trades": []})["trades"].append(trade)
    return {day: {**row, "net_pnl": net(row["trades"])} for day, row in days.items()}


def _after(opened: str, replaced: datetime | None) -> bool:
    return replaced is not None and datetime.fromisoformat(opened) >= replaced


def _recent_trades(recorded: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """The newest closed trades of the strategies on the page, each with its strategy's name.

    Needs the ``extra`` marks of ``_limited_view``: trades over a strategy's limit are left out.
    """
    hidden = {EMA_RETEST_5, *PORTFOLIO_BE075_SETUPS}  # the trial's old rule, and a comparison
    closed = [
        {"strategy": key, **{name: trade.get(name) for name in (
            "id", "side", "opened_at", "closed_at", "entry", "stop", "target", "status", "pnl", "recovered",
        )}}
        for key, trades in recorded.items() if key not in hidden
        for trade in trades if trade["closed_at"] and not trade["extra"]
    ]
    closed.sort(key=lambda row: datetime.fromisoformat(str(row["closed_at"])), reverse=True)
    return closed[:RECENT_TRADES]


def _limited_days(
    recorded: dict[str, list[dict[str, Any]]], dates: list[str],
    retest_replaced: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Daily results of the limited trades, counting a trade shared by strategies once."""
    days: dict[str, dict[str, Any]] = {}
    counted: set[tuple[Any, ...]] = set()
    for key, trades in recorded.items():
        if key == EMA20_PULLBACK or key in EMA915_MODES or key in PORTFOLIO_BE075_SETUPS:
            continue  # tracked separately and not listed with the main strategies
        if key == EMA_RETEST_5:
            trades = [row for row in trades if not _after(row["opened_at"], retest_replaced)]
        for trade in limit_open_trades(trades):
            if not trade["closed_at"] or trade["pnl"] is None:
                continue
            closed = datetime.fromisoformat(trade["closed_at"]).astimezone(PKT)
            identity = (
                trade["side"], datetime.fromisoformat(trade["opened_at"]).astimezone(PKT),
                round(trade["entry"], 5), closed, round(trade["pnl"], 2),
            )
            day = closed.date().isoformat()
            if day not in dates or identity in counted:
                continue
            counted.add(identity)
            total = days.setdefault(day, {"trades": 0, "net_pnl": 0.0})
            total["trades"] += 1
            total["net_pnl"] = round(total["net_pnl"] + trade["pnl"], 2)
    return days


def _add_outcome(totals: dict[str, Any], pnl: float | None) -> None:
    totals["trades"] += 1
    if pnl is not None:
        totals["wins"] += int(pnl > 0)
        totals["losses"] += int(pnl < 0)
        totals["gross_profit"] = round(totals["gross_profit"] + max(0, pnl), 2)
        totals["gross_loss"] = round(totals["gross_loss"] + min(0, pnl), 2)
        totals["net_pnl"] = round(totals["gross_profit"] + totals["gross_loss"], 2)


def _intraday_results(events: dict[datetime, list[tuple[str, float, bool]]]) -> dict[str, Any]:
    """Each event is (strategy, P/L, repeat). Repeats count for their strategy, not the total."""
    balances: dict[str, int] = {}
    peak_balances: dict[str, int] = {}
    counts: dict[str, int] = {}
    net = peak = 0
    peak_at = None
    for closed_at, trades in sorted(events.items()):
        for strategy, pnl, repeat in trades:
            cents = round(pnl * 100)
            balances[strategy] = balances.get(strategy, 0) + cents
            counts[strategy] = counts.get(strategy, 0) + 1
            net += 0 if repeat else cents
        # Book trades sharing a close timestamp together to avoid an artificial peak.
        if net > peak:
            peak, peak_at = net, closed_at.isoformat()
            peak_balances = balances.copy()
    return {
        "peak_pnl": peak / 100,
        "peak_at": peak_at,
        "below_peak": (peak - net) / 100,
        "strategies": [
            {"strategy": strategy, "trades": counts[strategy], "net_pnl": balance / 100,
             "since_peak": (balance - peak_balances.get(strategy, 0)) / 100}
            for strategy, balance in sorted(balances.items(), key=lambda item: (item[1], item[0]))
        ],
    }


def read_focused_trade_history(
    path: Path, symbol: str, now: datetime, *, demo_rules: PortfolioRules | None = None,
) -> dict[str, Any]:
    today = now.astimezone(PKT).date()
    dates = [(today - timedelta(days=offset)).isoformat() for offset in range(FOCUS_DAYS)]
    bounds = (
        datetime.fromisoformat(dates[-1]).replace(tzinfo=PKT).astimezone(UTC).isoformat(),
        now.astimezone(UTC).isoformat(),
    )
    hour_start = datetime.combine(
        today - timedelta(days=ENTRY_HOUR_DAYS - 1), datetime.min.time(), PKT,
    )
    read_start = min(hour_start, SHADOW_HOUR_TRIAL_START)
    hour_bounds = (read_start.astimezone(UTC).isoformat(), bounds[1])
    histories: dict[str, dict[str, Any]] = {
        key: {"days": {}, "open_trades": [], "entry_windows": {}}
        for key in (
            *TRACKED_SETUPS, EMA_RETEST_5, EMA_BREAKOUT_5, TREND, VWAP, *EMA915_MODES,
            EMA915_TREND_1R_BE5, VIDEO_CROSS_BALANCED, VIDEO_CROSS_HOUR_RESEARCH,
            *(rule.name for rule in RULES), FINAL_RULE.name, *(variant.name for variant in VARIANTS),
        )
    }
    retest_replaced: datetime | None = None
    recorded: dict[str, list[dict[str, Any]]] = {key: [] for key in histories}
    ema_keys = {"EMA Retest": EMA_RETEST_5, "Breakout": EMA_BREAKOUT_5}
    for key in ema_keys.values():
        histories[key]["profit_hits"] = {level: 0 for level in EMA_PROFIT_LEVELS}
    empty_totals = {
        "trades": 0, "wins": 0, "losses": 0, "gross_profit": 0.0,
        "gross_loss": 0.0, "net_pnl": None,
    }
    combined_days: dict[str, dict[str, Any]] = {}
    # Several strategies can record the very same trade. Combined figures count it once;
    # each strategy's own history still keeps it.
    combined_repeats: dict[str, int] = {}
    counted: set[tuple[str, datetime, float, datetime, float]] = set()
    today_events: dict[datetime, list[tuple[str, float, bool]]] = {}
    entry_hours: dict[int, dict[str, Any]] = {}
    trial_groups = {
        group: {"total": empty_totals.copy(), "today": empty_totals.copy()}
        for group in ("selected", "remaining")
    }
    entry_hour_trial = {
        "start_date": SHADOW_HOUR_TRIAL_START.date().isoformat(),
        "groups": trial_groups,
    }

    def record_combined(
        strategy: str, closed: str, pnl: float, opened: str | None,
        side: str | None, price: float | None, *, totals: bool = True, trial: bool = True,
    ) -> None:
        when = datetime.fromisoformat(closed).astimezone(PKT)
        repeat = False
        if opened is not None and side is not None and price is not None:
            trade_key = (
                side, datetime.fromisoformat(opened).astimezone(PKT), round(price, 5),
                when, round(pnl, 2),
            )
            repeat = trade_key in counted
            counted.add(trade_key)
        close_day = when.date().isoformat()
        if totals and when.date() == today:
            today_events.setdefault(when, []).append((strategy, pnl, repeat))
        if repeat:
            if close_day in dates:
                combined_repeats[close_day] = combined_repeats.get(close_day, 0) + 1
            return
        if trial and opened is not None:
            entry = datetime.fromisoformat(opened).astimezone(PKT)
            if hour_start <= entry <= when:
                _add_outcome(entry_hours.setdefault(entry.hour, empty_totals.copy()), pnl)
            if SHADOW_HOUR_TRIAL_START <= entry <= when <= now:
                group = "selected" if entry.hour in SELECTED_ENTRY_HOURS else "remaining"
                scores = trial_groups[group]
                _add_outcome(scores["total"], pnl)
                if when.date() == today:
                    _add_outcome(scores["today"], pnl)
        if totals and close_day in dates:
            _add_outcome(combined_days.setdefault(close_day, empty_totals.copy()), pnl)

    def record(key: str, trade: dict[str, Any]) -> None:
        history = histories[key]
        recorded[key].append(trade)
        closed = trade["closed_at"]
        if closed is None:
            history["open_trades"].append(trade)
            return
        # Experimental signal outcomes feed the combined totals directly.
        # The VWAP rules stay out of the combined totals and the entry-hour trial.
        if (
            key not in TRACKED_SETUPS
            and key not in (
                *EMA915_MODES, VWAP_RULE.name, VIDEO_CROSS_BALANCED,
                VIDEO_CROSS_HOUR_RESEARCH, *(variant.name for variant in VARIANTS),
            )
            and trade["pnl"] is not None
        ):
            # The old EMA retest was replaced on the page but is still part of the frozen
            # entry-hour trial. Its replacement counts in the totals and not in that trial.
            record_combined(
                key, closed, trade["pnl"], trade["opened_at"], trade["side"], trade["entry"],
                totals=key != EMA_RETEST_5 or not _after(trade["opened_at"], retest_replaced),
                trial=key != EMA_RULE.name,
            )
        day = datetime.fromisoformat(closed).astimezone(PKT).date().isoformat()
        if day not in dates:
            return
        summary = history["days"].setdefault(day, {**empty_totals, "fills": []})
        _add_outcome(summary, trade["pnl"])
        opened = datetime.fromisoformat(trade["opened_at"]).astimezone(PKT)
        hour = str(opened.hour // ENTRY_WINDOW_HOURS * ENTRY_WINDOW_HOURS)
        window = history["entry_windows"].setdefault(hour, empty_totals.copy())
        _add_outcome(window, trade["pnl"])
        if day in dates[:2] or key == EMA915_TREND_1R_BE5:
            summary["fills"].append(trade)

    if not path.exists():
        return {"dates": dates, "strategies": histories, "combined_days": combined_days,
                "combined_repeats": combined_repeats,
                "ema915_started_at": None, "ema915_trend_started_at": None,
                "combined_intraday": _intraday_results(today_events),
                "profit_portfolio": None, "demo_portfolio": None, "entry_hours": entry_hours,
                "entry_hour_trial": entry_hour_trial}
    ema915_started_at = None
    ema915_trend_started_at = None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        profit_portfolio = read_shadow_profit_portfolio(db, symbol, now)
        if profit_portfolio is not None:
            profit_portfolio["days"] = _recorded_portfolio_days(db, symbol, dates)
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if EMA_RULE.state in tables:
            row = db.execute(
                f"SELECT started FROM {EMA_RULE.state} WHERE symbol=?", (symbol,),
            ).fetchone()
            retest_replaced = datetime.fromisoformat(row["started"]) if row else None
        if "ema915_shadow_start" in tables:
            activation = db.execute(
                "SELECT started FROM ema915_shadow_start WHERE symbol=?", (symbol,),
            ).fetchone()
            if activation is not None:
                ema915_started_at = activation["started"]
        if "ema915_trend_shadow_start" in tables:
            activation = db.execute(
                "SELECT started FROM ema915_trend_shadow_start WHERE symbol=?", (symbol,),
            ).fetchone()
            if activation is not None:
                ema915_trend_started_at = activation["started"]
        if "setup_shadow_outcomes" in tables:
            for closed in db.execute("""
                SELECT closed_at, json_extract(outcome,'$.pnl') AS pnl,
                       json_extract(outcome,'$.entry_at') AS opened_at,
                       json_extract(outcome,'$.direction') AS side,
                       json_extract(outcome,'$.entry_price') AS entry,
                       json_extract(candidate,'$.strategy_name') AS strategy
                FROM setup_shadow_outcomes
                WHERE julianday(closed_at) BETWEEN julianday(?) AND julianday(?)
                  AND json_extract(candidate,'$.strategy_name') IS NOT NULL
                  AND json_extract(candidate,'$.strategy_name') != ?
                  AND json_extract(outcome,'$.pnl') IS NOT NULL
            """, (*hour_bounds, EMA20_PULLBACK)):
                record_combined(
                    closed["strategy"], closed["closed_at"], closed["pnl"], closed["opened_at"],
                    closed["side"], closed["entry"],
                )
            placeholders = ",".join("?" for _ in TRACKED_SETUPS)
            rows = db.execute(f"""
                SELECT event_id, json_extract(candidate,'$.strategy_name') AS strategy, outcome
                FROM setup_shadow_outcomes
                WHERE json_extract(candidate,'$.strategy_name') IN ({placeholders})
                  AND json_extract(outcome,'$.entry_at') IS NOT NULL
                  AND (closed_at IS NULL
                       OR julianday(closed_at) BETWEEN julianday(?) AND julianday(?))
            """, (*TRACKED_SETUPS, *bounds))
            for row in rows:
                trade = ShadowSetup(**json.loads(row["outcome"]))
                record(row["strategy"], {
                    "id": row["event_id"], "opened_at": trade.entry_at, "side": trade.direction,
                    "entry": trade.entry_price, "target": trade.target,
                    "closed_at": trade.closed_at,
                    "stop": trade.entry_price if trade.breakeven else trade.stop,
                    "status": trade.status, "recovered": bool(trade.recovered),
                    "risk": abs((trade.entry_price or 0) - trade.stop),
                    "pnl": trade.cash_pnl(trade.last_mark) if trade.status == "OPEN" else trade.pnl,
                })
        if "ema_wick_state" in tables and "ema_wick_shadow_trade" in tables:
            for row in db.execute("""
                SELECT setup_type, opened_at, side, status, entry, target, stop, pnl,
                       closed_at, peak, trough
                FROM ema_wick_shadow_trade
                WHERE symbol=? AND setup_type IN ('EMA Retest', 'Breakout')
                  AND (closed_at IS NULL
                       OR julianday(closed_at) BETWEEN julianday(?) AND julianday(?))
            """, (f"{symbol}/M5/swing/5", *hour_bounds)):
                ema_trade = dict(row)
                key = ema_keys[ema_trade.pop("setup_type")]
                closed_at = ema_trade["closed_at"]
                if closed_at is None or (
                    datetime.fromisoformat(closed_at).astimezone(PKT).date().isoformat() in dates
                ):
                    for level in EMA_PROFIT_LEVELS:
                        histories[key]["profit_hits"][level] += int(ema_trade["peak"] >= level)
                record(key, ema_trade)
        if "forward_exits" in tables:
            forward_columns = {
                column[1] for column in db.execute("PRAGMA table_info(forward_exits)")
            }
            marked = "recovered" in forward_columns
            initial_stop = (
                "COALESCE(initial_stop,stop)" if "initial_stop" in forward_columns else "stop"
            )
            be_trigger = (
                "breakeven_trigger_r" if "breakeven_trigger_r" in forward_columns else "NULL"
            )
            be_armed = "breakeven_armed" if "breakeven_armed" in forward_columns else "0"
            for row in db.execute(f"""
                SELECT strategy, opened AS opened_at, side, entry, target, stop, pnl,
                       closed AS closed_at, COALESCE(reason,'OPEN') AS status,
                       {"COALESCE(recovered,0)" if marked else "0"} AS recovered,
                       {initial_stop} AS initial_stop,
                       {be_trigger} AS breakeven_trigger_r,
                       {be_armed} AS breakeven_armed
                FROM forward_exits WHERE symbol=? AND strategy IN (?,?,?,?,?) AND variant='fixed'
                  AND (closed IS NULL OR julianday(closed) BETWEEN julianday(?) AND julianday(?))
            """, (
                symbol, TREND, VWAP, *EMA915_MODES, EMA915_TREND_1R_BE5, *hour_bounds,
            )):
                record(row["strategy"], {
                    **dict(row), "recovered": bool(row["recovered"]),
                    "risk": abs(row["entry"] - row["stop"]),
                })
            if {"initial_stop", "breakeven_armed"} <= forward_columns:
                recovered_sql = "COALESCE(recovered,0)" if marked else "0"
                for row in db.execute(f"""
                    SELECT strategy, opened AS opened_at, side, entry, target,
                           COALESCE(initial_stop,stop) AS stop, pnl, closed AS closed_at,
                           COALESCE(reason,'OPEN') AS status, {recovered_sql} AS recovered
                    FROM forward_exits WHERE symbol=? AND strategy IN (?,?)
                      AND variant='fixed_be075'
                      AND (closed IS NULL
                           OR julianday(closed) BETWEEN julianday(?) AND julianday(?))
                """, (symbol, TREND, VWAP, *hour_bounds)):
                    record(f"{row['strategy']}{PORTFOLIO_BE075_SUFFIX}", {
                        **dict(row), "recovered": bool(row["recovered"]),
                        "risk": abs(row["entry"] - row["stop"]),
                    })

        for rule in (*RULES, *VARIANTS):
            if rule.trades not in tables:
                continue
            for row in db.execute(f"""
                SELECT opened AS opened_at, side, entry, target, stop, peak, pnl,
                       closed AS closed_at, status
                FROM {rule.trades}
                WHERE symbol=? AND (closed IS NULL
                       OR julianday(closed) BETWEEN julianday(?) AND julianday(?))
            """, (symbol, *hour_bounds)):
                record(rule.name, {
                    **dict(row), "recovered": False, "risk": abs(row["entry"] - row["stop"]),
                    "stop": row["stop"] if row["closed_at"] or rule in BREAKOUTS else stop_now(row),
                })

        if FINAL_RULE.trades in tables:
            for row in db.execute(f"""
                SELECT opened AS opened_at, side, entry, target, stop, peak, pnl,
                       closed AS closed_at, status
                FROM {FINAL_RULE.trades}
                WHERE symbol=? AND (closed IS NULL
                       OR julianday(closed) BETWEEN julianday(?) AND julianday(?))
            """, (symbol, *hour_bounds)):
                record(FINAL_RULE.name, {
                    **dict(row), "recovered": False,
                    "risk": abs(row["entry"] - row["stop"]),
                })

        if "video_cross_balanced_trades" in tables:
            for row in db.execute("""
                SELECT opened AS opened_at, side, entry, target, stop, pnl, closed AS closed_at,
                       status, best
                FROM video_cross_balanced_trades
                WHERE symbol=? AND (closed IS NULL
                       OR julianday(closed) BETWEEN julianday(?) AND julianday(?))
            """, (symbol, *bounds)):
                record(VIDEO_CROSS_BALANCED, {
                    **dict(row), "recovered": False, "risk": abs(row["entry"] - row["stop"]),
                })

        if "video_cross_positive_hours_trades" in tables:
            for row in db.execute("""
                SELECT opened AS opened_at, side, entry, target, stop, pnl, closed AS closed_at,
                       status, best
                FROM video_cross_positive_hours_trades
                WHERE symbol=? AND (closed IS NULL
                       OR julianday(closed) BETWEEN julianday(?) AND julianday(?))
            """, (symbol, *bounds)):
                record(VIDEO_CROSS_HOUR_RESEARCH, {
                    **dict(row), "recovered": False, "risk": abs(row["entry"] - row["stop"]),
                })

    for key, history in histories.items():
        history["limited"] = _limited_view(recorded[key], dates)
        history["open_trades"].sort(key=lambda trade: trade["opened_at"], reverse=True)
        for day in history["days"].values():
            day["fills"].sort(key=lambda trade: trade["closed_at"], reverse=True)
    recent_trades = _recent_trades(recorded)
    comparison_started_at = None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("""
            SELECT 1 FROM sqlite_master WHERE type='table'
              AND name='portfolio_be075_shadow_start'
        """).fetchone():
            row = db.execute(
                "SELECT started_at FROM portfolio_be075_shadow_start WHERE symbol=?", (symbol,),
            ).fetchone()
            comparison_started_at = row[0] if row else None

    def comparison_view(name: str) -> dict[str, Any]:
        rows = recorded[name]
        if comparison_started_at:
            start = datetime.fromisoformat(comparison_started_at)
            rows = [row for row in rows if datetime.fromisoformat(row["opened_at"]) >= start]
        return _limited_view(rows, dates)

    breakeven_comparison = {
        "started_at": comparison_started_at,
        "trigger_r": PORTFOLIO_BE075_TRIGGER_R,
        "lock_usd": PORTFOLIO_BE075_LOCK_USD,
        "rows": [
            {
                "strategy": name,
                "original": comparison_view(name),
                "be075": comparison_view(f"{name}{PORTFOLIO_BE075_SUFFIX}"),
            }
            for name in PORTFOLIO_BE075_BASES
        ],
    }
    return {"dates": dates, "strategies": histories, "combined_days": combined_days,
            "combined_repeats": combined_repeats,
            "limited_days": _limited_days(recorded, dates, retest_replaced),
            "recent_trades": recent_trades,
            "ema915_started_at": ema915_started_at,
            "ema915_trend_started_at": ema915_trend_started_at,
            "combined_intraday": _intraday_results(today_events),
            "profit_portfolio": profit_portfolio,
            "breakeven_comparison": breakeven_comparison,
            "demo_portfolio": _demo_portfolio(recorded, demo_rules, dates) if demo_rules else None,
            "entry_hours": entry_hours,
            "entry_hour_trial": entry_hour_trial}
