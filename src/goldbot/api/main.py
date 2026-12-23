from __future__ import annotations

import json
import sqlite3
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from goldbot.analysis.multi_timeframe import MultiTimeframeAnalyzer
from goldbot.config import Settings
from goldbot.data.mt5_gateway import MT5UnavailableError, ReadOnlyMT5Gateway
from goldbot.data.oanda_practice import practice_gold_bars
from goldbot.data.quote_clock import quote_age_seconds, validated_quote_age
from goldbot.data.validation import TIMEFRAME_DURATION, only_closed_bars
from goldbot.domain import Decision, Timeframe
from goldbot.execution.multi_demo import MULTI_DUPLICATE_WINDOW_SECONDS
from goldbot.execution.portfolio_demo import PORTFOLIO_DEMO_SWITCH
from goldbot.execution.shadow_pullbacks import PULLBACK_DEMO_STRATEGIES
from goldbot.execution.status import read_demo_execution_summary
from goldbot.execution.strategy_history import demo_strategy_history
from goldbot.execution.strategy_switches import set_switches, switched_off
from goldbot.experimental.demo_portfolio_view import PortfolioRules
from goldbot.experimental.dual_rsi import read_dual_rsi
from goldbot.experimental.ema_diagnostics import attach_ema_results, read_ema_diagnostics
from goldbot.experimental.ema_wick_shadow import read_ema_wick_shadow
from goldbot.experimental.feed import (
    ExperimentalSignalStore,
)
from goldbot.experimental.focused_trade_history import read_focused_trade_history
from goldbot.experimental.forward_exits import read_forward_exits
from goldbot.experimental.four_candle_shadow import read_four_candle_shadow
from goldbot.experimental.opening_range_trial import read_opening_range_trial
from goldbot.experimental.readiness import assess_candidates, unique_opportunities
from goldbot.experimental.shadow_setups import ShadowSetupStore
from goldbot.experimental.three_candle_shadow import read_three_candle_shadow
from goldbot.experimental.virtual_tracker import read_virtual_summary
from goldbot.features.indicators import add_features
from goldbot.hedging.shadow import read_hedging_shadow_summary
from goldbot.observability import AuditLog
from goldbot.paper.phase1_shadow import Phase1ShadowTracker, read_phase1_shadow_summary
from goldbot.paper.shadow import ShadowStore
from goldbot.phase3.paper import PaperLedger
from goldbot.risk.profit import price_distance_for_profit, profit_for_price_move
from goldbot.safety.demo_guard import DemoAccountGuard
from goldbot.scalper.basket import BasketPaperLedger
from goldbot.scalper.micro_audit import MicroScalperAuditLedger
from goldbot.scalper.monitor import basket_rules

app = FastAPI(
    title="GoldBot Local Dashboard API",
    version="0.2.0",
    docs_url="/docs",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:3000", "http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_cache_lock = Lock()
_cache_value: dict[str, Any] | None = None
_cache_time = 0.0
_DASHBOARD_QUOTE_MAX_AGE_SECONDS = 180
# MT5 gives this whole program one connection, so a request that closes it would cut off another.
_mt5_lock = Lock()
# How long the last good reading stands in for a missed one, so the page does not blink.
_HOLD_SECONDS = 60
_held: dict[str, tuple[float, Any]] = {}


def _hold(key: str, value: Any) -> Any:
    """Return the new value, or the last good one for a short while when the new one is missing."""
    now = monotonic()
    if value is not None:
        _held[key] = (now, value)
        return value
    kept_at, kept = _held.get(key, (now, None))
    return kept if now - kept_at <= _HOLD_SECONDS else None


def _annotate_experimental_execution_scope(
    candidates: list[dict[str, Any]],
    *,
    settings: Settings,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Add display-only XM scope, stale-signal and conflict diagnostics.

    This function never promotes a candidate or changes the order router.  The
    protected RSI monitor remains the only component allowed to create an
    execution copy.
    """
    connected_pipelines = {
        "RSI_REVERSAL_SHADOW": settings.rsi_reversal_demo_enabled,
        "RSI_SWEEP_MSS_M5_BUY_SHADOW": settings.rsi_sweep_mss_demo_enabled,
    }

    def same_historical_entry(left: dict[str, Any], right: dict[str, Any]) -> bool:
        try:
            return abs(float(left["entry"]) - float(right["entry"])) <= 0.00001
        except (KeyError, TypeError, ValueError):
            return False

    for candidate in candidates:
        connected = bool(connected_pipelines.get(str(candidate.get("pipeline")), False))
        if settings.rsi_reversed_m5_demo_only:
            connected = False
        if (
            (settings.rsi_reverse_atr_demo_enabled or settings.rsi_reverse_m5_fixed_demo_enabled)
            and candidate.get("strategy_name") == "m5_rsi14_reversal_shadow"
        ):
            connected = False
        candidate["xm_demo_connected"] = connected
        candidate["execution_scope"] = "XM_DEMO_CONNECTED" if connected else "SHADOW_ONLY"
        age = float(candidate.get("signal_freshness_seconds") or 0.0)
        if now is not None:
            try:
                detected = datetime.fromisoformat(str(candidate["detection_timestamp"]))
                age = (now - detected).total_seconds()
                candidate["signal_freshness_seconds"] = max(0, int(age))
            except (KeyError, TypeError, ValueError):
                age = -1
        historical = bool(candidate.get("historical_signal")) or not (
            0 <= age <= settings.demo_max_signal_age_seconds
        )
        candidate["historical_signal"] = historical
        if connected and historical and candidate.get("execution_readiness") == "RECHECK_TRIGGER":
            candidate["execution_readiness"] = "MISSED_ENTRY"
            candidate["execution_reason"] = (
                f"Signal is {age:.0f}s old; XM demo accepts only fresh signals up to "
                f"{settings.demo_max_signal_age_seconds}s"
            )

    directional = [
        item
        for item in candidates
        if item.get("qualification_status") == "QUALIFIED"
        and item.get("direction") in {"BUY", "SELL"}
    ]
    for candidate in candidates:
        direction = candidate.get("direction")
        timeframe = candidate.get("source_timeframe")
        conflicts = [
            {
                "event_id": str(other.get("event_id")),
                "strategy_name": str(other.get("strategy_name")),
                "direction": str(other.get("direction")),
            }
            for other in directional
            if other.get("event_id") != candidate.get("event_id")
            and other.get("source_timeframe") == timeframe
            and other.get("direction") != direction
            and same_historical_entry(candidate, other)
        ]
        candidate["conflicting_signals"] = conflicts
    return candidates


class MicroDirectionControlRequest(BaseModel):
    buy_enabled: bool
    sell_enabled: bool
    confirm_demo_only: bool


class DemoStrategySwitchRequest(BaseModel):
    strategies: list[str]
    enabled: bool
    confirm_demo_only: bool


def _switched_off(settings: Settings) -> list[str] | None:
    """Connected strategies that are switched off; None if that cannot be read."""
    try:
        off = switched_off(settings.demo_execution_db)
    except sqlite3.Error:
        return None
    return [name for name in settings.demo_multi_strategies if name in off]


def _portfolio_mode(settings: Settings) -> dict[str, bool | None] | None:
    """Whether the demo follows the one-at-a-time portfolio, and if its switch is on."""
    if not settings.demo_shadow_portfolio_enabled or settings.demo_multi_strategy_enabled:
        return None
    try:
        return {"on": PORTFOLIO_DEMO_SWITCH not in switched_off(settings.demo_execution_db)}
    except sqlite3.Error:
        return {"on": None}


def _demo_portfolio_rules(settings: Settings) -> PortfolioRules | None:
    """The demo route's limits for a $5,000 account, for its shadow comparison."""
    if not settings.demo_multi_strategy_enabled:
        return None
    balance = 5000.0
    return PortfolioRules(
        strategies=settings.demo_multi_strategies,
        per_strategy=settings.demo_multi_max_per_strategy, total=settings.demo_multi_max_open,
        trade_risk=balance * settings.demo_risk_fraction,
        open_risk=balance * settings.demo_multi_max_open_risk_fraction,
        daily_loss=balance * settings.demo_daily_equity_loss_fraction,
        window_seconds=MULTI_DUPLICATE_WINDOW_SECONDS,
    )


def _read_latest_json(pattern: str) -> dict[str, Any] | None:
    paths = sorted(Path().glob(pattern), key=lambda path: path.stat().st_mtime)
    if not paths:
        return None
    try:
        value = json.loads(paths[-1].read_text(encoding="utf-8"))
        if isinstance(value, dict):
            return {str(key): item for key, item in value.items()}
        return None
    except (OSError, json.JSONDecodeError):
        return None


def _audit_tail(path: Path, limit: int = 30) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        payload = record.get("payload", {})
        if isinstance(payload, dict) and "account" in payload:
            account = payload.get("account")
            if isinstance(account, dict) and "login" in account:
                account["login"] = "demo-account"
        records.append(record)
    return list(reversed(records))


def _demo_strategies(settings: Settings) -> list[str] | None:
    """Strategies the demo monitor's settings let through; None if no fixed list applies."""
    shadow_sourced = (
        settings.demo_shadow_portfolio_enabled or settings.demo_shadow_pullbacks_enabled
    )
    if not settings.demo_auto_execution_enabled or (
        (shadow_sourced or settings.demo_multi_strategy_enabled)
        and settings.demo_unprotected_test_mode
    ):
        return []
    if settings.demo_multi_strategy_enabled:
        # The demo monitor refuses to start while another shadow route is also on.
        return [] if shadow_sourced else list(settings.demo_multi_strategies)
    if settings.demo_shadow_portfolio_enabled:
        return list(settings.demo_portfolio_strategies) or None
    if settings.demo_shadow_pullbacks_enabled:
        return list(PULLBACK_DEMO_STRATEGIES)
    return None


def _strategy_registry(
    settings: Settings,
    micro_scalper: dict[str, Any],
    recent_audit: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Describe every strategy module without granting it execution authority."""
    runtime = micro_scalper.get("runtime") or {}
    active_selector = str(runtime.get("execution_strategy") or "")
    runtime_active = bool(micro_scalper.get("runtime_active"))
    pullback_demo_active = False
    portfolio_demo_active = False
    multi_demo_active = False
    if settings.demo_auto_execution_enabled and (
        settings.demo_shadow_pullbacks_enabled or settings.demo_shadow_portfolio_enabled
        or settings.demo_multi_strategy_enabled
    ):
        for event in recent_audit or []:
            if event.get("event_type") != "demo_execution_cycle":
                continue
            try:
                logged_at = datetime.fromisoformat(event["logged_at"])
                age = (datetime.now(UTC) - logged_at).total_seconds()
                if 0 <= age <= 120:
                    pullback_demo_active = (
                        settings.demo_shadow_pullbacks_enabled
                        and event["payload"].get("shadow_pullbacks") is True
                    )
                    portfolio_demo_active = (
                        settings.demo_shadow_portfolio_enabled
                        and event["payload"].get("shadow_portfolio") is True
                    )
                    multi_demo_active = (
                        settings.demo_multi_strategy_enabled
                        and event["payload"].get("multi_strategy") is True
                    )
            except (KeyError, TypeError, ValueError):
                pass
            break
    ema_demo_enabled = (
        settings.demo_auto_execution_enabled
        and not settings.demo_unprotected_test_mode
        and settings.phase2_ema_crossover_enabled
        and settings.ema_crossover_demo_enabled
    )
    ema_demo_active = False
    if ema_demo_enabled:
        for event in recent_audit or []:
            if event.get("event_type") != "rsi_demo_execution_cycle":
                continue
            try:
                logged_at = datetime.fromisoformat(event["logged_at"])
                age = (datetime.now(UTC) - logged_at).total_seconds()
                ema_demo_active = (
                    0 <= age <= 120
                    and event["payload"].get("ema_crossover_demo_enabled") is True
                )
            except (KeyError, TypeError, ValueError):
                pass
            break

    def row(
        strategy_id: str,
        label: str,
        family: str,
        timeframe: str,
        direction: str,
        connection: str,
        enabled: bool,
        description: str,
        *,
        selector: str | None = None,
        demo_monitor_active: bool = False,
        performance_key: str | None = None,
    ) -> dict[str, Any]:
        executing = demo_monitor_active or bool(
            selector and selector == active_selector and runtime_active
        )
        status = (
            "ACTIVE_XM_DEMO"
            if executing
            else "AVAILABLE"
            if connection == "AVAILABLE_NOT_SELECTED"
            else "MONITORING"
            if enabled
            else "DISABLED"
        )
        return {
            "id": strategy_id,
            "label": label,
            "family": family,
            "timeframe": timeframe,
            "direction": direction,
            "connection": "XM_DEMO_EXECUTION" if executing else connection,
            "status": status,
            "enabled": enabled or executing,
            "can_execute": executing,
            "performance_key": performance_key,
            "description": description,
        }

    shadow = settings.micro_scalper_shadow_strategies_enabled
    phase2 = settings.experimental_phase2_feed_enabled or settings.phase2_shadow_enabled
    phase5 = settings.experimental_phase5_feed_enabled
    return [
        row(
            "multi_strategy_demo",
            "Multi-strategy demo mode",
            "Portfolio",
            "Multi-timeframe",
            "BUY/SELL",
            "XM_DEMO_CONNECTION",
            settings.demo_multi_strategy_enabled,
            "Follows several strategies with more than one open trade.",
            demo_monitor_active=multi_demo_active,
        ),
        row(
            "shadow_profit_portfolio",
            "Shadow portfolio · XM demo follow",
            "Portfolio",
            "Multi-timeframe",
            "BUY/SELL",
            "SHADOW_ONLY",
            True,
            "Follows portfolio-selected trades with one position and daily profit protection.",
            demo_monitor_active=portfolio_demo_active,
        ),
        row(
            "conservative_phase1",
            "Conservative Phase 1",
            "Core analysis",
            "M15/H1/H4",
            "BUY/SELL/WAIT",
            "DASHBOARD_ANALYSIS",
            True,
            "Original multi-timeframe conservative assessment.",
        ),
        row(
            "tick_pressure_micro_scalper",
            "Original tick momentum",
            "Micro scalper",
            "Ticks + M1",
            "BUY/SELL",
            "AVAILABLE_NOT_SELECTED",
            settings.micro_scalper_demo_enabled,
            "Original 15-second tick-pressure executor.",
            selector="ORIGINAL",
        ),
        row(
            "reversed_tick_pressure_micro_scalper",
            "Reverse tick execution",
            "Micro scalper",
            "Ticks + M1",
            "BUY/SELL",
            "AVAILABLE_NOT_SELECTED",
            settings.micro_scalper_demo_enabled,
            "Executes the opposite of the source tick direction.",
            selector="REVERSED",
        ),
        row(
            "confirmed_buy_momentum_v2",
            "Confirmed BUY momentum v2",
            "Micro scalper",
            "10s ticks + M1",
            "BUY",
            "SHADOW_ONLY",
            shadow,
            "BUY-only bounded momentum with exact closed-M1 confirmation.",
            selector="CONFIRMED_BUY_V2",
            performance_key="confirmed_buy_momentum_v2",
        ),
        row(
            "fast_tick_momentum",
            "Fast tick momentum",
            "Micro shadow",
            "10s ticks",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow,
            "Fast quote-change momentum observation.",
            performance_key="fast_tick_momentum",
        ),
        row(
            "reversed_tick_momentum",
            "Reversed tick momentum",
            "Micro shadow",
            "Ticks",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow and settings.micro_scalper_reverse_shadow_enabled,
            "Opposite-direction tick-momentum research.",
            performance_key="reversed_tick_momentum",
        ),
        row(
            "confirmed_momentum_v3",
            "Confirmed momentum v3",
            "Micro shadow",
            "Ticks + M1",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow and settings.micro_scalper_quality_v3_shadow_enabled,
            "Symmetric momentum quality challenger.",
            performance_key="confirmed_momentum_v3",
        ),
        row(
            "confirmed_momentum_v4",
            "Confirmed momentum v4",
            "Micro shadow",
            "Ticks + M1",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow and settings.micro_scalper_quality_v4_shadow_enabled,
            "Stricter symmetric momentum challenger.",
            performance_key="confirmed_momentum_v4",
        ),
        row(
            "confirmed_momentum_v5",
            "Confirmed momentum v5",
            "Micro shadow",
            "10s ticks + closed M1",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow and settings.micro_scalper_quality_v5_shadow_enabled,
            "Symmetric candle/slope confirmation with ATR-normalized anti-chasing gate.",
            performance_key="confirmed_momentum_v5",
        ),
        row(
            "confirmed_micro_reversal",
            "Confirmed micro reversal",
            "Micro shadow",
            "M1/M5 + ticks",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow and settings.micro_scalper_confirmed_reversal_shadow_enabled,
            "Sweep, reclaim and structure-shift reversal.",
            performance_key="confirmed_micro_reversal",
        ),
        row(
            "m1_trend_pullback",
            "M1 trend pullback",
            "Micro shadow",
            "M1",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow,
            "EMA trend pullback and reclaim.",
            demo_monitor_active=pullback_demo_active,
            performance_key="m1_trend_pullback",
        ),
        row(
            "m1_m5_liquidity_sweep",
            "M1/M5 liquidity sweep",
            "Micro shadow",
            "M1/M5",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow,
            "Closed-bar sweep and reversal research.",
            performance_key="m1_m5_liquidity_sweep",
        ),
        row(
            "m5_ema9_21_vwap_m1_pullback",
            "M5 EMA/VWAP pullback",
            "Micro shadow",
            "M1/M5",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow,
            "M5 EMA/VWAP trend with M1 trigger.",
            demo_monitor_active=pullback_demo_active,
            performance_key="m5_ema9_21_vwap_m1_pullback",
        ),
        row(
            "m5_ema20_three_step",
            "M5 EMA20 three-step",
            "Micro shadow",
            "M5",
            "BUY/SELL",
            "SHADOW_ONLY",
            shadow and settings.micro_scalper_ema20_video_shadow_enabled,
            "EMA20 cross, pullback and continuation sequence.",
            performance_key="m5_ema20_three_step",
        ),
        row(
            "phase2_trend_following",
            "Phase 2 trend following",
            "Regime router",
            "M15/H1/H4",
            "BUY/SELL",
            "SHADOW_ONLY",
            phase2,
            "Trend strategy routed by deterministic market regime.",
        ),
        row(
            "phase2_trend_pullback",
            "Phase 2 trend pullback",
            "Regime router",
            "M15/H1/H4",
            "BUY/SELL",
            "SHADOW_ONLY",
            phase2,
            "Pullback strategy routed only in eligible regimes.",
        ),
        row(
            "phase2_breakout_retest",
            "Phase 2 breakout and retest",
            "Regime router",
            "M15/H1/H4",
            "BUY/SELL",
            "SHADOW_ONLY",
            phase2,
            "Confirmed breakout and retest research.",
        ),
        row(
            "phase2_range_reversal",
            "Phase 2 range reversal",
            "Regime router",
            "M15/H1/H4",
            "BUY/SELL",
            "SHADOW_ONLY",
            phase2,
            "Range-only reversal research.",
        ),
        row(
            "m5_ema20_50_pullback",
            "M5 EMA20/50 pullback",
            "Intraday Phase 5",
            "M5/M15/H1",
            "BUY/SELL",
            "RESEARCH_FEED",
            phase5,
            "M5 pullback with closed higher-timeframe context.",
        ),
        row(
            "m5_sweep_structure_shift",
            "M5 sweep + structure shift",
            "Intraday Phase 5",
            "M5/M15",
            "BUY/SELL",
            "RESEARCH_FEED",
            phase5,
            "Confirmed liquidity sweep and market-structure shift.",
        ),
        row(
            "m5_opening_range_breakout",
            "M5 opening-range breakout",
            "Intraday Phase 5",
            "M5",
            "BUY/SELL",
            "RESEARCH_FEED",
            phase5,
            "Session opening-range breakout with volatility confirmation.",
        ),
        row(
            "m5_breakout_retest",
            "M5 breakout and retest",
            "Intraday Phase 5",
            "M5/M15",
            "BUY/SELL",
            "RESEARCH_FEED",
            phase5,
            "Closed breakout followed by causal retest.",
        ),
        row(
            "m5_range_mean_reversion",
            "M5 range mean reversion",
            "Intraday Phase 5",
            "M5/M15",
            "BUY/SELL",
            "RESEARCH_FEED",
            phase5,
            "Mean reversion available only in a ranging regime.",
        ),
        row(
            "m5_ema_crossover",
            "EMA 9/21 crossover",
            "Intraday Phase 5",
            "M5",
            "BUY/SELL",
            "AVAILABLE_NOT_SELECTED" if ema_demo_enabled else "RESEARCH_FEED",
            ema_demo_enabled or (phase5 and settings.phase2_ema_crossover_enabled),
            "Closed-bar 9/21 EMA crossover with ATR/swing protection and follow-through tracking.",
            demo_monitor_active=ema_demo_active,
        ),
        row(
            "m5_ema9_21_breakout_final",
            "EMA 9/21 Breakout Final",
            "Practice portfolio",
            "M5",
            "BUY/SELL",
            "SHADOW_ONLY",
            True,
            "EMA alignment, optional-EMA-touch pullback, then live break of structure; 1:1.",
        ),
        row(
            "rsi14_reversal_shadow",
            "RSI(14) reversal",
            "Indicator research",
            "M5/M15",
            "BUY/SELL",
            "AVAILABLE_NOT_SELECTED"
            if settings.rsi_reversal_demo_enabled and not settings.rsi_reversed_m5_demo_only
            else "SHADOW_ONLY",
            settings.rsi_reversal_research_enabled,
            "Closed-candle recovery above RSI 30 or below RSI 70. Only the dedicated "
            "protected RSI demo monitor can promote a fresh candidate.",
            selector="RSI_REVERSAL",
        ),
        row(
            "ict_smc_sr_breakout_retest",
            "S/R breakout + retest",
            "ICT/SMC research",
            "M5/M15",
            "BUY/SELL",
            "RESEARCH_ONLY",
            settings.ict_smc_research_enabled,
            "Confirmed support/resistance breakout and retest.",
        ),
        row(
            "ict_smc_sweep_mss",
            "Liquidity sweep + MSS",
            "ICT/SMC research",
            "M5/M15",
            "BUY/SELL",
            "RESEARCH_ONLY",
            settings.ict_smc_research_enabled,
            "Sweep, reclaim and confirmed market-structure shift.",
        ),
        row(
            "fibonacci_engulfing",
            "Engulfing Fibonacci retracement",
            "Fibonacci research",
            "M15/M30/H1/H4/D1",
            "BUY/SELL",
            "VIRTUAL_ONLY",
            settings.fibonacci_engulfing_research_enabled,
            "Engulfing impulse with retracement entry and structural stop.",
        ),
        row(
            "bounded_basket_scalper",
            "Bounded basket scalper",
            "Paper simulation",
            "Fast virtual",
            "BUY/SELL",
            "PAPER_ONLY",
            settings.basket_scalper_paper_enabled,
            "Bounded multi-leg simulation; never submits XM orders.",
        ),
        row(
            "gold_hedging_v1",
            "GOLD Hedging V1",
            "Hedging research",
            "M15/H1/H4",
            "HEDGE_BUY/HEDGE_SELL",
            "SHADOW_ONLY",
            settings.hedging_v1_enabled and settings.hedging_v1_shadow_only,
            "Isolated hedging strategy for research only. Identifies counter-trend "
            "opportunities against existing drawdown positions. Never executes.",
            performance_key="gold_hedging_v1",
        ),
    ]


def _read_dashboard_signals(settings: Settings, now: datetime) -> list[dict[str, Any]]:
    watchlist_start = now - timedelta(hours=4)
    pakistan_start = now.astimezone(ZoneInfo("Asia/Karachi")).replace(
        hour=0, minute=0, second=0, microsecond=0,
    )
    return ExperimentalSignalStore(settings.experimental_signal_db).dashboard_candidates(
        setups_since=min(watchlist_start, pakistan_start),
        watchlist_since=watchlist_start,
        limit=settings.experimental_signal_history_limit,
    )


def _live_state(settings: Settings) -> dict[str, Any]:
    now = datetime.now(UTC)
    guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
    with _mt5_lock, ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        account_check = guard.inspect_for_execution(account)
        tick = gateway.tick(settings.symbol)
        raw_quote_age = quote_age_seconds(int(tick["time_msc"]), now)
        quote_error: str | None = None
        try:
            adjusted_quote_age = validated_quote_age(
                int(tick["time_msc"]),
                now,
                settings.mt5_tick_timestamp_offset_seconds,
                max_age=_DASHBOARD_QUOTE_MAX_AGE_SECONDS,
                max_future=30,
            )
        except ValueError as exc:
            adjusted_quote_age = quote_age_seconds(
                int(tick["time_msc"]),
                now,
                settings.mt5_tick_timestamp_offset_seconds,
            )
            quote_error = str(exc)
        symbol_spec = gateway.symbol_spec(settings.symbol)
        counts = {
            Timeframe.H4: settings.h4_bars,
            Timeframe.H1: settings.h1_bars,
            Timeframe.M15: settings.m15_bars,
        }
        bars = {
            timeframe: only_closed_bars(gateway.bars(settings.symbol, timeframe, count), timeframe)
            for timeframe, count in counts.items()
        }
        minimum_target_distance = price_distance_for_profit(
            target_profit=settings.fixed_target_usd,
            volume_lots=settings.fixed_target_volume_lots,
            tick_size=symbol_spec.tick_size,
            tick_value=symbol_spec.tick_value,
        )
        analysis = MultiTimeframeAnalyzer(
            settings.min_reward_risk,
            settings.max_spread_points,
            minimum_target_distance,
        ).analyze(settings.symbol, bars)
        phase1_shadow_error: str | None = None
        if settings.phase1_shadow_tracking_enabled:
            try:
                phase1_shadow = Phase1ShadowTracker(settings.phase1_shadow_db).observe(
                    analysis,
                    now=now,
                    bid=float(tick["bid"]),
                    ask=float(tick["ask"]),
                    closed_m15_price=float(bars[Timeframe.M15].iloc[-1]["close"]),
                    volume=settings.fixed_target_volume_lots,
                    tick_size=symbol_spec.tick_size,
                    tick_value=(symbol_spec.tick_value_profit or symbol_spec.tick_value),
                )
            except Exception as exc:
                phase1_shadow = read_phase1_shadow_summary(settings.phase1_shadow_db, now=now)
                phase1_shadow_error = f"{type(exc).__name__}: {exc}"
        else:
            phase1_shadow = read_phase1_shadow_summary(settings.phase1_shadow_db, now=now)
        # Strategy generation belongs to the continuous signal monitor. The dashboard
        # consumes its journal instead of rebuilding every M5 strategy on each HTTP poll.
        # This also prevents overlapping browser requests from competing for MT5.
        experimental_error: str | None = None
        try:
            experimental_payloads = _read_dashboard_signals(settings, now)
        except Exception as exc:
            experimental_payloads = []
            experimental_error = f"{type(exc).__name__}: {exc}"
        plan_target_profit: float | None = None
        if analysis.plan is not None:
            favorable_move = (
                analysis.plan.take_profit - analysis.plan.entry_high
                if analysis.plan.direction == Decision.BUY
                else analysis.plan.entry_low - analysis.plan.take_profit
            )
            plan_target_profit = profit_for_price_move(
                price_move=max(0.0, favorable_move),
                volume_lots=settings.fixed_target_volume_lots,
                tick_size=symbol_spec.tick_size,
                tick_value=symbol_spec.tick_value,
            )
        evaluated_candidates = assess_candidates(
            experimental_payloads,
            tick,
            now,
            max_spread_points=settings.max_spread_points,
            point=symbol_spec.point,
            max_entry_gap_usd=settings.demo_max_entry_gap_usd,
            max_entry_gap_r=settings.demo_max_entry_gap_r,
        )
        evaluated_candidates = _annotate_experimental_execution_scope(
            evaluated_candidates,
            settings=settings,
            now=now,
        )
        if quote_error is not None:
            for candidate in evaluated_candidates:
                if candidate.get("execution_readiness") not in (
                    "NOT_ACTIONABLE",
                    "EXPIRED_OR_INVALID_TIME",
                ):
                    candidate["execution_readiness"] = "STALE_QUOTE"
                    candidate["execution_reason"] = quote_error
        strategy_history = None
        if account and account_check.allowed:
            with suppress(MT5UnavailableError, sqlite3.Error, ValueError):
                strategy_history = demo_strategy_history(gateway, settings, now, account.currency)
            strategy_history = _hold(f"history:{account.login}", strategy_history)
        return {
            "demo_strategy_history": strategy_history,
            "connected": True,
            "demo_verified": account_check.allowed,
            "guard_reasons": account_check.reasons,
            "account": {
                "server": account.server if account else None,
                "currency": account.currency if account else None,
                "balance": account.balance if account else None,
                "equity": account.equity if account else None,
            },
            "tick": tick,
            "quote_clock": {
                "valid": quote_error is None,
                "configured_offset_seconds": settings.mt5_tick_timestamp_offset_seconds,
                "raw_age_seconds": round(raw_quote_age, 2),
                "adjusted_age_seconds": round(adjusted_quote_age, 2),
                "valid_until": (
                    (now + timedelta(
                        seconds=_DASHBOARD_QUOTE_MAX_AGE_SECONDS - adjusted_quote_age
                    )).isoformat()
                    if quote_error is None else None
                ),
                "error": quote_error,
            },
            "analysis": analysis.to_dict(),
            "phase1_shadow": phase1_shadow,
            "phase1_shadow_error": phase1_shadow_error,
            "experimental_error": experimental_error,
            "experimental_candidates": evaluated_candidates,
            "profit_goal": {
                "target_usd": settings.fixed_target_usd,
                "volume_lots": settings.fixed_target_volume_lots,
                "required_points": round(minimum_target_distance / symbol_spec.point, 2),
                "required_price_distance": round(minimum_target_distance, 5),
                "plan_target_profit_usd": (
                    round(plan_target_profit, 2) if plan_target_profit is not None else None
                ),
            },
        }


def build_overview() -> dict[str, Any]:
    settings = Settings()
    recent_audit = _audit_tail(settings.audit_log)
    try:
        live = _live_state(settings)
    except Exception as exc:
        now = datetime.now(UTC)
        try:
            candidates = _annotate_experimental_execution_scope(
                _read_dashboard_signals(settings, now), settings=settings, now=now,
            )
            for candidate in candidates:
                if candidate.get("qualification_status") == "QUALIFIED":
                    candidate["execution_readiness"] = "STALE_QUOTE"
                    candidate["execution_reason"] = "Waiting for a fresh broker quote"
            experimental_error = None
        except Exception as journal_error:
            candidates = []
            experimental_error = f"{type(journal_error).__name__}: {journal_error}"
        live = {
            "connected": False,
            "demo_verified": False,
            "guard_reasons": [str(exc)],
            "account": None,
            "tick": None,
            "quote_clock": {
                "valid": False,
                "configured_offset_seconds": settings.mt5_tick_timestamp_offset_seconds,
                "raw_age_seconds": None,
                "adjusted_age_seconds": None,
                "error": "Live market connection unavailable",
            },
            "analysis": None,
            "phase1_shadow": read_phase1_shadow_summary(settings.phase1_shadow_db),
            "phase1_shadow_error": "Live market unavailable; virtual positions were not advanced",
            "experimental_error": experimental_error,
            "experimental_candidates": candidates,
        }
    experimental_candidates: list[dict[str, Any]] = live.get("experimental_candidates", [])
    displayed = {candidate["event_id"]: candidate for candidate in experimental_candidates}
    setup_store = ShadowSetupStore(settings.experimental_signal_db)
    try:
        for record in setup_store.dashboard_records(
            datetime.now(UTC), settings.experimental_signal_history_limit,
        ):
            current = displayed.get(record["event_id"])
            if current is None:
                experimental_candidates.append({
                    **record, "historical_signal": True, "execution_scope": "SHADOW_ONLY",
                })
            else:
                current["shadow_outcome"] = record["shadow_outcome"]
    except sqlite3.Error as exc:
        live["experimental_error"] = f"Shadow setup history unavailable: {exc}"
    shadow_store = ShadowStore(settings.shadow_db)
    total, pending, completed = shadow_store.counts()
    pakistan_now = datetime.now(ZoneInfo("Asia/Karachi"))
    pakistan_start = pakistan_now.replace(hour=0, minute=0, second=0, microsecond=0)
    setup_shadow_performance: dict[str, dict[str, Any]] | None = None
    setup_shadow_trades: dict[str, list[dict[str, Any]]] | None = None
    focused_trade_history: dict[str, Any] | None = None
    opening_range_trial: dict[str, Any] | None = None
    with suppress(sqlite3.Error):
        setup_shadow_performance = setup_store.closed_performance(pakistan_start, pakistan_now)
    with suppress(sqlite3.Error):
        setup_shadow_trades = setup_store.recent_trades(pakistan_now)
    with suppress(sqlite3.Error):
        focused_trade_history = read_focused_trade_history(
            settings.experimental_signal_db, settings.symbol, pakistan_now,
            demo_rules=_demo_portfolio_rules(settings),
        )
    with suppress(sqlite3.Error):
        opening_range_trial = read_opening_range_trial(
            settings.experimental_signal_db, settings.symbol,
        )
    today_candidates = shadow_store.recent_since(pakistan_start.astimezone(UTC).isoformat())
    backtest = _read_latest_json("data/reports/*_baseline_*.json")
    if backtest is not None:
        backtest.pop("trades_detail", None)
    entry_quality = _read_latest_json("data/reports/*_entry_quality_*.json")
    volume_zone_ab = _read_latest_json("data/reports/*_volume_zone_ab_*.json")
    fixed_target = _read_latest_json("data/reports/*_fixed_target_*.json")
    advanced_strategy = _read_latest_json("data/reports/*_advanced_strategy_*.json")
    candidate_model = _read_latest_json("artifacts/models/*_candidate_quality/metadata.json")
    phase3_diagnostics = _read_latest_json("data/reports/*_phase3_diagnostics_*.json")
    phase3_ml = _read_latest_json("data/reports/*_phase3_ml_*.json")
    intraday_study = _read_latest_json("data/reports/*_intraday_opportunities_*.json")
    scalper_study = _read_latest_json("data/reports/*_scalper_v2_*.json")
    micro_scalper_study = _read_latest_json("data/reports/micro_scalper_audit_*.json")
    micro_scalper_sensitivity = _read_latest_json("data/reports/micro_scalper_sensitivity_*.json")
    if micro_scalper_sensitivity is not None:
        selected_name = micro_scalper_sensitivity.get("selected_on_development_only")
        selected_development = (
            micro_scalper_sensitivity.get("development", {}).get(selected_name, {})
            if selected_name
            else {}
        )
        selected_expectancy = selected_development.get("performance", {}).get("expectancy")
        if selected_expectancy is None or float(selected_expectancy) <= 0:
            micro_scalper_sensitivity["status"] = "INCONCLUSIVE"
    experimental_summary = ExperimentalSignalStore(settings.experimental_signal_db).summary(
        pakistan_start,
        limit=settings.experimental_signal_history_limit,
    )
    demo_execution = read_demo_execution_summary(settings.demo_execution_db)
    try:
        ema_since = pakistan_start - timedelta(days=1)
        ema_diagnostics = read_ema_diagnostics(
            settings.experimental_signal_db, settings.symbol, limit=576, since=ema_since,
        )
        ema_diagnostics["today"] = pakistan_now.date().isoformat()
        attach_ema_results(
            ema_diagnostics, settings, ema_since, live.get("demo_strategy_history") or {},
        )
    except (sqlite3.Error, ValueError):
        ema_diagnostics = {"alignment": None, "events": [], "error": "EMA journal unavailable"}
    try:
        ema_wick_shadow = read_ema_wick_shadow(
            settings.experimental_signal_db, settings.symbol, closed_since=pakistan_start,
        )
    except (sqlite3.Error, ValueError):
        ema_wick_shadow = {"error": "Wick retest journal unavailable"}
    try:
        forward_exits = read_forward_exits(
            settings.experimental_signal_db, settings.symbol, closed_since=pakistan_start,
        )
    except (sqlite3.Error, ValueError):
        forward_exits = {"error": "Forward exit journal unavailable"}
    try:
        three_candle_shadow = read_three_candle_shadow(
            settings.experimental_signal_db, settings.symbol,
        )
    except (sqlite3.Error, ValueError):
        three_candle_shadow = []
    try:
        four_candle_shadow = read_four_candle_shadow(
            settings.experimental_signal_db, settings.symbol,
        )
    except (sqlite3.Error, ValueError):
        four_candle_shadow = {"error": "Four-candle shadow journal unavailable"}
    dual_rsi_timeframes: list[dict[str, Any]] = []
    if settings.dual_rsi_research_enabled:
        with suppress(sqlite3.Error, ValueError):
            dual_rsi_timeframes = read_dual_rsi(
                settings.experimental_signal_db, settings.symbol,
                since=pakistan_start - timedelta(days=21),
                today_since=pakistan_start,
            )
    micro_scalper = MicroScalperAuditLedger(settings.micro_scalper_audit_db).summary()
    basket_scalper = BasketPaperLedger(settings.basket_scalper_db, basket_rules(settings)).summary()
    basket_scalper["enabled"] = settings.basket_scalper_paper_enabled
    if (
        settings.phase3_enabled
        and settings.phase3_dashboard_enabled
        and settings.phase3_paper_trading_enabled
    ):
        paper = PaperLedger(
            settings.phase3_paper_db,
            initial_balance=settings.phase3_virtual_initial_balance,
        ).summary()
    else:
        paper = {
            "simulated": True,
            "enabled": False,
            "account": {
                "initial_balance": settings.phase3_virtual_initial_balance,
                "balance": settings.phase3_virtual_initial_balance,
                "equity": settings.phase3_virtual_initial_balance,
                "peak_equity": settings.phase3_virtual_initial_balance,
                "drawdown": 0.0,
                "open_positions": 0,
                "closed_trades": 0,
                "realized_pnl": 0.0,
                "unrealized_pnl": 0.0,
                "transaction_costs": 0.0,
                "stale_positions": 0,
                "currency": "USD",
                "open_risk_amount": 0.0,
                "risk_utilization": 0.0,
            },
            "candidate_gate_records": [],
            "open_positions": [],
            "closed_trades": [],
        }
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "READ_ONLY_SHADOW",
        "orders_available": False,
        "live": live,
        "phase1_shadow": live.get(
            "phase1_shadow", read_phase1_shadow_summary(settings.phase1_shadow_db)
        ),
        "shadow": {
            "total": total,
            "pending": pending,
            "completed": completed,
            "recent": shadow_store.recent(12),
            "today_total": len(today_candidates),
            "today_recent": today_candidates,
            "journal_timezone": "Asia/Karachi",
        },
        "experimental_virtual_observations": read_virtual_summary(
            "data/experimental_virtual_observations.sqlite"
        ),
        "fibonacci_engulfing_virtual_observations": read_virtual_summary(
            settings.fibonacci_engulfing_virtual_db
        ),
        "hedging_v1_shadow": _hedging_v1_state(settings),
        "demo_execution": {
            "enabled": settings.demo_auto_execution_enabled,
            "protected_stops_required": not settings.demo_unprotected_test_mode,
            "account_scope": "ALLOWLISTED_XM_DEMO_ONLY",
            "strategies": _demo_strategies(settings),
            "multi_strategy": {
                "per_strategy": settings.demo_multi_max_per_strategy,
                "total": settings.demo_multi_max_open,
                "switched_off": _switched_off(settings),
            } if settings.demo_multi_strategy_enabled else None,
            "portfolio": _portfolio_mode(settings),
            # What the practice portfolio may take: the demo's list and the practice-only rules.
            "practice_strategies": [
                *settings.demo_portfolio_strategies, *settings.shadow_portfolio_extra_strategies,
            ] if settings.demo_portfolio_strategies else None,
            "strategy_history": live.get("demo_strategy_history"),
            **demo_execution,
        },
        "ema_diagnostics": ema_diagnostics,
        "ema_wick_shadow": ema_wick_shadow,
        "forward_exits": forward_exits,
        "three_candle_shadow": three_candle_shadow,
        "four_candle_shadow": four_candle_shadow,
        "dual_rsi": {
            "enabled": settings.dual_rsi_research_enabled, "timeframes": dual_rsi_timeframes,
            "today_start": pakistan_start.isoformat(),
        },
        "micro_scalper": micro_scalper,
        "strategy_registry": _strategy_registry(
            settings, micro_scalper, recent_audit if live.get("demo_verified") else None,
        ),
        "micro_scalper_study": micro_scalper_study,
        "micro_scalper_sensitivity": micro_scalper_sensitivity,
        "experimental_signals": {
            "enabled": settings.experimental_signal_feed_enabled,
            "phase2_enabled": settings.experimental_phase2_feed_enabled,
            "phase5_enabled": settings.experimental_phase5_feed_enabled,
            "max_signal_age_seconds": settings.demo_max_signal_age_seconds,
            "scalper_v2_enabled": settings.scalper_research_enabled,
            "scalper_m1_confirmation_enabled": settings.scalper_m1_confirmation_enabled,
            "optional_h1_intraday_enabled": (settings.experimental_intraday_confirmation_enabled),
            "label": "UNPROMOTED RESEARCH CANDIDATES",
            "orders_available": False,
            "today": experimental_summary,
            "closed_shadow_today": setup_shadow_performance,
            "recent_shadow_trades": setup_shadow_trades,
            "focused_trade_history": focused_trade_history,
            "opening_range_trial": opening_range_trial,
            "current": experimental_candidates,
            "unique_opportunities": unique_opportunities(list(displayed.values())),
            "runtime_error": live.get("experimental_error"),
            "historical_research_audit": (
                intraday_study.get("candidate_frequency_audit")
                if intraday_study is not None
                else None
            ),
            "column_mapping": {
                "phase5_primary": "native closed M5",
                "legacy_m15_prefix": (
                    "Within Phase 5 only, legacy m15_* names contain the primary M5 "
                    "features; context_m15_* contains the last closed M15 candle."
                ),
                "context": "closed M15/H1/H4 available at the M5 decision time",
            },
        },
        "backtest": backtest,
        "entry_quality": entry_quality,
        "volume_zone_ab": volume_zone_ab,
        "fixed_target": fixed_target,
        "advanced_strategy": advanced_strategy,
        "scalper_study": scalper_study,
        "basket_scalper": basket_scalper,
        "candidate_model": candidate_model,
        "phase3": {
            "experimental": True,
            "enabled": settings.phase3_enabled,
            "auto_paper_enabled": settings.phase3_auto_paper_enabled,
            "execution_mode": "AUTOMATIC_VIRTUAL_PAPER_ONLY"
            if settings.phase3_auto_paper_enabled
            else "DISABLED",
            "diagnostics": phase3_diagnostics,
            "candidate_quality": phase3_ml,
            "paper": paper,
            "orders_available": False,
        },
        "audit": recent_audit,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mode": "READ_ONLY_SHADOW",
        "orders_available": False,
        "time": datetime.now(UTC).isoformat(),
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    global _cache_time, _cache_value
    with _cache_lock:
        # Entry-readiness is quote-sensitive. Keep this shorter than the dashboard's
        # five-second signal poll so a returned-to-entry setup is not shown as missed.
        if _cache_value is not None and monotonic() - _cache_time < 3:
            return _cache_value
        value = build_overview()
        _cache_value = _hold("overview", value if value["live"]["connected"] else None) or value
        _cache_time = monotonic()
        return _cache_value


@app.post("/api/micro-scalper/direction-control")
def update_micro_direction_control(
    request: MicroDirectionControlRequest,
) -> dict[str, Any]:
    """Toggle demo entry directions; this endpoint never submits or closes orders."""
    global _cache_time, _cache_value
    if not request.confirm_demo_only:
        raise HTTPException(status_code=400, detail="Explicit DEMO-only confirmation is required")
    settings = Settings()
    if (request.buy_enabled or request.sell_enabled) and (
        not settings.demo_auto_execution_enabled or not settings.micro_scalper_demo_enabled
        or settings.rsi_reversed_m5_demo_only
    ):
        raise HTTPException(status_code=409, detail="Protected micro-scalper demo mode is disabled")
    if request.buy_enabled or request.sell_enabled:
        try:
            with _mt5_lock, ReadOnlyMT5Gateway(
                settings.mt5_path,
                bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
            ) as gateway:
                account = gateway.account()
            guard = DemoAccountGuard(
                settings.allowed_demo_logins, settings.allowed_demo_servers
            ).inspect_for_execution(account)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Unable to verify XM demo account: {type(exc).__name__}",
            ) from exc
        if not guard.allowed:
            raise HTTPException(
                status_code=403,
                detail="XM demo verification failed: " + "; ".join(guard.reasons),
            )
    controls = MicroScalperAuditLedger(settings.micro_scalper_audit_db).set_direction_controls(
        buy_enabled=request.buy_enabled,
        sell_enabled=request.sell_enabled,
        now=datetime.now(UTC),
        updated_by="dashboard-demo-control",
    )
    with _cache_lock:
        _held.pop("overview", None)  # the next answer must show the new setting
        _cache_value = None
        _cache_time = 0.0
    return {
        "status": "UPDATED",
        "mode": "ALLOWLISTED_XM_DEMO_ONLY",
        "orders_submitted": False,
        "controls": controls,
    }


@app.post("/api/demo-strategies/switch")
def switch_demo_strategies(request: DemoStrategySwitchRequest) -> dict[str, Any]:
    """Allow or stop new demo entries per strategy; never submits or closes orders.

    The demo monitor checks the account, Algo Trading and every risk limit before each order.
    """
    global _cache_time, _cache_value
    if not request.confirm_demo_only:
        raise HTTPException(status_code=400, detail="Explicit DEMO-only confirmation is required")
    settings = Settings()
    if settings.demo_multi_strategy_enabled:
        allowed = set(settings.demo_multi_strategies)
    elif settings.demo_shadow_portfolio_enabled:
        allowed = {PORTFOLIO_DEMO_SWITCH}
    else:
        raise HTTPException(status_code=409, detail="No demo mode with switches is on")
    names = set(request.strategies)
    if not names or names - allowed:
        raise HTTPException(status_code=422, detail="Not a connected demo strategy")
    now = datetime.now(UTC)
    try:
        set_switches(settings.demo_execution_db, sorted(names), enabled=request.enabled, now=now)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=503, detail="The switch was not saved. Try again.",
        ) from exc
    AuditLog(settings.audit_log).append(
        "demo_strategy_switch", {"strategies": sorted(names), "enabled": request.enabled},
    )
    with _cache_lock:
        _held.pop("overview", None)  # the next answer must show the new setting
        _cache_value = None
        _cache_time = 0.0
    return {"enabled": request.enabled, "switched_off": _switched_off(settings)}


@app.get("/api/hedging-v1")
def hedging_v1_overview() -> dict[str, Any]:
    """GOLD_HEDGING_V1 shadow overview - read only, never executes."""
    return _hedging_v1_state(Settings())


def _hedging_v1_state(settings: Settings) -> dict[str, Any]:
    now = datetime.now(UTC)

    if not (settings.hedging_v1_enabled and settings.hedging_v1_shadow_only):
        return {
            "enabled": False,
            "mode": "DISABLED",
            "orders_available": False,
            "shadow": {
                "total": 0,
                "active": 0,
                "closed": 0,
                "expired": 0,
                "invalidated": 0,
                "rejected": 0,
                "today_total": 0,
                "performance": {
                    "trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "win_rate": None,
                    "net_profit": 0.0,
                    "avg_pnl": 0.0,
                    "max_win": 0.0,
                    "max_loss": 0.0,
                    "maximum_drawdown": 0.0,
                    "avg_mfe": 0.0,
                    "avg_mae": 0.0,
                },
                "recent": [],
                "current": None,
                "monitor": None,
            },
            "config": {
                "min_drawdown_usd": settings.hedging_v1_min_drawdown_usd,
                "max_hedge_ratio": settings.hedging_v1_max_hedge_ratio,
                "min_reward_risk": settings.hedging_v1_min_reward_risk,
                "max_hedge_age_bars": settings.hedging_v1_max_hedge_age_bars,
                "require_structure_confirmation": (
                    settings.hedging_v1_require_structure_confirmation
                ),
                "shadow_only": settings.hedging_v1_shadow_only,
                "magic_number": settings.hedging_v1_magic_number,
            },
            "notice": (
                "GOLD_HEDGING_V1 is disabled. "
                "Enable GOLDBOT_HEDGING_V1_ENABLED=true to activate shadow tracking."
                if not settings.hedging_v1_enabled
                else "GOLD_HEDGING_V1 requires shadow-only mode."
            ),
        }

    shadow = read_hedging_shadow_summary(settings.hedging_v1_shadow_db, now=now)

    return {
        "enabled": True,
        "mode": "SHADOW_ONLY",
        "orders_available": False,
        "shadow": shadow,
        "config": {
            "min_drawdown_usd": settings.hedging_v1_min_drawdown_usd,
            "max_hedge_ratio": settings.hedging_v1_max_hedge_ratio,
            "min_reward_risk": settings.hedging_v1_min_reward_risk,
            "max_hedge_age_bars": settings.hedging_v1_max_hedge_age_bars,
            "require_structure_confirmation": settings.hedging_v1_require_structure_confirmation,
            "shadow_only": settings.hedging_v1_shadow_only,
            "magic_number": settings.hedging_v1_magic_number,
        },
        "notice": (
            "GOLD_HEDGING_V1 runs in SHADOW-ONLY mode. "
            "It cannot execute orders or modify existing positions."
        ),
    }


def _chart_data(
    settings: Settings, timeframe: Timeframe, count: int, now: datetime,
) -> tuple[pd.DataFrame, str, str | None]:
    token = settings.oanda_practice_token
    fallback = bool(token and token.get_secret_value().strip()) and (
        settings.symbol.upper() in {"GOLD", "XAUUSD", "XAU_USD"}
    )
    frame = None
    try:
        with _mt5_lock, ReadOnlyMT5Gateway(
            settings.mt5_path,
            bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        ) as gateway:
            bars = gateway.bars(settings.symbol, timeframe, count)
            frame = only_closed_bars(bars, timeframe, now)
            if not fallback:
                return frame, "MT5", None
            validated_quote_age(
                int(gateway.tick(settings.symbol)["time_msc"]), datetime.now(UTC),
                settings.mt5_tick_timestamp_offset_seconds, max_age=60,
            )
            if now - frame["time"].iloc[-1] <= 2 * TIMEFRAME_DURATION[timeframe]:
                return frame, "MT5", None
    except (MT5UnavailableError, ValueError):
        if not fallback:
            raise

    assert token is not None
    try:
        backup = practice_gold_bars(token, timeframe, count, now)
    except ValueError:
        if frame is None:
            raise
        return frame, "MT5", "XM and OANDA are unavailable. Showing the last saved XM candles."
    if now - backup["time"].iloc[-1] > 2 * TIMEFRAME_DURATION[timeframe]:
        if frame is not None and frame["time"].iloc[-1] >= backup["time"].iloc[-1]:
            return frame, "MT5", "Both feeds are stale. Showing the last saved XM candles."
        return backup, "OANDA_PRACTICE", "OANDA Practice candles are stale."
    return backup, "OANDA_PRACTICE", None


@app.get("/api/chart")
def chart_candles(
    timeframe: str = Query(default="M15", pattern="^(M5|M15|M30|H1|H4|D1)$"),
    limit: int = Query(default=200, ge=30, le=500),
) -> dict[str, Any]:
    """Read-only broker OHLC candles; never sends orders or exposes account secrets."""
    settings = Settings()
    try:
        tf = Timeframe(timeframe)
        count = max(settings.m5_bars, limit + 100) if tf == Timeframe.M5 else limit + 2
        frame, source, notice = _chart_data(settings, tf, count, datetime.now(UTC))
        if tf == Timeframe.M5:
            frame = add_features(frame)

        def serialize_candle(row: Any) -> dict[str, float | int | str | None]:
            candle: dict[str, float | int | str | None] = {
                "time": int(pd.Timestamp(row.time).timestamp()),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
            }
            if tf == Timeframe.M5:
                candle["ema_9"] = float(row.ema_9) if pd.notna(row.ema_9) else None
                candle["ema_21"] = float(row.ema_21) if pd.notna(row.ema_21) else None
                candle["ema_cross"] = (
                    "BULLISH" if row.ema_9_cross_up else "BEARISH" if row.ema_9_cross_down else None
                )
            return candle

        candles = [serialize_candle(row) for row in frame.tail(limit).itertuples(index=False)]
        return {
            "symbol": settings.symbol,
            "timeframe": timeframe,
            "candles": candles,
            "source": source,
            "notice": notice,
            "closed_candles_only": True,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Chart data unavailable: {type(exc).__name__}"
        ) from exc
