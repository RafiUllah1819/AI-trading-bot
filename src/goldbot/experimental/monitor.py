"""Continuous independent-strategy evaluation (read-only; no broker orders)."""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from goldbot.analysis.multi_timeframe import MultiTimeframeAnalyzer
from goldbot.config import Settings
from goldbot.data.mt5_gateway import MT5UnavailableError, ReadOnlyMT5Gateway
from goldbot.data.quote_clock import validated_quote_age
from goldbot.data.sqlite_wal import allow_reads_while_saving
from goldbot.data.validation import only_closed_bars
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.experimental.dual_rsi import record_dual_rsi_history
from goldbot.experimental.ema921_breakout_final import FINAL_RULE, advance_breakout_final
from goldbot.experimental.ema921_trend import VARIANTS
from goldbot.experimental.ema_diagnostics import record_ema_diagnostics
from goldbot.experimental.ema_retest_break import RULES, advance_ema_retest_break
from goldbot.experimental.ema_wick_shadow import Quote, record_ema_wick_shadow
from goldbot.experimental.feed import ExperimentalSignalStore, build_experimental_feed
from goldbot.experimental.forward_exits import advance_forward_exits
from goldbot.experimental.four_candle_shadow import advance_four_candle_shadow
from goldbot.experimental.opening_range_trial import advance_opening_range_trial
from goldbot.experimental.readiness import assess_candidates
from goldbot.experimental.shadow_profit_portfolio import advance_shadow_profit_portfolio
from goldbot.experimental.shadow_setups import (
    ShadowSetupStore,
    portfolio_breakeven_comparison_candidates,
)
from goldbot.experimental.three_candle_shadow import (
    Side,
    advance_three_candle_shadow,
)
from goldbot.experimental.video_cross_shadow import advance_video_cross
from goldbot.experimental.virtual_tracker import update_virtual_tracker
from goldbot.hedging.hedging_v1 import HedgingV1Strategy
from goldbot.hedging.shadow import HedgingShadowStore
from goldbot.paper.phase1_shadow import Phase1ShadowTracker, read_phase1_shadow_summary
from goldbot.phase2.domain import MarketRegime
from goldbot.phase5.strategies import EMACrossoverStrategy
from goldbot.research.timeframe_study import build_primary_table
from goldbot.risk.profit import price_distance_for_profit
from goldbot.safety.demo_guard import DemoAccountGuard


def _fresh_quote(
    settings: Settings, tick: dict[str, float | int | str] | None, now: datetime,
) -> Quote | None:
    if tick is None:
        return None
    try:
        age = validated_quote_age(
            int(tick["time_msc"]), now, settings.mt5_tick_timestamp_offset_seconds,
            max_age=settings.demo_max_tick_age_seconds,
        )
        return Quote(now - timedelta(seconds=age), float(tick["bid"]), float(tick["ask"]))
    except (ValueError, TypeError):
        return None


def _record_ema(
    settings: Settings, gateway: ReadOnlyMT5Gateway, timeframe: Timeframe,
    frame: pd.DataFrame, spec: SymbolSpec, tick: dict[str, float | int | str] | None,
) -> None:
    now = datetime.now(UTC)
    quote = _fresh_quote(settings, tick, now)
    record_ema_wick_shadow(
        settings.experimental_signal_db, settings.symbol, frame, spec, now,
        settings.max_spread_points, settings.phase1_slippage_points, timeframe=timeframe,
        quote=quote, max_quote_age_seconds=settings.demo_max_tick_age_seconds,
        read_ticks=lambda start, end: gateway.ticks(settings.symbol, start, end),
    )


def _advance_retest(
    settings: Settings, gateway: ReadOnlyMT5Gateway, m5: pd.DataFrame, spec: SymbolSpec,
    *, entries_only: bool = False,
) -> str | None:
    """The practice-only retest rules. Their errors are returned, never raised."""
    errors = []
    for rule in RULES:
        try:
            advance_ema_retest_break(
                settings.experimental_signal_db, gateway, settings.symbol, m5, spec,
                datetime.now(UTC), max_spread_points=settings.max_spread_points,
                slippage_points=settings.phase1_slippage_points, entries_only=entries_only,
                rule=rule,
            )
        except Exception as exc:  # shadow research must never stop the rest of the cycle
            errors.append(f"{rule.name}: {type(exc).__name__}: {exc}")
    return "; ".join(errors) or None


def _advance_breakout_final(
    settings: Settings, gateway: ReadOnlyMT5Gateway, m5: pd.DataFrame, spec: SymbolSpec,
    tick: dict[str, float | int | str] | None, *, entries_only: bool = False,
) -> str | None:
    """Advance the user's alignment/pullback/breakout rule without affecting XM."""
    errors = []
    for rule in (FINAL_RULE, *VARIANTS):
        try:
            now = datetime.now(UTC)
            advance_breakout_final(
                settings.experimental_signal_db, gateway, settings.symbol, m5, spec, now,
                _fresh_quote(settings, tick, now),
                max_spread_points=settings.max_spread_points,
                slippage_points=settings.phase1_slippage_points,
                entries_only=entries_only, rule=rule,
            )
        except Exception as exc:
            errors.append(f"{rule.name}: {type(exc).__name__}: {exc}")
    return "; ".join(errors) or None


def run_signal_cycle(
    settings: Settings, *, track_shadow_setups: bool = False, poll_seconds: int = 60,
) -> dict[str, Any]:
    if not settings.experimental_signal_feed_enabled:
        raise ValueError("Enable GOLDBOT_EXPERIMENTAL_SIGNAL_FEED_ENABLED")
    if not any(
        (
            settings.experimental_phase2_feed_enabled,
            settings.experimental_phase5_feed_enabled,
            settings.experimental_intraday_confirmation_enabled,
            settings.fibonacci_engulfing_research_enabled,
            settings.scalper_research_enabled,
            settings.scalper_m1_fast_research_enabled,
            settings.rsi_reversal_research_enabled,
            settings.dual_rsi_research_enabled,
            settings.rsi_sweep_mss_research_enabled,
            settings.hedging_v1_enabled and settings.hedging_v1_shadow_only,
        )
    ):
        raise ValueError("Enable at least one experimental strategy pipeline")
    now = datetime.now(UTC)
    hedging_positions: tuple[Any, ...] | None = None
    hedging_shadow: dict[str, Any] | None = None
    shadow_setups = (
        ShadowSetupStore(settings.experimental_signal_db) if track_shadow_setups else None
    )
    shadow_tick_error = None
    opening_range_trial_error = None
    ema_diagnostic_error = None
    ema_wick_shadow_error = None
    forward_exits_error = None
    video_cross_error = None
    ema_retest_break_error = None
    ema921_breakout_final_error = None
    profit_portfolio_error = None
    three_candle_errors: dict[str, str] = {}
    four_candle_errors: dict[str, str] = {}
    dual_rsi_diagnostic_error = None
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        check = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect_for_execution(account)
        if account is None or not check.allowed:
            raise ValueError("Demo account verification failed: " + "; ".join(check.reasons))
        if shadow_setups is not None:
            try:
                shadow_setups.advance(
                    gateway, settings.symbol, now, poll_seconds=poll_seconds,
                )
            except MT5UnavailableError as exc:
                shadow_tick_error = str(exc)
        spec = gateway.symbol_spec(settings.symbol)
        if track_shadow_setups and account.currency == "USD" and shadow_tick_error is None:
            try:
                advance_opening_range_trial(
                    settings.experimental_signal_db, gateway, settings.symbol, spec, now,
                )
            except (MT5UnavailableError, sqlite3.Error, ValueError) as exc:
                opening_range_trial_error = str(exc)
        all_m5 = gateway.bars(settings.symbol, Timeframe.M5, settings.m5_bars)
        closed_m5 = only_closed_bars(all_m5, Timeframe.M5, now=now)
        tick_error = None
        try:
            tick = gateway.tick(settings.symbol)
        except MT5UnavailableError as exc:
            tick = None
            tick_error = exc
        if track_shadow_setups and account.currency == "USD":
            try:
                # The original video rule was replaced by the VWAP retest; these are its variants.
                quoted_at = datetime.now(UTC)
                advance_video_cross(
                    settings.experimental_signal_db, gateway, settings.symbol, closed_m5, spec,
                    quoted_at, _fresh_quote(settings, tick, quoted_at),
                    max_spread_points=settings.max_spread_points,
                    slippage_points=settings.phase1_slippage_points,
                    balanced=True,
                )
                advance_video_cross(
                    settings.experimental_signal_db, gateway, settings.symbol, closed_m5, spec,
                    quoted_at, _fresh_quote(settings, tick, quoted_at),
                    max_spread_points=settings.max_spread_points,
                    slippage_points=settings.phase1_slippage_points,
                    hour_filtered=True,
                )
            except Exception as exc:  # shadow research must never stop the rest of the cycle
                video_cross_error = f"{type(exc).__name__}: {exc}"
            ema_retest_break_error = _advance_retest(settings, gateway, all_m5, spec)
            ema921_breakout_final_error = _advance_breakout_final(
                settings, gateway, all_m5, spec, tick,
            )
            for timeframe in (Timeframe.M3, Timeframe.M5, Timeframe.M15):
                try:
                    frame = closed_m5 if timeframe == Timeframe.M5 else only_closed_bars(
                        gateway.bars(
                            settings.symbol, timeframe,
                            settings.m15_bars if timeframe == Timeframe.M15 else settings.m5_bars,
                        ),
                        timeframe, now=now,
                    )
                except (ValueError, MT5UnavailableError, sqlite3.Error) as exc:
                    three_candle_errors[timeframe.value] = str(exc)
                    continue
                if timeframe in (Timeframe.M3, Timeframe.M5):
                    try:
                        _record_ema(settings, gateway, timeframe, frame, spec, tick)
                    except (ValueError, MT5UnavailableError, sqlite3.Error) as exc:
                        ema_wick_shadow_error = f"{timeframe.value}: {exc}"
                    try:
                        advance_four_candle_shadow(
                            settings.experimental_signal_db, settings.symbol, timeframe, frame,
                            gateway, spec, now, settings.max_spread_points,
                            settings.phase1_slippage_points,
                        )
                    except (ValueError, MT5UnavailableError, sqlite3.Error) as exc:
                        four_candle_errors[timeframe.value] = str(exc)
                directions: tuple[Side, ...] = ("SELL", "BUY")
                for side in directions:
                    try:
                        advance_three_candle_shadow(settings, frame, timeframe, spec, now,
                                                    side=side)
                    except (ValueError, sqlite3.Error) as exc:
                        three_candle_errors[f"{timeframe.value} {side}"] = str(exc)
                if timeframe in (Timeframe.M5, Timeframe.M15):
                    try:
                        advance_three_candle_shadow(
                            settings, frame, timeframe, spec, now, close_inside_variant=True,
                        )
                    except (ValueError, sqlite3.Error) as exc:
                        three_candle_errors[f"{timeframe.value} SELL close inside"] = str(exc)
        forward_m1 = None
        if track_shadow_setups and account.currency == "USD":
            try:
                forward_m1 = only_closed_bars(
                    gateway.bars(settings.symbol, Timeframe.M1, settings.m1_bars),
                    Timeframe.M1, now=now,
                )
                advance_forward_exits(settings, forward_m1, closed_m5, spec, now)
            except (ValueError, MT5UnavailableError, sqlite3.Error) as exc:
                forward_exits_error = str(exc)
        if track_shadow_setups and settings.phase2_ema_crossover_enabled:
            try:
                record_ema_diagnostics(
                    settings, gateway, account, spec, tick, closed_m5, datetime.now(UTC),
                )
            except (ValueError, MT5UnavailableError, sqlite3.Error) as exc:
                ema_diagnostic_error = str(exc)
        if tick is None:
            raise MT5UnavailableError(str(tick_error))
        if settings.hedging_v1_enabled and settings.hedging_v1_shadow_only:
            try:
                hedging_positions = gateway.positions(settings.symbol)
            except Exception as exc:
                hedging_shadow = {"error": f"{type(exc).__name__}: {exc}"}
        counts = {
            Timeframe.H4: settings.h4_bars,
            Timeframe.H1: settings.h1_bars,
            Timeframe.M15: settings.m15_bars,
        }
        if settings.fibonacci_engulfing_research_enabled:
            counts[Timeframe.M30] = settings.m30_bars
            counts[Timeframe.D1] = settings.d1_bars
        elif track_shadow_setups and settings.dual_rsi_research_enabled:
            counts[Timeframe.M30] = settings.m30_bars
        if settings.scalper_m1_confirmation_enabled or settings.scalper_m1_fast_research_enabled:
            counts[Timeframe.M1] = settings.m1_bars
        bars = {
            tf: forward_m1 if tf == Timeframe.M1 and forward_m1 is not None else
            only_closed_bars(gateway.bars(settings.symbol, tf, count), tf, now=now)
            for tf, count in counts.items()
        }
        bars[Timeframe.M5] = closed_m5
    if track_shadow_setups and settings.dual_rsi_research_enabled:
        try:
            record_dual_rsi_history(
                settings.experimental_signal_db, settings.symbol, bars, spec,
                settings.phase1_slippage_points, since=now - timedelta(days=7),
            )
        except (ValueError, sqlite3.Error) as exc:
            dual_rsi_diagnostic_error = str(exc)
    # A connected terminal can return stale historical candles after a market/data outage.
    # Never present old observations as newly qualified opportunities.
    last_m5_close = bars[Timeframe.M5]["time"].iloc[-1].to_pydatetime() + timedelta(minutes=5)
    m5_age_seconds = (now - last_m5_close).total_seconds()
    if m5_age_seconds > 20 * 60:
        raise ValueError(
            f"M5 data is stale ({int(m5_age_seconds)} seconds since last closed bar); "
            "check market hours and MT5 data feed"
        )
    quote_age = validated_quote_age(
        int(tick["time_msc"]),
        now,
        settings.mt5_tick_timestamp_offset_seconds,
        max_age=180,
        max_future=30,
    )
    if hedging_positions is not None:
        try:
            hedging_shadow = _observe_hedging(settings, bars, hedging_positions, tick, spec, now)
        except Exception as exc:
            hedging_shadow = {"error": f"{type(exc).__name__}: {exc}"}
    phase1_shadow = read_phase1_shadow_summary(settings.phase1_shadow_db, now=now)
    if settings.phase1_shadow_tracking_enabled:
        minimum_target_distance = price_distance_for_profit(
            target_profit=settings.fixed_target_usd,
            volume_lots=settings.fixed_target_volume_lots,
            tick_size=spec.tick_size,
            tick_value=spec.tick_value,
        )
        phase1_analysis = MultiTimeframeAnalyzer(
            settings.min_reward_risk,
            settings.max_spread_points,
            minimum_target_distance,
        ).analyze(settings.symbol, bars)
        phase1_shadow = Phase1ShadowTracker(settings.phase1_shadow_db).observe(
            phase1_analysis,
            now=now,
            bid=float(tick["bid"]),
            ask=float(tick["ask"]),
            closed_m15_price=float(bars[Timeframe.M15].iloc[-1]["close"]),
            volume=settings.fixed_target_volume_lots,
            tick_size=spec.tick_size,
            tick_value=(spec.tick_value_profit or spec.tick_value),
        )
    store = ExperimentalSignalStore(settings.experimental_signal_db)
    last_m1_research_candle = (
        store.latest_m1_research_candle(now - timedelta(minutes=5))
        if settings.scalper_m1_fast_research_enabled else None
    )
    candidates = build_experimental_feed(
        bars,
        settings,
        now=now,
        minimum_stop_distance=spec.stops_level * spec.point,
        last_m1_research_candle=last_m1_research_candle,
        ema_shadow_cross_only=track_shadow_setups,
    )
    candidates = store.record(candidates, now)
    if shadow_setups is not None:
        recent_quote = (
            now - timedelta(seconds=quote_age), float(tick["bid"]), float(tick["ask"]),
        ) if 0 <= quote_age <= 5 else None
        shadow_candidates = [c.to_dict() for c in candidates]
        shadow_candidates.extend(portfolio_breakeven_comparison_candidates(
            settings.experimental_signal_db, shadow_candidates, settings, spec, now,
        ))
        shadow_setups.register(
            shadow_candidates, settings, spec, account.currency, now,
            quote=recent_quote,
        )
        if account.currency == "USD":
            try:
                advance_shadow_profit_portfolio(
                    settings.experimental_signal_db, settings.symbol, now,
                    m1=forward_m1, spec=spec, slippage_points=settings.phase1_slippage_points,
                    allowed_strategies=(
                        *settings.demo_portfolio_strategies,
                        *settings.shadow_portfolio_extra_strategies,
                    ) if settings.demo_portfolio_strategies else (),
                    strategy_blocked_hours=settings.demo_portfolio_strategy_blocked_hours,
                    loss_cooldown_minutes=settings.demo_portfolio_loss_cooldown_minutes,
                    one_r_breakeven=settings.shadow_portfolio_one_r_breakeven_enabled,
                )
            except (ValueError, sqlite3.Error) as exc:
                profit_portfolio_error = str(exc)
    evaluated = assess_candidates(
        [c.to_dict() for c in candidates],
        tick,
        now,
        max_spread_points=settings.max_spread_points,
        point=spec.point,
    )
    virtual = update_virtual_tracker(
        "data/experimental_virtual_observations.sqlite", evaluated, tick, now
    )
    fibonacci_evaluated = [
        candidate
        for candidate in evaluated
        if candidate.get("pipeline") == "FIBONACCI_ENGULFING_SHADOW"
    ]
    fibonacci_virtual = update_virtual_tracker(
        settings.fibonacci_engulfing_virtual_db,
        fibonacci_evaluated,
        tick,
        now,
    )
    statuses = Counter(c.qualification_status for c in candidates)
    return {
        "timestamp": now.isoformat(),
        "symbol": settings.symbol,
        "evaluated": len(candidates),
        "statuses": dict(statuses),
        "last_m5_close": last_m5_close.isoformat(),
        "m5_age_seconds": max(0, int(m5_age_seconds)),
        "qualified": [c.to_dict() for c in candidates if c.qualification_status == "QUALIFIED"],
        "ema_crosses": [
            c.to_dict() for c in candidates
            if c.strategy_name == EMACrossoverStrategy.strategy_id
            and c.direction in {"BUY", "SELL"}
        ],
        "rejections": dict(Counter(reason for c in candidates for reason in c.rejection_reasons)),
        "virtual_observations": virtual,
        "fibonacci_virtual_observations": fibonacci_virtual,
        "phase1_shadow": phase1_shadow,
        "hedging_v1_shadow": hedging_shadow,
        "shadow_setup_tick_error": shadow_tick_error,
        "ema_diagnostic_error": ema_diagnostic_error,
        "ema_wick_shadow_error": ema_wick_shadow_error,
        "forward_exits_error": forward_exits_error,
        "video_cross_error": video_cross_error,
        "ema_retest_break_error": ema_retest_break_error,
        "ema921_breakout_final_error": ema921_breakout_final_error,
        "profit_portfolio_error": profit_portfolio_error,
        "three_candle_errors": three_candle_errors,
        "four_candle_errors": four_candle_errors,
        "opening_range_trial_error": opening_range_trial_error,
        "dual_rsi_diagnostic_error": dual_rsi_diagnostic_error,
        "orders_available": False,
        "mode": "AUTOMATIC_SIGNAL_MONITOR_ONLY",
    }


def _observe_hedging(
    settings: Settings,
    bars: dict[Timeframe, pd.DataFrame],
    positions: tuple[Any, ...],
    tick: dict[str, float | int | str],
    spec: SymbolSpec,
    now: datetime,
) -> dict[str, Any]:
    store = HedgingShadowStore(settings.hedging_v1_shadow_db)
    outcomes = store.advance_cycle(
        now, float(tick["bid"]), float(tick["ask"]), settings.fixed_target_volume_lots,
        spec.tick_size, spec.tick_value_profit or spec.tick_value,
    )
    if not positions:
        return {"qualification": "NO_OPEN_POSITIONS", "outcomes": outcomes}
    row = build_primary_table(bars, Timeframe.M15, as_of=pd.Timestamp(now)).iloc[-1]
    candidate = HedgingV1Strategy(settings=settings).evaluate(
        row, MarketRegime(str(row["market_regime"])), (), positions=positions,
    )
    if candidate.qualification_status == "SHADOW_QUALIFIED":
        store.record_candidate(candidate)
    return {
        "qualification": candidate.qualification_status,
        "reasons": candidate.rejection_reasons,
        "outcomes": outcomes,
    }


def _poll_ema_quotes(settings: Settings) -> None:
    with ReadOnlyMT5Gateway(
        settings.mt5_path, bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
        if account is None or account.currency != "USD" or not guard.inspect_for_execution(
            account,
        ).allowed:
            return
        spec = gateway.symbol_spec(settings.symbol)
        for timeframe in (Timeframe.M3, Timeframe.M5):
            try:
                frame = gateway.bars(settings.symbol, timeframe, settings.m5_bars)
                tick = gateway.tick(settings.symbol)
                _record_ema(settings, gateway, timeframe, frame, spec, tick)
            except (ValueError, MT5UnavailableError, sqlite3.Error) as exc:
                print({"ema_wick_shadow_error": f"{timeframe.value}: {exc}"}, flush=True)
                continue
            if timeframe == Timeframe.M5:
                error = _advance_retest(settings, gateway, frame, spec, entries_only=True)
                if error:
                    print({"ema_retest_break_error": error}, flush=True)
                final_error = _advance_breakout_final(
                    settings, gateway, frame, spec, tick, entries_only=True,
                )
                if final_error:
                    print({"ema921_breakout_final_error": final_error}, flush=True)


def monitor_forever(settings: Settings, *, poll_seconds: int = 60) -> None:
    if poll_seconds < 10:
        raise ValueError("poll_seconds must be >= 10")
    reads_allowed = False
    while True:
        cycle_started = time.monotonic()
        reads_allowed = reads_allowed or allow_reads_while_saving(settings.experimental_signal_db)
        try:
            result = run_signal_cycle(
                settings, track_shadow_setups=True, poll_seconds=poll_seconds,
            )
        except Exception as exc:
            result = {"monitor_error": f"{type(exc).__name__}: {exc}"}
        if settings.hedging_v1_enabled and settings.hedging_v1_shadow_only:
            hedging = result.get("hedging_v1_shadow") or {}
            error = result.get("monitor_error") or hedging.get("error")
            try:
                HedgingShadowStore(settings.hedging_v1_shadow_db).record_monitor_check(
                    now=datetime.now(UTC),
                    poll_seconds=poll_seconds,
                    status="ERROR" if error else str(hedging["qualification"]),
                    detail=error or next(iter(hedging.get("reasons") or []), None),
                )
            except Exception as exc:
                result["hedging_monitor_error"] = f"{type(exc).__name__}: {exc}"
        print(result, flush=True)
        deadline = cycle_started + poll_seconds
        while deadline - time.monotonic() > 5:
            time.sleep(5)
            if result.get("monitor_error"):
                break
            try:
                _poll_ema_quotes(settings)
            except MT5UnavailableError as exc:
                print({"ema_wick_shadow_error": str(exc)}, flush=True)
        time.sleep(max(0.0, deadline - time.monotonic()))
