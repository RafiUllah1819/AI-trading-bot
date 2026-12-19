"""Fast, read-only MT5 monitoring for the paper basket scalper."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Any

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.quote_clock import validated_quote_age
from goldbot.experimental.feed import ExperimentalSignalStore
from goldbot.experimental.readiness import assess_candidates
from goldbot.safety.demo_guard import DemoAccountGuard
from goldbot.scalper.basket import BasketPaperLedger, BasketRules


def basket_rules(settings: Settings) -> BasketRules:
    return BasketRules(
        fixed_lot=settings.basket_scalper_fixed_lot,
        maximum_legs=settings.basket_scalper_max_legs,
        profit_target_usd=settings.basket_scalper_profit_target_usd,
        profit_lock_trigger_usd=settings.basket_scalper_profit_lock_trigger_usd,
        profit_retrace_usd=settings.basket_scalper_profit_retrace_usd,
        maximum_loss_usd=settings.basket_scalper_max_loss_usd,
        maximum_hold_minutes=settings.basket_scalper_max_hold_minutes,
        add_step_usd=settings.basket_scalper_add_step_usd,
        candidate_max_age_seconds=settings.basket_scalper_candidate_max_age_seconds,
        cooldown_minutes=settings.basket_scalper_cooldown_minutes,
        maximum_daily_baskets=settings.basket_scalper_max_daily_baskets,
        maximum_daily_loss_usd=settings.basket_scalper_max_daily_loss_usd,
    )


def run_basket_cycle(
    settings: Settings,
    gateway: ReadOnlyMT5Gateway | None = None,
) -> dict[str, Any]:
    """Advance the virtual basket using a fresh broker tick; never place an order."""
    if not settings.basket_scalper_paper_enabled:
        raise ValueError("Enable GOLDBOT_BASKET_SCALPER_PAPER_ENABLED")
    if not settings.experimental_signal_feed_enabled:
        raise ValueError("The experimental signal feed must be enabled")

    own_gateway = gateway is None
    active_gateway = gateway or ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    )
    if own_gateway:
        active_gateway.connect()
    try:
        now = datetime.now(UTC)
        account = active_gateway.account()
        check = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect_for_execution(account)
        if not check.allowed:
            raise ValueError("Demo account verification failed: " + "; ".join(check.reasons))
        spec = active_gateway.symbol_spec(settings.symbol)
        tick = active_gateway.tick(settings.symbol)
        quote_age = validated_quote_age(
            int(tick["time_msc"]),
            now,
            settings.mt5_tick_timestamp_offset_seconds,
            max_age=15,
            max_future=5,
        )
        recent = ExperimentalSignalStore(settings.experimental_signal_db).summary(
            now - timedelta(hours=4), limit=settings.experimental_signal_history_limit
        )["recent"]
        evaluated = assess_candidates(
            recent,
            tick,
            now,
            max_spread_points=settings.max_spread_points,
            point=spec.point,
        )
        result = BasketPaperLedger(settings.basket_scalper_db, basket_rules(settings)).update(
            evaluated,
            bid=float(tick["bid"]),
            ask=float(tick["ask"]),
            point=spec.point,
            max_spread_points=settings.max_spread_points,
            spec=spec,
            now=now,
        )
        result.update(
            {
                "timestamp": now.isoformat(),
                "quote_age_seconds": round(quote_age, 3),
                "candidates_checked": len(evaluated),
                "paper_enabled": True,
                "account_scope": "ALLOWLISTED_DEMO_READ_ONLY",
            }
        )
        return result
    finally:
        if own_gateway:
            active_gateway.disconnect()


def monitor_basket_forever(settings: Settings, *, poll_seconds: float = 2.0) -> None:
    if poll_seconds < 1.0:
        raise ValueError("poll_seconds must be >= 1")
    gateway = ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    )
    gateway.connect()
    last_report = 0.0
    try:
        while True:
            try:
                result = run_basket_cycle(settings, gateway)
                clock = time.monotonic()
                if result["action"] != "NO_ACTION" or clock - last_report >= 30:
                    print(result, flush=True)
                    last_report = clock
            except Exception as exc:
                print({"basket_monitor_error": f"{type(exc).__name__}: {exc}"}, flush=True)
            time.sleep(poll_seconds)
    finally:
        gateway.disconnect()
