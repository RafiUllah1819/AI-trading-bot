"""Narrow promotion of freshly evaluated EMA strategies for the XM demo monitor."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from goldbot.config import Settings
from goldbot.phase5.strategies import EMACrossoverStrategy

EMA_CROSSOVER_DEMO_MAGIC = 26011298


def promote_ema_crossover_candidates(
    candidates: list[dict[str, Any]], *, now: datetime, settings: Settings,
) -> list[dict[str, Any]]:
    if not (
        settings.demo_auto_execution_enabled
        and not settings.demo_unprotected_test_mode
        and settings.phase2_ema_crossover_enabled
        and settings.ema_crossover_demo_enabled
    ):
        return []
    promoted = []
    for candidate in candidates:
        if (
            candidate.get("pipeline") != "PHASE5_M5"
            or candidate.get("source_timeframe") != "M5"
            or candidate.get("strategy_name") != EMACrossoverStrategy.strategy_id
            or candidate.get("direction") not in ("BUY", "SELL")
            or candidate.get("historical_signal") is True
        ):
            continue
        status = candidate.get("qualification_status")
        if status != "QUALIFIED" and not (
            settings.ema_crossover_demo_cross_only and status == "REJECTED"
        ):
            continue
        try:
            detection = datetime.fromisoformat(candidate["detection_timestamp"])
            expiry = datetime.fromisoformat(candidate["expiry"])
            age = (now - detection).total_seconds()
            if settings.ema_crossover_demo_cross_only:
                entry, stop, target = (
                    float(candidate[key]) for key in ("entry", "stop_loss", "take_profit")
                )
                buy = candidate["direction"] == "BUY"
                if not all(math.isfinite(price) for price in (entry, stop, target)):
                    continue
                if not (0 < stop < entry < target if buy else 0 < target < entry < stop):
                    continue
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= age <= settings.demo_max_signal_age_seconds or now >= expiry:
            continue
        promoted.append({
            **candidate,
            "pipeline": "EMA_CROSSOVER_DEMO",
            "qualification_status": "QUALIFIED",
            "execution_eligible": True,
            "research_only": False,
            "orders_available": True,
            "reprice_target_at_execution": True,
        })
    return promoted
