"""Narrow promotion gate for the closed-candle RSI demo strategy.

The research feed remains shadow-only.  This module creates an execution copy
only for a newly closed M5/M15 RSI(14) recovery-cross candidate selected by the
explicit RSI demo monitor.  Historical catch-up records never pass this gate.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

RSI_REVERSE_PIPELINE = "RSI_REVERSE_DEMO"
RSI_REVERSE_ATR_PIPELINE = "RSI_REVERSE_ATR_DEMO"
RSI_REVERSE_ATR_STRATEGY = "m5_rsi14_reversal_reversed_atr_demo"
RSI_REVERSE_ATR_REWARD_RISK = 1.5
RSI_REVERSE_M5_FIXED_STRATEGY = "m5_rsi14_reversal_reversed_fixed_2tp_7sl_demo"
RSI_REVERSE_M5_FIXED_STOP = 7.0
RSI_REVERSE_STOP = 8.0
RSI_REVERSE_TARGET = 2.0


def _stamp(value: object) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def promote_fresh_rsi_candidates(
    candidates: list[dict[str, Any]],
    *,
    now: datetime,
    max_age_seconds: int,
    allow_sweep_mss_buy: bool = False,
    reverse_reversal: bool = False,
    reverse_atr_m5: bool = False,
    reverse_fixed_m5: bool = False,
) -> list[dict[str, Any]]:
    """Return execution copies of fresh RSI candidates and nothing else."""
    if now.tzinfo is None:
        raise ValueError("current time must be timezone-aware")
    if max_age_seconds <= 0:
        raise ValueError("maximum signal age must be positive")
    current = now.astimezone(UTC)
    promoted: list[dict[str, Any]] = []
    for candidate in candidates:
        strategy = str(candidate.get("strategy_name") or "")
        timeframe = str(candidate.get("source_timeframe") or "")
        pipeline = str(candidate.get("pipeline") or "")
        sweep_mss = pipeline == "RSI_SWEEP_MSS_M5_BUY_SHADOW"
        if sweep_mss:
            if (
                not allow_sweep_mss_buy
                or strategy != "m5_rsi14_sweep_mss_buy_shadow"
                or timeframe != "M5"
                or candidate.get("direction") != "BUY"
                or not candidate.get("structure_event_ids")
            ):
                continue
        else:
            if pipeline != "RSI_REVERSAL_SHADOW":
                continue
            if strategy not in {
                "m5_rsi14_reversal_shadow",
                "m15_rsi14_reversal_shadow",
                "m5_rsi14_reversal_ema50_shadow",
                "m15_rsi14_reversal_ema50_shadow",
            }:
                continue
            if timeframe not in {"M5", "M15"}:
                continue
        if (
            candidate.get("qualification_status") != "QUALIFIED"
            or candidate.get("historical_signal")
        ):
            continue
        if candidate.get("direction") not in {"BUY", "SELL"}:
            continue
        detected = _stamp(candidate.get("detection_timestamp"))
        expiry = _stamp(candidate.get("expiry"))
        if detected is None or expiry is None:
            continue
        age = (current - detected).total_seconds()
        if age < 0 or age > max_age_seconds or expiry <= current:
            continue
        execution_copy = dict(candidate)
        execution_copy.update(
            {
                "pipeline": (
                    "RSI_SWEEP_MSS_M5_BUY_DEMO" if sweep_mss else "RSI_REVERSAL_DEMO"
                ),
                "execution_eligible": True,
                "research_only": False,
                "orders_available": True,
                "demo_promotion_source": pipeline,
                # Candle OHLC is bid-like, while a BUY fills at ask. Preserve
                # the original stop and entry-gap check, then rebuild the TP
                # from the executable quote so BUY and SELL use the same R.
                "reprice_target_at_execution": True,
            }
        )
        if reverse_atr_m5 and strategy == "m5_rsi14_reversal_shadow" and timeframe == "M5":
            entry, stop = candidate.get("entry"), candidate.get("rsi_reversed_stop")
            if not isinstance(entry, (int, float)) or not isinstance(stop, (int, float)):
                continue
            source_direction = candidate["direction"]
            sign = -1 if source_direction == "BUY" else 1
            risk = sign * (entry - stop)
            target = entry + sign * risk * RSI_REVERSE_ATR_REWARD_RISK
            if risk <= 0 or not all(
                math.isfinite(price) and price > 0 for price in (entry, stop, target)
            ):
                continue
            execution_copy.update({
                "pipeline": RSI_REVERSE_ATR_PIPELINE,
                "strategy_name": RSI_REVERSE_ATR_STRATEGY,
                "source_strategy_name": strategy,
                "source_direction": source_direction,
                "direction": "BUY" if sign == 1 else "SELL",
                "stop_loss": stop,
                "take_profit": target,
                "reward_risk": RSI_REVERSE_ATR_REWARD_RISK,
            })
        elif (reverse_reversal and not sweep_mss) or (
            reverse_fixed_m5 and strategy == "m5_rsi14_reversal_shadow" and timeframe == "M5"
        ):
            entry = candidate.get("entry")
            if not isinstance(entry, (int, float)):
                continue
            source_direction = candidate["direction"]
            sign = -1 if source_direction == "BUY" else 1
            fixed_m5 = reverse_fixed_m5 and strategy == "m5_rsi14_reversal_shadow"
            stop_distance = RSI_REVERSE_M5_FIXED_STOP if fixed_m5 else RSI_REVERSE_STOP
            execution_copy.update({
                "pipeline": RSI_REVERSE_PIPELINE,
                "strategy_name": (
                    RSI_REVERSE_M5_FIXED_STRATEGY if fixed_m5
                    else f"{timeframe.lower()}_rsi14_reversal_reversed_demo"
                ),
                "source_strategy_name": strategy,
                "source_direction": source_direction,
                "direction": "BUY" if sign == 1 else "SELL",
                "stop_loss": entry - sign * stop_distance,
                "take_profit": entry + sign * RSI_REVERSE_TARGET,
                "reward_risk": RSI_REVERSE_TARGET / stop_distance,
                "reprice_target_at_execution": False,
            })
        promoted.append(execution_copy)
    ordered = sorted(
        promoted,
        key=lambda item: (
            str(item["detection_timestamp"]),
            item["pipeline"] == RSI_REVERSE_ATR_PIPELINE
            or item["strategy_name"] == RSI_REVERSE_M5_FIXED_STRATEGY,
            item["pipeline"] == "RSI_SWEEP_MSS_M5_BUY_DEMO",
            str(item["event_id"]),
        ),
        reverse=True,
    )
    # A reversal takes priority for the same M5 cross when enabled. Otherwise,
    # the structure-confirmed BUY takes priority over its plain RSI BUY copy.
    unique: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in ordered:
        key = (
            str(item["detection_timestamp"]),
            str(item["source_timeframe"]),
            str(item.get("source_direction", item["direction"])),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique
