"""Read-only entry feasibility diagnostics; never authorizes broker execution."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from goldbot.experimental.strategies import M5_WEIGHTED_FIXED_VERSION


def _timestamp(value: object) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)
    except (ValueError, TypeError):
        return None


def assess_candidate(
    candidate: dict[str, Any],
    tick: dict[str, Any],
    now: datetime,
    *,
    max_spread_points: float,
    point: float,
    max_entry_gap_usd: float | None = None,
    max_entry_gap_r: float = 0.1,
) -> dict[str, Any]:
    """Compute indicative current-market feasibility, separately from research qualification.

    A quote alone cannot confirm a new entry trigger, so the status is never EXECUTABLE.
    """
    result = dict(candidate)
    result["execution_readiness"] = "NOT_ACTIONABLE"
    result["execution_reason"] = "Not a qualified directional candidate"
    result["current_reward_risk"] = None
    result["broker_bid"] = None
    result["broker_ask"] = None
    result["current_entry_price"] = None
    result["entry_distance"] = None
    result["entry_tolerance"] = None
    if result.get("qualification_status") != "QUALIFIED" or result.get("direction") not in (
        "BUY",
        "SELL",
    ):
        return result
    expiry = _timestamp(result.get("expiry"))
    detected = _timestamp(result.get("detection_timestamp"))
    current = now.astimezone(UTC) if now.tzinfo else now.replace(tzinfo=UTC)
    if not expiry or not detected or current >= expiry or detected > current:
        result["execution_readiness"] = "EXPIRED_OR_INVALID_TIME"
        result["execution_reason"] = "Candidate expired or has an invalid timestamp"
        return result
    try:
        entry, stop, target = (float(result[k]) for k in ("entry", "stop_loss", "take_profit"))
        bid, ask = float(tick["bid"]), float(tick["ask"])
        values = (entry, stop, target, bid, ask, point, max_spread_points)
        if not all(math.isfinite(v) for v in values) or point <= 0 or bid <= 0 or ask < bid:
            raise ValueError("Invalid quote or price levels")
    except (ValueError, KeyError, TypeError):
        result["execution_readiness"] = "INVALID_LEVELS"
        result["execution_reason"] = "Missing or invalid price levels"
        return result
    result["broker_bid"] = round(bid, 5)
    result["broker_ask"] = round(ask, 5)
    if (ask - bid) / point > max_spread_points:
        result["execution_readiness"] = "SPREAD_TOO_WIDE"
        result["execution_reason"] = "Current broker spread exceeds the configured limit"
        return result
    direction = result["direction"]
    current_entry = ask if direction == "BUY" else bid
    original_risk = abs(entry - stop)
    tolerance = original_risk * max_entry_gap_r
    if max_entry_gap_usd is not None:
        tolerance = min(tolerance, max_entry_gap_usd)
    result["current_entry_price"] = round(current_entry, 5)
    result["entry_distance"] = round(abs(current_entry - entry), 5)
    result["entry_tolerance"] = round(tolerance, 5)
    risk = (current_entry - stop) if direction == "BUY" else (stop - current_entry)
    reward = (target - current_entry) if direction == "BUY" else (current_entry - target)
    if risk <= 0 or reward <= 0:
        result["execution_readiness"] = "PRICE_PASSED_TARGET_OR_STOP"
        result["execution_reason"] = (
            "Current quote invalidates the proposed stop or target geometry"
        )
        return result
    rr = reward / risk
    result["current_reward_risk"] = round(rr, 3)
    fibonacci_shadow = (
        result.get("pipeline") == "FIBONACCI_ENGULFING_SHADOW"
        and result.get("execution_eligible") is False
    )
    required = float(result.get("reward_risk") or 1.5)
    fixed_weighted_shadow = (
        result.get("pipeline") == "WEIGHTED_RESEARCH"
        and result.get("strategy_version") == M5_WEIGHTED_FIXED_VERSION
        and result.get("execution_eligible") is False
    )
    if not (fibonacci_shadow or fixed_weighted_shadow):
        required = max(1.5, required)
    if rr + 1e-9 < required:
        result["execution_readiness"] = "MISSED_ENTRY"
        result["execution_reason"] = (
            f"{direction} uses the current {'ASK' if direction == 'BUY' else 'BID'} "
            f"{current_entry:.2f}; planned entry is {entry:.2f}. Current quote offers "
            f"only {rr:.2f}R vs {required:.2f}R required"
        )
        return result
    # Require the current executable quote to remain inside the configured executor
    # tolerance. This is diagnostic only and never grants permission to execute.
    if original_risk <= 0 or tolerance <= 0 or abs(current_entry - entry) > tolerance:
        favorable = current_entry < entry if direction == "BUY" else current_entry > entry
        waiting = original_risk > 0 and tolerance > 0 and favorable
        result["execution_readiness"] = "AWAY_FROM_ENTRY" if waiting else "MISSED_ENTRY"
        reason = (
            f"{direction} uses the current {'ASK' if direction == 'BUY' else 'BID'} "
            f"{current_entry:.2f}; distance from planned entry {entry:.2f} is "
            f"{abs(current_entry - entry):.2f}, above the {tolerance:.2f} tolerance"
        )
        result["execution_reason"] = (
            f"{reason}. Wait for price to return to the entry range." if waiting else reason
        )
        return result
    result["execution_readiness"] = "RECHECK_TRIGGER"
    result["execution_reason"] = (
        "Quote is near entry; new closed-candle trigger and all risk gates still required"
    )
    return result


def assess_candidates(
    candidates: list[dict[str, Any]],
    tick: dict[str, Any],
    now: datetime,
    *,
    max_spread_points: float,
    point: float,
    max_entry_gap_usd: float | None = None,
    max_entry_gap_r: float = 0.1,
) -> list[dict[str, Any]]:
    return [
        assess_candidate(
            c,
            tick,
            now,
            max_spread_points=max_spread_points,
            point=point,
            max_entry_gap_usd=max_entry_gap_usd,
            max_entry_gap_r=max_entry_gap_r,
        )
        for c in candidates
    ]


def unique_opportunities(candidates: list[dict[str, Any]]) -> int:
    """Count unique qualified groups, without treating repeated strategies as trades."""
    keys = set()
    for candidate in candidates:
        if candidate.get("qualification_status") != "QUALIFIED":
            continue
        key = candidate.get("setup_group_id") or candidate.get("event_id")
        if key:
            keys.add(str(key))
    return len(keys)
