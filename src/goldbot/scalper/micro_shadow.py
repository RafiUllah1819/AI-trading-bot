"""Causal, execution-ineligible shadow strategies for the GOLD micro-scalper."""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from goldbot.scalper.micro import PressureSignal


def _identity(strategy: str, direction: str | None, available_at: datetime, entry: float) -> str:
    raw = f"{strategy}|{direction}|{available_at.astimezone(UTC).isoformat()}|{entry:.2f}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _evaluation(
    *,
    strategy: str,
    version: str,
    now: datetime,
    direction: str | None,
    entry: float,
    stop: float | None,
    target: float | None,
    qualified: bool,
    reason: str,
    expiry_seconds: int,
    context: dict[str, Any],
) -> dict[str, Any]:
    if now.tzinfo is None:
        raise ValueError("strategy timestamp must be timezone-aware")
    stamp = now.astimezone(UTC)
    return {
        "candidate_id": _identity(strategy, direction, stamp, entry),
        "strategy": strategy,
        "strategy_version": version,
        "created_at": stamp.isoformat(),
        "expires_at": (stamp + timedelta(seconds=expiry_seconds)).isoformat(),
        "direction": direction,
        "status": "QUALIFIED" if qualified else "REJECTED",
        "entry": entry,
        "stop": stop,
        "target": target,
        "reason": reason,
        "signature": f"{direction}:{round(entry, 1)}" if direction else None,
        "context": {**context, "execution_eligible": False, "mode": "SHADOW_ONLY"},
    }


def fast_tick_momentum(
    signal: PressureSignal | None,
    *,
    now: datetime,
    bid: float,
    ask: float,
    detector_reason: str,
    stop_distance: float,
    target_distance: float,
) -> dict[str, Any]:
    """Evaluate quote-change momentum without claiming institutional order flow."""
    if signal is None:
        return _evaluation(
            strategy="fast_tick_momentum",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=(bid + ask) / 2,
            stop=None,
            target=None,
            qualified=False,
            reason=detector_reason,
            expiry_seconds=10,
            context={},
        )
    entry = ask if signal.direction == "BUY" else bid
    stop = entry - stop_distance if signal.direction == "BUY" else entry + stop_distance
    target = entry + target_distance if signal.direction == "BUY" else entry - target_distance
    return _evaluation(
        strategy="fast_tick_momentum",
        version="1.0.0-shadow",
        now=now,
        direction=signal.direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=True,
        reason="directional quote-change pressure and movement qualified",
        expiry_seconds=10,
        context={
            "pressure": round(signal.pressure, 4),
            "price_move": round(signal.price_move, 4),
            "tick_samples": signal.ticks,
        },
    )


def sell_ema20_extension_filter_v1(
    signal: PressureSignal | None,
    *,
    context: dict[str, float | str],
    now: datetime,
    bid: float,
    ask: float,
    detector_reason: str,
    stop_distance: float,
    target_distance: float,
    maximum_extension_atr: float,
) -> dict[str, Any]:
    """Shadow-only SELL gate using the last closed M1 EMA20 and ATR.

    BUY observations are deliberately excluded. The only changed SELL rule is
    rejection when the executable bid is more than ``maximum_extension_atr``
    below the point-in-time EMA20. No execution code consumes this result.
    """
    if not 0.10 <= maximum_extension_atr <= 3.0:
        raise ValueError("SELL EMA20 extension threshold must be between 0.10 and 3.0 ATR")
    midpoint = (bid + ask) / 2
    if signal is None:
        return _evaluation(
            strategy="sell_ema20_extension_filter_v1",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason=detector_reason,
            expiry_seconds=10,
            context={"maximum_extension_atr": maximum_extension_atr},
        )
    if signal.direction != "SELL":
        return _evaluation(
            strategy="sell_ema20_extension_filter_v1",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="NOT_SELL_RESEARCH_SAMPLE",
            expiry_seconds=10,
            context={"source_direction": signal.direction},
        )
    ema20 = float(context.get("ema20", float("nan")))
    atr14 = float(context.get("atr14", float("nan")))
    if not pd.notna(ema20) or not pd.notna(atr14) or atr14 <= 0:
        return _evaluation(
            strategy="sell_ema20_extension_filter_v1",
            version="1.0.0-shadow",
            now=now,
            direction="SELL",
            entry=bid,
            stop=None,
            target=None,
            qualified=False,
            reason="M1_ATR_CONTEXT_UNAVAILABLE",
            expiry_seconds=10,
            context={"m1_ema20": ema20, "m1_atr14": atr14},
        )
    extension_atr = max(0.0, (ema20 - bid) / atr14)
    qualified = extension_atr <= maximum_extension_atr
    reason = (
        "SELL_EMA20_EXTENSION_FILTER_QUALIFIED"
        if qualified
        else "SELL_ENTRY_EXCESSIVELY_BELOW_M1_EMA20"
    )
    support = float(context.get("confirmed_support", float("nan")))
    support_distance_atr = None if not pd.notna(support) else (bid - support) / atr14
    close_5 = float(context.get("close_5", float("nan")))
    downward_displacement_atr = None if not pd.notna(close_5) else max(0.0, (close_5 - bid) / atr14)
    return _evaluation(
        strategy="sell_ema20_extension_filter_v1",
        version="1.0.0-shadow",
        now=now,
        direction="SELL",
        entry=bid,
        stop=bid + stop_distance,
        target=bid - target_distance,
        qualified=qualified,
        reason=reason,
        expiry_seconds=10,
        context={
            "m1_available_at": context.get("available_at"),
            "m1_direction": context.get("direction"),
            "m1_ema20": round(ema20, 5),
            "m1_atr14": round(atr14, 5),
            "sell_extension_atr": round(extension_atr, 5),
            "maximum_extension_atr": maximum_extension_atr,
            "recent_downward_displacement_atr": (
                None if downward_displacement_atr is None else round(downward_displacement_atr, 5)
            ),
            "distance_to_m1_support_atr": (
                None if support_distance_atr is None else round(support_distance_atr, 5)
            ),
            "pressure": round(signal.pressure, 4),
            "price_move": round(signal.price_move, 4),
            "tick_samples": signal.ticks,
            "evidence_status": "EXPERIMENTAL_FORWARD_COLLECTION",
        },
    )


def reversed_tick_momentum(
    signal: PressureSignal | None,
    *,
    now: datetime,
    bid: float,
    ask: float,
    detector_reason: str,
    stop_distance: float,
    target_distance: float,
) -> dict[str, Any]:
    """Shadow-only inversion of the primary detector's qualified direction."""
    if signal is None:
        return _evaluation(
            strategy="reversed_tick_momentum",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=(bid + ask) / 2,
            stop=None,
            target=None,
            qualified=False,
            reason=detector_reason,
            expiry_seconds=10,
            context={"reversed": True},
        )
    direction = "SELL" if signal.direction == "BUY" else "BUY"
    entry = ask if direction == "BUY" else bid
    stop = entry - stop_distance if direction == "BUY" else entry + stop_distance
    target = entry + target_distance if direction == "BUY" else entry - target_distance
    return _evaluation(
        strategy="reversed_tick_momentum",
        version="1.0.0-shadow",
        now=now,
        direction=direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=True,
        reason="primary micro-scalper signal inverted for controlled shadow test",
        expiry_seconds=10,
        context={
            "source_signal_direction": signal.direction,
            "pressure": round(signal.pressure, 4),
            "price_move": round(signal.price_move, 4),
            "tick_samples": signal.ticks,
            "target_usd": 2.0,
            "stop_usd": 6.0,
        },
    )


def confirmed_micro_reversal(
    m1_rates: Any,
    m5_rates: Any,
    signal: PressureSignal | None,
    *,
    now: datetime,
    bid: float,
    ask: float,
    timestamp_offset_seconds: int,
    stop_buffer: float,
    target_distance: float,
) -> dict[str, Any]:
    """Invert tick momentum only after a causal sweep/reclaim and M1 MSS.

    The M5 reference must have been fully available before the M1 sweep bar
    opened. The structure break must be printed by a later, fully closed M1
    candle. The live tick signal is then used only as a fresh retest/exhaustion
    trigger in the direction opposite to the proposed trade.
    """
    midpoint = (bid + ask) / 2
    if signal is None:
        return _evaluation(
            strategy="confirmed_micro_reversal",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="NO_SOURCE_TICK_SIGNAL",
            expiry_seconds=10,
            context={"confirmation_rule": "SWEEP_RECLAIM_THEN_M1_MSS"},
        )

    m1 = _closed_rates(m1_rates, minutes=1, now=now, offset=timestamp_offset_seconds)
    m5 = _closed_rates(m5_rates, minutes=5, now=now, offset=timestamp_offset_seconds)
    if len(m1) < 8 or len(m5) < 4:
        return _evaluation(
            strategy="confirmed_micro_reversal",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="INSUFFICIENT_CLOSED_M1_M5_HISTORY",
            expiry_seconds=10,
            context={"source_tick_direction": signal.direction},
        )

    direction = "SELL" if signal.direction == "BUY" else "BUY"
    matched: dict[str, Any] | None = None
    first = max(0, len(m1) - 8)
    for position in range(len(m1) - 2, first - 1, -1):
        sweep = m1.iloc[position]
        known_m5 = m5.loc[m5["available_at"] <= sweep["time"]].tail(8)
        if len(known_m5) < 3:
            continue
        swing_high = float(known_m5["high"].max())
        swing_low = float(known_m5["low"].min())
        later = m1.iloc[position + 1 :]
        if direction == "BUY":
            swept = float(sweep.low) < swing_low and float(sweep.close) > swing_low
            confirmations = later.loc[
                (later["close"].astype(float) > float(sweep.high))
                & (later["close"].astype(float) > later["open"].astype(float))
            ]
        else:
            swept = float(sweep.high) > swing_high and float(sweep.close) < swing_high
            confirmations = later.loc[
                (later["close"].astype(float) < float(sweep.low))
                & (later["close"].astype(float) < later["open"].astype(float))
            ]
        if swept and not confirmations.empty:
            confirmation = confirmations.iloc[0]
            matched = {
                "sweep": sweep,
                "confirmation": confirmation,
                "swing_high": swing_high,
                "swing_low": swing_low,
            }
            break

    if matched is None:
        return _evaluation(
            strategy="confirmed_micro_reversal",
            version="1.0.0-shadow",
            now=now,
            direction=direction,
            entry=ask if direction == "BUY" else bid,
            stop=None,
            target=None,
            qualified=False,
            reason="NO_CAUSAL_SWEEP_RECLAIM_AND_M1_MSS",
            expiry_seconds=10,
            context={
                "source_tick_direction": signal.direction,
                "proposed_reversal_direction": direction,
            },
        )

    sweep = matched["sweep"]
    confirmation = matched["confirmation"]
    entry = ask if direction == "BUY" else bid
    stop = float(sweep.low) - stop_buffer if direction == "BUY" else float(sweep.high) + stop_buffer
    target = entry + target_distance if direction == "BUY" else entry - target_distance
    return _evaluation(
        strategy="confirmed_micro_reversal",
        version="1.0.0-shadow",
        now=now,
        direction=direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=True,
        reason="SWEEP_RECLAIM_AND_LATER_CLOSED_M1_MSS_CONFIRMED",
        expiry_seconds=10,
        context={
            "source_tick_direction": signal.direction,
            "source_tick_pressure": round(signal.pressure, 4),
            "source_tick_move": round(signal.price_move, 4),
            "sweep_bar_available_at": pd.Timestamp(sweep.available_at).isoformat(),
            "confirmation_available_at": pd.Timestamp(confirmation.available_at).isoformat(),
            "reference_swing_high": matched["swing_high"],
            "reference_swing_low": matched["swing_low"],
            "confirmation_rule": "SWEEP_RECLAIM_THEN_M1_MSS",
            "evidence_status": "EXPERIMENTAL_FORWARD_COLLECTION",
        },
    )


def confirmed_buy_momentum_v2(
    signal: PressureSignal | None,
    *,
    context_direction: str,
    now: datetime,
    bid: float,
    ask: float,
    stop_distance: float,
    target_distance: float,
    detector_reason: str | None = None,
) -> dict[str, Any]:
    """Stricter BUY-only challenger derived from measured execution failures."""
    midpoint = (bid + ask) / 2
    if signal is None:
        return _evaluation(
            strategy="confirmed_buy_momentum_v2",
            version="2.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason=detector_reason or "NO_DIRECTIONAL_TICK_SIGNAL",
            expiry_seconds=10,
            context={"m1_direction": context_direction},
        )
    reason = "BUY_MOMENTUM_V2_QUALIFIED"
    qualified = True
    if signal.direction != "BUY":
        qualified, reason = False, "BUY_ONLY_CHALLENGER"
    elif context_direction != "BUY":
        qualified, reason = False, "EXACT_M1_BUY_REQUIRED"
    elif signal.pressure < 0.65:
        qualified, reason = False, "PRESSURE_BELOW_65_PERCENT"
    elif signal.price_move < 0.25:
        qualified, reason = False, "MOVEMENT_BELOW_0_25"
    elif signal.price_move > 1.0:
        qualified, reason = False, "MOMENTUM_EXTENSION_ABOVE_1_00"
    elif ask - bid > 0.60:
        qualified, reason = False, "SPREAD_ABOVE_0_60"
    entry = ask if signal.direction == "BUY" else bid
    stop = entry - stop_distance if signal.direction == "BUY" else entry + stop_distance
    target = entry + target_distance if signal.direction == "BUY" else entry - target_distance
    return _evaluation(
        strategy="confirmed_buy_momentum_v2",
        version="2.0.0-shadow",
        now=now,
        direction=signal.direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=qualified,
        reason=reason,
        expiry_seconds=10,
        context={
            "m1_direction": context_direction,
            "pressure": round(signal.pressure, 4),
            "price_move": round(signal.price_move, 4),
            "spread": round(ask - bid, 4),
        },
    )


def confirmed_momentum_v5(
    signal: PressureSignal | None,
    *,
    context: dict[str, float | str],
    now: datetime,
    bid: float,
    ask: float,
    stop_distance: float,
    target_distance: float,
    detector_reason: str | None = None,
) -> dict[str, Any]:
    """Symmetric closed-M1/tick challenger with volatility-normalized extension.

    This remains shadow-only. It replaces the universal EMA20/EMA50 trend-state
    requirement with two causal confirmations from the last fully closed M1 bar:
    candle direction and EMA20 slope. Tick thresholds are not relaxed.
    """
    midpoint = (bid + ask) / 2
    if signal is None:
        return _evaluation(
            strategy="confirmed_momentum_v5",
            version="5.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason=detector_reason or "NO_DIRECTIONAL_TICK_SIGNAL",
            expiry_seconds=10,
            context={"m1_direction": str(context.get("direction") or "UNKNOWN")},
        )

    pressure = abs(float(signal.pressure))
    movement = abs(float(signal.price_move))
    spread = ask - bid
    candle_direction = str(context.get("candle_direction") or "UNKNOWN")
    ema20_slope = float(context.get("ema20_slope", 0.0))
    m1_close = float(context.get("close", midpoint))
    ema20 = float(context.get("ema20", m1_close))
    atr = float(context.get("atr14", context.get("atr", 0.0)))
    extension_atr = math.inf if atr <= 0 else abs(m1_close - ema20) / atr
    context_age = float(context.get("age_seconds", 0.0))
    slope_aligned = (signal.direction == "BUY" and ema20_slope > 0) or (
        signal.direction == "SELL" and ema20_slope < 0
    )

    qualified = True
    reason = "CONFIRMED_MOMENTUM_V5_QUALIFIED"
    if context_age > 120.0:
        qualified, reason = False, "M1_CONTEXT_STALE"
    elif candle_direction != signal.direction:
        qualified, reason = False, "CLOSED_M1_CANDLE_OPPOSES_SIGNAL"
    elif not slope_aligned:
        qualified, reason = False, "EMA20_SLOPE_OPPOSES_SIGNAL"
    elif pressure < 0.65:
        qualified, reason = False, "ABSOLUTE_PRESSURE_BELOW_65_PERCENT"
    elif movement < 0.25:
        qualified, reason = False, "ABSOLUTE_MOVEMENT_BELOW_0_25"
    elif movement > 1.0:
        qualified, reason = False, "MOMENTUM_EXTENSION_ABOVE_1_00"
    elif signal.span_seconds < 5.0:
        qualified, reason = False, "PRESSURE_WINDOW_SHORTER_THAN_5_SECONDS"
    elif spread > 0.60:
        qualified, reason = False, "SPREAD_ABOVE_0_60"
    elif extension_atr > 1.25:
        qualified, reason = False, "M1_CLOSE_EXTENSION_ABOVE_1_25_ATR"

    entry = ask if signal.direction == "BUY" else bid
    stop = entry - stop_distance if signal.direction == "BUY" else entry + stop_distance
    target = entry + target_distance if signal.direction == "BUY" else entry - target_distance
    return _evaluation(
        strategy="confirmed_momentum_v5",
        version="5.0.0-shadow",
        now=now,
        direction=signal.direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=qualified,
        reason=reason,
        expiry_seconds=10,
        context={
            "m1_direction": str(context.get("direction") or "UNKNOWN"),
            "m1_candle_direction": candle_direction,
            "ema20_slope": round(ema20_slope, 6),
            "ema20_extension_atr": (
                None if not math.isfinite(extension_atr) else round(extension_atr, 4)
            ),
            "pressure": round(signal.pressure, 4),
            "absolute_pressure": round(pressure, 4),
            "price_move": round(signal.price_move, 4),
            "absolute_movement": round(movement, 4),
            "tick_samples": signal.ticks,
            "span_seconds": round(signal.span_seconds, 3),
            "spread": round(spread, 4),
            "execution_eligible": False,
            "evidence_status": "EXPERIMENTAL_FORWARD_COLLECTION",
        },
    )


def confirmed_momentum_v3(
    signal: PressureSignal | None,
    *,
    context: dict[str, float | str],
    now: datetime,
    bid: float,
    ask: float,
    stop_distance: float,
    target_distance: float,
) -> dict[str, Any]:
    """Symmetric, cost-aware momentum challenger derived from forward diagnostics.

    The challenger is intentionally shadow-only. Its bounds are hypotheses to
    measure, not promoted execution thresholds.
    """
    midpoint = (bid + ask) / 2
    context_direction = str(context.get("direction") or "UNKNOWN")
    if signal is None:
        return _evaluation(
            strategy="confirmed_momentum_v3",
            version="3.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="NO_DIRECTIONAL_TICK_SIGNAL",
            expiry_seconds=10,
            context={"m1_direction": context_direction},
        )

    pressure = abs(float(signal.pressure))
    movement = abs(float(signal.price_move))
    spread = ask - bid
    m1_close = float(context.get("close", midpoint))
    ema20 = float(context.get("ema20", m1_close))
    ema50 = float(context.get("ema50", ema20))
    ema20_extension = abs(m1_close - ema20)
    context_age = float(context.get("age_seconds", 0.0))
    qualified = True
    reason = "CONFIRMED_MOMENTUM_V3_QUALIFIED"
    if context_direction != signal.direction:
        qualified, reason = False, "EXACT_M1_DIRECTION_REQUIRED"
    elif context_age > 120.0:
        qualified, reason = False, "M1_CONTEXT_STALE"
    elif pressure < 0.68:
        qualified, reason = False, "ABSOLUTE_PRESSURE_BELOW_68_PERCENT"
    elif movement < 0.25:
        qualified, reason = False, "ABSOLUTE_MOVEMENT_BELOW_0_25"
    elif movement > 0.90:
        qualified, reason = False, "LATE_MOMENTUM_EXTENSION_ABOVE_0_90"
    elif signal.ticks < 12 or signal.span_seconds < 6.0:
        qualified, reason = False, "INSUFFICIENT_PRESSURE_PERSISTENCE"
    elif spread > 0.60:
        qualified, reason = False, "SPREAD_ABOVE_0_60"
    elif ema20_extension > 2.0:
        qualified, reason = False, "M1_CLOSE_TOO_EXTENDED_FROM_EMA20"

    entry = ask if signal.direction == "BUY" else bid
    stop = entry - stop_distance if signal.direction == "BUY" else entry + stop_distance
    target = entry + target_distance if signal.direction == "BUY" else entry - target_distance
    return _evaluation(
        strategy="confirmed_momentum_v3",
        version="3.0.0-shadow",
        now=now,
        direction=signal.direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=qualified,
        reason=reason,
        expiry_seconds=10,
        context={
            "m1_direction": context_direction,
            "m1_close": round(m1_close, 5),
            "m1_ema20": round(ema20, 5),
            "m1_ema50": round(ema50, 5),
            "ema20_extension": round(ema20_extension, 5),
            "pressure": round(signal.pressure, 4),
            "absolute_pressure": round(pressure, 4),
            "price_move": round(signal.price_move, 4),
            "absolute_movement": round(movement, 4),
            "tick_samples": signal.ticks,
            "span_seconds": round(signal.span_seconds, 3),
            "spread": round(spread, 4),
            "evidence_status": "EXPERIMENTAL_FORWARD_COLLECTION",
        },
    )


def confirmed_momentum_v4(
    signal: PressureSignal | None,
    *,
    context: dict[str, float | str],
    now: datetime,
    bid: float,
    ask: float,
    stop_distance: float,
    target_distance: float,
) -> dict[str, Any]:
    """Transparent score-based challenger for broader forward observation."""
    midpoint = (bid + ask) / 2
    context_direction = str(context.get("direction") or "UNKNOWN")
    if signal is None:
        return _evaluation(
            strategy="confirmed_momentum_v4",
            version="4.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="NO_DIRECTIONAL_TICK_SIGNAL",
            expiry_seconds=10,
            context={"m1_direction": context_direction},
        )

    pressure = abs(float(signal.pressure))
    movement = abs(float(signal.price_move))
    recent_pressure = float(signal.recent_pressure or signal.pressure)
    prior_pressure = float(signal.prior_pressure or signal.pressure)
    efficiency = float(signal.path_efficiency or 0.0)
    directional_recent = recent_pressure if signal.direction == "BUY" else -recent_pressure
    spread = ask - bid
    m1_close = float(context.get("close", midpoint))
    ema20 = float(context.get("ema20", m1_close))
    extension = abs(m1_close - ema20)
    candle_direction = str(context.get("candle_direction") or "UNKNOWN")

    pressure_score = min(25.0, max(0.0, (pressure - 0.58) / 0.27 * 25.0))
    movement_score = max(0.0, 20.0 * (1.0 - abs(movement - 0.5) / 0.5))
    persistence_score = min(15.0, signal.span_seconds / 8.0 * 15.0)
    efficiency_score = min(20.0, efficiency / 0.6 * 20.0)
    recent_score = min(10.0, max(0.0, directional_recent) * 10.0)
    candle_score = 10.0 if candle_direction == signal.direction else 0.0
    quality_score = (
        pressure_score
        + movement_score
        + persistence_score
        + efficiency_score
        + recent_score
        + candle_score
    )

    qualified = True
    reason = "CONFIRMED_MOMENTUM_V4_QUALIFIED"
    if context_direction != signal.direction:
        qualified, reason = False, "EXACT_M1_DIRECTION_REQUIRED"
    elif float(context.get("age_seconds", 0.0)) > 120.0:
        qualified, reason = False, "M1_CONTEXT_STALE"
    elif spread > 0.60:
        qualified, reason = False, "SPREAD_ABOVE_0_60"
    elif movement < 0.20 or movement > 1.10:
        qualified, reason = False, "MOVEMENT_OUTSIDE_0_20_TO_1_10"
    elif extension > 2.5:
        qualified, reason = False, "M1_CLOSE_TOO_EXTENDED_FROM_EMA20"
    elif quality_score < 70.0:
        qualified, reason = False, "QUALITY_SCORE_BELOW_70"

    entry = ask if signal.direction == "BUY" else bid
    stop = entry - stop_distance if signal.direction == "BUY" else entry + stop_distance
    target = entry + target_distance if signal.direction == "BUY" else entry - target_distance
    return _evaluation(
        strategy="confirmed_momentum_v4",
        version="4.0.0-shadow",
        now=now,
        direction=signal.direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=qualified,
        reason=reason,
        expiry_seconds=10,
        context={
            "quality_score": round(quality_score, 2),
            "m1_direction": context_direction,
            "m1_candle_direction": candle_direction,
            "ema20_extension": round(extension, 5),
            "pressure": round(signal.pressure, 4),
            "recent_pressure": round(recent_pressure, 4),
            "prior_pressure": round(prior_pressure, 4),
            "price_move": round(signal.price_move, 4),
            "span_seconds": round(signal.span_seconds, 3),
            "path_efficiency": round(efficiency, 4),
            "spread": round(spread, 4),
            "evidence_status": "EXPERIMENTAL_FORWARD_COLLECTION",
        },
    )


def m1_trend_pullback(
    rates: Any,
    *,
    now: datetime,
    bid: float,
    ask: float,
    timestamp_offset_seconds: int,
    stop_floor: float,
    target_distance: float,
) -> dict[str, Any]:
    """EMA20 pullback/reclaim in an EMA20/EMA50 closed-M1 trend."""
    closed = _closed_rates(rates, minutes=1, now=now, offset=timestamp_offset_seconds)
    midpoint = (bid + ask) / 2
    if len(closed) < 55:
        return _evaluation(
            strategy="m1_trend_pullback",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="INSUFFICIENT_CLOSED_M1_HISTORY",
            expiry_seconds=60,
            context={},
        )
    close = closed["close"].astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    bar = closed.iloc[-1]
    atr = _atr(closed).iloc[-1]
    direction: str | None = None
    reason = "NO_EMA_PULLBACK_RECLAIM"
    if now - bar.available_at >= pd.Timedelta(minutes=1):
        reason = "STALE_M1_CANDLE"
    elif ema20.iloc[-1] > ema50.iloc[-1] and float(bar.low) <= ema20.iloc[-1] < float(bar.close):
        direction, reason = "BUY", "bullish EMA20 pullback reclaimed"
    elif ema20.iloc[-1] < ema50.iloc[-1] and float(bar.high) >= ema20.iloc[-1] > float(bar.close):
        direction, reason = "SELL", "bearish EMA20 pullback rejected"
    entry = ask if direction == "BUY" else bid if direction == "SELL" else midpoint
    distance = max(stop_floor, float(atr) * 0.8) if pd.notna(atr) else stop_floor
    stop = (
        None if direction is None else entry - distance if direction == "BUY" else entry + distance
    )
    target = (
        None
        if direction is None
        else entry + target_distance
        if direction == "BUY"
        else entry - target_distance
    )
    return _evaluation(
        strategy="m1_trend_pullback",
        version="1.0.0-shadow",
        now=now,
        direction=direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=direction is not None,
        reason=reason,
        expiry_seconds=60,
        context={
            "ema20": float(ema20.iloc[-1]),
            "ema50": float(ema50.iloc[-1]),
            "source_bar": pd.Timestamp(bar.available_at).isoformat(),
        },
    )


def m1_m5_liquidity_sweep(
    m1_rates: Any,
    m5_rates: Any,
    *,
    now: datetime,
    bid: float,
    ask: float,
    timestamp_offset_seconds: int,
    stop_buffer: float,
    target_distance: float,
) -> dict[str, Any]:
    """Observable M5 extreme sweep and M1 close-back reversal; closed bars only."""
    m1 = _closed_rates(m1_rates, minutes=1, now=now, offset=timestamp_offset_seconds)
    m5 = _closed_rates(m5_rates, minutes=5, now=now, offset=timestamp_offset_seconds)
    midpoint = (bid + ask) / 2
    if len(m1) < 3 or len(m5) < 8:
        return _evaluation(
            strategy="m1_m5_liquidity_sweep",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="INSUFFICIENT_CLOSED_M1_M5_HISTORY",
            expiry_seconds=60,
            context={},
        )
    bar = m1.iloc[-1]
    prior_m5 = m5.iloc[-7:-1]
    swing_high = float(prior_m5["high"].max())
    swing_low = float(prior_m5["low"].min())
    direction: str | None = None
    reason = "NO_CONFIRMED_SWEEP_CLOSE_BACK"
    if (
        float(bar.low) < swing_low
        and float(bar.close) > swing_low
        and float(bar.close) > float(bar.open)
    ):
        direction, reason = "BUY", "M5 low swept and bullish M1 close recovered level"
    elif (
        float(bar.high) > swing_high
        and float(bar.close) < swing_high
        and float(bar.close) < float(bar.open)
    ):
        direction, reason = "SELL", "M5 high swept and bearish M1 close recovered level"
    entry = ask if direction == "BUY" else bid if direction == "SELL" else midpoint
    if direction == "BUY":
        stop, target = float(bar.low) - stop_buffer, entry + target_distance
    elif direction == "SELL":
        stop, target = float(bar.high) + stop_buffer, entry - target_distance
    else:
        stop, target = None, None
    return _evaluation(
        strategy="m1_m5_liquidity_sweep",
        version="1.0.0-shadow",
        now=now,
        direction=direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=direction is not None,
        reason=reason,
        expiry_seconds=60,
        context={
            "m5_swing_high": swing_high,
            "m5_swing_low": swing_low,
            "source_bar": pd.Timestamp(bar.available_at).isoformat(),
        },
    )


def m5_ema_vwap_m1_pullback(
    m1_rates: Any,
    m5_rates: Any,
    *,
    now: datetime,
    bid: float,
    ask: float,
    timestamp_offset_seconds: int,
    stop_floor: float,
    target_distance: float,
) -> dict[str, Any]:
    """Closed-M5 EMA9/21/VWAP trend with a later closed-M1 pullback trigger."""
    m1 = _closed_rates(m1_rates, minutes=1, now=now, offset=timestamp_offset_seconds)
    m5 = _closed_rates(m5_rates, minutes=5, now=now, offset=timestamp_offset_seconds)
    midpoint = (bid + ask) / 2
    if len(m1) < 25 or len(m5) < 25:
        return _evaluation(
            strategy="m5_ema9_21_vwap_m1_pullback",
            version="0.1.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="INSUFFICIENT_CLOSED_M1_M5_HISTORY",
            expiry_seconds=60,
            context={},
        )
    # VWAP needs the entire UTC session. Preserve the original EMA warm-up.
    session_bars = m5
    m5 = m5.tail(79)
    m1_close = m1["close"].astype(float)
    m5_close = m5["close"].astype(float)
    m1_ema9 = m1_close.ewm(span=9, adjust=False).mean()
    m1_ema21 = m1_close.ewm(span=21, adjust=False).mean()
    m5_ema9 = m5_close.ewm(span=9, adjust=False).mean()
    m5_ema21 = m5_close.ewm(span=21, adjust=False).mean()
    m5_atr = float(_atr(m5).iloc[-1])
    m1_atr = float(_atr(m1).iloc[-1])
    bar = m1.iloc[-1]
    latest_m5 = m5.iloc[-1]
    session_bars = session_bars.loc[session_bars["time"] >= latest_m5.time.floor("D")]
    typical = session_bars[["high", "low", "close"]].astype(float).mean(axis=1)
    volume = (
        session_bars["tick_volume"].astype(float).clip(lower=0)
        if "tick_volume" in session_bars.columns
        else pd.Series(1.0, index=session_bars.index)
    )
    total_volume = float(volume.sum())
    vwap = float((typical * volume).sum() / total_volume) if total_volume else None
    prior = m5.iloc[-21:-1]
    support = float(prior["low"].min())
    resistance = float(prior["high"].max())
    direction: str | None = None
    reason = "M5_EMA_VWAP_TREND_NOT_CONFIRMED"
    m5_buy = m5_sell = False
    if now - bar.available_at >= pd.Timedelta(minutes=1):
        reason = "STALE_M1_CANDLE"
    elif now - latest_m5.available_at >= pd.Timedelta(minutes=5):
        reason = "STALE_M5_CANDLE"
    elif vwap is None:
        reason = "MISSING_SESSION_VOLUME"
    else:
        m5_buy = m5_ema9.iloc[-1] > m5_ema21.iloc[-1] and float(latest_m5.close) > vwap
        m5_sell = m5_ema9.iloc[-1] < m5_ema21.iloc[-1] and float(latest_m5.close) < vwap
    if (
        m5_buy
        and float(bar.low) <= m1_ema9.iloc[-1]
        and float(bar.close) > m1_ema9.iloc[-1] > m1_ema21.iloc[-1]
        and float(bar.close) > float(bar.open)
    ):
        direction, reason = "BUY", "closed M1 reclaimed EMA9 in M5 EMA/VWAP uptrend"
    elif (
        m5_sell
        and float(bar.high) >= m1_ema9.iloc[-1]
        and float(bar.close) < m1_ema9.iloc[-1] < m1_ema21.iloc[-1]
        and float(bar.close) < float(bar.open)
    ):
        direction, reason = "SELL", "closed M1 rejected EMA9 in M5 EMA/VWAP downtrend"
    elif m5_buy or m5_sell:
        reason = "M1_PULLBACK_TRIGGER_NOT_CONFIRMED"
    entry = ask if direction == "BUY" else bid if direction == "SELL" else midpoint
    if direction == "BUY" and resistance - entry < 0.35 * m5_atr:
        direction, reason = None, "OPPOSING_M5_RESISTANCE_TOO_CLOSE"
    elif direction == "SELL" and entry - support < 0.35 * m5_atr:
        direction, reason = None, "OPPOSING_M5_SUPPORT_TOO_CLOSE"
    stop: float | None
    target: float | None
    if direction == "BUY":
        stop = min(float(bar.low), entry - max(stop_floor, 0.65 * m1_atr))
        target = entry + target_distance
    elif direction == "SELL":
        stop = max(float(bar.high), entry + max(stop_floor, 0.65 * m1_atr))
        target = entry - target_distance
    else:
        stop = target = None
    return _evaluation(
        strategy="m5_ema9_21_vwap_m1_pullback",
        version="0.1.0-shadow",
        now=now,
        direction=direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=direction is not None,
        reason=reason,
        expiry_seconds=60,
        context={
            "m5_ema9": round(float(m5_ema9.iloc[-1]), 5),
            "m5_ema21": round(float(m5_ema21.iloc[-1]), 5),
            "m5_vwap": round(vwap, 5) if vwap is not None else None,
            "m5_support": support,
            "m5_resistance": resistance,
            "source_m1_bar": pd.Timestamp(bar.available_at).isoformat(),
            "source_m5_bar": pd.Timestamp(latest_m5.available_at).isoformat(),
        },
    )


def m5_ema20_three_step(
    m5_rates: Any,
    *,
    now: datetime,
    bid: float,
    ask: float,
    timestamp_offset_seconds: int,
    stop_distance: float,
    target_distance: float,
    trigger_expiry_bars: int = 3,
) -> dict[str, Any]:
    """Tutorial-derived EMA20 cross, pullback and live break; shadow only."""
    m5 = _closed_rates(m5_rates, minutes=5, now=now, offset=timestamp_offset_seconds).reset_index(
        drop=True
    )
    midpoint = (bid + ask) / 2
    if len(m5) < 25:
        return _evaluation(
            strategy="m5_ema20_three_step",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="INSUFFICIENT_CLOSED_M5_HISTORY",
            expiry_seconds=60,
            context={},
        )
    m5["ema20"] = m5["close"].astype(float).ewm(span=20, adjust=False).mean()
    setup: tuple[str, pd.Series[Any], pd.Series[Any]] | None = None
    first_index = max(20, len(m5) - trigger_expiry_bars - 2)
    for index in range(len(m5) - 2, first_index - 1, -1):
        cross = m5.iloc[index]
        pullback = m5.iloc[index + 1]
        elapsed = len(m5) - index - 2
        if elapsed > trigger_expiry_bars:
            continue
        buy = (
            float(cross.close) > float(cross.open)
            and float(cross.open) <= float(cross.ema20)
            and float(cross.close) > float(cross.ema20)
            and float(pullback.close) < float(pullback.open)
            and float(pullback.close) > float(pullback.ema20)
        )
        sell = (
            float(cross.close) < float(cross.open)
            and float(cross.open) >= float(cross.ema20)
            and float(cross.close) < float(cross.ema20)
            and float(pullback.close) > float(pullback.open)
            and float(pullback.close) < float(pullback.ema20)
        )
        if not buy and not sell:
            continue
        direction = "BUY" if buy else "SELL"
        later = m5.iloc[index + 2 :]
        invalidated = (
            (later["close"] <= later["ema20"]).any()
            if direction == "BUY"
            else (later["close"] >= later["ema20"]).any()
        )
        if not invalidated:
            setup = direction, cross, pullback
            break
    if setup is None:
        return _evaluation(
            strategy="m5_ema20_three_step",
            version="1.0.0-shadow",
            now=now,
            direction=None,
            entry=midpoint,
            stop=None,
            target=None,
            qualified=False,
            reason="NO_VALID_EMA20_CROSS_PULLBACK_SEQUENCE",
            expiry_seconds=60,
            context={},
        )
    direction, cross, pullback = setup
    trigger = float(pullback.high if direction == "BUY" else pullback.low)
    triggered = bid >= trigger if direction == "BUY" else bid <= trigger
    entry = ask if direction == "BUY" else bid
    stop = entry - stop_distance if direction == "BUY" else entry + stop_distance
    target = entry + target_distance if direction == "BUY" else entry - target_distance
    return _evaluation(
        strategy="m5_ema20_three_step",
        version="1.0.0-shadow",
        now=now,
        direction=direction,
        entry=entry,
        stop=stop,
        target=target,
        qualified=triggered,
        reason=(
            "EMA20_THREE_STEP_BREAK_QUALIFIED" if triggered else "WAITING_FOR_PULLBACK_CANDLE_BREAK"
        ),
        expiry_seconds=60,
        context={
            "ema20": round(float(pullback.ema20), 5),
            "trigger": trigger,
            "cross_bar": pd.Timestamp(cross.available_at).isoformat(),
            "pullback_bar": pd.Timestamp(pullback.available_at).isoformat(),
            "trigger_expiry_bars": trigger_expiry_bars,
            "tested_one_month_profit_factor": 1.06,
            "evidence_status": "INCONCLUSIVE",
        },
    )


def _closed_rates(rates: Any, *, minutes: int, now: datetime, offset: int) -> pd.DataFrame:
    if now.tzinfo is None:
        raise ValueError("synchronization timestamp must be timezone-aware")
    frame = pd.DataFrame(rates).copy()
    required = {"time", "open", "high", "low", "close"}
    if not required.issubset(frame.columns):
        return pd.DataFrame(columns=[*required, "available_at"])
    frame["time"] = pd.to_datetime(frame["time"], unit="s", utc=True) - pd.to_timedelta(
        float(offset), unit="s"
    )
    frame["available_at"] = frame["time"] + pd.to_timedelta(float(minutes), unit="min")
    closed = frame.loc[frame["available_at"] <= pd.Timestamp(now).tz_convert("UTC")]
    return closed.sort_values("time")


def _atr(frame: pd.DataFrame) -> pd.Series:
    previous = frame["close"].astype(float).shift(1)
    return (
        pd.concat(
            [
                frame["high"].astype(float) - frame["low"].astype(float),
                (frame["high"].astype(float) - previous).abs(),
                (frame["low"].astype(float) - previous).abs(),
            ],
            axis=1,
        )
        .max(axis=1)
        .rolling(14, min_periods=14)
        .mean()
    )
