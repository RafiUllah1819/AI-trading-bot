"""Causal, observation-only estimate for the next fully closed M1 candle.

This is deliberately a transparent technical estimate, not a trained or
calibrated probability model. It never authorizes an order.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from goldbot.scalper.micro import QuoteTick


@dataclass(frozen=True)
class PredictionObservation:
    time_msc: int
    pressure: float
    price_move: float
    ticks: int
    recent_pressure: float
    prior_pressure: float
    path_efficiency: float


class PredictionTickWindow:
    """Independent tick window that never reads or mutates the execution detector."""

    def __init__(self, *, window_seconds: int, minimum_ticks: int) -> None:
        self.window_ms = window_seconds * 1000
        self.minimum_ticks = minimum_ticks
        self._ticks: deque[QuoteTick] = deque()
        self._changes: deque[tuple[int, float]] = deque()
        self.observation: PredictionObservation | None = None

    def add(self, tick: QuoteTick) -> None:
        if tick.bid <= 0 or tick.ask < tick.bid:
            return
        if self._ticks and tick.time_msc <= self._ticks[-1].time_msc:
            return
        if self._ticks:
            self._changes.append((tick.time_msc, tick.mid - self._ticks[-1].mid))
        self._ticks.append(tick)
        cutoff = tick.time_msc - self.window_ms
        while self._ticks and self._ticks[0].time_msc < cutoff:
            self._ticks.popleft()
        first_time = self._ticks[0].time_msc
        while self._changes and self._changes[0][0] <= first_time:
            self._changes.popleft()
        if len(self._ticks) < self.minimum_ticks:
            return
        changes = [change for _, change in self._changes if abs(change) >= 1e-9]
        if len(changes) < max(4, self.minimum_ticks // 2):
            return
        split = max(1, len(changes) // 2)

        def pressure(values: list[float]) -> float:
            return (sum(value > 0 for value in values) - sum(value < 0 for value in values)) / len(
                values
            )

        move = self._ticks[-1].mid - self._ticks[0].mid
        path = sum(abs(change) for change in changes)
        self.observation = PredictionObservation(
            time_msc=tick.time_msc,
            pressure=pressure(changes),
            price_move=move,
            ticks=len(self._ticks),
            recent_pressure=pressure(changes[split:] or changes[-1:]),
            prior_pressure=pressure(changes[:split]),
            path_efficiency=min(1.0, abs(move) / path) if path > 0 else 0.0,
        )


def _direction(value: object) -> float:
    if value == "BUY":
        return 1.0
    if value == "SELL":
        return -1.0
    return 0.0


def _softmax(values: tuple[float, float, float]) -> tuple[float, float, float]:
    offset = max(values)
    exponentials = tuple(math.exp(value - offset) for value in values)
    total = sum(exponentials)
    return tuple(value / total for value in exponentials)  # type: ignore[return-value]


def next_m1_estimate(
    *,
    observation: PredictionObservation | None,
    context: dict[str, float | str] | None,
    now: datetime,
) -> dict[str, Any]:
    """Estimate BUY/SELL/NEUTRAL using information available at ``now`` only."""

    if now.tzinfo is None:
        raise ValueError("prediction timestamp must be timezone-aware")
    context = context or {}
    pressure = 0.0 if observation is None else observation.pressure
    recent_pressure = 0.0 if observation is None else observation.recent_pressure
    prior_pressure = 0.0 if observation is None else observation.prior_pressure
    price_move = 0.0 if observation is None else observation.price_move
    close = float(context.get("close", 0.0) or 0.0)
    ema20 = float(context.get("ema20", close) or close)
    ema20_slope = float(context.get("ema20_slope", 0.0) or 0.0)

    score = (
        1.10 * pressure
        + 0.45 * recent_pressure
        + 0.20 * prior_pressure
        + 0.45 * _direction(context.get("direction"))
        + 0.25 * _direction(context.get("candle_direction"))
        + 0.35 * math.tanh(ema20_slope / 0.20)
        + 0.25 * math.tanh((close - ema20) / 0.50)
        + 0.25 * math.tanh(price_move / 0.20)
    )
    neutral_logit = 0.85 - min(1.25, abs(score) * 0.55)
    if observation is None:
        neutral_logit += 0.55
    buy_probability, sell_probability, neutral_probability = _softmax(
        (score, -score, neutral_logit)
    )
    probabilities = {
        "BUY": round(buy_probability, 4),
        "SELL": round(sell_probability, 4),
        "NEUTRAL": round(neutral_probability, 4),
    }
    predicted = max(probabilities, key=probabilities.__getitem__)
    confidence = probabilities[predicted]
    confidence_band = "LOW" if confidence < 0.50 else "MEDIUM" if confidence < 0.65 else "HIGH"
    target_available_at = now.astimezone(UTC).replace(second=0, microsecond=0) + timedelta(
        minutes=1
    )
    observation_age = None
    if observation is not None:
        observation_age = max(0.0, now.timestamp() - observation.time_msc / 1000.0)
    return {
        "model_id": "transparent_m1_heuristic_v1",
        "prediction": predicted,
        "confidence": round(confidence, 4),
        "confidence_band": confidence_band,
        "probabilities": probabilities,
        "score": round(score, 4),
        "made_at": now.astimezone(UTC).isoformat(),
        "target_available_at": target_available_at.isoformat(),
        "calibrated": False,
        "execution_enabled": False,
        "status": "OBSERVATION_ONLY",
        "observation_age_seconds": (None if observation_age is None else round(observation_age, 3)),
        "evidence": {
            "tick_pressure": round(pressure, 4),
            "recent_pressure": round(recent_pressure, 4),
            "prior_pressure": round(prior_pressure, 4),
            "price_move": round(price_move, 4),
            "tick_samples": 0 if observation is None else observation.ticks,
            "path_efficiency": (
                None if observation is None else round(observation.path_efficiency, 4)
            ),
            "closed_m1_trend": str(context.get("direction", "UNAVAILABLE")),
            "closed_m1_candle": str(context.get("candle_direction", "UNAVAILABLE")),
            "ema20_slope": round(ema20_slope, 4),
            "close_minus_ema20": round(close - ema20, 4),
        },
    }
