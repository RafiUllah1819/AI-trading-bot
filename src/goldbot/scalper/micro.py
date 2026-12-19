"""Observable tick-pressure micro-scalper for allowlisted MT5 demo testing.

The detector uses changes in broker bid/ask quotes. It does not claim to observe
centralized GOLD order flow, institutional orders, or true aggressor volume.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class QuoteTick:
    time_msc: int
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


@dataclass(frozen=True)
class PressureSignal:
    direction: str
    pressure: float
    price_move: float
    ticks: int
    span_seconds: float
    recent_pressure: float | None = None
    prior_pressure: float | None = None
    path_efficiency: float | None = None
    range_location: float | None = None
    window_low: float | None = None
    window_high: float | None = None


def entry_quality_rejection(
    signal: PressureSignal,
    *,
    minimum_pressure: float,
    extreme_range_limit: float,
    reject_extreme: bool,
    stop_cooldown_remaining: float,
) -> str | None:
    """Return a causal entry-quality rejection code, or ``None``."""
    if not 0.5 <= minimum_pressure <= 0.95:
        raise ValueError("minimum execution pressure must be between 0.5 and 0.95")
    if not 0.8 <= extreme_range_limit <= 1.0:
        raise ValueError("extreme range limit must be between 0.8 and 1.0")
    if abs(signal.pressure) < minimum_pressure:
        return "ENTRY_QUALITY_PRESSURE_BELOW_MINIMUM"
    if reject_extreme and is_extreme_range_entry(signal, extreme_range_limit):
        return "ENTRY_QUALITY_NEAR_SHORT_TERM_EXTREME"
    if stop_cooldown_remaining > 0:
        return "POST_STOP_COOLDOWN_ACTIVE"
    return None


def is_extreme_range_entry(signal: PressureSignal, extreme_range_limit: float) -> bool:
    """Identify a causal range-extreme entry for warning or research use."""
    if not 0.8 <= extreme_range_limit <= 1.0:
        raise ValueError("extreme range limit must be between 0.8 and 1.0")
    if signal.range_location is None:
        return False
    return (signal.direction == "BUY" and signal.range_location >= extreme_range_limit) or (
        signal.direction == "SELL" and signal.range_location <= 1.0 - extreme_range_limit
    )


def update_momentum_reversal(
    *,
    position_direction: str,
    observed_direction: str | None,
    started_at: datetime | None,
    now: datetime,
    confirmation_seconds: float,
) -> tuple[datetime | None, bool]:
    """Confirm persistent opposing pressure without using future ticks."""
    if now.tzinfo is None:
        raise ValueError("momentum-reversal time must be timezone-aware")
    if position_direction not in {"BUY", "SELL"}:
        raise ValueError("position direction must be BUY or SELL")
    if not math.isfinite(confirmation_seconds) or confirmation_seconds <= 0:
        raise ValueError("confirmation seconds must be positive")
    if observed_direction not in {"BUY", "SELL"} or observed_direction == position_direction:
        return None, False
    if started_at is None:
        return now, False
    if started_at.tzinfo is None:
        raise ValueError("momentum-reversal start must be timezone-aware")
    elapsed = (now.astimezone(UTC) - started_at.astimezone(UTC)).total_seconds()
    if elapsed < 0:
        raise ValueError("momentum-reversal observations must be chronological")
    return started_at, elapsed >= confirmation_seconds


class TickPressureDetector:
    """Rolling, causal quote-direction detector with no future observations."""

    def __init__(
        self,
        *,
        window_seconds: int,
        minimum_ticks: int,
        pressure_threshold: float,
        minimum_move: float,
    ) -> None:
        self.window_ms = window_seconds * 1000
        self.minimum_ticks = minimum_ticks
        self.pressure_threshold = pressure_threshold
        self.minimum_move = minimum_move
        self._ticks: deque[QuoteTick] = deque()
        self._changes: deque[tuple[int, float]] = deque()
        self.last_reason = "INITIALIZING"

    def add_mt5_quote(self, mt5: Any, symbol: str, tick: QuoteTick) -> PressureSignal | None:
        """Fill the rolling window with broker ticks, then evaluate only the latest quote."""
        previous = self._ticks[-1].time_msc if self._ticks else None
        if previous is not None and tick.time_msc <= previous:
            return self.add(tick)
        start_msc = tick.time_msc - self.window_ms
        if previous is not None:
            start_msc = max(start_msc, previous + 1)
        if start_msc < tick.time_msc:
            # MT5 expects its raw broker epoch for history ranges, as for symbol_info_tick.
            try:
                rates = mt5.copy_ticks_range(
                    symbol,
                    datetime.fromtimestamp(start_msc / 1000, UTC),
                    datetime.fromtimestamp(tick.time_msc / 1000, UTC),
                    mt5.COPY_TICKS_ALL,
                )
                if rates is None:
                    self.last_reason = "NATIVE_TICK_HISTORY_UNAVAILABLE"
                    return None
                history = sorted(
                    (
                        QuoteTick(int(rate["time_msc"]), float(rate["bid"]), float(rate["ask"]))
                        for rate in rates
                        if start_msc <= int(rate["time_msc"]) < tick.time_msc
                    ),
                    key=lambda quote: quote.time_msc,
                )
            except Exception:
                self.last_reason = "NATIVE_TICK_HISTORY_UNAVAILABLE"
                return None
            for observation in history:
                self.add(observation)
        return self.add(tick)

    def add(self, tick: QuoteTick) -> PressureSignal | None:
        if not all(math.isfinite(x) and x > 0 for x in (tick.bid, tick.ask)):
            self.last_reason = "INVALID_QUOTE"
            return None
        if tick.ask < tick.bid:
            self.last_reason = "CROSSED_QUOTE"
            return None
        if self._ticks and tick.time_msc <= self._ticks[-1].time_msc:
            self.last_reason = "DUPLICATE_OR_OUT_OF_ORDER_TICK"
            return None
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
            self.last_reason = "INSUFFICIENT_TICK_SAMPLES"
            return None

        directional = [change for _, change in self._changes if abs(change) >= 1e-9]
        if len(directional) < max(4, self.minimum_ticks // 2):
            self.last_reason = "INSUFFICIENT_DIRECTIONAL_TICKS"
            return None
        up = sum(change > 0 for change in directional)
        down = sum(change < 0 for change in directional)
        pressure = (up - down) / len(directional)
        move = self._ticks[-1].mid - self._ticks[0].mid
        span = (self._ticks[-1].time_msc - self._ticks[0].time_msc) / 1000.0
        split = max(1, len(directional) // 2)
        prior_changes = directional[:split]
        recent_changes = directional[split:] or directional[-1:]

        def directional_pressure(changes: list[float]) -> float:
            positive = sum(change > 0 for change in changes)
            negative = sum(change < 0 for change in changes)
            return (positive - negative) / len(changes)

        prior_pressure = directional_pressure(prior_changes)
        recent_pressure = directional_pressure(recent_changes)
        path = sum(abs(change) for change in directional)
        path_efficiency = min(1.0, abs(move) / path) if path > 0 else 0.0
        window_low = min(item.mid for item in self._ticks)
        window_high = max(item.mid for item in self._ticks)
        window_span = window_high - window_low
        range_location = (
            0.5 if window_span <= 1e-12 else (self._ticks[-1].mid - window_low) / window_span
        )
        if pressure >= self.pressure_threshold and move >= self.minimum_move:
            self.last_reason = "BUY_PRESSURE_QUALIFIED"
            return PressureSignal(
                "BUY",
                pressure,
                move,
                len(self._ticks),
                span,
                recent_pressure,
                prior_pressure,
                path_efficiency,
                range_location,
                window_low,
                window_high,
            )
        if pressure <= -self.pressure_threshold and move <= -self.minimum_move:
            self.last_reason = "SELL_PRESSURE_QUALIFIED"
            return PressureSignal(
                "SELL",
                pressure,
                move,
                len(self._ticks),
                span,
                recent_pressure,
                prior_pressure,
                path_efficiency,
                range_location,
                window_low,
                window_high,
            )
        if abs(pressure) < self.pressure_threshold:
            self.last_reason = "TICK_PRESSURE_BELOW_THRESHOLD"
        else:
            self.last_reason = "PRICE_MOVE_BELOW_THRESHOLD"
        return None


def closed_m1_context(
    rates: Any,
    *,
    now: datetime | None = None,
    timestamp_offset_seconds: int = 0,
) -> dict[str, float | str] | None:
    """Return direction from fully closed M1 bars available at ``now``."""
    frame = pd.DataFrame(rates)
    if len(frame) < 55 or "close" not in frame:
        return None
    if now is None or "time" not in frame:
        closed = frame.iloc[:-1].copy()
        available_at: datetime | None = None
    else:
        if now.tzinfo is None:
            raise ValueError("M1 synchronization time must be timezone-aware")
        frame["normalized_time"] = pd.to_datetime(frame["time"], unit="s", utc=True) - pd.Timedelta(
            seconds=timestamp_offset_seconds
        )
        frame["available_at"] = frame["normalized_time"] + pd.Timedelta(minutes=1)
        closed = frame.loc[frame["available_at"] <= pd.Timestamp(now).tz_convert("UTC")].copy()
        available_at = (
            None if closed.empty else pd.Timestamp(closed["available_at"].iloc[-1]).to_pydatetime()
        )
    if len(closed) < 54:
        return None
    close = closed["close"].astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    last_close = float(close.iloc[-1])
    last_fast = float(ema20.iloc[-1])
    previous_fast = float(ema20.iloc[-2])
    last_slow = float(ema50.iloc[-1])
    last_open = float(closed["open"].iloc[-1]) if "open" in closed else last_close
    last_high = float(closed["high"].iloc[-1]) if "high" in closed else last_close
    last_low = float(closed["low"].iloc[-1]) if "low" in closed else last_close
    high = closed["high"].astype(float) if "high" in closed else close
    low = closed["low"].astype(float) if "low" in closed else close
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = float(true_range.rolling(14, min_periods=14).mean().iloc[-1])
    close_5 = float(close.iloc[-6])
    pivot_low = low.shift(2).where(
        (low.shift(2) < low.shift(4))
        & (low.shift(2) <= low.shift(3))
        & (low.shift(2) < low.shift(1))
        & (low.shift(2) <= low)
    )
    confirmed_support_series = pivot_low.ffill()
    confirmed_support = (
        float(confirmed_support_series.iloc[-1])
        if pd.notna(confirmed_support_series.iloc[-1])
        else float(low.tail(20).min())
    )
    candle_direction = (
        "BUY" if last_close > last_open else "SELL" if last_close < last_open else "NEUTRAL"
    )
    if last_close > last_fast and last_fast >= previous_fast and last_fast > last_slow:
        direction = "BUY"
    elif last_close < last_fast and last_fast <= previous_fast and last_fast < last_slow:
        direction = "SELL"
    else:
        direction = "NEUTRAL"
    result: dict[str, float | str] = {
        "direction": direction,
        "close": last_close,
        "ema20": last_fast,
        "ema50": last_slow,
        "ema20_slope": last_fast - previous_fast,
        "open": last_open,
        "high": last_high,
        "low": last_low,
        "candle_direction": candle_direction,
        "atr14": atr14,
        "close_5": close_5,
        "confirmed_support": confirmed_support,
        "close_ema20_extension_atr": (0.0 if atr14 <= 0 else (last_close - last_fast) / atr14),
        "recent_downward_displacement_atr": (
            0.0 if atr14 <= 0 else max(0.0, (close_5 - last_close) / atr14)
        ),
        "distance_to_m1_support_atr": (
            0.0 if atr14 <= 0 else (last_close - confirmed_support) / atr14
        ),
    }
    if available_at is not None:
        assert now is not None
        result["available_at"] = available_at.isoformat()
        result["age_seconds"] = max(0.0, (now.astimezone(UTC) - available_at).total_seconds())
    return result


def price_distance_for_cash(
    cash: float, *, volume: float, tick_size: float, tick_value: float
) -> float:
    if not all(math.isfinite(x) and x > 0 for x in (cash, volume, tick_size, tick_value)):
        raise ValueError("invalid cash-to-price conversion inputs")
    raw = cash * tick_size / (volume * tick_value)
    return math.ceil(raw / tick_size - 1e-9) * tick_size


def build_demo_candidate(
    signal: PressureSignal,
    *,
    bid: float,
    ask: float,
    stop_distance: float,
    now: datetime,
    execution_direction: str | None = None,
    strategy_name: str = "tick_pressure_micro_scalper",
) -> dict[str, Any]:
    if now.tzinfo is None:
        raise ValueError("candidate time must be timezone-aware")
    direction = execution_direction or signal.direction
    if direction not in {"BUY", "SELL"}:
        raise ValueError("execution direction must be BUY or SELL")
    entry = ask if direction == "BUY" else bid
    stop = entry - stop_distance if direction == "BUY" else entry + stop_distance
    # Candidate-quality geometry remains 1.5R. The demo executor converts the
    # broker TP to the configured small account-currency target after sizing.
    target = entry + 1.5 * stop_distance if direction == "BUY" else entry - 1.5 * stop_distance
    stamp = now.astimezone(UTC)
    identity = (
        f"micro|{strategy_name}|{signal.direction}|{direction}|"
        f"{int(stamp.timestamp())}|{entry:.2f}|{signal.pressure:.3f}"
    )
    return {
        "event_id": hashlib.sha256(identity.encode()).hexdigest()[:24],
        "pipeline": "MICRO_SCALPER_DEMO",
        "strategy_name": strategy_name,
        "strategy_version": "0.2.0-experimental-demo",
        "direction": direction,
        "source_signal_direction": signal.direction,
        "entry": entry,
        "stop_loss": stop,
        "take_profit": target,
        "reward_risk": 1.5,
        "detection_timestamp": stamp.isoformat(),
        "expiry": (stamp + timedelta(seconds=12)).isoformat(),
        "qualification_status": "QUALIFIED",
        "execution_eligible": True,
        "market_regime": "MICRO_MOMENTUM",
        "tick_pressure": round(signal.pressure, 4),
        "tick_price_move": round(signal.price_move, 4),
        "tick_samples": signal.ticks,
        "tick_range_location": signal.range_location,
        "tick_window_low": signal.window_low,
        "tick_window_high": signal.window_high,
    }
