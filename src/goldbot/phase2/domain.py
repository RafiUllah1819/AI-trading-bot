from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from goldbot.domain import Decision, Timeframe


class StructureEventType(StrEnum):
    SWING_HIGH = "SWING_HIGH"
    SWING_LOW = "SWING_LOW"
    LIQUIDITY_SWEEP = "LIQUIDITY_SWEEP"
    BOS = "BOS"
    CHOCH = "CHOCH"
    BREAKOUT = "BREAKOUT"
    RETEST = "RETEST"


class MarketRegime(StrEnum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    VOLATILITY_EXPANSION = "VOLATILITY_EXPANSION"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class StructureEvent:
    event_id: str
    event_type: StructureEventType
    direction: Decision
    timeframe: Timeframe
    source_pivot_time: str
    source_pivot_price: float
    confirmation_time: str
    availability_time: str
    reference_price: float
    invalidation_criteria: str
    invalidation_price: float | None
    expires_at: str
    invalidated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StrategyCandidate:
    strategy_id: str
    strategy_version: str
    eligible: bool
    accepted: bool
    direction: Decision | None
    entry: float | None
    stop: float | None
    target: float | None
    expected_holding_bars: int
    eligibility_requirements: tuple[str, ...]
    entry_conditions: tuple[str, ...]
    invalidation_conditions: tuple[str, ...]
    rejection_reasons: tuple[str, ...]
    regime: MarketRegime
    structure_event_ids: tuple[str, ...] = ()

    @property
    def reward_risk(self) -> float | None:
        if self.entry is None or self.stop is None or self.target is None:
            return None
        risk = abs(self.entry - self.stop)
        # Price subtraction can put a proposal designed for 1.5R just below the gate.
        return round(abs(self.target - self.entry) / risk, 9) if risk > 0 else None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["reward_risk"] = self.reward_risk
        return payload


@dataclass(frozen=True)
class RoutedDecision:
    regime: MarketRegime
    decision: Decision
    selected: StrategyCandidate | None
    candidates: tuple[StrategyCandidate, ...]
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
