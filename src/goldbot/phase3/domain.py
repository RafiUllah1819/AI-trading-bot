from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class PaperState(StrEnum):
    CANDIDATE = "CANDIDATE"
    ACCEPTED = "ACCEPTED"
    VIRTUAL_OPEN = "VIRTUAL_OPEN"
    VIRTUAL_CLOSED = "VIRTUAL_CLOSED"


@dataclass(frozen=True)
class QualityEstimate:
    probability_win: float
    probability_loss: float
    probability_time_exit: float
    probability_lower_bound: float
    calibration_error: float | None
    model_version: str
    sample_size: int


@dataclass(frozen=True)
class ExpectedValueDecision:
    accepted: bool
    net_expectancy_r: float | None
    conservative_expectancy_r: float | None
    estimated_cost_r: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RiskDecision:
    accepted: bool
    volume_lots: float
    risk_amount: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
