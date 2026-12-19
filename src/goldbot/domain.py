from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any


class Decision(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    WAIT = "WAIT"
    NO_TRADE = "NO_TRADE"


class Timeframe(StrEnum):
    M1 = "M1"
    M3 = "M3"
    M5 = "M5"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"


@dataclass(frozen=True)
class AccountSnapshot:
    login: int
    server: str
    trade_mode: int
    trade_allowed: bool
    trade_expert: bool
    balance: float
    equity: float
    currency: str


@dataclass(frozen=True)
class SymbolSpec:
    name: str
    digits: int
    point: float
    tick_size: float
    tick_value: float
    volume_min: float
    volume_max: float
    volume_step: float
    stops_level: int
    contract_size: float = 0.0
    tick_value_profit: float = 0.0
    tick_value_loss: float = 0.0
    profit_currency: str = ""


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class TradePlan:
    direction: Decision
    entry_low: float
    entry_high: float
    stop_loss: float
    take_profit: float
    reward_risk: float
    invalidation: str
    valid_for_bars: int = 2


@dataclass(frozen=True)
class LevelZone:
    timeframe: str
    side: str
    low: float
    high: float
    midpoint: float
    touches: int
    distance_atr: float
    strength: float
    volume_ratio: float
    volume_confirmed: bool
    role_reversed: bool


@dataclass(frozen=True)
class AnalysisResult:
    timestamp: datetime
    symbol: str
    decision: Decision
    technical_score: float
    regime: str
    reasons: tuple[str, ...]
    blockers: tuple[str, ...] = field(default_factory=tuple)
    plan: TradePlan | None = None
    levels: tuple[LevelZone, ...] = field(default_factory=tuple)
    feature_snapshot: dict[str, float | str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
