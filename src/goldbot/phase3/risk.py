from __future__ import annotations

import math
from dataclasses import dataclass

from goldbot.phase3.domain import RiskDecision


@dataclass(frozen=True)
class SymbolEconomics:
    tick_size: float
    tick_value: float
    volume_min: float
    volume_max: float
    volume_step: float
    tick_value_loss: float | None = None
    contract_size: float = 0.0
    profit_to_account_rate: float | None = None


@dataclass(frozen=True)
class VirtualRiskConfig:
    risk_fraction: float = 0.005
    maximum_daily_loss_fraction: float = 0.02
    maximum_drawdown_fraction: float = 0.10
    maximum_consecutive_losses: int = 3
    maximum_open_risk_fraction: float = 0.02
    maximum_concurrent_positions: int = 2
    maximum_spread_points: float = 80.0
    maximum_slippage_points: float = 20.0
    maximum_market_data_age_seconds: float = 30.0


@dataclass(frozen=True)
class VirtualAccountState:
    balance: float
    equity: float
    peak_equity: float
    daily_realized_pnl: float
    consecutive_losses: int
    open_risk_amount: float
    open_positions: int
    market_data_age_seconds: float = 0.0
    broker_connected: bool = True


class VirtualRiskManager:
    """Sizes simulated positions only; it cannot submit or modify an order."""

    def __init__(self, config: VirtualRiskConfig) -> None:
        self._config = config

    def evaluate(
        self,
        state: VirtualAccountState,
        symbol: SymbolEconomics,
        *,
        stop_distance: float,
        spread_points: float,
        expected_slippage_points: float,
    ) -> RiskDecision:
        reasons: list[str] = []
        if state.balance <= 0 or stop_distance <= 0:
            reasons.append("invalid virtual account or stop distance")
        drawdown = 1.0 - state.equity / state.peak_equity if state.peak_equity > 0 else 1.0
        if state.daily_realized_pnl <= -state.balance * self._config.maximum_daily_loss_fraction:
            reasons.append("maximum daily virtual loss reached")
        if drawdown >= self._config.maximum_drawdown_fraction:
            reasons.append("maximum virtual equity drawdown reached")
        if state.consecutive_losses >= self._config.maximum_consecutive_losses:
            reasons.append("consecutive-loss pause active")
        if state.open_positions >= self._config.maximum_concurrent_positions:
            reasons.append("maximum concurrent virtual positions reached")
        if not state.broker_connected:
            reasons.append("broker data connection unavailable")
        if state.market_data_age_seconds > self._config.maximum_market_data_age_seconds:
            reasons.append("market data is stale")
        if spread_points > self._config.maximum_spread_points:
            reasons.append("spread limit exceeded")
        if expected_slippage_points > self._config.maximum_slippage_points:
            reasons.append("slippage limit exceeded")
        loss_tick_value = symbol.tick_value_loss or symbol.tick_value
        valid_tick_value = symbol.tick_size > 0 and loss_tick_value > 0
        conversion_rate = symbol.profit_to_account_rate or 0.0
        valid_contract_fallback = symbol.contract_size > 0 and conversion_rate > 0
        if symbol.volume_step <= 0 or not (valid_tick_value or valid_contract_fallback):
            reasons.append("invalid broker symbol specification")
        risk_amount = max(0.0, state.balance * self._config.risk_fraction)
        if (
            state.open_risk_amount + risk_amount
            > state.balance * self._config.maximum_open_risk_fraction
        ):
            reasons.append("maximum aggregate virtual exposure exceeded")
        if valid_tick_value:
            loss_per_lot = stop_distance / symbol.tick_size * loss_tick_value
        elif valid_contract_fallback:
            loss_per_lot = stop_distance * symbol.contract_size * conversion_rate
        else:
            loss_per_lot = 0.0
        raw_volume = risk_amount / loss_per_lot if loss_per_lot > 0 else 0.0
        stepped = math.floor(raw_volume / symbol.volume_step) * symbol.volume_step
        volume = min(symbol.volume_max, max(0.0, stepped))
        if volume < symbol.volume_min:
            reasons.append("calculated virtual volume is below broker minimum")
            volume = 0.0
        return RiskDecision(not reasons, round(volume, 8), round(risk_amount, 2), tuple(reasons))
