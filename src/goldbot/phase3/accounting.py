from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PaperAccountingSpec:
    """Frozen broker economics for one simulated position.

    MT5 tick values are normally expressed in account currency for one lot. When they
    are unavailable, contract size plus an explicit profit-to-account conversion rate
    is used. Silent currency assumptions are forbidden.
    """

    symbol: str
    account_currency: str
    profit_currency: str
    tick_size: float
    tick_value_profit: float
    tick_value_loss: float
    contract_size: float
    profit_to_account_rate: float | None = None
    commission_per_lot_per_side: float = 0.0

    def validate(self) -> None:
        if self.tick_size <= 0:
            raise ValueError("tick size must be positive")
        if min(self.tick_value_profit, self.tick_value_loss, self.contract_size) < 0:
            raise ValueError("tick values and contract size cannot be negative")
        if self.commission_per_lot_per_side < 0:
            raise ValueError("commission cannot be negative")
        if self.tick_value_profit <= 0 or self.tick_value_loss <= 0:
            if self.contract_size <= 0:
                raise ValueError("contract size is required when MT5 tick values are absent")
            if (
                self.profit_currency != self.account_currency
                and self.profit_to_account_rate is None
            ):
                raise ValueError("explicit currency conversion rate is required")
        if self.profit_to_account_rate is not None and self.profit_to_account_rate <= 0:
            raise ValueError("currency conversion rate must be positive")


@dataclass(frozen=True)
class CostBreakdown:
    gross_price_pnl: float
    commission: float
    spread_attribution: float
    slippage_attribution: float
    net_pnl: float


class MonetaryCalculator:
    def __init__(self, spec: PaperAccountingSpec) -> None:
        spec.validate()
        self._spec = spec

    def price_pnl(
        self,
        *,
        entry: float,
        exit_price: float,
        direction: str,
        volume_lots: float,
    ) -> float:
        if volume_lots <= 0 or not all(math.isfinite(value) for value in (entry, exit_price)):
            raise ValueError("prices and virtual volume must be valid")
        signed_move = exit_price - entry if direction == "BUY" else entry - exit_price
        tick_value = (
            self._spec.tick_value_profit if signed_move >= 0 else self._spec.tick_value_loss
        )
        if tick_value > 0:
            return signed_move / self._spec.tick_size * tick_value * volume_lots
        rate = self._spec.profit_to_account_rate or 1.0
        return signed_move * self._spec.contract_size * volume_lots * rate

    def price_distance_cost(self, distance: float, volume_lots: float) -> float:
        if distance < 0:
            raise ValueError("cost distance cannot be negative")
        return abs(
            self.price_pnl(
                entry=0.0,
                exit_price=distance,
                direction="BUY",
                volume_lots=volume_lots,
            )
        )

    def close_breakdown(
        self,
        *,
        entry: float,
        exit_price: float,
        direction: str,
        volume_lots: float,
        spread_distance: float = 0.0,
        slippage_distance: float = 0.0,
    ) -> CostBreakdown:
        gross = self.price_pnl(
            entry=entry,
            exit_price=exit_price,
            direction=direction,
            volume_lots=volume_lots,
        )
        commission = 2.0 * self._spec.commission_per_lot_per_side * volume_lots
        spread = self.price_distance_cost(spread_distance, volume_lots)
        slippage = self.price_distance_cost(slippage_distance, volume_lots)
        # Entry and exit prices are executable bid/ask prices, so spread/slippage are
        # attribution fields already embedded in gross price P&L. Only commission is
        # subtracted separately.
        return CostBreakdown(
            gross_price_pnl=round(gross, 8),
            commission=round(commission, 8),
            spread_attribution=round(spread, 8),
            slippage_attribution=round(slippage, 8),
            net_pnl=round(gross - commission, 8),
        )
