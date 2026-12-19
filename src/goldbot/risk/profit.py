from __future__ import annotations


def price_distance_for_profit(
    *,
    target_profit: float,
    volume_lots: float,
    tick_size: float,
    tick_value: float,
) -> float:
    """Return the price move required for a profit in the account currency."""
    if min(target_profit, volume_lots, tick_size, tick_value) <= 0:
        raise ValueError("profit, volume, tick size, and tick value must be positive")
    return target_profit / (tick_value * volume_lots) * tick_size


def profit_for_price_move(
    *,
    price_move: float,
    volume_lots: float,
    tick_size: float,
    tick_value: float,
) -> float:
    """Convert an absolute favorable price move into account-currency profit."""
    if min(volume_lots, tick_size, tick_value) <= 0:
        raise ValueError("volume, tick size, and tick value must be positive")
    return price_move / tick_size * tick_value * volume_lots
