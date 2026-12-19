from datetime import UTC

import numpy as np
import pandas as pd

from goldbot.analysis.levels import (
    classify_price_action,
    detect_price_zones,
    nearest_opposing_zone,
)
from goldbot.domain import Timeframe
from goldbot.features.indicators import add_features


def oscillating_bars(periods: int = 240) -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=periods, freq="15min", tz=UTC)
    close = 100 + np.sin(np.linspace(0, 18 * np.pi, periods)) * 5
    return pd.DataFrame(
        {
            "time": times,
            "open": close - 0.15,
            "high": close + 0.6,
            "low": close - 0.6,
            "close": close,
            "tick_volume": np.full(periods, 100),
            "spread": np.full(periods, 20),
        }
    )


def test_confirmed_pivots_form_support_and_resistance_zones() -> None:
    frame = add_features(oscillating_bars())
    zones = detect_price_zones(frame, Timeframe.M15)
    assert any(zone.side == "SUPPORT" and zone.touches >= 2 for zone in zones)
    assert any(zone.side == "RESISTANCE" and zone.touches >= 2 for zone in zones)
    assert all(zone.low < zone.high for zone in zones)


def test_nearest_opposing_zone_selects_correct_side() -> None:
    zones = detect_price_zones(add_features(oscillating_bars()), Timeframe.H1)
    close = float(oscillating_bars().iloc[-1]["close"])
    buy_zone = nearest_opposing_zone(zones, "BUY", close)
    sell_zone = nearest_opposing_zone(zones, "SELL", close)
    assert buy_zone is None or buy_zone.side == "RESISTANCE"
    assert sell_zone is None or sell_zone.side == "SUPPORT"


def test_bullish_breakout_is_classified_from_closed_candles() -> None:
    frame = oscillating_bars(40)
    frame.loc[:, ["open", "high", "low", "close"]] = [100.0, 101.0, 99.0, 100.0]
    frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = [100.0, 104.5, 99.8, 104.0]
    assert classify_price_action(add_features(frame)) == "BULLISH_BREAKOUT"


def test_latest_pivots_require_right_side_confirmation() -> None:
    frame = oscillating_bars(80)
    frame.loc[frame.index[-2:], ["open", "high", "low", "close"]] = [
        120.0,
        150.0,
        119.0,
        121.0,
    ]
    unconfirmed = detect_price_zones(add_features(frame), Timeframe.M15)
    assert all(zone.midpoint < 140.0 for zone in unconfirmed)

    future = oscillating_bars(2)
    future["time"] = pd.date_range(
        frame["time"].iloc[-1] + pd.Timedelta(minutes=15),
        periods=2,
        freq="15min",
        tz=UTC,
    )
    future.loc[:, ["open", "high", "low", "close"]] = [100.0, 101.0, 99.0, 100.0]
    confirmed = detect_price_zones(
        add_features(pd.concat([frame, future], ignore_index=True)),
        Timeframe.M15,
    )
    assert any(zone.midpoint >= 140.0 for zone in confirmed)
