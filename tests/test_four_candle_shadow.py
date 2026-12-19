from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.experimental.four_candle_shadow import (
    Bar,
    advance_four_candle_shadow,
    formation,
    read_four_candle_shadow,
)


class TickSource:
    def __init__(self, ticks: pd.DataFrame) -> None:
        self.frame = ticks

    def ticks(
        self, symbol: str, start: datetime, end: datetime, *, allow_empty: bool,
    ) -> pd.DataFrame:
        return self.frame.loc[self.frame["time"].between(start, end)]


def test_candle_three_can_extend_above_inside_high() -> None:
    stamp = datetime(2026, 12, 10, tzinfo=UTC)
    parent = Bar(stamp, 3302, 3310, 3290, 3301)
    inside = Bar(stamp, 3297, 3304, 3296, 3303)
    third = Bar(stamp, 3300, 3307, 3297, 3305)
    assert formation(parent, inside, third)
    assert not formation(parent, inside, third._replace(low=3295))
    assert not formation(parent, inside, third._replace(high=3310))


@pytest.mark.parametrize(("opposite", "expected"), [
    (True, "AMBIGUOUS"),
    (False, "FAILED FOLLOW-THROUGH"),
])
def test_uses_bid_live_and_persists_two_sided_breaks(
    tmp_path: Path, opposite: bool, expected: str,
) -> None:
    path = tmp_path / "four.db"
    start = datetime(2026, 12, 10, 10, tzinfo=UTC)
    step = timedelta(minutes=5)
    opens = start + 3 * step
    expires = opens + step
    frame = pd.DataFrame([
        (start, 3302, 3310, 3290, 3301),
        (start + step, 3297, 3304, 3296, 3303),
        (start + 2 * step, 3300, 3307, 3297, 3305),
        (opens, 3305, 3311, 3289 if opposite else 3304, 3305),
    ], columns=["time", "open", "high", "low", "close"])
    ticks = pd.DataFrame([
        (opens + timedelta(seconds=1), 3307, 3307.60),
        (opens + timedelta(seconds=2), 3307.5, 3309),
        (opens + timedelta(seconds=3), 3308, 3308.60),
        (opens + timedelta(seconds=4), 3311, 3311.60),
        (opens + timedelta(seconds=100), 3289 if opposite else 3305,
         3289.60 if opposite else 3305.60),
        (expires, 3293, 3293.60),  # belongs to the next candle
    ], columns=["time", "bid", "ask"])
    gateway = cast(ReadOnlyMT5Gateway, TickSource(ticks))
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)

    def poll(at: datetime) -> dict[str, object]:
        advance_four_candle_shadow(path, "GOLD", Timeframe.M5, frame, gateway, spec, at, 80)
        journal = read_four_candle_shadow(path, "GOLD")
        [setup] = journal["timeframes"][0]["recent"]
        return dict(setup)

    assert poll(opens + timedelta(seconds=1))["status"] == "WAITING"
    assert poll(opens + timedelta(seconds=2))["status"] == "SPREAD BLOCKED"
    provisional = poll(opens + timedelta(seconds=3))
    assert provisional["status"] == "BUY TRIGGERED"
    assert provisional["buy_ask"] == 3308.60
    assert provisional["entry"] == 3308.60
    assert provisional["entry_at"] == provisional["buy_eligible_at"]
    assert provisional["parent_low"] == 3290
    assert provisional["parent_high"] == 3310
    settled = poll(expires)
    assert settled["status"] == expected
    assert (settled["sell_at"] is not None) == opposite
    assert settled["parent_buy_at"] == (opens + timedelta(seconds=4)).isoformat()
    assert (settled["parent_sell_at"] is not None) == opposite
    assert settled["buy_eligible_at"] == provisional["buy_eligible_at"]
    assert settled["trade_status"] == ("STOP LOSS" if opposite else "OPEN")
    assert poll(expires) == settled


@pytest.mark.parametrize(("timeframe", "buy"), [(Timeframe.M5, True), (Timeframe.M3, False)])
def test_shadow_entry_uses_breakout_tick_and_parent_stop(
    tmp_path: Path, timeframe: Timeframe, buy: bool,
) -> None:
    path = tmp_path / "four.db"
    start = datetime(2026, 12, 10, 10, tzinfo=UTC)
    step = timedelta(minutes=int(timeframe.value[1:]))
    opens = start + 3 * step
    side_price = 3308 if buy else 3295
    frame = pd.DataFrame([
        (start, 3302, 3310, 3290, 3301),
        (start + step, 3297, 3304, 3296, 3303),
        (start + 2 * step, 3300, 3307, 3297, 3305),
        (opens, 3305, max(3305, side_price), min(3305, side_price), side_price),
    ], columns=["time", "open", "high", "low", "close"])
    filled_at = opens + timedelta(seconds=2)
    exit_at = opens + timedelta(seconds=3)
    ticks = pd.DataFrame([
        (opens + timedelta(seconds=1), side_price, side_price + 1.50),
        (filled_at, 3308 if buy else 3295, 3308.60 if buy else 3295.60),
        (exit_at, 3327.31 if buy else 3309.90, 3327.91 if buy else 3310.50),
    ], columns=["time", "bid", "ask"])
    gateway = cast(ReadOnlyMT5Gateway, TickSource(ticks))
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)

    def poll(at: datetime) -> dict[str, object]:
        advance_four_candle_shadow(path, "GOLD", timeframe, frame, gateway, spec, at, 80, 5)
        return next(
            item for item in read_four_candle_shadow(path, "GOLD")["timeframes"]
            if item["timeframe"] == timeframe.value
        )

    waiting = poll(opens + timedelta(seconds=1))
    assert waiting["recent"][0]["entry"] is None
    entry = poll(filled_at)
    assert entry["recent"][0]["trade_status"] == "OPEN"
    assert entry["recent"][0]["entry_at"] == filled_at.isoformat()
    assert entry["recent"][0]["trade_side"] == ("BUY" if buy else "SELL")
    assert entry["summary"]["open"] == 1
    assert entry["summary"]["net_pnl"] == 0
    closed = poll(exit_at)
    [trade] = closed["recent"]
    assert trade["entry"] == (3308.65 if buy else 3294.95)
    assert trade["target"] == (3327.30 if buy else 3279.90)
    assert trade["stop"] == (3290 if buy else 3310)
    assert trade["trade_status"] == ("TAKE PROFIT" if buy else "STOP LOSS")
    assert trade["pnl"] == (18.65 if buy else -15.60)
    assert closed["summary"]["net_pnl"] == trade["pnl"]
    assert trade["planned_risk"] == pytest.approx(18.65 if buy else 15.05)
    if timeframe == Timeframe.M5:
        assert trade["risk_cap_skipped"] == 1
        assert closed["risk_cap"]["skipped"] == 1
        assert closed["risk_cap"]["summary"]["entries"] == 0
        assert closed["risk_cap"]["summary"]["net_pnl"] == 0
    else:
        assert "risk_cap" not in closed
        assert trade["risk_cap_skipped"] == 0
    assert poll(exit_at) == closed


@pytest.mark.parametrize(("parent_low", "rising", "expected"), [
    (3298, True, "ENTERED"),
    (3294, True, "RISK CAP BLOCKED"),
    (3298, False, "EMA ALIGNMENT BLOCKED"),
])
def test_m5_ema_trial_has_independent_trigger_and_journal(
    tmp_path: Path, parent_low: float, rising: bool, expected: str,
) -> None:
    path = tmp_path / "four.db"
    start = datetime(2026, 12, 10, 10, tzinfo=UTC)
    step = timedelta(minutes=5)
    opens = start + 65 * step
    warmup = [
        (start + i * step, px, px + 0.1, px - 0.1, px)
        for i in range(62)
        for px in (3260 + i * 0.6 if rising else 3360 - i * 0.6,)
    ]
    frame = pd.DataFrame([
        *warmup,
        (opens - 3 * step, 3300, 3305, parent_low, 3301),
        (opens - 2 * step, 3300, 3301.9, 3299.5, 3301),
        (opens - step, 3300, 3302, 3299.6, 3301.5),
        (opens, 3301.5, 3310, 3301, 3310),
    ], columns=["time", "open", "high", "low", "close"])
    first, filtered, exit_at = [opens + timedelta(seconds=i) for i in (1, 2, 3)]
    ticks = pd.DataFrame([
        (first, 3302.20, 3302.55),
        (filtered, 3303.10, 3303.50),
        (exit_at, 3310.00, 3310.40),
    ], columns=["time", "bid", "ask"])
    gateway = cast(ReadOnlyMT5Gateway, TickSource(ticks))
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)

    def poll(at: datetime) -> dict[str, object]:
        advance_four_candle_shadow(path, "GOLD", Timeframe.M5, frame, gateway, spec, at, 80, 5)
        return dict(read_four_candle_shadow(path, "GOLD")["m5_ema_trial"])

    poll(opens - step)
    early = poll(first)
    assert early["filtered"]["entries"] == 0
    final = poll(exit_at)
    [trade] = final["recent"]
    assert trade["status"] == expected
    assert final["filtered"]["entries"] == int(expected == "ENTERED")
    if expected == "ENTERED":
        assert trade["entry"] == 3303.55
        assert trade["target"] == 3309.10
        assert trade["stop"] == 3298
        assert final["filtered"]["net_pnl"] == 5.55
        assert final["baseline"]["net_pnl"] == 4.60
    assert poll(exit_at) == final
