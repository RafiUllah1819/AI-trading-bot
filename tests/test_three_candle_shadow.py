from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from goldbot.config import Settings
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.experimental.three_candle_shadow import (
    Bar,
    _entries,
    advance_three_candle_shadow,
    buy_pattern,
    read_three_candle_shadow,
    sell_pattern,
)


@pytest.mark.parametrize(
    ("timeframe", "minutes", "expected"),
    [
        (Timeframe.M3, 3, {8: -15.05, 6: 6.0}),
        (Timeframe.M5, 5, {6: 6.0}),
        (Timeframe.M15, 15, {15: -15.05}),
    ],
)
def test_three_candle_shadow_waits_for_breakout_and_persists_outcomes(
    tmp_path: Path, timeframe: Timeframe, minutes: int, expected: dict[int, float],
) -> None:
    settings = Settings(experimental_signal_db=tmp_path / "three.db", phase1_slippage_points=5)
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    step = timedelta(minutes=minutes)
    start = datetime(2026, 12, 7, tzinfo=UTC)
    prices = [(3704, 3705, 3699, 3704)] * 10 + [
        (3704, 3706, 3700, 3702),  # parent
        (3702, 3704, 3701, 3703),  # inside
        (3703, 3706, 3701, 3702),  # sweeps the inside high, touches parent high
        (3702, 3703, 3699, 3699.8),  # first bearish break
        (3699.8, 3701, 3692.9, 3694),  # reaches $6 but falls short of $8 after spread
        (3694, 3716, 3693, 3715),  # later M3 $15 stop
    ]
    frame = pd.DataFrame([
        (start + i * step, *values, 10) for i, values in enumerate(prices)
    ], columns=["time", "open", "high", "low", "close", "spread"])

    def journal() -> list[dict[str, object]]:
        return next(row["recent"] for row in read_three_candle_shadow(
            settings.experimental_signal_db, settings.symbol,
        ) if row["timeframe"] == timeframe.value)

    advance_three_candle_shadow(settings, frame, timeframe, spec, start + 10 * step)
    advance_three_candle_shadow(settings, frame, timeframe, spec, start + 14 * step)
    assert journal() == []
    advance_three_candle_shadow(settings, frame, timeframe, spec, start + 15 * step)
    if timeframe == Timeframe.M3:
        assert {row["pnl"] for row in journal()} == {6.0, None}
    for _ in range(2):
        advance_three_candle_shadow(settings, frame, timeframe, spec, start + 16 * step)
    assert {row["tp_cash"]: row["pnl"] for row in journal()} == expected
    shadow = next(row for row in read_three_candle_shadow(
        settings.experimental_signal_db, settings.symbol,
    ) if row["timeframe"] == timeframe.value)
    all_plans = shadow["plans"] + shadow["research"]
    assert len({(row["tp"], row["sl"]) for row in all_plans}) == len(all_plans) == 11
    assert next(row for row in all_plans if row["tp"] == row["sl"] == 15)["losses"] == 1


def test_sell_accepts_body_and_lower_wick_outside_inside_candle() -> None:
    stamp = datetime(2026, 12, 7, tzinfo=UTC)
    parent = Bar(stamp, 12, 16, 8, 13, 10)
    inside = Bar(stamp, 12, 14, 10, 13, 10)
    test = Bar(stamp, 15, 16, 9, 13, 10)
    assert sell_pattern(parent, inside, test)
    assert not sell_pattern(parent, inside, test, close_only=False)
    assert not sell_pattern(parent, inside, test._replace(close=14.01))
    assert not sell_pattern(parent, inside, test._replace(high=16.01))
    assert not sell_pattern(parent, inside, test._replace(open=13, high=14))


def test_close_inside_buy_allows_body_and_upper_wick_outside_inside_candle() -> None:
    stamp = datetime(2026, 12, 7, tzinfo=UTC)
    parent = Bar(stamp, 12, 16, 8, 13, 10)
    inside = Bar(stamp, 12, 14, 10, 13, 10)
    test = Bar(stamp, 9, 15, 8, 13, 10)
    assert buy_pattern(parent, inside, test, close_only=True)
    assert not buy_pattern(parent, inside, test)
    assert not buy_pattern(parent, inside, test._replace(close=14.01), close_only=True)
    assert not buy_pattern(parent, inside, test._replace(low=7.99), close_only=True)


def test_m5_sell_close_inside_accepts_open_above_inside_high() -> None:
    stamp = datetime(2026, 12, 7, tzinfo=UTC)
    step = timedelta(minutes=5)
    bars = [
        Bar(stamp + index * step, *prices, 10)
        for index, prices in enumerate([
            (3704, 3706, 3700, 3702),
            (3702, 3704, 3701, 3703),
            (3705, 3706, 3701, 3702),
            (3702, 3703, 3699, 3699.8),
            (3699.8, 3701, 3692.9, 3694),
        ])
    ]
    assert not _entries(bars, Timeframe.M5, stamp, 0.05, 80, "SELL", 0.01)
    alternate = _entries(
        bars, Timeframe.M5, stamp, 0.05, 80, "SELL", 0.01, close_inside_variant=True,
    )
    assert alternate[4][0] == pytest.approx(3699.75)


def test_m5_m15_register_both_sell_versions_separately(tmp_path: Path) -> None:
    journals = read_three_candle_shadow(tmp_path / "uninitialized.db", "GOLD")
    plans = {
        (row["timeframe"], row["formation"]): [(p["tp"], p["sl"]) for p in row["plans"]]
        for row in journals if row["side"] == "SELL" and row["timeframe"] in {"M5", "M15"}
    }
    assert plans == {
        ("M5", "Strict wick sweep"): [(6, 10)],
        ("M5", "Close inside"): [(7, 15)],
        ("M15", "Strict wick sweep"): [(15, 15)],
        ("M15", "Close inside"): [(15, 15), (8, 15)],
    }


@pytest.mark.parametrize(("timeframe", "minutes", "level", "tp"), [
    (Timeframe.M3, 3, 3703.50, 6),
    (Timeframe.M5, 5, 3704.00, 5),
    (Timeframe.M15, 15, 3703.50, 5),
])
def test_buy_uses_tested_breakout_level_and_keeps_a_separate_journal(
    tmp_path: Path, timeframe: Timeframe, minutes: int, level: float, tp: int,
) -> None:
    settings = Settings(experimental_signal_db=tmp_path / "three.db", phase1_slippage_points=5)
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    step = timedelta(minutes=minutes)
    start = datetime(2026, 12, 7, tzinfo=UTC)
    prices = [(3704, 3705, 3699, 3704)] * 10 + [
        (3704, 3706, 3700, 3702),
        (3702, 3704, 3701, 3703),
        (3703, 3703.5, 3700, 3702),  # lower wick touches parent low
        (3702, 3704, 3701, 3703.75),  # M3 confirms, M5 waits
        (3703.75, 3705, 3703, 3704.2),  # M5 confirms
        (3704.2, 3712, 3703, 3709),
    ]
    frame = pd.DataFrame([
        (start + i * step, *values, 10) for i, values in enumerate(prices)
    ], columns=["time", "open", "high", "low", "close", "spread"])
    advance_three_candle_shadow(settings, frame, timeframe, spec, start + 10 * step, side="BUY")
    for _ in range(2):
        advance_three_candle_shadow(settings, frame, timeframe, spec, start + 16 * step, side="BUY")
    journals = {row["side"]: row for row in read_three_candle_shadow(
        settings.experimental_signal_db, settings.symbol,
    ) if row["timeframe"] == timeframe.value}
    assert journals["SELL"]["recent"] == []
    [trade] = journals["BUY"]["recent"]
    assert trade["level"] == level
    assert trade["entry"] == pytest.approx(3704.35 if timeframe == Timeframe.M5 else 3703.90)
    assert trade["pnl"] == tp
