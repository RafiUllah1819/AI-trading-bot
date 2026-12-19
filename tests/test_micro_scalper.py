from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np

from goldbot.scalper.m1_prediction import PredictionTickWindow, next_m1_estimate
from goldbot.scalper.micro import (
    PressureSignal,
    QuoteTick,
    TickPressureDetector,
    build_demo_candidate,
    closed_m1_context,
    entry_quality_rejection,
    is_extreme_range_entry,
    price_distance_for_cash,
    update_momentum_reversal,
)


def test_tick_pressure_detects_buy_without_future_ticks():
    detector = TickPressureDetector(
        window_seconds=15,
        minimum_ticks=6,
        pressure_threshold=0.6,
        minimum_move=0.18,
    )
    result = None
    for index, bid in enumerate((4000.00, 4000.04, 4000.08, 4000.07, 4000.15, 4000.23)):
        result = detector.add(QuoteTick(1_000 + index * 1_000, bid, bid + 0.50))
    assert result is not None
    assert result.direction == "BUY"
    assert result.pressure >= 0.6
    assert result.range_location is not None
    assert result.range_location > 0.95


def test_live_tick_detector_recovers_samples_between_polls():
    detector = TickPressureDetector(
        window_seconds=10,
        minimum_ticks=10,
        pressure_threshold=0.58,
        minimum_move=0.14,
    )
    history = [
        {"time_msc": 1_000 + index * 250, "bid": 4000 + index * 0.02,
         "ask": 4000.5 + index * 0.02}
        for index in range(11)
    ]
    # The response can include the current timestamp and a newer one.
    mt5 = SimpleNamespace(COPY_TICKS_ALL=0, copy_ticks_range=lambda *args: history)
    latest = QuoteTick(3_250, 4000.18, 4000.68)
    signal = detector.add_mt5_quote(mt5, "GOLD", latest)
    assert signal is not None
    assert signal.direction == "BUY"
    assert signal.ticks == 10
    assert signal.window_high == latest.mid
    assert detector.add_mt5_quote(mt5, "GOLD", latest) is None
    assert detector.last_reason == "DUPLICATE_OR_OUT_OF_ORDER_TICK"


def test_native_history_never_emits_a_signal_from_an_earlier_tick():
    detector = TickPressureDetector(
        window_seconds=10, minimum_ticks=5, pressure_threshold=0.6, minimum_move=0.1,
    )
    history = [
        {"time_msc": 1_000 + index * 100, "bid": 4000 + index * 0.03,
         "ask": 4000.5 + index * 0.03}
        for index in range(6)
    ]
    latest = QuoteTick(1_600, 4000.0, 4000.5)
    mt5 = SimpleNamespace(COPY_TICKS_ALL=0, copy_ticks_range=lambda *args: None)
    assert detector.add_mt5_quote(mt5, "GOLD", latest) is None
    assert detector.last_reason == "NATIVE_TICK_HISTORY_UNAVAILABLE"
    mt5.copy_ticks_range = lambda *args: history
    assert detector.add_mt5_quote(mt5, "GOLD", latest) is None


def test_entry_quality_filter_rejects_each_measured_failure_pattern():
    borderline = PressureSignal("BUY", 0.636, 0.28, 12, 15, range_location=0.65)
    assert (
        entry_quality_rejection(
            borderline,
            minimum_pressure=0.70,
            extreme_range_limit=0.95,
            reject_extreme=True,
            stop_cooldown_remaining=0,
        )
        == "ENTRY_QUALITY_PRESSURE_BELOW_MINIMUM"
    )
    stretched = PressureSignal("BUY", 0.778, 0.69, 11, 15, range_location=1.0)
    assert (
        entry_quality_rejection(
            stretched,
            minimum_pressure=0.70,
            extreme_range_limit=0.95,
            reject_extreme=True,
            stop_cooldown_remaining=0,
        )
        == "ENTRY_QUALITY_NEAR_SHORT_TERM_EXTREME"
    )
    eligible = PressureSignal("BUY", 0.75, 0.4, 12, 15, range_location=0.75)
    assert (
        entry_quality_rejection(
            eligible,
            minimum_pressure=0.70,
            extreme_range_limit=0.95,
            reject_extreme=True,
            stop_cooldown_remaining=30,
        )
        == "POST_STOP_COOLDOWN_ACTIVE"
    )
    assert (
        entry_quality_rejection(
            eligible,
            minimum_pressure=0.70,
            extreme_range_limit=0.95,
            reject_extreme=True,
            stop_cooldown_remaining=0,
        )
        is None
    )
    assert is_extreme_range_entry(stretched, 0.95) is True
    assert (
        entry_quality_rejection(
            stretched,
            minimum_pressure=0.70,
            extreme_range_limit=0.95,
            reject_extreme=False,
            stop_cooldown_remaining=0,
        )
        is None
    )


def test_duplicate_or_flat_ticks_do_not_create_signal():
    detector = TickPressureDetector(
        window_seconds=15,
        minimum_ticks=5,
        pressure_threshold=0.6,
        minimum_move=0.1,
    )
    for index in range(8):
        assert detector.add(QuoteTick(1_000 + index * 1_000, 4000.0, 4000.5)) is None
    assert detector.add(QuoteTick(8_000, 4001.0, 4001.5)) is None


def test_closed_m1_context_excludes_live_last_bar():
    dtype = [("time", "i8"), ("close", "f8")]
    rates = np.zeros(60, dtype=dtype)
    rates["close"] = np.linspace(3900, 3959, 60)
    rates["close"][-1] = 3800  # live candle must not reverse the closed-bar context
    assert closed_m1_context(rates)["direction"] == "BUY"


def test_flat_closed_m1_context_is_neutral():
    dtype = [("time", "i8"), ("close", "f8")]
    rates = np.zeros(60, dtype=dtype)
    rates["close"] = 3900
    assert closed_m1_context(rates)["direction"] == "NEUTRAL"


def test_cash_distance_and_candidate_keep_emergency_stop():
    distance = price_distance_for_cash(6, volume=0.01, tick_size=0.01, tick_value=1)
    assert distance == 6
    signal = PressureSignal("SELL", -0.8, -0.3, 20, 12)
    candidate = build_demo_candidate(
        signal,
        bid=4000,
        ask=4000.5,
        stop_distance=distance,
        now=datetime(2026, 11, 16, tzinfo=UTC),
    )
    assert candidate["stop_loss"] == 4006
    assert candidate["execution_eligible"] is True
    assert candidate["expiry"].endswith("+00:00")


def test_reversed_execution_candidate_preserves_source_and_flips_broker_side():
    signal = PressureSignal("BUY", 0.8, 0.5, 12, 10, range_location=0.9)
    candidate = build_demo_candidate(
        signal,
        bid=4000,
        ask=4000.5,
        stop_distance=6,
        now=datetime(2026, 11, 23, tzinfo=UTC),
        execution_direction="SELL",
        strategy_name="reversed_tick_pressure_micro_scalper",
    )
    assert candidate["source_signal_direction"] == "BUY"
    assert candidate["direction"] == "SELL"
    assert candidate["entry"] == 4000
    assert candidate["stop_loss"] == 4006
    assert candidate["strategy_name"] == "reversed_tick_pressure_micro_scalper"


def test_next_m1_prediction_is_symmetric_and_observation_only():
    buy_detector = TickPressureDetector(
        window_seconds=15, minimum_ticks=6, pressure_threshold=0.6, minimum_move=0.18
    )
    sell_detector = TickPressureDetector(
        window_seconds=15, minimum_ticks=6, pressure_threshold=0.6, minimum_move=0.18
    )
    buy_prediction = PredictionTickWindow(window_seconds=15, minimum_ticks=6)
    sell_prediction = PredictionTickWindow(window_seconds=15, minimum_ticks=6)
    for index, move in enumerate((0.00, 0.04, 0.08, 0.07, 0.15, 0.23)):
        buy_tick = QuoteTick(1_000 + index * 1_000, 4000 + move, 4000.5 + move)
        sell_tick = QuoteTick(1_000 + index * 1_000, 4000 - move, 4000.5 - move)
        buy_detector.add(buy_tick)
        sell_detector.add(sell_tick)
        buy_prediction.add(buy_tick)
        sell_prediction.add(sell_tick)
    now = datetime(2026, 11, 19, 10, 5, 30, tzinfo=UTC)
    buy = next_m1_estimate(
        observation=buy_prediction.observation,
        context={
            "direction": "BUY",
            "candle_direction": "BUY",
            "close": 4000.23,
            "ema20": 4000.0,
            "ema20_slope": 0.1,
        },
        now=now,
    )
    sell = next_m1_estimate(
        observation=sell_prediction.observation,
        context={
            "direction": "SELL",
            "candle_direction": "SELL",
            "close": 3999.77,
            "ema20": 4000.0,
            "ema20_slope": -0.1,
        },
        now=now,
    )
    assert buy["prediction"] == "BUY"
    assert sell["prediction"] == "SELL"
    assert buy["probabilities"]["BUY"] == sell["probabilities"]["SELL"]
    assert buy["execution_enabled"] is False
    assert buy["calibrated"] is False
    assert buy["target_available_at"] == "2026-11-19T10:06:00+00:00"


def test_next_m1_prediction_abstains_without_live_tick_observation():
    estimate = next_m1_estimate(
        observation=None,
        context={
            "direction": "NEUTRAL",
            "candle_direction": "NEUTRAL",
            "close": 4000.0,
            "ema20": 4000.0,
            "ema20_slope": 0.0,
        },
        now=datetime(2026, 11, 19, tzinfo=UTC),
    )
    assert estimate["prediction"] == "NEUTRAL"
    assert estimate["probabilities"]["NEUTRAL"] > 0.5


def test_momentum_reversal_requires_persistent_opposing_pressure():
    start = datetime(2026, 11, 19, 10, 0, tzinfo=UTC)
    observed_at, confirmed = update_momentum_reversal(
        position_direction="BUY",
        observed_direction="SELL",
        started_at=None,
        now=start,
        confirmation_seconds=2.0,
    )
    assert observed_at == start
    assert confirmed is False
    observed_at, confirmed = update_momentum_reversal(
        position_direction="BUY",
        observed_direction="SELL",
        started_at=observed_at,
        now=datetime(2026, 11, 19, 10, 0, 2, tzinfo=UTC),
        confirmation_seconds=2.0,
    )
    assert confirmed is True
    observed_at, confirmed = update_momentum_reversal(
        position_direction="BUY",
        observed_direction="BUY",
        started_at=observed_at,
        now=datetime(2026, 11, 19, 10, 0, 3, tzinfo=UTC),
        confirmation_seconds=2.0,
    )
    assert observed_at is None
    assert confirmed is False
