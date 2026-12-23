from datetime import UTC, datetime

import numpy as np

from goldbot.scalper.micro import PressureSignal
from goldbot.scalper.micro_shadow import (
    confirmed_buy_momentum_v2,
    confirmed_micro_reversal,
    confirmed_momentum_v3,
    confirmed_momentum_v4,
    confirmed_momentum_v5,
    fast_tick_momentum,
    m1_m5_liquidity_sweep,
    m1_trend_pullback,
    m5_ema20_three_step,
    m5_ema_vwap_m1_pullback,
    reversed_tick_momentum,
    sell_ema20_extension_filter_v1,
)

NOW = datetime(2026, 11, 17, 10, 1, 1, tzinfo=UTC)


def _rates(minutes: int, count: int, *, start: float = 4000.0) -> np.ndarray:
    dtype = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8")]
    rows = np.zeros(count, dtype=dtype)
    first = int(NOW.timestamp()) - count * minutes * 60 - 60
    for i in range(count):
        close = start + i * 0.1
        rows[i] = (first + i * minutes * 60, close - 0.03, close + 0.1, close - 0.1, close)
    return rows


def test_fast_tick_strategy_is_shadow_only() -> None:
    result = fast_tick_momentum(
        PressureSignal("BUY", 0.6, 0.2, 12, 10),
        now=NOW,
        bid=4000.0,
        ask=4000.5,
        detector_reason="BUY_PRESSURE_QUALIFIED",
        stop_distance=6,
        target_distance=2.5,
    )
    assert result["status"] == "QUALIFIED"
    assert result["direction"] == "BUY"
    assert result["context"]["execution_eligible"] is False


def test_reversed_tick_strategy_inverts_direction_with_same_exit_distances() -> None:
    result = reversed_tick_momentum(
        PressureSignal("BUY", 0.62, 0.2, 12, 10),
        now=NOW,
        bid=4000.0,
        ask=4000.5,
        detector_reason="BUY_PRESSURE_QUALIFIED",
        stop_distance=6.0,
        target_distance=2.0,
    )
    assert result["status"] == "QUALIFIED"
    assert result["direction"] == "SELL"
    assert result["entry"] == 4000.0
    assert result["stop"] == 4006.0
    assert result["target"] == 3998.0
    assert result["context"]["source_signal_direction"] == "BUY"
    assert result["context"]["execution_eligible"] is False


def test_sell_ema20_extension_filter_is_one_sided_and_shadow_only() -> None:
    signal = PressureSignal("SELL", -0.75, -0.4, 14, 8.0)
    context = {
        "direction": "SELL",
        "available_at": "2026-11-17T10:01:00+00:00",
        "ema20": 4000.0,
        "atr14": 1.0,
        "close_5": 4000.4,
        "confirmed_support": 3998.8,
    }
    rejected = sell_ema20_extension_filter_v1(
        signal,
        context=context,
        now=NOW,
        bid=3999.0,
        ask=3999.5,
        detector_reason="SELL_PRESSURE_QUALIFIED",
        stop_distance=6.0,
        target_distance=4.0,
        maximum_extension_atr=0.75,
    )
    assert rejected["status"] == "REJECTED"
    assert rejected["reason"] == "SELL_ENTRY_EXCESSIVELY_BELOW_M1_EMA20"
    assert rejected["context"]["sell_extension_atr"] == 1.0
    assert rejected["context"]["execution_eligible"] is False

    qualified = sell_ema20_extension_filter_v1(
        signal,
        context=context,
        now=NOW,
        bid=3999.5,
        ask=4000.0,
        detector_reason="SELL_PRESSURE_QUALIFIED",
        stop_distance=6.0,
        target_distance=4.0,
        maximum_extension_atr=0.75,
    )
    assert qualified["status"] == "QUALIFIED"
    assert qualified["direction"] == "SELL"
    assert qualified["stop"] == 4005.5
    assert qualified["target"] == 3995.5

    buy = sell_ema20_extension_filter_v1(
        PressureSignal("BUY", 0.75, 0.4, 14, 8.0),
        context=context,
        now=NOW,
        bid=3999.5,
        ask=4000.0,
        detector_reason="BUY_PRESSURE_QUALIFIED",
        stop_distance=6.0,
        target_distance=4.0,
        maximum_extension_atr=0.75,
    )
    assert buy["status"] == "REJECTED"
    assert buy["direction"] is None
    assert buy["reason"] == "NOT_SELL_RESEARCH_SAMPLE"


def test_confirmed_reversal_requires_sweep_then_later_closed_m1_mss() -> None:
    m5 = _rates(5, 8, start=99.0)
    m1 = _rates(1, 12, start=99.0)
    # Keep the M5 reference high below the later M1 sweep high.
    m5["high"] = 100.0
    m5["low"] = 97.0
    # Source BUY pressure is inverted only after a high sweep/reclaim and a
    # later bearish close below the sweep candle's low.
    m1[-3]["open"], m1[-3]["high"], m1[-3]["low"], m1[-3]["close"] = (
        99.5,
        101.0,
        99.0,
        99.4,
    )
    m1[-2]["open"], m1[-2]["high"], m1[-2]["low"], m1[-2]["close"] = (
        99.3,
        99.4,
        98.5,
        98.8,
    )
    result = confirmed_micro_reversal(
        m1,
        m5,
        PressureSignal("BUY", 0.7, 0.4, 14, 8.0),
        now=NOW,
        bid=98.7,
        ask=99.2,
        timestamp_offset_seconds=0,
        stop_buffer=0.1,
        target_distance=2.0,
    )
    assert result["status"] == "QUALIFIED"
    assert result["direction"] == "SELL"
    assert result["stop"] == 101.1
    assert result["target"] == 96.7
    assert result["context"]["execution_eligible"] is False
    assert result["context"]["confirmation_rule"] == "SWEEP_RECLAIM_THEN_M1_MSS"


def test_confirmed_reversal_rejects_sweep_without_later_structure_break() -> None:
    m5 = _rates(5, 8, start=99.0)
    m1 = _rates(1, 12, start=99.0)
    m5["high"] = 100.0
    m5["low"] = 97.0
    m1[-3]["open"], m1[-3]["high"], m1[-3]["low"], m1[-3]["close"] = (
        99.5,
        101.0,
        99.0,
        99.4,
    )
    result = confirmed_micro_reversal(
        m1,
        m5,
        PressureSignal("BUY", 0.7, 0.4, 14, 8.0),
        now=NOW,
        bid=99.2,
        ask=99.7,
        timestamp_offset_seconds=0,
        stop_buffer=0.1,
        target_distance=2.0,
    )
    assert result["status"] == "REJECTED"
    assert result["reason"] == "NO_CAUSAL_SWEEP_RECLAIM_AND_M1_MSS"


def test_m1_pullback_never_uses_open_bar() -> None:
    rates = _rates(1, 60)
    # An extreme future/open bar must be ignored because its close is after NOW.
    rates[-1]["time"] = int(NOW.timestamp())
    rates[-1]["low"] = 1
    result = m1_trend_pullback(
        rates,
        now=NOW,
        bid=4005.0,
        ask=4005.5,
        timestamp_offset_seconds=0,
        stop_floor=6,
        target_distance=2.5,
    )
    assert result["context"]["execution_eligible"] is False
    assert result["context"].get("source_bar") != NOW.isoformat()


def test_liquidity_sweep_requires_closed_m1_and_m5_data() -> None:
    result = m1_m5_liquidity_sweep(
        _rates(1, 2),
        _rates(5, 7),
        now=NOW,
        bid=4000,
        ask=4000.5,
        timestamp_offset_seconds=0,
        stop_buffer=0.1,
        target_distance=2.5,
    )
    assert result["status"] == "REJECTED"
    assert result["reason"] == "INSUFFICIENT_CLOSED_M1_M5_HISTORY"


def test_confirmed_buy_v2_requires_exact_context_and_bounded_extension() -> None:
    signal = PressureSignal("BUY", 0.7, 0.5, 14, 10)
    qualified = confirmed_buy_momentum_v2(
        signal,
        context_direction="BUY",
        now=NOW,
        bid=4000,
        ask=4000.5,
        stop_distance=6,
        target_distance=2,
    )
    assert qualified["status"] == "QUALIFIED"
    neutral = confirmed_buy_momentum_v2(
        signal,
        context_direction="NEUTRAL",
        now=NOW,
        bid=4000,
        ask=4000.5,
        stop_distance=6,
        target_distance=2,
    )
    assert neutral["reason"] == "EXACT_M1_BUY_REQUIRED"
    extended = confirmed_buy_momentum_v2(
        PressureSignal("BUY", 0.8, 1.2, 14, 10),
        context_direction="BUY",
        now=NOW,
        bid=4000,
        ask=4000.5,
        stop_distance=6,
        target_distance=2,
    )
    assert extended["reason"] == "MOMENTUM_EXTENSION_ABOVE_1_00"


def test_confirmed_buy_v2_preserves_exact_detector_rejection() -> None:
    result = confirmed_buy_momentum_v2(
        None,
        context_direction="BUY",
        now=NOW,
        bid=4000,
        ask=4000.5,
        stop_distance=6,
        target_distance=4,
        detector_reason="TICK_PRESSURE_BELOW_THRESHOLD",
    )
    assert result["reason"] == "TICK_PRESSURE_BELOW_THRESHOLD"


def test_confirmed_momentum_v5_is_symmetric_and_shadow_only() -> None:
    for direction, pressure, movement, slope, close, candle in (
        ("BUY", 0.7, 0.5, 0.1, 4001.0, "BUY"),
        ("SELL", -0.7, -0.5, -0.1, 3999.0, "SELL"),
    ):
        result = confirmed_momentum_v5(
            PressureSignal(direction, pressure, movement, 14, 8),
            context={
                "direction": "NEUTRAL",
                "candle_direction": candle,
                "ema20_slope": slope,
                "close": close,
                "ema20": 4000.0,
                "atr14": 1.0,
                "age_seconds": 10.0,
            },
            now=NOW,
            bid=4000.0,
            ask=4000.5,
            stop_distance=6,
            target_distance=4,
        )
        assert result["status"] == "QUALIFIED"
        assert result["direction"] == direction
        assert result["context"]["execution_eligible"] is False


def test_confirmed_momentum_v5_rejects_opposing_closed_candle() -> None:
    result = confirmed_momentum_v5(
        PressureSignal("BUY", 0.7, 0.5, 14, 8),
        context={
            "direction": "NEUTRAL",
            "candle_direction": "SELL",
            "ema20_slope": 0.1,
            "close": 4001.0,
            "ema20": 4000.0,
            "atr14": 1.0,
            "age_seconds": 10.0,
        },
        now=NOW,
        bid=4000.0,
        ask=4000.5,
        stop_distance=6,
        target_distance=4,
    )
    assert result["reason"] == "CLOSED_M1_CANDLE_OPPOSES_SIGNAL"


def test_confirmed_momentum_v3_is_symmetric_and_shadow_only() -> None:
    context = {
        "direction": "SELL",
        "close": 3999.0,
        "ema20": 3999.5,
        "ema50": 4000.0,
        "age_seconds": 10.0,
    }
    qualified = confirmed_momentum_v3(
        PressureSignal("SELL", -0.72, -0.5, 14, 8.0),
        context=context,
        now=NOW,
        bid=3999.0,
        ask=3999.5,
        stop_distance=6,
        target_distance=2,
    )
    assert qualified["status"] == "QUALIFIED"
    assert qualified["direction"] == "SELL"
    assert qualified["context"]["execution_eligible"] is False

    opposing = confirmed_momentum_v3(
        PressureSignal("BUY", 0.72, 0.5, 14, 8.0),
        context=context,
        now=NOW,
        bid=3999.0,
        ask=3999.5,
        stop_distance=6,
        target_distance=2,
    )
    assert opposing["reason"] == "EXACT_M1_DIRECTION_REQUIRED"


def test_confirmed_momentum_v3_rejects_late_or_weak_movement() -> None:
    context = {
        "direction": "BUY",
        "close": 4000.5,
        "ema20": 4000.0,
        "ema50": 3999.5,
        "age_seconds": 5.0,
    }
    late = confirmed_momentum_v3(
        PressureSignal("BUY", 0.75, 1.1, 15, 8.0),
        context=context,
        now=NOW,
        bid=4000.0,
        ask=4000.5,
        stop_distance=6,
        target_distance=2,
    )
    assert late["reason"] == "LATE_MOMENTUM_EXTENSION_ABOVE_0_90"

    weak = confirmed_momentum_v3(
        PressureSignal("BUY", 0.72, 0.2, 15, 8.0),
        context=context,
        now=NOW,
        bid=4000.0,
        ask=4000.5,
        stop_distance=6,
        target_distance=2,
    )
    assert weak["reason"] == "ABSOLUTE_MOVEMENT_BELOW_0_25"


def test_confirmed_momentum_v4_scores_path_quality_symmetrically() -> None:
    context = {
        "direction": "SELL",
        "candle_direction": "SELL",
        "close": 3999.4,
        "ema20": 4000.0,
        "ema50": 4000.5,
        "age_seconds": 5.0,
    }
    result = confirmed_momentum_v4(
        PressureSignal(
            "SELL",
            -0.78,
            -0.5,
            16,
            8.0,
            recent_pressure=-0.8,
            prior_pressure=-0.6,
            path_efficiency=0.7,
        ),
        context=context,
        now=NOW,
        bid=3999.4,
        ask=3999.9,
        stop_distance=6,
        target_distance=2,
    )
    assert result["status"] == "QUALIFIED"
    assert result["direction"] == "SELL"
    assert result["context"]["quality_score"] >= 70
    assert result["context"]["execution_eligible"] is False


def test_ema_vwap_pullback_uses_only_closed_m1_and_m5_bars() -> None:
    m1 = _rates(1, 25)
    m5 = _rates(5, 25)
    m1[-1]["low"] = m1[-1]["close"] - 1.0
    m5[-5]["high"] = 4005.0
    # These forming bars contain extreme opposite data and must be ignored.
    m1[-1]["time"] = int(NOW.timestamp())
    m1[-1]["close"] = 1.0
    m5[-1]["time"] = int(NOW.timestamp())
    m5[-1]["close"] = 1.0
    result = m5_ema_vwap_m1_pullback(
        m1,
        m5,
        now=NOW,
        bid=4002.0,
        ask=4002.5,
        timestamp_offset_seconds=0,
        stop_floor=6.0,
        target_distance=6.0,
    )
    assert result["context"]["execution_eligible"] is False
    assert result["context"].get("source_m1_bar") != NOW.isoformat()
    assert result["context"].get("source_m5_bar") != NOW.isoformat()


def test_ema20_three_step_qualifies_on_live_pullback_high_break() -> None:
    rates = _rates(5, 30, start=100.0)
    # Flatten recent history, then construct the tutorial's closed-candle sequence.
    for index in range(20, 30):
        rates[index]["open"] = 102.0
        rates[index]["high"] = 102.1
        rates[index]["low"] = 101.9
        rates[index]["close"] = 102.0
    rates[-3]["open"], rates[-3]["close"] = 101.0, 102.3
    rates[-3]["high"], rates[-3]["low"] = 102.4, 100.9
    rates[-2]["open"], rates[-2]["close"] = 102.35, 102.2
    rates[-2]["high"], rates[-2]["low"] = 102.4, 101.95
    # The final bar is forming and must be excluded; live bid supplies the break.
    rates[-1]["time"] = int(NOW.timestamp())
    result = m5_ema20_three_step(
        rates,
        now=NOW,
        bid=102.45,
        ask=102.5,
        timestamp_offset_seconds=0,
        stop_distance=7.0,
        target_distance=2.0,
    )
    assert result["status"] == "QUALIFIED"
    assert result["direction"] == "BUY"
    assert result["stop"] == 95.5
    assert result["target"] == 104.5
    assert result["context"]["execution_eligible"] is False


def test_pullback_vwap_keeps_early_session_and_rejects_stale_data() -> None:
    import pandas as pd

    m1 = _rates(1, 99)
    m1["time"] += 60
    m5 = pd.DataFrame(_rates(5, 100))
    m5["tick_volume"] = 1
    m5.loc[0, "tick_volume"] = 1000
    expected = (m5[["high", "low", "close"]].mean(axis=1) * m5.tick_volume).sum() / 1099
    args = dict(now=NOW, bid=4002., ask=4002.5, timestamp_offset_seconds=0,
                stop_floor=6., target_distance=6.)
    result = m5_ema_vwap_m1_pullback(m1, m5, **args)
    assert result["context"]["m5_vwap"] == round(expected, 5)
    assert m5_ema_vwap_m1_pullback(m1, m5.iloc[:-1], **args)["reason"] == "STALE_M5_CANDLE"
    m5["tick_volume"] = 0
    assert m5_ema_vwap_m1_pullback(m1, m5, **args)["reason"] == "MISSING_SESSION_VOLUME"
    assert m1_trend_pullback(m1[:-1], **args)["reason"] == "STALE_M1_CANDLE"
