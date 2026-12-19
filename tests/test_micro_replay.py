import numpy as np
import pandas as pd

from goldbot.domain import SymbolSpec
from goldbot.scalper.micro_replay import MicroReplayConfig, run_micro_replay


def _spec() -> SymbolSpec:
    return SymbolSpec(
        name="GOLD",
        digits=2,
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        volume_min=0.01,
        volume_max=1.0,
        volume_step=0.01,
        stops_level=10,
        tick_value_profit=1.0,
        tick_value_loss=1.0,
    )


def _m1(direction: str) -> pd.DataFrame:
    time = pd.date_range("2026-11-16T09:00:00Z", periods=140, freq="1min")
    close = np.linspace(4000, 4014, len(time))
    if direction == "SELL":
        close = close[::-1]
    return pd.DataFrame(
        {
            "time": time,
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
        }
    )


def _ticks(direction: str) -> pd.DataFrame:
    start = pd.Timestamp("2026-11-16T11:20:00Z")
    if direction == "BUY":
        mids = [4000 + i * 0.05 for i in range(12)] + [4000.55 + i * 0.3 for i in range(12)]
    else:
        mids = [4000 - i * 0.05 for i in range(12)] + [3999.45 - i * 0.3 for i in range(12)]
    return pd.DataFrame(
        {
            "time": [start + pd.Timedelta(seconds=i) for i in range(len(mids))],
            "bid": [mid - 0.25 for mid in mids],
            "ask": [mid + 0.25 for mid in mids],
        }
    )


def _run(direction: str) -> dict[str, object]:
    return run_micro_replay(
        _ticks(direction),
        _m1(direction),
        spec=_spec(),
        config=MicroReplayConfig(name="test", target_usd=2.5, stop_usd=6),
        volume=0.01,
        window_seconds=15,
        minimum_ticks=6,
        pressure_threshold=0.6,
        minimum_move=0.18,
        cooldown_seconds=20,
    )


def test_buy_and_sell_replay_are_symmetric() -> None:
    buy = _run("BUY")
    sell = _run("SELL")
    assert buy["performance"]["trades"] == sell["performance"]["trades"] == 1
    assert buy["performance"]["wins"] == sell["performance"]["wins"] == 1
    assert buy["by_direction"]["BUY"]["trades"] == 1
    assert sell["by_direction"]["SELL"]["trades"] == 1


def test_opposing_m1_context_rejects_tick_pressure() -> None:
    result = run_micro_replay(
        _ticks("BUY"),
        _m1("SELL"),
        spec=_spec(),
        config=MicroReplayConfig(name="opposed"),
        volume=0.01,
        window_seconds=15,
        minimum_ticks=6,
        pressure_threshold=0.6,
        minimum_move=0.18,
        cooldown_seconds=20,
    )
    assert result["performance"]["trades"] == 0
    assert result["rejections"]["M1_CONTEXT_OPPOSES"] > 0


def test_replay_reports_detector_and_input_quality_counts() -> None:
    ticks = pd.concat([_ticks("BUY").iloc[[0]], _ticks("BUY")], ignore_index=True)
    result = run_micro_replay(
        ticks,
        _m1("BUY"),
        spec=_spec(),
        config=MicroReplayConfig(name="quality", slippage_points_per_fill=5),
        volume=0.01,
        window_seconds=15,
        minimum_ticks=6,
        pressure_threshold=0.6,
        minimum_move=0.18,
        cooldown_seconds=20,
    )
    assert result["candidate_counts"]["evaluated"] > 0
    assert sum(result["detector_states"].values()) == result["candidate_counts"]["evaluated"]
    assert result["input_quality"]["duplicate_timestamps"] == 1


def test_reverse_replay_inverts_qualified_direction_only_after_original_gates() -> None:
    result = run_micro_replay(
        _ticks("BUY"),
        _m1("BUY"),
        spec=_spec(),
        config=MicroReplayConfig(
            name="reverse-shadow",
            target_usd=2.0,
            stop_usd=6.0,
            reverse_direction=True,
        ),
        volume=0.01,
        window_seconds=15,
        minimum_ticks=6,
        pressure_threshold=0.6,
        minimum_move=0.18,
        cooldown_seconds=20,
    )
    assert result["performance"]["trades"] == 1
    trade = result["trades"][0]
    assert trade["source_signal_direction"] == "BUY"
    assert trade["direction"] == "SELL"


def test_sell_extension_filter_rejects_only_overextended_sell_entries() -> None:
    baseline = _run("SELL")
    filtered = run_micro_replay(
        _ticks("SELL"),
        _m1("SELL"),
        spec=_spec(),
        config=MicroReplayConfig(
            name="sell-extension-shadow",
            target_usd=2.5,
            stop_usd=6.0,
            sell_ema20_max_extension_atr=0.75,
        ),
        volume=0.01,
        window_seconds=15,
        minimum_ticks=6,
        pressure_threshold=0.6,
        minimum_move=0.18,
        cooldown_seconds=20,
    )
    assert baseline["by_direction"]["SELL"]["trades"] == 1
    assert filtered["by_direction"]["SELL"]["trades"] == 0
    assert filtered["rejections"]["SELL_ENTRY_EXCESSIVELY_BELOW_M1_EMA20"] > 0


def test_symmetric_v5_replay_can_qualify_buy_and_sell_independently() -> None:
    for direction in ("BUY", "SELL"):
        m1 = _m1(direction)
        step = np.arange(len(m1), dtype=float) * 0.02
        m1["close"] = 4000.0 + step if direction == "BUY" else 4000.0 - step
        m1["open"] = m1["close"] - 0.05 if direction == "BUY" else m1["close"] + 0.05
        m1["high"] = m1[["open", "close"]].max(axis=1) + 0.3
        m1["low"] = m1[["open", "close"]].min(axis=1) - 0.3
        result = run_micro_replay(
            _ticks(direction),
            m1,
            spec=_spec(),
            config=MicroReplayConfig(
                name=f"v5-{direction.lower()}",
                target_usd=4.0,
                stop_usd=6.0,
                candidate_strategy="SYMMETRIC_V5",
            ),
            volume=0.01,
            window_seconds=10,
            minimum_ticks=6,
            pressure_threshold=0.58,
            minimum_move=0.14,
            cooldown_seconds=20,
        )
        assert result["by_direction"][direction]["trades"] == 1
