import pandas as pd

from goldbot.labels.triple_barrier import (
    execution_aligned_triple_barrier_labels,
    triple_barrier_labels,
)


def test_ambiguous_same_bar_is_no_trade() -> None:
    frame = pd.DataFrame(
        {
            "close": [100.0, 100.0],
            "high": [101.0, 103.0],
            "low": [99.0, 97.0],
            "spread": [0, 0],
            "m15_atr_14": [1.0, 1.0],
        }
    )
    labels = triple_barrier_labels(frame, point=0.01, horizon=1)
    assert labels.iloc[0] == "NO_TRADE"


def test_upper_barrier_first_is_buy() -> None:
    frame = pd.DataFrame(
        {
            "close": [100.0, 102.0, 101.0],
            "high": [100.5, 102.0, 101.5],
            "low": [99.5, 100.0, 100.0],
            "spread": [0, 0, 0],
            "m15_atr_14": [1.0, 1.0, 1.0],
        }
    )
    labels = triple_barrier_labels(frame, point=0.01, horizon=2)
    assert labels.iloc[0] == "BUY"


def test_execution_labels_use_next_bar_entry_and_slippage() -> None:
    frame = pd.DataFrame(
        {
            "time": pd.date_range("2025-01-01", periods=3, freq="15min", tz="UTC"),
            "open": [100.0, 100.0, 100.0],
            "high": [100.2, 101.55, 101.0],
            "low": [99.8, 99.5, 99.5],
            "close": [100.0, 101.0, 100.0],
            "spread": [0, 0, 0],
            "m15_atr_14": [1.0, 1.0, 1.0],
        }
    )
    no_slippage = execution_aligned_triple_barrier_labels(
        frame, point=0.01, horizon=1, slippage_points=0
    )
    with_slippage = execution_aligned_triple_barrier_labels(
        frame, point=0.01, horizon=1, slippage_points=10
    )
    assert no_slippage.loc[0, "label"] == "BUY"
    assert with_slippage.loc[0, "label"] == "NO_TRADE"
    assert no_slippage.loc[0, "event_end_time"] == frame.loc[1, "time"]
