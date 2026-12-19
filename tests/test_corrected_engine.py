from datetime import UTC

import pandas as pd

from goldbot.backtest.corrected_engine import CorrectedRuleBacktester
from goldbot.domain import Decision


def test_adverse_gap_stop_fills_worse_than_stop() -> None:
    times = pd.date_range("2025-01-01", periods=3, freq="15min", tz=UTC)
    table = pd.DataFrame(
        {
            "time": times,
            "decision_time": times + pd.Timedelta(minutes=15),
            "open": [100.0, 100.0, 95.0],
            "high": [101.0, 100.5, 96.0],
            "low": [99.0, 99.5, 94.0],
            "close": [100.0, 100.0, 95.0],
            "spread": [10, 10, 10],
            "m15_close": [100.0, 100.0, 95.0],
            "m15_atr_14": [1.0, 1.0, 1.0],
            "m15_swing_low_5": [99.0, 99.0, 94.0],
            "m15_swing_high_5": [101.0, 101.0, 96.0],
        }
    )
    engine = CorrectedRuleBacktester(
        point=0.01,
        tick_size=0.01,
        slippage_points=5,
        horizon=2,
        maximum_entry_gap_atr=10.0,
    )
    trade, _ = engine.simulate(table, 0, Decision.BUY)
    assert trade.reason == "ADVERSE_GAP_STOP"
    assert trade.exit_price < trade.stop
    assert trade.result_r < -1.0
