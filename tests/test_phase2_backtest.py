from datetime import UTC

import pandas as pd

from goldbot.phase2.backtest import StrategyExecutionBacktester
from goldbot.phase2.router import StrategyRouter
from goldbot.phase2.strategies import default_strategies


def _table() -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=4, freq="15min", tz=UTC)
    rows = []
    for index, time in enumerate(times):
        rows.append(
            {
                "time": time,
                "decision_time": time + pd.Timedelta(minutes=15),
                "market_regime": "TRENDING_UP",
                "structure_events": (),
                "h4_close": 120.0,
                "h4_ema_50": 110.0,
                "h4_ema_200": 100.0,
                "h1_adx_14": 25.0,
                "h1_plus_di_14": 30.0,
                "h1_minus_di_14": 15.0,
                "m15_atr_percentile_100": 0.5,
                "m15_atr_14": 2.0,
                "m15_close": 111.0,
                "m15_ema_20": 110.0,
                "m15_macd_hist": 1.0,
                "m15_rsi_14": 60.0,
                "m15_swing_low_5": 107.0,
                "m15_swing_high_5": 112.0,
                "open": 110.0 if index == 0 else 111.0,
                "high": 118.0 if index == 2 else 111.5,
                "low": 109.9,
                "close": 111.0,
                "spread": 20.0,
            }
        )
    return pd.DataFrame(rows)


def test_combined_router_counts_competing_candidates_once() -> None:
    report = StrategyExecutionBacktester(
        StrategyRouter(default_strategies(), max_spread_points=80),
        point=0.01,
        tick_size=0.01,
        slippage_points=0,
    ).run(_table())
    assert report.trades == 1
    assert len(report.trades_detail) == 1
    assert report.trades_detail[0].strategy_id == "trend_pullback"


def test_phase2_flags_are_disabled_by_default() -> None:
    from goldbot.config import Settings

    settings = Settings(_env_file=None)
    assert not settings.phase2_enabled
    assert not settings.phase2_structure_enabled
    assert not settings.phase2_regime_enabled
    assert not settings.phase2_router_enabled
    assert not settings.phase2_shadow_enabled
    assert not settings.phase2_evaluation_enabled
