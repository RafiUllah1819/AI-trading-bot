from __future__ import annotations

import pandas as pd
import pytest

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime
from goldbot.scalper.m1_strategy import M1MicroMomentumStrategy


def _row() -> pd.Series:
    return pd.Series(
        {
            "primary_timeframe": "M1",
            "decision_time": pd.Timestamp("2026-11-16T13:01:00Z"),
            "primary_open": 4000.0,
            "primary_high": 4001.2,
            "primary_low": 3999.8,
            "primary_close": 4001.0,
            "primary_ema_20": 4000.5,
            "primary_ema_50": 3999.5,
            "primary_ema_20_slope": 0.2,
            "primary_macd_hist": 0.15,
            "primary_rsi_14": 58.0,
            "primary_atr_14": 2.0,
            "primary_tick_volume_ratio": 1.1,
            "primary_atr_percentile_100": 0.55,
            "primary_swing_low_5": 3998.0,
            "primary_swing_high_5": 4002.0,
            "context_m5_close": 4002.0,
            "context_m5_ema_20": 4000.0,
            "context_m5_ema_50": 3998.0,
            "context_m5_macd_hist": 0.3,
            "context_m5_adx_14": 22.0,
        }
    )


def test_m1_micro_momentum_proposes_narrow_protected_buy() -> None:
    result = M1MicroMomentumStrategy().evaluate(_row(), MarketRegime.TRENDING_UP, ())
    assert result.accepted
    assert result.direction == Decision.BUY
    assert result.expected_holding_bars == 3
    assert result.stop == 3999.9
    assert result.reward_risk == pytest.approx(1.5)


def test_m1_micro_momentum_rejects_missing_m5_context() -> None:
    row = _row()
    row["context_m5_adx_14"] = 10.0
    result = M1MicroMomentumStrategy().evaluate(row, MarketRegime.UNCERTAIN, ())
    assert not result.accepted
    assert result.direction is None
    assert "closed M5 trend context is incomplete" in result.rejection_reasons


def test_m1_micro_momentum_requires_m1_primary_row() -> None:
    row = _row()
    row["primary_timeframe"] = "M5"
    try:
        M1MicroMomentumStrategy().evaluate(row, MarketRegime.TRENDING_UP, ())
    except ValueError as error:
        assert "M1" in str(error)
    else:
        raise AssertionError("non-M1 primary rows must be rejected")
