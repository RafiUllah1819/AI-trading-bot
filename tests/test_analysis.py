from datetime import UTC

import numpy as np
import pandas as pd

from goldbot.analysis.multi_timeframe import MultiTimeframeAnalyzer
from goldbot.domain import Decision, Timeframe
from goldbot.features.indicators import add_features


def rising_bars(frequency: str, periods: int = 260) -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=periods, freq=frequency, tz=UTC)
    base = np.linspace(2_000.0, 2_300.0, periods)
    oscillation = np.sin(np.linspace(0, 12, periods)) * 2
    close = base + oscillation
    return pd.DataFrame(
        {
            "time": times,
            "open": close - 0.5,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "tick_volume": np.full(periods, 100),
            "spread": np.full(periods, 20),
        }
    )


def test_aligned_uptrend_produces_explainable_result() -> None:
    bars = {
        Timeframe.H4: rising_bars("4h"),
        Timeframe.H1: rising_bars("1h"),
        Timeframe.M15: rising_bars("15min"),
    }
    result = MultiTimeframeAnalyzer().analyze("XAUUSD", bars)
    assert result.regime == "BULLISH"
    assert result.decision in {Decision.BUY, Decision.WAIT}
    assert result.technical_score > 0
    assert "m15_atr" in result.feature_snapshot
    assert "price_action" in result.feature_snapshot


def test_missing_timeframe_is_rejected() -> None:
    bars = {
        Timeframe.H4: rising_bars("4h"),
        Timeframe.H1: rising_bars("1h"),
    }
    try:
        MultiTimeframeAnalyzer().analyze("XAUUSD", bars)
    except ValueError as exc:
        assert "M15" in str(exc)
    else:
        raise AssertionError("missing M15 data should be rejected")


def test_advanced_regime_features_are_closed_bar_series() -> None:
    features = add_features(rising_bars("15min"))
    assert "adx_14" in features
    assert "plus_di_14" in features
    assert "minus_di_14" in features
    assert "session_vwap" in features
    assert "atr_percentile_100" in features
    assert features["session_vwap"].notna().all()
    assert features["adx_14"].iloc[-1] >= 0


def test_adx_warmup_is_not_silently_reported_as_zero() -> None:
    features = add_features(rising_bars("15min", periods=20))
    assert features["adx_14"].isna().all()
    assert features["plus_di_14"].iloc[:13].isna().all()
