from datetime import UTC

import numpy as np
import pandas as pd
import pandas.testing as pdt

from goldbot.config import Settings
from goldbot.domain import Decision, Timeframe
from goldbot.research.timeframe_study import build_primary_table
from goldbot.scalper.m1_confirmation import evaluate_m1_confirmation


def _bars(start: str, frequency: str, periods: int) -> pd.DataFrame:
    times = pd.date_range(start, periods=periods, freq=frequency, tz=UTC)
    sequence = np.arange(periods, dtype=float)
    close = 2_000.0 + sequence * 0.002 + np.sin(sequence * 0.01)
    return pd.DataFrame(
        {
            "time": times,
            "open": close - 0.05,
            "high": close + 0.20,
            "low": close - 0.20,
            "close": close,
            "tick_volume": np.arange(periods) % 50 + 100,
            "spread": 20,
        }
    )


def _source(extra_m1: int = 0) -> dict[Timeframe, pd.DataFrame]:
    return {
        Timeframe.M1: _bars("2025-02-01", "1min", 12_000 + extra_m1),
        Timeframe.M5: _bars("2025-02-01", "5min", 2_500),
        Timeframe.H1: _bars("2025-01-01", "1h", 1_000),
        Timeframe.H4: _bars("2025-01-01", "4h", 250),
    }


def _as_of(source: dict[Timeframe, pd.DataFrame]) -> pd.Timestamp:
    return max(pd.Timestamp(frame["time"].iloc[-1]) for frame in source.values()) + pd.Timedelta(
        hours=5
    )


def test_m1_scalper_flags_are_disabled_by_default() -> None:
    settings = Settings(_env_file=None)
    assert not settings.scalper_research_enabled
    assert not settings.scalper_m1_confirmation_enabled
    assert not settings.scalper_ema_vwap_m1_research_enabled
    assert not settings.scalper_dashboard_enabled
    assert not settings.scalper_execution_enabled


def test_m1_primary_table_uses_explicit_fields_and_closed_context() -> None:
    source = _source()
    table = build_primary_table(source, "M1", as_of=_as_of(source))
    assert (table["primary_timeframe"] == "M1").all()
    pdt.assert_series_equal(table["primary_close"], table["m1_close"], check_names=False)
    pdt.assert_series_equal(table["primary_close"], table["m15_close"], check_names=False)
    assert (table["decision_time"] >= table["time"] + pd.Timedelta(minutes=1)).all()
    assert table["context_m5_close"].notna().all()
    assert table["context_m15_close"].notna().all()


def test_appending_future_m1_does_not_change_prior_features_or_context() -> None:
    original = _source()
    extended = _source(extra_m1=60)
    cutoff = pd.Timestamp(original[Timeframe.M1]["time"].iloc[-1]) + pd.Timedelta(minutes=1)
    before = build_primary_table(original, "M1", as_of=_as_of(original))
    after = build_primary_table(extended, "M1", as_of=_as_of(extended))
    columns = [
        "decision_time",
        "primary_ema_20",
        "primary_ema_9",
        "primary_ema_21",
        "primary_rsi_14",
        "context_m5_close",
        "context_m5_ema_9",
        "context_m5_ema_21",
        "context_m15_close",
        "h1_close",
        "h4_close",
    ]
    before = before.loc[before["decision_time"] <= cutoff, columns].reset_index(drop=True)
    after = after.loc[after["decision_time"] <= cutoff, columns].reset_index(drop=True)
    pdt.assert_frame_equal(before, after)


def test_m1_confirmation_is_timing_evidence_not_a_standalone_signal() -> None:
    row = pd.Series(
        {
            "primary_timeframe": "M1",
            "decision_time": pd.Timestamp("2026-11-13T08:01:00Z"),
            "primary_open": 4_000.0,
            "primary_close": 4_001.0,
            "primary_ema_20": 4_000.5,
            "primary_macd_hist": 0.2,
            "primary_rsi_14": 58.0,
        }
    )
    result = evaluate_m1_confirmation(row, Decision.BUY)
    assert result.status == "CONFIRMED"
    assert result.evidence_score == result.required_score == 4
    assert not hasattr(result, "entry")
