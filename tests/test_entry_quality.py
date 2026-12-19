import numpy as np
import pandas as pd

from goldbot.backtest.entry_quality import EntryQualityStudy


def test_entry_quality_report_uses_fixed_horizons_without_barrier_exits() -> None:
    study = EntryQualityStudy(point=0.01)
    events = [
        {
            "return_4": 0.5,
            "mfe_4": 0.8,
            "mae_4": 0.2,
        },
        {
            "return_4": -0.25,
            "mfe_4": 0.1,
            "mae_4": 0.6,
        },
    ]
    summary = study._summarize(events, 4)  # noqa: SLF001 - focused metric test
    assert summary.observations == 2
    assert summary.win_rate == 0.5
    assert summary.mean_return_atr == 0.125
    assert summary.profit_factor == 2.0
    assert summary.p95_adverse_excursion_atr > 0.5
    assert summary.maximum_adverse_excursion_atr == 0.6


def test_structure_context_accepts_support_pullback() -> None:
    row = pd.Series(
        {
            "close": 100.2,
            "m15_atr_14": 1.0,
            "m15_prior_support_20": 100.0,
            "h1_prior_support_20": 98.0,
            "h4_prior_support_20": 95.0,
            "m15_prior_resistance_20": 103.0,
            "h1_prior_resistance_20": 105.0,
            "h4_prior_resistance_20": 110.0,
        }
    )
    from goldbot.domain import Decision

    assert EntryQualityStudy._has_structure_context(row, Decision.BUY)  # noqa: SLF001


def test_volume_structure_requires_high_activity_level() -> None:
    row = pd.Series(
        {
            "close": 100.2,
            "m15_atr_14": 1.0,
            "m15_high_volume_support_40": 100.0,
            "h1_high_volume_support_40": np.nan,
            "h4_high_volume_support_40": np.nan,
            "m15_high_volume_resistance_40": 103.0,
            "h1_high_volume_resistance_40": np.nan,
            "h4_high_volume_resistance_40": np.nan,
        }
    )
    from goldbot.domain import Decision

    assert EntryQualityStudy._has_structure_context(  # noqa: SLF001
        row, Decision.BUY, volume_only=True
    )
