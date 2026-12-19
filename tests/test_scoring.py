import numpy as np
import pandas as pd
import pytest

from goldbot.analysis.scoring import direction_score, entry_score
from goldbot.backtest.engine import RuleBacktester
from goldbot.features.indicators import rsi


def test_timeframe_score_uses_its_own_close_not_m15_close() -> None:
    row = pd.Series(
        {
            "close": 50.0,
            "h4_close": 120.0,
            "h4_ema_20": 110.0,
            "h4_ema_50": 100.0,
            "h4_ema_200": 90.0,
            "h4_ema_20_slope": 1.0,
            "h4_macd_hist": 1.0,
        }
    )
    assert direction_score(row, "h4") == 1.0
    assert RuleBacktester._direction_score(row, "h4") == pytest.approx(0.7)


def test_invalid_rsi_fails_closed_instead_of_becoming_neutral() -> None:
    row = pd.Series(
        {
            "m15_close": 101.0,
            "m15_ema_20": 100.0,
            "m15_macd_hist": 1.0,
            "m15_ema_20_slope": 1.0,
            "m15_rsi_14": np.nan,
        }
    )
    with pytest.raises(ValueError, match="not finite"):
        entry_score(row, "m15")


def test_uninitialized_or_flat_rsi_is_not_filled_as_neutral() -> None:
    values = rsi(pd.Series([100.0] * 30))
    assert values.isna().all()
