import copy

import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime
from goldbot.phase2.regime import DeterministicRegimeClassifier
from goldbot.phase2.router import StrategyRouter
from goldbot.phase2.strategies import default_strategies


def _row() -> pd.Series:
    return pd.Series(
        {
            "h4_close": 120.0,
            "h4_ema_50": 110.0,
            "h4_ema_200": 100.0,
            "h1_adx_14": 25.0,
            "h1_plus_di_14": 30.0,
            "h1_minus_di_14": 15.0,
            "h1_structure_direction": "BUY",
            "m15_atr_percentile_100": 0.5,
            "m15_atr_14": 2.0,
            "m15_close": 111.0,
            "m15_ema_20": 110.0,
            "m15_macd_hist": 1.0,
            "m15_rsi_14": 60.0,
            "m15_swing_low_5": 107.0,
            "m15_swing_high_5": 112.0,
            "open": 110.0,
            "high": 111.5,
            "low": 109.9,
            "spread": 20.0,
        }
    )


def test_regime_requires_persistence_before_switching() -> None:
    table = pd.DataFrame([_row() for _ in range(5)])
    regimes = DeterministicRegimeClassifier(3).classify_sequence(table)
    assert list(regimes.iloc[:2]) == ["UNCERTAIN", "UNCERTAIN"]
    assert list(regimes.iloc[2:]) == ["TRENDING_UP"] * 3


def test_strategies_do_not_mutate_shared_input() -> None:
    row = _row()
    original = copy.deepcopy(row)
    for strategy in default_strategies():
        strategy.evaluate(row, MarketRegime.TRENDING_UP, ())
    pd.testing.assert_series_equal(row, original)


def test_router_can_abstain_and_preserve_competing_candidates() -> None:
    router = StrategyRouter(default_strategies(), max_spread_points=80)
    abstained = router.route(_row(), MarketRegime.UNCERTAIN, ())
    assert abstained.decision == Decision.NO_TRADE
    assert abstained.selected is None
    assert len(abstained.candidates) == 4

    selected = router.route(_row(), MarketRegime.TRENDING_UP, ())
    assert selected.decision == Decision.BUY
    assert selected.selected is not None
    assert len([item for item in selected.candidates if item.accepted]) >= 1


def test_router_keeps_spread_gate() -> None:
    row = _row()
    row["spread"] = 100.0
    routed = StrategyRouter(default_strategies(), max_spread_points=80).route(
        row, MarketRegime.TRENDING_UP, ()
    )
    assert routed.decision == Decision.NO_TRADE
    assert "spread gate failed" in routed.rejection_reasons
