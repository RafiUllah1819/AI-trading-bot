from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from goldbot.api.main import _annotate_experimental_execution_scope, _strategy_registry
from goldbot.config import Settings
from goldbot.domain import Decision
from goldbot.execution.ema_demo import promote_ema_crossover_candidates
from goldbot.experimental.ema_diagnostics import ema_follow_through
from goldbot.experimental.feed import _execution_gates, build_experimental_feed
from goldbot.features.indicators import add_features
from goldbot.phase2.backtest import StrategyExecutionBacktester
from goldbot.phase2.domain import MarketRegime
from goldbot.phase2.strategies import IndependentStrategy
from goldbot.phase5.router import ExperimentalM5Router
from goldbot.phase5.strategies import (
    EMACrossoverStrategy,
    default_strategies,
    experimental_m5_strategies,
)


def _row(**overrides: object) -> pd.Series:
    return pd.Series({
        "decision_time": pd.Timestamp("2026-11-10T08:00:00Z"),
        "market_regime": MarketRegime.TRENDING_UP.value,
        "ema_9_cross_up": True,
        "ema_9_cross_down": False,
        "primary_close": 100.0,
        "primary_atr_14": 2.0,
        "primary_adx_14": 18.0,
        "primary_atr_percentile_100": 0.97,
        "primary_swing_low_5": 98.0,
        "primary_swing_high_5": 102.0,
        "spread": 20.0,
        **overrides,
    })


@pytest.mark.parametrize(
    ("direction", "stop", "target"),
    [(Decision.BUY, 97.5, 103.75), (Decision.SELL, 102.5, 96.25)],
)
def test_ema_proposal_uses_existing_entry_and_exit_rules(
    direction: Decision, stop: float, target: float,
) -> None:
    candidate = EMACrossoverStrategy().evaluate(
        _row(ema_9_cross_up=direction == Decision.BUY, ema_9_cross_down=direction == Decision.SELL),
        MarketRegime.RANGING,
        (),
    )
    assert candidate.accepted
    assert candidate.direction == direction
    assert (candidate.entry, candidate.stop, candidate.target) == (100.0, stop, target)
    assert candidate.expected_holding_bars == 48


def test_reward_risk_at_exact_floor_survives_price_roundoff() -> None:
    from dataclasses import replace

    row = _row(primary_close=3650.32, primary_atr_14=0.048, primary_swing_low_5=3650.30)
    strategy = EMACrossoverStrategy()
    routed = ExperimentalM5Router((strategy,)).route(row, MarketRegime.TRENDING_UP, ())
    assert routed.selected is not None
    assert routed.selected.reward_risk == 1.5
    below_floor = replace(routed.selected, target=3650.40)
    assert below_floor.reward_risk is not None and below_floor.reward_risk < 1.5
    assert not _execution_gates(below_floor, row, Settings(_env_file=None), 0).accepted


@pytest.mark.parametrize(
    "overrides",
    [
        {"ema_9_cross_up": False},
        {"primary_adx_14": 17.99},
        {"primary_atr_percentile_100": 0.9701},
        {"primary_atr_14": 0},
    ],
)
def test_ema_rejects_missing_cross_and_failed_production_filters(
    overrides: dict[str, object],
) -> None:
    assert not EMACrossoverStrategy().evaluate(
        _row(**overrides), MarketRegime.RANGING, (),
    ).accepted


@pytest.mark.parametrize("frequency", ["5min", "15min"])
def test_ema_features_emit_one_signal_per_closed_bar_cross(frequency: str) -> None:
    close = pd.Series([100.0] * 30 + [110.0] * 30 + [90.0] * 30)
    table = add_features(pd.DataFrame({
        "time": pd.date_range("2026-11-10T00:00:00Z", periods=len(close), freq=frequency),
        "open": close,
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "tick_volume": 100,
    }))
    assert table.index[table["ema_9_cross_up"]].tolist() == [30]
    assert table.index[table["ema_9_cross_down"]].tolist() == [60]


@pytest.mark.parametrize("enabled", [False, True])
def test_feed_requires_ema_flag_and_ema_stays_shadow_only(
    monkeypatch: pytest.MonkeyPatch, enabled: bool,
) -> None:
    now = datetime(2026, 11, 10, 8, 1, tzinfo=UTC)
    settings = Settings(
        _env_file=None,
        experimental_signal_feed_enabled=True,
        experimental_phase5_feed_enabled=True,
        phase2_ema_crossover_enabled=enabled,
    )
    monkeypatch.setattr("goldbot.experimental.feed.build_primary_table", lambda *a, **kw: None)
    monkeypatch.setattr(
        "goldbot.experimental.feed.attach_intraday_state",
        lambda _table: pd.DataFrame([_row()]),
    )
    # Keep this an integration test of the feed flag and serialization. Other strategies
    # need a wider synthetic feature table and are covered by their own tests.
    monkeypatch.setattr("goldbot.experimental.feed.experimental_m5_strategies", _only_ema)
    strategy_id = EMACrossoverStrategy.strategy_id
    registry = next(row for row in _strategy_registry(settings, {}) if row["id"] == strategy_id)
    assert registry["status"] == ("MONITORING" if enabled else "DISABLED")
    assert not registry["can_execute"]
    candidates = build_experimental_feed({}, settings, now=now)
    assert [c.strategy_name for c in candidates] == ([strategy_id] if enabled else [])
    if enabled:
        candidate = candidates[0]
        assert candidate.qualification_status == "QUALIFIED"
        assert not candidate.execution_eligible
        annotated = _annotate_experimental_execution_scope(
            [candidate.to_dict()], settings=settings, now=now,
        )[0]
        assert annotated["execution_scope"] == "SHADOW_ONLY"


def _only_ema(
    reward_risk: float, *, include_ema_crossover: bool = False,
) -> tuple[IndependentStrategy, ...]:
    return tuple(
        strategy for strategy in experimental_m5_strategies(
            reward_risk, include_ema_crossover=include_ema_crossover,
        )
        if isinstance(strategy, EMACrossoverStrategy)
    )


def test_factories_exclude_ema_by_default() -> None:
    assert not Settings(_env_file=None).phase2_ema_crossover_enabled
    for strategies in (experimental_m5_strategies(), default_strategies()):
        assert not any(isinstance(strategy, EMACrossoverStrategy) for strategy in strategies)


def test_raw_ema_shadow_ignores_momentum_filters_but_keeps_spread_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 11, 10, 8, 1, tzinfo=UTC)
    settings = Settings(
        _env_file=None, experimental_signal_feed_enabled=True,
        experimental_phase5_feed_enabled=True, phase2_ema_crossover_enabled=True,
    )
    row = _row(primary_adx_14=8., primary_atr_percentile_100=0.99)
    monkeypatch.setattr("goldbot.experimental.feed.build_primary_table", lambda *a, **kw: None)
    monkeypatch.setattr(
        "goldbot.experimental.feed.attach_intraday_state", lambda _: pd.DataFrame([row]),
    )
    monkeypatch.setattr("goldbot.experimental.feed.experimental_m5_strategies", _only_ema)
    filtered, = build_experimental_feed({}, settings, now=now)
    shadow, = build_experimental_feed({}, settings, now=now, ema_shadow_cross_only=True)
    assert filtered.qualification_status == "REJECTED"
    assert shadow.qualification_status == "QUALIFIED" and shadow.direction == "BUY"
    assert shadow.event_id == filtered.event_id and not shadow.execution_eligible
    row["spread"] = settings.max_spread_points + 1
    blocked, = build_experimental_feed({}, settings, now=now, ema_shadow_cross_only=True)
    assert blocked.direction == "BUY" and blocked.qualification_status == "REJECTED"
    assert "spread gate failed" in blocked.rejection_reasons


@pytest.mark.parametrize(("direction", "prices"), [("BUY", [102, 98]), ("SELL", [98, 102])])
def test_ema_follow_through_catches_close_beyond_both_averages(
    direction: str, prices: list[int],
) -> None:
    timestamps = pd.date_range("2026-12-04T08:40:00Z", periods=3, freq="5min")
    frame = pd.DataFrame({"close": [100, *prices], "ema9": 100., "ema21": 100.5}, index=timestamps)
    assert ema_follow_through(frame.iloc[:2], timestamps[0], direction) == {"status": "WATCHING"}
    result = ema_follow_through(frame, timestamps[0], direction)
    assert result["status"] == "FAILED"
    assert result["candle_close"] == timestamps[2].isoformat()
    gap = ema_follow_through(frame.drop(timestamps[1]), timestamps[0], direction)
    assert gap == {"status": "GAP"}


def test_only_new_qualified_m5_crossover_rows_are_promoted_to_demo() -> None:
    now = datetime.now(UTC)
    settings = Settings(
        _env_file=None,
        demo_auto_execution_enabled=True,
        phase2_ema_crossover_enabled=True,
        ema_crossover_demo_enabled=True,
    )
    fresh = {
        "strategy_name": EMACrossoverStrategy.strategy_id,
        "pipeline": "PHASE5_M5",
        "source_timeframe": "M5",
        "qualification_status": "QUALIFIED",
        "direction": "SELL",
        "detection_timestamp": now.isoformat(),
        "expiry": (now + timedelta(minutes=5)).isoformat(),
        "execution_eligible": False,
        "research_only": True,
    }
    stale = (now - timedelta(seconds=settings.demo_max_signal_age_seconds + 1)).isoformat()
    copies = promote_ema_crossover_candidates(
        [
            fresh,
            {**fresh, "historical_signal": True},
            {**fresh, "detection_timestamp": stale},
            {**fresh, "expiry": now.isoformat()},
            {**fresh, "source_timeframe": "M15"},
            {**fresh, "pipeline": "PHASE2_M15"},
            {**fresh, "strategy_name": "m5_ema20_three_step"},
        ],
        now=now,
        settings=settings,
    )
    assert len(copies) == 1
    assert copies[0]["pipeline"] == "EMA_CROSSOVER_DEMO"
    assert copies[0]["execution_eligible"] and not copies[0]["research_only"]
    assert not fresh["execution_eligible"] and fresh["research_only"]
    for update in (
        {"ema_crossover_demo_enabled": False},
        {"demo_unprotected_test_mode": True},
        {"phase2_ema_crossover_enabled": False},
    ):
        assert not promote_ema_crossover_candidates(
            [fresh], now=now, settings=settings.model_copy(update=update),
        )
    audit = [{
        "event_type": "rsi_demo_execution_cycle",
        "logged_at": now.isoformat(),
        "payload": {"ema_crossover_demo_enabled": True},
    }]
    row = next(
        item for item in _strategy_registry(settings, {}, audit)
        if item["id"] == EMACrossoverStrategy.strategy_id
    )
    assert row["status"] == "ACTIVE_XM_DEMO"
    cross = {
        **fresh,
        "qualification_status": "REJECTED",
        "rejection_reasons": ["ADX 12.8 below 18.0 momentum floor"],
        "entry": 3600.0,
        "stop_loss": 3608.0,
        "take_profit": 3588.0,
    }
    assert not promote_ema_crossover_candidates([cross], now=now, settings=settings)
    cross_only = settings.model_copy(update={"ema_crossover_demo_cross_only": True})
    assert promote_ema_crossover_candidates([cross], now=now, settings=cross_only)
    assert not promote_ema_crossover_candidates(
        [{**cross, "stop_loss": 3599.0}], now=now, settings=cross_only,
    )


def test_backtest_reserves_tail_bars_for_exits() -> None:
    opens = pd.date_range("2026-11-10T08:00:00Z", periods=60, freq="5min")
    table = pd.DataFrame(
        [
            _row(
                time=stamp,
                decision_time=stamp + pd.Timedelta(minutes=5),
                m15_atr_14=2.0,
                open=100.0,
                high=104.0,
                low=100.0,
                close=100.0,
                ema_9_cross_up=index in (10, 11),
            )
            for index, stamp in enumerate(opens)
        ],
    )
    strategy = EMACrossoverStrategy()
    engine = StrategyExecutionBacktester(
        ExperimentalM5Router((strategy,)), point=0.01, tick_size=0.01,
    )
    # A decision on index 11 would need bar 60 to cover its full holding period.
    table.loc[10, "ema_9_cross_up"] = False
    assert engine.run(table).trades == 1
    cutoff = len(table) - (1 + strategy.holding_bars)
    assert engine.run(table, decision_limit=cutoff).trades == 0
    table.loc[10, "ema_9_cross_up"] = True
    eligible = engine.run(table, decision_limit=cutoff)
    assert eligible.trades == 1
    assert eligible.trades_detail[0].execution.reason == "TARGET"
