from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from goldbot.config import Settings
from goldbot.experimental.feed import ExperimentalSignalStore, FeedCandidate


def _candidate(event_id: str = "event-1") -> FeedCandidate:
    return FeedCandidate(
        event_id=event_id,
        pipeline="PHASE5_M5",
        source_timeframe="M5",
        strategy_name="m5_ema_pullback",
        strategy_version="1.0.0-experimental",
        direction="BUY",
        detection_timestamp="2026-11-10T08:00:00+00:00",
        entry=4000.0,
        stop_loss=3995.0,
        take_profit=4007.5,
        reward_risk=1.5,
        market_regime="TRENDING_UP",
        qualification_status="QUALIFIED",
        rejection_reasons=(),
        expiry="2026-11-10T12:00:00+00:00",
        invalidation=("close through EMA50",),
        structure_event_ids=(),
        signal_freshness_seconds=30,
        risk_warnings=("H1 direction disagrees with BUY",),
    )


def test_experimental_flags_are_disabled_by_default() -> None:
    settings = Settings(_env_file=None)
    assert not settings.experimental_signal_feed_enabled
    assert not settings.experimental_phase2_feed_enabled
    assert not settings.experimental_phase5_feed_enabled
    assert not settings.rsi_reversal_research_enabled
    assert not settings.rsi_sweep_mss_research_enabled
    assert not settings.rsi_sweep_mss_demo_enabled
    assert settings.rsi_reversal_backfill_hours == 24


def test_rsi_sweep_mss_shadow_accepts_only_confirmed_buy() -> None:
    from goldbot.domain import Decision, Timeframe
    from goldbot.experimental.feed import _rsi_sweep_mss_buy_candidate
    from goldbot.phase2.domain import (
        MarketRegime,
        StrategyCandidate,
        StructureEvent,
        StructureEventType,
    )

    candidate = StrategyCandidate(
        strategy_id="m5_rsi14_reversal_shadow",
        strategy_version="0.1.0-shadow",
        eligible=True,
        accepted=True,
        direction=Decision.BUY,
        entry=3500.0,
        stop=3495.0,
        target=3507.5,
        expected_holding_bars=24,
        eligibility_requirements=(),
        entry_conditions=(),
        invalidation_conditions=(),
        rejection_reasons=(),
        regime=MarketRegime.UNCERTAIN,
    )
    sweep = StructureEvent(
        event_id="sweep-1",
        event_type=StructureEventType.LIQUIDITY_SWEEP,
        direction=Decision.BUY,
        timeframe=Timeframe.M5,
        source_pivot_time="2026-11-27T09:00:00+00:00",
        source_pivot_price=3498.0,
        confirmation_time="2026-11-27T09:10:00+00:00",
        availability_time="2026-11-27T09:15:00+00:00",
        reference_price=3500.0,
        invalidation_criteria="close below swept low",
        invalidation_price=3497.0,
        expires_at="2026-11-27T09:55:00+00:00",
    )
    accepted = _rsi_sweep_mss_buy_candidate(candidate, (sweep,))
    rejected = _rsi_sweep_mss_buy_candidate(candidate, ())
    assert accepted is not None and accepted.accepted
    assert accepted.structure_event_ids == ("sweep-1",)
    assert rejected is not None and not rejected.accepted
    assert rejected.rejection_reasons == (
        "no active same-direction M5 liquidity sweep or CHOCH",
    )


def test_rsi_catchup_keeps_crosses_and_only_latest_non_signal() -> None:
    import pandas as pd

    from goldbot.experimental.feed import _recent_rsi_reversal_evaluations
    from goldbot.experimental.strategies import RsiReversalStrategy

    times = pd.date_range("2026-11-10T08:00:00Z", periods=6, freq="5min")
    table = pd.DataFrame(
        {
            "decision_time": times + pd.Timedelta(minutes=5),
            "market_regime": ["UNCERTAIN"] * 6,
            "primary_close": [100.0] * 6,
            "primary_rsi_14": [50.0, 29.0, 31.0, 75.0, 69.0, 55.0],
            "primary_atr_14": [1.0] * 6,
            "primary_swing_low_5": [98.0] * 6,
            "primary_swing_high_5": [102.0] * 6,
        }
    )
    results = _recent_rsi_reversal_evaluations(
        table,
        RsiReversalStrategy("M5"),
        maximum_pairs=20,
    )
    directions = [
        candidate.direction.value if candidate.direction else None
        for _, candidate in results
    ]
    assert directions == [
        "BUY",
        "SELL",
        None,
    ]
    assert [row["decision_time"] for row, _ in results] == [
        table.iloc[2]["decision_time"],
        table.iloc[4]["decision_time"],
        table.iloc[5]["decision_time"],
    ]


def test_signal_store_deduplicates_event_ids_and_counts_gates(tmp_path: Path) -> None:
    store = ExperimentalSignalStore(tmp_path / "signals.db")
    now = datetime(2026, 11, 10, 8, 1, tzinfo=UTC)
    store.record((_candidate(),), now)
    store.record((_candidate(),), now)
    store.record_phase1(
        "2026-11-10T08:00:00+00:00",
        "NO_TRADE",
        ("H4 and H1 direction are not sufficiently aligned",),
    )
    summary = store.summary(datetime(2026, 11, 10, tzinfo=UTC), limit=10)
    assert summary["detected"] == 1
    assert summary["accepted"] == 1
    assert summary["duplicate_suppressed"] == 1
    assert summary["phase1_observations"] == 1
    assert summary["phase1_rejection_counts_by_gate"] == {
        "H4 and H1 direction are not sufficiently aligned": 1
    }


def test_first_qualified_timestamp_is_persisted_across_refreshes(tmp_path: Path) -> None:
    from dataclasses import replace

    store = ExperimentalSignalStore(tmp_path / "signals.db")
    first = store.record((_candidate(),), datetime(2026, 11, 10, 8, 1, tzinfo=UTC))[0]
    refreshed = store.record(
        (
            replace(
                _candidate(),
                detection_timestamp="2026-11-10T08:05:00+00:00",
            ),
        ),
        datetime(2026, 11, 10, 8, 6, tzinfo=UTC),
    )[0]
    assert first.first_qualified_timestamp == "2026-11-10T08:00:00+00:00"
    assert refreshed.first_qualified_timestamp == "2026-11-10T08:00:00+00:00"


def test_candidate_payload_is_explicitly_research_only() -> None:
    payload = _candidate().to_dict()
    assert payload["research_only"] is True
    assert payload["orders_available"] is False
    assert payload["source_timeframe"] == "M5"
    assert payload["risk_warnings"] == ["H1 direction disagrees with BUY"]
    assert payload["execution_eligible"] is True


def test_rejected_observation_is_not_qualified(tmp_path: Path) -> None:
    from dataclasses import replace

    store = ExperimentalSignalStore(tmp_path / "signals.db")
    rejected = replace(
        _candidate("momentum-incomplete"),
        direction=None,
        entry=None,
        stop_loss=None,
        take_profit=None,
        reward_risk=None,
        qualification_status="REJECTED",
        rejection_reasons=("closed M15 momentum conditions are incomplete",),
    )
    store.record((rejected,), datetime(2026, 11, 10, 8, 1, tzinfo=UTC))
    result = store.summary(datetime(2026, 11, 10, tzinfo=UTC), limit=10)
    assert result["detected"] == 1
    assert result["accepted"] == 0
    assert result["rejected"] == 1
    assert result["recent"][0]["direction"] is None
    assert result["recent"][0]["orders_available"] is False


def test_dashboard_keeps_qualified_setups_when_newer_watchlist_rows_fill_the_limit(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    store = ExperimentalSignalStore(tmp_path / "signals.db")
    setup_start = datetime(2026, 11, 10, tzinfo=UTC)
    watchlist_start = datetime(2026, 11, 10, 9, tzinfo=UTC)
    now = datetime(2026, 11, 10, 11, tzinfo=UTC)
    expired_fib = replace(_candidate("fib"), pipeline="FIBONACCI_ENGULFING_SHADOW")
    store.record((_candidate("ema"), expired_fib), now)
    store.record(
        (
            replace(expired_fib, qualification_status="EXPIRED"),
            *(
                replace(
                    _candidate(f"watch-{index}"),
                    detection_timestamp=f"2026-11-10T10:{index:02d}:00+00:00",
                    qualification_status="REJECTED" if index % 2 == 0 else "DEVELOPING",
                )
                for index in range(8)
            ),
            replace(_candidate("old-watch"), qualification_status="REJECTED"),
            replace(_candidate("expired-without-qualification"), qualification_status="EXPIRED"),
        ),
        now,
    )

    results = store.dashboard_candidates(
        setups_since=setup_start, watchlist_since=watchlist_start, limit=2,
    )
    assert [item["event_id"] for item in results] == ["watch-7", "watch-6", "ema", "fib"]
    assert results[2]["qualification_status"] == "QUALIFIED"
    assert results[3]["qualification_status"] == "EXPIRED"
    assert results[3]["first_qualified_timestamp"] == expired_fib.detection_timestamp


def test_dashboard_ranks_same_setup_by_latest_closed_candle_not_original_id_time(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    store = ExperimentalSignalStore(tmp_path / "signals.db")
    first_seen = datetime(2026, 11, 10, 8, 1, tzinfo=UTC)
    refresh = datetime(2026, 11, 10, 11, 1, tzinfo=UTC)
    start = datetime(2026, 11, 10, 9, tzinfo=UTC)
    structure = replace(
        _candidate("structure"), qualification_status="REJECTED", structure_event_ids=("mss-1",),
    )
    store.record((structure,), first_seen)
    store.record(
        (
            replace(
                structure,
                qualification_status="QUALIFIED",
                detection_timestamp="2026-11-10T11:00:00+00:00",
            ),
            replace(_candidate("other"), detection_timestamp="2026-11-10T10:45:00+00:00"),
        ),
        refresh,
    )
    # A backfilled setup re-seen during this cycle still has its older decision time.
    store.record((_candidate("older-backfill"),), refresh)
    setup = store.dashboard_candidates(setups_since=start, watchlist_since=start, limit=1)
    assert len(setup) == 1
    assert setup[0]["event_id"] == "structure"
    assert setup[0]["first_qualified_timestamp"] == "2026-11-10T11:00:00+00:00"


def test_independent_candidate_does_not_require_h1_alignment() -> None:
    from goldbot.experimental.feed import _annotate_confirmation

    result = _annotate_confirmation((_candidate(),))
    assert result[0].qualification_status == "QUALIFIED"
    assert result[0].confirmation_status == "INDEPENDENT"
    assert result[0].risk_warnings == ("H1 direction disagrees with BUY",)


def test_m1_research_records_skipped_candles_with_three_minute_expiry(
    tmp_path: Path, monkeypatch,
) -> None:
    import pandas as pd

    from goldbot.domain import Decision, Timeframe
    from goldbot.experimental.feed import build_experimental_feed
    from goldbot.phase2.domain import MarketRegime, StrategyCandidate

    now = datetime(2026, 11, 10, 8, 5, 30, tzinfo=UTC)
    times = pd.date_range("2026-11-10T08:01:00Z", periods=5, freq="min")
    table = pd.DataFrame(
        {"decision_time": times, "market_regime": "RANGING", "spread": 20},
    )
    proposal = StrategyCandidate(
        strategy_id="m1_micro_momentum",
        strategy_version="0.1.0-research",
        eligible=True,
        accepted=True,
        direction=Decision.BUY,
        entry=100,
        stop=98,
        target=103,
        expected_holding_bars=3,
        eligibility_requirements=(),
        entry_conditions=(),
        invalidation_conditions=(),
        rejection_reasons=(),
        regime=MarketRegime.RANGING,
    )
    monkeypatch.setattr("goldbot.experimental.feed.build_primary_table", lambda *a, **kw: table)
    monkeypatch.setattr("goldbot.experimental.feed.attach_intraday_state", lambda data: data)
    monkeypatch.setattr(
        "goldbot.experimental.feed.M1MicroMomentumStrategy.evaluate", lambda *a: proposal,
    )
    settings = Settings(
        _env_file=None,
        experimental_signal_feed_enabled=True,
        scalper_m1_fast_research_enabled=True,
    )
    candidates = build_experimental_feed(
        {Timeframe.M1: table}, settings, now=now, last_m1_research_candle=times[0],
    )
    assert [item.detection_timestamp for item in candidates] == [
        stamp.isoformat() for stamp in times[1:]
    ]
    assert [item.historical_signal for item in candidates] == [True, True, True, False]
    assert all(not item.execution_eligible for item in candidates)
    assert {pd.Timestamp(item.expiry) - pd.Timestamp(item.detection_timestamp)
            for item in candidates} == {pd.Timedelta(minutes=3)}
    assert candidates[0].qualification_status == "EXPIRED"
    assert candidates[0].first_qualified_timestamp == times[1].isoformat()
    store = ExperimentalSignalStore(tmp_path / "signals.db")
    store.record(candidates, now)
    assert store.latest_m1_research_candle(times[0].to_pydatetime()) == times[-1]


def test_same_direction_qualified_strategies_are_grouped_without_removal() -> None:
    from dataclasses import replace

    from goldbot.experimental.feed import _annotate_confirmation

    first = _candidate("first")
    second = replace(first, event_id="second", strategy_name="m15_momentum_optional_h1")
    grouped = _annotate_confirmation((first, second))
    assert len(grouped) == 2
    assert all(item.confirmation_status == "CONFIRMED" for item in grouped)
    assert grouped[0].setup_group_id == grouped[1].setup_group_id
    assert grouped[0].related_strategy_names == ("m15_momentum_optional_h1",)


def test_opposite_direction_does_not_confirm() -> None:
    from dataclasses import replace

    from goldbot.experimental.feed import _annotate_confirmation

    first = _candidate("first")
    second = replace(first, event_id="second", direction="SELL", strategy_name="another_strategy")
    grouped = _annotate_confirmation((first, second))
    assert all(item.confirmation_status == "INDEPENDENT" for item in grouped)


def test_developing_candidate_cannot_confirm_qualified() -> None:
    from dataclasses import replace

    from goldbot.experimental.feed import _annotate_confirmation

    first = _candidate("first")
    second = replace(first, event_id="second", qualification_status="DEVELOPING", direction=None)
    grouped = _annotate_confirmation((first, second))
    assert grouped[0].confirmation_status == "INDEPENDENT"
    assert grouped[1].confirmation_status == "INDEPENDENT"


def test_same_strategy_does_not_self_confirm() -> None:
    from dataclasses import replace

    from goldbot.experimental.feed import _annotate_confirmation

    first = _candidate("first")
    second = replace(first, event_id="second", source_timeframe="M15")
    grouped = _annotate_confirmation((first, second))
    assert all(item.confirmation_status == "INDEPENDENT" for item in grouped)
    assert all(item.setup_group_id is None for item in grouped)


def test_expired_candidate_cannot_confirm() -> None:
    from dataclasses import replace

    from goldbot.experimental.feed import _annotate_confirmation

    first = _candidate("first")
    expired = replace(
        first, event_id="expired", strategy_name="another_strategy", qualification_status="EXPIRED"
    )
    grouped = _annotate_confirmation((first, expired))
    assert grouped[0].confirmation_status == "INDEPENDENT"


def test_recent_feed_retains_latest_fibonacci_record_per_timeframe(tmp_path: Path) -> None:
    from dataclasses import replace

    store = ExperimentalSignalStore(tmp_path / "signals.db")
    now = datetime(2026, 11, 10, 12, tzinfo=UTC)
    frequent = tuple(
        replace(
            _candidate(f"m1-{index}"),
            source_timeframe="M1",
            detection_timestamp=f"2026-11-10T11:{index:02d}:00+00:00",
        )
        for index in range(45)
    )
    fibonacci = tuple(
        replace(
            _candidate(f"fib-{timeframe}"),
            pipeline="FIBONACCI_ENGULFING_SHADOW",
            source_timeframe=timeframe,
            strategy_version="0.2.0-shadow-fixed-target-breakeven",
            detection_timestamp="2026-11-10T09:00:00+00:00",
            execution_eligible=False,
        )
        for timeframe in ("M15", "M30", "H1", "H4")
    )
    store.record(frequent + fibonacci, now)
    recent = store.summary(datetime(2026, 11, 10, tzinfo=UTC), limit=40)["recent"]
    represented = {
        item["source_timeframe"]
        for item in recent
        if item["pipeline"] == "FIBONACCI_ENGULFING_SHADOW"
    }
    assert represented == {"M15", "M30", "H1", "H4"}
    assert all(
        item["strategy_version"] == "0.2.0-shadow-fixed-target-breakeven"
        for item in recent
        if item["pipeline"] == "FIBONACCI_ENGULFING_SHADOW"
    )


def test_timezone_offsets_are_normalized_for_grouping() -> None:
    from dataclasses import replace

    from goldbot.experimental.feed import _annotate_confirmation

    first = _candidate("first")
    second = replace(
        first,
        event_id="second",
        strategy_name="other_strategy",
        detection_timestamp="2026-11-10T13:00:00+05:00",
    )
    grouped = _annotate_confirmation((first, second))
    assert all(item.confirmation_status == "CONFIRMED" for item in grouped)
    assert grouped[0].setup_group_id == grouped[1].setup_group_id
