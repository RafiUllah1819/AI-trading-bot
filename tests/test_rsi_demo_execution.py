from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from goldbot.execution.rsi_demo import promote_fresh_rsi_candidates


def candidate(now: datetime, **changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "event_id": "rsi-event",
        "pipeline": "RSI_REVERSAL_SHADOW",
        "source_timeframe": "M5",
        "strategy_name": "m5_rsi14_reversal_shadow",
        "direction": "BUY",
        "detection_timestamp": (now - timedelta(seconds=30)).isoformat(),
        "expiry": (now + timedelta(minutes=30)).isoformat(),
        "qualification_status": "QUALIFIED",
        "execution_eligible": False,
        "entry": 3500.0,
        "stop_loss": 3495.0,
        "take_profit": 3507.5,
        "reward_risk": 1.5,
    }
    payload.update(changes)
    return payload


def test_promotes_only_fresh_rsi_candidate() -> None:
    now = datetime(2026, 11, 27, 10, tzinfo=UTC)
    promoted = promote_fresh_rsi_candidates([candidate(now)], now=now, max_age_seconds=360)
    assert len(promoted) == 1
    assert promoted[0]["pipeline"] == "RSI_REVERSAL_DEMO"
    assert promoted[0]["execution_eligible"] is True
    assert promoted[0]["event_id"] == "rsi-event"
    assert promoted[0]["reprice_target_at_execution"] is True


def test_sweep_mss_buy_requires_explicit_demo_opt_in_and_structure_event() -> None:
    now = datetime(2026, 11, 27, 10, tzinfo=UTC)
    shadow = candidate(
        now,
        pipeline="RSI_SWEEP_MSS_M5_BUY_SHADOW",
        strategy_name="m5_rsi14_sweep_mss_buy_shadow",
        structure_event_ids=["sweep-1"],
    )
    assert not promote_fresh_rsi_candidates([shadow], now=now, max_age_seconds=360)
    promoted = promote_fresh_rsi_candidates(
        [shadow],
        now=now,
        max_age_seconds=360,
        allow_sweep_mss_buy=True,
    )
    assert len(promoted) == 1
    assert promoted[0]["pipeline"] == "RSI_SWEEP_MSS_M5_BUY_DEMO"
    assert promoted[0]["demo_promotion_source"] == "RSI_SWEEP_MSS_M5_BUY_SHADOW"


def test_sweep_mss_demo_rejects_sell_or_missing_structure() -> None:
    now = datetime(2026, 11, 27, 10, tzinfo=UTC)
    base = {
        "pipeline": "RSI_SWEEP_MSS_M5_BUY_SHADOW",
        "strategy_name": "m5_rsi14_sweep_mss_buy_shadow",
    }
    missing = candidate(now, **base, structure_event_ids=[])
    sell = candidate(now, **base, direction="SELL", structure_event_ids=["sweep-1"])
    assert not promote_fresh_rsi_candidates(
        [missing, sell],
        now=now,
        max_age_seconds=360,
        allow_sweep_mss_buy=True,
    )


def test_sweep_mss_copy_wins_duplicate_priority_over_plain_rsi() -> None:
    now = datetime(2026, 11, 27, 10, tzinfo=UTC)
    plain = candidate(now)
    confirmed = candidate(
        now,
        event_id="confirmed",
        pipeline="RSI_SWEEP_MSS_M5_BUY_SHADOW",
        strategy_name="m5_rsi14_sweep_mss_buy_shadow",
        structure_event_ids=["sweep-1"],
    )
    promoted = promote_fresh_rsi_candidates(
        [plain, confirmed],
        now=now,
        max_age_seconds=360,
        allow_sweep_mss_buy=True,
    )
    assert len(promoted) == 1
    assert promoted[0]["pipeline"] == "RSI_SWEEP_MSS_M5_BUY_DEMO"


@pytest.mark.parametrize(
    ("changes",),
    [
        ({"pipeline": "WEIGHTED_RESEARCH"},),
        ({"pipeline": "RSI_SWEEP_MSS_M5_BUY_SHADOW"},),
        ({"strategy_name": "m5_weighted_momentum"},),
        ({"qualification_status": "DEVELOPING"},),
        ({"source_timeframe": "H1"},),
        ({"direction": None},),
    ],
)
def test_never_promotes_non_rsi_or_unqualified_candidates(
    changes: dict[str, object],
) -> None:
    now = datetime(2026, 11, 27, 10, tzinfo=UTC)
    assert not promote_fresh_rsi_candidates(
        [candidate(now, **changes)], now=now, max_age_seconds=360
    )


def test_backfilled_or_expired_rsi_candidate_is_blocked() -> None:
    now = datetime(2026, 11, 27, 10, tzinfo=UTC)
    old = candidate(
        now,
        detection_timestamp=(now - timedelta(minutes=10)).isoformat(),
    )
    expired = candidate(now, expiry=(now - timedelta(seconds=1)).isoformat())
    assert not promote_fresh_rsi_candidates([old, expired], now=now, max_age_seconds=360)


def test_requires_timezone_aware_monitor_time() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        promote_fresh_rsi_candidates([], now=datetime(2026, 11, 27), max_age_seconds=360)
