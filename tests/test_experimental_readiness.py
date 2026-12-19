from datetime import UTC, datetime, timedelta

from goldbot.experimental.readiness import assess_candidate, unique_opportunities
from goldbot.experimental.strategies import M5_WEIGHTED_FIXED_VERSION

NOW = datetime(2026, 11, 12, 12, tzinfo=UTC)


def candidate(**kwargs):
    obj = dict(
        event_id="one",
        setup_group_id="group",
        qualification_status="QUALIFIED",
        direction="SELL",
        entry=3971.0,
        stop_loss=3983.0,
        take_profit=3953.0,
        reward_risk=1.5,
        detection_timestamp=(NOW - timedelta(minutes=1)).isoformat(),
        expiry=(NOW + timedelta(minutes=10)).isoformat(),
    )
    obj.update(kwargs)
    return obj


def evaluate(c, bid=3971.0, ask=3971.5):
    return assess_candidate(c, {"bid": bid, "ask": ask}, NOW, max_spread_points=80, point=0.01)


def test_missed_sell_entry():
    result = evaluate(candidate(), bid=3958.0, ask=3958.5)
    assert result["execution_readiness"] == "MISSED_ENTRY"
    assert result["current_reward_risk"] < 1.5
    assert "SELL uses the current BID 3958.00" in result["execution_reason"]


def test_buy_message_explains_that_execution_uses_ask() -> None:
    buy = candidate(
        direction="BUY",
        entry=100.0,
        stop_loss=90.0,
        take_profit=115.0,
    )
    result = evaluate(buy, bid=100.0, ask=100.5)
    assert result["execution_readiness"] == "MISSED_ENTRY"
    assert "BUY uses the current ASK 100.50" in result["execution_reason"]


def test_near_entry_requires_trigger():
    result = evaluate(candidate())
    assert result["execution_readiness"] == "RECHECK_TRIGGER"
    assert result["broker_bid"] == 3971.0
    assert result["broker_ask"] == 3971.5
    assert result["current_entry_price"] == 3971.0
    assert result["entry_distance"] == 0.0
    assert result["entry_tolerance"] == 1.2


def test_fixed_weighted_ratio_only_applies_to_shadow_readiness() -> None:
    fixed = candidate(
        pipeline="WEIGHTED_RESEARCH", strategy_version=M5_WEIGHTED_FIXED_VERSION,
        execution_eligible=False, stop_loss=3978.0, take_profit=3968.0, reward_risk=3 / 7,
    )
    assert evaluate(fixed)["execution_readiness"] == "RECHECK_TRIGGER"
    assert evaluate({**fixed, "execution_eligible": True})["execution_readiness"] == "MISSED_ENTRY"


def test_favorable_sell_quote_outside_tolerance_is_waiting() -> None:
    result = assess_candidate(
        candidate(),
        {"bid": 3973.5, "ask": 3974.0},
        NOW,
        max_spread_points=80,
        point=0.01,
        max_entry_gap_usd=1.0,
        max_entry_gap_r=0.2,
    )
    assert result["entry_distance"] == 2.5
    assert result["entry_tolerance"] == 1.0
    assert result["execution_readiness"] == "AWAY_FROM_ENTRY"
    assert "above the 1.00 tolerance" in result["execution_reason"]


def test_favorable_buy_quote_outside_tolerance_is_waiting_not_executable() -> None:
    buy = candidate(
        direction="BUY", entry=3641.12, stop_loss=3628.86, take_profit=3659.51,
    )
    result = assess_candidate(
        buy,
        {"bid": 3639.44, "ask": 3639.99},
        NOW,
        max_spread_points=80,
        point=0.01,
        max_entry_gap_usd=1.0,
        max_entry_gap_r=0.2,
    )
    assert result["execution_readiness"] == "AWAY_FROM_ENTRY"
    assert result["entry_distance"] == 1.13
    assert result["entry_tolerance"] == 1.0
    assert result["current_reward_risk"] > 1.5
    assert "Wait for price to return" in result["execution_reason"]


def test_expired_candidate():
    assert (
        evaluate(candidate(expiry=(NOW - timedelta(seconds=1)).isoformat()))["execution_readiness"]
        == "EXPIRED_OR_INVALID_TIME"
    )


def test_rejected_not_actionable():
    assert (
        evaluate(candidate(qualification_status="REJECTED"))["execution_readiness"]
        == "NOT_ACTIONABLE"
    )


def test_unique_groups():
    assert (
        unique_opportunities(
            [
                candidate(),
                candidate(event_id="two"),
                candidate(event_id="three", setup_group_id="other"),
            ]
        )
        == 2
    )


def test_wide_spread():
    assert evaluate(candidate(), bid=3971, ask=3973)["execution_readiness"] == "SPREAD_TOO_WIDE"


def test_fixed_target_fibonacci_shadow_uses_its_declared_reward_risk() -> None:
    fibonacci = candidate(
        pipeline="FIBONACCI_ENGULFING_SHADOW",
        execution_eligible=False,
        entry=100.0,
        stop_loss=110.0,
        take_profit=99.0,
        reward_risk=0.1,
    )
    result = evaluate(fibonacci, bid=100.0, ask=100.5)
    assert result["execution_readiness"] == "RECHECK_TRIGGER"


def test_low_reward_risk_remains_blocked_for_non_fibonacci_pipeline() -> None:
    ordinary = candidate(
        entry=100.0,
        stop_loss=110.0,
        take_profit=99.0,
        reward_risk=0.1,
    )
    assert evaluate(ordinary, bid=100.0, ask=100.5)["execution_readiness"] == "MISSED_ENTRY"
