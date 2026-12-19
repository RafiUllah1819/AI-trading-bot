from datetime import UTC, datetime, timedelta

from goldbot.domain import AnalysisResult, Decision, TradePlan
from goldbot.paper.phase1_shadow import Phase1ShadowTracker

NOW = datetime(2026, 11, 25, 12, tzinfo=UTC)


def _analysis(direction: Decision) -> AnalysisResult:
    if direction == Decision.BUY:
        plan = TradePlan(direction, 100.0, 101.0, 95.0, 110.0, 2.0, "close below 95")
    else:
        plan = TradePlan(direction, 100.0, 101.0, 106.0, 90.0, 2.0, "close above 106")
    return AnalysisResult(
        timestamp=NOW - timedelta(minutes=15),
        symbol="GOLD",
        decision=direction,
        technical_score=0.8,
        regime="TRENDING",
        reasons=("qualified",),
        plan=plan,
    )


def test_phase1_buy_waits_for_entry_then_records_target(tmp_path):
    tracker = Phase1ShadowTracker(tmp_path / "phase1.sqlite")
    waiting = tracker.observe(
        _analysis(Decision.BUY),
        now=NOW,
        bid=98.8,
        ask=99.0,
        closed_m15_price=99.0,
        volume=0.01,
        tick_size=0.01,
        tick_value=1.0,
    )
    assert waiting["waiting"] == 1
    opened = tracker.observe(
        _analysis(Decision.BUY),
        now=NOW + timedelta(minutes=1),
        bid=100.3,
        ask=100.5,
        closed_m15_price=100.0,
        volume=0.01,
        tick_size=0.01,
        tick_value=1.0,
    )
    assert opened["open"] == 1
    closed = tracker.observe(
        _analysis(Decision.NO_TRADE),
        now=NOW + timedelta(minutes=2),
        bid=110.4,
        ask=110.6,
        closed_m15_price=105.0,
        volume=0.01,
        tick_size=0.01,
        tick_value=1.0,
    )
    assert closed["closed"] == 1
    assert closed["performance"]["trades"] == 1
    assert closed["performance"]["net_profit"] == 9.5
    assert closed["recent"][0]["exit_reason"] == "TAKE_PROFIT"


def test_phase1_sell_uses_bid_for_entry_and_ask_for_exit(tmp_path):
    tracker = Phase1ShadowTracker(tmp_path / "phase1.sqlite")
    opened = tracker.observe(
        _analysis(Decision.SELL),
        now=NOW,
        bid=100.5,
        ask=100.7,
        closed_m15_price=100.0,
        volume=0.01,
        tick_size=0.01,
        tick_value=1.0,
    )
    assert opened["open"] == 1
    assert opened["current"]["entry_price"] == 100.5
    closed = tracker.observe(
        _analysis(Decision.NO_TRADE),
        now=NOW + timedelta(minutes=1),
        bid=89.7,
        ask=90.0,
        closed_m15_price=95.0,
        volume=0.01,
        tick_size=0.01,
        tick_value=1.0,
    )
    assert closed["recent"][0]["exit_price"] == 90.0
    assert closed["performance"]["net_profit"] == 10.5


def test_phase1_does_not_invent_profit_after_target_already_passed(tmp_path):
    tracker = Phase1ShadowTracker(tmp_path / "phase1.sqlite")
    result = tracker.observe(
        _analysis(Decision.SELL),
        now=NOW,
        bid=89.5,
        ask=89.7,
        closed_m15_price=100.0,
        volume=0.01,
        tick_size=0.01,
        tick_value=1.0,
    )
    assert result["missed"] == 1
    assert result["closed"] == 0
    assert result["performance"]["net_profit"] == 0.0
    assert result["current"]["exit_reason"] == "TARGET_PASSED_BEFORE_OBSERVED_ENTRY"


def test_phase1_duplicate_refresh_does_not_duplicate_signal(tmp_path):
    tracker = Phase1ShadowTracker(tmp_path / "phase1.sqlite")
    for seconds in (0, 10, 20):
        tracker.observe(
            _analysis(Decision.BUY),
            now=NOW + timedelta(seconds=seconds),
            bid=98.8,
            ask=99.0,
            closed_m15_price=99.0,
            volume=0.01,
            tick_size=0.01,
            tick_value=1.0,
        )
    assert tracker.summary(now=NOW)["total"] == 1
