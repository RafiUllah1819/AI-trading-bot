from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from goldbot.domain import SymbolSpec
from goldbot.scalper.basket import BasketPaperLedger, BasketRules


def _spec() -> SymbolSpec:
    return SymbolSpec(
        name="GOLD",
        digits=2,
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        volume_min=0.01,
        volume_max=50.0,
        volume_step=0.01,
        stops_level=0,
    )


def _candidate() -> dict[str, object]:
    return {
        "event_id": "event-1",
        "setup_group_id": "setup-1",
        "strategy_name": "m5_tick_scalper_research",
        "source_timeframe": "M5",
        "direction": "BUY",
        "detection_timestamp": "2026-11-16T08:00:00+00:00",
        "qualification_status": "QUALIFIED",
        "execution_eligible": True,
        "execution_readiness": "RECHECK_TRIGGER",
        "stop_loss": 3_990.0,
        "take_profit": 4_020.0,
    }


def _update(
    ledger: BasketPaperLedger,
    candidate: list[dict[str, object]],
    *,
    bid: float,
    ask: float,
    now: datetime,
) -> dict[str, object]:
    return ledger.update(
        candidate,
        bid=bid,
        ask=ask,
        point=0.01,
        max_spread_points=80,
        spec=_spec(),
        now=now,
    )


def test_basket_opens_fixed_leg_and_never_adds_to_a_loser(tmp_path: Path) -> None:
    ledger = BasketPaperLedger(
        tmp_path / "basket.db",
        BasketRules(maximum_legs=2),
    )
    now = datetime(2026, 11, 16, 8, 0, tzinfo=UTC)
    opened = _update(ledger, [_candidate()], bid=4_000.0, ask=4_000.5, now=now)
    assert opened["action"] == "BASKET_OPENED"
    assert opened["active"]["legs"] == 1  # type: ignore[index]
    assert opened["active"]["volume_lots"] == 0.01  # type: ignore[index]

    losing = _update(
        ledger,
        [_candidate()],
        bid=4_000.3,
        ask=4_000.8,
        now=now + timedelta(seconds=2),
    )
    assert losing["action"] == "NO_ACTION"
    assert losing["active"]["legs"] == 1  # type: ignore[index]


def test_basket_adds_only_after_favorable_move_and_locks_profit(tmp_path: Path) -> None:
    ledger = BasketPaperLedger(
        tmp_path / "basket.db",
        BasketRules(
            maximum_legs=2,
            profit_target_usd=6.0,
            profit_lock_trigger_usd=4.0,
            profit_retrace_usd=1.5,
        ),
    )
    now = datetime(2026, 11, 16, 8, 0, tzinfo=UTC)
    _update(ledger, [_candidate()], bid=4_000.0, ask=4_000.5, now=now)
    added = _update(
        ledger,
        [_candidate()],
        bid=4_001.5,
        ask=4_002.0,
        now=now + timedelta(seconds=2),
    )
    assert added["action"] == "LEG_ADDED"
    assert added["active"]["legs"] == 2  # type: ignore[index]

    peak = _update(
        ledger,
        [_candidate()],
        bid=4_004.0,
        ask=4_004.5,
        now=now + timedelta(seconds=4),
    )
    assert peak["active"]["peak_pnl"] == 5.5  # type: ignore[index]
    locked = _update(
        ledger,
        [_candidate()],
        bid=4_003.0,
        ask=4_003.5,
        now=now + timedelta(seconds=6),
    )
    assert locked["action"] == "PROFIT_RETRACE_LOCK"
    assert locked["active"] is None
    assert locked["realized_pnl"] == 3.5


def test_basket_rules_reject_martingale_sizing() -> None:
    try:
        BasketRules(fixed_lot=0.02)
    except ValueError as error:
        assert "0.01" in str(error)
    else:
        raise AssertionError("basket rules must reject escalating lot sizes")


def test_basket_rejects_stale_and_non_m5_candidates(tmp_path: Path) -> None:
    ledger = BasketPaperLedger(tmp_path / "basket.db", BasketRules())
    now = datetime(2026, 11, 16, 8, 3, tzinfo=UTC)
    stale = _candidate()
    non_m5 = {**_candidate(), "detection_timestamp": now.isoformat(), "source_timeframe": "M15"}
    result = _update(ledger, [stale, non_m5], bid=4_000.0, ask=4_000.5, now=now)
    assert result["action"] == "NO_ACTION"
    assert result["active"] is None


def test_basket_never_reopens_the_same_setup(tmp_path: Path) -> None:
    ledger = BasketPaperLedger(
        tmp_path / "basket.db",
        BasketRules(profit_target_usd=1.0, profit_lock_trigger_usd=0.5, cooldown_minutes=0),
    )
    now = datetime(2026, 11, 16, 8, 0, tzinfo=UTC)
    _update(ledger, [_candidate()], bid=4_000.0, ask=4_000.5, now=now)
    closed = _update(
        ledger, [_candidate()], bid=4_001.5, ask=4_002.0, now=now + timedelta(seconds=2)
    )
    assert closed["action"] == "PROFIT_TARGET"
    repeated = {**_candidate(), "detection_timestamp": (now + timedelta(seconds=3)).isoformat()}
    blocked = _update(ledger, [repeated], bid=4_001.5, ask=4_002.0, now=now + timedelta(seconds=3))
    assert blocked["action"] == "NO_ACTION"
    assert blocked["active"] is None


def test_basket_enforces_cooldown_for_a_new_setup(tmp_path: Path) -> None:
    ledger = BasketPaperLedger(
        tmp_path / "basket.db",
        BasketRules(profit_target_usd=1.0, profit_lock_trigger_usd=0.5, cooldown_minutes=10),
    )
    now = datetime(2026, 11, 16, 8, 0, tzinfo=UTC)
    _update(ledger, [_candidate()], bid=4_000.0, ask=4_000.5, now=now)
    _update(ledger, [_candidate()], bid=4_001.5, ask=4_002.0, now=now + timedelta(seconds=2))
    new_setup = {
        **_candidate(),
        "event_id": "event-2",
        "setup_group_id": "setup-2",
        "detection_timestamp": (now + timedelta(seconds=3)).isoformat(),
    }
    blocked = _update(ledger, [new_setup], bid=4_001.5, ask=4_002.0, now=now + timedelta(seconds=3))
    assert blocked["action"] == "COOLDOWN_ACTIVE"
    assert blocked["active"] is None
