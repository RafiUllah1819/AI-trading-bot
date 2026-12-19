import sqlite3
from datetime import UTC, datetime, timedelta

from goldbot.experimental.virtual_tracker import update_virtual_tracker


def test_virtual_observation_lifecycle(tmp_path):
    db = tmp_path / "paper.sqlite"
    now = datetime(2026, 11, 12, 12, tzinfo=UTC)
    c = {
        "event_id": "e1",
        "setup_group_id": "g1",
        "direction": "BUY",
        "entry": 100,
        "stop_loss": 98,
        "take_profit": 104,
        "qualification_status": "QUALIFIED",
        "execution_readiness": "RECHECK_TRIGGER",
    }
    replay = update_virtual_tracker(
        db, [{**c, "historical_signal": True}], {"bid": 99.9, "ask": 100}, now,
    )
    assert replay["total"] == 0
    first = update_virtual_tracker(db, [c], {"bid": 99.9, "ask": 100}, now)
    assert first["open"] == 1
    duplicate = update_virtual_tracker(
        db, [c], {"bid": 100, "ask": 100.1}, now + timedelta(minutes=1)
    )
    assert duplicate["total"] == 1
    closed = update_virtual_tracker(
        db, [], {"bid": 104.1, "ask": 104.2}, now + timedelta(minutes=2)
    )
    assert closed["open"] == 0 and closed["closed"] == 1
    again = update_virtual_tracker(db, [c], {"bid": 100, "ask": 100.1}, now + timedelta(minutes=3))
    assert again["total"] == 1


def test_fibonacci_shadow_accepts_fixed_target_and_moves_virtual_stop_to_entry(tmp_path):
    db = tmp_path / "fibonacci.sqlite"
    now = datetime(2026, 11, 19, 12, tzinfo=UTC)
    candidate = {
        "event_id": "fib-1",
        "setup_group_id": "fib-group-1",
        "pipeline": "FIBONACCI_ENGULFING_SHADOW",
        "strategy_name": "m15_engulfing_fibonacci_body",
        "direction": "BUY",
        "stop_loss": 97.0,
        "take_profit": 101.0,
        "qualification_status": "QUALIFIED",
        "execution_readiness": "RECHECK_TRIGGER",
        "virtual_breakeven_trigger_distance": 0.10,
    }
    opened = update_virtual_tracker(db, [candidate], {"bid": 99.9, "ask": 100.0}, now)
    assert opened["open"] == 1
    update_virtual_tracker(db, [], {"bid": 100.11, "ask": 100.21}, now + timedelta(minutes=1))
    with sqlite3.connect(db) as connection:
        stop, initial_stop, activated = connection.execute(
            "SELECT stop,initial_stop,breakeven_activated_at "
            "FROM virtual_observations WHERE group_id='fib-group-1'"
        ).fetchone()
    assert stop == 100.0
    assert initial_stop == 97.0
    assert activated is not None
