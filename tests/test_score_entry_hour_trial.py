import importlib.util
import json
import sqlite3
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_entry_hour_trial.py"
SPEC = importlib.util.spec_from_file_location("score_entry_hour_trial", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
trial = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = trial
SPEC.loader.exec_module(trial)

START = datetime(2026, 12, 17, 7, tzinfo=UTC)  # Thursday noon in Pakistan


def make_trade(**changes):
    values = {
        "strategy": "m15_momentum_optional_h1", "side": "BUY", "opened": START, "entry": 100.0,
        "stop": 90.0, "target": 115.0, "expiry": START + timedelta(hours=4),
    }
    return trial.Trade(**{**values, **changes})


def make_ticks(*bids, spread=0.5):
    times = np.array([trial.micros(START + timedelta(minutes=i)) for i in range(len(bids))])
    bid = np.array(bids, dtype=float)
    return [(times, bid, bid + spread)]


def run(trade, bids, multiple=1.5, slippage=0.1, until=START + timedelta(days=1)):
    return trial.replay(trade, make_ticks(*bids), until, multiple, slippage)


def make_days(noon, evening=1.0, remaining=0.0, count=30):
    return [
        trial.DayScore(date(2026, 12, 16) + timedelta(days=i), noon=noon, evening=evening,
                       remaining=remaining, selected_hours_up=3, remaining_hours_up=21)
        for i in range(count)
    ]


def test_windows_exclude_their_end_times() -> None:
    def at(hour, minute=0):
        return trial.window_of(datetime(2026, 12, 17, hour, minute, tzinfo=trial.PKT))

    assert at(11, 59) is None and at(14) is None and at(20, 59) is None and at(22) is None
    assert at(12) == at(13, 59) == trial.NOON
    assert at(21) == at(21, 59) == trial.EVENING


def test_overlaps_are_anchored_to_the_first_entry() -> None:
    first = make_trade(strategy="a")
    joined = make_trade(strategy="b", opened=START + timedelta(minutes=5), entry=102.0)
    too_late = make_trade(strategy="c", opened=START + timedelta(minutes=6), entry=102.0)
    too_far = make_trade(strategy="d", entry=102.01)
    other_side = make_trade(strategy="e", side="SELL")
    groups = trial.group_overlaps([too_late, other_side, joined, too_far, first])
    names = sorted([t.strategy for t in group] for group in groups)
    # c is within 5 minutes of b, but not of the group's first entry, so it stands alone.
    assert names == [["a", "b"], ["c"], ["d"], ["e"]]


def test_replay_matches_plain_fills_and_charges_extra_costs() -> None:
    assert run(make_trade(), [99.5, 115.0], multiple=1, slippage=0) == 15
    # Extra half-spread 0.125 and 0.10 slippage on entry; the target mark must still reach 115.
    assert run(make_trade(), [99.5, 115.0, 115.2]) == pytest.approx(115.075 - 100.225, abs=0.006)
    assert run(make_trade(), [99.5, 90.1]) == pytest.approx(89.975 - 100.225 - 0.1, abs=0.006)
    sell = make_trade(side="SELL", stop=110.0, target=85.0)
    assert run(sell, [100.0, 109.4], multiple=1) is not None
    assert run(sell, [100.0, 109.4]) == pytest.approx(99.775 - 110.025 - 0.1, abs=0.006)


def test_replay_expiry_breakeven_and_missing_data() -> None:
    expired = make_trade(expiry=START + timedelta(minutes=1))
    assert run(expired, [99.5, 101.0, 80.0], multiple=1, slippage=0) == 1
    assert run(make_trade(), [99.5, 101.0], until=START + timedelta(minutes=2)) is None
    assert run(make_trade(expiry=None, from_bars=True), [99.5, 101.0]) is None
    guarded = make_trade(breakeven=2.0)
    assert run(guarded, [99.5, 102.5, 99.9, 115.0], multiple=1, slippage=0) == -0.1
    assert run(make_trade(opened=START - timedelta(minutes=6)), [99.5, 115.0]) is None
    stopped = make_trade(expiry=None, from_bars=True)
    assert run(stopped, [99.5, 89.0], multiple=1, slippage=0) == -10.05


def test_breakeven_state_carries_across_tick_files() -> None:
    times, bid, ask = make_ticks(99.5, 102.5, 99.9)[0]
    chunks = [(times[:2], bid[:2], ask[:2]), (times[2:], bid[2:], ask[2:])]
    until = START + timedelta(days=1)
    assert trial.replay(make_trade(breakeven=2.0), chunks, until, 1, 0) == -0.1


def test_decision_waits_then_keeps_drops_or_extends() -> None:
    assert trial.decide([]).decision == "TOO EARLY: 0 of 30 valid days"
    assert trial.decide(make_days(50, count=29)).decision.startswith("TOO EARLY")
    assert trial.decide(make_days(50)).decision == "KEEP (shadow only)"
    assert trial.decide(make_days(-2)).decision == "DROP"
    one_big_day = make_days(-2)
    one_big_day[4].noon = 500
    assert trial.decide(one_big_day).decision == "DROP"
    assert trial.decide(make_days(10)).decision == "EXTENDED: 30 of 60 valid days"
    assert trial.decide(make_days(10, count=60)).decision == "DROP"
    assert trial.decide(make_days(20, count=30) + make_days(20, count=30)).decision == (
        "KEEP (shadow only)"
    )


def test_keep_needs_every_condition() -> None:
    assert trial.decide(make_days(50, evening=-1)).decision.startswith("EXTENDED")
    assert trial.decide(make_days(50, remaining=1000)).decision.startswith("EXTENDED")
    three_days = make_days(0, evening=0.0)
    for day in three_days[:3]:
        day.noon, day.evening = 300, 10
    assert trial.decide(three_days).decision.startswith("EXTENDED")


def test_early_stop_is_checked_at_fifteen_days_only() -> None:
    assert trial.decide(make_days(-12, count=14)).decision.startswith("TOO EARLY")
    assert trial.decide(make_days(-12, count=15)).decision == "DROP (early stop)"
    assert trial.decide(make_days(-11, count=15)).decision.startswith("TOO EARLY")


def test_day_needs_uptime_in_each_window_and_settled_trades() -> None:
    day = date(2026, 12, 17)
    midnight, end = trial.day_bounds(day)
    later = end + timedelta(hours=5)

    def status(gaps=(), waiting=(), groups=(), now=later, last_write=later, when=day):
        return trial.day_status(when, now, last_write, list(gaps), list(waiting), list(groups))

    assert status() == "valid"
    evening_outage = (midnight + timedelta(hours=21), midnight + timedelta(hours=21, minutes=21))
    assert status(gaps=[evening_outage]) == "not counted: monitor up 65% of 9-10 pm"
    assert status(now=midnight + timedelta(hours=15)) == "pending: day not finished"
    assert status(last_write=end - timedelta(minutes=1)).startswith("pending")
    assert status(waiting=[end - timedelta(minutes=1)]) == "pending: trades still open"
    assert status(groups=[[make_trade(closed=False)]]) == "pending: trades still open"
    assert status(groups=[[make_trade()]]) == "pending: no tick result for every trade"
    assert status(groups=[[make_trade(stressed=1.0)]]) == "valid"
    assert status(when=date(2026, 12, 19)) == "not counted: weekend"


def test_only_gaps_over_twenty_minutes_count_as_downtime() -> None:
    writes = [START, START + timedelta(minutes=20), START + timedelta(minutes=41)]
    gaps = trial.write_gaps(writes, START + timedelta(minutes=42))
    assert gaps == [(writes[1], writes[2])]
    assert trial.uptime(START, START + timedelta(minutes=42), gaps) == 0.5


def test_overlap_group_scores_its_average_in_its_first_window() -> None:
    group = [
        make_trade(stressed=30.0),
        make_trade(opened=START + timedelta(minutes=3), stressed=-10.0),
    ]
    score = trial.score_day(date(2026, 12, 17), START, [group], [])
    assert (score.noon, score.evening, score.remaining) == (10, 0, 0)
    assert score.selected_trades == 1
    assert (score.selected_hours_up, score.remaining_hours_up) == (3, 9)


def test_only_listed_strategies_are_loaded() -> None:
    outcome = {
        "entry_at": START.isoformat(), "entry_price": 100, "stop": 90, "target": 115,
        "direction": "BUY", "expiry": START.isoformat(), "breakeven_distance": 0, "pnl": 1,
    }
    waiting = {**outcome, "entry_at": None, "entry_price": None, "pnl": None}
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE setup_shadow_outcomes "
                   "(cursor_at TEXT, candidate TEXT, outcome TEXT, closed_at TEXT)")
        db.execute("CREATE TABLE forward_exits (symbol TEXT, strategy TEXT, side TEXT, "
                   "opened TEXT, variant TEXT, entry REAL, stop REAL, target REAL, closed TEXT, "
                   "pnl REAL)")
        db.execute("CREATE TABLE ema_wick_shadow_trade (symbol TEXT, setup_type TEXT, side TEXT, "
                   "opened_at TEXT, entry REAL, stop REAL, target REAL, closed_at TEXT, pnl REAL)")
        stamp = START.isoformat()
        for name, data, closed in (
            ("m15_momentum_optional_h1", outcome, stamp),
            ("m15_momentum_confirmed", outcome, stamp),
            ("m30_momentum_optional_h1_trail", outcome, stamp),
            ("m5_ema_pullback", outcome, stamp),
            ("m5_ema_crossover", waiting, None),
        ):
            db.execute("INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?)",
                       (stamp, json.dumps({"strategy_name": name}), json.dumps(data), closed))
        for name, variant in (("m1_trend_pullback", "fixed"), ("m1_trend_pullback", "baseline"),
                              ("m5_ema915_base_all_hours", "fixed")):
            db.execute("INSERT INTO forward_exits VALUES ('GOLD',?,'BUY',?,?,100,85,115,NULL,NULL)",
                       (name, stamp, variant))
        trades, cursors = trial.load_trades(db, "GOLD", START, START + timedelta(days=1))
        assert trial.load_trades(db, "GOLD", START + timedelta(seconds=1), START)[0] == []
    assert [(t.strategy, t.closed) for t in trades] == [
        ("m15_momentum_optional_h1", True), ("m1_trend_pullback", False),
    ]
    assert cursors == [START]
