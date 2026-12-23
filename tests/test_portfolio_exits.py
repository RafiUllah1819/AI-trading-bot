"""The user's XM rules: structure SL, 1:1 TP, and reversal profit protection."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from goldbot.config import Settings
from goldbot.execution.demo import attempt_demo_execution
from goldbot.execution.portfolio_demo import (
    PORTFOLIO_DEMO_MAGIC,
    close_finished_portfolio_positions,
    portfolio_demo_candidates,
)
from goldbot.execution.portfolio_exits import apply_structure_levels, manage_portfolio_exits
from tests.test_multi_demo import NOW, ORB, TREND, VWAP
from tests.test_portfolio_demo_mode import Broker, journal, mode, pick, table

ENTRY = 3600.0
M15 = "m15_momentum_optional_h1"
CLOCK = int(NOW.timestamp())
CLOSED_CANDLE = CLOCK // 300 * 300 - 300  # the M5 candle that ended 30 seconds ago


class ExitBroker(Broker):
    TRADE_ACTION_SLTP = 6
    TIMEFRAME_M1, TIMEFRAME_M5 = 1, 5

    def __init__(self, side: int, profit: float, *, best: float, body: float,
                 reward: float = 15.0) -> None:
        super().__init__()
        sign = 1 if side == 0 else -1
        price = ENTRY + sign * profit
        self.bid, self.ask = (price, price + 0.3) if side == 0 else (price - 0.3, price)
        self.m5 = [
            {"time": CLOSED_CANDLE - 300 * i, "open": 3605.0, "high": 3607.0, "low": 3603.0,
             "close": 3605.0, "spread": 30}
            for i in range(16, 0, -1)
        ]
        close = 3605.0 + sign * body
        self.m5.append({"time": CLOSED_CANDLE, "open": 3605.0, "high": max(3605.0, close) + 0.5,
                        "low": min(3605.0, close) - 0.5, "close": close, "spread": 30})
        self.m5.append({**self.m5[-1], "time": CLOSED_CANDLE + 300})  # still forming
        top = ENTRY + sign * best
        self.m1 = [{"time": CLOCK - 600, "open": top, "high": max(top, price), "spread": 0,
                    "low": min(top, price), "close": price}]
        self.positions.append(SimpleNamespace(
            ticket=901, magic=PORTFOLIO_DEMO_MAGIC, type=side, price_open=ENTRY,
            sl=ENTRY - sign * reward, tp=ENTRY + sign * reward, volume=0.01, profit=profit,
            time_msc=(CLOCK - 3600) * 1000,
        ))

        self.opening = SimpleNamespace(ticket=901, time_setup=1, tp=ENTRY + sign * reward)

    def history_orders_get(self, position: int) -> list[SimpleNamespace]:
        return [SimpleNamespace(ticket=950, time_setup=9, tp=0.0), self.opening]

    def symbol_info_tick(self, symbol: str) -> SimpleNamespace:
        return SimpleNamespace(bid=self.bid, ask=self.ask, time_msc=int(NOW.timestamp() * 1000))

    def copy_rates_from_pos(self, symbol: str, frame: int, start: int, count: int) -> list[dict]:
        return (self.m5 if frame == self.TIMEFRAME_M5 else self.m1)[-count:]


def ready(tmp_path: Path, strategy: str = VWAP, **updates: object) -> Settings:
    config = mode(tmp_path, demo_vwap_reversal_exit_enabled=True, **updates)
    with closing(sqlite3.connect(config.demo_execution_db)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS submissions (
            id TEXT, candidate_id TEXT, status TEXT, created_at TEXT, ticket INTEGER,
            response TEXT)""")
        db.execute("INSERT INTO submissions VALUES ('k',?,'FILLED',?,901,'{}')",
                   (f"fixed:{strategy}:{NOW.isoformat()}", NOW.isoformat()))
    return config


def run(config: Settings, mt5: ExitBroker) -> list[dict[str, object]]:
    return manage_portfolio_exits(config, mt5=mt5, now=NOW, peaks={})[1]


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("strategy", [VWAP, ORB, TREND, M15])
def test_a_hard_candle_against_the_trade_books_the_small_profit(
    tmp_path: Path, side: int, strategy: str,
) -> None:
    mt5 = ExitBroker(side, 3.0, best=5.0, body=-4.0)
    [step] = run(structured(tmp_path, strategy), mt5)
    assert step["step"] == "REVERSAL" and step["best_profit"] == 5.0
    [order] = mt5.sent
    assert order["position"] == 901 and order["type"] == 1 - side


@pytest.mark.parametrize(("profit", "best", "body", "why"), [
    (3.0, 4.9, -4.0, "never reached $5"),
    (0.2, 7.0, -4.0, "no profit left to book"),
    (-5.0, 7.0, -4.0, "in loss, so the stop decides"),
    (6.5, 7.0, -0.5, "an ordinary pullback"),
    (6.5, 7.0, 4.0, "the candle went with the trade"),
])
def test_otherwise_it_waits_for_the_target(
    tmp_path: Path, profit: float, best: float, body: float, why: str,
) -> None:
    mt5 = ExitBroker(0, profit, best=best, body=body)
    assert run(ready(tmp_path), mt5) == [] and mt5.sent == [], why


def test_an_old_candle_is_not_judged_again(tmp_path: Path) -> None:
    mt5 = ExitBroker(0, 3.0, best=7.0, body=-4.0)
    mt5.m5 = [{**bar, "time": bar["time"] - 60} for bar in mt5.m5[:-1]]
    assert run(ready(tmp_path), mt5) == []


@pytest.mark.parametrize("side", [0, 1])
def test_near_one_to_one_it_locks_profit_and_doubles_the_target(tmp_path: Path, side: int) -> None:
    mt5, sign = ExitBroker(side, 14.2, best=14.2, body=1.0), 1 if side == 0 else -1
    [step] = run(ready(tmp_path), mt5)
    assert (step["step"], step["status"]) == ("EXTENDED", "PROTECTED")
    [order] = mt5.sent
    assert (order["sl"], order["tp"]) == (ENTRY + sign * 7.5, ENTRY + sign * 30)
    # Once locked it is left to the broker, even on a candle against it.
    mt5.positions[0].sl, mt5.positions[0].tp = order["sl"], order["tp"]
    mt5.sent.clear()
    assert run(ready(tmp_path), mt5) == [] and mt5.sent == []


def test_it_only_touches_this_strategy_and_only_when_switched_on(tmp_path: Path) -> None:
    other, off = tmp_path / "other", tmp_path / "off"
    other.mkdir()
    off.mkdir()
    mt5 = ExitBroker(0, 14.2, best=14.2, body=-4.0)
    assert manage_portfolio_exits(ready(other, ORB), mt5=mt5, now=NOW, peaks={}) == (False, [])
    config = ready(off).model_copy(update={"demo_vwap_reversal_exit_enabled": False})
    assert manage_portfolio_exits(config, mt5=mt5, now=NOW, peaks={}) == (False, [])
    assert mt5.sent == []


@pytest.mark.parametrize(("stop", "closes"), [(3592.5, 0), (3615.0, 1)])
def test_a_runner_outlives_its_shadow_target(tmp_path: Path, stop: float, closes: int) -> None:
    config, opened = ready(tmp_path), NOW - timedelta(minutes=30)
    with closing(sqlite3.connect(config.demo_execution_db)) as db, db:
        db.execute("UPDATE submissions SET candidate_id=?", (f"fixed:{VWAP}:{opened.isoformat()}",))
    journal(config, (VWAP, opened, NOW))
    mt5 = ExitBroker(1, 16.0, best=16.0, body=1.0)
    mt5.positions[0].sl = stop
    close_finished_portfolio_positions(config, mt5=mt5, now=NOW)
    assert len(mt5.sent) == closes


def watched_since(config: Settings, start: datetime) -> None:
    table(config)
    with closing(sqlite3.connect(config.experimental_signal_db)) as db, db:
        db.execute("UPDATE shadow_watch SET since=?", (start.isoformat(),))


@pytest.mark.parametrize(("hour_utc", "offered"), [(18, 1), (19, 0), (0, 0), (1, 1)])
def test_no_new_xm_trade_from_midnight_to_six(
    tmp_path: Path, hour_utc: int, offered: int,
) -> None:
    config = mode(tmp_path, demo_portfolio_blocked_hours=(0, 1, 2, 3, 4, 5),
                  demo_portfolio_strategies=(VWAP,))
    now = NOW.replace(hour=hour_utc, minute=30)
    journal(config, (VWAP, now - timedelta(minutes=1), None))
    watched_since(config, now - timedelta(days=1))
    started = now - timedelta(hours=1)
    assert len(portfolio_demo_candidates(config, now=now, activated=started)) == offered


def test_a_trade_found_before_midnight_is_not_sent_after_it(tmp_path: Path) -> None:
    config = mode(tmp_path, demo_portfolio_blocked_hours=(0, 1, 2, 3, 4, 5),
                  demo_portfolio_strategies=(VWAP,))
    midnight = NOW.replace(hour=19, minute=0, second=0)
    journal(config, (VWAP, midnight - timedelta(seconds=20), None))
    watched_since(config, midnight - timedelta(days=1))
    for seconds, offered in ((-5, 1), (5, 0)):
        now = midnight + timedelta(seconds=seconds)
        found = portfolio_demo_candidates(config, now=now, activated=midnight - timedelta(hours=1))
        assert len(found) == offered


def structured(tmp_path: Path, strategy: str = ORB, **updates: object) -> Settings:
    return ready(tmp_path, strategy, demo_portfolio_structure_exits_enabled=True, **updates)


@pytest.mark.parametrize(("side", "low", "high", "distance"), [
    ("BUY", 3590.0, 3601.0, 10.5),  # $0.50 past the support at 3590
    ("SELL", 3590.0, 3608.0, 8.5),  # $0.50 past the resistance at 3608
    ("BUY", 3599.0, 3601.0, 4.0),  # too close, so the smallest stop is used
    ("SELL", 3590.0, 3650.0, 20.0),  # too far, so the largest stop is used
])
def test_the_stop_goes_past_support_or_resistance_and_the_target_is_one_to_one(
    tmp_path: Path, side: str, low: float, high: float, distance: float,
) -> None:
    config, mt5 = structured(tmp_path), ExitBroker(0, 0.0, best=0.0, body=1.0)
    mt5.positions.clear()
    mt5.bid, mt5.ask = (3599.8, 3600.0) if side == "BUY" else (3600.0, 3600.2)
    mt5.m5 = [{"time": CLOSED_CANDLE - 300 * i, "open": 3600.0, "close": 3600.0, "spread": 30,
               "high": high if i == 5 else 3600.1, "low": low if i == 5 else 3599.9}
              for i in range(19, -1, -1)]
    # Neither an older candle nor the one still forming may move the stop.
    mt5.m5.insert(0, {**mt5.m5[0], "time": CLOSED_CANDLE - 6000, "low": 3500.0, "high": 3700.0})
    mt5.m5.append({**mt5.m5[-1], "time": CLOSED_CANDLE + 300, "low": 3500.0, "high": 3700.0})
    sign = 1 if side == "BUY" else -1
    plan = {**pick(), "direction": side, "entry": 3600.0,
            "stop_loss": 3600.0 - sign * 15, "take_profit": 3600.0 + sign * 22.5}
    [item] = apply_structure_levels(config, [plan], mt5=mt5)
    assert item["stop_loss"] == pytest.approx(3600.0 - sign * distance)
    assert item["take_profit"] == pytest.approx(3600.0 + sign * distance)
    attempt_demo_execution(config, [item], mt5=mt5, now=NOW)
    [order] = mt5.sent
    assert (order["sl"], order["tp"]) == (item["stop_loss"], item["take_profit"])
    off = config.model_copy(update={"demo_portfolio_structure_exits_enabled": False})
    assert apply_structure_levels(off, [plan], mt5=mt5) == [plan]


def test_without_enough_candles_it_refuses_to_guess_a_stop(tmp_path: Path) -> None:
    mt5 = ExitBroker(0, 0.0, best=0.0, body=1.0)
    with pytest.raises(ValueError, match="not enough closed M5 candles"):
        apply_structure_levels(structured(tmp_path), [pick()], mt5=mt5)


def m1_structure(mt5: ExitBroker, side: int, lock: float) -> None:
    """Closed M1 bars whose buffered swing locks exactly ``lock`` dollars."""
    sign = 1 if side == 0 else -1
    boundary = ENTRY + sign * (lock + 0.3)  # current spread is the larger buffer
    mt5.m1 = [
        {
            "time": CLOCK - (16 - index) * 60,
            "open": boundary + sign * 0.25,
            "high": boundary + (0.5 if sign == 1 else 0.0),
            "low": boundary - (0.0 if sign == 1 else 0.5),
            "close": boundary + sign * 0.25,
            "spread": 30,
        }
        for index in range(1, 16)
    ]


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("strategy", [ORB, TREND, VWAP])
def test_after_five_dollars_every_strategy_uses_the_m1_structure_trail(
    tmp_path: Path, strategy: str, side: int,
) -> None:
    config = structured(tmp_path, strategy)
    mt5, sign = ExitBroker(side, 7.2, best=7.2, body=1.0), 1 if side == 0 else -1
    m1_structure(mt5, side, 2.0)
    [step] = run(config, mt5)
    assert (step["step"], step["status"]) == ("STRUCTURE_TRAIL", "PROTECTED")
    [order] = mt5.sent
    assert (order["sl"], order["tp"]) == (
        pytest.approx(ENTRY + sign * 2.0), ENTRY + sign * 15,
    )
    mt5.positions[0].sl = order["sl"]
    mt5.sent.clear()
    assert run(config, mt5) == [] and mt5.sent == []  # only once


def price_at(mt5: ExitBroker, side: int, profit: float) -> None:
    price = ENTRY + (profit if side == 0 else -profit)
    mt5.bid, mt5.ask = (price, price + 0.3) if side == 0 else (price - 0.3, price)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("strategy", [TREND, VWAP])
def test_the_structure_trail_advances_but_never_moves_back(
    tmp_path: Path, strategy: str, side: int,
) -> None:
    config, sign = structured(tmp_path, strategy), 1 if side == 0 else -1
    mt5, peaks = ExitBroker(side, 7.2, best=7.2, body=1.0), {}
    for structure_lock, expected in zip(
        [1.0, 2.0, 3.0, 2.5, 4.0], [1.0, 2.0, 3.0, None, 4.0], strict=True,
    ):
        m1_structure(mt5, side, structure_lock)
        mt5.sent.clear()
        manage_portfolio_exits(config, mt5=mt5, now=NOW, peaks=peaks)
        if expected is None:
            assert mt5.sent == [], structure_lock
            continue
        [order] = mt5.sent
        assert order["sl"] == pytest.approx(ENTRY + sign * expected)
        assert order["tp"] == ENTRY + sign * 15
        mt5.positions[0].sl = order["sl"]


@pytest.mark.parametrize(
    ("profit", "expected"), [(6.2, 2.0), (2.4, 2.0), (1.9, None), (-2.0, None)],
)
def test_structure_trail_is_only_sent_while_the_market_can_accept_it(
    tmp_path: Path, profit: float, expected: float | None,
) -> None:
    mt5 = ExitBroker(0, profit, best=8.0, body=1.0)  # $8 was seen, but SL is still the first one
    m1_structure(mt5, 0, 2.0)
    manage_portfolio_exits(structured(tmp_path, TREND), mt5=mt5, now=NOW, peaks={901: 8.0})
    assert [order["sl"] for order in mt5.sent] == (
        [] if expected is None else [pytest.approx(ENTRY + expected)]
    )


def test_structure_trail_waits_when_closed_m1_history_is_incomplete(tmp_path: Path) -> None:
    mt5 = ExitBroker(0, 7.2, best=7.2, body=1.0)
    assert run(structured(tmp_path, TREND), mt5) == []


@pytest.mark.parametrize(("profit", "reward"), [(4.9, 15.0), (3.5, 4.0)])
def test_it_does_not_lock_early_or_on_a_small_target(
    tmp_path: Path, profit: float, reward: float,
) -> None:
    mt5 = ExitBroker(0, profit, best=profit, body=1.0, reward=reward)
    assert run(structured(tmp_path), mt5) == [] and mt5.sent == []


def test_ema_vwap_still_runs_to_one_to_two_after_the_first_lock(tmp_path: Path) -> None:
    config, mt5 = structured(tmp_path, VWAP), ExitBroker(0, 14.2, best=14.2, body=1.0)
    mt5.positions[0].sl = ENTRY + 4
    [step] = run(config, mt5)
    assert step["step"] == "EXTENDED"
    [order] = mt5.sent
    assert (order["sl"], order["tp"]) == (ENTRY + 7.5, ENTRY + 30)
    mt5.positions[0].sl, mt5.positions[0].tp = order["sl"], order["tp"]
    mt5.sent.clear()
    assert run(config, mt5) == [] and mt5.sent == []


@pytest.mark.parametrize(("strategy", "minutes", "closes"), [
    (VWAP, 600, 0), (TREND, 119, 0), (TREND, 121, 1),
])
def test_only_the_time_limit_ends_a_copy_with_its_own_levels(
    tmp_path: Path, strategy: str, minutes: int, closes: int,
) -> None:
    config, opened = structured(tmp_path), NOW - timedelta(minutes=minutes)
    with closing(sqlite3.connect(config.demo_execution_db)) as db, db:
        db.execute("UPDATE submissions SET candidate_id=?",
                   (f"fixed:{strategy}:{opened.isoformat()}",))
    journal(config, (strategy, opened, opened + timedelta(minutes=5)))  # the shadow has ended
    mt5 = ExitBroker(1, 2.0, best=2.0, body=1.0)
    close_finished_portfolio_positions(config, mt5=mt5, now=NOW)
    assert len(mt5.sent) == closes


@pytest.mark.parametrize(("expires", "closes"), [(5, 0), (-1, 1)])
def test_a_signal_strategy_keeps_its_own_expiry(
    tmp_path: Path, expires: int, closes: int,
) -> None:
    config = structured(tmp_path)
    with closing(sqlite3.connect(config.demo_execution_db)) as db, db:
        db.execute("UPDATE submissions SET candidate_id='signal:abc'")
    with closing(sqlite3.connect(config.experimental_signal_db)) as db, db:
        db.execute("""CREATE TABLE setup_shadow_outcomes (event_id TEXT, cursor_at TEXT,
            expiry TEXT, candidate TEXT, outcome TEXT, closed_at TEXT)""")
        opened = (NOW - timedelta(hours=1)).isoformat()
        db.execute("INSERT INTO setup_shadow_outcomes VALUES ('abc',?,?,?,?,?)", (
            opened, (NOW + timedelta(minutes=expires)).isoformat(),
            json.dumps({"strategy_name": ORB, "direction": "SELL", "detection_timestamp": opened}),
            json.dumps({"entry_at": opened, "entry_price": 3600, "stop": 3610, "target": 3585,
                        "status": "SL", "pnl": -10}), opened))
    mt5 = ExitBroker(1, 2.0, best=2.0, body=1.0)
    close_finished_portfolio_positions(config, mt5=mt5, now=NOW)
    assert len(mt5.sent) == closes

@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize(("drift", "distance", "failure"), [
    (0.01, 10.0, None),
    (0.45, 20.0, "portfolio quote exceeds structure stop cap"),
    (0.0, 20.0, None),
    (-0.2, 10.0, None),
])
def test_portfolio_checks_the_order_quote_before_reserving(
    tmp_path: Path, side: str, drift: float, distance: float, failure: str | None,
) -> None:
    config = structured(tmp_path)
    broker = ExitBroker(0, 0.0, best=0.0, body=1.0)
    broker.positions.clear()
    sign = 1 if side == "BUY" else -1
    price = ENTRY + sign * drift
    broker.bid, broker.ask = (price - 0.2, price) if sign == 1 else (price, price + 0.2)
    plan = {**pick(), "direction": side, "entry": ENTRY, "reward_risk": 1.0,
            "stop_loss": ENTRY - sign * distance, "take_profit": ENTRY + sign * distance}
    result = attempt_demo_execution(config, [plan], mt5=broker, now=NOW)
    if failure:
        assert result.details["skip_reasons"] == {failure: 1}
        assert not broker.sent
        # A safe retry must still be possible for the same event.
        broker.bid, broker.ask = (3599.8, ENTRY) if sign == 1 else (ENTRY, 3600.2)
        result = attempt_demo_execution(config, [plan], mt5=broker, now=NOW)
    assert result.status == "FILLED"
    [order] = broker.sent
    assert (order["sl"], order["tp"]) == (plan["stop_loss"], plan["take_profit"])
    assert result.details["quote_below_one_to_one"] is (drift > 0 and failure is None)
    assert result.details["quoted_stop_distance"] <= 20.0
