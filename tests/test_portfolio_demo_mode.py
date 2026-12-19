"""The demo copies the one-at-a-time portfolio: its entries, its exits and its own switch."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from goldbot.api import main
from goldbot.config import Settings
from goldbot.execution import portfolio_demo
from goldbot.execution.demo import attempt_demo_execution
from goldbot.execution.multi_demo import MULTI_DEMO_RULES
from goldbot.execution.portfolio_demo import (
    PORTFOLIO_DEMO_MAGIC,
    PORTFOLIO_DEMO_PIPELINE,
    PORTFOLIO_DEMO_SWITCH,
    close_finished_portfolio_positions,
    portfolio_demo_candidates,
    protect_profitable_portfolio_positions,
    wait_for_portfolio_entry,
)
from goldbot.execution.strategy_switches import set_switches, switched_off
from tests.test_multi_demo import M15, M30, NOW, ORB, TREND, VWAP, entry, settings
from tests.test_multi_demo import Broker as MultiBroker


class Broker(MultiBroker):
    def history_deals_get(self, *_: object, **__: object) -> tuple[()]:
        return ()  # nothing closed today, so the profit giveback pause stays off


def mode(tmp_path: Path, **updates: object) -> Settings:
    return settings(tmp_path, **{
        "demo_multi_strategy_enabled": False, "demo_shadow_portfolio_enabled": True,
        "demo_magic_number": PORTFOLIO_DEMO_MAGIC, **updates,
    })


def pick(**changes: object) -> dict[str, object]:
    return {**entry("m5_weighted_momentum_research", **changes),
            "pipeline": PORTFOLIO_DEMO_PIPELINE}


def test_it_copies_a_trade_whose_target_is_smaller_than_its_stop(tmp_path: Path) -> None:
    mt5 = Broker()
    result = attempt_demo_execution(mode(tmp_path), [pick(risk=7, reward=3)], mt5=mt5, now=NOW)
    assert result.status == "FILLED"
    [order] = mt5.sent
    assert (order["magic"], order["volume"], order["sl"], order["tp"]) == (
        PORTFOLIO_DEMO_MAGIC, 0.01, 3607.0, 3597.0,
    )


def test_it_refuses_a_fill_that_spoils_the_plan(tmp_path: Path) -> None:
    late = {**pick(risk=7, reward=3), "entry": 3600.9, "stop_loss": 3607.9, "take_profit": 3597.9}
    mt5 = Broker()
    result = attempt_demo_execution(mode(tmp_path), [late], mt5=mt5, now=NOW)
    assert result.details["skip_reasons"] == {
        "live reward/risk or broker stop distance failed": 1,
    }
    assert not mt5.sent


def test_one_open_trade_is_the_limit_whoever_opened_it(tmp_path: Path) -> None:
    mt5 = Broker()
    mt5.hold(M30)
    result = attempt_demo_execution(mode(tmp_path), [pick()], mt5=mt5, now=NOW)
    assert result.reason == "maximum open XAUUSD positions reached" and not mt5.sent


def test_the_switch_stops_and_allows_new_trades(tmp_path: Path) -> None:
    config, mt5 = mode(tmp_path), Broker()
    for enabled, sent in ((False, 0), (True, 1)):
        set_switches(config.demo_execution_db, [PORTFOLIO_DEMO_SWITCH], enabled=enabled, now=NOW)
        attempt_demo_execution(config, [pick()], mt5=mt5, now=NOW)
        assert len(mt5.sent) == sent


def journal(config: Settings, *rows: tuple[str, datetime, datetime | None]) -> None:
    """Pullback entries as the signal monitor saves them: strategy, opened, closed."""
    with closing(sqlite3.connect(config.experimental_signal_db)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS forward_exits (
            symbol TEXT, strategy TEXT, opened TEXT, variant TEXT, side TEXT, entry REAL,
            stop REAL, target REAL, closed TEXT, reason TEXT, pnl REAL, recovered INTEGER)""")
        db.executemany(
            "INSERT INTO forward_exits VALUES ('GOLD',?,?,'fixed','SELL',3600,3615,3585,?,?,?,0)",
            [(name, opened.isoformat(), closed and closed.isoformat(),
              closed and "TP", closed and 15.0) for name, opened, closed in rows],
        )


@pytest.mark.parametrize("closed", [None, NOW])
def test_the_copy_closes_when_the_portfolio_trade_closes(
    tmp_path: Path, closed: datetime | None,
) -> None:
    config, mt5 = mode(tmp_path), Broker()
    opened = NOW - timedelta(minutes=5)
    source = f"fixed:{VWAP}:{opened.isoformat()}"
    attempt_demo_execution(config, [pick(event=source)], mt5=mt5, now=NOW)
    journal(config, (VWAP, opened, closed))
    for strategy, ticket, magic in (
        (M30, 1, PORTFOLIO_DEMO_MAGIC),  # the copy
        (M30, 2, PORTFOLIO_DEMO_MAGIC),  # unknown source, so it is left to its stop and target
        (M30, 3, MULTI_DEMO_RULES[M30].magic),  # another mode's trade
    ):
        mt5.hold(strategy)
        mt5.positions[-1].ticket, mt5.positions[-1].magic = ticket, magic
    mt5.sent.clear()
    results = close_finished_portfolio_positions(config, mt5=mt5, now=NOW + timedelta(seconds=5))
    assert [order["position"] for order in mt5.sent] == ([1] if closed else [])
    assert len(results) == len(mt5.sent)


@pytest.mark.parametrize(("side", "quote", "expected_stop"), [
    (0, (3607.5, 3608.0), 3600.1),
    (1, (3592.0, 3592.5), 3599.9),
])
def test_portfolio_moves_stop_past_entry_at_three_quarters_r(
    tmp_path: Path, side: int, quote: tuple[float, float], expected_stop: float,
) -> None:
    class ProtectionBroker(Broker):
        TRADE_ACTION_SLTP = 6

        def symbol_info_tick(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                bid=quote[0], ask=quote[1], time_msc=int(self.now.timestamp() * 1000),
            )

    config = mode(tmp_path).model_copy(update={"demo_portfolio_breakeven_enabled": True})
    mt5 = ProtectionBroker()
    mt5.positions.append(SimpleNamespace(
        ticket=901, magic=PORTFOLIO_DEMO_MAGIC, type=side, price_open=3600.0,
        sl=3590.0 if side == 0 else 3610.0, tp=3615.0 if side == 0 else 3585.0,
        volume=0.01, profit=7.5,
    ))
    results = protect_profitable_portfolio_positions(config, mt5=mt5, now=NOW)
    assert len(results) == 1
    assert results[0]["status"] == "PROTECTED"
    assert mt5.sent[-1]["sl"] == expected_stop
    assert mt5.sent[-1]["tp"] == mt5.positions[0].tp


def test_portfolio_does_not_move_stop_before_three_quarters_r(tmp_path: Path) -> None:
    class ProtectionBroker(Broker):
        TRADE_ACTION_SLTP = 6

        def symbol_info_tick(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                bid=3607.49, ask=3607.99, time_msc=int(self.now.timestamp() * 1000),
            )

    config = mode(tmp_path).model_copy(update={"demo_portfolio_breakeven_enabled": True})
    mt5 = ProtectionBroker()
    mt5.positions.append(SimpleNamespace(
        ticket=901, magic=PORTFOLIO_DEMO_MAGIC, type=0, price_open=3600.0,
        sl=3590.0, tp=3615.0, volume=0.01, profit=7.49,
    ))
    assert protect_profitable_portfolio_positions(config, mt5=mt5, now=NOW) == []
    assert mt5.sent == []


def test_portfolio_breakeven_is_off_unless_switched_on(tmp_path: Path) -> None:
    class ProtectionBroker(Broker):
        TRADE_ACTION_SLTP = 6

        def symbol_info_tick(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                bid=3614.0, ask=3614.5, time_msc=int(self.now.timestamp() * 1000),
            )

    config, mt5 = mode(tmp_path), ProtectionBroker()
    mt5.positions.append(SimpleNamespace(
        ticket=901, magic=PORTFOLIO_DEMO_MAGIC, type=0, price_open=3600.0,
        sl=3590.0, tp=3615.0, volume=0.01, profit=14.0,
    ))
    assert config.demo_portfolio_breakeven_enabled is False
    assert protect_profitable_portfolio_positions(config, mt5=mt5, now=NOW) == []
    assert mt5.sent == []


def test_the_dashboard_shows_and_changes_the_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = mode(tmp_path, audit_log=tmp_path / "audit.jsonl")
    monkeypatch.setattr(main, "Settings", lambda: config)
    assert main._portfolio_mode(config) == {"on": True}
    assert main._portfolio_mode(settings(tmp_path)) is None

    def post(name: str) -> None:
        main.switch_demo_strategies(main.DemoStrategySwitchRequest(
            strategies=[name], enabled=False, confirm_demo_only=True,
        ))

    post(PORTFOLIO_DEMO_SWITCH)
    assert main._portfolio_mode(config) == {"on": False}
    with pytest.raises(HTTPException):
        post(M30)
    assert switched_off(config.demo_execution_db) == {PORTFOLIO_DEMO_SWITCH}


def table(config: Settings, opened: datetime | None = None, strategy: str = VWAP) -> None:
    """The portfolio table, settled only up to three minutes ago, perhaps holding a trade."""
    with closing(sqlite3.connect(config.experimental_signal_db)) as db, db:
        db.executescript("""
            CREATE TABLE shadow_profit_state (symbol TEXT, started_at TEXT, cursor_at TEXT);
            CREATE TABLE shadow_profit_days (symbol TEXT, day TEXT, paused_at TEXT);
            CREATE TABLE shadow_profit_timeout (symbol TEXT, started_at TEXT);
            CREATE TABLE shadow_profit_trades (symbol TEXT, source_id TEXT, strategy TEXT,
                side TEXT, opened_at TEXT, entry REAL, stop REAL, target REAL, closed_at TEXT,
                recovered INTEGER);
            CREATE TABLE shadow_watch (symbol TEXT, since TEXT, polled_at TEXT,
                routine_seconds REAL);
        """)
        start = (NOW - timedelta(hours=9)).isoformat()
        db.execute("INSERT INTO shadow_watch VALUES ('GOLD',?,?,120)", (start, NOW.isoformat()))
        db.execute("INSERT INTO shadow_profit_timeout VALUES ('GOLD',?)", (start,))
        db.execute("INSERT INTO shadow_profit_state VALUES ('GOLD',?,?)",
                   (start, (NOW - timedelta(minutes=3)).isoformat()))
        if opened is not None:
            db.execute(
                "INSERT INTO shadow_profit_trades VALUES "
                "('GOLD',?,?,'SELL',?,3600,3615,3585,NULL,0)",
                (f"fixed:{strategy}:{opened.isoformat()}", strategy, opened.isoformat()))


def offered(config: Settings) -> list[str]:
    start = NOW - timedelta(hours=9)
    return [item["strategy_name"] for item in
            portfolio_demo_candidates(config, now=NOW, activated=start)]


def ago(**age: float) -> datetime:
    return NOW - timedelta(**age)


def test_an_entry_is_offered_before_the_portfolio_table_reaches_it(tmp_path: Path) -> None:
    config = mode(tmp_path)
    table(config)
    assert offered(config) == []
    journal(config, (VWAP, ago(seconds=70), None))
    assert offered(config) == [VWAP]
    only_m30 = config.model_copy(update={"demo_portfolio_strategies": (M30,)})
    assert offered(only_m30) == []


@pytest.mark.parametrize(("closed", "expected"), [
    (None, []),  # the portfolio still holds its trade
    (ago(minutes=2), [TREND]),  # it ended before the new entry
    (ago(seconds=30), []),  # it ended after the new entry, so the portfolio skips that entry
])
def test_one_trade_at_a_time_as_in_the_portfolio(
    tmp_path: Path, closed: datetime | None, expected: list[str],
) -> None:
    config, held = mode(tmp_path), ago(hours=1)
    table(config, held)
    journal(config, (VWAP, held, closed), (TREND, ago(seconds=70), None))
    assert offered(config) == expected


@pytest.mark.parametrize(("minutes", "expected"), [(119, []), (122, [VWAP])])
def test_a_trend_pullback_frees_the_portfolio_after_two_hours(
    tmp_path: Path, minutes: int, expected: list[str],
) -> None:
    config, held = mode(tmp_path), ago(minutes=minutes)
    table(config, held, TREND)
    journal(config, (TREND, held, None), (VWAP, ago(seconds=70), None))
    assert offered(config) == expected


def test_an_entry_found_late_or_before_the_start_is_not_offered(tmp_path: Path) -> None:
    config = mode(tmp_path)
    table(config)
    journal(config, (VWAP, ago(seconds=70), None))
    assert portfolio_demo_candidates(config, now=NOW, activated=ago(seconds=10)) == []
    with closing(sqlite3.connect(config.experimental_signal_db)) as db, db:
        db.execute("UPDATE shadow_watch SET since=?", (ago(seconds=60).isoformat(),))
    assert offered(config) == []


def test_waiting_stops_for_a_new_entry_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(portfolio_demo.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(portfolio_demo.time, "sleep",
                        lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(portfolio_demo, "portfolio_demo_candidates",
                        lambda *_, **__: [{"event_id": "a"}] if clock[0] >= 12 else [])
    config = mode(tmp_path)
    for seen, waited in ((set(), 15.0), ({"a"}, 60.0)):
        clock[0] = 0.0
        wait_for_portfolio_entry(config, 60, activated=NOW, seen=seen)
        assert clock[0] == waited


@pytest.mark.parametrize("answer", ["filled", "rejected", "lost connection"])
def test_repeated_attempts_send_one_event_once(tmp_path: Path, answer: str) -> None:
    class Answers(Broker):
        def order_send(self, order: dict[str, object]) -> object:
            result = super().order_send(order)
            if answer == "lost connection":
                raise ConnectionError("no reply")
            if answer == "rejected":
                return SimpleNamespace(retcode=10006, order=0, deal=0)
            return result

    config, mt5 = mode(tmp_path), Answers()
    item, moved = pick(seconds=0), {"entry": 3597.0, "stop_loss": 3612.0, "take_profit": 3574.5}
    for attempt in range(24):  # every 15 seconds for the whole six minutes it stays fresh
        mt5.now = NOW + timedelta(seconds=15 * attempt)
        # The price starts too far away, so nothing is sent, and then comes back.
        offer = {**item, **moved} if attempt < 3 else item
        attempt_demo_execution(config, [offer], mt5=mt5, now=mt5.now)
        assert len(mt5.sent) == (attempt >= 3)  # no position is reported open at any point


FOUR = (VWAP, ORB, M15, TREND)


def signals(config: Settings, *rows: tuple[str, datetime, str]) -> None:
    """Open M5, M15 and M30 entries as the signal monitor saves them: strategy, opened, side."""
    with closing(sqlite3.connect(config.experimental_signal_db)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS setup_shadow_outcomes (event_id TEXT,
            cursor_at TEXT, expiry TEXT, candidate TEXT, outcome TEXT, closed_at TEXT)""")
        for name, opened, side in rows:
            sign = 1 if side == "BUY" else -1
            db.execute("INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?,?,NULL)", (
                name, NOW.isoformat(), NOW.isoformat(),
                json.dumps({"strategy_name": name, "direction": side,
                            "detection_timestamp": opened.isoformat()}),
                json.dumps({"entry_at": opened.isoformat(), "entry_price": 3600.0, "status": "OPEN",
                            "stop": 3600 - sign * 15, "target": 3600 + sign * 22.5,
                            "recovered": False}),
            ))


@pytest.mark.parametrize("missing", range(4))
def test_the_highest_priority_wins_when_several_enter_together(
    tmp_path: Path, missing: int,
) -> None:
    config = mode(tmp_path, demo_portfolio_strategies=FOUR)
    table(config)
    present = FOUR[missing:]
    signals(config, (M30, ago(seconds=95), "SELL"),  # earliest, but shadow only
            *((name, ago(seconds=90 - i), "BUY") for i, name in enumerate((M15, ORB))
              if name in present))
    journal(config, *((name, ago(seconds=80), None) for name in (VWAP, TREND) if name in present))
    assert offered(config) == [present[0]]  # one trade, so opposite sides never go out together


def test_the_first_entry_wins_when_they_are_not_together(tmp_path: Path) -> None:
    config = mode(tmp_path, demo_portfolio_strategies=FOUR)
    table(config)
    journal(config, (TREND, ago(seconds=150), None), (VWAP, ago(seconds=85), None))
    assert offered(config) == [TREND]


def test_an_entry_confirmed_later_does_not_replace_the_one_already_sent(tmp_path: Path) -> None:
    config, mt5 = mode(tmp_path, demo_portfolio_strategies=FOUR), Broker()
    table(config)
    signals(config, (ORB, ago(seconds=40), "SELL"))
    start = ago(hours=9)
    attempt_demo_execution(
        config, portfolio_demo_candidates(config, now=NOW, activated=start), mt5=mt5, now=NOW,
    )
    journal(config, (VWAP, ago(seconds=60), None))  # higher priority, but found after the order
    later = portfolio_demo_candidates(config, now=NOW, activated=start)
    assert [item["strategy_name"] for item in later] == [ORB]
    assert attempt_demo_execution(config, later, mt5=mt5, now=NOW).status == "SKIPPED"
    with closing(sqlite3.connect(config.experimental_signal_db)) as db, db:
        db.execute("UPDATE setup_shadow_outcomes SET closed_at=?", (NOW.isoformat(),))
    assert offered(config) == []  # the later one was already open, so it is not copied either
    assert len(mt5.sent) == 1


def test_another_strategy_in_the_monitors_portfolio_does_not_block_the_four(tmp_path: Path) -> None:
    config = mode(tmp_path, demo_portfolio_strategies=FOUR)
    table(config, ago(hours=1), M30)
    signals(config, (M30, ago(hours=1), "SELL"))
    assert offered(config) == []
    journal(config, (TREND, ago(seconds=70), None))
    assert offered(config) == [TREND]
