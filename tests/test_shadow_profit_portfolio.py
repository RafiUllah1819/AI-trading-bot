import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from goldbot.config import Settings
from goldbot.domain import SymbolSpec
from goldbot.execution.portfolio_demo import portfolio_demo_candidates
from goldbot.experimental.ema915_trend import EMA915_TREND_1R_BE5
from goldbot.experimental.forward_exits import TREND, VWAP
from goldbot.experimental.shadow_profit_portfolio import (
    _sources,
    advance_shadow_profit_portfolio,
    read_shadow_profit_portfolio,
)


def test_ema915_trend_is_available_only_to_practice_portfolio(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE forward_exits (
            symbol TEXT, strategy TEXT, variant TEXT, side TEXT, opened TEXT, entry REAL,
            stop REAL, target REAL, closed TEXT, pnl REAL, reason TEXT, recovered INTEGER
        )""")
        db.execute(
            "INSERT INTO forward_exits VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            ("GOLD", EMA915_TREND_1R_BE5, "fixed", "BUY",
             datetime(2026, 12, 19, tzinfo=UTC).isoformat(), 3700, 3690, 3710,
             None, None, None, 0),
        )
        practice_query, practice_args = _sources(db, "GOLD", practice=True)
        xm_query, xm_args = _sources(db, "GOLD", practice=False)
        practice = db.execute(practice_query, practice_args).fetchall()
        xm = db.execute(xm_query, xm_args).fetchall()
    assert [row["strategy"] for row in practice] == [EMA915_TREND_1R_BE5]
    assert xm == []


def test_shadow_profit_portfolio_arms_then_latches_pause_until_pkt_midnight(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    start = datetime(2026, 12, 14, 18, 40, tzinfo=UTC)
    minute = timedelta(minutes=1)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE forward_exits (
            symbol TEXT, strategy TEXT, variant TEXT, side TEXT, opened TEXT, entry REAL,
            stop REAL, target REAL, closed TEXT, pnl REAL, reason TEXT
        )""")
        db.executemany("INSERT INTO forward_exits VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
            ("GOLD", TREND, "fixed", "BUY", (start - 2 * minute).isoformat(),
             100, 90, 110, (start - minute).isoformat(), 300, "TP"),
            ("GOLD", TREND, "fixed", "BUY", (start + 2 * minute).isoformat(),
             100, 90, 110, (start + 3 * minute).isoformat(), 300, "TP"),
            ("GOLD", VWAP, "fixed", "SELL", (start + 4 * minute).isoformat(),
             100, 110, 90, (start + 6 * minute).isoformat(), -50, "SL"),
            ("GOLD", TREND, "fixed", "BUY", (start + 5 * minute).isoformat(),
             100, 90, 110, (start + 8 * minute).isoformat(), 10, "TP"),
            ("GOLD", TREND, "fixed", "BUY", (start + 6 * minute).isoformat(),
             100, 90, 110, (start + 7 * minute).isoformat(), -50, "SL"),
            ("GOLD", TREND, "fixed", "BUY", (start + 8 * minute).isoformat(),
             100, 90, 110, (start + 9 * minute).isoformat(), 10, "TP"),
            ("GOLD", TREND, "fixed", "BUY", (start + 20 * minute).isoformat(),
             100, 90, 110, (start + 21 * minute).isoformat(), 10, "TP"),
        ])

    def snapshot(now: datetime) -> dict[str, Any]:
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            state = read_shadow_profit_portfolio(db, "GOLD", now)
            assert state is not None
            return state

    advance_shadow_profit_portfolio(path, "GOLD", start)
    assert snapshot(start)["trades"] == []
    before_stop = start + 6 * minute
    advance_shadow_profit_portfolio(path, "GOLD", before_stop)
    s = snapshot(before_stop)
    assert s["net_pnl"] == 300 and s["armed_at"] and not s["paused_at"]
    assert [t["status"] for t in s["trades"]] == ["OPEN", "TP"]
    assert s["trades"][0]["stop"] == 110 and s["trades"][0]["target"] == 90

    between_thresholds = start + 7 * minute
    advance_shadow_profit_portfolio(path, "GOLD", between_thresholds)
    s = snapshot(between_thresholds)
    assert s["net_pnl"] == 250 and s["paused_at"] is None

    paused = start + 10 * minute
    for _ in range(2):
        advance_shadow_profit_portfolio(path, "GOLD", paused)
    s = snapshot(paused)
    assert s["pause_profit"] == 200
    assert s["net_pnl"] == 200 and s["paused_at"] == (start + 7 * minute).isoformat()
    assert [t["status"] for t in s["trades"]] == ["SL", "SL", "TP"]
    assert s["daily_target_comparison"] == {
        "target": 20,
        "stop_pnl": 300,
        "hit_at": (start + 3 * minute).isoformat(),
        "after_hit_pnl": -100,
    }

    next_day = start + 22 * minute
    advance_shadow_profit_portfolio(path, "GOLD", next_day)
    s = snapshot(next_day)
    assert s["net_pnl"] == 10 and s["armed_at"] is None and s["paused_at"] is None
    assert len(s["trades"]) == 1
    assert s["daily_target_comparison"] == {
        "target": 20, "stop_pnl": 10, "hit_at": None, "after_hit_pnl": None,
    }


def test_allowlist_admits_only_named_strategies_and_keeps_open_trade(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    start = datetime(2026, 12, 14, 18, 40, tzinfo=UTC)
    minute = timedelta(minutes=1)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE forward_exits (
            symbol TEXT, strategy TEXT, variant TEXT, side TEXT, opened TEXT, entry REAL,
            stop REAL, target REAL, closed TEXT, pnl REAL, reason TEXT
        )""")
        db.executemany("INSERT INTO forward_exits VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
            ("GOLD", TREND, "fixed", "BUY", (start + 2 * minute).isoformat(),
             100, 90, 110, (start + 3 * minute).isoformat(), 15, "TP"),
            ("GOLD", VWAP, "fixed", "SELL", (start + 5 * minute).isoformat(),
             100, 110, 90, (start + 6 * minute).isoformat(), -15, "SL"),
        ])

    advance_shadow_profit_portfolio(path, "GOLD", start, allowed_strategies=(VWAP,))
    later = start + 10 * minute
    advance_shadow_profit_portfolio(path, "GOLD", later, allowed_strategies=(VWAP,))
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT strategy, status FROM shadow_profit_trades").fetchall()
    assert rows == [(VWAP, "SL")]


def test_timeout_releases_only_shadow_slot_using_first_live_bar_after_activation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shadow.db"
    start = datetime(2026, 12, 15, 5, tzinfo=UTC)
    minute = timedelta(minutes=1)
    activated = start + 180 * minute
    original_exit = activated + 60 * minute
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE forward_exits (
            symbol TEXT, strategy TEXT, variant TEXT, side TEXT, opened TEXT, entry REAL,
            stop REAL, target REAL, closed TEXT, pnl REAL, reason TEXT
        )""")
        db.executemany("INSERT INTO forward_exits VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
            ("GOLD", TREND, "fixed", "BUY", (start + 2 * minute).isoformat(),
             100, 85, 115, original_exit.isoformat(), 15, "TP"),
            ("GOLD", VWAP, "fixed", "SELL", (activated + minute).isoformat(),
             100, 110, 92, (activated + 2 * minute).isoformat(), 8, "TP"),
        ])
    advance_shadow_profit_portfolio(path, "GOLD", start)
    advance_shadow_profit_portfolio(path, "GOLD", start + 10 * minute)
    m1 = pd.DataFrame({
        "time": [activated - minute, activated, activated + minute],
        "open": [99, 98, 98], "spread": [10, 10, 10],
    })
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    advance_shadow_profit_portfolio(path, "GOLD", activated, m1=m1, spec=spec)
    end = activated + 3 * minute
    advance_shadow_profit_portfolio(path, "GOLD", end, m1=m1, spec=spec)
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        r = read_shadow_profit_portfolio(db, "GOLD", end)
        assert r is not None and r["trend_timeout_minutes"] == 120
        assert r["net_pnl"] == 5.95
        next_trade, timed_trade = r["trades"]
        assert next_trade["strategy"] == VWAP and next_trade["pnl"] == 8
        assert timed_trade["status"] == "TIMED" and timed_trade["pnl"] == -2.05
        assert timed_trade["closed_at"] == activated.isoformat()
        assert db.execute(
            "SELECT closed FROM forward_exits WHERE strategy=?", (TREND,),
        ).fetchone()["closed"] == original_exit.isoformat()


START = datetime(2026, 12, 15, 19, tzinfo=UTC)
MINUTE = timedelta(minutes=1)
MOMENTUM = "m15_momentum_optional_h1"


def _put_setup(
    path: Path, event_id: str, strategy: str, *, opened: datetime | None, cursor: datetime,
    closed: datetime | None = None, pnl: float | None = None,
) -> None:
    candidate = {
        "strategy_name": strategy, "direction": "SELL", "detection_timestamp": START.isoformat(),
    }
    outcome = {
        "entry_at": opened.isoformat() if opened else None, "entry_price": 100 if opened else None,
        "stop": 110, "target": 85, "pnl": pnl, "status": "EXPIRED" if closed else "OPEN",
    }
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS setup_shadow_outcomes (
            event_id TEXT PRIMARY KEY, cursor_at TEXT, candidate TEXT, outcome TEXT, closed_at TEXT
        )""")
        db.execute("INSERT OR REPLACE INTO setup_shadow_outcomes VALUES (?,?,?,?,?)", (
            event_id, cursor.isoformat(), json.dumps(candidate), json.dumps(outcome),
            closed.isoformat() if closed else None,
        ))


def _portfolio(path: Path) -> tuple[datetime, list[tuple[str, str]]]:
    with closing(sqlite3.connect(path)) as db:
        cursor = db.execute("SELECT cursor_at FROM shadow_profit_state").fetchone()[0]
        trades = db.execute(
            "SELECT source_id, status FROM shadow_profit_trades ORDER BY julianday(opened_at)",
        ).fetchall()
    return datetime.fromisoformat(cursor), trades


def test_outage_catch_up_keeps_trades_opened_after_the_stale_open_trade(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    advance_shadow_profit_portfolio(path, "GOLD", START)
    _put_setup(path, "first", MOMENTUM, opened=START + MINUTE, cursor=START + 5 * MINUTE)
    advance_shadow_profit_portfolio(path, "GOLD", START + 5 * MINUTE)
    assert _portfolio(path)[1] == [("signal:first", "OPEN")]

    # The monitor returns ten hours later. Another trade ran after the first one had ended, but
    # the setup journal has only replayed the first hour, so the first still looks open.
    resumed = START + timedelta(hours=10)
    _put_setup(path, "second", MOMENTUM, opened=START + timedelta(hours=5),
               cursor=resumed, closed=START + timedelta(hours=6), pnl=-15)
    stale = START + timedelta(hours=1)
    _put_setup(path, "first", MOMENTUM, opened=START + MINUTE, cursor=stale)
    advance_shadow_profit_portfolio(path, "GOLD", resumed)
    assert _portfolio(path) == (stale, [("signal:first", "OPEN")])

    _put_setup(path, "first", MOMENTUM, opened=START + MINUTE, cursor=resumed,
               closed=START + timedelta(hours=4), pnl=12)
    advance_shadow_profit_portfolio(path, "GOLD", resumed + 4 * MINUTE)
    cursor, trades = _portfolio(path)
    assert cursor == resumed + 3 * MINUTE
    assert trades == [("signal:first", "EXPIRED"), ("signal:second", "EXPIRED")]


def test_only_journals_that_can_supply_a_trade_hold_the_portfolio_back(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    now = START + timedelta(hours=3)
    live = now - MINUTE
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE forward_exits_cursor (symbol TEXT, started TEXT, candle TEXT)")
        db.execute("CREATE TABLE ema_wick_shadow_cursor (symbol TEXT, last_bar TEXT)")
        db.execute("INSERT INTO forward_exits_cursor VALUES ('GOLD',?,?)",
                   (START.isoformat(), (START + 40 * MINUTE).isoformat()))
        db.execute("INSERT INTO ema_wick_shadow_cursor VALUES ('GOLD/M5/swing',?)",
                   ((START + 20 * MINUTE).isoformat(),))
    _put_setup(path, "other", "m5_weighted_momentum_research", opened=None, cursor=START + MINUTE)
    _put_setup(path, "excluded", "m5_ema_pullback", opened=None, cursor=START)

    def cursor_for(*allowed: str) -> datetime:
        with closing(sqlite3.connect(path)) as db, db:
            for table in ("state", "days", "trades"):
                db.execute(f"DROP TABLE IF EXISTS shadow_profit_{table}")
        advance_shadow_profit_portfolio(path, "GOLD", START, allowed_strategies=allowed)
        advance_shadow_profit_portfolio(path, "GOLD", now, allowed_strategies=allowed)
        return _portfolio(path)[0]

    assert cursor_for(MOMENTUM) == live
    assert cursor_for("m5_weighted_momentum_research") == START + MINUTE
    assert cursor_for(TREND) == START + 40 * MINUTE
    # The next M5 bar that could book an exit ends at 00:30, so anything before that is settled.
    assert cursor_for("m5_ema_retest_5") == START + 30 * MINUTE - timedelta(microseconds=1)
    assert cursor_for() == START + MINUTE


def test_journals_that_are_up_to_date_do_not_delay_the_portfolio(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    now = START + timedelta(minutes=64, seconds=40)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE forward_exits_cursor (symbol TEXT, started TEXT, candle TEXT)")
        db.execute("CREATE TABLE ema_wick_shadow_cursor (symbol TEXT, last_bar TEXT)")
        db.execute("INSERT INTO forward_exits_cursor VALUES ('GOLD',?,?)",
                   (START.isoformat(), (START + 63 * MINUTE).isoformat()))
        db.execute("INSERT INTO ema_wick_shadow_cursor VALUES ('GOLD/M5/swing',?)",
                   ((START + 55 * MINUTE).isoformat(),))
    _put_setup(path, "waiting", MOMENTUM, opened=None, cursor=now)
    advance_shadow_profit_portfolio(path, "GOLD", START)
    advance_shadow_profit_portfolio(path, "GOLD", now)
    assert _portfolio(path)[0] == START + 63 * MINUTE


def test_thirty_minute_old_recovered_trade_is_not_sent_to_the_demo_follower(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shadow.db"
    resumed = START + timedelta(hours=10)
    advance_shadow_profit_portfolio(path, "GOLD", START)
    _put_setup(path, "late", MOMENTUM, opened=resumed - 30 * MINUTE, cursor=resumed)
    advance_shadow_profit_portfolio(path, "GOLD", resumed)
    assert _portfolio(path)[1] == [("signal:late", "OPEN")]
    settings = Settings(_env_file=None, demo_shadow_portfolio_enabled=True, symbol="GOLD",
                        experimental_signal_db=path)
    # The follower kept running through the outage. test_recovered_entries.py covers newer ones.
    assert portfolio_demo_candidates(settings, now=resumed, activated=START) == []
