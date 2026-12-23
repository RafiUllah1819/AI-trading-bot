import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from goldbot.experimental.ema915_trend import EMA915_TREND_1R_BE5
from goldbot.experimental.focused_trade_history import (
    EMA20_PULLBACK,
    EMA_BREAKOUT_5,
    EMA_RETEST_5,
    PORTFOLIO_BE075_SETUPS,
    TREND,
    VWAP,
    _intraday_results,
    _limited_view,
    _period_quality,
    _recent_trades,
    read_focused_trade_history,
)


def test_ema915_trend_history_keeps_all_days_and_breakeven_details(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    started = datetime(2026, 12, 16, 10, tzinfo=UTC)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE ema915_trend_shadow_start (
            symbol TEXT PRIMARY KEY, started TEXT NOT NULL
        )""")
        db.execute("INSERT INTO ema915_trend_shadow_start VALUES (?,?)", (
            "GOLD", started.isoformat(),
        ))
        db.execute("""CREATE TABLE forward_exits (
            symbol TEXT, strategy TEXT, variant TEXT, opened TEXT, side TEXT,
            entry REAL, stop REAL, target REAL, pnl REAL, closed TEXT, reason TEXT,
            recovered INTEGER, initial_stop REAL, breakeven_trigger_r REAL,
            breakeven_armed INTEGER
        )""")
        db.execute("INSERT INTO forward_exits VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            "GOLD", EMA915_TREND_1R_BE5, "fixed", "2026-12-16T20:00:00+00:00",
            "SELL", 3700, 3699.9, 3690, -0.2, "2026-12-16T21:00:00+00:00",
            "BREAKEVEN", 0, 3710, 0.5, 1,
        ))

    report = read_focused_trade_history(
        path, "GOLD", datetime(2026, 12, 19, 12, tzinfo=UTC),
    )
    assert report["ema915_trend_started_at"] == started.isoformat()
    day = report["strategies"][EMA915_TREND_1R_BE5]["days"]["2026-12-17"]
    assert day["trades"] == day["losses"] == 1
    [trade] = day["fills"]
    assert trade["initial_stop"] == 3710
    assert trade["breakeven_armed"] == 1
    assert trade["status"] == "BREAKEVEN"


def test_focused_history_keeps_all_recent_fills_and_groups_by_local_close(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    yesterday_start = datetime(2026, 12, 10, 19, tzinfo=UTC)
    now = datetime(2026, 12, 12, 8, tzinfo=UTC)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE forward_exits (
            symbol TEXT, strategy TEXT, variant TEXT, opened TEXT, side TEXT,
            entry REAL, stop REAL, target REAL, pnl REAL, closed TEXT, reason TEXT
        )""")
        records = []
        for i in range(14):
            closed = yesterday_start + timedelta(minutes=i)
            records.append(("GOLD", TREND, "fixed", (closed - timedelta(minutes=10)).isoformat(),
                            "BUY", 100, 85, 115, 15, closed.isoformat(), "TP"))
        records.extend([
            ("GOLD", TREND, "baseline", yesterday_start.isoformat(),
             "BUY", 100, 85, 115, -30, yesterday_start.isoformat(), "SL"),
            ("GOLD", VWAP, "fixed", "2026-12-11T18:58:00+00:00",
             "SELL", 100, 115, 85, -15, "2026-12-11T19:00:00+00:00", "SL"),
            ("GOLD", VWAP, "fixed", "2026-12-10T18:57:00+00:00",
             "SELL", 100, 115, 85, 15, "2026-12-10T18:59:00+00:00", "TP"),
            ("GOLD", VWAP, "fixed", "2026-12-12T04:00:00+00:00",
             "BUY", 100, 85, 115, None, None, None),
            ("GOLD", VWAP, "fixed", "2026-11-20T07:00:00+00:00",
             "BUY", 100, 85, 115, 15, "2026-11-20T09:00:00+00:00", "TP"),
            ("GOLD", VWAP, "fixed", "2026-11-10T07:00:00+00:00",
             "BUY", 100, 85, 115, 15, "2026-11-10T09:00:00+00:00", "TP"),
        ])
        db.executemany("INSERT INTO forward_exits VALUES (?,?,?,?,?,?,?,?,?,?,?)", records)
        db.execute("""CREATE TABLE setup_shadow_outcomes (
            event_id TEXT PRIMARY KEY, candidate TEXT, outcome TEXT, closed_at TEXT
        )""")
        closed = yesterday_start.isoformat()
        outcome = {
            "entry": 100, "stop": 85, "target": 115, "direction": "BUY",
            "tolerance": 1, "max_spread": 0.8, "expiry": closed, "signal_at": closed,
            "volume": 0.01, "tick_size": 0.01, "tick_value_profit": 1, "tick_value_loss": 1,
            "currency": "USD", "status": "TP", "entry_at": closed, "entry_price": 100,
            "closed_at": closed, "pnl": 8,
        }
        db.executemany("INSERT INTO setup_shadow_outcomes VALUES (?, ?, ?, ?)", [
            ("focused", json.dumps({"strategy_name": "m5_ema_crossover"}),
             json.dumps(outcome), closed),
            ("experimental", json.dumps({"strategy_name": "m15_ema_pullback"}),
             json.dumps({**outcome, "status": "SL", "pnl": -4}), closed),
            ("separate", json.dumps({"strategy_name": EMA20_PULLBACK}),
             json.dumps({**outcome, "status": "SL", "pnl": -6}), closed),
            ("unfilled", json.dumps({"strategy_name": EMA20_PULLBACK}),
             json.dumps({**outcome, "entry_at": None, "pnl": None}), closed),
        ])

    report = read_focused_trade_history(path, "GOLD", now)
    assert len(report["dates"]) == 15
    assert report["dates"][:2] == ["2026-12-12", "2026-12-11"]
    assert report["dates"][-1] == "2026-11-28"
    prior = report["strategies"][TREND]["days"]["2026-12-11"]
    assert prior["trades"] == prior["wins"] == len(prior["fills"]) == 14
    assert prior["net_pnl"] == prior["gross_profit"] == 210
    windows = report["strategies"][TREND]["entry_windows"]
    assert windows["21"]["trades"] == 10
    assert windows["0"]["trades"] == 4
    assert windows["21"]["net_pnl"] == 150
    vwap = report["strategies"][VWAP]
    assert vwap["days"]["2026-12-12"]["gross_loss"] == -15
    assert vwap["days"]["2026-12-10"]["net_pnl"] == 15
    assert vwap["days"]["2026-12-10"]["fills"] == []
    assert len(vwap["open_trades"]) == 1
    assert vwap["entry_windows"]["21"]["net_pnl"] == 0
    assert sum(row["trades"] for row in vwap["entry_windows"].values()) == 2
    combined = report["combined_days"]
    assert combined["2026-12-11"] == {
        "trades": 16, "wins": 15, "losses": 1,
        "gross_profit": 218, "gross_loss": -4, "net_pnl": 214,
    }
    assert combined["2026-12-12"]["net_pnl"] == -15
    assert combined["2026-12-10"]["net_pnl"] == 15
    assert "2026-11-20" not in combined
    assert report["entry_hours"][12]["net_pnl"] == 15
    assert report["entry_hours"][12]["trades"] == 1
    assert report["entry_hours"][23]["gross_loss"] == -15
    assert report["combined_intraday"] == {
        "peak_pnl": 0, "peak_at": None, "below_peak": 15,
        "strategies": [{"strategy": VWAP, "trades": 1, "net_pnl": -15, "since_peak": -15}],
    }
    separate = report["strategies"][EMA20_PULLBACK]["days"]["2026-12-11"]
    assert separate["trades"] == separate["losses"] == 1
    assert separate["net_pnl"] == -6


def test_focused_ema_journals_separate_breakout_and_retest(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    now = datetime(2026, 12, 12, 8, tzinfo=UTC)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE ema_wick_state (symbol TEXT)")
        db.execute("""CREATE TABLE ema_wick_shadow_trade (
            symbol TEXT, setup_type TEXT, opened_at TEXT, side TEXT, status TEXT,
            entry REAL, target REAL, stop REAL, pnl REAL, closed_at TEXT, peak REAL, trough REAL
        )""")
        db.executemany("""INSERT INTO ema_wick_shadow_trade VALUES (
            ?, ?, '2026-12-11T04:00:00+00:00', 'BUY', ?,
            3650, ?, 3642, ?, '2026-12-11T04:15:00+00:00', ?, ?
        )""", [
            ("GOLD/M5/swing/5", "Breakout", "TP", 3655, 5, 5, -0.55),
            ("GOLD/M5/swing/5", "EMA Retest", "SL", 3655, -8, 2.25, -8),
            ("GOLD/M5/swing/4", "Breakout", "TP", 3654, 4, 4, 0),
            ("GOLD/M3/swing/5", "Breakout", "TP", 3655, 5, 5, 0),
        ])

    report = read_focused_trade_history(path, "GOLD", now)
    journals = report["strategies"]
    breakout = journals[EMA_BREAKOUT_5]["days"]["2026-12-11"]
    retest = journals[EMA_RETEST_5]["days"]["2026-12-11"]
    assert breakout["trades"] == retest["trades"] == 1
    assert breakout["net_pnl"] == 5
    assert retest["net_pnl"] == -8
    assert breakout["fills"][0]["target"] == 3655
    assert breakout["fills"][0]["stop"] == 3642
    assert breakout["fills"][0]["peak"] == 5
    assert breakout["fills"][0]["trough"] == -0.55
    assert retest["fills"][0]["peak"] == 2.25
    assert retest["fills"][0]["trough"] == -8
    assert journals[EMA_BREAKOUT_5]["profit_hits"] == {2: 1, 4: 1, 5: 1}
    assert journals[EMA_RETEST_5]["profit_hits"] == {2: 1, 4: 0, 5: 0}
    assert report["combined_days"]["2026-12-11"]["net_pnl"] == -3


def test_entry_hour_trial_groups_by_entry_and_books_pnl_on_close(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE setup_shadow_outcomes (
            event_id TEXT, candidate TEXT, outcome TEXT, closed_at TEXT
        )""")
        cases = [
            ("2026-12-15T18:30:00+00:00", "2026-12-16T00:00:00+00:00", 100),
            ("2026-12-16T07:00:00+00:00", "2026-12-16T08:00:00+00:00", 15),
            ("2026-12-16T09:00:00+00:00", "2026-12-16T10:00:00+00:00", -10),
            ("2026-12-16T16:59:00+00:00", "2026-12-17T00:00:00+00:00", -4),
            ("2026-12-16T17:00:00+00:00", "2026-12-17T00:00:00+00:00", 7),
        ]
        db.executemany("INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?)", [
            (str(i), json.dumps({"strategy_name": "experimental"}),
             json.dumps({"entry_at": opened, "pnl": pnl}), closed)
            for i, (opened, closed, pnl) in enumerate(cases)
        ])
    now = datetime(2026, 12, 17, 1, tzinfo=UTC)
    groups = read_focused_trade_history(path, "GOLD", now)["entry_hour_trial"]["groups"]
    assert groups["selected"]["total"]["net_pnl"] == 11
    assert groups["selected"]["today"]["net_pnl"] == -4
    assert groups["remaining"]["total"]["net_pnl"] == -3
    assert groups["remaining"]["today"]["net_pnl"] == 7


def test_intraday_peak_groups_simultaneous_closes_and_tracks_giveback() -> None:
    start = datetime(2026, 12, 11, 5, tzinfo=UTC)
    r = _intraday_results({
        start + timedelta(minutes=3): [(TREND, 15, False), (VWAP, -20, False)],
        start: [(TREND, 8, False)],
        start + timedelta(minutes=4): [(TREND, -4, False)],
    })
    assert r["peak_pnl"] == 8 and r["peak_at"] == start.isoformat()
    assert r["below_peak"] == 9
    assert r["strategies"] == [
        {"strategy": VWAP, "trades": 1, "net_pnl": -20, "since_peak": -20},
        {"strategy": TREND, "trades": 3, "net_pnl": 19, "since_peak": 11},
    ]


def test_combined_totals_count_identical_trades_once(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    opened, closed = "2026-12-16T07:00:00+00:00", "2026-12-16T08:00:00+00:00"
    base = {
        "entry": 100, "stop": 85, "target": 115, "direction": "BUY", "tolerance": 1,
        "max_spread": 0.8, "expiry": closed, "signal_at": opened, "volume": 0.01,
        "tick_size": 0.01, "tick_value_profit": 1, "tick_value_loss": 1, "currency": "USD",
        "status": "SL", "entry_at": opened, "entry_price": 100.0, "closed_at": closed, "pnl": -10,
    }
    m15, m30 = "m15_momentum_optional_h1", "m30_weighted_momentum_research"
    later = "2026-12-16T08:30:00+00:00"
    rows = [
        (m15, base, closed),
        (m30, {**base, "stop": 80}, closed),  # same fill and exit: a copy despite another stop
        ("other_exit", {**base, "pnl": -14}, later),
        ("other_side", {**base, "direction": "SELL", "pnl": 10}, closed),
        ("other_price", {**base, "entry_price": 101.0}, closed),
        ("other_entry", {**base, "entry_at": "2026-12-16T07:00:01+00:00"}, closed),
        # Without a recorded fill price there is no proof of a copy, so both count.
        ("unknown_a", {**base, "entry_price": None, "pnl": -1}, closed),
        ("unknown_b", {**base, "entry_price": None, "pnl": -1}, closed),
    ]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE setup_shadow_outcomes (
            event_id TEXT, candidate TEXT, outcome TEXT, closed_at TEXT
        )""")
        db.executemany("INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?)", [
            (str(i), json.dumps({"strategy_name": name}), json.dumps(outcome), at)
            for i, (name, outcome, at) in enumerate(rows)
        ])
    report = read_focused_trade_history(path, "GOLD", datetime(2026, 12, 16, 9, tzinfo=UTC))

    total = report["combined_days"]["2026-12-16"]
    assert (total["trades"], total["net_pnl"]) == (7, -36)
    assert report["combined_repeats"] == {"2026-12-16": 1}
    assert report["entry_hours"][12] == total
    assert report["entry_hour_trial"]["groups"]["selected"]["total"] == total
    intraday = report["combined_intraday"]
    assert intraday["below_peak"] - intraday["peak_pnl"] == 36
    by_strategy = {row["strategy"]: row["net_pnl"] for row in intraday["strategies"]}
    assert by_strategy[m15] == by_strategy[m30] == -10
    for name in (m15, m30):
        assert report["strategies"][name]["days"]["2026-12-16"]["net_pnl"] == -10


def test_two_trade_limit_marks_extras_and_counts_a_shared_trade_once(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"

    def outcome(opened: str, closed: str | None, price: float, pnl: float | None) -> dict:
        return {
            "entry": price, "stop": price - 15, "target": price + 15, "direction": "BUY",
            "tolerance": 1, "max_spread": 0.8, "expiry": "2026-12-16T12:00:00+00:00",
            "signal_at": opened, "volume": 0.01, "tick_size": 0.01, "tick_value_profit": 1,
            "tick_value_loss": 1, "currency": "USD", "status": "TP" if closed else "OPEN",
            "entry_at": opened, "entry_price": price, "closed_at": closed, "pnl": pnl,
        }

    def at(clock: str) -> str:
        return f"2026-12-16T{clock}:00+00:00"

    m15, m30 = "m15_momentum_optional_h1", "m30_weighted_momentum_research"
    rows = [
        (m15, outcome(at("06:00"), at("08:00"), 100, 10)),
        (m15, outcome(at("06:15"), at("09:00"), 101, 7)),
        (m15, outcome(at("06:30"), at("07:00"), 102, 99)),  # a third while two are open
        (m15, outcome(at("08:00"), None, 103, None)),  # allowed: the first has just closed
        (m30, outcome(at("06:00"), at("08:00"), 100, 10)),  # the same trade as the first
        ("m5_ema_pullback", outcome(at("06:00"), at("08:00"), 90, 50)),  # tracked separately
    ]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE setup_shadow_outcomes (
            event_id TEXT, candidate TEXT, outcome TEXT, closed_at TEXT
        )""")
        db.executemany("INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?)", [
            (str(i), json.dumps({"strategy_name": name}), json.dumps(trade), trade["closed_at"])
            for i, (name, trade) in enumerate(rows)
        ])
    report = read_focused_trade_history(path, "GOLD", datetime(2026, 12, 16, 10, tzinfo=UTC))

    assert report["limited_days"] == {"2026-12-16": {"trades": 2, "net_pnl": 17.0}}
    momentum = report["strategies"][m15]
    assert momentum["limited"]["today"] == {"trades": 2, "net_pnl": 17, "wins": 2, "losses": 0}
    assert momentum["limited"]["period"] == {
        "trades": 2, "net_pnl": 17, "wins": 2, "losses": 0, "profit_factor": None,
        "max_drop": 0.0, "best_day": 17.0,
    }
    assert [trade["id"] for trade in momentum["limited"]["open_trades"]] == ["3"]
    fills = momentum["days"]["2026-12-16"]["fills"]
    assert {trade["id"]: trade["extra"] for trade in fills} == {"0": False, "1": False, "2": True}
    assert momentum["days"]["2026-12-16"]["net_pnl"] == 116  # the full record is untouched


def test_period_quality_follows_closing_order_across_days() -> None:
    closed = [
        {"closed_at": f"2026-12-{day:02d}T{hour:02d}:00:00+00:00", "pnl": pnl}
        # 20:00 UTC on the 14th is already the 15th in Pakistan.
        for day, hour, pnl in [(15, 9, -12.0), (14, 8, 10.0), (14, 20, -5.0), (16, 9, 20.0)]
    ]
    assert _period_quality(closed) == {
        "wins": 2, "losses": 2, "profit_factor": 1.76, "max_drop": 17.0, "best_day": 20.0,
    }
    assert _period_quality([])["best_day"] is None


def test_recent_trades_lists_every_strategy_once_newest_first() -> None:
    def trade(opened: int, closed: int | None, pnl: float | None = 1.0) -> dict[str, object]:
        at = datetime(2026, 12, 18, 10, tzinfo=UTC)
        return {
            "side": "BUY", "entry": 100, "stop": 95, "target": 105, "pnl": pnl, "status": "TP",
            "opened_at": (at + timedelta(minutes=opened)).isoformat(),
            "closed_at": (at + timedelta(minutes=closed)).isoformat() if closed else None,
            "peak": 3,
        }

    dates = ["2026-12-18"]
    recorded = {
        TREND: [trade(0, 60), trade(1, 30), trade(2, 40), trade(70, None, None)],
        VWAP: [trade(5, 45)],
        EMA_RETEST_5: [trade(5, 50)],
        next(iter(PORTFOLIO_BE075_SETUPS)): [trade(5, 55)],
    }
    views = {key: _limited_view(trades, dates) for key, trades in recorded.items()}
    # The third trade came while two were open, and the fourth is still open.
    assert [(row["strategy"], row["closed_at"][11:16]) for row in _recent_trades(recorded)] == [
        (TREND, "11:00"), (VWAP, "10:45"), (TREND, "10:30"),
    ]
    assert "peak" not in _recent_trades(recorded)[0]
    assert views[TREND]["last_trade"]["closed_at"] is None
    assert views[VWAP]["last_trade"]["closed_at"].endswith("10:45:00+00:00")
    assert _limited_view([], dates)["last_trade"] is None
