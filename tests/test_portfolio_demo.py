import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from goldbot.config import Settings
from goldbot.execution.portfolio_demo import (
    PORTFOLIO_DEMO_MAGIC,
    _current_trade,
    demo_portfolio_profit_pause,
    portfolio_demo_candidates,
)


def _portfolio_source(
    db: sqlite3.Connection, event_id: str, strategy: str, opened: datetime,
    *, closed: datetime | None = None, pnl: float | None = None,
) -> None:
    candidate = {
        "strategy_name": strategy, "direction": "SELL",
        "detection_timestamp": opened.isoformat(),
    }
    outcome = {
        "entry_at": opened.isoformat(), "entry_price": 100, "stop": 110, "target": 90,
        "pnl": pnl, "status": "SL" if closed else "OPEN", "recovered": False,
    }
    db.execute(
        "INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?,?)",
        (event_id, opened.isoformat(), json.dumps(candidate), json.dumps(outcome),
         closed.isoformat() if closed else None),
    )


def _portfolio_source_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE shadow_profit_trades (
            symbol TEXT, source_id TEXT, strategy TEXT, side TEXT, opened_at TEXT,
            entry REAL, stop REAL, target REAL, closed_at TEXT, recovered INTEGER
        );
        CREATE TABLE shadow_profit_days (symbol TEXT, day TEXT, paused_at TEXT);
        CREATE TABLE setup_shadow_outcomes (
            event_id TEXT PRIMARY KEY, cursor_at TEXT, candidate TEXT, outcome TEXT,
            closed_at TEXT
        );
    """)
    return db


def test_portfolio_demo_blocks_only_configured_strategy_hours(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    now = datetime(2026, 12, 22, 4, 2, tzinfo=UTC)  # 09:02 PKT
    opened = now - timedelta(minutes=1)
    with closing(_portfolio_source_db(path)) as db, db:
        _portfolio_source(db, "weak-hour", "vwap", opened)
    activated = now - timedelta(minutes=3)
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        assert _current_trade(db, "GOLD", ("vwap",), now, activated, set()) is not None
        assert _current_trade(
            db, "GOLD", ("vwap",), now, activated, set(),
            strategy_blocked_hours={"vwap": (9,)},
        ) is None


def test_portfolio_demo_waits_after_a_loss_before_opposite_entry(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    start = datetime(2026, 12, 22, 4, tzinfo=UTC)
    now = start + timedelta(minutes=21)
    with closing(_portfolio_source_db(path)) as db, db:
        _portfolio_source(
            db, "loss", "vwap", start + timedelta(minutes=1),
            closed=start + timedelta(minutes=10), pnl=-15,
        )
        _portfolio_source(db, "reversal", "trend", start + timedelta(minutes=20))
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        selected = _current_trade(db, "GOLD", ("vwap", "trend"), now, start, set())
        assert selected is not None and selected["source_id"] == "signal:reversal"
        assert _current_trade(
            db, "GOLD", ("vwap", "trend"), now, start, set(),
            loss_cooldown_minutes=30,
        ) is None


def test_portfolio_demo_uses_the_selected_strategy_and_shadow_pause(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    now = datetime(2026, 12, 15, 10, tzinfo=UTC)
    opened = now - timedelta(minutes=1)
    s = Settings(_env_file=None, demo_shadow_portfolio_enabled=True, experimental_signal_db=path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE shadow_profit_trades (
            symbol TEXT, source_id TEXT, strategy TEXT, side TEXT, opened_at TEXT,
            entry REAL, stop REAL, target REAL, closed_at TEXT, recovered INTEGER
        )""")
        db.execute("CREATE TABLE shadow_profit_days (symbol TEXT, day TEXT, paused_at TEXT)")
        db.execute(
            "INSERT INTO shadow_profit_trades VALUES (?,?,?,?,?,?,?,?,NULL,0)",
            (s.symbol, "signal:one", "m30_weighted_momentum_research", "SELL", opened.isoformat(),
             3700, 3707, 3689.5),
        )
    assert portfolio_demo_candidates(s, now=now, activated=now) == []
    activated = now - timedelta(minutes=3)
    [selected] = portfolio_demo_candidates(s, now=now, activated=activated)
    assert selected["strategy_name"] == "m30_weighted_momentum_research"
    assert selected["event_id"] == "signal:one"
    assert selected["stop_loss"] == 3707
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO shadow_profit_days VALUES (?,?,?)",
                   (s.symbol, "2026-12-15", now.isoformat()))
    assert portfolio_demo_candidates(s, now=now, activated=activated) == []


def test_portfolio_demo_follows_only_allowlisted_strategies(tmp_path: Path) -> None:
    path = tmp_path / "shadow.db"
    now = datetime(2026, 12, 15, 10, tzinfo=UTC)
    opened = now - timedelta(minutes=1)
    activated = now - timedelta(minutes=3)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE shadow_profit_trades (
            symbol TEXT, source_id TEXT, strategy TEXT, side TEXT, opened_at TEXT,
            entry REAL, stop REAL, target REAL, closed_at TEXT, recovered INTEGER
        )""")
        db.execute("CREATE TABLE shadow_profit_days (symbol TEXT, day TEXT, paused_at TEXT)")
        db.execute(
            "INSERT INTO shadow_profit_trades VALUES (?,?,?,?,?,?,?,?,NULL,0)",
            ("GOLD", "signal:one", "m5_weighted_momentum_research", "SELL", opened.isoformat(),
             3700, 3707, 3689.5),
        )

    def settings(*allowed: str) -> Settings:
        return Settings(
            _env_file=None, demo_shadow_portfolio_enabled=True, experimental_signal_db=path,
            symbol="GOLD", demo_portfolio_strategies=allowed,
        )

    assert len(portfolio_demo_candidates(settings(), now=now, activated=activated)) == 1
    assert portfolio_demo_candidates(
        settings("m15_momentum_optional_h1"), now=now, activated=activated,
    ) == []
    [kept] = portfolio_demo_candidates(
        settings("m15_momentum_optional_h1", "m5_weighted_momentum_research"),
        now=now, activated=activated,
    )
    assert kept["strategy_name"] == "m5_weighted_momentum_research"


def test_demo_portfolio_profit_pause_counts_own_closed_positions_only() -> None:
    now = datetime(2026, 12, 15, 10, tzinfo=UTC)
    s = Settings(_env_file=None)

    def deal(pos: int, entry: int, minutes_ago: int, magic: int, profit: float) -> SimpleNamespace:
        when = now - timedelta(minutes=minutes_ago)
        return SimpleNamespace(
            position_id=pos, volume=0.01, entry=entry, ticket=pos * 2 + entry,
            time_msc=int(when.timestamp() * 1000), type=0, symbol=s.symbol,
            magic=magic, profit=profit, fee=0, commission=0, swap=0,
        )

    histories = {
        1: (deal(1, 0, 1000, PORTFOLIO_DEMO_MAGIC, 0), deal(1, 1, 6, 0, 305)),
        2: (deal(2, 0, 5, PORTFOLIO_DEMO_MAGIC, 0), deal(2, 1, 4, 0, -55)),
        3: (deal(3, 0, 3, 0, 0), deal(3, 1, 2, 0, 100)),
    }
    mt5 = SimpleNamespace(history_deals_get=lambda *args, position=None: (
        histories[position] if position is not None else tuple(v[-1] for v in histories.values())
    ))
    assert not demo_portfolio_profit_pause(mt5, s, now)
    histories[4] = (deal(4, 0, 3, PORTFOLIO_DEMO_MAGIC, 0), deal(4, 1, 2, 0, -50))
    assert demo_portfolio_profit_pause(mt5, s, now)
    del histories[4]
    assert not demo_portfolio_profit_pause(mt5, s, now)
