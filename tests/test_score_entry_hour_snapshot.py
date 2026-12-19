"""The trial scorer must never hold the live shadow database while it works.

All tests use a temporary database and a fake MT5 gateway.
"""

import importlib.util
import json
import sqlite3
import sys
import tempfile
import threading
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from goldbot.config import Settings
from goldbot.domain import SymbolSpec
from goldbot.experimental.shadow_setups import ShadowSetup

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_entry_hour_trial.py"
SPEC = importlib.util.spec_from_file_location("score_entry_hour_snapshot", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
trial = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = trial
SPEC.loader.exec_module(trial)

MINUTE = timedelta(minutes=1)
NOON = datetime(2026, 12, 3, 7, tzinfo=UTC)  # 12:00 in Pakistan, inside the checked history


class FakeGateway:
    """One quote a minute, rising slowly. ``on_call`` runs inside each slow MT5 request."""

    def __init__(self) -> None:
        self.on_call: Callable[[str], None] = lambda name: None

    def __enter__(self) -> "FakeGateway":
        return self

    def __exit__(self, *error: object) -> None:
        return None

    def ticks(
        self, symbol: str, start: datetime, end: datetime, *, allow_empty: bool = False,
    ) -> pd.DataFrame:
        self.on_call("ticks")
        times = pd.date_range(max(start, NOON), min(end, NOON + timedelta(hours=4)), freq="1min")
        bid = [100.0 + i * 0.1 for i in range(len(times))]
        return pd.DataFrame({"time": times, "bid": bid, "ask": [b + 0.5 for b in bid]})

    def bars(self, symbol: str, timeframe: object, count: int) -> pd.DataFrame:
        self.on_call("bars")
        return pd.DataFrame({
            "time": pd.date_range(NOON, periods=240, freq="1min"), "open": 100.0, "spread": 50,
        })

    def symbol_spec(self, symbol: str) -> SymbolSpec:
        return SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)


def add_trade(db: sqlite3.Connection, event_id: str, minute: int) -> None:
    opened = NOON + minute * MINUTE
    entry = round(100.5 + minute * 0.1, 2)
    stamp = opened.isoformat(timespec="microseconds")
    expiry = (opened + timedelta(hours=2)).isoformat(timespec="microseconds")
    closed = (opened + 25 * MINUTE).isoformat(timespec="microseconds")
    setup = ShadowSetup(
        entry=entry, stop=entry - 7, target=entry + 2, direction="BUY", tolerance=1.0,
        max_spread=1.0, expiry=expiry, signal_at=stamp, volume=0.01, tick_size=0.01,
        tick_value_profit=1.0, tick_value_loss=1.0, currency="USD", status="TP", entry_at=stamp,
        entry_price=entry, closed_at=closed, exit_price=entry + 2, pnl=2.0,
    )
    candidate = {"strategy_name": "m15_momentum_optional_h1", "direction": "BUY",
                 "detection_timestamp": stamp}
    db.execute("INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?,?,?)", (
        event_id, closed, expiry, json.dumps(candidate), json.dumps(asdict(setup)), closed,
    ))
    db.execute("INSERT INTO experimental_signals VALUES (?,?)", (stamp, stamp))


@pytest.fixture
def live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in for the live database, with the scorer pointed at it."""
    path = tmp_path / "live" / "signals.db"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE experimental_signals (first_seen_at TEXT, last_seen_at TEXT)")
        db.execute("""CREATE TABLE setup_shadow_outcomes (
            event_id TEXT PRIMARY KEY, cursor_at TEXT, expiry TEXT, candidate TEXT, outcome TEXT,
            closed_at TEXT)""")
        db.execute("""CREATE TABLE forward_exits (
            symbol TEXT, strategy TEXT, opened TEXT, variant TEXT, side TEXT, entry REAL,
            stop REAL, target REAL, closed TEXT, reason TEXT, pnl REAL, recovered INTEGER)""")
        db.execute("""CREATE TABLE ema_wick_shadow_trade (
            symbol TEXT, setup_type TEXT, side TEXT, opened_at TEXT, structure_at TEXT, entry REAL,
            stop REAL, target REAL, closed_at TEXT, pnl REAL, status TEXT)""")
        db.execute("CREATE TABLE ema_wick_state (symbol TEXT, payload TEXT)")
        add_trade(db, "first", 5)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setattr(trial, "DB_PATH", path)
    monkeypatch.setattr(trial, "Settings", lambda: Settings(_env_file=None, symbol="GOLD"))
    monkeypatch.setattr(sys, "argv", ["score_entry_hour_trial.py", "--check-history"])
    return path


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> FakeGateway:
    fake = FakeGateway()
    monkeypatch.setattr(trial, "ReadOnlyMT5Gateway", lambda *args, **kwargs: fake)
    return fake


def write_like_the_monitor(path: Path, event_id: str, minute: int) -> None:
    with closing(sqlite3.connect(path, timeout=0.5)) as db, db:
        add_trade(db, event_id, minute)


@pytest.mark.parametrize("slow_call", ["ticks", "bars"])  # trade replay, one-position replay
def test_monitor_can_save_during_a_slow_fetch_without_changing_the_result(
    live: Path, gateway: FakeGateway, capsys: pytest.CaptureFixture[str], slow_call: str,
) -> None:
    trial.main()
    before = capsys.readouterr().out
    assert "from 1 trades over 1 days" in before
    assert "One position at a time, selected hours, no extra costs: +$2.00 from 1 trades" in before

    paused, resume = threading.Event(), threading.Event()

    def wait(name: str) -> None:
        if name == slow_call and not paused.is_set():
            paused.set()
            assert resume.wait(30)

    gateway.on_call = wait
    scorer = threading.Thread(target=trial.main, daemon=True)
    scorer.start()
    try:
        assert paused.wait(30)
        write_like_the_monitor(live, "second", 60)  # raises "database is locked" if blocked
        assert scorer.is_alive()  # the write really happened during the fetch
    finally:
        resume.set()
        scorer.join(30)
    assert not scorer.is_alive()
    assert capsys.readouterr().out == before  # the new row is not part of that run

    trial.main()
    after = capsys.readouterr().out
    assert "from 2 trades over 1 days" in after  # but it does count in the next one


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("stage", ["ticks", "bars", "portfolio"])
def test_snapshot_is_cleaned_up_when_a_run_fails_or_is_interrupted(
    live: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch, stage: str,
    error: type[BaseException],
) -> None:
    opened: list[sqlite3.Connection] = []
    take = trial.take_snapshot

    def remember(path: Path) -> sqlite3.Connection:
        opened.append(take(path))
        return opened[-1]

    def stop(*args: object, **kwargs: object) -> None:
        raise error("stopped")

    monkeypatch.setattr(trial, "take_snapshot", remember)
    if stage == "portfolio":
        monkeypatch.setattr(trial, "advance_shadow_profit_portfolio", stop)
    else:
        gateway.on_call = lambda name: stop() if name == stage else None
    with pytest.raises(error):
        trial.main()
    assert_clean(live, opened)


def test_snapshot_is_cleaned_up_after_a_successful_run(
    live: Path, gateway: FakeGateway, monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[sqlite3.Connection] = []
    take = trial.take_snapshot
    monkeypatch.setattr(
        trial, "take_snapshot", lambda path: opened.append(take(path)) or opened[-1],
    )
    trial.main()
    assert_clean(live, opened)


def assert_clean(live: Path, opened: list[sqlite3.Connection]) -> None:
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")
    assert list(Path(tempfile.gettempdir()).iterdir()) == []
    assert [item.name for item in live.parent.iterdir()] == [live.name]
    write_like_the_monitor(live, "later", 90)


def test_snapshot_failure_closes_both_connections(
    live: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[sqlite3.Connection] = []
    real = sqlite3.connect

    class Interrupted(sqlite3.Connection):
        def backup(self, *args: object, **kwargs: object) -> None:
            raise KeyboardInterrupt

    def connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        opened.append(real(*args, factory=Interrupted, **kwargs))
        return opened[-1]

    monkeypatch.setattr(trial.sqlite3, "connect", connect)
    with pytest.raises(KeyboardInterrupt):
        trial.take_snapshot(live)
    monkeypatch.undo()
    assert len(opened) == 2
    for connection in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_missing_database_is_an_error_and_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        trial.take_snapshot(missing)
    assert not missing.exists()
