"""A reader must never stop the monitor from saving."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from goldbot.config import Settings
from goldbot.data.sqlite_wal import allow_reads_while_saving
from goldbot.experimental import monitor


def make(path: Path) -> Path:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE saved (n INTEGER)")
        db.execute("INSERT INTO saved VALUES (1)")
    return path


def save(path: Path) -> None:
    with closing(sqlite3.connect(path, timeout=0.1)) as db, db:
        db.execute("INSERT INTO saved VALUES (2)")


def count(db: sqlite3.Connection) -> int:
    return int(db.execute("SELECT COUNT(*) FROM saved").fetchone()[0])


@pytest.mark.parametrize("query", ["", "?mode=ro"])
def test_the_monitor_can_save_while_someone_reads(tmp_path: Path, query: str) -> None:
    path = make(tmp_path / "journal.db")
    with closing(sqlite3.connect(path.as_uri() + query, uri=True)) as reader:
        reader.execute("BEGIN")
        assert count(reader) == 1
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            save(path)
    assert allow_reads_while_saving(path)
    with closing(sqlite3.connect(path.as_uri() + query, uri=True)) as reader:
        reader.execute("BEGIN")
        assert count(reader) == 1
        save(path)
        assert count(reader) == 1  # the reader keeps one consistent view
        reader.rollback()
        assert count(reader) == 2


def test_the_mode_stays_on_and_can_be_confirmed_again(tmp_path: Path) -> None:
    path = make(tmp_path / "journal.db")
    assert allow_reads_while_saving(path) and allow_reads_while_saving(path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_a_missing_database_is_not_created(tmp_path: Path) -> None:
    path = tmp_path / "none.db"
    assert allow_reads_while_saving(path) is False and not path.exists()


def test_the_monitor_keeps_running_and_retries_until_the_mode_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter([False, False, True])
    asked: list[Path] = []
    cycles: list[int] = []

    def ask(path: Path) -> bool:
        asked.append(path)
        return next(answers)

    def cycle(*args: object, **kwargs: object) -> dict[str, object]:
        cycles.append(1)
        if len(cycles) == 5:
            raise KeyboardInterrupt
        return {"monitor_error": "none"}

    monkeypatch.setattr(monitor, "allow_reads_while_saving", ask)
    monkeypatch.setattr(monitor, "run_signal_cycle", cycle)
    monkeypatch.setattr(monitor.time, "sleep", lambda seconds: None)
    settings = Settings(
        _env_file=None, experimental_signal_db=tmp_path / "journal.db", hedging_v1_enabled=False,
    )
    with pytest.raises(KeyboardInterrupt):
        monitor.monitor_forever(settings)
    assert len(cycles) == 5 and asked == [settings.experimental_signal_db] * 3
