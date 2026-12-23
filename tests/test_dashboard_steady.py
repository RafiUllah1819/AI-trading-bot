"""A missed MT5 reading must not blank the dashboard, and old readings must not stay for long."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from test_portfolio_demo_mode import PORTFOLIO_DEMO_SWITCH, mode

from goldbot.api import main
from goldbot.data.mt5_gateway import MT5UnavailableError


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(main, "monotonic", lambda: clock.now)
    monkeypatch.setattr(main, "_held", {})
    monkeypatch.setattr(main, "_cache_value", None)
    monkeypatch.setattr(main, "_cache_time", 0.0)
    return clock


def test_a_missing_value_is_filled_for_one_minute_only(clean: SimpleNamespace) -> None:
    assert main._hold("a", None) is None  # nothing seen yet
    assert main._hold("a", {"n": 1}) == {"n": 1}
    clean.now += main._HOLD_SECONDS
    assert main._hold("a", None) == {"n": 1}
    assert main._hold("b", None) is None
    clean.now += 1
    assert main._hold("a", None) is None  # filling in does not make the old value newer
    assert main._hold("a", {}) == {}


def test_a_short_disconnect_does_not_reach_the_page(
    clean: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = {"live": {"connected": True}, "n": 1}
    bad = {"live": {"connected": False}, "n": 2}
    answers = MagicMock(side_effect=[bad, good, bad, bad, {**good, "n": 3}])
    monkeypatch.setattr(main, "build_overview", answers)

    def ask(after: float) -> int:
        clean.now += after
        return int(main.overview()["n"])

    assert ask(0) == 2  # never connected: say so at once
    assert ask(5) == 1
    assert ask(1) == 1  # cached, so nothing is read
    assert answers.call_count == 2
    assert ask(5) == 1  # one missed reading keeps the last page
    assert ask(60) == 2  # a real disconnect shows
    assert ask(5) == 3


def test_a_switch_shows_at_once_even_while_mt5_is_away(
    clean: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = mode(tmp_path, audit_log=tmp_path / "audit.jsonl")
    monkeypatch.setattr(main, "Settings", lambda: config)
    connected = iter([True, False])
    monkeypatch.setattr(main, "build_overview", lambda: {
        "live": {"connected": next(connected)}, "portfolio": main._portfolio_mode(config),
    })
    assert main.overview()["portfolio"] == {"on": True}
    main.switch_demo_strategies(main.DemoStrategySwitchRequest(
        strategies=[PORTFOLIO_DEMO_SWITCH], enabled=False, confirm_demo_only=True,
    ))
    assert main.overview()["portfolio"] == {"on": False}


class SharedConnection:
    """Like the MetaTrader5 module: one connection, which any request can close for all."""

    open = False

    def __init__(self, *_: Any, **__: Any) -> None: ...

    def __enter__(self) -> SharedConnection:
        SharedConnection.open = True
        return self

    def __exit__(self, *_: object) -> None:
        SharedConnection.open = False

    def read(self, *_: object) -> Any:
        for _step in range(5):
            time.sleep(0.002)
            if not SharedConnection.open:
                raise MT5UnavailableError("No IPC connection")
        raise ValueError("read to the end")

    account = bars = read


def test_the_chart_cannot_cut_off_the_account_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "ReadOnlyMT5Gateway", SharedConnection)
    config = mode(tmp_path, oanda_practice_token=None)
    seen: list[str] = []

    def chart() -> None:
        main._chart_data(config, main.Timeframe.M15, 30, main.datetime.now(main.UTC))

    def keep(work: Any) -> None:
        for _ in range(15):
            try:
                work()
            except (MT5UnavailableError, ValueError) as exc:
                seen.append(str(exc))

    threads = [threading.Thread(target=keep, args=(work,))
               for work in (chart, lambda: main._live_state(config))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == ["read to the end"] * 30


@pytest.mark.parametrize(
    "error", [MT5UnavailableError("No IPC"), sqlite3.OperationalError("locked")],
)
def test_a_missed_history_keeps_the_last_one_for_the_same_account(
    clean: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, error: Exception,
) -> None:
    """The same steps `_live_state` takes, without a terminal."""
    report = MagicMock(side_effect=[{"recent": [1]}, error, error, error])
    monkeypatch.setattr(main, "demo_strategy_history", report)

    def read(login: int) -> Any:
        history = None
        with main.suppress(MT5UnavailableError, sqlite3.Error, ValueError):
            history = main.demo_strategy_history(None, None, None, "USD")  # type: ignore[arg-type]
        return main._hold(f"history:{login}", history)

    assert read(1) == {"recent": [1]}
    assert read(1) == {"recent": [1]}
    assert read(2) is None  # never show one account's trades on another
    clean.now += 61
    assert read(1) is None
