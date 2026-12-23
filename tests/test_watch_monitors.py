"""The monitor checker: when it restarts, when it only alerts, and when it stays quiet."""

import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

SPEC = importlib.util.spec_from_file_location(
    "watch_monitors", Path(__file__).resolve().parent.parent / "scripts" / "watch_monitors.py",
)
assert SPEC and SPEC.loader
watch: Any = importlib.util.module_from_spec(SPEC)
import sys  # noqa: E402

sys.modules["watch_monitors"] = watch
SPEC.loader.exec_module(watch)

NOON = datetime(2026, 12, 17, 7, 0, tzinfo=UTC)  # Thursday, 12:00 in Pakistan
SIGNAL, DEMO = "signal-monitor", "demo-auto-monitor"


def run(state: dict[str, Any], minute: float, *, running: bool = True, size: int | None = None,
        failing: bool = False, error: str = "") -> Any:
    seen = watch.Seen(running, int(minute * 100) if size is None else size, failing, error)
    return watch.decide(SIGNAL, state, seen, NOON + timedelta(minutes=minute))


def test_a_healthy_monitor_is_left_alone() -> None:
    state: dict[str, Any] = {}
    assert all(run(state, minute) == watch.Decision() for minute in range(60))


def test_a_stopped_monitor_is_restarted_then_reported_as_working() -> None:
    state: dict[str, Any] = {}
    run(state, 0)
    stopped = run(state, 1, running=False)
    assert stopped.restart and stopped.alert == "Signal monitor stopped. Restarting it now."
    back = run(state, 2)
    assert not back.restart and back.alert == "Signal monitor is working again."
    assert run(state, 3) == watch.Decision()


def test_it_starts_the_monitor_on_the_first_check_after_sign_in() -> None:
    assert run({}, 0, running=False, size=0).restart


def test_it_gives_up_after_three_restarts_and_tries_again_later() -> None:
    state: dict[str, Any] = {}
    results = [run(state, minute, running=False, size=0) for minute in range(6)]
    assert [result.restart for result in results] == [True, True, True, False, False, False]
    assert [result.alert is not None for result in results] == [
        True, False, False, True, False, False,
    ]
    assert run(state, 17, running=False, size=0).restart


def test_a_frozen_monitor_is_restarted_only_after_ten_quiet_minutes() -> None:
    state: dict[str, Any] = {}
    results = [run(state, minute, size=500) for minute in range(11)]
    assert [result.restart for result in results] == [False] * 10 + [True]
    assert results[-1].alert == "Signal monitor froze. Restarting it now."


def test_waking_from_sleep_does_not_look_like_a_freeze() -> None:
    state: dict[str, Any] = {}
    run(state, 0, size=500)
    assert run(state, 240, size=500) == watch.Decision()
    assert run(state, 241, size=600) == watch.Decision()


def test_repeated_errors_alert_without_a_restart() -> None:
    state: dict[str, Any] = {}
    error = "ValueError: account login is not allowlisted"
    results = [run(state, minute, failing=True, error=error) for minute in range(31)]
    assert not any(result.restart for result in results)
    assert [minute for minute, result in enumerate(results) if result.alert] == [0, 30]
    assert "not allowlisted" in results[0].alert


@pytest.mark.parametrize(("now", "closed"), [
    (datetime(2026, 12, 19, 12, tzinfo=UTC), True),  # Saturday
    (datetime(2026, 12, 18, 22, tzinfo=UTC), True),  # Friday night
    (datetime(2026, 12, 20, 23, 45, tzinfo=UTC), False),  # Sunday, after the open
    (datetime(2026, 12, 16, 22, 30, tzinfo=UTC), True),  # daily break
    (NOON, False),
])
def test_stale_prices_do_not_alert_while_the_market_is_closed(now: datetime, closed: bool) -> None:
    seen = watch.Seen(True, 1, True, "ValueError: M5 data is stale (9000 seconds)")
    assert watch.market_closed(now) is closed
    assert (watch.decide(SIGNAL, {}, seen, now).alert is None) is closed
    other = watch.Seen(True, 1, True, "ValueError: account login is not allowlisted")
    assert watch.decide(SIGNAL, {}, other, now).alert is not None


def test_three_failed_cycles_in_a_row_count_as_failing() -> None:
    good = "{'timestamp': '2026-12-17T07:00:00'}\n"
    bad = "{'monitor_error': 'ValueError: no data'}\n"
    assert watch.failing_cycles(good + bad * 3, SIGNAL) == (True, "ValueError: no data")
    assert watch.failing_cycles(bad * 2 + good + bad, SIGNAL) == (False, "")
    assert watch.failing_cycles(bad * 2, SIGNAL) == (False, "")
    ok = '\n{\n  "signal_time": "x",\n  "status": "SKIPPED"\n}'
    failed = '\n{\n  "error": "OSError: gone"\n}'
    assert watch.failing_cycles(ok + failed * 3, DEMO) == (True, "OSError: gone")
    assert watch.failing_cycles(failed * 2 + ok, DEMO) == (False, "")


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Run whole checks in a temporary folder without touching Windows."""
    calls: dict[str, list[Any]] = {"restart": [], "alert": []}
    monkeypatch.setattr(watch, "ROOT", tmp_path)
    monkeypatch.setattr(watch, "LOGS", tmp_path)
    monkeypatch.setattr(watch, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(watch, "LOG", tmp_path / "watchdog.log")
    monkeypatch.setattr(watch, "monitor_processes", lambda: {SIGNAL: [], DEMO: []})
    monkeypatch.setattr(watch, "restart", lambda name, processes: calls["restart"].append(name))
    monkeypatch.setattr(watch, "show_alert", lambda text: calls["alert"].append(text))
    monkeypatch.setattr(watch, "answers", lambda port: True)
    (tmp_path / ".env").write_text("GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=true\n", encoding="utf-8")
    return calls


def test_a_whole_check_restarts_both_and_remembers_it(files: dict[str, list[Any]]) -> None:
    watch.check(NOON)
    assert files["restart"] == [SIGNAL, DEMO] and len(files["alert"]) == 2
    saved = json.loads(watch.STATE.read_text(encoding="utf-8"))
    assert len(saved[SIGNAL]["restarts"]) == 1


def test_the_demo_monitor_stays_off_when_demo_trading_is_off(files: dict[str, list[Any]]) -> None:
    line = "GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=false\n"
    (watch.ROOT / ".env").write_text(line, encoding="utf-8")
    watch.check(NOON)
    assert files["restart"] == [SIGNAL]


def test_a_pause_holds_for_its_hour_only(files: dict[str, list[Any]]) -> None:
    watch.save_state({"paused_until": (NOON + timedelta(hours=1)).isoformat()})
    watch.check(NOON + timedelta(minutes=59))
    assert files["restart"] == []
    watch.check(NOON + timedelta(minutes=61))
    assert files["restart"] == [SIGNAL, DEMO]


def test_nothing_starts_if_windows_cannot_list_processes(
    files: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> None:
        raise OSError("no list")

    monkeypatch.setattr(watch, "monitor_processes", unavailable)
    with pytest.raises(OSError, match="no list"):
        watch.check(NOON)
    assert files["restart"] == []


def test_a_failed_start_is_logged_and_counted(
    files: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(name: str, processes: object) -> None:
        raise OSError("could not start")

    monkeypatch.setattr(watch, "restart", fail)
    for minute in range(5):
        watch.check(NOON + timedelta(minutes=minute))
    log = watch.LOG.read_text(encoding="utf-8")
    assert log.count("Signal monitor restart failed: could not start") == 3
    assert "keeps stopping" in log


API, WEB = "dashboard-api", "dashboard-web"


def test_a_stopped_dashboard_is_started_on_the_second_miss(
    files: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    down = {8000, 3000}
    monkeypatch.setattr(watch, "answers", lambda port: port not in down)
    monkeypatch.setattr(watch, "watched", lambda: [])
    watch.check(NOON)
    assert files["restart"] == []  # it may only be restarting after an update
    watch.check(NOON + timedelta(minutes=1))
    assert files["restart"] == [API, WEB]
    assert files["alert"] == [
        "Dashboard API stopped. Restarting it now.", "Dashboard stopped. Restarting it now.",
    ]
    down.clear()
    watch.check(NOON + timedelta(minutes=2))
    assert files["restart"] == [API, WEB]
    assert files["alert"][2:] == ["Dashboard API is working again.", "Dashboard is working again."]


def test_a_short_dashboard_restart_is_left_alone(
    files: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(watch, "watched", lambda: [])
    for minute in range(20):  # down at every other check
        monkeypatch.setattr(watch, "answers", lambda port, up=minute % 2 == 0: up)
        watch.check(NOON + timedelta(minutes=minute))
    assert files == {"restart": [], "alert": []}


def test_a_quiet_dashboard_is_never_called_frozen(
    files: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(watch, "watched", lambda: [])
    for minute in range(40):
        watch.check(NOON + timedelta(minutes=minute))
    assert files == {"restart": [], "alert": []}


def test_a_dashboard_that_will_not_start_is_tried_three_times(
    files: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(watch, "watched", lambda: [])
    monkeypatch.setattr(watch, "answers", lambda port: port != 3000)
    for minute in range(8):
        watch.check(NOON + timedelta(minutes=minute))
    assert files["restart"] == [WEB] * 3
    assert files["alert"][-1].startswith("Dashboard keeps stopping.")


def test_monitors_are_handled_before_the_dashboard_and_a_pause_covers_both(
    files: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(watch, "answers", lambda port: False)
    watch.save_state({
        API: {"misses": 1}, WEB: {"misses": 1},
        "paused_until": (NOON + timedelta(minutes=5)).isoformat(),
    })
    watch.check(NOON)
    assert files["restart"] == []
    watch.check(NOON + timedelta(minutes=6))
    assert files["restart"] == [SIGNAL, DEMO, API, WEB]


def test_start_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(watch, "ROOT", tmp_path)
    programs = tmp_path / ".venv" / "Scripts"
    assert watch.start_command(DEMO) == (
        f'"{programs / "goldbot.exe"}" demo-auto-monitor --poll-seconds 60 --confirm-demo-only',
        tmp_path,
    )
    assert watch.start_command(API) == (
        f'"{programs / "python.exe"}" -m uvicorn goldbot.api.main:app'
        " --host 127.0.0.1 --port 8000", tmp_path,
    )
    with pytest.raises(OSError, match="no finished build"):
        watch.start_command(WEB)
    build = tmp_path / "apps" / "dashboard" / ".next"
    build.mkdir(parents=True)
    (build / "BUILD_ID").write_text("x", encoding="utf-8")
    command, folder = watch.start_command(WEB)
    assert command == "npm.cmd run start -- --hostname 127.0.0.1 --port 3000"
    assert folder == tmp_path / "apps" / "dashboard"


def test_the_port_check_tells_open_from_closed() -> None:
    import socket

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert watch.answers(port)
    assert not watch.answers(port)


def test_one_wrapped_login_error_alerts_then_clears() -> None:
    error = """{
  "error": "ValueError: MT5 initialize failed: (-6, 'Terminal: Authorization
failed')"
}"""
    failed, message = watch.failing_cycles(error, DEMO)
    assert failed and "demo login" in message
    assert watch.failing_cycles(error + '\n{"status":"SKIPPED"}', DEMO) == (False, "")
    assert watch.failing_cycles("{'monitor_error': 'Authorization failed'}", SIGNAL)[0]
