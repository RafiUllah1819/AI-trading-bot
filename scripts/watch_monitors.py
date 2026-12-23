"""Keep the monitors and the dashboard running, and show a Windows alert when one needs help.

Windows Task Scheduler runs this once a minute and at sign-in. Each run checks both monitors,
restarts one that has stopped or frozen, then starts the dashboard or its API if it has stopped,
and exits. It never changes a setting or places an order; a restarted demo monitor only does what
.env already allows.

    python scripts/watch_monitors.py            check once (what the scheduled task does)
    python scripts/watch_monitors.py --status   show what it sees, change nothing
    python scripts/watch_monitors.py --pause    leave everything alone for an hour
    python scripts/watch_monitors.py --resume   start checking again now
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
STATE = LOGS / "watchdog-state.json"
LOG = LOGS / "watchdog.log"
COMMANDS = {
    "signal-monitor": "signal-monitor --poll-seconds 60",
    "demo-auto-monitor": "demo-auto-monitor --poll-seconds 60 --confirm-demo-only",
}
# The dashboard page and the API behind it, by the local port each one answers on.
SERVICES = {"dashboard-api": 8000, "dashboard-web": 3000}
TITLES = {
    "signal-monitor": "Signal monitor", "demo-auto-monitor": "Demo monitor",
    "dashboard-api": "Dashboard API", "dashboard-web": "Dashboard",
}

# A cycle prints something every minute, even when it fails. Slow ones take a few minutes.
FROZEN_AFTER = timedelta(minutes=10)
MISSED_RUNS = timedelta(minutes=3)  # this checker was not running: the PC slept or was off
MAX_RESTARTS = 3
RESTART_WINDOW = timedelta(minutes=15)
ALERT_AGAIN_AFTER = timedelta(minutes=30)
PAUSE_FOR = timedelta(hours=1)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class Seen:
    """What one check found out about a monitor or a dashboard service."""

    running: bool
    size: int | None  # length of its output log, which grows every cycle; None if it need not
    failing: bool  # its last three cycles all ended in an error
    error: str = ""


@dataclass(frozen=True)
class Decision:
    restart: bool = False
    alert: str | None = None


def market_closed(now: datetime) -> bool:
    """Roughly when gold does not trade, so stale prices are expected (UTC, with a margin)."""
    now = now.astimezone(UTC)
    minute = now.hour * 60 + now.minute
    if now.weekday() == 5 or (now.weekday() == 4 and minute >= 21 * 60 + 30):
        return True
    if now.weekday() == 6:
        return minute < 23 * 60 + 30
    return 21 * 60 + 45 <= minute < 23 * 60 + 30


def decide(name: str, state: dict[str, Any], seen: Seen, now: datetime) -> Decision:
    """Choose what to do and update this monitor's remembered state."""
    title, stamp = TITLES[name], now.isoformat()

    def since(key: str) -> timedelta | None:
        return now - datetime.fromisoformat(state[key]) if state.get(key) else None

    def alert(kind: str, text: str) -> str | None:
        """Repeat the same kind of alert only every half hour."""
        last = since("alerted_at")
        if state.get("alert") == kind and last is not None and last < ALERT_AGAIN_AFTER:
            return None
        state.update(alert=kind, alerted_at=stamp)
        return text

    idle = since("checked_at")
    state["checked_at"] = stamp
    # After a sleep the old log size proves nothing, so give the monitor a fresh start.
    if (
        seen.size is None or state.get("size") != seen.size
        or idle is None or idle > MISSED_RUNS
    ):
        state.update(size=seen.size, changed_at=stamp)
    quiet = since("changed_at") or timedelta(0)

    if seen.running and quiet < FROZEN_AFTER:
        if not seen.failing:
            if state.pop("alert", None) is not None:
                state.pop("alerted_at", None)
                return Decision(alert=f"{title} is working again.")
            return Decision()
        if market_closed(now) and ("stale" in seen.error or "quote" in seen.error):
            return Decision()
        return Decision(alert=alert(
            "failing", f"{title} is running but cannot check the market: {seen.error[:120]}",
        ))

    problem = "froze" if seen.running else "stopped"
    recent = [
        item for item in state.get("restarts", [])
        if now - datetime.fromisoformat(item) < RESTART_WINDOW
    ]
    if len(recent) >= MAX_RESTARTS:
        state["restarts"] = recent
        return Decision(alert=alert(
            "giving-up", f"{title} keeps stopping. Restarting did not help, so please check it.",
        ))
    state.update(restarts=[*recent, stamp], changed_at=stamp)
    text = f"{title} {problem}. Restarting it now."
    return Decision(restart=True, alert=alert("restarted", text))


def failing_cycles(text: str, name: str) -> tuple[bool, str]:
    """Whether the last three cycles in this log text all failed, and the newest error."""
    if name == "signal-monitor":
        cycles = [line for line in text.splitlines() if line.startswith("{'")]
        bad = ["'monitor_error'" in line[:20] for line in cycles[-3:]]
    else:
        cycles = ("\n" + text).split("\n{")[1:]
        bad = [part.lstrip().startswith('"error"') for part in cycles[-3:]]
    # MT5 login failures often occur only once on resume. Rich wraps long lines.
    if bad and bad[-1] and "authorization failed" in " ".join(cycles[-1].lower().split()):
        return True, "MT5 authorization failed. Check the demo login and connection."
    failed = len(bad) == 3 and all(bad)
    if not failed:
        return False, ""
    return True, " ".join(cycles[-1].split(":", 1)[1].split()).strip("'\"{} ")


def read_tail(path: Path, count: int = 200_000) -> str:
    with path.open("rb") as file:
        file.seek(max(0, path.stat().st_size - count))
        return file.read().decode("utf-8", errors="replace")


def powershell(script: str, **variables: str) -> str:
    done = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        env={**os.environ, **variables}, capture_output=True, text=True, timeout=45,
        creationflags=NO_WINDOW, check=True,
    )
    return done.stdout


def monitor_processes() -> dict[str, list[tuple[int, str]]]:
    """Process ids and names for each monitor. Raises if Windows cannot list them."""
    raw = powershell(
        "@(Get-CimInstance Win32_Process -Filter \"Name='cmd.exe' OR Name='python.exe' OR "
        "Name='goldbot.exe'\" | Select-Object ProcessId,Name,CommandLine) | ConvertTo-Json"
    )
    rows = json.loads(raw)
    found: dict[str, list[tuple[int, str]]] = {name: [] for name in COMMANDS}
    for row in rows if isinstance(rows, list) else [rows]:
        line = row["CommandLine"] or ""
        for name, command in COMMANDS.items():
            if "goldbot" in line and command in line:
                found[name].append((int(row["ProcessId"]), row["Name"].lower()))
    return found


def look(name: str, processes: list[tuple[int, str]]) -> Seen:
    log = LOGS / f"{name}.out.log"
    size = log.stat().st_size if log.exists() else 0
    failing, error = failing_cycles(read_tail(log), name) if size else (False, "")
    return Seen(any(kind == "python.exe" for _, kind in processes), size, failing, error)


def answers(port: int) -> bool:
    """Whether a program on this PC accepts connections on the port."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            return True
    except OSError:
        return False


def start_command(name: str) -> tuple[str, Path]:
    """The command line and folder that start a monitor or a dashboard service."""
    programs = ROOT / ".venv" / "Scripts"
    if name == "dashboard-api":
        python = programs / "python.exe"
        options = f"--host 127.0.0.1 --port {SERVICES[name]}"
        return f'"{python}" -m uvicorn goldbot.api.main:app {options}', ROOT
    if name == "dashboard-web":
        folder = ROOT / "apps" / "dashboard"
        if not (folder / ".next" / "BUILD_ID").exists():
            raise OSError("the dashboard has no finished build")
        return f"npm.cmd run start -- --hostname 127.0.0.1 --port {SERVICES[name]}", folder
    return f'"{programs / "goldbot.exe"}" {COMMANDS[name]}', ROOT


def restart(name: str, processes: list[tuple[int, str]]) -> None:
    """Stop what is left of a monitor, keep the old logs, and start it outside this process."""
    command, folder = start_command(name)
    for pid, _ in processes:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True,
                       creationflags=NO_WINDOW, check=False)
    if processes:
        time.sleep(2)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for kind in ("out", "err"):
        log = LOGS / f"{name}.{kind}.log"
        if log.exists():
            log.rename(LOGS / f"{name}-before-restart-{stamp}.{kind}.log")
    line = (
        f'{os.environ["SYSTEMROOT"]}\\System32\\cmd.exe /d /s /c "{command}'
        f' > "{LOGS / f"{name}.out.log"}" 2> "{LOGS / f"{name}.err.log"}""'
    )
    result = powershell(
        "$s = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
        "-Property @{ ShowWindow = [uint16]0 }; "
        "(Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
        "@{ CommandLine = $env:WATCH_LINE; CurrentDirectory = $env:WATCH_ROOT; "
        "ProcessStartupInformation = $s }).ReturnValue",
        WATCH_LINE=line, WATCH_ROOT=str(folder),
    ).strip()
    if result != "0":
        raise OSError(f"Windows could not start {name} (code {result})")


def show_alert(text: str) -> None:
    powershell(
        "[void][Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,"
        "ContentType=WindowsRuntime]; "
        "$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
        "[Windows.UI.Notifications.ToastTemplateType]::ToastText02); "
        "$t = $x.GetElementsByTagName('text'); "
        "[void]$t.Item(0).AppendChild($x.CreateTextNode('GoldBot')); "
        "[void]$t.Item(1).AppendChild($x.CreateTextNode($env:WATCH_TEXT)); "
        "$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'; "
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show("
        "[Windows.UI.Notifications.ToastNotification]::new($x))",
        WATCH_TEXT=text,
    )


def note(text: str) -> None:
    with LOG.open("a", encoding="utf-8") as file:
        file.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}\n")


def watched() -> list[str]:
    """Both monitors, or only the signal monitor when demo trading is turned off in .env."""
    lines = (ROOT / ".env").read_text(encoding="utf-8").splitlines()
    demo = "GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=true" in {line.strip() for line in lines}
    return ["signal-monitor", "demo-auto-monitor"] if demo else ["signal-monitor"]


def load_state() -> dict[str, Any]:
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def save_state(state: dict[str, Any]) -> None:
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=1), encoding="utf-8")
    temporary.replace(STATE)


def act(
    name: str, seen: Seen, processes: list[tuple[int, str]], state: dict[str, Any], now: datetime,
) -> None:
    decision = decide(name, state.setdefault(name, {}), seen, now)
    save_state(state)  # a failed restart below must still count as an attempt
    if decision.alert:
        note(decision.alert)
    if decision.restart:
        try:
            restart(name, processes)
            note(f"{TITLES[name]} restarted.")
        except (OSError, subprocess.SubprocessError) as exc:
            note(f"{TITLES[name]} restart failed: {exc}")
    if decision.alert:
        try:
            show_alert(decision.alert)
        except (OSError, subprocess.SubprocessError) as exc:
            note(f"Windows alert failed: {exc}")


def check(now: datetime) -> None:
    state = load_state()
    paused = state.get("paused_until")
    if paused and now < datetime.fromisoformat(paused):
        return
    state.pop("paused_until", None)
    # If the list is unavailable this raises, and nothing is started on a guess.
    processes = monitor_processes()
    for name in watched():
        act(name, look(name, processes[name]), processes[name], state, now)
    # The dashboard comes last, so it can never delay a trading monitor.
    for name, port in SERVICES.items():
        running = answers(port)
        service = state.setdefault(name, {})
        service["misses"] = 0 if running else service.get("misses", 0) + 1
        if service["misses"] == 1:
            save_state(state)  # it may be restarting after an update, so look once more first
            continue
        act(name, Seen(running, None, False), [], state, now)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    choice = parser.add_mutually_exclusive_group()
    for flag in ("--status", "--pause", "--resume", "--test-alert"):
        choice.add_argument(flag, action="store_true")
    args = parser.parse_args()
    now = datetime.now(UTC)
    if args.pause or args.resume:
        state = load_state()
        state.pop("paused_until", None)
        if args.pause:
            state["paused_until"] = (now + PAUSE_FOR).isoformat()
        save_state(state)
        note("Paused for an hour." if args.pause else "Resumed.")
        print("Paused for an hour." if args.pause else "Checking again.")
    elif args.test_alert:
        show_alert("Test alert. The monitors are fine.")
    elif args.status:
        processes = monitor_processes()
        print(f"Paused until: {load_state().get('paused_until', 'not paused')}")
        for name in watched():
            seen = look(name, processes[name])
            print(f"{TITLES[name]}: {'running' if seen.running else 'STOPPED'}"
                  f"{', last three checks failed: ' + seen.error if seen.failing else ''}")
        for name, port in SERVICES.items():
            print(f"{TITLES[name]}: {'running' if answers(port) else 'STOPPED'}")
    else:
        try:
            check(now)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            note(f"Check skipped: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
