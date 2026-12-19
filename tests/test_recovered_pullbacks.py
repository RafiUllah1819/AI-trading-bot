"""Shadow Pullbacks demo route: outage backfills and unknown rows stay in shadow.

The real chain is used: monitor poll -> M1 pullback journal -> demo candidates.
"""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest

from goldbot.config import Settings
from goldbot.domain import SymbolSpec
from goldbot.execution.portfolio_demo import portfolio_demo_candidates
from goldbot.execution.shadow_pullbacks import pullback_demo_candidates
from goldbot.experimental import forward_exits
from goldbot.experimental.forward_exits import TREND, VWAP, advance_forward_exits
from goldbot.experimental.shadow_profit_portfolio import advance_shadow_profit_portfolio
from goldbot.experimental.shadow_setups import ShadowSetupStore

MINUTE = timedelta(minutes=1)
ENTRY = datetime(2026, 12, 16, 9, 28, tzinfo=UTC)
CHECK = ENTRY + 2 * MINUTE + timedelta(seconds=5)  # the follower looks at a two-minute-old entry
EARLIER = ENTRY - timedelta(hours=8)
SPEC = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)


def _bars(last: datetime, count: int, minutes: int) -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.date_range(end=last, periods=count, freq=f"{minutes}min"),
        "open": 3700.0, "close": 3700.0, "low": 3699.0, "high": 3701.0, "spread": 10,
    })


class Bot:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.settings = Settings(
            _env_file=None, symbol="GOLD", experimental_signal_db=path,
            demo_shadow_pullbacks_enabled=True, dual_rsi_research_enabled=False,
        )
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE setup_shadow_outcomes (
                event_id TEXT PRIMARY KEY, cursor_at TEXT, expiry TEXT, candidate TEXT,
                outcome TEXT, closed_at TEXT)""")

    def poll(self, now: datetime, *, bars_work: bool = True) -> None:
        """One monitor cycle with fresh objects, exactly as after a process restart."""
        ShadowSetupStore(self.path).advance(Mock(), "GOLD", now)
        if bars_work:
            current = now.replace(second=0, microsecond=0)
            m5 = current - timedelta(minutes=current.minute % 5 + 5)
            advance_forward_exits(
                self.settings, _bars(current - MINUTE, 1500, 1), _bars(m5, 400, 5), SPEC, now,
            )

    def poll_every_minute(self, first: datetime, last: datetime) -> None:
        while first <= last:
            self.poll(first)
            first += MINUTE

    def offered(self, now: datetime = CHECK, settings: Settings | None = None) -> list[str]:
        # The follower ran throughout, so its own start time blocks nothing.
        found = pullback_demo_candidates(settings or self.settings, now=now, activated=EARLIER)
        return [item["strategy_name"] for item in found]

    def marks(self) -> set[int | None]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT opened, recovered FROM forward_exits").fetchall()
        assert {datetime.fromisoformat(opened) for opened, _ in rows} <= {ENTRY}
        return {mark for _, mark in rows}


@pytest.fixture
def bot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bot:
    def signal(*rates: Any, **values: Any) -> dict[str, Any]:
        if values["now"] != ENTRY:
            return {"status": "REJECTED"}
        return {"status": "QUALIFIED", "direction": "BUY", "entry": values["ask"],
                "stop": 3690.0, "target": 3710.0}

    monkeypatch.setattr(forward_exits, "m1_trend_pullback", signal)
    monkeypatch.setattr(forward_exits, "m5_ema_vwap_m1_pullback", signal)
    return Bot(tmp_path / "shadow.db")


def test_two_minute_old_normal_pullback_passes(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK)
    assert bot.marks() == {0}
    assert bot.offered() == [TREND, VWAP]


@pytest.mark.parametrize("asleep", [timedelta(seconds=125), 10 * MINUTE, timedelta(hours=3)])
def test_two_minute_old_recovered_pullback_stays_in_shadow(bot: Bot, asleep: timedelta) -> None:
    bot.poll_every_minute(CHECK - asleep - 5 * MINUTE, CHECK - asleep)
    for cycle in range(6):  # through the whole six-minute window
        now = CHECK + cycle * MINUTE
        bot.poll(now)
        assert bot.marks() == {1}
        assert bot.offered(now) == []


def test_recovered_pullback_stays_blocked_after_another_restart(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 15 * MINUTE, CHECK - 10 * MINUTE)
    bot.poll(CHECK)
    later = CHECK + timedelta(seconds=90)
    bot.poll(later)  # a quick restart looks like unbroken polling; the saved mark must hold
    assert bot.marks() == {1}
    assert bot.offered(later) == []


def test_normal_pullback_survives_a_quick_monitor_restart(bot: Bot) -> None:
    stopped = ENTRY + timedelta(seconds=20)
    back = stopped + timedelta(seconds=100)
    bot.poll_every_minute(stopped - 15 * MINUTE, stopped)
    bot.poll(back)
    assert bot.marks() == {0}
    assert bot.offered(back) == [TREND, VWAP]


def test_normal_pullback_after_an_outage_is_eligible_again(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 120 * MINUTE, CHECK - 100 * MINUTE)
    bot.poll_every_minute(CHECK - 10 * MINUTE, CHECK)
    assert bot.marks() == {0}
    assert bot.offered() == [TREND, VWAP]


def test_pullback_found_late_because_bars_failed_stays_in_shadow(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK - 2 * MINUTE)
    for cycle in (1, 0):
        bot.poll(CHECK - cycle * MINUTE, bars_work=False)
    found = CHECK + MINUTE + timedelta(seconds=10)
    bot.poll(found)
    assert bot.marks() == {1}
    assert bot.offered(found) == []


def test_unknown_recovery_status_stays_in_shadow(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK)
    with closing(sqlite3.connect(bot.path)) as db, db:
        db.execute("UPDATE forward_exits SET recovered=NULL")
    assert bot.offered() == []
    with closing(sqlite3.connect(bot.path)) as db, db:
        db.execute("ALTER TABLE forward_exits DROP COLUMN recovered")
    assert bot.offered() == []  # database written by the old version
    bot.poll(CHECK + MINUTE)  # the upgrade adds the column but cannot know the past
    assert bot.marks() == {None}
    assert bot.offered(CHECK + MINUTE) == []


def test_pullback_without_any_watch_record_stays_in_shadow(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK - 3 * MINUTE)
    with closing(sqlite3.connect(bot.path)) as db, db:
        db.execute("DROP TABLE shadow_watch")
    bot.poll(CHECK)
    assert bot.marks() == {1}
    assert bot.offered() == []


def test_existing_checks_still_apply_to_normal_pullbacks(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK)
    assert bot.offered(ENTRY + timedelta(minutes=6, seconds=1)) == []  # too old
    started_later = pullback_demo_candidates(bot.settings, now=CHECK, activated=CHECK)
    assert started_later == []
    disabled = bot.settings.model_copy(update={"demo_shadow_pullbacks_enabled": False})
    assert bot.offered(settings=disabled) == []
    assert Settings.model_fields["demo_shadow_pullbacks_enabled"].default is False


# The portfolio reads the same pullbacks. Its own limit is four minutes, not three, so it must
# also respect the mark saved with the pullback.


def _admit(bot: Bot, now: datetime) -> None:
    advance_shadow_profit_portfolio(bot.path, "GOLD", now)


def _portfolio_marks(bot: Bot) -> list[tuple[str, int]]:
    with closing(sqlite3.connect(bot.path)) as db:
        return db.execute("SELECT strategy, recovered FROM shadow_profit_trades").fetchall()


def _followed(bot: Bot, now: datetime) -> list[str]:
    settings = bot.settings.model_copy(update={
        "demo_shadow_pullbacks_enabled": False, "demo_shadow_portfolio_enabled": True,
    })
    found = portfolio_demo_candidates(settings, now=now, activated=EARLIER)
    return [item["strategy_name"] for item in found]


def test_portfolio_blocks_a_pullback_found_after_three_and_a_half_minutes(bot: Bot) -> None:
    found = ENTRY + timedelta(minutes=3, seconds=30)
    bot.poll_every_minute(found - 20 * MINUTE, found - 4 * MINUTE)
    _admit(bot, found - 4 * MINUTE)
    for cycle in (3, 2, 1):  # polling goes on, but the M1 bars cannot be read
        bot.poll(found - cycle * MINUTE, bars_work=False)
    bot.poll(found)
    _admit(bot, found)
    assert bot.marks() == {1}
    assert _portfolio_marks(bot) == [(TREND, 1)]  # still tracked in shadow
    assert _followed(bot, found) == []


def test_portfolio_still_offers_a_normal_pullback(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK - 3 * MINUTE)
    _admit(bot, CHECK - 3 * MINUTE)
    bot.poll_every_minute(CHECK - 2 * MINUTE, CHECK)
    _admit(bot, CHECK)
    assert bot.marks() == {0}
    assert _portfolio_marks(bot) == [(TREND, 0)]
    assert _followed(bot, CHECK) == [TREND]


@pytest.mark.parametrize("old_row", [
    "UPDATE forward_exits SET recovered=NULL",
    "ALTER TABLE forward_exits DROP COLUMN recovered",
])
def test_portfolio_blocks_a_pullback_of_unknown_status(bot: Bot, old_row: str) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK - 3 * MINUTE)
    _admit(bot, CHECK - 3 * MINUTE)
    bot.poll_every_minute(CHECK - 2 * MINUTE, CHECK)
    with closing(sqlite3.connect(bot.path)) as db, db:
        db.execute(old_row)
    _admit(bot, CHECK)
    assert _portfolio_marks(bot) == [(TREND, 1)]
    assert _followed(bot, CHECK) == []


@pytest.mark.parametrize("problem", ["admitted late", "outage before admission"])
def test_normal_source_mark_does_not_bypass_the_portfolio_checks(bot: Bot, problem: str) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK - 3 * MINUTE)
    _admit(bot, CHECK - 3 * MINUTE)
    bot.poll_every_minute(CHECK - 2 * MINUTE, CHECK - MINUTE)
    assert bot.marks() == {0}
    if problem == "admitted late":
        now = ENTRY + timedelta(minutes=4, seconds=5)
        bot.poll_every_minute(CHECK, now)
    else:
        now = CHECK - MINUTE + timedelta(seconds=125)
        bot.poll(now)
    _admit(bot, now)
    assert bot.marks() == {0}
    assert _portfolio_marks(bot) == [(TREND, 1)]
    assert _followed(bot, now) == []
