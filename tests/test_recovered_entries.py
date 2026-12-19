"""Entries found by replaying an outage stay in shadow; normally polled ones stay eligible.

Each test runs the real chain: broker ticks -> setup journal -> portfolio -> demo follower.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from goldbot.config import Settings
from goldbot.data.mt5_gateway import MT5UnavailableError
from goldbot.domain import Timeframe
from goldbot.execution.portfolio_demo import portfolio_demo_candidates
from goldbot.experimental.forward_exits import TREND
from goldbot.experimental.shadow_profit_portfolio import advance_shadow_profit_portfolio
from goldbot.experimental.shadow_setups import ShadowSetup, ShadowSetupStore

MINUTE = timedelta(minutes=1)
CHECK = datetime(2026, 12, 16, 9, 30, 5, tzinfo=UTC)  # when the follower looks
FILL = CHECK - 2 * MINUTE  # the entry is two minutes old by then
DAY = CHECK - timedelta(hours=8)


class Bot:
    """Ticks every 10 seconds that only meet the waiting setup's entry level at ``fill``."""

    def __init__(self, path: Path, *, fill: datetime = FILL) -> None:
        self.path, self.fill = path, fill
        self.ticks_from: datetime | None = None  # ticks after this are not delivered yet
        self.connected = True
        self.settings = Settings(
            _env_file=None, symbol="GOLD", experimental_signal_db=path,
            demo_shadow_portfolio_enabled=True,
        )
        stamp = (CHECK - 30 * MINUTE).isoformat(timespec="microseconds")
        setup = ShadowSetup(
            entry=100.5, stop=93.0, target=111.0, direction="BUY", tolerance=1.0, max_spread=1.0,
            expiry=(CHECK + timedelta(hours=3)).isoformat(timespec="microseconds"),
            signal_at=stamp, volume=0.01, tick_size=0.01, tick_value_profit=1.0,
            tick_value_loss=1.0, currency="USD",
        )
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE setup_shadow_outcomes (
                event_id TEXT PRIMARY KEY, cursor_at TEXT, expiry TEXT, candidate TEXT,
                outcome TEXT, closed_at TEXT)""")
            db.execute("INSERT INTO setup_shadow_outcomes VALUES ('one',?,?,?,?,NULL)", (
                stamp, setup.expiry,
                json.dumps({"strategy_name": "m15_momentum_optional_h1", "direction": "BUY",
                            "detection_timestamp": stamp}),
                json.dumps(asdict(setup)),
            ))

    def poll(self, now: datetime) -> None:
        """One monitor cycle. Every object is new, exactly as after a process restart."""
        def ticks(
            symbol: str, start: datetime, end: datetime, *, allow_empty: bool,
        ) -> pd.DataFrame:
            if not self.connected:
                raise MT5UnavailableError("terminal disconnected")
            until = min(end, now, self.ticks_from or now)
            count = int((until - DAY) / timedelta(seconds=10))
            first = max(0, int((start - DAY) / timedelta(seconds=10)))
            step = timedelta(seconds=10)
            rows = [(DAY + i * step, 101.0, 101.5) for i in range(first, count + 1)]
            if start <= self.fill <= until:
                rows.append((self.fill, 99.9, 100.4))
            return pd.DataFrame(rows, columns=["time", "bid", "ask"])

        def bars(symbol: str, timeframe: Timeframe, count: int) -> pd.DataFrame:
            last = now.replace(second=0, microsecond=0)
            return pd.DataFrame({"time": [last - i * MINUTE for i in range(count)][::-1]})

        gateway = Mock()
        gateway.ticks.side_effect, gateway.bars.side_effect = ticks, bars
        try:
            ShadowSetupStore(self.path).advance(gateway, "GOLD", now)
        except MT5UnavailableError:
            return
        advance_shadow_profit_portfolio(self.path, "GOLD", now)

    def poll_every_minute(self, first: datetime, last: datetime) -> None:
        while first <= last:
            self.poll(first)
            first += MINUTE

    def offered(self, now: datetime = CHECK) -> list[str]:
        # The follower kept running throughout, so its own start time blocks nothing.
        found = portfolio_demo_candidates(self.settings, now=now, activated=DAY)
        return [str(item["event_id"]) for item in found]

    def portfolio(self) -> list[tuple[str, str, int]]:
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(
                "SELECT source_id, opened_at, recovered FROM shadow_profit_trades",
            ).fetchall()


@pytest.fixture
def bot(tmp_path: Path) -> Bot:
    return Bot(tmp_path / "shadow.db")


def test_two_minute_old_normal_entry_is_offered_to_the_follower(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK)
    assert bot.portfolio() == [("signal:one", FILL.isoformat(timespec="microseconds"), 0)]
    assert bot.offered() == ["signal:one"]


@pytest.mark.parametrize("asleep", [timedelta(seconds=125), 10 * MINUTE, timedelta(hours=3)])
def test_two_minute_old_recovered_entry_stays_in_shadow(bot: Bot, asleep: timedelta) -> None:
    bot.poll_every_minute(CHECK - asleep - 5 * MINUTE, CHECK - asleep)
    bot.poll(CHECK)  # back from sleep; the entry filled two minutes before this
    for cycle in range(6):  # through the whole six-minute window, catch-up included
        now = CHECK + cycle * MINUTE
        bot.poll(now)
        assert bot.offered(now) == []
    assert bot.portfolio() == [("signal:one", FILL.isoformat(timespec="microseconds"), 1)]


def test_recovered_entry_stays_blocked_after_another_restart(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 15 * MINUTE, CHECK - 10 * MINUTE)
    bot.poll(CHECK)
    assert bot.portfolio()[0][2] == 1
    later = CHECK + timedelta(seconds=90)
    bot.poll(later)  # quick restart: polling counts as unbroken, the saved mark must remain
    assert bot.portfolio()[0][2] == 1
    assert bot.offered(later) == []


def test_normal_entry_survives_a_quick_monitor_restart(bot: Bot) -> None:
    stopped = FILL - MINUTE
    back = stopped + timedelta(seconds=100)  # the entry fills during the restart
    bot.poll_every_minute(stopped - 15 * MINUTE, stopped)
    assert bot.portfolio() == []
    now = back + 2 * MINUTE  # the portfolio admits entries once a full minute has passed
    bot.poll_every_minute(back, now)
    assert bot.portfolio()[0][2] == 0
    assert bot.offered(now) == ["signal:one"]


def test_normal_entry_after_an_outage_is_eligible_again(tmp_path: Path) -> None:
    bot = Bot(tmp_path / "shadow.db")
    bot.poll_every_minute(CHECK - 120 * MINUTE, CHECK - 100 * MINUTE)
    bot.poll_every_minute(CHECK - 10 * MINUTE, CHECK)  # caught up well before the entry
    assert bot.offered() == ["signal:one"]


def test_entry_from_late_ticks_is_recovered_even_if_polling_never_stopped(bot: Bot) -> None:
    bot.ticks_from = FILL - timedelta(seconds=20)
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK - MINUTE)
    assert bot.portfolio() == []
    bot.ticks_from = None
    bot.poll(CHECK)
    assert bot.portfolio()[0][2] == 1
    assert bot.offered() == []


def test_polls_that_could_not_reach_mt5_do_not_count_as_watching(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK - 5 * MINUTE)
    bot.connected = False
    bot.poll_every_minute(CHECK - 4 * MINUTE, CHECK - MINUTE)
    bot.connected = True
    bot.poll(CHECK)
    assert bot.portfolio()[0][2] == 1
    assert bot.offered() == []


def test_pullback_rebuilt_from_bars_after_an_outage_stays_in_shadow(bot: Bot) -> None:
    bot.fill = CHECK + timedelta(hours=1)  # keep the setup waiting
    with closing(sqlite3.connect(bot.path)) as db, db:
        db.execute("""CREATE TABLE forward_exits (
            symbol TEXT, strategy TEXT, variant TEXT, side TEXT, opened TEXT, entry REAL,
            stop REAL, target REAL, closed TEXT, pnl REAL, reason TEXT)""")
    bot.poll_every_minute(CHECK - 15 * MINUTE, CHECK - 10 * MINUTE)
    with closing(sqlite3.connect(bot.path)) as db, db:
        db.execute("INSERT INTO forward_exits VALUES ('GOLD',?,'fixed','BUY',?,100,85,115,"
                   "NULL,NULL,NULL)", (TREND, FILL.isoformat()))
    bot.poll(CHECK)
    assert [(row[0].split(":")[0], row[2]) for row in bot.portfolio()] == [("fixed", 1)]
    assert bot.offered() == []


def test_trades_saved_before_the_mark_existed_are_not_offered(bot: Bot) -> None:
    bot.poll_every_minute(CHECK - 20 * MINUTE, CHECK)
    with closing(sqlite3.connect(bot.path)) as db, db:
        db.execute("ALTER TABLE shadow_profit_trades DROP COLUMN recovered")
    assert bot.offered() == []
    bot.poll(CHECK + MINUTE)  # the new monitor adds the column; the open trade's past is unknown
    assert [row[2] for row in bot.portfolio()] == [1]
    assert bot.offered(CHECK + MINUTE) == []
