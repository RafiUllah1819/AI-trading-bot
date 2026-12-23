import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from goldbot.config import Settings
from goldbot.domain import SymbolSpec
from goldbot.execution.portfolio_demo import portfolio_demo_candidates
from goldbot.experimental import ema_retest_break as retest
from goldbot.experimental.focused_trade_history import EMA_RETEST_5, read_focused_trade_history
from goldbot.experimental.shadow_profit_portfolio import _sources, advance_shadow_profit_portfolio

EMA, VWAP = retest.EMA_RULE, retest.VWAP_RULE
SPEC = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
START = datetime(2026, 12, 8, 6, tzinfo=UTC)
# A fall, the turn up that crosses the averages, a pullback, the break, and the retest.
FALL, RISE, DIP = [-1.0] * 60, [3.0] * 9, [-2.5] * 5
BREAK, BACK = [5.0, 5.0, 5.0], [-2.5] * 5


def _m5(moves: list[float], direction: int = 1) -> pd.DataFrame:
    close = 3700 + direction * np.cumsum(moves)
    opened = np.r_[3700.0, close[:-1]]
    return pd.DataFrame({
        "time": pd.date_range(START, periods=len(close), freq="5min"), "open": opened,
        "high": np.maximum(opened, close) + 0.2, "low": np.minimum(opened, close) - 0.2,
        "close": close, "tick_volume": 100, "spread": 10,
    })


WHOLE = FALL + RISE + DIP + BREAK + BACK


def _touches(m5: pd.DataFrame, direction: int = 1) -> list[int]:
    """Which candles touch the average that a finished break was waiting for."""
    found = []
    for n in range(2, len(m5)):
        setup = retest.waiting_retest(m5.iloc[:n])
        price = m5["low" if direction == 1 else "high"].iloc[n]
        if setup is not None and direction * (price - setup.level) <= 0:
            found.append(n)
    return found


class Gateway:
    """Serves the given ticks, one every 6 seconds, and the M1 bars that prove them complete."""

    def __init__(self, start: datetime, prices: list[tuple[float, float]]) -> None:
        self.rows = [(start + timedelta(seconds=6 * i), *p) for i, p in enumerate(prices)]

    def ticks(self, symbol: str, start: datetime, end: datetime, **_: Any) -> pd.DataFrame:
        rows = [row for row in self.rows if start <= row[0] <= end]
        return pd.DataFrame(rows, columns=["time", "bid", "ask"]) if rows else pd.DataFrame()

    def bars(self, symbol: str, timeframe: Any, count: int) -> pd.DataFrame:
        first = self.rows[0][0].replace(second=0)
        minutes = len(self.rows) // 10 + 1
        return pd.DataFrame({"time": [
            pd.Timestamp(first + timedelta(minutes=i)) for i in range(-5, minutes)
        ]})


def _rows(path: Path, table: str = EMA.trades) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(f"SELECT * FROM {table}")]


def _advance(
    path: Path, m5: pd.DataFrame, now: datetime, gateway: Gateway, **kwargs: Any,
) -> None:
    # Historical immediate-touch fixtures exercise settlement and the legacy entry path.
    kwargs.setdefault("confirm_ema_close", False)
    retest.advance_ema_retest_break(
        path, gateway, "GOLD", m5, SPEC, now,  # type: ignore[arg-type]
        max_spread_points=80, slippage_points=5, **kwargs,
    )


def _touching(direction: int = 1) -> pd.DataFrame:
    """Candles up to the running one, which has come back to the average."""
    whole = _m5(WHOLE, direction)
    return whole.iloc[: _touches(whole, direction)[0] + 1].reset_index(drop=True)


def _look(
    path: Path, m5: pd.DataFrame, seconds: int, direction: int = 1, spread: float = 0.3,
    touched_after: int = 30, **kwargs: Any,
) -> tuple[datetime, float]:
    """Look this long into the last candle. Price reached the average after ``touched_after``."""
    candle = m5["time"].iloc[-1].to_pydatetime()
    setup = retest.waiting_retest(m5.iloc[:-1])
    assert setup is not None
    before, after = setup.level + direction, setup.level - 0.1 * direction
    prices = [(before, before + spread)] * (touched_after // 6) + [(after, after + spread)] * 45
    _advance(path, m5, candle + timedelta(seconds=seconds), Gateway(candle, prices),
             **{"entries_only": True, **kwargs})
    return candle + timedelta(seconds=touched_after), after


def _open(path: Path, direction: int = 1) -> tuple[pd.DataFrame, datetime, float]:
    """Enter on the touch, found 50 seconds later by a slow monitor."""
    m5 = _touching(direction)
    at, bid = _look(path, m5, 80, direction)
    return m5, at, bid


def _follow(path: Path, m5: pd.DataFrame, now: datetime, profits: list[float]) -> dict[str, Any]:
    """Run the open trade through these profits (in dollars) and return it."""
    (trade,) = _rows(path)
    sign = 1 if trade["side"] == "BUY" else -1
    marks = [trade["entry"] + sign * profit for profit in profits]
    prices = [(mark, mark + 0.3) if sign == 1 else (mark - 0.3, mark) for mark in marks]
    later = now + timedelta(seconds=6 * len(prices) + 6)
    _advance(path, m5, later, Gateway(now + timedelta(seconds=6), prices))
    return _rows(path)[0]


@pytest.mark.parametrize(("direction", "side"), [(1, "BUY"), (-1, "SELL")])
def test_enters_on_the_first_touch_after_the_break(
    tmp_path: Path, direction: int, side: str,
) -> None:
    m5 = _m5(WHOLE, direction)
    (touch,) = _touches(m5, direction)
    assert touch >= len(FALL + RISE + DIP + BREAK)  # not at the cross or the first pullback
    setup = retest.waiting_retest(m5.iloc[:touch])
    assert setup is not None and setup.side == side
    last = m5.iloc[touch - 20:touch]
    assert setup.structure == (last["low"].min() if direction == 1 else last["high"].max())
    # The touching candle is still running and against the trade: no green close is needed.
    path = tmp_path / "s.db"
    shown, at, bid = _open(path, direction)
    assert direction * (shown["close"].iloc[-1] - shown["open"].iloc[-1]) < 0
    (trade,) = _rows(path)
    assert (trade["side"], trade["opened"]) == (side, retest._stamp(at))
    # Booked at the touch, not at the later price when the monitor got round to it.
    assert trade["entry"] == pytest.approx(bid + 0.3 if direction == 1 else bid)


def test_no_entry_when_the_first_high_is_never_closed_above() -> None:
    wick_only = _m5(FALL + RISE + DIP + [5.0, 5.0, 2.0] + BACK)
    top = wick_only["high"].iloc[60:74].max()
    wick_only.loc[76, "high"] = top + 3  # pokes through the high but closes below it
    assert wick_only["close"].iloc[70:].max() < top
    assert _touches(wick_only) == []


def test_only_one_entry_per_cross() -> None:
    assert len(_touches(_m5(WHOLE + [5.0] * 6 + BACK))) == 1


@pytest.mark.parametrize("direction", [1, -1])
def test_stop_and_target_sit_at_equal_distance_past_the_level(
    tmp_path: Path, direction: int,
) -> None:
    path = tmp_path / "s.db"
    m5, now, bid = _open(path, direction)
    _look(path, m5, 95, direction)  # the same candle again
    (trade,) = _rows(path)
    entry = bid + 0.3 if direction == 1 else bid
    setup = retest.waiting_retest(m5.iloc[:-1])
    assert setup is not None
    level = setup.structure
    risk = min(20.0, max(4.0, direction * (entry - level) + 0.5))
    assert trade["entry"] == pytest.approx(entry)
    assert direction * (trade["entry"] - trade["stop"]) == pytest.approx(risk, abs=0.011)
    assert direction * (trade["target"] - trade["entry"]) == pytest.approx(risk, abs=0.011)


@pytest.mark.parametrize("direction", [1, -1])
def test_lock_follows_one_dollar_behind_from_seven(tmp_path: Path, direction: int) -> None:
    path = tmp_path / "s.db"
    m5, now, _ = _open(path, direction)
    trade = _follow(path, m5, now, [5, 1, 9, 9, 8.5, 7.9, 7.5])
    assert trade["status"] == "TRAILING_STOP"
    assert trade["pnl"] == pytest.approx(7.9 - 0.05, abs=0.011)


def test_below_seven_the_stop_stays_and_a_loss_is_the_full_one(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    m5, now, _ = _open(path)
    trade = _follow(path, m5, now, [5, 6.9, 3, -2])
    assert trade["status"] == "OPEN" and trade["peak"] == pytest.approx(6.9)
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        assert retest.stop_now(db.execute(f"SELECT * FROM {EMA.trades}").fetchone()) == (
            trade["stop"]
        )
    risk = trade["entry"] - trade["stop"]
    path = tmp_path / "t.db"
    m5, now, _ = _open(path)
    trade = _follow(path, m5, now, [5, -risk - 1])
    assert trade["status"] == "SL"
    assert trade["pnl"] == pytest.approx(-risk - 1 - 0.05, abs=0.011)


def test_target_is_booked_at_its_price(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    m5, now, _ = _open(path)
    risk = _rows(path)[0]["target"] - _rows(path)[0]["entry"]
    trade = _follow(path, m5, now, [1, risk + 2])
    assert (trade["status"], trade["exit"]) == ("TP", trade["target"])


def test_nothing_happens_until_the_candle_reaches_the_average(tmp_path: Path) -> None:
    path, m5 = tmp_path / "s.db", _touching()
    calm = m5.copy()
    calm.loc[len(m5) - 1, "low"] = m5["open"].iloc[-1]
    _look(path, calm, 20)
    _look(path, m5, 20)  # the candle shows the touch but its tick has not arrived yet
    assert _rows(path) == []
    _look(path, m5, 40)
    assert len(_rows(path)) == 1


@pytest.mark.parametrize("running", [True, False])
def test_a_touch_in_the_last_seconds_is_found_after_the_candle_closed(
    tmp_path: Path, running: bool,
) -> None:
    path, m5 = tmp_path / "s.db", _touching()
    candle = m5["time"].iloc[-1].to_pydatetime()
    setup = retest.waiting_retest(m5.iloc[:-1])
    assert setup is not None
    price = setup.level - 0.1
    gateway = Gateway(candle, [(price + 2, price + 2.3)] * 45 + [(price, price + 0.3)] * 20)
    if running:  # the next candle may or may not have had its first tick
        after = m5.iloc[-1:].assign(time=candle + retest.CANDLE, open=price, high=price, low=price,
                                    close=price)
        m5 = pd.concat([m5, after], ignore_index=True)
    for seconds in (320, 330):
        _advance(path, m5, candle + timedelta(seconds=seconds), gateway, entries_only=True)
    (trade,) = _rows(path)
    assert trade["opened"] == retest._stamp(candle + timedelta(seconds=270))


@pytest.mark.parametrize(("seconds", "spread"), [(160, 0.3), (40, 0.9)])
def test_a_touch_found_late_or_at_a_wide_spread_is_missed(
    tmp_path: Path, seconds: int, spread: float,
) -> None:
    path, m5 = tmp_path / "s.db", _touching()
    _look(path, m5, seconds, spread=spread)
    _look(path, m5, 45)
    assert _rows(path) == []
    assert _rows(path, EMA.state)[0]["missed"] == 1


@pytest.mark.parametrize(("ended_after", "trades"), [(60, 1), (10, 2)])
def test_a_touch_while_a_trade_was_open_is_skipped(
    tmp_path: Path, ended_after: int, trades: int,
) -> None:
    path = tmp_path / "s.db"
    m5 = _touching()
    candle = m5["time"].iloc[-1].to_pydatetime()
    with closing(sqlite3.connect(path)) as db, db:
        retest._tables(db, "GOLD", candle)
        db.execute(f"""INSERT INTO {EMA.trades}
            (symbol,opened,side,confirmed_at,entry,stop,target,cursor,looked_at)
            VALUES ('GOLD','2026-12-08T06:00:00+00:00','BUY','x',3700,3600,3800,'x','x')""")
    _look(path, m5, 40)  # a quick look leaves it to the full cycle
    assert _rows(path, EMA.state)[0]["last_candle"] is None
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f"UPDATE {EMA.trades} SET closed=?,status='TP',pnl=5",
                   (retest._stamp(candle + timedelta(seconds=ended_after)),))
    _look(path, m5, 70, entries_only=False)
    assert len(_rows(path)) == trades
    assert _rows(path, EMA.state)[0]["missed"] == 0


@pytest.mark.parametrize("rule", retest.RULES)
def test_practice_portfolio_takes_it_and_xm_never_does(
    tmp_path: Path, rule: retest.Rule,
) -> None:
    path = tmp_path / "s.db"
    now = START + timedelta(hours=8)
    with closing(sqlite3.connect(path)) as db, db:
        retest._tables(db, "GOLD", START, rule)
        db.execute(f"""INSERT INTO {rule.trades}
            (symbol,opened,side,confirmed_at,entry,stop,target,cursor,looked_at)
            VALUES ('GOLD',?,'BUY',?,3700,3690,3710,?,?)""", (now.isoformat(),) * 4)
    allowed = (rule.name,)
    with closing(sqlite3.connect(path)) as db:
        assert rule.trades not in _sources(db, "GOLD")[0]
    advance_shadow_profit_portfolio(path, "GOLD", now - timedelta(minutes=2))
    later = now + timedelta(minutes=2)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f"UPDATE {rule.trades} SET cursor=?", (later.isoformat(),))
        db.execute("CREATE TABLE shadow_watch (symbol TEXT, since TEXT, polled_at TEXT, "
                   "routine_seconds REAL)")
        db.execute("INSERT INTO shadow_watch VALUES ('GOLD',?,?,120)",
                   ((now - timedelta(hours=1)).isoformat(), later.isoformat()))
    advance_shadow_profit_portfolio(path, "GOLD", later, allowed_strategies=allowed)
    (held,) = _rows(path, "shadow_profit_trades")
    assert (held["strategy"], held["status"], held["recovered"]) == (*allowed, "OPEN", 0)
    # Even a wrong setting that names it, or allows everything, cannot send it to XM.
    for names in (allowed, ()):
        settings = Settings(
            _env_file=None, demo_shadow_portfolio_enabled=True, symbol="GOLD",
            demo_portfolio_strategies=names, experimental_signal_db=path,
        )
        assert portfolio_demo_candidates(
            settings, now=later, activated=now - timedelta(hours=1),
        ) == []


def test_an_unfinished_replay_holds_the_portfolio_back(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    _, now, _ = _open(path)
    allowed = (EMA.name,)
    advance_shadow_profit_portfolio(path, "GOLD", now - timedelta(minutes=2))
    reached = now + timedelta(minutes=30)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f"UPDATE {EMA.trades} SET cursor=?", (reached.isoformat(),))
    advance_shadow_profit_portfolio(
        path, "GOLD", now + timedelta(hours=5), allowed_strategies=allowed,
    )
    assert datetime.fromisoformat(_rows(path, "shadow_profit_state")[0]["cursor_at"]) == reached


def test_it_replaces_the_old_retest_on_the_page_but_not_in_the_trial(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    switch = datetime(2026, 12, 18, 18, tzinfo=UTC)
    before, after = switch - timedelta(hours=2), switch + timedelta(hours=2)
    with closing(sqlite3.connect(path)) as db, db:
        retest._tables(db, "GOLD", switch)
        db.execute(f"""INSERT INTO {EMA.trades}
            (symbol,opened,side,confirmed_at,entry,stop,target,cursor,looked_at,closed,status,pnl)
            VALUES ('GOLD',?,'BUY','x',3700,3690,3710,'x','x',?,'TP',10)""",
                   (after.isoformat(), (after + timedelta(minutes=9)).isoformat()))
        db.execute("CREATE TABLE ema_wick_state (symbol TEXT)")
        db.execute("""CREATE TABLE ema_wick_shadow_trade (
            symbol TEXT, setup_type TEXT, opened_at TEXT, side TEXT, status TEXT,
            entry REAL, target REAL, stop REAL, pnl REAL, closed_at TEXT, peak REAL, trough REAL
        )""")
        db.executemany("""INSERT INTO ema_wick_shadow_trade VALUES (
            'GOLD/M5/swing/5','EMA Retest',?,'BUY','TP',?,3655,3642,?,?,5,0)""", [
            (at.isoformat(), entry, pnl, (at + timedelta(minutes=5)).isoformat())
            for at, entry, pnl in ((before, 3650, 5), (after, 3651, -3))
        ])
    report = read_focused_trade_history(path, "GOLD", after + timedelta(minutes=50))
    days = {"2026-12-18": 5, "2026-12-19": 10}
    assert {day: row["net_pnl"] for day, row in report["combined_days"].items()} == days
    assert {day: row["net_pnl"] for day, row in report["limited_days"].items()} == days
    groups = report["entry_hour_trial"]["groups"]
    assert sum(group["total"]["trades"] for group in groups.values()) == 2  # only the old rule's
    shown = report["strategies"][EMA.name]["limited"]["period"]
    assert (shown["trades"], shown["net_pnl"]) == (1, 10)
    assert report["strategies"][EMA_RETEST_5]["limited"]["period"]["trades"] == 2


# Hours after the reopening, price falls below VWAP, turns up through it, and does the same steps.
VWAP_WHOLE = [-1.0] * 20 + RISE + DIP + BREAK + BACK


def _vwap_touches(m5: pd.DataFrame, direction: int = 1) -> list[int]:
    found = []
    for n in range(2, len(m5)):
        setup = retest.waiting_retest(m5.iloc[:n], VWAP)
        price = m5["low" if direction == 1 else "high"].iloc[n]
        if setup is not None and direction * (price - setup.level) <= 0:
            found.append(n)
    return found


@pytest.mark.parametrize(("direction", "side"), [(1, "BUY"), (-1, "SELL")])
def test_vwap_rule_enters_on_the_first_touch_after_the_break(
    tmp_path: Path, direction: int, side: str,
) -> None:
    path, whole = tmp_path / "s.db", _m5(VWAP_WHOLE, direction)
    (touch,) = _vwap_touches(whole, direction)
    assert touch >= len(VWAP_WHOLE) - len(BACK)
    m5 = whole.iloc[: touch + 1].reset_index(drop=True)
    setup = retest.waiting_retest(m5.iloc[:-1], VWAP)
    assert setup is not None and setup.side == side
    candle = m5["time"].iloc[-1].to_pydatetime()
    price = setup.level - 0.1 * direction
    _advance(path, m5, candle + timedelta(seconds=40), Gateway(candle, [(price, price + 0.3)] * 9),
             entries_only=True, rule=VWAP)
    (trade,) = _rows(path, VWAP.trades)
    assert trade["side"] == side
    with closing(sqlite3.connect(path)) as db:  # the two rules never share a table
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (EMA.trades,)).fetchone()


@pytest.mark.parametrize("month", [7, 12])
def test_vwap_starts_again_when_the_market_reopens(month: int) -> None:
    reopening = datetime(2026, month, 8, 22 if month == 7 else 23, tzinfo=UTC)
    times = pd.Series(pd.to_datetime([reopening + timedelta(minutes=5 * i) for i in (-25, 0, 1)]))
    day = retest.sessions(times)
    assert list(day == day.shift()) == [False, False, True]


def test_the_jump_at_the_reopening_is_no_cross_and_ends_a_setup(tmp_path: Path) -> None:
    whole = _m5(VWAP_WHOLE)
    touch = _vwap_touches(whole)[0]
    waiting = whole.iloc[:touch]
    assert retest.waiting_retest(waiting, VWAP) is not None
    reopening = datetime(2026, 12, 8, 23, tzinfo=UTC)
    after = whole.iloc[touch:touch + 1].assign(time=pd.Timestamp(reopening))
    m5 = pd.concat([waiting, after], ignore_index=True)
    assert retest.waiting_retest(m5, VWAP) is None
    path = tmp_path / "s.db"
    _advance(path, m5, reopening + timedelta(seconds=40),
             Gateway(reopening, [(3600.0, 3600.3)] * 9), entries_only=True, rule=VWAP)
    assert _rows(path, VWAP.trades) == []


def test_vwap_rule_is_shown_but_stays_out_of_the_totals_the_trial_and_xm(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    at = datetime(2026, 12, 18, 20, tzinfo=UTC)
    with closing(sqlite3.connect(path)) as db, db:
        retest._tables(db, "GOLD", at, VWAP)
        db.execute(f"""INSERT INTO {VWAP.trades}
            (symbol,opened,side,confirmed_at,entry,stop,target,cursor,looked_at,closed,status,pnl)
            VALUES ('GOLD',?,'BUY','x',3700,3690,3710,'x','x',?,'TP',10)""",
                   (at.isoformat(), (at + timedelta(minutes=9)).isoformat()))
        assert VWAP.trades not in _sources(db, "GOLD")[0]
    report = read_focused_trade_history(path, "GOLD", at + timedelta(hours=1))
    assert report["strategies"][VWAP.name]["limited"]["period"]["net_pnl"] == 10
    assert report["combined_days"] == {} and report["entry_hours"] == {}


@pytest.mark.parametrize("sign", [1, -1])
def test_confirmed_retest_waits_for_rejection_and_uses_next_quote(tmp_path, sign):
    frame = _touching(sign)
    candle = frame.time.iloc[-1].to_pydatetime()
    level = retest.waiting_retest(frame.iloc[:-1]).level
    price = level + 2 * sign
    gateway = Gateway(candle, [(level, level + .3)] * 50 + [(price, price + .3)] * 10)
    path = tmp_path / "confirm.db"

    def check(seconds):
        retest.advance_ema_retest_break(
            path, gateway, "GOLD", frame, SPEC, candle + timedelta(seconds=seconds),
            max_spread_points=80, slippage_points=5, entries_only=True,
        )

    check(310)
    assert not _rows(path)
    frame.loc[len(frame)-1, "open"] = level
    frame.loc[len(frame)-1, "close"] = price
    frame.loc[len(frame)-1, "high"] = max(price, level) + .1
    frame.loc[len(frame)-1, "low"] = min(price, level) - .1
    check(290)
    assert not _rows(path)
    check(310)
    check(320)
    trade, = _rows(path)
    assert trade["entry"] == pytest.approx(price + (.3 if sign == 1 else 0))
    assert trade["opened"] == trade["confirmed_at"] == retest._stamp(candle + retest.CANDLE)
