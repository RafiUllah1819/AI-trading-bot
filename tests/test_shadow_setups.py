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
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.experimental.shadow_setups import (
    CLOSURE_RETRIES,
    PORTFOLIO_BE075_SUFFIX,
    TICK_RETRIES,
    ShadowSetup,
    ShadowSetupStore,
    portfolio_breakeven_comparison_candidates,
)

NOW = datetime(2026, 12, 2, 3, 35, tzinfo=UTC)


def _m1_bars(now: datetime) -> pd.DataFrame:
    """Native M1 candles as MT5 returns them at ``now``: the last one is still forming."""
    candles = [
        (NOW - timedelta(minutes=1), 98.9, 99.1, 98.7, 98.8, 60, 20),
        (NOW, 99.8, 101.7, 99.8, 101.7, 60, 20),
        (NOW + timedelta(minutes=1), 101.7, 110.0, 101.7, 110.0, 60, 20),
    ]
    columns = ["time", "open", "high", "low", "close", "tick_volume", "spread"]
    return pd.DataFrame([bar for bar in candles if bar[0] <= now], columns=columns)


def test_shadow_setups_capture_entry_between_polls_and_mark_at_expiry(tmp_path: Path) -> None:
    store = ShadowSetupStore(tmp_path / "signals.db")
    expiry = NOW + timedelta(seconds=50)
    base = {
        "pipeline": "PHASE5_M5",
        "strategy_name": "Momentum",
        "qualification_status": "QUALIFIED",
        "detection_timestamp": (NOW - timedelta(seconds=15)).isoformat(),
        "expiry": expiry.isoformat(),
        "entry": 100.0,
    }
    buy = {**base, "event_id": "buy", "direction": "BUY", "stop_loss": 95.0, "take_profit": 108.0}
    sell = {
        **base, "event_id": "sell", "direction": "SELL", "stop_loss": 105.0, "take_profit": 93.0,
    }
    missed = {**buy, "event_id": "missed", "entry": 99.0}
    stale = {**buy, "event_id": "stale", "historical_signal": True}
    settings = Settings(_env_file=None, max_spread_points=100, fixed_target_volume_lots=0.01)
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 50, 0.01, 0)
    store.register([buy, sell, missed, stale], settings, spec, "USD", NOW)
    gateway = Mock()
    gateway.bars.return_value = _m1_bars(NOW + timedelta(seconds=30))
    gateway.ticks.side_effect = MT5UnavailableError("history timeout")
    with pytest.raises(MT5UnavailableError):
        store.advance(gateway, "GOLD", NOW + timedelta(seconds=30))
    gateway.ticks.side_effect = None
    gateway.ticks.return_value = pd.DataFrame(
        [
            (NOW + timedelta(seconds=15), 100.0, 100.2),
            (NOW + timedelta(seconds=10), 99.8, 100.0),
            (NOW - timedelta(seconds=1), 98.8, 99.0),
        ],
        columns=["time", "bid", "ask"],
    )
    store.advance(gateway, "GOLD", NOW + timedelta(seconds=30))
    before = {r["event_id"]: r["shadow_outcome"] for r in store.dashboard_records(NOW, 10)}
    assert before["buy"]["status"] == "OPEN"
    assert before["buy"]["entry_delay_seconds"] == 25
    assert before["sell"]["entry_delay_seconds"] == 30
    assert before["missed"]["status"] == "WAITING"
    assert "stale" not in before
    assert store.closed_performance(NOW, NOW + timedelta(seconds=30)) == {}
    gateway.ticks.return_value = pd.DataFrame(
        [
            (NOW + timedelta(seconds=48), 101.7, 102.0),
            (NOW + timedelta(seconds=51), 110.0, 110.2),
        ],
        columns=["time", "bid", "ask"],
    )
    gateway.bars.return_value = _m1_bars(NOW + timedelta(seconds=60))
    store.advance(gateway, "GOLD", NOW + timedelta(seconds=60))
    after = {r["event_id"]: r["shadow_outcome"] for r in store.dashboard_records(expiry, 10)}
    assert after["buy"]["status"] == after["sell"]["status"] == "EXPIRED"
    assert after["buy"]["pnl"] == 1.7
    assert after["sell"]["pnl"] == -2.0
    assert after["buy"]["last_mark_at"] == (NOW + timedelta(seconds=48)).isoformat(
        timespec="microseconds",
    )
    assert after["missed"]["status"] == "EXPIRED_NO_ENTRY"
    assert after["missed"]["pnl"] is None
    assert store.closed_performance(NOW, expiry) == {"Momentum": {"trades": 2, "net_pnl": -0.3}}
    history = store.recent_trades(expiry + timedelta(seconds=1))
    assert [trade["id"] for trade in history["Momentum"]] == ["sell", "buy"]
    assert [trade["pnl"] for trade in history["Momentum"]] == [-2.0, 1.7]
    assert len(store.recent_trades(expiry, limit=1)["Momentum"]) == 1
    after_expiry = expiry + timedelta(seconds=1)
    assert store.closed_performance(after_expiry, expiry + timedelta(minutes=1)) == {}
    store.register([buy], settings, spec, "USD", NOW)
    gateway.bars.return_value = _m1_bars(NOW + timedelta(seconds=90))
    store.advance(gateway, "GOLD", NOW + timedelta(seconds=90))
    assert after == {
        r["event_id"]: r["shadow_outcome"] for r in store.dashboard_records(expiry, 10)
    }


def _trail_setup(direction: str, **extra: float) -> ShadowSetup:
    buy = direction == "BUY"
    return ShadowSetup(
        entry=100.0, stop=90.0 if buy else 110.0, target=300.0 if buy else -100.0,
        direction=direction, tolerance=1.0, max_spread=1.0,
        expiry="2026-12-02T09:00:00+00:00", signal_at="2026-12-02T03:00:00+00:00",
        volume=0.01, tick_size=0.01, tick_value_profit=1.0, tick_value_loss=1.0,
        currency="USD", trail_distance=10.0, **extra,
    )


def test_trailing_stop_follows_best_price_and_reports_profit_in_initial_r() -> None:
    setup = _trail_setup("BUY")
    for minute, bid in enumerate((99.8, 105.0, 112.0, 120.0, 113.0, 109.0)):
        setup.observe(f"2026-12-02T03:0{minute}:30+00:00", bid, bid + 0.1)
    # filled at 99.9; best move 20.1 -> stop trailed to ~110.0; the 109 bid is the first
    # tick through it. R is measured against the initial 9.9 risk, not the moved stop.
    assert setup.stop == pytest.approx(110.0)
    assert setup.status == "TRAILING_STOP"
    assert setup.exit_price == 109.0
    assert setup.pnl_r == pytest.approx((109.0 - 99.9) / 9.9, abs=0.001)


def test_trailing_stop_never_moves_against_a_sell_and_stays_off_below_one_r() -> None:
    setup = _trail_setup("SELL")
    for minute, bid in enumerate((100.0, 96.0, 99.0, 103.0)):
        setup.observe(f"2026-12-02T03:0{minute}:30+00:00", bid, bid + 0.1)
    assert setup.stop == 110.0 and setup.status == "OPEN"  # best move only ~4: trail inactive
    setup.observe("2026-12-02T03:09:30+00:00", 110.5, 110.6)
    assert setup.status == "SL"


def test_portfolio_comparison_uses_actual_fill_risk_and_locks_positive_profit(
    tmp_path: Path,
) -> None:
    setup = ShadowSetup(
        entry=100.0, stop=90.0, target=115.0, direction="BUY", tolerance=1.0,
        max_spread=1.0, expiry="2026-12-02T09:00:00+00:00",
        signal_at="2026-12-02T03:00:00+00:00", volume=0.01, tick_size=0.01,
        tick_value_profit=1.0, tick_value_loss=1.0, currency="USD",
        breakeven_trigger_r=0.75, breakeven_lock_distance=0.10,
    )
    setup.observe("2026-12-02T03:00:01+00:00", 99.9, 100.0)
    setup.observe("2026-12-02T03:01:00+00:00", 107.49, 107.59)
    assert setup.breakeven is False and setup.stop == 90.0
    setup.observe("2026-12-02T03:01:01+00:00", 107.5, 107.6)
    assert setup.breakeven is True and setup.stop == pytest.approx(100.1)
    setup.observe("2026-12-02T03:02:00+00:00", 100.05, 100.15)
    assert setup.status == "BREAKEVEN_STOP" and setup.pnl == pytest.approx(0.05)


def test_portfolio_comparison_candidates_are_forward_only_and_shadow_only(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None, symbol="GOLD", portfolio_breakeven_shadow_enabled=True,
        demo_portfolio_strategies=("m5_opening_range_breakout", "m1_trend_pullback"),
    )
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    candidate = {
        "event_id": "orb", "strategy_name": "m5_opening_range_breakout",
        "strategy_version": "1", "pipeline": "PHASE5_M5", "direction": "BUY",
        "detection_timestamp": NOW.isoformat(), "entry": 100.0, "stop_loss": 90.0,
        "take_profit": 115.0, "qualification_status": "QUALIFIED",
    }
    copies = portfolio_breakeven_comparison_candidates(
        tmp_path / "signals.db", [candidate], settings, spec, NOW,
    )
    assert len(copies) == 1
    assert copies[0]["event_id"] == "orb:be075"
    assert copies[0]["strategy_name"].endswith(PORTFOLIO_BE075_SUFFIX)
    assert copies[0]["virtual_breakeven_trigger_r"] == 0.75
    assert copies[0]["virtual_breakeven_lock_distance"] == pytest.approx(0.1)
    assert copies[0]["execution_eligible"] is copies[0]["orders_available"] is False
    earlier = {**candidate, "event_id": "old", "detection_timestamp": (
        NOW - timedelta(seconds=1)
    ).isoformat()}
    assert portfolio_breakeven_comparison_candidates(
        tmp_path / "signals.db", [earlier], settings, spec, NOW + timedelta(seconds=1),
    ) == []


MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
OPEN_AT = datetime(2026, 12, 8, 6, 35, tzinfo=UTC)  # Tuesday, normal trading hours


class _Market:
    """One tick per second-half minute; ``hidden`` ticks or bars are not supplied by MT5."""

    def __init__(self, start: datetime, end: datetime, *, price: float = 100.0) -> None:
        self.minutes = [start + i * MINUTE for i in range(int((end - start) / MINUTE))]
        self.prices = dict.fromkeys(self.minutes, price)
        self.hidden_ticks: set[datetime] = set()
        self.hidden_bars: set[datetime] = set()

    def between(self, start: datetime, end: datetime) -> set[datetime]:
        return {m for m in self.minutes if start <= m < end}

    def close(self, start: datetime, end: datetime) -> None:
        gone = self.between(start, end)
        self.minutes = [m for m in self.minutes if m not in gone]

    def at(self, now: datetime) -> Mock:
        def ticks(
            symbol: str, start: datetime, end: datetime, *, allow_empty: bool,
        ) -> pd.DataFrame:
            rows = [
                (m + timedelta(seconds=30), self.prices[m], self.prices[m] + 0.5)
                for m in self.minutes if m not in self.hidden_ticks
                and start <= m + timedelta(seconds=30) <= min(end, now)
            ]
            return pd.DataFrame(rows, columns=["time", "bid", "ask"])

        def bars(symbol: str, timeframe: Timeframe, count: int) -> pd.DataFrame:
            assert timeframe == Timeframe.M1
            shown = [m for m in self.minutes if m <= now and m not in self.hidden_bars]
            return pd.DataFrame({"time": pd.to_datetime(shown[-count:], utc=True)})

        gateway = Mock()
        gateway.ticks.side_effect = ticks
        gateway.bars.side_effect = bars
        return gateway


def _open_trade(
    path: Path, event_id: str, cursor: datetime, *, expiry: datetime, target: float = 103.0,
) -> None:
    stamp = cursor.isoformat(timespec="microseconds")
    setup = ShadowSetup(
        entry=100.5, stop=93.0, target=target, direction="BUY", tolerance=1.0, max_spread=1.0,
        expiry=expiry.isoformat(timespec="microseconds"), signal_at=stamp, volume=0.01,
        tick_size=0.01, tick_value_profit=1.0, tick_value_loss=1.0, currency="USD",
        status="OPEN", entry_at=stamp, entry_price=100.5, last_mark=100.0, last_mark_at=stamp,
    )
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS setup_shadow_outcomes (
            event_id TEXT PRIMARY KEY, cursor_at TEXT, expiry TEXT, candidate TEXT, outcome TEXT,
            closed_at TEXT)""")
        db.execute("INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?,?,NULL)", (
            event_id, stamp, setup.expiry, json.dumps({"strategy_name": "Momentum"}),
            json.dumps(asdict(setup)),
        ))


def _state(path: Path, event_id: str = "trade") -> tuple[datetime, ShadowSetup]:
    with closing(sqlite3.connect(path)) as db:
        cursor, outcome = db.execute(
            "SELECT cursor_at, outcome FROM setup_shadow_outcomes WHERE event_id=?", (event_id,),
        ).fetchone()
    return datetime.fromisoformat(cursor), ShadowSetup(**json.loads(outcome))


def test_missing_ticks_after_an_outage_wait_and_then_give_the_true_exit(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    market = _Market(OPEN_AT - HOUR, OPEN_AT + 5 * HOUR)
    market.prices[OPEN_AT + 20 * MINUTE] = 104.0  # target, reached while the PC slept
    market.prices[OPEN_AT + 60 * MINUTE] = 92.0  # stop, later
    market.hidden_ticks = market.between(OPEN_AT, OPEN_AT + 50 * MINUTE)
    _open_trade(path, "trade", OPEN_AT, expiry=OPEN_AT + 2 * HOUR)
    store = ShadowSetupStore(path)
    resumed = OPEN_AT + 3 * HOUR
    for cycle in range(3):
        store.advance(market.at(resumed), "GOLD", resumed + cycle * MINUTE)
    cursor, trade = _state(path)
    assert (cursor, trade.status, trade.tick_retries) == (OPEN_AT, "OPEN", 3)

    market.hidden_ticks = set()
    store.advance(market.at(resumed), "GOLD", resumed + 3 * MINUTE)
    _, trade = _state(path)
    assert trade.status == "TP" and trade.exit_price == 104.0
    assert trade.tick_retries == 0


def test_expiry_is_not_priced_from_before_a_hole_in_the_ticks(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    market = _Market(OPEN_AT - HOUR, OPEN_AT + 5 * HOUR)
    for minute in market.between(OPEN_AT + 12 * MINUTE, OPEN_AT + 5 * HOUR):
        market.prices[minute] = 102.0
    # Ticks stop after ten minutes and come back after the expiry.
    market.hidden_ticks = market.between(OPEN_AT + 10 * MINUTE, OPEN_AT + 40 * MINUTE)
    _open_trade(path, "trade", OPEN_AT, expiry=OPEN_AT + 30 * MINUTE)
    store = ShadowSetupStore(path)
    resumed = OPEN_AT + 3 * HOUR
    for _ in range(3):
        store.advance(market.at(resumed), "GOLD", resumed)
    cursor, trade = _state(path)
    assert cursor == OPEN_AT + 9 * MINUTE + timedelta(seconds=30)
    assert trade.status == "OPEN"
    market.hidden_ticks = set()
    store.advance(market.at(resumed), "GOLD", resumed)
    _, trade = _state(path)
    assert trade.status == "EXPIRED" and trade.pnl == 1.5


def test_ticks_that_never_arrive_end_as_a_data_gap_without_a_result(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    market = _Market(OPEN_AT - HOUR, OPEN_AT + 5 * HOUR)
    market.hidden_ticks = market.between(OPEN_AT, OPEN_AT + HOUR)
    _open_trade(path, "trade", OPEN_AT, expiry=OPEN_AT + 2 * HOUR)
    store = ShadowSetupStore(path)
    resumed = OPEN_AT + 3 * HOUR
    for _ in range(TICK_RETRIES - 1):
        store.advance(market.at(resumed), "GOLD", resumed)
    assert _state(path)[1].status == "OPEN"
    store.advance(market.at(resumed), "GOLD", resumed)
    _, trade = _state(path)
    assert trade.status == "DATA_GAP"
    assert trade.pnl is None and trade.exit_price is None
    assert store.closed_performance(OPEN_AT - HOUR, resumed) == {}


def test_a_stuck_setup_neither_blocks_newer_ones_nor_skips_its_own_gap(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    market = _Market(OPEN_AT - HOUR, OPEN_AT + 5 * HOUR)
    market.hidden_ticks = market.between(OPEN_AT, OPEN_AT + HOUR)
    newer = OPEN_AT + 2 * HOUR
    market.prices[newer + 5 * MINUTE] = 104.0
    _open_trade(path, "old", OPEN_AT, expiry=OPEN_AT + 4 * HOUR)
    _open_trade(path, "new", newer, expiry=newer + HOUR)
    now = newer + 10 * MINUTE
    ShadowSetupStore(path).advance(market.at(now), "GOLD", now)
    assert _state(path, "new")[1].status == "TP"
    cursor, old = _state(path, "old")
    assert (cursor, old.status, old.tick_retries) == (OPEN_AT, "OPEN", 1)


def test_usual_closes_pass_at_once_and_a_closed_market_just_waits(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    friday_close = datetime(2026, 12, 11, 21, 58, tzinfo=UTC)
    reopen = datetime(2026, 12, 13, 23, 0, tzinfo=UTC)
    market = _Market(friday_close - HOUR, reopen + HOUR)
    market.close(friday_close, reopen)
    cursor = friday_close - timedelta(seconds=30)
    _open_trade(path, "trade", cursor, expiry=friday_close + HOUR)
    store = ShadowSetupStore(path)
    store.advance(market.at(reopen - HOUR), "GOLD", reopen - HOUR)
    assert _state(path)[0] == cursor and _state(path)[1].tick_retries == 0

    now = reopen + 2 * MINUTE
    store.advance(market.at(now), "GOLD", now)
    _, trade = _state(path)
    assert trade.status == "EXPIRED" and trade.pnl == -0.5  # last price before the weekend


def test_an_unexpected_closure_is_accepted_only_after_retries(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    market = _Market(OPEN_AT - HOUR, OPEN_AT + 5 * HOUR)
    closed = market.between(OPEN_AT, OPEN_AT + 2 * HOUR)
    market.hidden_ticks = market.hidden_bars = closed
    _open_trade(path, "trade", OPEN_AT, expiry=OPEN_AT + HOUR)
    store = ShadowSetupStore(path)
    now = OPEN_AT + 3 * HOUR
    for _ in range(CLOSURE_RETRIES):
        store.advance(market.at(now), "GOLD", now)
    assert _state(path)[1].status == "OPEN"
    store.advance(market.at(now), "GOLD", now)
    assert _state(path)[1].status == "EXPIRED"


def test_a_tick_delivered_late_is_still_seen_on_the_next_cycle(tmp_path: Path) -> None:
    path = tmp_path / "signals.db"
    market = _Market(OPEN_AT - HOUR, OPEN_AT + HOUR)
    late = OPEN_AT + 5 * MINUTE
    market.prices[late] = 104.0
    market.hidden_ticks = {late}
    _open_trade(path, "trade", OPEN_AT, expiry=OPEN_AT + HOUR)
    store = ShadowSetupStore(path)
    now = late + timedelta(seconds=31)
    store.advance(market.at(now), "GOLD", now)
    assert _state(path)[1].status == "OPEN"
    market.hidden_ticks = set()
    store.advance(market.at(now + MINUTE), "GOLD", now + MINUTE)
    assert _state(path)[1].status == "TP"
