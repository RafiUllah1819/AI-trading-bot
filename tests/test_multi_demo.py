"""The multi-strategy demo route: what it may follow, how much it may hold, when it closes."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from goldbot.api.main import _demo_strategies, _strategy_registry
from goldbot.config import Settings
from goldbot.execution.demo import attempt_demo_execution
from goldbot.execution.multi_demo import (
    MULTI_DEMO_PIPELINE,
    MULTI_DEMO_RULES,
    close_expired_multi_positions,
    multi_demo_candidates,
    multi_demo_problem,
)
from goldbot.experimental.focused_trade_history import limit_open_trades

NOW = datetime(2026, 12, 17, 10, 0, 30, tzinfo=UTC)
M15, M30, ORB, TREND, VWAP, CROSS = MULTI_DEMO_RULES


def settings(tmp_path: Path, **updates: object) -> Settings:
    values: dict[str, object] = {
        "symbol": "GOLD", "allowed_demo_logins": (100,), "allowed_demo_servers": ("XM-Demo",),
        "experimental_signal_db": tmp_path / "shadow.db", "demo_execution_db": tmp_path / "demo.db",
        "demo_auto_execution_enabled": True, "demo_multi_strategy_enabled": True,
        "demo_multi_strategies": (M15, M30, ORB, TREND, VWAP, CROSS), "demo_risk_fraction": 0.01,
    }
    return Settings(_env_file=None, **{**values, **updates})


class Broker:
    SYMBOL_TRADE_MODE_FULL = 4
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
    ORDER_TIME_GTC, ORDER_FILLING_IOC = 0, 1
    TRADE_RETCODE_DONE = 10009
    ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2

    def __init__(self, equity: float = 5000.0, margin_mode: int = 2) -> None:
        self.sent: list[dict[str, object]] = []
        self.positions: list[SimpleNamespace] = []
        self.equity, self.margin_mode, self.now = equity, margin_mode, NOW

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=100, server="XM-Demo", trade_mode=0, trade_allowed=True, trade_expert=True,
            balance=self.equity, equity=self.equity, currency="USD", margin_mode=self.margin_mode,
        )

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(trade_allowed=True)

    def symbol_info(self, symbol: str) -> SimpleNamespace:
        return SimpleNamespace(
            trade_mode=4, point=0.01, trade_tick_size=0.01, trade_tick_value=1.0,
            trade_tick_value_loss=1.0, trade_stops_level=0, volume_step=0.001, volume_min=0.01,
            volume_max=50.0, digits=2,
        )

    def symbol_select(self, symbol: str, select: bool) -> bool:
        return True

    def positions_get(self, symbol: str) -> list[SimpleNamespace]:
        return self.positions

    def symbol_info_tick(self, symbol: str) -> SimpleNamespace:
        return SimpleNamespace(bid=3600.0, ask=3600.5, time_msc=int(self.now.timestamp() * 1000))

    def order_check(self, order: dict[str, object]) -> SimpleNamespace:
        return SimpleNamespace(retcode=0)

    def order_send(self, order: dict[str, object]) -> SimpleNamespace:
        self.sent.append(order)
        return SimpleNamespace(retcode=10009, order=len(self.sent), deal=len(self.sent))

    def hold(self, strategy: str, *, side: int = 1, risk: float = 15.0, minutes: int = 30) -> None:
        self.positions.append(SimpleNamespace(
            ticket=900 + len(self.positions), magic=MULTI_DEMO_RULES[strategy].magic, type=side,
            price_open=3600.0, sl=0.0 if risk == 0 else 3600.0 + (risk if side else -risk),
            volume=0.01, profit=0.0,
            time_msc=int((self.now - timedelta(minutes=minutes)).timestamp() * 1000),
        ))


def entry(
    strategy: str = M15, *, side: str = "SELL", risk: float = 15.0, reward: float = 22.5,
    seconds: int = 60, event: str = "a",
) -> dict[str, object]:
    price, sign = (3600.5, 1) if side == "BUY" else (3600.0, -1)
    opened = NOW - timedelta(seconds=seconds)
    return {
        "event_id": event, "strategy_name": strategy, "pipeline": MULTI_DEMO_PIPELINE,
        "direction": side, "detection_timestamp": opened.isoformat(),
        "expiry": (opened + timedelta(minutes=6)).isoformat(), "entry": price,
        "stop_loss": price - sign * risk, "take_profit": price + sign * reward,
        "reward_risk": reward / risk, "qualification_status": "QUALIFIED",
        "execution_eligible": True,
    }


def reasons(result: object) -> dict[str, int]:
    return result.details["skip_reasons"]  # type: ignore[attr-defined]


def test_it_is_off_by_default(tmp_path: Path) -> None:
    assert Settings(_env_file=None).demo_multi_strategy_enabled is False
    mt5 = Broker()
    result = attempt_demo_execution(
        settings(tmp_path, demo_multi_strategy_enabled=False), [entry()], mt5=mt5, now=NOW,
    )
    assert result.status == "SKIPPED" and not mt5.sent


@pytest.mark.parametrize("strategy", list(MULTI_DEMO_RULES))
def test_each_strategy_sends_a_protected_order_under_its_own_identifier(
    tmp_path: Path, strategy: str,
) -> None:
    mt5 = Broker()
    reward = 15.0 if strategy in (TREND, VWAP) else 22.5  # pullbacks risk $15 to make $15
    result = attempt_demo_execution(
        settings(tmp_path), [entry(strategy, reward=reward)], mt5=mt5, now=NOW,
    )
    assert result.status == "FILLED"
    [order] = mt5.sent
    assert order["magic"] == MULTI_DEMO_RULES[strategy].magic
    assert (order["volume"], order["sl"], order["tp"]) == (0.01, 3615.0, 3600.0 - reward)


def test_it_opens_more_than_one_trade_but_not_a_third_for_one_strategy(tmp_path: Path) -> None:
    mt5 = Broker()
    mt5.hold(M15)
    s = settings(tmp_path)
    assert attempt_demo_execution(s, [entry()], mt5=mt5, now=NOW).status == "FILLED"
    mt5.hold(M15)
    blocked = attempt_demo_execution(s, [entry(side="BUY", event="b")], mt5=mt5, now=NOW)
    assert reasons(blocked) == {"strategy already has its maximum open trades": 1}
    other = attempt_demo_execution(s, [entry(M30, side="BUY", event="c")], mt5=mt5, now=NOW)
    assert other.status == "FILLED"


def test_four_open_trades_is_the_limit_whoever_opened_them(tmp_path: Path) -> None:
    mt5 = Broker()
    for strategy in (M15, M30, ORB, TREND):
        mt5.hold(strategy)
    mt5.positions[0].magic = 1  # opened by hand
    result = attempt_demo_execution(settings(tmp_path), [entry()], mt5=mt5, now=NOW)
    assert result.reason == "maximum open XAUUSD positions reached" and not mt5.sent


@pytest.mark.parametrize(("equity", "held", "risk", "reason"), [
    (5000.0, (90.0, 90.0), 25.0, "total open risk limit reached"),  # 180 + 25 > 4% of 5,000
    (5000.0, (90.0, 90.0), 20.0, None),
    (5000.0, (0.0,), 15.0, "an open position has no stop loss"),
    (844.33, (), 15.0, "broker minimum lot exceeds risk budget"),
    (2000.0, (), 25.0, "broker minimum lot exceeds risk budget"),
])
def test_risk_limits(
    tmp_path: Path, equity: float, held: tuple[float, ...], risk: float, reason: str | None,
) -> None:
    mt5 = Broker(equity)
    for strategy, amount in zip((M30, ORB), held, strict=False):
        mt5.hold(strategy, risk=amount)
    result = attempt_demo_execution(
        settings(tmp_path), [entry(risk=risk, reward=risk * 1.5)], mt5=mt5, now=NOW,
    )
    if reason is None:
        assert result.status == "FILLED"
    else:
        assert reasons(result) == {reason: 1} and not mt5.sent


def test_one_order_per_quarter_hour_and_side_without_blocking_the_other_side(
    tmp_path: Path,
) -> None:
    mt5, s = Broker(), settings(tmp_path)
    assert attempt_demo_execution(s, [entry()], mt5=mt5, now=NOW).status == "FILLED"
    again = attempt_demo_execution(s, [entry(M30, event="b")], mt5=mt5, now=NOW)
    assert reasons(again) == {"setup already submitted or reserved": 1}
    both = [entry(seconds=50), entry(ORB, side="BUY", event="c", seconds=60)]
    assert attempt_demo_execution(s, both, mt5=mt5, now=NOW).status == "FILLED"
    assert [order["type"] for order in mt5.sent] == [1, 0]


def test_the_quarter_hour_rule_ignores_the_shorter_shared_setting(tmp_path: Path) -> None:
    mt5, s = Broker(), settings(tmp_path, demo_duplicate_window_seconds=60)
    first = entry(seconds=20, event="a")
    assert attempt_demo_execution(s, [first], mt5=mt5, now=NOW).status == "FILLED"
    mt5.now = later = NOW + timedelta(minutes=5)
    second = {**entry(M30, event="b"),
              "detection_timestamp": (later - timedelta(seconds=20)).isoformat(),
              "expiry": (later + timedelta(minutes=5)).isoformat()}
    result = attempt_demo_execution(s, [second], mt5=mt5, now=later)
    assert reasons(result) == {"setup already submitted or reserved": 1}
    mt5.now = later = NOW + timedelta(minutes=16)
    third = {**second, "event_id": "c",
             "detection_timestamp": (later - timedelta(seconds=20)).isoformat(),
             "expiry": (later + timedelta(minutes=5)).isoformat()}
    assert attempt_demo_execution(s, [third], mt5=mt5, now=later).status == "FILLED"


def test_daily_loss_limit_still_stops_new_trades(tmp_path: Path) -> None:
    mt5, s = Broker(), settings(tmp_path)
    assert attempt_demo_execution(s, [entry()], mt5=mt5, now=NOW).status == "FILLED"
    mt5.equity = 4949.0
    result = attempt_demo_execution(s, [entry(M30, side="BUY", event="b")], mt5=mt5, now=NOW)
    assert reasons(result) == {"daily equity drawdown limit reached": 1}


def test_a_netting_account_is_refused(tmp_path: Path) -> None:
    mt5 = Broker(margin_mode=0)
    result = attempt_demo_execution(settings(tmp_path), [entry()], mt5=mt5, now=NOW)
    assert result.status == "BLOCKED" and "hedging" in result.reason and not mt5.sent


@pytest.mark.parametrize("updates", [
    {"demo_multi_strategies": ()},
    {"demo_multi_strategies": ("m1_micro_momentum",)},
    {"demo_shadow_portfolio_enabled": True},
    {"demo_shadow_pullbacks_enabled": True},
    {"demo_unprotected_test_mode": True},
    {"demo_daily_loss_limit_enabled": False},
    {"demo_fixed_profit_target_usd": 2.5},
    {"demo_max_lot": 0.02},
])
def test_unsafe_settings_are_refused(tmp_path: Path, updates: dict[str, object]) -> None:
    s, mt5 = settings(tmp_path, **updates), Broker()
    assert multi_demo_problem(s)
    assert attempt_demo_execution(s, [entry()], mt5=mt5, now=NOW).status in ("BLOCKED", "SKIPPED")
    assert not mt5.sent


def test_positions_close_at_the_time_limit_of_their_shadow_trades(tmp_path: Path) -> None:
    mt5 = Broker()
    mt5.hold(M15, minutes=241)
    mt5.hold(M30, minutes=239)
    mt5.hold(ORB, minutes=181)
    mt5.hold(TREND, minutes=900)
    mt5.hold(VWAP, minutes=900)
    mt5.hold(CROSS, minutes=241)
    mt5.hold(M15, minutes=900)
    mt5.positions[-1].magic = 1  # not ours
    closed = close_expired_multi_positions(settings(tmp_path), mt5=mt5, now=NOW)
    assert [(row["strategy"], row["status"]) for row in closed] == [
        (M15, "CLOSED"), (ORB, "CLOSED"), (CROSS, "CLOSED"),
    ]
    assert [order["position"] for order in mt5.sent] == [900, 902, 905]


def test_position_age_allows_for_the_broker_clock(tmp_path: Path) -> None:
    mt5 = Broker()
    mt5.hold(M15, minutes=241 - 120)  # the broker clock runs two hours ahead
    s = settings(tmp_path, mt5_tick_timestamp_offset_seconds=7200)
    mt5.now = NOW + timedelta(hours=2)
    assert [row["status"] for row in close_expired_multi_positions(s, mt5=mt5, now=NOW)] == [
        "CLOSED",
    ]


@pytest.mark.parametrize(("change", "found"), [
    ({}, [M15, TREND]),
    ({"vwap": 0}, [M15, TREND, VWAP]),
    ({"vwap": 0, "names": (VWAP, CROSS)}, [VWAP]),  # only the listed strategies
    ({"vwap": 1}, [M15, TREND]),
    ({"setup": True}, [TREND]),  # recovered after an outage
    ({"setup": None}, [TREND]),  # mark missing
    ({"trend": 1}, [M15]),
    ({"trend": None}, [M15]),
    ({"since": NOW - timedelta(seconds=30)}, []),  # monitor was not watching at entry
    ({"activated": NOW}, []),  # entered before the demo monitor started
    ({"status": "WAITING"}, [TREND]),
])
def test_only_live_entries_are_followed(
    tmp_path: Path, change: dict[str, object], found: list[str],
) -> None:
    s = settings(tmp_path)
    if "names" in change:
        s = settings(tmp_path, demo_multi_strategies=change["names"])
    opened = (NOW - timedelta(seconds=90)).isoformat()
    outcome = {
        "status": change.get("status", "OPEN"), "direction": "SELL", "entry_at": opened,
        "entry_price": 3600.0, "stop": 3615.0, "target": 3577.5,
    }
    if change.get("setup", False) is not None:
        outcome["recovered"] = change.get("setup", False)
    with closing(sqlite3.connect(s.experimental_signal_db)) as db, db:
        db.execute("CREATE TABLE shadow_watch (symbol, since, polled_at, routine_seconds)")
        db.execute("INSERT INTO shadow_watch VALUES ('GOLD',?,?,120)", (
            change.get("since", NOW - timedelta(hours=1)).isoformat(),  # type: ignore[attr-defined]
            NOW.isoformat(),
        ))
        db.execute("""CREATE TABLE setup_shadow_outcomes
            (event_id, candidate, outcome, closed_at)""")
        db.execute("INSERT INTO setup_shadow_outcomes VALUES ('one',?,?,NULL)",
                   (json.dumps({"strategy_name": M15}), json.dumps(outcome)))
        db.execute("INSERT INTO setup_shadow_outcomes VALUES ('two',?,?,NULL)",
                   (json.dumps({"strategy_name": "m1_micro_momentum"}), json.dumps(outcome)))
        db.execute("""CREATE TABLE forward_exits (symbol, strategy, opened, variant, side, entry,
            stop, target, closed, recovered)""")
        db.execute("""INSERT INTO forward_exits
            VALUES ('GOLD',?,?,'fixed','SELL',3600,3615,3585,NULL,?)""",
                   (TREND, opened, change.get("trend", 0)))
        if "vwap" in change:
            db.execute("""INSERT INTO forward_exits
                VALUES ('GOLD',?,?,'fixed','BUY',3600,3585,3615,NULL,?)""",
                       (VWAP, opened, change["vwap"]))
    rows = multi_demo_candidates(
        s, now=NOW, activated=change.get("activated", NOW - timedelta(hours=1)),  # type: ignore[arg-type]
    )
    assert [row["strategy_name"] for row in rows] == found


def test_dashboard_label_follows_the_route(tmp_path: Path) -> None:
    assert _demo_strategies(settings(tmp_path)) == [M15, M30, ORB, TREND, VWAP, CROSS]
    assert _demo_strategies(settings(tmp_path, demo_shadow_portfolio_enabled=True)) == []


@pytest.mark.parametrize(("payload", "age", "active"), [
    ({"multi_strategy": True}, 30, True),
    ({"multi_strategy": True}, 600, False),  # the monitor has stopped
    ({"shadow_portfolio": True}, 30, False),  # the monitor still runs the old mode
])
def test_registry_shows_the_mode_only_while_its_monitor_runs(
    tmp_path: Path, payload: dict[str, bool], age: int, active: bool,
) -> None:
    logged = datetime.now(UTC) - timedelta(seconds=age)
    audit = [{"event_type": "demo_execution_cycle", "logged_at": logged.isoformat(),
              "payload": payload}]
    rows = {row["id"]: row for row in _strategy_registry(settings(tmp_path), {}, audit)}
    assert rows["multi_strategy_demo"]["can_execute"] is active
    assert rows["shadow_profit_portfolio"]["can_execute"] is False


def test_the_page_takes_a_new_trade_only_after_one_closes() -> None:
    def trade(opened: int, closed: int | None) -> dict[str, object]:
        return {
            "opened_at": (NOW + timedelta(minutes=opened)).isoformat(),
            "closed_at": None if closed is None else (NOW + timedelta(minutes=closed)).isoformat(),
        }

    first, second, third, fourth, fifth = (
        trade(0, 30), trade(5, None), trade(10, 20), trade(30, None), trade(40, None),
    )
    # Two are open when the third arrives; the first has just closed when the fourth does.
    assert limit_open_trades([fifth, fourth, third, second, first]) == [first, second, fourth]
