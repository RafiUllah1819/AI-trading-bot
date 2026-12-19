"""The shared portfolio follows the demo account's limits and changes nothing else."""

import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from goldbot.api.main import _demo_portfolio_rules
from goldbot.config import Settings
from goldbot.experimental.demo_portfolio_view import PortfolioRules, share_one_account
from goldbot.experimental.focused_trade_history import (
    _demo_portfolio,
    _recorded_portfolio_days,
)

START = datetime(2026, 12, 17, 6, tzinfo=UTC)
RULES = PortfolioRules(("a", "b", "c"), 2, 4, 50.0, 200.0, 50.0, 900)


def trade(
    minute: int, *, hold: int | None = 600, side: str = "BUY", risk: float = 10.0, pnl: float = 5.0,
) -> dict[str, object]:
    opened = START + timedelta(minutes=minute)
    return {
        "opened_at": opened.isoformat(), "side": side, "entry": 3600.0, "risk": risk, "pnl": pnl,
        "closed_at": (opened + timedelta(minutes=hold)).isoformat() if hold else None,
    }


def taken(
    rules: PortfolioRules = RULES, **recorded: list[dict[str, object]],
) -> list[tuple[str, int]]:
    return [
        (row["strategy"],
         int((datetime.fromisoformat(row["opened_at"]) - START).total_seconds() // 60))
        for row in share_one_account(recorded, rules)
    ]


def test_several_strategies_hold_trades_together_up_to_the_limits() -> None:
    # The third trade from "a", the fifth overall and an unconnected strategy are left out.
    assert taken(
        a=[trade(0), trade(20), trade(40)], b=[trade(60), trade(80)], c=[trade(100)],
        other=[trade(16)],
    ) == [("a", 0), ("a", 20), ("b", 60), ("b", 80)]


def test_a_place_is_free_once_a_trade_closes() -> None:
    assert taken(a=[trade(0, hold=40), trade(20), trade(40)]) == [("a", 0), ("a", 20), ("a", 40)]


def test_the_same_quarter_hour_and_side_is_taken_once() -> None:
    assert taken(a=[trade(0)], b=[trade(5), trade(6, side="SELL")]) == [("a", 0), ("b", 6)]


def test_an_entry_found_after_an_outage_does_not_take_a_place() -> None:
    missed = [{**trade(minute), "recovered": True} for minute in (0, 20)]
    assert taken(a=[*missed, trade(40)], b=[trade(60)]) == [("a", 40), ("b", 60)]


def test_a_wide_stop_is_refused() -> None:
    assert taken(a=[trade(0, risk=50.01), trade(20, risk=50.0)]) == [("a", 20)]


def test_open_risk_is_limited() -> None:
    rules = RULES._replace(open_risk=25.0)
    assert taken(rules, a=[trade(0)], b=[trade(20)], c=[trade(40)]) == [("a", 0), ("b", 20)]


@pytest.mark.parametrize(("loss", "minutes"), [(-50.0, [0, 18 * 60]), (-49.0, [0, 20, 18 * 60])])
def test_the_daily_loss_stops_new_trades_until_the_next_utc_day(
    loss: float, minutes: list[int],
) -> None:
    rows = [trade(0, hold=10, pnl=loss), trade(20), trade(18 * 60)]
    assert [minute for _, minute in taken(a=rows)] == minutes


def test_days_and_open_trades_leave_the_recorded_rows_alone() -> None:
    rows = [trade(0, hold=30), trade(40, hold=None, pnl=-1.0)]
    before = [dict(row) for row in rows]
    view = _demo_portfolio({"a": rows}, RULES, ["2026-12-17", "2026-12-16"])
    assert view["days"] == {"2026-12-17": {"trades": 1, "net_pnl": 5.0}}
    assert view["period"]["trades"] == len(view["open_trades"]) == len(view["closed_today"]) == 1
    assert rows == before


def test_the_limits_come_from_the_demo_settings() -> None:
    assert _demo_portfolio_rules(Settings(_env_file=None)) is None
    rules = _demo_portfolio_rules(Settings(
        _env_file=None, demo_multi_strategy_enabled=True, demo_multi_strategies=("a",),
        demo_risk_fraction=0.01,
    ))
    assert rules == PortfolioRules(("a",), 2, 4, 50.0, 200.0, 50.0, 900)


def test_recorded_portfolio_days_use_the_pakistan_day_of_the_close() -> None:
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE shadow_profit_trades (symbol, source_id, strategy, side, opened_at,
        entry, stop, target, closed_at, pnl, status)""")
    for number, (closed, pnl) in enumerate((
        ("2026-12-16T18:59:00+00:00", 5.0),  # 11:59 pm in Pakistan
        ("2026-12-16T19:00:00+00:00", -2.0),  # midnight
        ("2026-12-16T20:00:00+00:00", 3.5),
        (None, None),
        ("2026-12-01T10:00:00+00:00", 9.0),  # outside the shown days
    )):
        db.execute(
            "INSERT INTO shadow_profit_trades VALUES ('GOLD',?,'a','BUY',?,1,0,2,?,?,'TP')",
            (str(number), f"2026-12-16T1{number}:00:00+00:00", closed, pnl),
        )
    days = _recorded_portfolio_days(db, "GOLD", ["2026-12-17", "2026-12-16"])
    assert {day: (row["net_pnl"], [trade["id"] for trade in row["trades"]])
            for day, row in days.items()} == {
        "2026-12-17": (1.5, ["2", "1"]), "2026-12-16": (5.0, ["0"]),
    }
