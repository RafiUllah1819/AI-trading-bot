"""Read-only shadow result of the demo strategies sharing one account.

It replays the recorded shadow trades under the demo route's own limits, so it can be compared
with the demo account. Nothing is stored, and no order code is involved.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, NamedTuple


class PortfolioRules(NamedTuple):
    strategies: tuple[str, ...]
    per_strategy: int
    total: int
    trade_risk: float  # most one trade may lose at its stop, in dollars for 0.01 lot
    open_risk: float  # most all open trades together may lose at their stops
    daily_loss: float  # no new trades after losing this much in one UTC day
    window_seconds: int  # one trade per window and side across all strategies


def share_one_account(
    recorded: dict[str, list[dict[str, Any]]], rules: PortfolioRules,
) -> list[dict[str, Any]]:
    """The recorded trades the demo rules would have let through, oldest first.

    Entries found after an outage are left out: the demo account cannot take them, and they
    would fill places that its real trades use.
    """
    offered = sorted(
        ({**trade, "strategy": name, "_opened": datetime.fromisoformat(trade["opened_at"]),
          "_closed": datetime.fromisoformat(trade["closed_at"]) if trade["closed_at"] else None}
         for name in rules.strategies for trade in recorded.get(name, ())
         if not trade.get("recovered")),
        key=lambda trade: (trade["_opened"], trade["strategy"]),
    )
    taken: list[dict[str, Any]] = []
    windows: set[tuple[int, str]] = set()
    for trade in offered:
        opened = trade["_opened"]
        live = [row for row in taken if row["_closed"] is None or row["_closed"] > opened]
        window = (int(opened.timestamp()) // rules.window_seconds, trade["side"])
        lost_today = -sum(
            row["pnl"] or 0.0 for row in taken
            if row["_closed"] is not None and row["_closed"] <= opened
            and row["_closed"].astimezone(UTC).date() == opened.astimezone(UTC).date()
        )
        if (
            trade["risk"] > rules.trade_risk
            or sum(row["strategy"] == trade["strategy"] for row in live) >= rules.per_strategy
            or len(live) >= rules.total
            or sum(row["risk"] for row in live) + trade["risk"] > rules.open_risk
            or window in windows
            or lost_today >= rules.daily_loss
        ):
            continue
        windows.add(window)
        taken.append(trade)
    return [{key: value for key, value in trade.items() if not key.startswith("_")}
            for trade in taken]


def net(trades: Iterable[dict[str, Any]]) -> float:
    return round(sum(trade["pnl"] or 0.0 for trade in trades), 2)
