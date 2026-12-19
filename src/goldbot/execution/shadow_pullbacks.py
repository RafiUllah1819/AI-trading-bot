"""Read fresh fixed-exit pullback fills for the protected demo executor."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import Any

from goldbot.config import Settings
from goldbot.experimental.forward_exits import TREND, VWAP

PULLBACK_DEMO_PIPELINE = "FIXED_PULLBACK_DEMO"
PULLBACK_DEMO_STRATEGIES = (TREND, VWAP)


def pullback_demo_candidates(
    settings: Settings, *, now: datetime, activated: datetime,
) -> list[dict[str, Any]]:
    path = settings.experimental_signal_db
    if not settings.demo_shadow_pullbacks_enabled or not path.exists():
        return []
    age = timedelta(seconds=settings.demo_max_signal_age_seconds)
    lower = max(activated, now - age).astimezone(UTC).isoformat()
    upper = now.astimezone(UTC).isoformat()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        # Missing table, or rows saved before the mark existed: nothing is known to be live.
        if "recovered" not in {row[1] for row in db.execute("PRAGMA table_info(forward_exits)")}:
            return []
        rows = db.execute("""
            SELECT strategy,side,opened,entry,stop,target FROM forward_exits
            WHERE symbol=? AND strategy IN (?,?) AND variant='fixed' AND closed IS NULL
              AND recovered=0  -- excludes outage backfills (1) and unknown rows (NULL)
              AND julianday(opened) BETWEEN julianday(?) AND julianday(?)
            ORDER BY julianday(opened),strategy
        """, (settings.symbol, *PULLBACK_DEMO_STRATEGIES, lower, upper)).fetchall()
    candidates = []
    for strategy, side, opened, entry, stop, target in rows:
        if None in (entry, stop, target) or side not in ("BUY", "SELL"):
            continue
        risk = entry - stop if side == "BUY" else stop - entry
        reward = target - entry if side == "BUY" else entry - target
        if risk <= 0 or reward <= 0:
            continue
        stamp = datetime.fromisoformat(opened)
        if not max(activated, now - age) <= stamp <= now:
            continue
        candidates.append({
            "strategy_name": strategy, "pipeline": PULLBACK_DEMO_PIPELINE,
            "direction": side, "event_id": f"{strategy}:{opened}",
            "detection_timestamp": opened, "expiry": (stamp + age).isoformat(),
            "entry": entry, "stop_loss": stop, "take_profit": target,
            "reward_risk": reward / risk, "qualification_status": "QUALIFIED",
            "execution_eligible": True,
        })
    return candidates
