import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from goldbot.domain import SymbolSpec
from goldbot.experimental.opening_range_trial import (
    STRATEGY,
    advance_opening_range_trial,
    read_opening_range_trial,
)
from goldbot.experimental.shadow_setups import ShadowSetup, _stamp


def test_opening_range_trial_keeps_independent_position_slots(tmp_path: Path) -> None:
    path = tmp_path / "trial.db"
    clock = datetime(2026, 12, 12, 10, tzinfo=UTC)

    def at(seconds: int) -> datetime:
        return clock + timedelta(seconds=seconds)

    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    gateway = Mock()
    ticks = pd.DataFrame(
        [(at(15), 112.0, 112.5), (at(30), 89.75, 90.25)],
        columns=["time", "bid", "ask"],
    )
    gateway.ticks.side_effect = lambda _, start, end, **kw: ticks.loc[
        (ticks.time >= start) & (ticks.time <= end)
    ]
    advance_opening_range_trial(path, gateway, "GOLD", spec, at(0))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE setup_shadow_outcomes (
            event_id TEXT PRIMARY KEY, cursor_at TEXT, candidate TEXT, outcome TEXT, closed_at TEXT
        )""")
        for ident, opened, closed in (("previous", -1, 4), ("first", 5, 50),
                                     ("blocked", 10, 55), ("next_fixed", 20, 60)):
            source = ShadowSetup(
                entry=100, stop=80, target=130, direction="BUY", tolerance=1, max_spread=1,
                expiry=_stamp(at(100)), signal_at=_stamp(at(opened)),
                volume=0.01, tick_size=0.01, tick_value_profit=1.0,
                tick_value_loss=1.0, currency="USD", entry_price=100,
                entry_at=_stamp(at(opened)),
            )
            source.close("TP", _stamp(at(closed)), 130)
            db.execute("INSERT INTO setup_shadow_outcomes VALUES (?,?,?,?,?)",
                       (ident, _stamp(at(70)), json.dumps({"strategy_name": STRATEGY}),
                        json.dumps(asdict(source)), source.closed_at))
    for _ in range(2):
        advance_opening_range_trial(path, gateway, "GOLD", spec, at(70))
    result = read_opening_range_trial(path, "GOLD")
    assert result is not None
    assert result["original"]["entries"] == 1
    assert result["original"]["net_pnl"] == 30
    assert result["fixed"]["entries"] == 2
    assert result["fixed"]["net_pnl"] == -0.25
    assert [trade["pnl"] for trade in result["fixed"]["recent"]] == [-10.25, 10]
    assert all(t["stop"] == 90 and t["target"] == 110 for t in result["fixed"]["recent"])
