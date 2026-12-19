import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from goldbot.config import Settings
from goldbot.execution.portfolio_demo import PORTFOLIO_DEMO_MAGIC
from goldbot.execution.strategy_history import demo_strategy_history


def test_history_links_broker_fills_and_counts_only_fully_closed_positions(tmp_path: Path) -> None:
    now = datetime(2026, 12, 2, 6, tzinfo=UTC)
    settings = Settings(
        _env_file=None, symbol="GOLD", demo_execution_db=tmp_path / "execution.db",
        micro_scalper_audit_db=tmp_path / "micro.db", mt5_tick_timestamp_offset_seconds=7200,
    )
    with sqlite3.connect(settings.demo_execution_db) as db:
        db.execute("""
            CREATE TABLE execution_cycles (ticket, details_json, status, checked_at)
        """)
        db.executemany("INSERT INTO execution_cycles VALUES (?, ?, 'FILLED', ?)", [
            (101, json.dumps({"strategy": "momentum", "broker_deal": 1}), now.isoformat()),
            (102, json.dumps({"strategy": "rsi", "broker_deal": 2}), now.isoformat()),
        ])
    tick_time = int((now + timedelta(hours=1)).timestamp() * 1000)

    def deal(
        ticket: int, position: int, entry: int, volume: float, *, profit: float = 0,
        commission: float = 0, manual: bool = False, magic: int | None = None,
        reason: int | None = None, price: float = 3500.0,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            ticket=ticket, position_id=position, order=position, entry=entry, volume=volume,
            profit=profit, commission=commission, fee=0, swap=0, type=int(entry != 0),
            magic=magic or (0 if manual else settings.demo_magic_number),
            reason=reason if reason is not None else 0 if manual else 3,
            symbol="GOLD", time_msc=tick_time + ticket, price=price,
        )

    gateway = Mock()
    gateway.deals.return_value = [
        deal(1, 101, 0, 0.02, commission=-0.1),
        deal(4, 101, 1, 0.01, profit=2.0),
        deal(5, 101, 3, 0.01, profit=1.5, commission=-0.1, manual=True),
        deal(2, 102, 0, 0.02),
        deal(6, 102, 1, 0.01, profit=1.0),
        deal(3, 103, 0, 0.01, manual=True),
        # A portfolio trade whose stop had been moved into profit, and one that hit its stop.
        deal(7, 104, 0, 0.01, magic=PORTFOLIO_DEMO_MAGIC),
        deal(8, 104, 1, 0.01, profit=8.41, reason=4, price=3508.41),
        deal(9, 105, 0, 0.01, magic=PORTFOLIO_DEMO_MAGIC),
        deal(10, 105, 1, 0.01, profit=-5.0, reason=4, price=3495.0),
    ]
    gateway.positions.return_value = [SimpleNamespace(
        identifier=102, ticket=102, profit=1.2, swap=-0.1, sl=3490.0, tp=3512.0,
    )]
    report = demo_strategy_history(gateway, settings, now, "USD")
    positions = {trade["ticket"]: trade for trade in report["recent"]}
    assert set(positions) == {101, 102, 104, 105}
    lock, stop, still = positions[104], positions[105], positions[102]
    assert (lock["portfolio"], lock["closed_by"], lock["exit"]) == (True, "LOCK", 3508.41)
    assert lock["closed_at"] == (now - timedelta(hours=1) + timedelta(milliseconds=8)).isoformat()
    assert (stop["closed_by"], positions[101]["closed_by"]) == ("SL", "HAND")
    assert (positions[101]["portfolio"], "closed_at" in still) == (False, False)
    assert (still["floating_pnl"], still["stop"], still["target"]) == (1.1, 3490.0, 3512.0)
    assert positions[101]["strategy"] == "momentum"
    assert positions[101]["net_pnl"] == 3.3
    assert positions[102]["strategy"] == "rsi"
    assert positions[102]["net_pnl"] is None
    by_name = {row["strategy"]: row for row in report["strategies"]}
    assert by_name["momentum"]["wins"] == 1
    assert by_name["rsi"]["open"] == 1
