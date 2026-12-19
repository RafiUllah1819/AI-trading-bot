"""On/off switches: on by default, and off stops new demo orders without touching open trades."""

import sqlite3
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from goldbot.api import main
from goldbot.config import Settings
from goldbot.execution import demo
from goldbot.execution.demo import attempt_demo_execution
from goldbot.execution.multi_demo import MULTI_DEMO_RULES, close_expired_multi_positions
from goldbot.execution.strategy_switches import set_switches, switched_off
from tests.test_multi_demo import M15, M30, NOW, Broker, entry, settings


def switch(config: Settings, *names: str, enabled: bool) -> None:
    set_switches(config.demo_execution_db, names, enabled=enabled, now=NOW)


def test_every_strategy_is_on_until_switched_off(tmp_path: Path) -> None:
    config = settings(tmp_path)
    assert switched_off(config.demo_execution_db) == set()
    switch(config, M15, M30, enabled=False)
    assert switched_off(config.demo_execution_db) == {M15, M30}
    switch(config, M15, enabled=True)
    assert switched_off(config.demo_execution_db) == {M30}


@pytest.mark.parametrize("strategy", list(MULTI_DEMO_RULES))
def test_off_sends_nothing_and_on_sends_again(tmp_path: Path, strategy: str) -> None:
    config, mt5 = settings(tmp_path), Broker()
    switch(config, strategy, enabled=False)
    result = attempt_demo_execution(config, [entry(strategy)], mt5=mt5, now=NOW)
    assert result.status == "SKIPPED"
    assert result.reason == f"switched off on the dashboard: {strategy}"
    assert not mt5.sent
    switch(config, strategy, enabled=True)
    result = attempt_demo_execution(config, [entry(strategy)], mt5=mt5, now=NOW)
    assert result.status == "FILLED" and len(mt5.sent) == 1


def test_the_other_strategies_keep_trading(tmp_path: Path) -> None:
    config, mt5 = settings(tmp_path), Broker()
    switch(config, M15, enabled=False)
    attempt_demo_execution(
        config, [entry(M15, event="a", seconds=10), entry(M30, event="b")], mt5=mt5, now=NOW,
    )
    assert [order["magic"] for order in mt5.sent] == [MULTI_DEMO_RULES[M30].magic]


def test_an_open_trade_still_closes_at_its_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, mt5 = settings(tmp_path), Broker()
    mt5.hold(M15, minutes=241)
    switch(config, M15, enabled=False)
    closed = []
    monkeypatch.setattr(demo, "close_demo_position", lambda *_, **call: (
        closed.append(call["position_ticket"]) or SimpleNamespace(to_dict=dict)))
    close_expired_multi_positions(config, mt5=mt5, now=NOW + timedelta(0))
    assert closed == [900]


def test_unreadable_switches_stop_orders(tmp_path: Path) -> None:
    config, mt5 = settings(tmp_path), Broker()
    config.demo_execution_db.write_bytes(b"not a database" * 100)
    with pytest.raises(sqlite3.Error):
        attempt_demo_execution(config, [entry()], mt5=mt5, now=NOW)
    assert not mt5.sent
    assert main._switched_off(config) is None


def test_the_dashboard_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = settings(tmp_path, audit_log=tmp_path / "audit.jsonl")
    monkeypatch.setattr(main, "Settings", lambda: config)

    def post(*names: str, enabled: bool = False, confirm: bool = True) -> dict[str, object]:
        return main.switch_demo_strategies(main.DemoStrategySwitchRequest(
            strategies=list(names), enabled=enabled, confirm_demo_only=confirm,
        ))

    assert post(M15, M30)["switched_off"] == [M15, M30]
    assert post(M30, enabled=True)["switched_off"] == [M15]
    assert config.audit_log.read_text().count("demo_strategy_switch") == 2
    for names, confirm, status in (
        ((M15,), False, 400), ((), True, 422), (("dual_rsi_m5",), True, 422),
        ((M15, "unknown"), True, 422),
    ):
        with pytest.raises(HTTPException) as error:
            post(*names, enabled=True, confirm=confirm)
        assert error.value.status_code == status
    config = settings(tmp_path, demo_multi_strategy_enabled=False)
    with pytest.raises(HTTPException) as error:
        post(M15)
    assert error.value.status_code == 409
    assert switched_off(config.demo_execution_db) == {M15}  # refused requests changed nothing
