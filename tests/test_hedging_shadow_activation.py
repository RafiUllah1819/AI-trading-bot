from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from goldbot.api.main import _hedging_v1_state
from goldbot.config import Settings
from goldbot.domain import SymbolSpec
from goldbot.experimental.monitor import _observe_hedging
from goldbot.hedging.hedging_v1 import HedgingDirection, build_hedging_candidate
from goldbot.hedging.shadow import HedgingShadowStore


def test_hedging_state_exposes_shadow_settings(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        hedging_v1_enabled=True,
        hedging_v1_shadow_only=True,
        hedging_v1_shadow_db=tmp_path / "hedging.sqlite",
    )
    state = _hedging_v1_state(settings)
    assert state["enabled"]
    assert state["mode"] == "SHADOW_ONLY"
    assert not state["orders_available"]
    assert state["shadow"]["active"] == 0
    assert state["shadow"]["monitor"] is None
    assert not _hedging_v1_state(
        settings.model_copy(update={"hedging_v1_shadow_only": False})
    )["enabled"]


def test_read_only_hedging_cycle_journals_and_advances_one_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    settings = Settings(
        _env_file=None,
        hedging_v1_enabled=True,
        hedging_v1_shadow_only=True,
        hedging_v1_shadow_db=tmp_path / "hedging.sqlite",
        hedging_v1_allowed_existing_magic_numbers=(42,),
    )
    row = {
        "decision_time": pd.Timestamp(now),
        "market_regime": "TRENDING_UP",
        "primary_close": 100.0,
        "primary_ema_20": 99.0,
        "primary_ema_50": 98.0,
        "primary_rsi_14": 50.0,
        "primary_macd_hist": 1.0,
        "primary_adx_14": 25.0,
        "primary_atr_14": 2.0,
    }
    monkeypatch.setattr(
        "goldbot.experimental.monitor.build_primary_table",
        lambda *args, **kwargs: pd.DataFrame([row]),
    )
    spec = SymbolSpec(
        name="GOLD", digits=2, point=0.01, tick_size=0.01, tick_value=1,
        volume_min=0.01, volume_max=1, volume_step=0.01, stops_level=0,
    )
    allowed = SimpleNamespace(magic=42, type=1, volume=0.01, profit=-15, ticket=1)
    other = SimpleNamespace(magic=43, type=1, volume=0.01, profit=-100, ticket=2)
    tick = {"bid": 100.0, "ask": 100.1}
    _observe_hedging(settings, {}, (other,), tick, spec, now)
    assert _hedging_v1_state(settings)["shadow"]["total"] == 0

    for _ in range(2):
        cycle = _observe_hedging(settings, {}, (allowed, other), tick, spec, now)
        assert cycle["qualification"] == "SHADOW_QUALIFIED"
    summary = _hedging_v1_state(settings)["shadow"]
    assert summary["total"] == summary["active"] == 1
    assert summary["current"]["direction"] == "HEDGE_BUY"

    _observe_hedging(settings, {}, (allowed,), {"bid": 105.0, "ask": 105.1}, spec, now)
    summary = _hedging_v1_state(settings)["shadow"]
    assert summary["total"] == summary["closed"] == 1
    assert summary["active"] == 0
    assert summary["performance"]["net_profit"] == pytest.approx(4.5)


def test_hedging_summary_uses_pkt_day_and_equity_drawdown(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, hedging_v1_shadow_db=tmp_path / "hedging.sqlite")
    store = HedgingShadowStore(settings.hedging_v1_shadow_db)
    pkt_midnight = datetime(2026, 11, 30, 19, tzinfo=UTC)
    for index, pnl in enumerate((4.0, -3.0, -2.0, 0.0)):
        candidate = build_hedging_candidate(
            settings, index + 1, HedgingDirection.HEDGE_BUY, 100, 98, 103, 1.5,
        )
        stamp = pkt_midnight + timedelta(minutes=index - 1)
        event_id = f"hedge-{index}"
        store.record_candidate(
            replace(candidate, event_id=event_id, detection_timestamp=stamp.isoformat()),
        )
        store.update_candidate(event_id, status="CLOSED_TP" if pnl > 0 else "CLOSED_SL", pnl=pnl)
    summary = store.summary(pkt_midnight + timedelta(hours=1))
    assert summary["today_total"] == 3
    assert summary["performance"]["trades"] == 4
    assert summary["performance"]["win_rate"] == 0.25
    assert summary["performance"]["max_loss"] == -3
    assert summary["performance"]["maximum_drawdown"] == 5


def test_monitor_check_exposes_status_and_ignores_older_updates(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, hedging_v1_enabled=True, hedging_v1_shadow_db=tmp_path / "hedging.sqlite",
    )
    store = HedgingShadowStore(settings.hedging_v1_shadow_db)
    now = datetime(2026, 11, 30, 12, tzinfo=UTC)
    store.record_monitor_check(now=now, poll_seconds=60, status="NO_OPEN_POSITIONS", detail=None)
    store.record_monitor_check(
        now=now - timedelta(seconds=60), poll_seconds=60, status="ERROR", detail="Older failure",
    )
    state = _hedging_v1_state(settings)
    assert state["shadow"]["monitor"] == {
        "checked_at": now.isoformat(),
        "valid_until": (now + timedelta(minutes=3)).isoformat(),
        "status": "NO_OPEN_POSITIONS",
        "detail": None,
    }
    assert not state["orders_available"]
