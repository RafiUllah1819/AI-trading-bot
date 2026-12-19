import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from goldbot.config import Settings
from goldbot.data.validation import only_closed_bars
from goldbot.domain import AccountSnapshot, SymbolSpec, Timeframe
from goldbot.experimental.ema_diagnostics import (
    attach_ema_results,
    m5_ema_observations,
    read_ema_diagnostics,
    record_ema_diagnostics,
)
from goldbot.features.indicators import add_features


def test_m5_ema_journal_backfills_dedupes_and_excludes_open_candle(tmp_path: Path) -> None:
    times = pd.date_range("2026-12-01T00:00:00Z", periods=303, freq="5min")
    closes = [3500.0] * 300 + [3506.0, 3507.0, 3400.0]
    bars = pd.DataFrame({
        "time": times, "open": closes, "close": closes, "tick_volume": 100, "spread": 50,
        "high": [p + 1 for p in closes], "low": [p - 1 for p in closes],
    })
    now = times[-1].to_pydatetime()
    closed = only_closed_bars(bars, Timeframe.M5, now=now)
    features = add_features(closed)
    observations = m5_ema_observations(closed)
    assert observations["ema9"].equals(features.loc[observations.index, "ema_9"])
    assert observations["ema21"].equals(features.loc[observations.index, "ema_21"])
    assert observations["direction"].dropna().tolist() == ["BUY"]

    settings = Settings(_env_file=None, experimental_signal_db=tmp_path / "signals.db")
    account = AccountSnapshot(1, "XM-Demo", 0, True, True, 1000, 1000, "USD")
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 1, 0.01, 0)
    gateway = Mock()
    gateway.positions.return_value = ()
    for _ in range(2):
        record_ema_diagnostics(settings, gateway, account, spec, None, closed, now)
    journal = read_ema_diagnostics(settings.experimental_signal_db, settings.symbol)
    assert journal["alignment"]["alignment"] == "BULLISH"
    assert len(journal["events"]) == 1
    assert journal["events"][0]["candle_close"] == times[-2].isoformat()

    now += timedelta(minutes=5)
    closed = only_closed_bars(bars, Timeframe.M5, now=now)
    record_ema_diagnostics(settings, gateway, account, spec, None, closed, now)
    journal = read_ema_diagnostics(settings.experimental_signal_db, settings.symbol)
    assert journal["alignment"]["alignment"] == "BEARISH"
    assert [event["direction"] for event in journal["events"]] == ["SELL", "BUY"]
    assert journal["events"][0]["checks"]["Quote"] == "Broker quote unavailable"


def test_ema_results_match_exact_cross_and_keep_shadow_separate(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, experimental_signal_db=tmp_path / "signals.db",
        demo_execution_db=tmp_path / "demo.db",
    )
    start = datetime.fromisoformat("2026-12-02T00:00:00+05:00")
    stamp = "2026-12-03T12:50:00+05:00"
    candidate = {
        "strategy_name": "m5_ema_crossover", "detection_timestamp": stamp, "direction": "SELL",
    }
    with sqlite3.connect(settings.experimental_signal_db) as db:
        db.execute(
            "CREATE TABLE experimental_signals (event_id, detection_timestamp, payload_json)"
        )
        db.execute("INSERT INTO experimental_signals VALUES (?, ?, ?)", (
            "sell", "2026-12-03T07:50:00+00:00", json.dumps(candidate),
        ))
        db.execute("CREATE TABLE setup_shadow_outcomes (event_id, outcome)")
        db.execute("INSERT INTO setup_shadow_outcomes VALUES (?, ?)", (
            "sell", json.dumps({"status": "TP", "pnl": 2.5}),
        ))
    with sqlite3.connect(settings.demo_execution_db) as db:
        db.execute(
            "CREATE TABLE execution_cycles (candidate_id, ticket, status, checked_at, details_json)"
        )
        db.execute("INSERT INTO execution_cycles VALUES (?, ?, ?, ?, ?)", (
            "sell", 124, "FILLED", "2026-12-03T07:53:00+00:00",
            json.dumps({"strategy": "m5_ema_crossover"}),
        ))
    report = {"events": [
        {"candle_close": "2026-12-03T07:50:00+00:00", "direction": "SELL"},
        {"candle_close": "2026-12-03T07:50:00+00:00", "direction": "BUY"},
    ]}
    attach_ema_results(report, settings, start, {
        "ema_trades": [{"ticket": 124, "net_pnl": 3.52}], "currency": "USD",
    })
    sell, unrelated = report["events"]
    assert sell["xm_result"] == {"ticket": 124, "state": "Closed", "pnl": 3.52, "currency": "USD"}
    assert sell["shadow_outcome"]["pnl"] == 2.5
    assert "xm_result" not in unrelated
    sell.pop("xm_result")
    attach_ema_results(report, settings, start, {})
    assert sell["xm_result"]["pnl"] == 3.52
