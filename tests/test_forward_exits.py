import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from goldbot.config import Settings
from goldbot.domain import SymbolSpec
from goldbot.experimental import forward_exits
from goldbot.experimental.ema915_base import EMA915_ALL, EMA915_MORNING, BaseBreak
from goldbot.experimental.ema915_trend import EMA915_TREND_1R_BE5, TrendCross
from goldbot.experimental.focused_trade_history import read_focused_trade_history


def _bars(start: datetime, periods: int, minutes: int) -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.date_range(start, periods=periods, freq=f"{minutes}min"),
        "open": 3700.0, "close": 3700.0, "low": 3699.0, "high": 3701.0, "spread": 10,
    })


def test_paired_exits_keep_same_entry_and_count_only_settled_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def trend(rates: pd.DataFrame, **values: Any) -> dict[str, Any]:
        assert rates.iloc[-1]["time"] + 60 == int(values["now"].timestamp())
        return {"status": "QUALIFIED", "direction": "BUY", "entry": values["ask"],
                "stop": 3694.10, "target": 3704.10}

    monkeypatch.setattr(forward_exits, "m1_trend_pullback", trend)
    monkeypatch.setattr(forward_exits, "m5_ema_vwap_m1_pullback",
                        lambda *args, **kwargs: {"status": "REJECTED"})
    settings = Settings(
        experimental_signal_db=tmp_path / "results.db",
        dual_rsi_research_enabled=False, phase1_slippage_points=5,
    )
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    start = datetime(2026, 12, 7, 12, tzinfo=UTC)
    m1 = _bars(start - timedelta(minutes=101), 104, 1)
    m5 = _bars(start - timedelta(minutes=500), 101, 5)
    m1.loc[101, "high"] = 3705.0
    m1.loc[102, ["low", "high"]] = [3684.0, 3716.0]

    def trend_summary() -> dict[str, Any]:
        rows = forward_exits.read_forward_exits(
            settings.experimental_signal_db, settings.symbol, closed_since=start,
        )
        return next(row for row in rows["strategies"] if row["id"] == forward_exits.TREND)

    forward_exits.advance_forward_exits(settings, m1, m5, spec, start)
    assert trend_summary()["entries"] == 0
    forward_exits.advance_forward_exits(settings, m1, m5, spec, start + timedelta(minutes=1))
    assert trend_summary()["entries"] == 1
    assert trend_summary()["matched"] == 0
    assert trend_summary()["original_pnl"] is None
    assert trend_summary()["fixed_today"] == {"trades": 0, "net_pnl": None}
    for _ in range(2):
        forward_exits.advance_forward_exits(settings, m1, m5, spec, start + timedelta(minutes=2))
    summary = trend_summary()
    assert summary["entries"] == summary["matched"] == 1
    assert summary["original_pnl"] == 4.00
    assert summary["fixed_pnl"] == -15.05
    assert summary["recent"][0]["fixed_exit"] == "SL"
    fixed = summary["fixed_latest"]
    assert summary["fixed_recent"] == [fixed]
    assert fixed["target"] - fixed["entry"] == pytest.approx(15)
    assert fixed["entry"] - fixed["stop"] == pytest.approx(15)
    assert summary["fixed_today"] == {"trades": 1, "net_pnl": -15.05}


def test_ema915_shadow_compares_sessions_with_independent_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = datetime(2026, 12, 7, 0, 58, tzinfo=UTC)
    m1 = _bars(start - timedelta(minutes=101), 105, 1)
    m1.loc[104, "high"] = 3709
    m5 = _bars(start - timedelta(minutes=500), 101, 5)
    monkeypatch.setattr(forward_exits, "m1_trend_pullback",
                        lambda *args, **kwargs: {"status": "REJECTED"})
    monkeypatch.setattr(forward_exits, "m5_ema_vwap_m1_pullback",
                        lambda *args, **kwargs: {"status": "REJECTED"})
    monkeypatch.setattr(forward_exits, "ema915_base_signals", lambda *args: {
        start - timedelta(minutes=1): BaseBreak(1, 3695),
        start + timedelta(minutes=1): BaseBreak(1, 3695),
        start + timedelta(minutes=2): BaseBreak(1, 3695),
    })
    settings = Settings(
        experimental_signal_db=tmp_path / "shadow.db", dual_rsi_research_enabled=False,
        phase1_slippage_points=5,
    )
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    forward_exits.advance_forward_exits(settings, m1, m5, spec, start)
    for _ in range(2):
        forward_exits.advance_forward_exits(
            settings, m1, m5, spec, start + timedelta(minutes=4),
        )
    report = read_focused_trade_history(
        settings.experimental_signal_db, settings.symbol, start + timedelta(minutes=4),
    )
    assert report["ema915_started_at"] == start.isoformat()
    assert report["combined_days"] == {}
    for key, delay in ((EMA915_ALL, 1), (EMA915_MORNING, 2)):
        day = report["strategies"][key]["days"]["2026-12-07"]
        assert day["trades"] == 1 and day["net_pnl"] == 8
        [trade] = day["fills"]
        assert trade["opened_at"] == (start + timedelta(minutes=delay)).isoformat()
        assert trade["entry"] == pytest.approx(3700.15)
        assert trade["target"] == 3708.15 and trade["stop"] == 3695


def test_pullback_be075_arms_after_closed_bar_then_protects_next_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = datetime(2026, 12, 7, 12, tzinfo=UTC)

    def trend(rates: pd.DataFrame, **values: Any) -> dict[str, Any]:
        return {
            "status": "QUALIFIED", "direction": "BUY", "entry": values["ask"],
            "stop": 3685.1, "target": 3715.1,
        }

    monkeypatch.setattr(forward_exits, "m1_trend_pullback", trend)
    monkeypatch.setattr(
        forward_exits, "m5_ema_vwap_m1_pullback",
        lambda *args, **kwargs: {"status": "REJECTED"},
    )
    settings = Settings(
        _env_file=None, experimental_signal_db=tmp_path / "results.db",
        portfolio_breakeven_shadow_enabled=True, dual_rsi_research_enabled=False,
        phase1_slippage_points=5,
    )
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    m1 = _bars(start - timedelta(minutes=101), 105, 1)
    m5 = _bars(start - timedelta(minutes=500), 101, 5)
    m1.loc[101, ["low", "high"]] = [3699.0, 3712.0]
    m1.loc[102, ["low", "high"]] = [3699.0, 3701.0]
    forward_exits.advance_forward_exits(settings, m1, m5, spec, start)
    forward_exits.advance_forward_exits(settings, m1, m5, spec, start + timedelta(minutes=1))
    with sqlite3.connect(settings.experimental_signal_db) as db:
        armed = db.execute("""SELECT stop,breakeven_armed FROM forward_exits
            WHERE strategy=? AND variant='fixed_be075'""", (forward_exits.TREND,)).fetchone()
    assert armed == (3700.2, 1)
    forward_exits.advance_forward_exits(settings, m1, m5, spec, start + timedelta(minutes=2))
    with sqlite3.connect(settings.experimental_signal_db) as db:
        closed = db.execute("""SELECT reason,pnl FROM forward_exits
            WHERE strategy=? AND variant='fixed_be075'""", (forward_exits.TREND,)).fetchone()
    # The next candle gaps below the protected stop, so the causal fill is the
    # candle open minus configured slippage rather than an impossible stop fill.
    assert closed == ("BREAKEVEN", pytest.approx(-0.15))


def test_ema915_trend_is_forward_only_one_to_one_and_breaks_even_after_five_dollars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = datetime(2026, 12, 19, 7, tzinfo=UTC)
    monkeypatch.setattr(
        forward_exits, "m1_trend_pullback",
        lambda *args, **kwargs: {"status": "REJECTED"},
    )
    monkeypatch.setattr(
        forward_exits, "m5_ema_vwap_m1_pullback",
        lambda *args, **kwargs: {"status": "REJECTED"},
    )
    monkeypatch.setattr(forward_exits, "ema915_base_signals", lambda *args: {})
    monkeypatch.setattr(forward_exits, "ema915_trend_signals", lambda *args: {
        start + timedelta(minutes=1): TrendCross(1, 3690.15),
    })
    settings = Settings(
        _env_file=None, experimental_signal_db=tmp_path / "results.db",
        shadow_portfolio_extra_strategies=(EMA915_TREND_1R_BE5,),
        dual_rsi_research_enabled=False, phase1_slippage_points=5,
    )
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    m1 = _bars(start - timedelta(minutes=101), 105, 1)
    m5 = _bars(start - timedelta(minutes=500), 101, 5)
    m1.loc[102, ["low", "high"]] = [3699.0, 3705.5]
    m1.loc[103, ["low", "high"]] = [3699.0, 3701.0]

    forward_exits.advance_forward_exits(settings, m1, m5, spec, start)
    forward_exits.advance_forward_exits(settings, m1, m5, spec, start + timedelta(minutes=2))
    with sqlite3.connect(settings.experimental_signal_db) as db:
        db.row_factory = sqlite3.Row
        opened = db.execute(
            "SELECT * FROM forward_exits WHERE strategy=?", (EMA915_TREND_1R_BE5,),
        ).fetchone()
        assert opened is not None
        assert opened["target"] - opened["entry"] == pytest.approx(
            opened["entry"] - opened["initial_stop"]
        )
        assert opened["breakeven_armed"] == 1
        assert opened["stop"] == pytest.approx(opened["entry"] + 0.10)
        assert opened["closed"] is None

    forward_exits.advance_forward_exits(settings, m1, m5, spec, start + timedelta(minutes=3))
    with sqlite3.connect(settings.experimental_signal_db) as db:
        closed = db.execute(
            "SELECT reason,pnl FROM forward_exits WHERE strategy=?",
            (EMA915_TREND_1R_BE5,),
        ).fetchone()
    # A gap through the virtual protected stop is filled at the next open plus slippage.
    assert closed == ("BREAKEVEN", pytest.approx(-0.20))
