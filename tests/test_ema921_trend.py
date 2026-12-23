from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from goldbot.domain import SymbolSpec
from goldbot.experimental.ema921_breakout_final import advance_breakout_final
from goldbot.experimental.ema921_trend import BREAKOUTS, RETESTS, VARIANTS, TrendStudy
from goldbot.experimental.ema_wick_shadow import Quote
from goldbot.experimental.focused_trade_history import read_focused_trade_history


def bars(moves, side):
    close = 3700 + side * np.cumsum(moves)
    opened = np.r_[3700, close[:-1]]
    return pd.DataFrame({
        "time": pd.date_range("2026-12-08 06:00", periods=len(close), freq="5min", tz="UTC"),
        "open": opened, "close": close, "low": np.minimum(opened, close) - 0.2,
        "high": np.maximum(opened, close) + 0.2, "tick_volume": 100, "spread": 20,
    })


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("rule", VARIANTS)
def test_shadow_entry_and_history(tmp_path, rule, side):
    moves = [-1.] * 60 + [3.] * 9
    if rule in BREAKOUTS:
        moves += [-1., -1.]
    else:
        moves += [-2.5] * 5 + [5.] * 4 + [-1., 2.]
    frame = bars(moves, side)
    study = TrendStudy(frame, slow_span=15 if rule.line == "EMA15" else 21)
    n = len(frame)
    if rule in RETESTS:
        assert side * (study.close[-2] - study.fast[-2]) > 0.2
        assert [i for i, _ in study.retests()] == [n]
    now = frame.time.iloc[-1].to_pydatetime() + timedelta(minutes=5, seconds=1)
    bid = study.close[-1] + (side * 3 if rule in BREAKOUTS else 0)
    spec = SymbolSpec("GOLD", 2, 0.01, 0.01, 1.0, 0.01, 100, 0.01, 0)
    path = tmp_path / "shadow.sqlite"
    for _ in range(2):
        advance_breakout_final(path, None, "GOLD", frame, spec, now, Quote(now, bid, bid + .2),
                               max_spread_points=80, slippage_points=5, entries_only=True, rule=rule)
    history = read_focused_trade_history(path, "GOLD", now)
    trades = history["strategies"][rule.name]["open_trades"]
    assert len(trades) == 1
    assert trades[0]["side"] == ("BUY" if side == 1 else "SELL")
    assert trades[0]["entry"] * 2 == pytest.approx(trades[0]["stop"] + trades[0]["target"])


def test_repeated_crosses_and_flat_market_block_entries():
    for moves in ([1., -1.] * 40, [0.] * 80):
        study = TrendStudy(bars(moves, 1))
        assert not any(study.trending(80, sign) for sign in (1, -1))
        assert study.breakout(80) is None
        assert not list(study.retests())

