"""Causal two-month bar replay for the strict and balanced video-cross shadows.

This intentionally uses only the frozen local XM M5 snapshot. Rates are broker bid bars; BUY
entries add the recorded spread and SELL exits use the recorded ask approximation. If both
barriers are touched inside one M5 bar, the stop is booked first (conservative ordering).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from goldbot.experimental.video_cross_shadow import (
    BALANCED_MIN_SLOPE_ATR,
    BALANCED_QUIET_CANDLES,
    MIN_SLOPE_ATR,
    QUIET_CANDLES,
    REWARD_RISK,
    cross_signals,
)

SNAPSHOT = Path("data/snapshots/20261110T103447Z_GOLD/M5.parquet")
START = datetime(2026, 9, 1, tzinfo=UTC)
END = datetime(2026, 11, 1, tzinfo=UTC)
POINT = 0.01
MAX_SPREAD_POINTS = 80
STOP_SLIPPAGE = 0.05
PKT = ZoneInfo("Asia/Karachi")


@dataclass(frozen=True)
class Trade:
    side: str
    confirmed_at: str
    opened_at: str
    closed_at: str | None
    entry: float
    stop: float
    target: float
    pnl: float | None
    status: str
    bars: int


def _metrics(trades: list[Trade]) -> dict[str, float | int | None]:
    pnl = np.array([trade.pnl for trade in trades if trade.pnl is not None], dtype=float)
    if not len(pnl):
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate": None, "net_pnl": 0.0,
            "expectancy": None, "profit_factor": None, "max_drawdown": 0.0,
            "expectancy_ci_low": None, "expectancy_ci_high": None,
        }
    equity = np.cumsum(pnl)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])
    drawdown = peaks[1:] - equity
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    rng = np.random.default_rng(20261218)
    boot = rng.choice(pnl, size=(20_000, len(pnl)), replace=True).mean(axis=1)
    low, high = np.quantile(boot, (0.025, 0.975))
    return {
        "trades": int(len(pnl)),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": round(float((pnl > 0).mean()), 4),
        "net_pnl": round(float(pnl.sum()), 2),
        "expectancy": round(float(pnl.mean()), 2),
        "profit_factor": round(float(gains / losses), 3) if losses else None,
        "max_drawdown": round(float(drawdown.max(initial=0.0)), 2),
        "expectancy_ci_low": round(float(low), 2),
        "expectancy_ci_high": round(float(high), 2),
    }


def _pkt_hour(trade: Trade) -> int:
    return datetime.fromisoformat(trade.opened_at).astimezone(PKT).hour


def replay(frame: pd.DataFrame, *, quiet: int, slope: float) -> dict[str, object]:
    signals = [
        signal for signal in cross_signals(
            frame, quiet_candles=quiet, min_slope_atr=slope,
        )
        if START <= signal.confirmed_at < END
    ]
    times = pd.DatetimeIndex(pd.to_datetime(frame["time"], utc=True))
    trades: list[Trade] = []
    next_free = START
    rejected_spread = invalid_geometry = blocked_open = 0
    for signal in signals:
        if signal.confirmed_at < next_free:
            blocked_open += 1
            continue
        entry_index = int(times.searchsorted(pd.Timestamp(signal.confirmed_at), side="left"))
        if entry_index >= len(frame) or times[entry_index] >= END:
            continue
        entry_bar = frame.iloc[entry_index]
        spread = float(entry_bar["spread"]) * POINT
        if spread > MAX_SPREAD_POINTS * POINT:
            rejected_spread += 1
            continue
        sign = 1 if signal.side == "BUY" else -1
        bid_open = float(entry_bar["open"])
        entry = bid_open + spread if sign == 1 else bid_open
        risk = sign * (entry - signal.stop)
        if risk <= 0:
            invalid_geometry += 1
            continue
        target = entry + sign * REWARD_RISK * risk
        status, exit_price, closed_index = "OPEN", None, None
        for index in range(entry_index, len(frame)):
            bar = frame.iloc[index]
            if pd.Timestamp(bar["time"]) >= END:
                break
            bar_spread = float(bar["spread"]) * POINT
            if sign == 1:
                stopped = float(bar["low"]) <= signal.stop
                targeted = float(bar["high"]) >= target
            else:
                stopped = float(bar["high"]) + bar_spread >= signal.stop
                targeted = float(bar["low"]) + bar_spread <= target
            if stopped:
                status = "SL"
                exit_price = signal.stop - sign * STOP_SLIPPAGE
                closed_index = index
                break
            if targeted:
                status, exit_price, closed_index = "TP", target, index
                break
        pnl = None if exit_price is None else sign * (exit_price - entry)
        closed_at = None
        bars = len(frame) - entry_index
        if closed_index is not None:
            closed_time = times[closed_index].to_pydatetime() + timedelta(minutes=5)
            closed_at = closed_time.isoformat()
            bars = closed_index - entry_index + 1
            next_free = closed_time
        else:
            next_free = END
        trades.append(Trade(
            signal.side, signal.confirmed_at.isoformat(), times[entry_index].isoformat(),
            closed_at, round(entry, 2), round(signal.stop, 2), round(target, 2),
            None if pnl is None else round(pnl, 2), status, bars,
        ))
    closed = [trade for trade in trades if trade.pnl is not None]
    development = [trade for trade in closed if trade.opened_at.startswith("2026-09")]
    selected_hours = [
        hour for hour in range(24)
        if len([trade for trade in development if _pkt_hour(trade) == hour]) >= 2
        and float(_metrics([
            trade for trade in development if _pkt_hour(trade) == hour
        ])["expectancy"] or 0) > 0
    ]
    validation = [
        trade for trade in closed
        if trade.opened_at.startswith("2026-10") and _pkt_hour(trade) in selected_hours
    ]
    return {
        "signals": len(signals), "rejected_spread": rejected_spread,
        "invalid_geometry": invalid_geometry, "blocked_by_open_trade": blocked_open,
        "open_at_period_end": sum(trade.pnl is None for trade in trades),
        "all": _metrics(closed),
        "buy": _metrics([trade for trade in closed if trade.side == "BUY"]),
        "sell": _metrics([trade for trade in closed if trade.side == "SELL"]),
        "months": {
            month: _metrics([trade for trade in closed if trade.opened_at.startswith(month)])
            for month in ("2026-09", "2026-10")
        },
        "pkt_hours": {
            str(hour): _metrics([trade for trade in closed if _pkt_hour(trade) == hour])
            for hour in range(24)
            if any(_pkt_hour(trade) == hour for trade in closed)
        },
        "development_hours": {
            "selection_month": "2026-09",
            "rule": "at least 2 trades and positive expectancy",
            "selected": selected_hours,
            "development": _metrics([
                trade for trade in development if _pkt_hour(trade) in selected_hours
            ]),
            "validation_month": "2026-10",
            "validation": _metrics(validation),
        },
        "average_holding_bars": round(float(np.mean([trade.bars for trade in closed])), 1)
        if closed else None,
        "trades_detail": [asdict(trade) for trade in trades],
    }


def main() -> None:
    frame = pd.read_parquet(SNAPSHOT).sort_values("time").reset_index(drop=True)
    result = {
        "period": {"start": START.isoformat(), "end_exclusive": END.isoformat()},
        "source": str(SNAPSHOT),
        "assumptions": {
            "bars": "XM M5 bid OHLC; recorded per-bar spread",
            "entry": "next M5 open after confirmation; BUY pays spread",
            "exit": "bid/ask-aware barriers; SL-first same-bar ordering",
            "stop_slippage": STOP_SLIPPAGE,
            "commission": "not available; excluded",
            "swap": "not available; excluded",
        },
        "strict": replay(frame, quiet=QUIET_CANDLES, slope=MIN_SLOPE_ATR),
        "balanced": replay(
            frame, quiet=BALANCED_QUIET_CANDLES, slope=BALANCED_MIN_SLOPE_ATR,
        ),
    }
    import json

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
