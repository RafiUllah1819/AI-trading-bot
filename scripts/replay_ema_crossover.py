"""Replay the M5 EMA 9/21 crossover on the broker's M1 history, split at a holdout date.

Read-only: it only reads MT5 bars (no orders) and writes nothing unless --cache is given.
The shadow journal starts on 2 Dec 2026, but M1 history reaches back further, so signals
before the journal began are a window the strategy was never selected on.

This is an approximation, not the tick-level shadow engine:
  * M1 bars (bid) instead of ticks; sells are marked on bid + the bar's spread.
  * Entry is a limit at the signal bar's close, filled when price trades back to it
    (within the same tolerance rule as the shadow engine); stop and target are checked
    from the bar after the fill, stop first when both fall in one bar.
  * Freshness, spread and risk gates of the live feed are not applied, so it generates more
    signals than the journal and ran about 0.1-0.15R more optimistic over the shared days.

Usage:
    .venv\\Scripts\\python.exe scripts\\replay_ema_crossover.py
    .venv\\Scripts\\python.exe scripts\\replay_ema_crossover.py --holdout 2026-12-02 --cache m1.pkl
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import Timeframe
from goldbot.features.indicators import add_features

POINT = 0.01
REWARD_RISK = 1.5
STOP_ATR = 1.25
EXPIRY_BARS = 48
MIN_ADX = 18.0
MAX_ATR_PERCENTILE = 0.97
ENTRY_TOLERANCE_USD = 1.0
BET_GAP_MINUTES = 45
BOOTSTRAPS = 10_000


@dataclass
class Signal:
    time: pd.Timestamp
    buy: bool
    entry: float
    stop: float
    target: float

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)


def load_m1(cache: Path | None, bars: int) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_pickle(cache)
    settings = Settings()
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        frame = gateway.bars(settings.symbol, Timeframe.M1, bars)
    if cache is not None:
        frame.to_pickle(cache)
    return frame


def build_m5(m1: pd.DataFrame) -> pd.DataFrame:
    grouped = m1.set_index("time").resample("5min", label="left", closed="left")
    m5 = pd.DataFrame({
        "open": grouped["open"].first(), "high": grouped["high"].max(),
        "low": grouped["low"].min(), "close": grouped["close"].last(),
        "tick_volume": grouped["tick_volume"].sum(), "spread": grouped["spread"].mean(),
        "count": grouped["open"].count(),
    }).dropna()
    m5 = m5[m5["count"] == 5].drop(columns=["count"]).reset_index()
    m5["real_volume"] = 0
    return add_features(m5)


def signals(features: pd.DataFrame, *, adx_filter: bool) -> list[Signal]:
    found: list[Signal] = []
    for i in range(60, len(features)):
        row = features.iloc[i]
        up, down = bool(row["ema_9_cross_up"]), bool(row["ema_9_cross_down"])
        if not (up or down) or not row["atr_14"] > 0:
            continue
        if adx_filter and (
            not row["adx_14"] >= MIN_ADX or row["atr_percentile_100"] > MAX_ATR_PERCENTILE
        ):
            continue
        close, atr = float(row["close"]), float(row["atr_14"])
        if up:
            stop = min(close - STOP_ATR * atr, float(row["swing_low_5"]))
            target = close + REWARD_RISK * (close - stop)
        else:
            stop = max(close + STOP_ATR * atr, float(row["swing_high_5"]))
            target = close - REWARD_RISK * (stop - close)
        found.append(Signal(row["time"] + pd.Timedelta(minutes=5), up, close, stop, target))
    return found


class Tape:
    def __init__(self, m1: pd.DataFrame) -> None:
        self.times = m1["time"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[s]")
        self.high, self.low, self.close = (m1[c].to_numpy(float) for c in ("high", "low", "close"))
        self.spread = m1["spread"].to_numpy(float) * POINT

    def start(self, stamp: pd.Timestamp) -> int:
        value = np.datetime64(stamp.tz_convert("UTC").tz_localize(None), "s")
        return int(np.searchsorted(self.times, value, side="left"))


def replay(signal: Signal, tape: Tape) -> tuple[float, str] | None:
    """Return (R, exit reason), or None when the entry never fills or is invalidated."""
    sign = 1 if signal.buy else -1
    tolerance = min(ENTRY_TOLERANCE_USD, 0.5 * signal.risk)
    start = tape.start(signal.time)
    end = min(len(tape.times), start + EXPIRY_BARS * 5)
    filled = False
    for i in range(start, end):
        extra = 0.0 if signal.buy else tape.spread[i]  # sells are marked on the ask
        low, high = tape.low[i] + extra, tape.high[i] + extra
        worst, best = (low, high) if signal.buy else (high, low)
        if not filled:
            entry_quote = tape.low[i] + tape.spread[i] if signal.buy else tape.high[i]
            touched = sign * (signal.entry - entry_quote) >= 0
            if touched and sign * (signal.entry - entry_quote) <= tolerance + 1e-9:
                filled = True  # manage the position from the next bar (conservative)
            elif not touched and (
                sign * (worst - signal.stop) <= 0 or sign * (best - signal.target) >= 0
            ):
                return None
            continue
        if sign * (worst - signal.stop) <= 0:
            return -1.0, "SL"
        if sign * (best - signal.target) >= 0:
            return REWARD_RISK, "TP"
    if not filled:
        return None
    last = end - 1
    mark = tape.close[last] + (0.0 if signal.buy else tape.spread[last])
    return round(sign * (mark - signal.entry) / signal.risk, 3), "TIME"


def summarize(label: str, rows: pd.DataFrame, rng: random.Random) -> str:
    if rows.empty:
        return f"{label:30} no trades"
    rows = rows.sort_values("time")
    bets: list[list[float]] = []
    last: tuple[pd.Timestamp, bool] | None = None
    for stamp, buy, r in zip(rows["time"], rows["buy"], rows["r"], strict=True):
        gap = (stamp - last[0]).total_seconds() if last else None
        if last and last[1] == buy and gap is not None and gap <= BET_GAP_MINUTES * 60:
            bets[-1].append(r)
        else:
            bets.append([r])
        last = (stamp, buy)
    per_bet = [sum(b) / len(b) for b in bets]
    means = sorted(
        sum(rng.choice(per_bet) for _ in per_bet) / len(per_bet) for _ in range(BOOTSTRAPS)
    )
    lo, hi = means[int(0.025 * BOOTSTRAPS)], means[int(0.975 * BOOTSTRAPS)]
    p_nonpos = sum(m <= 0 for m in means) / BOOTSTRAPS
    reasons = dict(Counter(rows["why"]))
    return (
        f"{label:30} trades {len(rows):3}  bets {len(bets):3}  avg R {rows['r'].mean():+.2f}  "
        f"win {(rows['r'] > 0).mean():4.0%}  R/bet {sum(per_bet) / len(per_bet):+.2f} "
        f"[{lo:+.2f}, {hi:+.2f}]  P(<=0) {p_nonpos:.2f}  {reasons}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--holdout", default="2026-12-02", help="UTC date the journal began")
    parser.add_argument("--bars", type=int, default=25_000, help="M1 bars to read")
    parser.add_argument("--cache", type=Path, default=None, help="pickle to reuse/save M1 bars")
    args = parser.parse_args()

    m1 = load_m1(args.cache, args.bars).sort_values("time").drop_duplicates("time")
    m1 = m1.reset_index(drop=True)
    features = build_m5(m1)
    tape = Tape(m1)
    split = pd.Timestamp(args.holdout, tz="UTC")
    print(f"M1 history {m1['time'].min():%Y-%m-%d %H:%M} to {m1['time'].max():%Y-%m-%d %H:%M} UTC")
    print("Approximate replay, not the tick-level shadow engine (see script docstring).\n")
    for name, adx_filter in (("cross-only (as recorded)", False), ("with ADX >= 18 filter", True)):
        outcomes = []
        for signal in signals(features, adx_filter=adx_filter):
            result = replay(signal, tape)
            if result is not None:
                outcomes.append((signal.time, result[0], result[1], signal.buy))
        frame = pd.DataFrame(outcomes, columns=["time", "r", "why", "buy"])
        rng = random.Random(7)
        print(f"== {name}")
        print(summarize(f"before {args.holdout} (holdout)", frame[frame["time"] < split], rng))
        print(summarize(f"from {args.holdout} (journal)", frame[frame["time"] >= split], rng))
        print(summarize("all", frame, rng))
        print(summarize("BUY only", frame[frame["buy"]], rng))
        print(summarize("SELL only", frame[~frame["buy"]], rng))
        print()


if __name__ == "__main__":
    main()
