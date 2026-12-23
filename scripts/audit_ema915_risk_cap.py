"""Offline M5 approximation of EMA 9/15 Base. No terminal or journal writes."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from goldbot.experimental.ema915_base import EMA915_TARGET_USD, M5, ema915_base_signals
from goldbot.features.indicators import atr, ema


def slope_filter(bars, signals):
    """Require the mirrored 30-degree slope on the original SELL events only."""
    minimum = atr(bars, 14) / (3 ** 0.5)
    falling = (ema(bars.close, 9).diff(3) <= -minimum) & (
        ema(bars.close, 15).diff(3) <= -minimum
    )
    eligible = set(bars.time[falling] + M5)
    return {t: s for t, s in signals.items() if s.sign == 1 or t in eligible}

DATA = Path("data/snapshots/20261110T103447Z_GOLD/M5.parquet")


def replay(bars, signals, capped, slip=0.05):
    """One position per variant. Prior spread at open, bar spread for intrabar exits."""
    prior = leg = None
    trades = []
    skipped = 0
    for bar in bars.itertuples(index=False):
        if prior is None:
            prior = bar
            continue
        spread = prior.spread * 0.01
        signal = signals.get(bar.time)
        if leg is None and signal and bar.time - prior.time == M5 and 0 < prior.spread <= 80:
            sign, stop = signal
            entry = round(bar.open + (spread if sign == 1 else 0) + sign * slip, 2)
            risk = round(sign * (entry - stop), 2)
            if capped and risk > EMA915_TARGET_USD:
                skipped += 1
            elif risk > 0:
                leg = SimpleNamespace(sign=sign, entry=entry, risk=risk, start=bar.time)
        prior = bar
        if leg is None:
            continue
        sign = leg.sign
        opening = sign * (bar.open + (spread if sign < 0 else 0) - leg.entry)
        marks = [sign * (p + (bar.spread * 0.01 if sign < 0 else 0) - leg.entry)
                 for p in (bar.low, bar.high)]
        if opening <= -leg.risk + 1e-8:
            pnl = opening - slip
        elif opening >= EMA915_TARGET_USD - 1e-8:
            pnl = EMA915_TARGET_USD
        elif min(marks) <= -leg.risk + 1e-8:
            pnl = -leg.risk - slip  # adverse first if both touched
        elif max(marks) >= EMA915_TARGET_USD - 1e-8:
            pnl = EMA915_TARGET_USD
        else:
            continue
        trades.append((leg.start, bar.time + M5, sign, round(pnl, 2)))
        leg = None
    return trades, skipped, leg is not None


def report(rows):
    equity = peak = dd = gains = 0.0
    for _, _, _, pnl in rows:
        equity += pnl
        gains += max(0, pnl)
        peak = max(peak, equity)
        dd = max(dd, peak - equity)
    if rows:
        pf = gains / (gains - equity) if gains > equity else None
        print(len(rows), sum(r[2] == 1 for r in rows), sum(r[3] > 0 for r in rows),
              round(equity, 2), round(equity / len(rows), 2), round(pf, 2) if pf else pf,
              round(dd, 2))


if __name__ == "__main__":
    bars = pd.read_parquet(DATA).sort_values("time").drop_duplicates("time")
    signals = ema915_base_signals(bars, 0.01, 2)
    print("signals", len(signals), "BUY", sum(s.sign == 1 for s in signals.values()))
    print("closed buys wins net mean PF maxDD")
    for slip in (0.05, 0.10):
        for variant in ("baseline", "cap", "slope"):
            selected = slope_filter(bars, signals) if variant == "slope" else signals
            capped = variant == "cap"
            print(variant, "signals", len(selected))
            trades, skipped, pending = replay(bars, selected, capped, slip)
            print("slip", slip, "cap", capped, "skipped", skipped, "open", pending)
            for start, end in (("2026-03-24", "2026-08-01"), ("2026-08-01", "2026-09-01"),
                               ("2026-09-01", "2026-11-11"), ("2026-03-24", "2026-11-11")):
                subset = [r for r in trades if pd.Timestamp(start, tz="UTC") <= r[0]
                          and r[1] <= pd.Timestamp(end, tz="UTC")]
                print(start, end, end=" ")
                report(subset)
                if start == "2026-09-01" and slip == 0.05:
                    for side in (1, -1):
                        print("side", side)
                        report([r for r in subset if r[2] == side])
