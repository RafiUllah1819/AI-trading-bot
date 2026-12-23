"""Offline EMA 9/15 Base exit study. Run python -m scripts.compare_ema915_exits."""

from itertools import product

import pandas as pd

from goldbot.experimental.ema915_base import EMA915_TARGET_USD, M5, ema915_base_signals
from goldbot.features.indicators import atr
from scripts.audit_ema915_risk_cap import DATA, replay

BASE = ("base", 0, 0)
RULES = [BASE, ("swing", 0, 0)] + [
    rule for rule in product(("base", "swing"), (1, 1.5, 2), (0, 0.75, 1))
    if rule[2] < rule[1]
]


def outcome(bars, i, sign, entry, risk, target, trigger, slip):
    """Signed price movement in USD at 0.01 lot. Activate BE on the next bar."""
    floor = -risk
    for j in range(i, len(bars)):
        bar = bars[j]
        ask = sign < 0
        opening = sign * (bar.open + ask * bars[j-1].spread * 0.01 - entry)
        low, high = sorted(sign * (p + ask * bar.spread * 0.01 - entry)
                           for p in (bar.low, bar.high))
        if opening <= floor + 1e-8:
            return j, round(opening - slip, 2)
        if opening >= target - 1e-8:
            return j, target
        if low <= floor + 1e-8:
            return j, round(floor - slip, 2)
        if high >= target - 1e-8:
            return j, target
        if trigger and high >= risk * trigger:
            floor = 0
    return None


def compare(frame, signals, slip):
    bars = list(frame.itertuples(index=False))
    fixed = {r[0] for r in replay(frame, signals, False, slip)[0]}
    pairs = []
    single = {rule: [] for rule in RULES}
    busy = dict.fromkeys(RULES, -1)
    for i, bar in enumerate(bars):
        if i < 5 or bar.time not in signals or bar.time - bars[i-1].time != M5:
            continue
        prior = bars[i-1]
        if not 0 < prior.spread <= 80:
            continue
        sign, stop = signals[bar.time]
        entry = round(bar.open + (prior.spread * 0.01 if sign > 0 else 0) + sign * slip, 2)
        if sign * (entry - stop) <= 0:
            continue
        window = bars[i-5:i]
        anchor = min(b.low for b in window) if sign > 0 else max(b.high for b in window)
        swing = round(sign * (entry - anchor) + 0.2 * prior.vol, 2)
        results = {}
        for rule in RULES:
            kind, ratio, trigger = rule
            risk = swing if kind == "swing" else round(sign * (entry - stop), 2)
            target = round(ratio * risk, 2) if ratio else float(EMA915_TARGET_USD)
            result = outcome(bars, i, sign, entry, risk, target, trigger, slip)
            if result:
                end, pnl = result
                results[rule] = float(pnl)
                if i > busy[rule]:
                    single[rule].append(float(pnl))
                    busy[rule] = end
            elif i > busy[rule]:
                busy[rule] = len(bars)
        if bar.time in fixed and len(results) == len(RULES):
            pairs.append(results)
    return {rule: [p[rule] for p in pairs] for rule in RULES}, single


def metrics(values):
    total = peak = drawdown = 0
    for pnl in values:
        total += pnl
        peak = max(peak, total)
        drawdown = max(drawdown, peak - total)
    losses = -sum(x for x in values if x < 0)
    pf = sum(x for x in values if x > 0) / losses if losses else None
    return (len(values), sum(x > 0 for x in values), round(total, 2),
            round(total / len(values), 2) if values else None,
            round(pf, 2) if pf is not None else None, round(drawdown, 2))


if __name__ == "__main__":
    data = pd.read_parquet(DATA).sort_values("time").drop_duplicates("time")
    data["vol"] = atr(data, 14)
    events = ema915_base_signals(data, 0.01, 2)
    cutoff = pd.Timestamp("2026-09-01", tz="UTC")
    early, late = data[data.time < cutoff], data[data.time >= cutoff]
    train, _ = compare(early, events, 0.05)
    winner = max(RULES[1:], key=lambda r: sum(train[r]))
    print("Stop, target R (0 = $8), BE R (0 = off). N wins net mean PF closed DD")
    print("Development winner", winner)
    for label, frame, cost in (("early", early, 0.05), ("later", late, 0.05),
                               ("full", data, 0.05), ("later stress", late, 0.10)):
        paired, independent = compare(frame, events, cost)
        print(label)
        for rule in RULES:
            if rule in (BASE, winner) or (label == "full" and not rule[2]):
                print(rule, metrics(paired[rule]), metrics(independent[rule]))
