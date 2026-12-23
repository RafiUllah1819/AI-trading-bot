"""Offline M5 approximation. No terminal access. Run from the project root."""
from pathlib import Path

import pandas as pd

from goldbot.experimental.ema921_breakout_final import _pending_breakout_arrays
from goldbot.experimental.ema921_trend import Signal, TrendStudy
from goldbot.experimental.ema_retest_break import locked_profit


def replay(frame, study, retest, original, *, first_entry=30):
    pending = dict(study.retests(original=original)) if retest else {}
    spread = frame.spread.to_numpy(float) * 0.01
    trades = []
    busy = handled = -1
    for i in range(max(30, first_entry), len(frame)):
        if i <= busy:
            continue
        if retest:
            signal = pending.get(i)
        elif original:
            plan = _pending_breakout_arrays(
                study.fast, study.slow, study.high, study.low, study.close,
                study.open, study.times, i,
            )
            if plan is None:
                continue
            signal = Signal(1 if plan.side == "BUY" else -1, pd.Timestamp(plan.formed_at).value,
                            plan.stop, plan.level)
        else:
            signal = study.breakout(i)
        if signal is None or signal.cross <= handled:
            continue
        sign = signal.sign
        bid = study.open[i]
        if signal.trigger is not None:
            direction = -sign if retest else sign
            extreme = study.high[i] if direction == 1 else study.low[i]
            diff = direction * (extreme - signal.trigger)
            if diff < 0 or (diff == 0 and not retest):
                continue
            if direction * (bid - signal.trigger) < 0:
                bid = signal.trigger
        handled = signal.cross
        if not 0 <= spread[i] <= 0.80:
            continue
        entry = bid + (spread[i] if sign == 1 else 0) + (0 if retest else sign * 0.05)
        risk = sign * (entry - signal.stop)
        if retest:
            risk = min(20, max(4, risk))
        if not 0 < risk <= 20:
            continue
        floor = -risk
        for j in range(i, len(frame)):
            offset = spread[j] if sign == -1 else 0
            low = study.low[j] + offset
            high = study.high[j] + offset
            worst, best = (low-entry, high-entry) if sign == 1 else (entry-high, entry-low)
            if worst <= floor:
                pnl = min(floor, sign * (study.open[j] + offset - entry)) - 0.05 if j > i else floor - 0.05
            elif best >= risk:
                pnl = risk
            else:
                if retest and j > i:
                    lock = locked_profit(best, risk)
                    if lock is not None:
                        floor = max(floor, lock)
                continue
            busy = j
            trades.append((study.times[i], study.times[j], sign, round(pnl, 2)))
            break
        else:
            break
    result = pd.DataFrame(trades, columns=["opened", "closed", "side", "pnl"])
    result.attrs["open_at_end"] = busy == len(frame)
    return result


if __name__ == "__main__":
    source = Path("data/snapshots/20261110T103447Z_GOLD/M5.parquet")
    frame = pd.read_parquet(source).sort_values("time").drop_duplicates("time").reset_index(drop=True)
    study = TrendStudy(frame)
    split = pd.Timestamp("2026-09-01", tz="UTC")
    for retest in (False, True):
        for original in (True, False):
            trades = replay(frame, study, retest, original)
            print("Retest" if retest else "Break", "original" if original else "trend")
            for label, rows in (("early", trades[trades.closed < split]),
                                ("later", trades[trades.opened >= split]), ("all", trades)):
                p = rows.pnl
                equity = pd.concat([pd.Series([0.0]), p]).cumsum()
                print(label, len(p), round(p.sum(), 2), round((p > 0).mean()*100, 1),
                      round(p.mean(), 2), round(p[p>0].sum() / -p[p<0].sum(), 2),
                      round((equity.cummax()-equity).max(), 2), flush=True)
