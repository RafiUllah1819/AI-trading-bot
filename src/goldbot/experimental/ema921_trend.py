"""M5 EMA 9/15 and 9/21 research variants. A decision at index i only sees rows before i."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from goldbot.experimental.ema_retest_break import Rule, STOP_BUFFER, STRUCTURE_CANDLES
from goldbot.features.indicators import atr, ema

BREAK = Rule("m5_ema921_trend_break", "ema921_trend_break", "trend_break", "EMA21")
SECOND = Rule("m5_ema921_second_pullback", "ema921_second", "second_pullback", "EMA21")
BREAK15 = Rule("m5_ema915_trend_break", "ema915_trend_break", "trend_break15", "EMA15")
SECOND15 = Rule("m5_ema915_second_pullback", "ema915_second", "second_pullback15", "EMA15")
BREAKOUTS = (BREAK, BREAK15)
RETESTS = (SECOND, SECOND15)
VARIANTS = (*BREAKOUTS, *RETESTS)
WINDOW = 12


@dataclass(frozen=True)
class Signal:
    sign: int
    cross: int
    stop: float
    trigger: float | None = None


class TrendStudy:
    def __init__(self, frame: pd.DataFrame, slow_span: int = 21):
        self.times = pd.to_datetime(frame.time, utc=True).reset_index(drop=True)
        self.open = frame.open.to_numpy(float)
        self.high = frame.high.to_numpy(float)
        self.low = frame.low.to_numpy(float)
        self.close = frame.close.to_numpy(float)
        self.fast = ema(frame.close, 9).to_numpy()
        self.slow = ema(frame.close, slow_span).to_numpy()
        self.atr = atr(frame).to_numpy()
        gap = self.fast - self.slow
        self.cross = np.r_[False, ((gap[:-1] <= 0) & (gap[1:] > 0))
                            | ((gap[:-1] >= 0) & (gap[1:] < 0))]
        self.latest = np.maximum.accumulate(np.where(self.cross, np.arange(len(frame)), -1))

    def trending(self, i: int, sign: int) -> bool:
        if i < 30 or not self.atr[i - 1] > 0:
            return False
        # Reject whipsaws, narrow spacing and a flat or opposing slow average.
        return bool(
            self.cross[i - WINDOW:i].sum() <= 1
            and sign * (self.fast[i - 1] - self.slow[i - 1]) >= 0.15 * self.atr[i - 1]
            and sign * (self.slow[i - 1] - self.slow[i - 4]) >= 0.10 * self.atr[i - 1]
        )

    def breakout(self, i: int) -> Signal | None:
        cross = int(self.latest[i - 1])
        if cross < 0 or i - cross > WINDOW or i < 30:
            return None
        sign = 1 if self.fast[i - 1] > self.slow[i - 1] else -1
        if not self.trending(i, sign):
            return None
        extreme = self.high if sign == 1 else -self.low
        for pivot in range(i - 2, cross - 1, -1):
            if extreme[pivot] < extreme[pivot - 2:pivot].max():
                continue
            if extreme[pivot + 1:i].max() > extreme[pivot]:
                continue
            if not any(sign * (self.close[k] - self.open[k]) < 0 or
                       sign * (self.close[k] - self.close[k - 1]) < 0 for k in range(pivot + 1, i)):
                continue
            stop = (self.low[pivot + 1:i].min() - STOP_BUFFER if sign == 1
                    else self.high[pivot + 1:i].max() + STOP_BUFFER)
            return Signal(sign, cross, stop, sign * extreme[pivot])
        return None

    def retests(self, *, original: bool = False):
        """Yield a possible entry on the next bar. Original uses an intrabar EMA touch."""
        stage = "done"
        for j in range(1, len(self.close)):
            i = j + 1
            if self.cross[j]:
                cross = j
                sign = 1 if self.fast[j] > self.slow[j] else -1
                stage, clear, top = "first", False, -np.inf
            if stage == "done":
                continue
            near, far = ((self.low[j], self.high[j]) if sign == 1
                         else (-self.high[j], -self.low[j]))
            if stage == "first":
                if near > sign * self.fast[j]:
                    clear = True
                elif clear:
                    stage = "break"
            elif stage == "break" and sign * self.close[j] > top:
                stage = "touch" if original else "second"
            elif stage == "touch":
                if near <= max(sign * self.fast[j - 1], sign * self.slow[j - 1]):
                    stage = "done"
            elif stage == "second" and sign * (self.close[j] - self.close[j - 1]) < 0:
                stage = "resume"
            elif stage == "resume":
                previous = self.high[j - 1] if sign == 1 else self.low[j - 1]
                if sign * (self.close[j] - previous) > 0 and sign * (self.close[j] - self.open[j]) > 0:
                    stage = "confirmed" if self.trending(i, sign) else "done"
            top = max(top, far)
            if stage not in ("touch", "confirmed"):
                continue
            recent = slice(i - STRUCTURE_CANDLES, i)
            stop = (self.low[recent].min() - STOP_BUFFER if sign == 1
                    else self.high[recent].max() + STOP_BUFFER)
            trigger = sign * max(sign * self.fast[j], sign * self.slow[j]) if original else None
            yield i, Signal(sign, cross, stop, trigger)
            if stage == "confirmed":
                stage = "done"
