"""Read broker ticks only as far as they can be shown to be complete.

After the PC sleeps, MT5 can return no ticks, or only some, for a period it has not finished
downloading. Treating that as "price did not move" gives wrong stop, target and expiry results.
Native M1 bars show which minutes really traded, so ticks are checked against them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from enum import StrEnum

import pandas as pd

from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import Timeframe

MINUTE = timedelta(minutes=1)
MAX_QUIET = timedelta(minutes=5)
MAX_BARS = 50_000

Tick = tuple[datetime, float, float]


class Coverage(StrEnum):
    READY = "READY"  # ticks are complete up to ``through``
    WAITING = "WAITING"  # nothing newer exists yet: quiet or closed market
    UNUSUAL_GAP = "UNUSUAL_GAP"  # no bars or ticks at a time the market is normally open
    TICKS_MISSING = "TICKS_MISSING"  # bars prove trading happened, but the ticks are absent


@dataclass(frozen=True)
class TickWindow:
    coverage: Coverage
    through: datetime
    ticks: tuple[Tick, ...] = ()


def _usual_close(start: datetime, resume: datetime) -> bool:
    """GOLD's daily and weekend break, in either daylight-saving season (UTC)."""
    return (
        time(20, 30) <= start.time() < time(22, 30)
        and time(21, 30) <= resume.time() < time(23, 45)
    )


def read_complete_ticks(
    gateway: ReadOnlyMT5Gateway, symbol: str, start: datetime, end: datetime, now: datetime,
    *, accept_unusual_gap: bool = False,
) -> TickWindow:
    """Ticks after ``start`` up to ``end``, stopping before the first unproven stretch."""
    start, end, now = (value.astimezone(UTC) for value in (start, end, now))
    frame = gateway.ticks(symbol, start, end, allow_empty=True)
    ticks: list[Tick] = []
    if not frame.empty:
        for stamp, bid, ask in frame.sort_values("time", kind="stable")[
            ["time", "bid", "ask"]
        ].itertuples(index=False, name=None):
            at = stamp.to_pydatetime().astimezone(UTC)
            if start < at <= end and math.isfinite(bid) and math.isfinite(ask) and 0 < bid <= ask:
                ticks.append((at, bid, ask))

    wanted = math.ceil((now - start) / MINUTE) + 3
    bars = gateway.bars(symbol, Timeframe.M1, min(wanted, MAX_BARS))
    opens = sorted(value.to_pydatetime() for value in pd.to_datetime(bars["time"], utc=True))
    traded = {at.replace(second=0, microsecond=0) for at, _, _ in ticks}
    missing = next(
        (bar for bar in opens if bar >= start and bar + MINUTE <= end and bar not in traded), None,
    )

    complete: list[Tick] = []
    previous = start
    for tick in ticks:
        if (missing is not None and tick[0] >= missing) or tick[0] - previous > MAX_QUIET:
            break
        complete.append(tick)
        previous = tick[0]
    if complete:
        return TickWindow(Coverage.READY, previous, tuple(complete))

    # Nothing usable directly after ``start``. Find out why before moving past it.
    if opens[0] > start:  # bar history does not reach back far enough to check
        return TickWindow(Coverage.TICKS_MISSING, start)
    later = [bar for bar in opens if bar > start]
    resume = min([*later[:1], *(tick[0] for tick in ticks[:1])], default=None)
    if resume is None or (missing is None and resume - start <= MAX_QUIET):
        return TickWindow(Coverage.WAITING, start)
    if missing is not None and missing - start <= MAX_QUIET:
        return TickWindow(Coverage.TICKS_MISSING, start)
    if not (accept_unusual_gap or _usual_close(start, resume)):
        return TickWindow(Coverage.UNUSUAL_GAP, start)
    return TickWindow(Coverage.READY, min(resume, now) - timedelta(microseconds=1))
