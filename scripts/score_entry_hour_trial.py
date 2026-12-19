"""Score the entry-hour shadow trial by the rules fixed on 16 Dec 2026.

The rules are in docs/entry_hour_trial_rules_20261216.md. They are constants here on purpose:
there is no option to change the hours, strategies, costs or thresholds.

Read-only for the bot: the shadow database is copied into memory in SQLite read-only mode and
closed before any scoring, so a slow run cannot stop the signal monitor from saving. MT5 is used
only to read ticks and M1 bars, and nothing is saved. The one-position replay runs the bot's own
portfolio code on a throwaway copy in the system temp folder.

Usage (MT5 must be running):
    .venv\\Scripts\\python.exe scripts\\score_entry_hour_trial.py
    .venv\\Scripts\\python.exe scripts\\score_entry_hour_trial.py --check-history

--check-history scores 2-15 Dec 2026 instead and compares it with the published figures, to prove
the calculation still works. It is not part of the trial.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

import numpy as np

from goldbot.config import Settings
from goldbot.data.mt5_gateway import MT5UnavailableError, ReadOnlyMT5Gateway
from goldbot.domain import Timeframe
from goldbot.experimental.shadow_profit_portfolio import advance_shadow_profit_portfolio

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "shadow" / "experimental_signals.db"
RULES_PATH = ROOT / "docs" / "entry_hour_trial_rules_20261216.md"
RULES_SHA256 = "3f1a749e1300a51cef431f4593d789058aa78f7808d90b345e6dffce0b944a60"
PKT = ZoneInfo("Asia/Karachi")

# ---- Fixed rules. Changing any of these starts a new trial. ----
TRIAL_START = datetime(2026, 12, 16, 12, tzinfo=PKT)
NOON, EVENING = "noon-2 pm", "9-10 pm"
WINDOWS = {NOON: (12, 14), EVENING: (21, 22)}
MIN_UPTIME = 0.90
MAX_WRITE_GAP = timedelta(minutes=20)
SPREAD_MULTIPLE = 1.5
SLIPPAGE_USD = 0.10
OVERLAP_TIME = timedelta(minutes=5)
OVERLAP_USD = 2.0
EARLY_DAYS, EARLY_DROP_USD = 15, -150.0
FIRST_DAYS, FIRST_KEEP_USD = 30, 680.0
FINAL_DAYS, FINAL_KEEP_USD = 60, 945.0
SETUP_STRATEGIES = frozenset({
    "breakout_retest", "h1_engulfing_fibonacci_body", "h4_engulfing_fibonacci_body",
    "ict_high_volume_breakout_retest", "ict_liquidity_sweep_structure_shift",
    "m15_engulfing_fibonacci_body", "m15_m30_momentum_confluence_optional_h1",
    "m15_momentum_optional_h1", "m15_rsi14_reversal_shadow", "m15_weighted_momentum_research",
    "m1_micro_momentum", "m30_engulfing_fibonacci_body", "m30_momentum_optional_h1",
    "m30_weighted_momentum_research", "m5_breakout_retest_continuation", "m5_ema_crossover",
    "m5_opening_range_breakout", "m5_rsi14_reversal_shadow", "m5_rsi14_sweep_mss_buy_shadow",
    "m5_weighted_momentum_research", "trend_following", "trend_pullback",
})
FORWARD_STRATEGIES = frozenset({"m1_trend_pullback", "m5_ema9_21_vwap_m1_pullback"})
EMA_SETUPS = frozenset({"EMA Retest", "Breakout"})

BAR_STOP_SLIPPAGE = 0.05  # already included in the bar-based journals' stop fills
FIRST_TICK_LIMIT = timedelta(minutes=5)
MATCH_USD = 0.02
MIN_MATCH_RATE = 0.95

# One UTC day of ticks: microseconds since 1970, bid, ask.
Ticks = tuple[np.ndarray, np.ndarray, np.ndarray]
Gap = tuple[datetime, datetime]


@dataclass(eq=False)
class Trade:
    strategy: str
    side: str
    opened: datetime
    entry: float
    stop: float
    target: float
    expiry: datetime | None = None
    breakeven: float = 0.0
    from_bars: bool = False
    closed: bool = True
    recorded: float | None = None
    stressed: float | None = None


@dataclass
class DayScore:
    day: date
    status: str = "valid"
    noon: float = 0.0
    evening: float = 0.0
    remaining: float = 0.0
    selected_trades: int = 0
    selected_hours_up: float = 0.0
    remaining_hours_up: float = 0.0

    @property
    def selected(self) -> float:
        return self.noon + self.evening


@dataclass
class Verdict:
    decision: str
    days_used: int
    checks: list[tuple[str, bool]] = field(default_factory=list)


def micros(stamp: datetime) -> int:
    return round((stamp - datetime(1970, 1, 1, tzinfo=UTC)) / timedelta(microseconds=1))


def window_of(stamp: datetime) -> str | None:
    hour = stamp.astimezone(PKT).hour
    return next((name for name, (start, end) in WINDOWS.items() if start <= hour < end), None)


def group_overlaps(trades: Iterable[Trade]) -> list[list[Trade]]:
    """A trade joins the earliest group whose first entry matches its side, time and price."""
    groups: list[list[Trade]] = []
    recent: list[list[Trade]] = []
    for trade in sorted(trades, key=lambda t: (t.opened, t.strategy)):
        recent = [g for g in recent if trade.opened - g[0].opened <= OVERLAP_TIME]
        for group in recent:
            first = group[0]
            if first.side == trade.side and abs(first.entry - trade.entry) <= OVERLAP_USD:
                group.append(trade)
                break
        else:
            groups.append([trade])
            recent.append(groups[-1])
    return groups


def replay(
    trade: Trade, chunks: Iterable[Ticks], until: datetime, spread_multiple: float, slippage: float,
) -> float | None:
    """P/L for 0.01 lot with a wider spread and slippage; None if the ticks end too early.

    The recorded entry moment is kept and its price worsened. Stops can trigger earlier and
    targets later because marks use the wider spread. Targets get no slippage.
    """
    buy = trade.side == "BUY"
    sign = 1 if buy else -1
    entry: float | None = None
    last: float | None = None
    armed = False
    for times, bid, ask in chunks:
        begin = int(np.searchsorted(times, micros(trade.opened), "left"))
        end = len(times)
        if trade.expiry is not None:
            end = int(np.searchsorted(times, micros(trade.expiry), "right"))
        if begin >= end:
            continue
        extra = (spread_multiple - 1) * (ask[begin:end] - bid[begin:end]) / 2
        mark = bid[begin:end] - extra if buy else ask[begin:end] + extra
        if entry is None:
            if times[begin] - micros(trade.opened) > FIRST_TICK_LIMIT / timedelta(microseconds=1):
                return None
            entry = trade.entry + sign * (float(extra[0]) + slippage)
        target_hit = sign * (mark - trade.target) >= 0
        stop_hit = sign * (mark - trade.stop) <= 0
        if trade.breakeven > 0:
            moved = sign * (mark - entry)
            returned = moved <= 0
            if not armed:
                reached = moved >= trade.breakeven
                armed = bool(reached.any())
                returned[: int(np.argmax(reached)) + 1 if armed else len(returned)] = False
            stop_hit = stop_hit | returned
        target_at = int(np.argmax(target_hit)) if target_hit.any() else None
        stop_at = int(np.argmax(stop_hit)) if stop_hit.any() else None
        if target_at is not None and (stop_at is None or target_at <= stop_at):
            fill = trade.target if trade.from_bars else float(mark[target_at])
            return round(sign * (fill - entry), 2)
        if stop_at is not None:
            fill = (
                trade.stop - sign * BAR_STOP_SLIPPAGE if trade.from_bars else float(mark[stop_at])
            )
            return round(sign * (fill - entry) - slippage, 2)
        last = float(mark[-1])
    if entry is None or last is None or trade.expiry is None or trade.expiry > until:
        return None
    return round(sign * (last - entry) - slippage, 2)


def uptime(start: datetime, end: datetime, gaps: Iterable[Gap]) -> float:
    """Share of the interval outside the monitor's write gaps."""
    down = sum(
        (max(timedelta(0), min(end, b) - max(start, a)) for a, b in gaps), timedelta(0),
    )
    return 1 - down / (end - start)


def write_gaps(writes: Iterable[datetime], now: datetime) -> list[Gap]:
    stamps = sorted({*writes, now})
    return [
        (a, b) for a, b in zip(stamps, stamps[1:], strict=False) if b - a > MAX_WRITE_GAP
    ]


def decide(days: list[DayScore]) -> Verdict:
    """Apply the fixed keep/drop rules to valid days in date order."""
    if len(days) >= EARLY_DAYS and sum(d.selected for d in days[:EARLY_DAYS]) < EARLY_DROP_USD:
        return Verdict("DROP (early stop)", EARLY_DAYS)
    if len(days) < FIRST_DAYS:
        return Verdict(f"TOO EARLY: {len(days)} of {FIRST_DAYS} valid days", len(days),
                       _checks(days, FIRST_KEEP_USD))
    first = days[:FIRST_DAYS]
    checks = _checks(first, FIRST_KEEP_USD)
    if all(passed for _, passed in checks):
        return Verdict("KEEP (shadow only)", FIRST_DAYS, checks)
    total = sum(d.selected for d in first)
    if total <= 0 or total - max(d.selected for d in first) < 0:
        return Verdict("DROP", FIRST_DAYS, checks)
    if len(days) < FINAL_DAYS:
        return Verdict(f"EXTENDED: {len(days)} of {FINAL_DAYS} valid days", len(days),
                       _checks(days, FINAL_KEEP_USD))
    checks = _checks(days[:FINAL_DAYS], FINAL_KEEP_USD)
    keep = all(passed for _, passed in checks)
    return Verdict("KEEP (shadow only)" if keep else "DROP", FINAL_DAYS, checks)


def _checks(days: list[DayScore], keep_above: float) -> list[tuple[str, bool]]:
    if not days:
        return []
    total = sum(d.selected for d in days)
    without_top = total - sum(sorted((d.selected for d in days), reverse=True)[:3])
    noon, evening = sum(d.noon for d in days), sum(d.evening for d in days)
    selected_rate, remaining_rate = hourly(days)
    return [
        (f"Total {usd(total)} is above {usd(keep_above)}", total > keep_above),
        (f"Without the three best days: {usd(without_top)}", without_top > 0),
        (f"Both windows positive: {NOON} {usd(noon)}, {EVENING} {usd(evening)}",
         noon > 0 and evening > 0),
        (f"Per hour: {usd(selected_rate)} against {usd(remaining_rate)} in remaining hours",
         selected_rate > remaining_rate),
    ]


def hourly(days: list[DayScore]) -> tuple[float, float]:
    selected, remaining = sum(d.selected_hours_up for d in days), sum(
        d.remaining_hours_up for d in days
    )
    return (
        sum(d.selected for d in days) / selected if selected else 0.0,
        sum(d.remaining for d in days) / remaining if remaining else 0.0,
    )


def usd(value: float) -> str:
    return f"{'-' if value < 0 else '+'}${abs(value):,.2f}"


def _utc(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def load_trades(
    db: sqlite3.Connection, symbol: str, start: datetime, end: datetime,
) -> tuple[list[Trade], list[datetime]]:
    """Roster trades entered in the period, and cursors of setups that could still fill."""
    trades: list[Trade] = []
    waiting: list[datetime] = []
    for cursor, name, raw, closed_at in db.execute("""
        SELECT cursor_at, json_extract(candidate,'$.strategy_name'), outcome, closed_at
        FROM setup_shadow_outcomes
    """):
        if name not in SETUP_STRATEGIES:
            continue
        o = json.loads(raw)
        if o["entry_at"] is None or o["entry_price"] is None:
            if closed_at is None:
                waiting.append(_utc(cursor))
            continue
        if closed_at is not None and o["pnl"] is None:
            continue
        trades.append(Trade(
            name, o["direction"], _utc(o["entry_at"]), o["entry_price"], o["stop"], o["target"],
            expiry=_utc(o["expiry"]), breakeven=o["breakeven_distance"],
            closed=closed_at is not None, recorded=o["pnl"],
        ))
    for name, side, opened, entry, stop, target, closed_at, pnl in db.execute("""
        SELECT strategy, side, opened, entry, stop, target, closed, pnl FROM forward_exits
        WHERE symbol=? AND variant='fixed'
    """, (symbol,)):
        if name in FORWARD_STRATEGIES:
            trades.append(Trade(name, side, _utc(opened), entry, stop, target, from_bars=True,
                                closed=closed_at is not None, recorded=pnl))
    for name, side, opened, entry, stop, target, closed_at, pnl in db.execute("""
        SELECT setup_type, side, opened_at, entry, stop, target, closed_at, pnl
        FROM ema_wick_shadow_trade WHERE symbol=?
    """, (f"{symbol}/M5/swing/5",)):
        if name in EMA_SETUPS:
            trades.append(Trade(name, side, _utc(opened), entry, stop, target, from_bars=True,
                                closed=closed_at is not None, recorded=pnl))
    return [t for t in trades if start <= t.opened < end], waiting


def day_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time(), PKT)
    return start, start + timedelta(days=1)


def day_status(
    day: date, now: datetime, last_write: datetime, gaps: list[Gap], waiting: list[datetime],
    groups: list[list[Trade]],
) -> str:
    """'valid', or why the day cannot be scored."""
    if day.weekday() >= 5:
        return "not counted: weekend"
    midnight, day_end = day_bounds(day)
    for name, (first, last) in WINDOWS.items():
        start, end = midnight + timedelta(hours=first), midnight + timedelta(hours=last)
        if now >= end and (share := uptime(start, end, gaps)) < MIN_UPTIME:
            return f"not counted: monitor up {share:.0%} of {name}"
    if now < day_end or last_write < day_end:
        return "pending: day not finished"
    if any(cursor < day_end for cursor in waiting) or any(
        not t.closed for group in groups for t in group
    ):
        return "pending: trades still open"
    if any(t.stressed is None for group in groups for t in group):
        return "pending: no tick result for every trade"
    return "valid"


def score_day(day: date, start: datetime, groups: list[list[Trade]], gaps: list[Gap]) -> DayScore:
    score = DayScore(day)
    midnight, day_end = day_bounds(day)
    for first, last in WINDOWS.values():
        a, b = midnight + timedelta(hours=first), midnight + timedelta(hours=last)
        score.selected_hours_up += uptime(a, b, gaps) * (last - first)
    begin = max(midnight, start)
    total_up = uptime(begin, day_end, gaps) * ((day_end - begin) / timedelta(hours=1))
    score.remaining_hours_up = total_up - score.selected_hours_up
    for group in groups:
        if any(t.stressed is None for t in group):
            continue
        pnl = mean(t.stressed for t in group if t.stressed is not None)
        window = window_of(group[0].opened)
        if window == NOON:
            score.noon += pnl
        elif window == EVENING:
            score.evening += pnl
        else:
            score.remaining += pnl
        score.selected_trades += window is not None
    return score


def tick_source(
    gateway: ReadOnlyMT5Gateway, symbol: str, until: datetime,
) -> Callable[[Trade], Iterator[Ticks]]:
    @lru_cache(maxsize=8)
    def load(day: date) -> Ticks:
        begin = datetime.combine(day, time(), UTC)
        frame = gateway.ticks(
            symbol, begin, min(begin + timedelta(days=1), until), allow_empty=True,
        )
        if frame.empty:
            empty = np.array([], dtype=float)
            return empty.astype("int64"), empty, empty
        frame = frame[(frame["bid"] > 0) & (frame["ask"] >= frame["bid"])]
        frame = frame.sort_values("time", kind="stable")
        # `until` and midnight belong to one chunk only, so trim the closed right edge.
        stamps = frame["time"].to_numpy(dtype="datetime64[us]").astype("int64")
        keep = stamps < micros(begin + timedelta(days=1))
        return stamps[keep], frame["bid"].to_numpy()[keep], frame["ask"].to_numpy()[keep]

    def chunks(trade: Trade) -> Iterator[Ticks]:
        last = min(trade.expiry or until, until)
        day = trade.opened.date()
        while datetime.combine(day, time(), UTC) < last:
            yield load(day)
            day += timedelta(days=1)

    return chunks


def take_snapshot(path: Path) -> sqlite3.Connection:
    """Copy the database into memory and let go of the file.

    The backup is one consistent copy that takes about a second. Nothing is written to disk, so
    nothing is left behind even if the process is killed.
    """
    snapshot = sqlite3.connect(":memory:")
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as live:
            live.backup(snapshot)
    except BaseException:
        snapshot.close()
        raise
    return snapshot


def one_position_pnl(
    db: sqlite3.Connection, gateway: ReadOnlyMT5Gateway, settings: Settings, start: datetime,
    now: datetime, days: set[date],
) -> tuple[int, float]:
    """Bot's one-position portfolio on selected-hour roster entries, at recorded prices."""
    minutes = int((now - start) / timedelta(minutes=1)) + 60
    m1 = gateway.bars(settings.symbol, Timeframe.M1, min(minutes, 99_000))
    spec = gateway.symbol_spec(settings.symbol)

    def wanted(name: str, roster: frozenset[str], opened: str | None) -> bool:
        if name not in roster or opened is None:
            return False
        stamp = _utc(opened)
        return (
            stamp >= start and window_of(stamp) is not None
            and stamp.astimezone(PKT).date() in days
        )

    sources = (
        ("setup_shadow_outcomes", "json_extract(candidate,'$.strategy_name')",
         "json_extract(outcome,'$.entry_at')", SETUP_STRATEGIES),
        ("forward_exits", "strategy", "opened", FORWARD_STRATEGIES),
        ("ema_wick_shadow_trade", "setup_type", "opened_at", EMA_SETUPS),
        ("ema_wick_state", None, None, frozenset[str]()),
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "replay.db"
        with closing(sqlite3.connect(path)) as copy, copy:
            for table, name_sql, opened_sql, roster in sources:
                copy.execute(db.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,),
                ).fetchone()[0])
                if name_sql is None:
                    continue
                query = f"SELECT {name_sql}, {opened_sql}, * FROM {table}"
                rows = [row[2:] for row in db.execute(query) if wanted(row[0], roster, row[1])]
                if rows:
                    marks = ",".join("?" * len(rows[0]))
                    copy.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
        # The first call only starts the portfolio clock; the second replays the whole period.
        for moment in (start, now):
            advance_shadow_profit_portfolio(
                path, settings.symbol, moment, m1=m1, spec=spec,
                slippage_points=settings.phase1_slippage_points,
            )
        with closing(sqlite3.connect(path)) as copy:
            count, total = copy.execute(
                "SELECT COUNT(pnl), COALESCE(SUM(pnl),0) FROM shadow_profit_trades"
            ).fetchone()
    return int(count), float(total)


def print_days(scores: list[DayScore]) -> None:
    print(f"{'Day':<12}{'Noon-2 pm':>12}{'9-10 pm':>12}{'Selected':>12}{'Remaining':>12}  Status")
    for d in scores:
        values = (
            (d.noon, d.evening, d.selected, d.remaining) if d.status == "valid" else (None,) * 4
        )
        cells = "".join(f"{'-' if v is None else usd(v):>12}" for v in values)
        print(f"{d.day:%a %d %b}  {cells}  {d.status}")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--check-history", action="store_true",
                        help="verify the calculation on 2-15 Dec 2026 (not part of the trial)")
    history = parser.parse_args().check_history
    settings = Settings()
    now = datetime.now(UTC) - timedelta(seconds=5)
    start, end = TRIAL_START, now
    if history:
        start, end = datetime(2026, 12, 2, tzinfo=PKT), datetime(2026, 12, 16, tzinfo=PKT)

    rules_ok = (
        RULES_PATH.exists()
        and hashlib.sha256(RULES_PATH.read_bytes()).hexdigest() == RULES_SHA256
    )
    print("HISTORY CHECK, 2-15 Dec 2026: not trial results" if history
          else f"Entry-hour shadow trial, as of {now.astimezone(PKT):%d %b %Y %H:%M} PKT")
    print(f"Rules file: {'unchanged' if rules_ok else 'CHANGED OR MISSING - do not trust this'}")

    with closing(take_snapshot(DB_PATH)) as db:
        trades, waiting = load_trades(db, settings.symbol, start, end)
        writes = [_utc(row[0]) for row in db.execute("""
            SELECT first_seen_at FROM experimental_signals
            UNION SELECT last_seen_at FROM experimental_signals
        """)]
        gaps = write_gaps(writes, now)
        with ReadOnlyMT5Gateway(
            settings.mt5_path,
            bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
            tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
        ) as gateway:
            chunks = tick_source(gateway, settings.symbol, now)
            closed = sorted((t for t in trades if t.closed), key=lambda t: t.opened)
            matched = 0
            for trade in closed:
                trade.stressed = replay(trade, chunks(trade), now, SPREAD_MULTIPLE, SLIPPAGE_USD)
                plain = replay(trade, chunks(trade), now, 1.0, 0.0)
                matched += (
                    plain is not None and trade.recorded is not None
                    and abs(plain - trade.recorded) <= MATCH_USD + 1e-9
                )

            by_day: dict[date, list[list[Trade]]] = {}
            for group in group_overlaps(trades):
                by_day.setdefault(group[0].opened.astimezone(PKT).date(), []).append(group)
            scores: list[DayScore] = []
            day = start.astimezone(PKT).date()
            while day <= (end - timedelta(microseconds=1)).astimezone(PKT).date():
                groups = by_day.get(day, [])
                score = score_day(day, start, groups, gaps)
                if not history:
                    score.status = day_status(day, now, max(writes), gaps, waiting, groups)
                if groups or not history:
                    scores.append(score)
                day += timedelta(days=1)

            # Score in date order: a pending day holds back the days after it.
            valid: list[DayScore] = []
            for score in scores:
                if score.status.startswith("pending"):
                    break
                if score.status == "valid":
                    valid.append(score)
            verdict = decide(valid)
            used = valid if history else valid[: verdict.days_used]
            portfolio: tuple[int, float] | None = None
            if used:
                try:
                    portfolio = one_position_pnl(
                        db, gateway, settings, start, now, {d.day for d in used},
                    )
                except (MT5UnavailableError, ValueError) as exc:
                    print(f"One-position replay unavailable: {exc}")

    if closed:
        rate = matched / len(closed)
        print(f"Replay check: {matched} of {len(closed)} trades match the recorded P/L"
              f"{'' if rate >= MIN_MATCH_RATE else ' - TOO FEW, check ticks and broker clock'}")
    print("Scoring: overlaps counted once, 1.5x spread, $0.10 slippage, 0.01 lot\n")
    print_days(scores)
    if used:
        selected_rate, remaining_rate = hourly(used)
        print(f"\nSelected hours {usd(sum(d.selected for d in used))} from "
              f"{sum(d.selected_trades for d in used)} trades over {len(used)} days "
              f"({sum(d.selected > 0 for d in used)} profitable)")
        print(f"Remaining hours {usd(sum(d.remaining for d in used))}; per hour "
              f"{usd(selected_rate)} selected, {usd(remaining_rate)} remaining")
        if portfolio is not None:
            print(f"One position at a time, selected hours, no extra costs: "
                  f"{usd(portfolio[1])} from {portfolio[0]} trades (for information only)")
    if history:
        expected = {"noon": 153, "evening": 188, "remaining": -580}
        actual = {name: sum(getattr(d, name) for d in used) for name in expected}
        passed = all(abs(actual[name] - value) <= 1 for name, value in expected.items())
        print(f"\nPublished figures: {expected}\nThis run: "
              f"{ {name: round(value, 2) for name, value in actual.items()} }")
        print("HISTORY CHECK PASSED" if passed else "HISTORY CHECK FAILED")
        return 0 if passed else 1
    print(f"\nDecision: {verdict.decision}")
    if verdict.checks:
        print("Keep conditions" + (
            " so far (not a decision yet)" if verdict.decision[:3] in ("TOO", "EXT") else ""
        ))
        for text, ok in verdict.checks:
            print(f"  [{'x' if ok else ' '}] {text}")
    return 0 if rules_ok else 1


if __name__ == "__main__":
    sys.exit(main())
