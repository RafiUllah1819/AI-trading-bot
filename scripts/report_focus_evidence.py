"""Keep/drop evidence report for the dashboard's focused strategies.

Read-only: opens the shadow database in SQLite read-only mode and writes one Markdown
file. Results are simulated (shadow) trades, not broker fills. Days are Pakistan time,
matching the dashboard, and are the unit of resampling because trades inside a day are
highly correlated (the same EMAs fire in the same direction).

Usage:  .venv\\Scripts\\python.exe scripts\\report_focus_evidence.py
"""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "shadow" / "experimental_signals.db"
PKT = ZoneInfo("Asia/Karachi")
BOOTSTRAPS = 10_000
MIN_TRADES = 30
MIN_DAYS = 5
MIN_BETS = 20
TARGET_BETS = 60
KEEP_MAX_R_P = 0.30
MIN_RATE_BETS = 5
CLUSTER_GAP_MINUTES = 45

# (display name, source, match). Prefix match on strategy name for setup outcomes.
FOCUS: list[tuple[str, str, str]] = [
    ("M5 Weighted Momentum", "setup", "m5_weighted_momentum"),
    ("M15 Weighted Momentum", "setup", "m15_weighted_momentum"),
    ("M30 Weighted Momentum", "setup", "m30_weighted_momentum"),
    ("M15 Momentum (optional H1)", "setup", "m15_momentum_optional_h1"),
    ("M15 Momentum, bar-confirmed (challenger)", "setup", "=m15_momentum_confirmed"),
    (
        "M15 Momentum, bar-confirmed + session (challenger)",
        "setup", "=m15_momentum_confirmed_session",
    ),
    ("M30 Momentum (optional H1)", "setup", "=m30_momentum_optional_h1"),
    ("M30 Momentum, 0.75R target (challenger)", "setup", "=m30_momentum_optional_h1_target075"),
    ("M30 Momentum, 1R trailing stop (challenger)", "setup", "=m30_momentum_optional_h1_trail"),
    ("M15/M30 Momentum Confluence", "setup", "m15_m30_momentum_confluence"),
    ("M5 EMA 9/21 Crossover", "setup", "m5_ema_crossover"),
    ("M5 Opening Range Breakout", "setup", "=m5_opening_range_breakout"),
    (
        "M5 Opening Range Breakout, real London/NY opens (challenger)",
        "setup", "=m5_opening_range_breakout_local_open",
    ),
    ("M5 Breakout Retest Continuation", "setup", "m5_breakout_retest_continuation"),
    ("ICT Liquidity Sweep / Structure Shift", "setup", "ict_liquidity_sweep"),
    ("ICT High-Volume Breakout Retest", "setup", "ict_high_volume_breakout"),
    ("RSI(14) reversal (M5)", "setup", "m5_rsi14_reversal"),
    ("m1 micro momentum", "setup", "m1_micro_momentum"),
    ("m15 engulfing Fibonacci", "setup", "m15_engulfing_fibonacci"),
    ("m30 engulfing Fibonacci", "setup", "m30_engulfing_fibonacci"),
    ("M1 Trend Pullback (fixed $15/$15)", "fwd_fixed", "m1_trend_pullback"),
    ("M1 Trend Pullback (original exits)", "fwd_base", "m1_trend_pullback"),
    ("M5 EMA/VWAP M1 Pullback (fixed $15/$15)", "fwd_fixed", "m5_ema9_21_vwap_m1_pullback"),
    ("M5 EMA/VWAP M1 Pullback (original exits)", "fwd_base", "m5_ema9_21_vwap_m1_pullback"),
    ("M5 EMA 9/21 Retest ($5 TP)", "ema_wick", "EMA Retest"),
    ("M5 EMA 9/21 Breakout ($5 TP)", "ema_wick", "Breakout"),
    ("EMA 9/15 Base Breakout", "fwd_fixed", "ema915"),
]


@dataclass
class Trade:
    opened: datetime
    closed: datetime
    side: str
    pnl: float
    r: float | None = None


def _stamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _cash_r(
    pnl: float | None, entry: float | None, stop: float | None, gain: float | None,
    loss: float | None,
) -> float | None:
    """Profit as a multiple of the initial risk, for tables that only store cash P/L."""
    if None in (pnl, entry, stop, gain, loss) or entry == stop:
        return None
    unit = gain if pnl >= 0 else loss  # type: ignore[operator]
    risk_cash = abs(entry - stop) * unit  # type: ignore[operator]
    return pnl / risk_cash if risk_cash else None


def load(db: sqlite3.Connection) -> dict[str, list[Trade]]:
    out: dict[str, list[Trade]] = {name: [] for name, _, _ in FOCUS}
    setup = db.execute(
        """SELECT json_extract(candidate,'$.strategy_name'), json_extract(candidate,'$.direction'),
                  closed_at, json_extract(outcome,'$.pnl'), json_extract(outcome,'$.entry_at'),
                  json_extract(outcome,'$.pnl_r')
           FROM setup_shadow_outcomes WHERE closed_at IS NOT NULL"""
    ).fetchall()
    fwd = db.execute(
        "SELECT strategy, variant, side, closed, pnl, opened, entry, stop, gain, loss "
        "FROM forward_exits "
        "WHERE closed IS NOT NULL"
    ).fetchall()
    wick = db.execute(
        """SELECT setup_type, side, closed_at, pnl, opened_at, entry, stop, profit_scale, loss_scale
           FROM ema_wick_shadow_trade
           WHERE closed_at IS NOT NULL AND symbol LIKE '%/M5/swing/5' AND status != 'OPEN'"""
    ).fetchall()
    for name, source, match in FOCUS:
        if source == "setup":
            # A leading "=" means exact name; otherwise prefix match.
            rows = [
                (s, c, p, o, r) for n, s, c, p, o, r in setup
                if n and (n == match[1:] if match.startswith("=") else n.startswith(match))
            ]
        elif source in ("fwd_fixed", "fwd_base"):
            variant = "fixed" if source == "fwd_fixed" else "baseline"
            rows = [
                (s, c, p, o, _cash_r(p, e, sp, g, lo))
                for st, v, s, c, p, o, e, sp, g, lo in fwd
                if st.startswith(match) and v == variant
            ]
        else:
            rows = [
                (s, c, p, o, _cash_r(p, e, sp, g, lo))
                for t, s, c, p, o, e, sp, g, lo in wick if t == match
            ]
        out[name] = [
            Trade(_stamp(o or c), _stamp(c), str(s), float(p), None if r is None else float(r))
            for s, c, p, o, r in rows if p is not None
        ]
    return out


def by_day(trades: list[Trade]) -> dict[str, list[float]]:
    days: dict[str, list[float]] = {}
    for t in sorted(trades, key=lambda x: x.closed):
        days.setdefault(t.closed.astimezone(PKT).date().isoformat(), []).append(t.pnl)
    return days


def bootstrap(days: dict[str, list[float]], rng: random.Random) -> tuple[float, float, float]:
    """Resample whole days; return 95% CI of $/trade and P(mean <= 0)."""
    values = [(sum(v), len(v)) for v in days.values()]
    means: list[float] = []
    for _ in range(BOOTSTRAPS):
        sample = [rng.choice(values) for _ in values]
        count = sum(n for _, n in sample)
        means.append(sum(p for p, _ in sample) / count if count else 0.0)
    means.sort()
    return (
        means[int(0.025 * BOOTSTRAPS)],
        means[int(0.975 * BOOTSTRAPS)],
        sum(m <= 0 for m in means) / BOOTSTRAPS,
    )


def max_drawdown(trades: list[Trade]) -> float:
    peak = equity = worst = 0.0
    for t in sorted(trades, key=lambda x: x.closed):
        equity += t.pnl
        peak = max(peak, equity)
        worst = min(worst, equity - peak)
    return worst


def independent_bets(trades: list[Trade]) -> list[list[Trade]]:
    """Group same-side trades opened within CLUSTER_GAP_MINUTES of the previous one.

    A momentum rule re-signals on every bar of one trend, so a cluster is one bet.
    """
    clusters: list[list[Trade]] = []
    for t in sorted(trades, key=lambda x: x.opened):
        last = clusters[-1][-1] if clusters else None
        if last and last.side == t.side and (t.opened - last.opened).total_seconds() <= (
            CLUSTER_GAP_MINUTES * 60
        ):
            clusters[-1].append(t)
        else:
            clusters.append([t])
    return clusters


def one_at_a_time(trades: list[Trade]) -> list[Trade]:
    """Replay the way the demo follower trades: skip signals while a position is open."""
    kept: list[Trade] = []
    free_at: datetime | None = None
    for t in sorted(trades, key=lambda x: x.opened):
        if free_at is None or t.opened >= free_at:
            kept.append(t)
            free_at = t.closed
    return kept


def verdict(
    n: int, n_days: int, net: float, p_nonpos: float, ex_best: float, win_days: float,
    bets: int, bet_mean: float, seq_net: float, r_bet: float = float("nan"),
    r_p: float = float("nan"),
) -> str:
    if n < MIN_TRADES or n_days < MIN_DAYS:
        return "TOO FEW DATA"
    if net < 0 and p_nonpos >= 0.75:
        return "DROP"
    if bets >= MIN_BETS and r_bet < 0 and r_p >= 0.85:
        return "DROP"
    if (
        net > 0 and p_nonpos <= 0.25 and ex_best > 0 and win_days >= 0.5
        and bets >= MIN_BETS and bet_mean > 0 and seq_net > 0 and r_bet >= 0
        and r_p <= KEEP_MAX_R_P
    ):
        return "KEEP (WATCH)"
    return "INCONCLUSIVE"


def weeks_to_target(since: datetime, until: datetime, bets: int) -> float:
    """Weeks until TARGET_BETS independent bets at the strategy's own observed rate.

    NaN when there are too few bets to estimate a rate; 0 once the target is reached.
    """
    if bets >= TARGET_BETS:
        return 0.0
    if bets < MIN_RATE_BETS:
        return float("nan")
    span_days = max(7.0, (until - since).total_seconds() / 86400)
    return (TARGET_BETS - bets) / (bets / span_days * 7)


def analyse(
    trades: list[Trade], rng: random.Random, since: datetime, until: datetime,
) -> dict[str, float | str | int]:
    pnls = [t.pnl for t in trades]
    days = by_day(trades)
    daily = {d: sum(v) for d, v in days.items()}
    net = sum(pnls)
    wins = [p for p in pnls if p > 0]
    losses = [-p for p in pnls if p <= 0]
    lo, hi, p_nonpos = bootstrap(days, rng)
    clusters = independent_bets(trades)
    bet_mean = sum(sum(t.pnl for t in c) / len(c) for c in clusters) / len(clusters)
    bet_wins = sum(sum(t.pnl for t in c) > 0 for c in clusters) / len(clusters)
    seq = one_at_a_time(trades)
    seq_net = sum(t.pnl for t in seq)
    bet_r = [
        sum(t.r for t in c if t.r is not None) / sum(t.r is not None for t in c)
        for c in clusters if any(t.r is not None for t in c)
    ]
    r_trades = [t.r for t in trades if t.r is not None]
    if bet_r:
        r_means = sorted(
            sum(rng.choice(bet_r) for _ in bet_r) / len(bet_r) for _ in range(BOOTSTRAPS)
        )
        r_lo, r_hi = r_means[int(0.025 * BOOTSTRAPS)], r_means[int(0.975 * BOOTSTRAPS)]
        r_p = sum(m <= 0 for m in r_means) / BOOTSTRAPS
        r_bet = sum(bet_r) / len(bet_r)
    else:
        r_lo = r_hi = r_p = r_bet = float("nan")
    best = max(daily.values())
    gross_loss = sum(losses)
    sides = {s: sum(t.pnl for t in trades if t.side == s) for s in ("BUY", "SELL")}
    win_days = sum(v > 0 for v in daily.values()) / len(daily)
    return {
        "n": len(pnls), "days": len(daily), "net": net, "per_trade": net / len(pnls),
        "win_rate": len(wins) / len(pnls),
        "break_even": (
            (gross_loss / len(losses)) / (sum(wins) / len(wins) + gross_loss / len(losses))
            if wins and losses else float("nan")
        ),
        "pf": sum(wins) / gross_loss if gross_loss else float("inf"),
        "ci_lo": lo, "ci_hi": hi, "p_nonpos": p_nonpos,
        "win_days": win_days, "best_day": best, "worst_day": min(daily.values()),
        "ex_best": net - best, "drawdown": max_drawdown(trades),
        "buy": sides["BUY"], "sell": sides["SELL"],
        "bets": len(clusters), "bet_mean": bet_mean, "bet_wins": bet_wins,
        "weeks_to_target": weeks_to_target(since, until, len(clusters)),
        "seq_n": len(seq), "seq_net": seq_net,
        "r_trade": sum(r_trades) / len(r_trades) if r_trades else float("nan"),
        "r_bet": r_bet, "r_lo": r_lo, "r_hi": r_hi, "r_p": r_p,
        "verdict": verdict(
            len(pnls), len(daily), net, p_nonpos, net - best, win_days,
            len(clusters), bet_mean, seq_net, r_bet, r_p,
        ),
    }


def usd(value: float) -> str:
    return f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"


def weeks_text(value: float) -> str:
    if value != value:
        return "n/a"
    if value == 0:
        return "reached"
    return f"{value:.0f} wk" if value < 52 else ">1 yr"


def rfmt(value: float) -> str:
    return "n/a" if value != value else f"{value:+.2f}"


def pct2(value: float) -> str:
    return "n/a" if value != value else f"{value:.2f}"


def pct(value: float) -> str:
    return "n/a" if value != value else f"{value * 100:.0f}"


def render(results: dict[str, dict[str, float | str | int] | None], window: str) -> str:
    lines = [
        "# Focus strategy keep/drop evidence",
        "",
        f"Generated {datetime.now(PKT):%d-%b-%Y %H:%M} PKT from "
        "`data/shadow/experimental_signals.db`. "
        f"Closed shadow trades, {window}. **Simulated results, not broker fills.**",
        "",
        "## How to read this",
        "",
        "- **P(≤0)** is the chance the true average $/trade is zero or negative, from "
        f"{BOOTSTRAPS:,} resamples of *whole days* (days are the unit because trades within a "
        "day are correlated).",
        "- **Ex-best day** is net P/L with the single best day removed.",
        f"- **Verdict rules:** TOO FEW DATA if under {MIN_TRADES} trades or {MIN_DAYS} days. "
        "DROP if net < 0 and P(≤0) ≥ 0.75. KEEP (WATCH) if net > 0, P(≤0) ≤ 0.25, "
        "ex-best-day > 0 and at least half the days are positive, **and** the evidence holds "
        f"up on independent bets: at least {MIN_BETS} bets, a positive average per bet and a "
        "positive one-position-at-a-time replay. Otherwise INCONCLUSIVE.",
        "- **R** is profit as a multiple of each trade's initial risk, so a wide stop does not "
        "outweigh a narrow one the way dollars at a fixed lot size do. **R/bet** averages R "
        "inside each bet, then across bets; its range resamples whole bets. A strategy is also "
        f"DROP when it has at least {MIN_BETS} bets, negative R/bet and P(R/bet ≤0) ≥ 0.85, "
        f"and cannot be KEEP unless R/bet is non-negative with P(R/bet ≤0) ≤ {KEEP_MAX_R_P}.",
        f"- **Weeks to {TARGET_BETS} bets** extrapolates each strategy's own bet rate (at least "
        f"7 days of history, at least {MIN_RATE_BETS} bets). Around {TARGET_BETS} independent "
        "bets the 95% range on R per bet narrows to roughly ±0.25R, so only an edge of about "
        "+0.25R or more can be told from zero; strategies that need more than a few months are "
        "unlikely ever to be validated at their current signal rate.",
        f"- **Bets** group same-direction trades opened within {CLUSTER_GAP_MINUTES} minutes of "
        "each other: a momentum rule re-signals on every bar of one trend, so one trend is one "
        "bet, not many trades. **$/bet** is the average P/L per trade inside a bet, averaged "
        "over bets. **1-at-a-time** replays the trades the way the demo follower takes them "
        "(skip a signal while a position is open).",
        "- With this many strategies tested, a few will look good by luck. KEEP (WATCH) means "
        "\"continue collecting data\", not \"trade it\".",
        "",
        "## Summary",
        "",
        "| Strategy | Verdict | Trades | Days | Net | $/trade | 95% range $/trade | P(≤0) | "
        "Win % | Break-even % | Ex-best day | Win days | Max DD | Bets | $/bet | 1-at-a-time | "
        "R/trade | R/bet | R/bet 95% range | P(R/bet ≤0) | Weeks to 60 bets |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---|---:|---:|",
    ]
    order = {"KEEP (WATCH)": 0, "INCONCLUSIVE": 1, "TOO FEW DATA": 2, "DROP": 3}
    rows = sorted(
        ((n, r) for n, r in results.items() if r is not None),
        key=lambda item: (order[str(item[1]["verdict"])], -float(item[1]["per_trade"])),
    )
    for name, r in rows:
        lines.append(
            f"| {name} | **{r['verdict']}** | {r['n']} | {r['days']} | {usd(r['net'])} | "
            f"{r['per_trade']:+.2f} | {r['ci_lo']:+.2f} to {r['ci_hi']:+.2f} | "
            f"{r['p_nonpos']:.2f} | "
            f"{pct(float(r['win_rate']))} | {pct(float(r['break_even']))} | "
            f"{usd(r['ex_best'])} | {pct(float(r['win_days']))}% | {usd(r['drawdown'])} | "
            f"{r['bets']} | {r['bet_mean']:+.2f} | {r['seq_n']} / {usd(r['seq_net'])} | "
            f"{rfmt(r['r_trade'])} | {rfmt(r['r_bet'])} | "
            f"{rfmt(r['r_lo'])} to {rfmt(r['r_hi'])} | {pct2(r['r_p'])} | "
            f"{weeks_text(float(r['weeks_to_target']))} |"
        )
    missing = [n for n, r in results.items() if r is None]
    if missing:
        lines += ["", "**No closed trades recorded:** " + ", ".join(missing) + "."]
    lines += [
        "", "## Direction split (net P/L)", "",
        "| Strategy | BUY | SELL | Best day | Worst day |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in rows:
        lines.append(
            f"| {name} | {usd(r['buy'])} | {usd(r['sell'])} | "
            f"{usd(r['best_day'])} | {usd(r['worst_day'])} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    db = sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)
    rng = random.Random(7)
    data = load(db)
    stamps = [t.closed for trades in data.values() for t in trades]
    window = f"{min(stamps).astimezone(PKT):%d %b} to {max(stamps).astimezone(PKT):%d %b %Y}"
    until = max(stamps)
    # A strategy has been observed since its source table's first trade, even if it has not
    # fired since then; sources are the journal tables behind each FOCUS row.
    source_of = {name: source for name, source, _ in FOCUS}
    start: dict[str, datetime] = {}
    for name, trades in data.items():
        if trades:
            src = source_of[name]
            start[src] = min(start.get(src, until), min(t.opened for t in trades))
    results = {
        name: (analyse(trades, rng, start[source_of[name]], until) if trades else None)
        for name, trades in data.items()
    }
    out = ROOT / "docs" / f"focus_strategy_evidence_{datetime.now(PKT):%Y%m%d}.md"
    out.write_text(render(results, window), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
