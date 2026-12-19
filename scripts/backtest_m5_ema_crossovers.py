"""Replay fixed M5 EMA crossover rules against XM bid/ask tick history."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import MT5UnavailableError, ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import Timeframe
from goldbot.experimental.ema_diagnostics import m5_ema_observations
from goldbot.safety.demo_guard import DemoAccountGuard

LOT = 0.01
SLIPPAGE = 0.05
WARMUP = 250
BARS = 6_000
HOLD = timedelta(hours=4)


def metrics(trades: list[dict[str, Any]]) -> dict[str, float | int | None]:
    profits = [trade["pnl_usd"] for trade in trades]
    gains = sum(p for p in profits if p > 0)
    losses = -sum(p for p in profits if p < 0)
    balance = peak = drawdown = 0.0
    for p in profits:
        balance += p
        peak = max(balance, peak)
        drawdown = max(drawdown, peak - balance)
    risk = [trade["pnl_r"] for trade in trades]
    return {
        "trades": len(trades),
        "win_rate_pct": round(sum(p > 0 for p in profits) * 100 / len(profits), 2)
        if profits else None,
        "profit_factor": round(gains / losses, 3) if losses else None,
        "net_pnl_usd": round(balance, 2),
        "expectancy_usd": round(balance / len(profits), 3) if profits else None,
        "expectancy_r": round(sum(risk) / len(risk), 4) if risk else None,
        "max_closed_trade_drawdown_usd": round(drawdown, 2),
    }


def replay_snapshot(path: Path) -> None:
    settings = Settings()
    metadata = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    spec = metadata["symbol_spec"]
    frame = m5_ema_observations(pd.read_parquet(path / "M5.parquet")).reset_index(drop=True)
    frame["entry_spread"] = frame["spread"].shift() * spec["point"]
    midpoint: Any = frame["closed_at"].iloc[int(len(frame) * 0.7)]
    trades: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    busy_until = 0
    stop_before = len(frame) - 48
    signals = frame.loc[frame["direction"].notna() & (frame.index >= WARMUP)]
    signals = signals.loc[signals.index < stop_before]
    for raw in signals.itertuples():
        row: Any = raw
        i = row.Index + 1
        if i <= busy_until:
            skipped["open_position"] += 1
            continue
        next_bar: Any = next(frame.iloc[i:i + 1].itertuples(index=False))
        if next_bar.time != row.closed_at:
            skipped["missing_next_bar"] += 1
            continue
        if row.spread > settings.max_spread_points:
            skipped["spread_above_limit"] += 1
            continue
        buy = row.direction == "BUY"
        sign = 1 if buy else -1
        fill = next_bar.open + (next_bar.entry_spread if buy else 0) + sign * SLIPPAGE
        risk = row.stop_distance
        if not pd.notna(risk) or risk <= spec["stops_level"] * spec["point"]:
            skipped["invalid_stop_distance"] += 1
            continue
        stop = fill - sign * risk
        target = fill + sign * risk * settings.min_reward_risk
        reason = "TIME"
        for raw_bar in frame.iloc[i:i + 48].itertuples():
            bar: Any = raw_bar
            spread = max(bar.entry_spread, bar.spread * spec["point"]) if not buy else 0
            low, high = bar.low + spread, bar.high + spread
            mark = bar.close + spread
            if (low <= stop if buy else high >= stop):
                mark = min(stop, bar.open) if buy else max(stop, bar.open + spread)
                reason = "SL"
                break
            if (high >= target if buy else low <= target):
                mark = target
                reason = "TP"
                break
        busy_until = bar.Index
        move = sign * (mark - fill) - SLIPPAGE
        tick_value = spec["tick_value_profit"] if move >= 0 else spec["tick_value_loss"]
        trades.append({
            "signal": row.closed_at.isoformat(), "exit_bar_close": bar.closed_at.isoformat(),
            "side": row.direction, "reason": reason,
            "pnl_usd": round(move / spec["tick_size"] * tick_value * LOT, 2),
            "pnl_r": move / risk,
        })
    first: Any = frame["closed_at"].iloc[WARMUP]
    last: Any = frame["closed_at"].iloc[stop_before - 1]
    report = {
        "source": metadata["snapshot_id"],
        "server": metadata["server"],
        "start_utc": first.isoformat(),
        "end_utc": last.isoformat(),
        "later_30_percent_start_utc": midpoint.isoformat(),
        "crossovers": len(signals),
        "skips": dict(skipped),
        "assumptions": {
            "quote_resolution": "XM M5 bid OHLC with recorded spread, no intrabar tick sequence",
            "lot": LOT, "slippage_each_side": SLIPPAGE,
            "spread_cap_points": settings.max_spread_points,
            "commission_swap_usd_assumed": 0,
            "maximum_holding_closed_bars": 48,
            "reward_risk": settings.min_reward_risk,
            "same_bar_stop_and_target": "Stop first",
            "account_equity_limits_replayed": False,
        },
        "overall": metrics(trades),
        "later_30_percent": metrics([
            trade for trade in trades if datetime.fromisoformat(trade["signal"]) >= midpoint
        ]),
        "trade_history": trades,
    }
    save_report(report, f"xm_m5_ema_snapshot_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json")


def save_report(report: dict[str, Any], filename: str) -> None:
    path = Path("data/reports") / filename
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path.resolve())
    print(json.dumps({key: value for key, value in report.items() if key != "trade_history"}))


def main() -> None:
    settings = Settings()
    now = datetime.now(UTC)
    trades: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
        if (
            not account
            or account.currency != "USD"
            or not guard.inspect_for_execution(account).allowed
        ):
            raise ValueError("Verified USD XM demo account is required for broker quote replay")
        spec = gateway.symbol_spec(settings.symbol)
        bars = only_closed_bars(
            gateway.bars(settings.symbol, Timeframe.M5, BARS + WARMUP + 1), Timeframe.M5, now=now,
        )
        frame = m5_ema_observations(bars).tail(BARS)
        frame = frame.loc[frame["closed_at"] <= now - HOLD]
        midpoint = pd.Timestamp(str(frame["closed_at"].iloc[int(len(frame) * 0.7)]))
        first_close = pd.Timestamp(str(frame["closed_at"].iloc[0]))
        last_close = pd.Timestamp(str(frame["closed_at"].iloc[-1]))

        @lru_cache(maxsize=3)
        def broker_day(start: datetime) -> pd.DataFrame | None:
            end = min(start + timedelta(days=1), now)
            try:
                frame = gateway.ticks(settings.symbol, start, end, allow_empty=True)
            except MT5UnavailableError:
                chunks = []
                cursor = start
                while cursor < end:
                    chunk_end = min(cursor + timedelta(hours=4), end)
                    try:
                        chunks.append(gateway.ticks(
                            settings.symbol, cursor, chunk_end, allow_empty=True,
                        ))
                    except MT5UnavailableError:
                        return None
                    cursor = chunk_end
                frame = pd.concat(chunks, ignore_index=True)
            if frame.empty:
                return frame
            return frame.loc[
                (frame["bid"] > 0) & (frame["ask"] >= frame["bid"]), ["time", "bid", "ask"]
            ].sort_values("time", kind="stable")

        busy_until = first_close
        signals = frame.loc[frame["direction"].notna()]
        for raw in signals.itertuples(index=False):
            row: Any = raw
            start: pd.Timestamp = row.closed_at
            deadline = start + HOLD
            if start < busy_until:
                skipped["open_position"] += 1
                continue
            if pd.isna(row.stop_distance) or row.stop_distance <= spec.stops_level * spec.point:
                skipped["invalid_protection_distance"] += 1
                continue
            day = start.to_pydatetime().replace(hour=0, minute=0, second=0, microsecond=0)
            last_day = deadline.to_pydatetime().date()
            frames = [broker_day(day)]
            if last_day != day.date():
                frames.append(broker_day(day + timedelta(days=1)))
            if any(f is None for f in frames):
                skipped["broker_tick_download_failed"] += 1
                continue
            quote_frames = [
                f.iloc[f["time"].searchsorted(start):f["time"].searchsorted(deadline, side="right")]
                for f in frames if f is not None and not f.empty
            ]
            if not quote_frames or all(f.empty for f in quote_frames):
                skipped["no_tick_history"] += 1
                continue
            ticks = pd.concat(quote_frames, ignore_index=True)
            first: Any = next(ticks.head(1).itertuples(index=False))
            if first.time > start + timedelta(seconds=settings.demo_max_signal_age_seconds):
                skipped["no_fresh_quote"] += 1
                continue
            if first.ask - first.bid > settings.max_spread_points * spec.point + 1e-8:
                skipped["spread_above_limit"] += 1
                continue
            buy = row.direction == "BUY"
            sign = 1 if buy else -1
            entry = (first.ask if buy else first.bid) + sign * SLIPPAGE
            stop_distance = float(row.stop_distance)
            stop = entry - sign * stop_distance
            target = entry + sign * stop_distance * settings.min_reward_risk
            marks = ticks["bid"] if buy else ticks["ask"]
            hits = ticks.loc[(sign * (marks - stop) <= 0) | (sign * (marks - target) >= 0)]
            exit_tick: Any = next(
                (hits.head(1) if not hits.empty else ticks.tail(1)).itertuples(index=False)
            )
            mark = exit_tick.bid if buy else exit_tick.ask
            if hits.empty:
                reason = "TIME"
                busy_until = deadline
            elif sign * (mark - stop) <= 0:
                reason = "SL"
                busy_until = exit_tick.time
            else:
                reason = "TP"
                mark = target
                busy_until = exit_tick.time
            move = sign * (mark - entry) - SLIPPAGE
            value = spec.tick_value_profit if move >= 0 else spec.tick_value_loss
            value = value or spec.tick_value
            trades.append({
                "signal": start.isoformat(), "exit": exit_tick.time.isoformat(),
                "side": row.direction, "reason": reason,
                "pnl_usd": round(move / spec.tick_size * LOT * value, 2),
                "pnl_r": move / stop_distance,
            })
    report = {
        "symbol": settings.symbol,
        "start_utc": first_close.isoformat(), "end_utc": last_close.isoformat(),
        "later_period_start_utc": midpoint.isoformat(),
        "closed_m5_bars": len(frame), "crossovers": len(signals), "skips": dict(skipped),
        "assumptions": {
            "size_lots": LOT, "spread": "Actual XM bid/ask", "slippage_each_side": SLIPPAGE,
            "commission_swap_usd_assumed": 0, "maximum_holding_hours": HOLD.total_seconds() / 3600,
            "stop": "Greater of 1.25 ATR and five-bar swing distance",
            "reward_risk": settings.min_reward_risk,
            "account_equity_limits_replayed": False,
        },
        "overall": metrics(trades),
        "later_30_percent": metrics([
            trade for trade in trades if datetime.fromisoformat(trade["signal"]) >= midpoint
        ]),
        "trade_history": trades,
    }
    save_report(report, f"xm_m5_ema_crossovers_{now:%Y%m%dT%H%M%SZ}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Replay a saved XM M5 OHLC snapshot")
    arguments = parser.parse_args()
    if arguments.snapshot:
        replay_snapshot(arguments.snapshot)
    else:
        main()
