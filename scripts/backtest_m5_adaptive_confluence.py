"""Read-only six-month replay for the proposed M5 Adaptive Confluence strategy.

This is a research script only.  It is deliberately not imported by runtime,
shadow, portfolio, dashboard, or XM execution code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import Timeframe
from goldbot.features.indicators import add_features, ema
from goldbot.safety.demo_guard import DemoAccountGuard

LOOKBACK_DAYS = 183
REQUEST_BARS = 60_000
WARMUP_DAYS = 14
LOT = 0.01
ENTRY_SLIPPAGE = 0.05
EXIT_SLIPPAGE = 0.05
HOLD_BARS = 24
EVENT_SPACING_BARS = 24
TARGETS = (1.0, 1.25, 1.5)


@dataclass(frozen=True)
class Contract:
    point: float
    tick_size: float
    tick_value_profit: float
    tick_value_loss: float
    stops_level: int
    max_spread_points: float


def _prepare(bars: pd.DataFrame) -> pd.DataFrame:
    frame = add_features(
        bars.sort_values("time").drop_duplicates("time").reset_index(drop=True),
    )
    frame["ema_15"] = ema(frame["close"], 15)
    frame["closed_at"] = frame["time"] + pd.Timedelta(minutes=5)
    travel = frame["close"].diff().abs().rolling(10, min_periods=10).sum()
    frame["efficiency_10"] = (
        (frame["close"] - frame["close"].shift(10)).abs()
        / travel.replace(0, np.nan)
    )
    frame["ema_9_slope_3"] = frame["ema_9"].diff(3)
    frame["ema_15_slope_3"] = frame["ema_15"].diff(3)
    frame["body"] = (frame["close"] - frame["open"]).abs()
    frame["prior_high_20"] = frame["high"].shift(1).rolling(20, min_periods=20).max()
    frame["prior_low_20"] = frame["low"].shift(1).rolling(20, min_periods=20).min()
    frame["break_up"] = (
        (frame["close"] > frame["prior_high_20"] + 0.05 * frame["atr_14"])
        & (frame["close"] > frame["open"])
        & (frame["body"] >= 0.20 * frame["atr_14"])
    )
    frame["break_down"] = (
        (frame["close"] < frame["prior_low_20"] - 0.05 * frame["atr_14"])
        & (frame["close"] < frame["open"])
        & (frame["body"] >= 0.20 * frame["atr_14"])
    )
    return frame


def _last_break_level(frame: pd.DataFrame, index: int, direction: str) -> float | None:
    start = max(0, index - 6)
    if direction == "BUY":
        candidates = frame.iloc[start:index].loc[lambda x: x["break_up"]]
        column = "prior_high_20"
    else:
        candidates = frame.iloc[start:index].loc[lambda x: x["break_down"]]
        column = "prior_low_20"
    if candidates.empty:
        return None
    value = float(candidates.iloc[-1][column])
    return value if np.isfinite(value) else None


def _candidate(frame: pd.DataFrame, index: int) -> dict[str, Any] | None:
    row = frame.iloc[index]
    values = row[[
        "open", "high", "low", "close", "atr_14", "adx_14", "efficiency_10",
        "ema_9", "ema_15", "ema_21", "ema_9_slope_3", "ema_15_slope_3",
        "session_vwap",
    ]]
    if not np.isfinite(values.astype(float)).all():
        return None
    atr_value = float(row["atr_14"])
    if atr_value <= 0:
        return None
    # Predeclared regime filter: it excludes EMA tangles and low-efficiency ranges.
    if float(row["adx_14"]) < 18 or float(row["efficiency_10"]) < 0.25:
        return None
    if float(row["body"]) < 0.15 * atr_value:
        return None

    for direction, sign in (("BUY", 1), ("SELL", -1)):
        directional_candle = sign * (float(row["close"]) - float(row["open"])) > 0
        if not directional_candle:
            continue
        ema_spread = sign * (float(row["ema_9"]) - float(row["ema_15"]))
        if ema_spread < 0.05 * atr_value:
            continue
        trend_915 = all((
            sign * (float(row["ema_9"]) - float(row["ema_15"])) > 0,
            sign * float(row["ema_9_slope_3"]) > 0,
            sign * float(row["ema_15_slope_3"]) > 0,
            sign * (float(row["plus_di_14"]) - float(row["minus_di_14"])) > 0,
        ))
        vwap_921 = all((
            sign * (float(row["ema_9"]) - float(row["ema_21"])) > 0,
            sign * (float(row["close"]) - float(row["session_vwap"])) > 0,
        ))
        level = _last_break_level(frame, index, direction)
        if direction == "BUY":
            breakout_retest = bool(
                level is not None
                and float(row["low"]) <= level + 0.15 * atr_value
                and float(row["close"]) > level
            )
            pullback_reclaim = bool(
                float(row["low"]) <= max(float(row["ema_9"]), float(row["ema_15"]))
                and float(row["close"]) > float(row["ema_9"])
            )
        else:
            breakout_retest = bool(
                level is not None
                and float(row["high"]) >= level - 0.15 * atr_value
                and float(row["close"]) < level
            )
            pullback_reclaim = bool(
                float(row["high"]) >= min(float(row["ema_9"]), float(row["ema_15"]))
                and float(row["close"]) < float(row["ema_9"])
            )
        evidence = int(trend_915) + int(vwap_921) + int(breakout_retest)
        if evidence < 2 or not (pullback_reclaim or breakout_retest):
            continue
        swing = (
            float(frame.iloc[index - 4:index + 1]["low"].min())
            if direction == "BUY"
            else float(frame.iloc[index - 4:index + 1]["high"].max())
        )
        return {
            "index": index,
            "signal_at": row["closed_at"],
            "direction": direction,
            "swing": swing,
            "atr": atr_value,
            "evidence": evidence,
            "trigger": "BREAKOUT_RETEST" if breakout_retest else "PULLBACK_RECLAIM",
        }
    return None


def _events(frame: pd.DataFrame, start: datetime, end: datetime) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    next_allowed = 0
    for index in range(250, len(frame) - HOLD_BARS - 1):
        closed_at = frame.iloc[index]["closed_at"]
        if closed_at < start or closed_at >= end or index < next_allowed:
            continue
        candidate = _candidate(frame, index)
        if candidate is not None:
            events.append(candidate)
            # Fixed spacing is outcome-independent, giving every target the same entries.
            next_allowed = index + EVENT_SPACING_BARS
    return events


def _replay(
    frame: pd.DataFrame,
    events: list[dict[str, Any]],
    reward_risk: float,
    contract: Contract,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    trades: list[dict[str, Any]] = []
    rejected = {"spread": 0, "stop_geometry": 0, "missing_next_bar": 0}
    for event in events:
        index = int(event["index"]) + 1
        if index >= len(frame) or frame.iloc[index]["time"] != event["signal_at"]:
            rejected["missing_next_bar"] += 1
            continue
        first = frame.iloc[index]
        if float(first["spread"]) > contract.max_spread_points:
            rejected["spread"] += 1
            continue
        buy = event["direction"] == "BUY"
        sign = 1 if buy else -1
        entry_spread = float(first["spread"]) * contract.point
        entry = float(first["open"]) + (entry_spread if buy else 0.0) + sign * ENTRY_SLIPPAGE
        raw_stop = float(event["swing"]) - sign * 0.10 * float(event["atr"])
        risk = sign * (entry - raw_stop)
        minimum = max(contract.stops_level * contract.point, 0.35 * float(event["atr"]))
        maximum = 2.50 * float(event["atr"])
        if not np.isfinite(risk) or risk < minimum or risk > maximum:
            rejected["stop_geometry"] += 1
            continue
        stop = entry - sign * risk
        target = entry + sign * risk * reward_risk
        exit_price = entry
        exit_index = index
        reason = "TIME"
        for j in range(index, min(index + HOLD_BARS, len(frame))):
            bar = frame.iloc[j]
            spread = float(bar["spread"]) * contract.point
            executable_low = float(bar["low"]) if buy else float(bar["low"]) + spread
            executable_high = float(bar["high"]) if buy else float(bar["high"]) + spread
            if executable_low <= stop if buy else executable_high >= stop:
                exit_price = stop - sign * EXIT_SLIPPAGE
                reason = "SL"
                exit_index = j
                break
            if executable_high >= target if buy else executable_low <= target:
                exit_price = target - sign * EXIT_SLIPPAGE
                reason = "TP"
                exit_index = j
                break
            exit_price = float(bar["close"]) - sign * EXIT_SLIPPAGE + (spread if not buy else 0.0)
            exit_index = j
        move = sign * (exit_price - entry)
        tick_value = contract.tick_value_profit if move >= 0 else contract.tick_value_loss
        pnl = move / contract.tick_size * tick_value * LOT
        trades.append({
            "signal_at": event["signal_at"].isoformat(),
            "side": event["direction"],
            "trigger": event["trigger"],
            "evidence": event["evidence"],
            "entry": round(entry, 3),
            "stop": round(stop, 3),
            "target": round(target, 3),
            "exit_at": (frame.iloc[exit_index]["time"] + pd.Timedelta(minutes=5)).isoformat(),
            "exit_reason": reason,
            "pnl_usd": round(pnl, 2),
        })
    return trades, rejected


def _metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    pnl = np.asarray([float(trade["pnl_usd"]) for trade in trades], dtype=float)
    if not len(pnl):
        return {"trades": 0}
    gains = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    equity = pnl.cumsum()
    drawdown = np.maximum.accumulate(np.r_[0.0, equity]) - np.r_[0.0, equity]
    rng = np.random.default_rng(91521)
    boot = rng.choice(pnl, size=(10_000, len(pnl)), replace=True).mean(axis=1)
    return {
        "trades": int(len(pnl)),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
        "net_pnl_usd": round(float(pnl.sum()), 2),
        "profit_factor": round(gains / losses, 3) if losses else None,
        "expectancy_usd": round(float(pnl.mean()), 3),
        "expectancy_95pct_bootstrap": [
            round(float(np.quantile(boot, 0.025)), 3),
            round(float(np.quantile(boot, 0.975)), 3),
        ],
        "average_win_usd": round(float(pnl[pnl > 0].mean()), 2) if (pnl > 0).any() else None,
        "average_loss_usd": round(float(pnl[pnl < 0].mean()), 2) if (pnl < 0).any() else None,
        "max_drawdown_usd": round(float(drawdown.max()), 2),
    }


def _summaries(
    trades: list[dict[str, Any]],
    split_times: tuple[datetime, datetime],
) -> dict[str, Any]:
    first, second = split_times
    groups = {
        "development": [t for t in trades if datetime.fromisoformat(t["signal_at"]) < first],
        "validation": [
            t for t in trades
            if first <= datetime.fromisoformat(t["signal_at"]) < second
        ],
        "untouched_holdout": [
            t for t in trades if datetime.fromisoformat(t["signal_at"]) >= second
        ],
        "overall": trades,
        "buy": [t for t in trades if t["side"] == "BUY"],
        "sell": [t for t in trades if t["side"] == "SELL"],
    }
    return {name: _metrics(items) for name, items in groups.items()}


def main() -> None:
    settings = Settings()
    end = datetime.now(UTC)
    start = end - timedelta(days=LOOKBACK_DAYS)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
        if account is None or not guard.inspect_for_execution(account).allowed:
            raise ValueError("Verified XM demo account is required for this read-only replay")
        spec = gateway.symbol_spec(settings.symbol)
        bars = only_closed_bars(
            gateway.bars(settings.symbol, Timeframe.M5, REQUEST_BARS),
            Timeframe.M5,
            now=end,
        )
    bars = bars.loc[bars["time"] >= start - timedelta(days=WARMUP_DAYS)].reset_index(drop=True)
    frame = _prepare(bars)
    events = _events(frame, start, end)
    split_one = start + (end - start) * 0.60
    split_two = start + (end - start) * 0.80
    contract = Contract(
        point=spec.point,
        tick_size=spec.tick_size,
        tick_value_profit=spec.tick_value_profit or spec.tick_value,
        tick_value_loss=spec.tick_value_loss or spec.tick_value,
        stops_level=spec.stops_level,
        max_spread_points=settings.max_spread_points,
    )
    variants: dict[str, Any] = {}
    trade_sets: dict[float, list[dict[str, Any]]] = {}
    for target in TARGETS:
        trades, rejected = _replay(frame, events, target, contract)
        trade_sets[target] = trades
        variants[f"{target:g}R"] = {
            "rejected": rejected,
            "metrics": _summaries(trades, (split_one, split_two)),
            "trades": trades,
        }
    # Target choice is made with development + validation only; holdout is reported once.
    pre_holdout = {
        target: _metrics([
            trade for trade in trades
            if datetime.fromisoformat(trade["signal_at"]) < split_two
        ])
        for target, trades in trade_sets.items()
    }
    eligible = [
        target
        for target, result in pre_holdout.items()
        if result.get("trades", 0) >= 20
        and result.get("expectancy_usd", 0.0) > 0
        and result.get("profit_factor", 0.0) > 1
        and result.get("expectancy_95pct_bootstrap", [0.0])[0] > 0
    ]
    chosen = max(
        eligible,
        key=lambda target: (
            pre_holdout[target].get("expectancy_usd", float("-inf")),
            -pre_holdout[target].get("max_drawdown_usd", float("inf")),
        ),
    ) if eligible else None
    report = {
        "strategy": "M5 Adaptive Confluence V1 - research only",
        "generated_at": end.isoformat(),
        "period": [start.isoformat(), end.isoformat()],
        "server": account.server,
        "separation": {
            "runtime_connected": False,
            "shadow_connected": False,
            "portfolio_connected": False,
            "xm_execution_connected": False,
            "existing_strategies_changed": False,
        },
        "rules": {
            "decision_data": "fully closed XM M5 candles only",
            "entry": "next M5 open with recorded spread and $0.05 adverse slippage",
            "regime": "ADX14 >= 18, 10-bar path efficiency >= 0.25, EMA9/15 separation >= 0.05 ATR",
            "evidence": "at least two of EMA9/15 trend, EMA9/21+VWAP, breakout/retest",
            "trigger": "directional pullback reclaim or causal breakout retest",
            "stop": "five-bar structure plus 0.10 ATR; accepted only between 0.35 and 2.50 ATR",
            "targets_tested": list(TARGETS),
            "maximum_hold": "24 M5 bars (2 hours)",
            "same_bar_ambiguity": "stop first",
            "identical_entries": f"outcome-independent {EVENT_SPACING_BARS}-bar event spacing",
            "lot": LOT,
            "commission_swap": (
                "zero; intraday XM GOLD bar replay uses spread plus explicit slippage"
            ),
        },
        "splits": {
            "development_end": split_one.isoformat(),
            "validation_end": split_two.isoformat(),
            "holdout_end": end.isoformat(),
        },
        "raw_common_events": len(events),
        "pre_holdout_target_comparison": pre_holdout,
        "selected_without_holdout": None if chosen is None else f"{chosen:g}R",
        "variants": variants,
    }
    output = Path("data/reports") / f"m5_adaptive_confluence_6m_{end:%Y%m%dT%H%M%SZ}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    compact = {
        "report": str(output.resolve()),
        "period": report["period"],
        "raw_common_events": len(events),
        "selected_without_holdout": report["selected_without_holdout"],
        "variants": {
            key: value["metrics"] for key, value in variants.items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
