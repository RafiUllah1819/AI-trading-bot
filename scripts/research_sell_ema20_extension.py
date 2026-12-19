"""Causal development/holdout study for the shadow-only SELL extension filter.

The threshold is selected only from the declared development dates.  The
holdout dates are evaluated once after selection.  November 23 is reported as
an already-inspected diagnostic period and is never described as untouched.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import Timeframe
from goldbot.safety.demo_guard import DemoAccountGuard
from goldbot.scalper.micro_replay import MicroReplayConfig, run_micro_replay

DEVELOPMENT_DATES = tuple(date(2026, 11, day) for day in (10, 11, 12, 13, 16, 17))
HOLDOUT_DATES = tuple(date(2026, 11, day) for day in (18, 19, 20))
DIAGNOSTIC_DATES = (date(2026, 11, 23),)
THRESHOLDS = (0.50, 0.75, 1.00, 1.25)
MINIMUM_DEVELOPMENT_SELL_TRADES = 40


def _day_bounds(value: date) -> tuple[datetime, datetime]:
    start = datetime.combine(value, time.min, tzinfo=UTC)
    return start, start + timedelta(days=1)


def _metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(item["pnl"]) for item in trades], dtype=float)
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.cumsum(values) if len(values) else np.asarray([], dtype=float)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], equity)))
    drawdown = float(np.max(peaks[1:] - equity)) if len(values) else 0.0
    gross_loss = abs(float(losses.sum()))
    return {
        "trades": int(len(values)),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": None if not len(values) else round(float(len(wins) / len(values)), 4),
        "net_profit": round(float(values.sum()), 4),
        "expectancy": None if not len(values) else round(float(values.mean()), 4),
        "profit_factor": None if gross_loss == 0 else round(float(wins.sum()) / gross_loss, 4),
        "maximum_drawdown": round(drawdown, 4),
        "expectancy_95pct_moving_block_bootstrap": _bootstrap_ci(values),
    }


def _bootstrap_ci(values: np.ndarray, samples: int = 2_000) -> list[float] | None:
    if len(values) < 5:
        return None
    block = max(2, round(math.sqrt(len(values))))
    rng = np.random.default_rng(23112026)
    estimates: list[float] = []
    for _ in range(samples):
        rebuilt: list[float] = []
        while len(rebuilt) < len(values):
            start = int(rng.integers(0, max(1, len(values) - block + 1)))
            rebuilt.extend(values[start : start + block].tolist())
        estimates.append(float(np.mean(rebuilt[: len(values)])))
    low, high = np.quantile(estimates, (0.025, 0.975))
    return [round(float(low), 4), round(float(high), 4)]


def _sell_trades(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        trade
        for result in results
        for trade in result["trades"]
        if trade["direction"] == "SELL"
    ]


def _run_period(
    dates: tuple[date, ...],
    *,
    settings: Settings,
    ticks_by_date: dict[date, pd.DataFrame],
    m1: pd.DataFrame,
    spec: Any,
    threshold: float | None,
) -> list[dict[str, Any]]:
    config = MicroReplayConfig(
        name="original_sell" if threshold is None else f"sell_extension_{threshold:.2f}",
        target_usd=settings.micro_scalper_target_usd,
        stop_usd=settings.micro_scalper_emergency_stop_usd,
        maximum_spread_points=settings.max_spread_points,
        # Predeclared research assumption; identical for baseline and filter.
        slippage_points_per_fill=5.0,
        require_exact_m1_alignment=settings.micro_scalper_require_exact_m1_alignment,
        sell_ema20_max_extension_atr=threshold,
    )
    results: list[dict[str, Any]] = []
    for value in dates:
        ticks = ticks_by_date[value]
        result = run_micro_replay(
                ticks,
                m1,
                spec=spec,
                config=replace(config, name=f"{config.name}_{value.isoformat()}"),
                volume=settings.demo_max_lot,
                window_seconds=settings.micro_scalper_tick_window_seconds,
                minimum_ticks=settings.micro_scalper_min_ticks,
                pressure_threshold=settings.micro_scalper_pressure_threshold,
                minimum_move=settings.micro_scalper_min_move_usd,
                cooldown_seconds=settings.micro_scalper_cooldown_seconds,
                poll_seconds=0.5,
            )
        results.append(result)
        print(
            f"completed {config.name} {value.isoformat()} "
            f"({result['performance']['trades']} trades)",
            flush=True,
        )
    return results


def _removed_outcomes(
    baseline: list[dict[str, Any]], threshold: float
) -> dict[str, Any]:
    removed = [
        trade
        for trade in baseline
        if trade.get("sell_extension_atr") is not None
        and float(trade["sell_extension_atr"]) > threshold
    ]
    return {
        "signals": len(removed),
        "winning_signals": sum(float(item["pnl"]) > 0 for item in removed),
        "losing_signals": sum(float(item["pnl"]) < 0 for item in removed),
        "baseline_outcome_sum": round(sum(float(item["pnl"]) for item in removed), 4),
        "note": (
            "Counterfactual classification on baseline entries; filtered replay metrics remain "
            "authoritative because cooldown and position occupancy change later opportunities."
        ),
    }


def main() -> None:
    settings = Settings()
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        guard = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect(gateway.account())
        if not guard.allowed:
            raise RuntimeError("verified XM demo connection required")
        m1 = gateway.bars(settings.symbol, Timeframe.M1, 45_000)
        spec = gateway.symbol_spec(settings.symbol)
        all_dates = DEVELOPMENT_DATES + HOLDOUT_DATES + DIAGNOSTIC_DATES
        ticks_by_date = {
            value: gateway.ticks(settings.symbol, *_day_bounds(value)) for value in all_dates
        }

        dev_baseline_runs = _run_period(
            DEVELOPMENT_DATES,
            settings=settings,
            ticks_by_date=ticks_by_date,
            m1=m1,
            spec=spec,
            threshold=None,
        )
        dev_baseline = _sell_trades(dev_baseline_runs)
        development: dict[str, Any] = {}
        for threshold in THRESHOLDS:
            runs = _run_period(
                DEVELOPMENT_DATES,
                settings=settings,
                ticks_by_date=ticks_by_date,
                m1=m1,
                spec=spec,
                threshold=threshold,
            )
            trades = _sell_trades(runs)
            development[f"{threshold:.2f}"] = {
                "metrics": _metrics(trades),
                "daily_fold_expectancy": [
                    _metrics(_sell_trades([run]))["expectancy"] for run in runs
                ],
                "retained_fraction": round(len(trades) / max(1, len(dev_baseline)), 4),
                "removed": _removed_outcomes(dev_baseline, threshold),
            }
        checkpoint = Path("data/reports") / "sell_ema20_extension_development.json"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text(
            json.dumps(
                {
                    "development_baseline": _metrics(dev_baseline),
                    "development_candidates": development,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        eligible = [
            threshold
            for threshold in THRESHOLDS
            if development[f"{threshold:.2f}"]["metrics"]["trades"]
            >= MINIMUM_DEVELOPMENT_SELL_TRADES
        ]
        if not eligible:
            raise RuntimeError("no threshold produced the minimum development SELL sample")
        selected = max(
            eligible,
            key=lambda value: (
                development[f"{value:.2f}"]["metrics"]["expectancy"]
                if development[f"{value:.2f}"]["metrics"]["expectancy"] is not None
                else -math.inf,
                value,
            ),
        )

        holdout_baseline_runs = _run_period(
            HOLDOUT_DATES,
            settings=settings,
            ticks_by_date=ticks_by_date,
            m1=m1,
            spec=spec,
            threshold=None,
        )
        holdout_filtered_runs = _run_period(
            HOLDOUT_DATES,
            settings=settings,
            ticks_by_date=ticks_by_date,
            m1=m1,
            spec=spec,
            threshold=selected,
        )
        diagnostic_baseline_runs = _run_period(
            DIAGNOSTIC_DATES,
            settings=settings,
            ticks_by_date=ticks_by_date,
            m1=m1,
            spec=spec,
            threshold=None,
        )
        diagnostic_filtered_runs = _run_period(
            DIAGNOSTIC_DATES,
            settings=settings,
            ticks_by_date=ticks_by_date,
            m1=m1,
            spec=spec,
            threshold=selected,
        )

    holdout_baseline = _sell_trades(holdout_baseline_runs)
    holdout_filtered = _sell_trades(holdout_filtered_runs)
    diagnostic_baseline = _sell_trades(diagnostic_baseline_runs)
    diagnostic_filtered = _sell_trades(diagnostic_filtered_runs)
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "READ_ONLY_CAUSAL_TICK_REPLAY",
        "orders_available": False,
        "filter": (
            "SELL only: reject when (closed M1 EMA20 - executable bid) / closed M1 ATR14 "
            "exceeds threshold"
        ),
        "selection": {
            "threshold_candidates": THRESHOLDS,
            "minimum_development_sell_trades": MINIMUM_DEVELOPMENT_SELL_TRADES,
            "rule": (
                "highest aggregate development SELL expectancy among thresholds with at least "
                "40 SELL trades; ties prefer less restrictive threshold"
            ),
            "selected_threshold_atr": selected,
            "holdout_used_for_selection": False,
        },
        "periods": {
            "development": [item.isoformat() for item in DEVELOPMENT_DATES],
            "untouched_holdout": [item.isoformat() for item in HOLDOUT_DATES],
            "already_inspected_diagnostic": [item.isoformat() for item in DIAGNOSTIC_DATES],
        },
        "development_baseline": _metrics(dev_baseline),
        "development_candidates": development,
        "holdout": {
            "baseline": _metrics(holdout_baseline),
            "filtered": _metrics(holdout_filtered),
            "removed": _removed_outcomes(holdout_baseline, selected),
        },
        "november_23_diagnostic_not_holdout": {
            "baseline": _metrics(diagnostic_baseline),
            "filtered": _metrics(diagnostic_filtered),
            "removed": _removed_outcomes(diagnostic_baseline, selected),
        },
        "limitations": [
            (
                "Replay uses 0.5-second sampling as the latency approximation and fixed per-fill "
                "slippage; broker round-trip latency was not recorded historically."
            ),
            (
                "Replay outcomes are research counterfactuals and need fresh shadow-forward "
                "confirmation."
            ),
            (
                "The broker audit database does not contain complete raw ticks or the exact "
                "EMA/ATR snapshot for every historical fill; XM tick history is used for causal "
                "reconstruction."
            ),
        ],
    }
    output = Path("data/reports") / "sell_ema20_extension_20261124.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
