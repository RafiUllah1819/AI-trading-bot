#!/usr/bin/env python3
"""Evaluate the fixed 9/21 EMA rules on chronological XAUUSD M5 and M15 data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from goldbot.config import Settings
from goldbot.data.snapshots import SnapshotManifest, SnapshotStore
from goldbot.domain import Timeframe
from goldbot.phase2.backtest import StrategyExecutionBacktester
from goldbot.phase5.router import ExperimentalM5Router
from goldbot.phase5.strategies import EMACrossoverStrategy
from goldbot.research.timeframe_study import build_primary_table


def _development_windows(size: int) -> list[tuple[int, int]]:
    # The first 40% precedes evaluation. Advance through four disjoint 15% windows.
    boundaries = [size * percentage // 100 for percentage in (40, 55, 70, 85, 100)]
    return list(zip(boundaries[:-1], boundaries[1:], strict=True))


def _evaluate(
    label: str,
    table: pd.DataFrame,
    *,
    settings: Settings,
    manifest: SnapshotManifest,
) -> None:
    strategy = EMACrossoverStrategy(reward_risk=settings.min_reward_risk)
    # Reserve tail bars for exits. A signal needs one entry bar plus its full hold.
    decision_limit = len(table) - (1 + strategy.holding_bars)
    if decision_limit <= 0:
        print(f"{label}: insufficient bars ({len(table)})")
        return

    engine = StrategyExecutionBacktester(
        ExperimentalM5Router(
            (strategy,),
            max_spread_points=settings.max_spread_points,
            minimum_reward_risk=settings.min_reward_risk,
        ),
        point=float(manifest.symbol_spec["point"]),
        tick_size=float(manifest.symbol_spec["tick_size"]),
        stops_level_points=int(manifest.symbol_spec["stops_level"]),
        slippage_points=settings.phase1_slippage_points,
        maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
    )
    report = engine.run(table, decision_limit=decision_limit)
    pf = "—" if report.profit_factor is None else f"{report.profit_factor:.3f}"
    print(
        f"{label} | {table['decision_time'].iloc[0]} to {table['decision_time'].iloc[-1]} | "
        f"{report.trades} trades, win rate {report.win_rate:.2%}, PF {pf}, "
        f"expectancy {report.expectancy_r:+.3f}R, total {report.total_r:+.3f}R, "
        f"max drawdown {report.maximum_drawdown_r:.3f}R, "
        f"{report.rejected_decisions} rejected decisions"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--development-manifest", type=Path, help="Defaults to the latest snapshot.",
    )
    parser.add_argument("--holdout-manifest", type=Path, help="Snapshot containing untouched bars.")
    parser.add_argument(
        "--holdout-start",
        type=pd.Timestamp,
        help="First untouched UTC timestamp, after the development data.",
    )
    args = parser.parse_args()
    holdout_start: pd.Timestamp | None = args.holdout_start
    if (args.holdout_manifest is None) != (holdout_start is None):
        parser.error("--holdout-manifest and --holdout-start must be supplied together")
    if holdout_start is not None and (pd.isna(holdout_start) or holdout_start.tzinfo is None):
        parser.error("--holdout-start must be a valid timestamp with a timezone")

    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    development, development_bars = store.load(args.development_manifest or store.latest_manifest())
    development_as_of = pd.Timestamp(development.created_at)
    holdout = None
    holdout_bars = None
    if args.holdout_manifest is not None:
        holdout, holdout_bars = store.load(args.holdout_manifest)
        if holdout.symbol != development.symbol:
            parser.error("development and holdout snapshots must contain the same symbol")

    print("Fixed EMA 9/21 rules | ADX >= 18 | ATR percentile <= 0.97 | ATR stop 1.25")
    print("Development walk-forward uses fixed rules and performs no fitting or parameter search.")
    for timeframe in (Timeframe.M5, Timeframe.M15):
        table = build_primary_table(development_bars, timeframe, as_of=development_as_of)
        for fold, (start, end) in enumerate(_development_windows(len(table)), start=1):
            _evaluate(
                f"{timeframe.value} development fold {fold}",
                table.iloc[start:end],
                settings=settings,
                manifest=development,
            )
        if holdout is None or holdout_bars is None or holdout_start is None:
            continue
        if holdout_start <= pd.Timestamp(table["decision_time"].iloc[-1]):
            parser.error("--holdout-start must follow the last development decision")
        holdout_table = build_primary_table(
            holdout_bars, timeframe, as_of=pd.Timestamp(holdout.created_at),
        )
        # Earlier data may warm indicators. Every scored candle opens in the holdout.
        untouched = holdout_table.loc[holdout_table["time"] >= holdout_start]
        _evaluate(f"{timeframe.value} holdout", untouched, settings=settings, manifest=holdout)

    if holdout is None:
        print("Untouched holdout: pending. Supply an unseen snapshot and its holdout start.")


if __name__ == "__main__":
    main()
