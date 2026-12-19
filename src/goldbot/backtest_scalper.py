#!/usr/bin/env python3
"""Run the baseline rule backtest on XAUUSD M5 data."""

import pandas as pd

from goldbot.backtest.engine import RuleBacktester
from goldbot.config import Settings
from goldbot.data.snapshots import SnapshotStore
from goldbot.research.timeframe_study import build_primary_table


def main() -> None:
    # Load the latest snapshot
    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)

    # Build primary table for M5 timeframe
    table = build_primary_table(bars, "M5", as_of=pd.Timestamp("2026-01-01T00:00:00Z"))

    print(f"Loaded {len(table)} rows for backtesting")
    point = float(manifest.symbol_spec["point"])
    report = RuleBacktester(
        point=point,
        reward_risk=settings.min_reward_risk,
        max_spread_points=settings.max_spread_points,
    ).run(table)

    print(f"Backtest completed. Trades: {report.trades}")
    print(f"Wins: {report.wins}, Losses: {report.losses}")
    print(f"Win rate: {report.win_rate:.2%}")
    print(f"Profit factor: {report.profit_factor}")
    print(f"Maximum drawdown: {report.maximum_drawdown_r}")
    print(f"Total return: {report.total_r}")


if __name__ == "__main__":
    main()
