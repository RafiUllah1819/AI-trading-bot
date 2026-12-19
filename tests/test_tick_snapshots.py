from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from goldbot.data.tick_snapshots import TickSnapshotStore, validate_ticks


def _ticks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_msc": [1_700_000_000_000, 1_700_000_000_100],
            "time": pd.to_datetime([1_700_000_000_000, 1_700_000_000_100], unit="ms", utc=True),
            "bid": [2_000.0, 2_000.1],
            "ask": [2_000.2, 2_000.3],
            "last": [0.0, 0.0],
            "volume": [0.0, 0.0],
        }
    )


def test_tick_snapshot_is_hashed_and_reproducible(tmp_path: Path) -> None:
    path = TickSnapshotStore(tmp_path).create("XAUUSD", "Broker-Demo", _ticks())
    manifest, loaded = TickSnapshotStore(tmp_path).load(path)
    assert manifest.rows == 2
    assert loaded.equals(validate_ticks(_ticks()))


def test_tick_validation_rejects_duplicates_and_crossed_quotes() -> None:
    duplicate = _ticks()
    duplicate.loc[1, "time_msc"] = duplicate.loc[0, "time_msc"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_ticks(duplicate)
    crossed = _ticks()
    crossed.loc[0, "ask"] = crossed.loc[0, "bid"] - 0.1
    with pytest.raises(ValueError, match="ask"):
        validate_ticks(crossed)
