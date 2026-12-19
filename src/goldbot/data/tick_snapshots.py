from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class TickSnapshotManifest:
    snapshot_id: str
    created_at: str
    symbol: str
    broker_server: str
    rows: int
    start_time: str
    end_time: str
    file: str
    sha256: str


def validate_ticks(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"time", "time_msc", "bid", "ask"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"tick data is missing columns: {sorted(missing)}")
    result = frame.copy()
    result["time"] = pd.to_datetime(result["time"], utc=True)
    if result["time"].isna().any():
        raise ValueError("tick timestamps contain invalid values")
    if result["time_msc"].duplicated().any():
        raise ValueError("tick data contains duplicate millisecond timestamps")
    if not result["time"].is_monotonic_increasing:
        raise ValueError("tick timestamps must be chronological")
    if (result["ask"].astype(float) < result["bid"].astype(float)).any():
        raise ValueError("tick ask cannot be below bid")
    return result.reset_index(drop=True)


class TickSnapshotStore:
    """Immutable tick snapshots kept separate from frozen bar benchmarks."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def create(
        self,
        symbol: str,
        broker_server: str,
        ticks: pd.DataFrame,
    ) -> Path:
        clean = validate_ticks(ticks)
        created = datetime.now(UTC)
        snapshot_id = f"{created:%Y%m%dT%H%M%SZ}_{symbol.replace('/', '_')}_TICKS"
        folder = self._root / snapshot_id
        if folder.exists():
            raise FileExistsError(f"tick snapshot already exists: {folder}")
        folder.mkdir(parents=True)
        data_path = folder / "ticks.parquet"
        clean.to_parquet(data_path, index=False)
        manifest = TickSnapshotManifest(
            snapshot_id=snapshot_id,
            created_at=created.isoformat(),
            symbol=symbol,
            broker_server=broker_server,
            rows=len(clean),
            start_time=pd.Timestamp(clean.iloc[0]["time"]).isoformat(),
            end_time=pd.Timestamp(clean.iloc[-1]["time"]).isoformat(),
            file=data_path.name,
            sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        )
        manifest_path = folder / "manifest.json"
        manifest_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
        return manifest_path

    def load(self, manifest_path: Path) -> tuple[TickSnapshotManifest, pd.DataFrame]:
        raw: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = TickSnapshotManifest(**raw)
        data_path = manifest_path.parent / manifest.file
        if hashlib.sha256(data_path.read_bytes()).hexdigest() != manifest.sha256:
            raise ValueError(f"tick snapshot hash mismatch: {data_path}")
        frame = validate_ticks(pd.read_parquet(data_path))
        if len(frame) != manifest.rows:
            raise ValueError("tick snapshot row count does not match manifest")
        return manifest, frame
