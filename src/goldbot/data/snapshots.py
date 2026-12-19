from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from goldbot.domain import SymbolSpec, Timeframe


@dataclass(frozen=True)
class SnapshotManifest:
    snapshot_id: str
    created_at: str
    symbol: str
    server: str
    files: dict[str, dict[str, Any]]
    symbol_spec: dict[str, Any]


class SnapshotStore:
    """Immutable, hashed Parquet snapshots used by research and backtesting."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def create(
        self,
        symbol: str,
        server: str,
        bars: dict[Timeframe, pd.DataFrame],
        symbol_spec: SymbolSpec,
        now: datetime | None = None,
    ) -> Path:
        created = (now or datetime.now(UTC)).astimezone(UTC)
        safe_symbol = re.sub(r"[^A-Za-z0-9_.-]+", "_", symbol)
        snapshot_id = f"{created:%Y%m%dT%H%M%SZ}_{safe_symbol}"
        folder = self._root / snapshot_id
        if folder.exists():
            raise FileExistsError(f"snapshot already exists: {folder}")
        folder.mkdir(parents=True)

        files: dict[str, dict[str, Any]] = {}
        for timeframe, frame in sorted(bars.items(), key=lambda item: item[0].value):
            path = folder / f"{timeframe.value}.parquet"
            frame.to_parquet(path, index=False)
            files[timeframe.value] = {
                "path": path.name,
                "rows": len(frame),
                "first_time": pd.Timestamp(frame.iloc[0]["time"]).isoformat(),
                "last_time": pd.Timestamp(frame.iloc[-1]["time"]).isoformat(),
                "sha256": self._sha256(path),
            }

        manifest = SnapshotManifest(
            snapshot_id=snapshot_id,
            created_at=created.isoformat(),
            symbol=symbol,
            server=server,
            files=files,
            symbol_spec=asdict(symbol_spec),
        )
        manifest_path = folder / "manifest.json"
        manifest_path.write_text(
            json.dumps(asdict(manifest), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return manifest_path

    def latest_manifest(self) -> Path:
        manifests = sorted(self._root.glob("*/manifest.json"))
        if not manifests:
            raise FileNotFoundError(f"no snapshots found in {self._root}")
        return manifests[-1]

    @staticmethod
    def load(manifest_path: Path) -> tuple[SnapshotManifest, dict[Timeframe, pd.DataFrame]]:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = SnapshotManifest(**raw)
        bars: dict[Timeframe, pd.DataFrame] = {}
        for name, metadata in manifest.files.items():
            path = manifest_path.parent / str(metadata["path"])
            actual_hash = SnapshotStore._sha256(path)
            if actual_hash != metadata["sha256"]:
                raise ValueError(f"snapshot hash mismatch: {path}")
            bars[Timeframe(name)] = pd.read_parquet(path)
        return manifest, bars

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
