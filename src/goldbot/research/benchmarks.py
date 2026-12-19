from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FrozenBenchmark:
    name: str
    source: str
    artifact: str
    sha256: str


@dataclass(frozen=True)
class BenchmarkManifest:
    schema_version: int
    created_at: str
    artifacts: tuple[FrozenBenchmark, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _latest(report_dir: Path, pattern: str) -> Path:
    paths = sorted(report_dir.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not paths:
        raise FileNotFoundError(f"no benchmark source matches {pattern}")
    return paths[-1]


def freeze_phase1_benchmarks(report_dir: Path, target_dir: Path) -> Path:
    """Create a write-once, content-addressed baseline/challenger registry."""
    manifest_path = target_dir / "manifest.json"
    if manifest_path.exists():
        verify_phase1_benchmarks(manifest_path)
        return manifest_path

    sources = {
        "baseline": _latest(report_dir, "*_baseline_*.json"),
        "challenger": _latest(report_dir, "*_advanced_strategy_*.json"),
    }
    target_dir.mkdir(parents=True, exist_ok=True)
    frozen: list[FrozenBenchmark] = []
    for name, source in sources.items():
        digest = _sha256(source)
        artifact = target_dir / f"{name}_{digest[:16]}.json"
        if artifact.exists() and _sha256(artifact) != digest:
            raise ValueError(f"benchmark artifact hash conflict: {artifact}")
        if not artifact.exists():
            shutil.copyfile(source, artifact)
        frozen.append(
            FrozenBenchmark(
                name=name,
                source=str(source),
                artifact=artifact.name,
                sha256=digest,
            )
        )
    manifest = BenchmarkManifest(
        schema_version=1,
        created_at=datetime.now(UTC).isoformat(),
        artifacts=tuple(frozen),
    )
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    verify_phase1_benchmarks(manifest_path)
    return manifest_path


def verify_phase1_benchmarks(manifest_path: Path) -> None:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported benchmark manifest schema")
    for item in raw.get("artifacts", []):
        artifact = manifest_path.parent / str(item["artifact"])
        if not artifact.exists() or _sha256(artifact) != item["sha256"]:
            raise ValueError(f"frozen benchmark hash mismatch: {artifact}")
