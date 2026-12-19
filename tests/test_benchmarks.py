import json
from pathlib import Path

import pytest

from goldbot.research.benchmarks import (
    freeze_phase1_benchmarks,
    verify_phase1_benchmarks,
)


def test_frozen_benchmarks_are_content_addressed_and_tamper_evident(
    tmp_path: Path,
) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "sample_baseline_20250101.json").write_text(
        '{"strategy":"baseline","trades":248}', encoding="utf-8"
    )
    (reports / "sample_advanced_strategy_20250101.json").write_text(
        '{"strategy":"challenger","trades":11}', encoding="utf-8"
    )
    manifest_path = freeze_phase1_benchmarks(reports, tmp_path / "benchmarks")
    verify_phase1_benchmarks(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert {item["name"] for item in manifest["artifacts"]} == {
        "baseline",
        "challenger",
    }

    artifact = manifest_path.parent / manifest["artifacts"][0]["artifact"]
    artifact.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_phase1_benchmarks(manifest_path)
