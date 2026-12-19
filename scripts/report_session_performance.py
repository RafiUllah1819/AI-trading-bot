"""Build a read-only PKT session comparison from broker and shadow ledgers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from goldbot.config import Settings
from goldbot.scalper.micro_audit import MicroScalperAuditLedger


def _latest_report(pattern: str) -> dict[str, Any] | None:
    paths = sorted(Path("data/reports").glob(pattern), key=lambda path: path.stat().st_mtime)
    if not paths:
        return None
    return json.loads(paths[-1].read_text(encoding="utf-8"))


def _observed_leaders(summary: dict[str, Any]) -> dict[str, Any]:
    leaders: dict[str, Any] = {}
    shadow = summary["shadow_session_performance"]
    broker = summary["broker_session_performance"]
    for session in ("MORNING", "AFTERNOON", "EVENING", "OUTSIDE"):
        options: list[dict[str, Any]] = []
        for direction, metrics in broker[session]["by_direction"].items():
            if metrics["trades"]:
                options.append(
                    {
                        "source": "BROKER_CONFIRMED",
                        "strategy": "tick_pressure_micro_scalper",
                        "direction": direction,
                        **metrics,
                    }
                )
        for strategy, result in shadow[session].items():
            for direction, metrics in result["by_direction"].items():
                if metrics["trades"]:
                    options.append(
                        {
                            "source": "SHADOW_SIMULATION",
                            "strategy": strategy,
                            "direction": direction,
                            **metrics,
                        }
                    )
        leaders[session] = (
            None
            if not options
            else max(
                options,
                key=lambda item: (
                    float(item["expectancy"] or float("-inf")),
                    int(item["trades"]),
                ),
            )
        )
    return leaders


def main() -> None:
    settings = Settings()
    summary = MicroScalperAuditLedger(settings.micro_scalper_audit_db).summary()
    leaders = _observed_leaders(summary)
    sell_filter = _latest_report("sell_ema20_extension_*.json")
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "reporting_timezone": "Asia/Karachi",
        "mode": "READ_ONLY_SESSION_RESEARCH",
        "orders_available": False,
        "execution_changed": False,
        "windows": {
            "MORNING": "07:00–11:00 PKT",
            "AFTERNOON": "13:00–17:00 PKT",
            "EVENING": "18:00–22:00 PKT",
            "OUTSIDE": "all other PKT times",
        },
        "broker_confirmed": summary["broker_session_performance"],
        "shadow": summary["shadow_session_performance"],
        "candidate_counts": summary["session_candidate_counts"],
        "best_observed_not_promoted": leaders,
        "sell_exhaustion_filter": (
            None
            if sell_filter is None
            else {
                "selected_threshold_atr": sell_filter["selection"][
                    "selected_threshold_atr"
                ],
                "development_baseline": sell_filter["development_baseline"],
                "development_filtered": sell_filter["development_candidates"]["1.00"][
                    "metrics"
                ],
                "holdout": sell_filter["holdout"],
                "conclusion": "NOT_PROMOTED",
            }
        ),
        "validation_status": "INCONCLUSIVE",
        "limitations": [
            "Current broker-confirmed observations span too few independent days for promotion.",
            "Shadow outcomes are forward observations, not a fresh untouched historical holdout.",
            (
                "PKT is fixed UTC+5; London and New York DST alter their overlap with these PKT "
                "windows."
            ),
            (
                "Candidate counts use the retained dashboard candidate history and are not "
                "tick-replay counts."
            ),
        ],
        "recommended_next_experiment": (
            "Continue collecting the existing sweep+MSS and M5 pullback shadows by PKT session; "
            "do not change the XM executor until a fresh chronological holdout has at least 30 "
            "trades for one strategy/direction/session cell and a positive uncertainty lower bound."
        ),
    }
    output = Path("data/reports") / "session_performance_20261124.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
