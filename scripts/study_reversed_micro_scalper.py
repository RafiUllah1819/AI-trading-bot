"""Compare normal and direction-reversed micro-scalper signals on today's ticks."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import Timeframe
from goldbot.safety.demo_guard import DemoAccountGuard
from goldbot.scalper.micro_replay import MicroReplayConfig, run_micro_replay


def main() -> None:
    settings = Settings()
    now = datetime.now(UTC)
    pkt = ZoneInfo("Asia/Karachi")
    start = now - timedelta(hours=6)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        guard = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect(gateway.account())
        if not guard.allowed:
            raise RuntimeError("verified demo connection required")
        ticks = gateway.ticks(settings.symbol, start, now)
        m1 = gateway.bars(settings.symbol, Timeframe.M1, 2_000)
        spec = gateway.symbol_spec(settings.symbol)

    normal = run_micro_replay(
        ticks,
        m1,
        spec=spec,
        config=MicroReplayConfig(
            name="normal_2tp_6sl",
            target_usd=settings.micro_scalper_target_usd,
            stop_usd=settings.micro_scalper_emergency_stop_usd,
            maximum_spread_points=settings.max_spread_points,
            require_exact_m1_alignment=(
                settings.micro_scalper_require_exact_m1_alignment
            ),
        ),
        volume=settings.demo_max_lot,
        window_seconds=settings.micro_scalper_tick_window_seconds,
        minimum_ticks=settings.micro_scalper_min_ticks,
        pressure_threshold=settings.micro_scalper_pressure_threshold,
        minimum_move=settings.micro_scalper_min_move_usd,
        cooldown_seconds=settings.micro_scalper_cooldown_seconds,
        poll_seconds=0.5,
    )
    reversed_result = run_micro_replay(
        ticks,
        m1,
        spec=spec,
        config=MicroReplayConfig(
            name="reversed_2tp_6sl",
            target_usd=settings.micro_scalper_target_usd,
            stop_usd=settings.micro_scalper_emergency_stop_usd,
            maximum_spread_points=settings.max_spread_points,
            reverse_direction=True,
            require_exact_m1_alignment=(
                settings.micro_scalper_require_exact_m1_alignment
            ),
        ),
        volume=settings.demo_max_lot,
        window_seconds=settings.micro_scalper_tick_window_seconds,
        minimum_ticks=settings.micro_scalper_min_ticks,
        pressure_threshold=settings.micro_scalper_pressure_threshold,
        minimum_move=settings.micro_scalper_min_move_usd,
        cooldown_seconds=settings.micro_scalper_cooldown_seconds,
        poll_seconds=0.5,
    )
    report = {
        "generated_at": now.isoformat(),
        "reporting_timezone": str(pkt),
        "period": {"start": start.isoformat(), "end": now.isoformat()},
        "mode": "READ_ONLY_TICK_REPLAY",
        "orders_available": False,
        "normal": normal,
        "reversed": reversed_result,
    }
    output = Path("data/reports") / (
        f"reversed_micro_scalper_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(output),
                "period": report["period"],
                "normal": normal["performance"],
                "reversed": reversed_result["performance"],
                "normal_candidates": normal["candidate_counts"],
                "reversed_candidates": reversed_result["candidate_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
