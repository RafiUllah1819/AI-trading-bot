from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd
import typer
from rich.console import Console
from rich.json import JSON

from goldbot.analysis.multi_timeframe import MultiTimeframeAnalyzer
from goldbot.backtest.advanced_strategy import compare_advanced_strategy
from goldbot.backtest.engine import RuleBacktester
from goldbot.backtest.entry_quality import EntryQualityStudy
from goldbot.backtest.fixed_target import FixedDollarTargetStudy
from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.snapshots import SnapshotStore
from goldbot.data.tick_snapshots import TickSnapshotStore
from goldbot.data.validation import only_closed_bars
from goldbot.domain import Timeframe
from goldbot.experimental.ict_evaluation import IctEvaluationConfig, run_ict_smc_evaluation
from goldbot.labels.triple_barrier import (
    execution_aligned_triple_barrier_labels,
    triple_barrier_labels,
)
from goldbot.ml.candidate_quality import CandidateQualityTrainer
from goldbot.ml.training import HybridTrainer, make_model_features
from goldbot.observability import AuditLog
from goldbot.paper.shadow import ShadowCollector, ShadowStore
from goldbot.phase2.dataset import build_phase2_research_table
from goldbot.phase2.evaluation import run_phase2_evaluation
from goldbot.phase2.router import StrategyRouter
from goldbot.phase2.shadow import Phase2ShadowCollector
from goldbot.phase2.strategies import default_strategies
from goldbot.phase3.auto_paper import run_auto_paper_cycle
from goldbot.phase3.candidate_quality import CandidateQualityExperiment
from goldbot.phase3.dataset import (
    build_candidate_panel,
    build_rejected_candidate_diagnostics,
)
from goldbot.phase3.diagnostics import diagnose_trades
from goldbot.phase5.evaluation import audit_shadow_journal, run_intraday_opportunity_study
from goldbot.research.benchmarks import (
    freeze_phase1_benchmarks,
    verify_phase1_benchmarks,
)
from goldbot.research.dataset import build_multitimeframe_table
from goldbot.research.evaluation import (
    run_corrected_strategy_evaluation,
    run_phase1_evaluation,
)
from goldbot.research.timeframe_study import (
    TimeframeStudyConfig,
    build_primary_table,
    run_h1_confirmation_study,
    run_timeframe_study,
)
from goldbot.risk.profit import price_distance_for_profit
from goldbot.safety.demo_guard import DemoAccountGuard

app = typer.Typer(no_args_is_help=True, help="Read-only XAUUSD advisory CLI")
console = Console()


def _default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError


def _show(value: Any) -> None:
    serialized = json.dumps(value, default=_default, indent=2)
    console.print(JSON(serialized))


@app.command()
def status() -> None:
    """Inspect the connected MT5 account. This command cannot place an order."""
    settings = Settings()
    guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        inspection = guard.inspect(account)
        execution_inspection = guard.inspect_for_execution(account)
        payload = {
            "account": asdict(account) if account else None,
            "demo_account_verified": inspection.allowed,
            "future_execution_guard_ready": execution_inspection.allowed,
            "reasons": execution_inspection.reasons,
            "orders_available": False,
        }
        AuditLog(settings.audit_log).append("account_status", payload)
        _show(payload)


@app.command()
def analyze() -> None:
    """Analyze closed H4/H1/M15 bars without sending any order."""
    settings = Settings()
    guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        account_check = guard.inspect(account)
        if not account_check.allowed:
            raise typer.BadParameter(
                "analysis requires a verified MT5 demo account: " + "; ".join(account_check.reasons)
            )
        counts = {
            Timeframe.H4: settings.h4_bars,
            Timeframe.H1: settings.h1_bars,
            Timeframe.M15: settings.m15_bars,
        }
        bars = {
            timeframe: only_closed_bars(
                gateway.bars(settings.symbol, timeframe, count),
                timeframe,
            )
            for timeframe, count in counts.items()
        }
        symbol_spec = gateway.symbol_spec(settings.symbol)
        minimum_target_distance = price_distance_for_profit(
            target_profit=settings.fixed_target_usd,
            volume_lots=settings.fixed_target_volume_lots,
            tick_size=symbol_spec.tick_size,
            tick_value=symbol_spec.tick_value,
        )
        result = MultiTimeframeAnalyzer(
            settings.min_reward_risk,
            settings.max_spread_points,
            minimum_target_distance,
        ).analyze(settings.symbol, bars)
        AuditLog(settings.audit_log).append("technical_analysis", result)
        _show(result.to_dict())


@app.command()
def snapshot() -> None:
    """Create an immutable, hashed historical dataset from the demo terminal."""
    settings = Settings()
    guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        account_check = guard.inspect_for_execution(account)
        if not account_check.allowed or account is None:
            raise typer.BadParameter(
                "snapshot requires the allowlisted demo account: "
                + "; ".join(account_check.reasons)
            )
        counts = {
            Timeframe.H4: settings.snapshot_h4_bars,
            Timeframe.H1: settings.snapshot_h1_bars,
            Timeframe.M15: settings.snapshot_m15_bars,
        }
        if (
            settings.phase1_m5_enabled
            or settings.scalper_research_enabled
            or settings.scalper_m1_confirmation_enabled
            or settings.scalper_ema_vwap_m1_research_enabled
        ):
            counts[Timeframe.M5] = settings.snapshot_m5_bars
        if (
            settings.scalper_research_enabled
            or settings.scalper_m1_confirmation_enabled
            or settings.scalper_ema_vwap_m1_research_enabled
        ):
            counts[Timeframe.M1] = settings.snapshot_m1_bars
        bars = {
            timeframe: only_closed_bars(
                gateway.bars(settings.symbol, timeframe, count),
                timeframe,
            )
            for timeframe, count in counts.items()
        }
        manifest_path = SnapshotStore(settings.snapshot_dir).create(
            settings.symbol,
            account.server,
            bars,
            gateway.symbol_spec(settings.symbol),
        )
        payload = {
            "manifest": str(manifest_path),
            "rows": {key.value: len(value) for key, value in bars.items()},
        }
        AuditLog(settings.audit_log).append("historical_snapshot", payload)
        _show(payload)


@app.command("snapshot-ticks")
def snapshot_ticks() -> None:
    """Create an immutable native-tick snapshot from the verified demo terminal."""
    settings = Settings()
    if not settings.phase4_enabled or not settings.phase4_tick_collection_enabled:
        raise typer.BadParameter(
            "Tick collection is disabled; explicitly enable GOLDBOT_PHASE4_ENABLED "
            "and GOLDBOT_PHASE4_TICK_COLLECTION_ENABLED"
        )
    guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        account_check = guard.inspect_for_execution(account)
        if not account_check.allowed or account is None:
            raise typer.BadParameter(
                "tick snapshot requires the allowlisted demo account: "
                + "; ".join(account_check.reasons)
            )
        end = datetime.now(UTC) - timedelta(seconds=1)
        start = end - timedelta(minutes=settings.phase4_tick_lookback_minutes)
        ticks = gateway.ticks(settings.symbol, start, end)
        manifest = TickSnapshotStore(settings.phase4_tick_snapshot_dir).create(
            settings.symbol,
            account.server,
            ticks,
        )
    payload = {
        "manifest": str(manifest),
        "rows": len(ticks),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "orders_available": False,
    }
    AuditLog(settings.audit_log).append("native_tick_snapshot", payload)
    _show(payload)


@app.command("backtest")
def run_backtest() -> None:
    """Run the conservative rule baseline against the latest hashed snapshot."""
    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    table = build_multitimeframe_table(bars)
    point = float(manifest.symbol_spec["point"])
    report = RuleBacktester(
        point=point,
        reward_risk=settings.min_reward_risk,
        max_spread_points=settings.max_spread_points,
    ).run(table)
    payload = report.to_dict()
    payload["manifest"] = str(manifest_path)
    payload["research_rows"] = len(table)
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{manifest.snapshot_id}_baseline_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(
        json.dumps(payload, default=_default, indent=2),
        encoding="utf-8",
    )
    summary = {key: value for key, value in payload.items() if key != "trades_detail"}
    summary["report"] = str(report_path)
    AuditLog(settings.audit_log).append("baseline_backtest", summary)
    _show(summary)


@app.command("study-entries")
def study_entries() -> None:
    """Measure support/resistance entry quality without stop or target exits."""
    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    table = build_multitimeframe_table(bars)
    report = EntryQualityStudy(
        point=float(manifest.symbol_spec["point"]),
        max_spread_points=settings.max_spread_points,
    ).run(table)
    payload = report.to_dict()
    payload["manifest"] = str(manifest_path)
    payload["research_rows"] = len(table)
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{manifest.snapshot_id}_entry_quality_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    payload["report"] = str(report_path)
    AuditLog(settings.audit_log).append("entry_quality_study", payload)
    _show(payload)


@app.command("study-fixed-target")
def study_fixed_target(
    target_usd: float = typer.Option(8.0, min=1.0, max=100.0),
    volume_lots: float = typer.Option(0.01, min=0.01, max=1.0),
) -> None:
    """Re-test every baseline trade with a broker-specific fixed USD target."""
    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    table = build_multitimeframe_table(bars)
    point = float(manifest.symbol_spec["point"])
    baseline = RuleBacktester(
        point=point,
        reward_risk=settings.min_reward_risk,
        max_spread_points=settings.max_spread_points,
    ).run(table)
    report = FixedDollarTargetStudy(
        point=point,
        tick_size=float(manifest.symbol_spec["tick_size"]),
        tick_value=float(manifest.symbol_spec["tick_value"]),
        volume_lots=volume_lots,
        target_usd=target_usd,
    ).run(table, baseline.trades_detail)
    payload = report.to_dict()
    payload["manifest"] = str(manifest_path)
    payload["research_rows"] = len(table)
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{manifest.snapshot_id}_fixed_target_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    payload["report"] = str(report_path)
    AuditLog(settings.audit_log).append("fixed_target_study", payload)
    _show(payload)


@app.command("study-advanced")
def study_advanced() -> None:
    """Compare the advanced M30 regime challenger with the current baseline."""
    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    table = build_multitimeframe_table(bars)
    report = compare_advanced_strategy(
        table,
        point=float(manifest.symbol_spec["point"]),
        reward_risk=settings.min_reward_risk,
        max_spread_points=settings.max_spread_points,
    )
    payload = report.to_dict()
    for name in (
        "baseline_full",
        "advanced_full",
        "baseline_evaluation",
        "advanced_evaluation",
    ):
        payload[name].pop("trades_detail", None)
    payload["manifest"] = str(manifest_path)
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{manifest.snapshot_id}_advanced_strategy_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    payload["report"] = str(report_path)
    AuditLog(settings.audit_log).append("advanced_strategy_study", payload)
    _show(payload)


@app.command("study-volume-zones")
def study_volume_zones() -> None:
    """A/B-test ordinary structure entries against high-tick-volume zones."""
    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    table = build_multitimeframe_table(bars)
    point = float(manifest.symbol_spec["point"])
    control = EntryQualityStudy(
        point=point,
        max_spread_points=settings.max_spread_points,
    ).run(table)
    volume_filtered = EntryQualityStudy(
        point=point,
        max_spread_points=settings.max_spread_points,
        require_volume_confirmation=True,
    ).run(table)
    payload = {
        "control": control.to_dict(),
        "volume_filtered": volume_filtered.to_dict(),
        "manifest": str(manifest_path),
        "research_rows": len(table),
        "volume_note": (
            "XM GOLD supplies broker-specific tick activity, not centralized exchange volume."
        ),
    }
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{manifest.snapshot_id}_volume_zone_ab_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    payload["report"] = str(report_path)
    AuditLog(settings.audit_log).append("volume_zone_ab_study", payload)
    _show(payload)


@app.command("phase1-freeze-benchmarks")
def phase1_freeze_benchmarks() -> None:
    """Freeze the current baseline and challenger reports behind a feature flag."""
    settings = Settings()
    if not settings.phase1_benchmark_freeze_enabled:
        raise typer.BadParameter(
            "Phase 1 benchmark freezing is disabled; set "
            "GOLDBOT_PHASE1_BENCHMARK_FREEZE_ENABLED=true for an intentional run"
        )
    manifest = freeze_phase1_benchmarks(
        settings.snapshot_dir.parent / "reports",
        settings.snapshot_dir.parent / "benchmarks" / "phase1",
    )
    payload = {"manifest": str(manifest), "orders_available": False}
    AuditLog(settings.audit_log).append("phase1_benchmarks_frozen", payload)
    _show(payload)


@app.command("phase1-evaluate")
def phase1_evaluate() -> None:
    """Compare frozen strategies on identical purged rolling test folds."""
    settings = Settings()
    if not settings.phase1_evaluation_enabled:
        raise typer.BadParameter(
            "Phase 1 evaluation is disabled; set "
            "GOLDBOT_PHASE1_EVALUATION_ENABLED=true for an intentional run"
        )
    benchmark_manifest = settings.snapshot_dir.parent / "benchmarks" / "phase1" / "manifest.json"
    if benchmark_manifest.exists():
        verify_phase1_benchmarks(benchmark_manifest)

    store = SnapshotStore(settings.snapshot_dir)
    snapshot_path = store.latest_manifest()
    snapshot, bars = store.load(snapshot_path)
    table = build_multitimeframe_table(bars)
    report = run_phase1_evaluation(
        table,
        point=float(snapshot.symbol_spec["point"]),
        reward_risk=settings.min_reward_risk,
        maximum_spread_points=settings.max_spread_points,
        slippage_points=settings.phase1_slippage_points,
    )
    payload = report.to_dict()
    payload["snapshot_manifest"] = str(snapshot_path)
    payload["benchmark_manifest"] = str(benchmark_manifest) if benchmark_manifest.exists() else None
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{snapshot.snapshot_id}_phase1_evaluation_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    summary = {
        **payload,
        "baseline": {
            key: value
            for key, value in payload["baseline"].items()
            if key not in {"trade_diagnostics", "performance_by_fold"}
        },
        "challenger": {
            key: value
            for key, value in payload["challenger"].items()
            if key not in {"trade_diagnostics", "performance_by_fold"}
        },
        "report": str(report_path),
        "orders_available": False,
    }
    AuditLog(settings.audit_log).append("phase1_evaluation", summary)
    _show(summary)


@app.command("phase1-evaluate-corrected")
def phase1_evaluate_corrected() -> None:
    """Compare immutable baseline with execution-aware corrected_v2."""
    settings = Settings()
    if not settings.phase1_corrected_strategy_enabled:
        raise typer.BadParameter(
            "Corrected strategy evaluation is disabled; set "
            "GOLDBOT_PHASE1_CORRECTED_STRATEGY_ENABLED=true for an intentional run"
        )
    store = SnapshotStore(settings.snapshot_dir)
    snapshot_path = store.latest_manifest()
    snapshot, bars = store.load(snapshot_path)
    table = build_multitimeframe_table(bars)
    spec = snapshot.symbol_spec
    report = run_corrected_strategy_evaluation(
        table,
        point=float(spec["point"]),
        tick_size=float(spec["tick_size"]),
        stops_level_points=int(spec["stops_level"]),
        reward_risk=settings.min_reward_risk,
        maximum_spread_points=settings.max_spread_points,
        slippage_points=settings.phase1_slippage_points,
        maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
        event_time_purging=settings.phase1_event_purging_enabled,
    )
    payload = report.to_dict()
    payload["snapshot_manifest"] = str(snapshot_path)
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{snapshot.snapshot_id}_corrected_v2_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    summary = {
        **payload,
        "baseline": {
            key: value
            for key, value in payload["baseline"].items()
            if key not in {"trade_diagnostics", "performance_by_fold"}
        },
        "challenger": {
            key: value
            for key, value in payload["challenger"].items()
            if key not in {"trade_diagnostics", "performance_by_fold"}
        },
        "report": str(report_path),
        "orders_available": False,
    }
    AuditLog(settings.audit_log).append("corrected_v2_evaluation", summary)
    _show(summary)


@app.command("study-primary-timeframes")
def study_primary_timeframes() -> None:
    """Compare M5/M15/M30 on development walk-forward folds only."""
    settings = Settings()
    if not settings.timeframe_study_enabled:
        raise typer.BadParameter(
            "Timeframe study is disabled; set GOLDBOT_TIMEFRAME_STUDY_ENABLED=true"
        )
    benchmark_manifest = settings.snapshot_dir.parent / "benchmarks" / "phase1" / "manifest.json"
    if benchmark_manifest.exists():
        verify_phase1_benchmarks(benchmark_manifest)
    snapshot_path = SnapshotStore(settings.snapshot_dir).latest_manifest()
    snapshot, bars = SnapshotStore.load(snapshot_path)
    if Timeframe.M5 not in bars:
        raise typer.BadParameter("latest snapshot does not contain native M5 bars")
    spec = snapshot.symbol_spec
    payload = run_timeframe_study(
        bars,
        as_of=pd.Timestamp(snapshot.created_at),
        selection_end=pd.Timestamp("2026-10-02T09:30:00Z"),
        config=TimeframeStudyConfig(
            point=float(spec["point"]),
            tick_size=float(spec["tick_size"]),
            stops_level_points=int(spec["stops_level"]),
            reward_risk=settings.min_reward_risk,
            maximum_spread_points=settings.max_spread_points,
            slippage_points=settings.phase1_slippage_points,
            maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
        ),
    )
    payload["snapshot_manifest"] = str(snapshot_path)
    payload["frozen_benchmark_manifest"] = (
        str(benchmark_manifest) if benchmark_manifest.exists() else None
    )
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{snapshot.snapshot_id}_primary_timeframes_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    compact = {
        **payload,
        "results": {
            name: {
                key: value
                for key, value in result.items()
                if key not in {"trade_diagnostics", "folds"}
            }
            for name, result in payload["results"].items()
        },
        "report": str(report_path),
    }
    AuditLog(settings.audit_log).append("primary_timeframe_study", compact)
    _show(compact)


@app.command("study-intraday-opportunities")
def study_intraday_opportunities() -> None:
    """Audit frequency and evaluate independent experimental M5 strategies."""
    settings = Settings()
    if not settings.intraday_opportunity_study_enabled:
        raise typer.BadParameter(
            "Intraday opportunity study is disabled; set "
            "GOLDBOT_INTRADAY_OPPORTUNITY_STUDY_ENABLED=true"
        )
    benchmark_manifest = settings.snapshot_dir.parent / "benchmarks" / "phase1" / "manifest.json"
    if benchmark_manifest.exists():
        verify_phase1_benchmarks(benchmark_manifest)
    snapshot_path = SnapshotStore(settings.snapshot_dir).latest_manifest()
    snapshot, bars = SnapshotStore.load(snapshot_path)
    table = build_primary_table(bars, "M5", as_of=pd.Timestamp(snapshot.created_at))
    spec = snapshot.symbol_spec
    payload = run_intraday_opportunity_study(
        table,
        selection_end=pd.Timestamp("2026-10-02T09:30:00Z"),
        new_data_start=pd.Timestamp("2026-11-05T16:45:00Z"),
        point=float(spec["point"]),
        tick_size=float(spec["tick_size"]),
        stops_level_points=int(spec["stops_level"]),
        reward_risk=settings.min_reward_risk,
        max_spread_points=settings.max_spread_points,
        slippage_points=settings.phase1_slippage_points,
        maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
    )
    payload["shadow_journal_audit"] = audit_shadow_journal(settings.shadow_db)
    payload["snapshot_manifest"] = str(snapshot_path)
    payload["frozen_benchmark_manifest"] = str(benchmark_manifest)
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = (
        report_dir
        / f"{snapshot.snapshot_id}_intraday_opportunities_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    compact = {
        **payload,
        "individual_strategies": {
            name: {
                key: value
                for key, value in report.items()
                if key not in {"trade_diagnostics", "performance_by_fold"}
            }
            for name, report in payload["individual_strategies"].items()
        },
        "combined_router": {
            key: value
            for key, value in payload["combined_router"].items()
            if key not in {"trade_diagnostics", "performance_by_fold"}
        },
        "report": str(report_path),
    }
    AuditLog(settings.audit_log).append("intraday_opportunity_study", compact)
    _show(compact)


@app.command("study-scalper-v2")
def study_scalper_v2() -> None:
    """Evaluate versioned M5 pullback and breakout/retest research strategies."""
    from goldbot.scalper.evaluation import run_scalper_v2_study

    settings = Settings()
    if not settings.scalper_research_enabled:
        raise typer.BadParameter(
            "Scalper research is disabled; set GOLDBOT_SCALPER_RESEARCH_ENABLED=true"
        )
    snapshot_path = SnapshotStore(settings.snapshot_dir).latest_manifest()
    snapshot, bars = SnapshotStore.load(snapshot_path)
    if Timeframe.M5 not in bars:
        raise typer.BadParameter("latest immutable snapshot does not contain native M5 bars")
    table = build_primary_table(bars, "M5", as_of=pd.Timestamp(snapshot.created_at))
    spec = snapshot.symbol_spec
    payload = run_scalper_v2_study(
        table,
        point=float(spec["point"]),
        tick_size=float(spec["tick_size"]),
        stops_level_points=int(spec["stops_level"]),
        reward_risk=settings.min_reward_risk,
        max_spread_points=settings.max_spread_points,
        slippage_points=settings.phase1_slippage_points,
        maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
    )
    payload["snapshot_manifest"] = str(snapshot_path)
    payload["snapshot_id"] = snapshot.snapshot_id
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{snapshot.snapshot_id}_scalper_v2_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    compact = {
        **payload,
        "individual_strategies": {
            name: {
                key: value
                for key, value in report.items()
                if key not in {"trade_diagnostics", "performance_by_fold"}
            }
            for name, report in payload["individual_strategies"].items()
        },
        "combined_router": {
            key: value
            for key, value in payload["combined_router"].items()
            if key not in {"trade_diagnostics", "performance_by_fold"}
        },
        "report": str(report_path),
    }
    AuditLog(settings.audit_log).append("scalper_v2_study", compact)
    _show(compact)


@app.command("study-h1-confirmation")
def study_h1_confirmation() -> None:
    """Compare strict and warning-only H1 confirmation without enabling execution."""
    settings = Settings()
    if not settings.h1_confirmation_study_enabled:
        raise typer.BadParameter(
            "H1 confirmation study is disabled; set GOLDBOT_H1_CONFIRMATION_STUDY_ENABLED=true"
        )
    snapshot_path = SnapshotStore(settings.snapshot_dir).latest_manifest()
    snapshot, bars = SnapshotStore.load(snapshot_path)
    spec = snapshot.symbol_spec
    payload = run_h1_confirmation_study(
        bars,
        as_of=pd.Timestamp(snapshot.created_at),
        selection_end=pd.Timestamp("2026-10-02T09:30:00Z"),
        fresh_start=pd.Timestamp("2026-11-05T16:45:00Z"),
        config=TimeframeStudyConfig(
            point=float(spec["point"]),
            tick_size=float(spec["tick_size"]),
            stops_level_points=int(spec["stops_level"]),
            reward_risk=settings.min_reward_risk,
            maximum_spread_points=settings.max_spread_points,
            slippage_points=settings.phase1_slippage_points,
            maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
        ),
    )
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{snapshot.snapshot_id}_h1_confirmation_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    payload["report"] = str(report_path)
    AuditLog(settings.audit_log).append("h1_confirmation_study", payload)
    _show(payload)


@app.command("study-ict-smc")
def study_ict_smc() -> None:
    """Evaluate causal ICT/SMC research definitions; never promote or execute them."""
    settings = Settings()
    if not settings.ict_smc_study_enabled:
        raise typer.BadParameter(
            "ICT/SMC study is disabled; set GOLDBOT_ICT_SMC_STUDY_ENABLED=true"
        )
    benchmark_manifest = settings.snapshot_dir.parent / "benchmarks" / "phase1" / "manifest.json"
    if benchmark_manifest.exists():
        verify_phase1_benchmarks(benchmark_manifest)
    snapshot_path = SnapshotStore(settings.snapshot_dir).latest_manifest()
    snapshot, bars = SnapshotStore.load(snapshot_path)
    table = build_phase2_research_table(
        build_multitimeframe_table(bars),
        bars,
        pivot_radius=settings.phase2_pivot_radius,
        event_expiry_bars=settings.phase2_event_expiry_bars,
        regime_persistence=settings.phase2_regime_persistence,
    )
    spec = snapshot.symbol_spec
    payload = run_ict_smc_evaluation(
        table,
        selection_end=pd.Timestamp("2026-10-02T09:30:00Z"),
        fresh_start=pd.Timestamp("2026-11-05T16:45:00Z"),
        config=IctEvaluationConfig(
            point=float(spec["point"]),
            tick_size=float(spec["tick_size"]),
            stops_level_points=int(spec["stops_level"]),
            reward_risk=settings.min_reward_risk,
            maximum_spread_points=settings.max_spread_points,
            slippage_points=settings.phase1_slippage_points,
            maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
        ),
    )
    payload["snapshot_manifest"] = str(snapshot_path)
    payload["frozen_benchmark_manifest"] = (
        str(benchmark_manifest) if benchmark_manifest.exists() else None
    )
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{snapshot.snapshot_id}_ict_smc_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    payload["report"] = str(report_path)
    AuditLog(settings.audit_log).append("ict_smc_study", payload)
    _show(payload)


@app.command()
def train() -> None:
    """Train a calibrated XGBoost/LightGBM research challenger."""
    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    table = build_multitimeframe_table(bars)
    point = float(manifest.symbol_spec["point"])
    if settings.phase1_execution_labels_enabled:
        labels = execution_aligned_triple_barrier_labels(
            table,
            point=point,
            horizon=settings.shadow_horizon_bars,
            reward_risk=settings.min_reward_risk,
            slippage_points=settings.phase1_slippage_points,
        )["label"]
    else:
        labels = triple_barrier_labels(table, point=point)
    features = make_model_features(table, point=point)
    report = HybridTrainer(Path("artifacts/models")).train(
        features,
        labels,
        manifest.snapshot_id,
    )
    payload = report.to_dict()
    payload["manifest"] = str(manifest_path)
    AuditLog(settings.audit_log).append("hybrid_model_training", payload)
    _show(payload)


@app.command("train-quality")
def train_quality() -> None:
    """Train separate BUY/SELL candidate-quality challengers and holdout-test them."""
    settings = Settings()
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    table = build_multitimeframe_table(bars)
    point = float(manifest.symbol_spec["point"])
    report = CandidateQualityTrainer(Path("artifacts/models")).train(
        table=table,
        point=point,
        snapshot_id=manifest.snapshot_id,
        reward_risk=settings.min_reward_risk,
        max_spread_points=settings.max_spread_points,
    )
    payload = report.to_dict()
    payload["manifest"] = str(manifest_path)
    AuditLog(settings.audit_log).append("candidate_quality_training", payload)
    _show(payload)


@app.command("phase2-evaluate")
def phase2_evaluate() -> None:
    """Evaluate experimental structure strategies without enabling execution."""
    settings = Settings()
    if not settings.phase2_enabled or not settings.phase2_evaluation_enabled:
        raise typer.BadParameter(
            "Phase 2 evaluation is disabled; explicitly enable "
            "GOLDBOT_PHASE2_ENABLED and GOLDBOT_PHASE2_EVALUATION_ENABLED"
        )
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    phase1_table = build_multitimeframe_table(bars)
    table = build_phase2_research_table(
        phase1_table,
        bars,
        pivot_radius=settings.phase2_pivot_radius,
        event_expiry_bars=settings.phase2_event_expiry_bars,
        regime_persistence=settings.phase2_regime_persistence,
    )
    spec = manifest.symbol_spec
    report = run_phase2_evaluation(
        table,
        point=float(spec["point"]),
        tick_size=float(spec["tick_size"]),
        stops_level_points=int(spec["stops_level"]),
        reward_risk=settings.min_reward_risk,
        max_spread_points=settings.max_spread_points,
        slippage_points=settings.phase1_slippage_points,
        maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
    )
    payload = report.to_dict()
    payload["snapshot_manifest"] = str(manifest_path)
    payload["orders_available"] = False
    report_dir = settings.snapshot_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / (
        f"{manifest.snapshot_id}_phase2_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, default=_default, indent=2), encoding="utf-8")
    summary = {
        "report": str(report_path),
        "research_rows": report.research_rows,
        "development_rows": report.development_rows,
        "final_evaluation_rows": report.final_evaluation_rows,
        "individual_strategies": {
            name: value["final_untouched"]
            for name, value in payload["individual_strategies"].items()
        },
        "combined_router": payload["combined_router"]["final_untouched"],
        "frozen_comparisons": payload["frozen_comparisons"],
        "promoted": False,
        "blockers": payload["blockers"],
        "orders_available": False,
    }
    for section in (*summary["individual_strategies"].values(), summary["combined_router"]):
        section.pop("trade_diagnostics", None)
    AuditLog(settings.audit_log).append("phase2_evaluation", summary)
    _show(summary)


@app.command("phase3-diagnose")
def phase3_diagnose() -> None:
    """Diagnose recorded Phase 2 trades; never place or alter an order."""
    settings = Settings()
    if not settings.phase3_enabled or not settings.phase3_diagnostics_enabled:
        raise typer.BadParameter(
            "Phase 3 diagnostics are disabled; explicitly enable GOLDBOT_PHASE3_ENABLED "
            "and GOLDBOT_PHASE3_DIAGNOSTICS_ENABLED"
        )
    phase2_paths = sorted(Path("data/reports").glob("*_phase2_*.json"))
    if not phase2_paths:
        raise typer.BadParameter("no Phase 2 report exists")
    phase2 = json.loads(phase2_paths[-1].read_text(encoding="utf-8"))
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    table = build_phase2_research_table(
        build_multitimeframe_table(bars),
        bars,
        pivot_radius=settings.phase2_pivot_radius,
        event_expiry_bars=settings.phase2_event_expiry_bars,
        regime_persistence=settings.phase2_regime_persistence,
    )
    development = phase2["combined_router"]["development_walk_forward"]
    final = phase2["combined_router"]["final_untouched"]
    trades = [*development["trade_diagnostics"], *final["trade_diagnostics"]]
    payload = diagnose_trades(
        table,
        trades,
        point=float(manifest.symbol_spec["point"]),
        slippage_points=float(phase2["assumptions"]["slippage_points_per_fill"]),
        rejected_decisions=int(development["rejected_decisions"] + final["rejected_decisions"]),
    )
    payload.update(
        {"orders_available": False, "promoted": False, "source_report": str(phase2_paths[-1])}
    )
    report_dir = settings.snapshot_dir.parent / "reports"
    report_path = report_dir / (
        f"{manifest.snapshot_id}_phase3_diagnostics_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    AuditLog(settings.audit_log).append(
        "phase3_diagnostics", {"report": str(report_path), "orders_available": False}
    )
    _show(
        {
            "report": str(report_path),
            "measured": payload["measured"],
            "not_measured": payload["not_measured"],
        }
    )


@app.command("phase3-evaluate")
def phase3_evaluate() -> None:
    """Compare candidate-quality models on development folds only."""
    settings = Settings()
    if not settings.phase3_enabled or not settings.phase3_candidate_ml_enabled:
        raise typer.BadParameter(
            "Phase 3 ML evaluation is disabled; explicitly enable GOLDBOT_PHASE3_ENABLED "
            "and GOLDBOT_PHASE3_CANDIDATE_ML_ENABLED"
        )
    store = SnapshotStore(settings.snapshot_dir)
    manifest_path = store.latest_manifest()
    manifest, bars = store.load(manifest_path)
    full = build_phase2_research_table(
        build_multitimeframe_table(bars),
        bars,
        pivot_radius=settings.phase2_pivot_radius,
        event_expiry_bars=settings.phase2_event_expiry_bars,
        regime_persistence=settings.phase2_regime_persistence,
    )
    development = full.iloc[: int(len(full) * 0.80)].reset_index(drop=True)
    spec = manifest.symbol_spec
    panel = build_candidate_panel(
        development,
        default_strategies(settings.min_reward_risk, settings),
        point=float(spec["point"]),
        tick_size=float(spec["tick_size"]),
        stops_level_points=int(spec["stops_level"]),
        slippage_points=settings.phase1_slippage_points,
        maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
        max_spread_points=settings.max_spread_points,
        reward_risk=settings.min_reward_risk,
    )
    size = len(panel.outcome)
    benchmark_context: dict[str, Any] = {}
    phase2_reports = sorted(Path("data/reports").glob("*_phase2_*.json"))
    if phase2_reports:
        phase2_payload = json.loads(phase2_reports[-1].read_text(encoding="utf-8"))
        benchmark_context["phase2_report"] = str(phase2_reports[-1])
        phase2_development = dict(phase2_payload["combined_router"]["development_walk_forward"])
        phase2_development.pop("trade_diagnostics", None)
        benchmark_context["phase2_router_development"] = phase2_development
        benchmark_context["previously_inspected_final_context_only"] = {
            "phase2_router": phase2_payload["combined_router"]["final_untouched"],
            **phase2_payload["frozen_comparisons"],
        }
        for value in benchmark_context["previously_inspected_final_context_only"].values():
            if isinstance(value, dict):
                value.pop("trade_diagnostics", None)
    previous_artifacts = sorted(Path("artifacts/phase3").glob("*/*.json"))
    if previous_artifacts:
        previous = json.loads(previous_artifacts[-1].read_text(encoding="utf-8"))
        previous_models = previous.get("models", {})
        compact_models = {
            name: {
                key: value.get(key)
                for key in (
                    "brier",
                    "log_loss",
                    "roc_auc",
                    "expected_calibration_error",
                    "accepted",
                    "accepted_performance",
                )
            }
            for name, value in previous_models.items()
            if isinstance(value, dict)
        }
        benchmark_context["previous_phase3_candidate_filter"] = {
            "artifact": str(previous_artifacts[-1]),
            "model_version": previous.get("model_version"),
            "models": compact_models,
            "ensemble": previous.get("ensemble"),
        }
    payload = CandidateQualityExperiment(Path("artifacts/phase3")).evaluate(
        panel,
        snapshot_id=manifest.snapshot_id,
        minimum_train=max(100, int(size * 0.45)),
        calibration_size=max(30, int(size * 0.10)),
        test_size=max(30, int(size * 0.10)),
        embargo_size=24,
        supplemental_diagnostics={
            "benchmark_context": benchmark_context,
            "rejected_candidates": build_rejected_candidate_diagnostics(
                development,
                default_strategies(settings.min_reward_risk, settings),
                point=float(spec["point"]),
                tick_size=float(spec["tick_size"]),
                stops_level_points=int(spec["stops_level"]),
                slippage_points=settings.phase1_slippage_points,
                maximum_entry_gap_atr=settings.phase1_maximum_entry_gap_atr,
                max_spread_points=settings.max_spread_points,
                reward_risk=settings.min_reward_risk,
            ),
        },
    )
    payload.update({"orders_available": False, "final_period_evaluated": False})
    report_dir = settings.snapshot_dir.parent / "reports"
    report_path = report_dir / (
        f"{manifest.snapshot_id}_phase3_ml_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    AuditLog(settings.audit_log).append(
        "phase3_candidate_evaluation",
        {"report": str(report_path), "status": payload["status"], "orders_available": False},
    )
    _show(payload)


def _run_shadow_cycle(settings: Settings) -> dict[str, Any]:
    guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        account_check = guard.inspect_for_execution(account)
        if not account_check.allowed:
            raise typer.BadParameter(
                "shadow collection requires the allowlisted demo account: "
                + "; ".join(account_check.reasons)
            )
        counts = {
            Timeframe.H4: settings.h4_bars,
            Timeframe.H1: settings.h1_bars,
            Timeframe.M15: settings.m15_bars,
        }
        bars = {
            timeframe: only_closed_bars(
                gateway.bars(settings.symbol, timeframe, count),
                timeframe,
            )
            for timeframe, count in counts.items()
        }
        table = build_multitimeframe_table(bars)
        point = gateway.symbol_spec(settings.symbol).point
        phase2_flags = {
            "phase2_enabled": settings.phase2_enabled,
            "phase2_structure_enabled": settings.phase2_structure_enabled,
            "phase2_regime_enabled": settings.phase2_regime_enabled,
            "phase2_router_enabled": settings.phase2_router_enabled,
            "phase2_shadow_enabled": settings.phase2_shadow_enabled,
        }
        if all(phase2_flags.values()):
            phase2_table = build_phase2_research_table(
                table,
                bars,
                pivot_radius=settings.phase2_pivot_radius,
                event_expiry_bars=settings.phase2_event_expiry_bars,
                regime_persistence=settings.phase2_regime_persistence,
            )
            phase2_result = Phase2ShadowCollector(
                store=ShadowStore(settings.shadow_db),
                router=StrategyRouter(
                    default_strategies(settings.min_reward_risk, settings),
                    max_spread_points=settings.max_spread_points,
                    minimum_reward_risk=settings.min_reward_risk,
                ),
                feature_flags=phase2_flags,
            ).collect(settings.symbol, phase2_table)
            payload = phase2_result.to_dict()
            payload["latest_decision_time"] = pd.Timestamp(
                phase2_table.iloc[-1]["decision_time"]
            ).isoformat()
            AuditLog(settings.audit_log).append("phase2_shadow_cycle", payload)
            return payload
        engine = RuleBacktester(
            point=point,
            reward_risk=settings.min_reward_risk,
            horizon=settings.shadow_horizon_bars,
            max_spread_points=settings.max_spread_points,
        )
        result = ShadowCollector(
            store=ShadowStore(settings.shadow_db),
            engine=engine,
            point=point,
            horizon=settings.shadow_horizon_bars,
        ).collect(settings.symbol, table)
        payload = result.to_dict()
        payload["latest_decision_time"] = pd.Timestamp(table.iloc[-1]["decision_time"]).isoformat()
        payload["orders_available"] = False
        AuditLog(settings.audit_log).append("shadow_cycle", payload)
        return payload


@app.command("shadow-once")
def shadow_once() -> None:
    """Record/reconcile one read-only shadow cycle from closed candles."""
    _show(_run_shadow_cycle(Settings()))


@app.command("shadow-monitor")
def shadow_monitor(
    poll_seconds: int = typer.Option(60, min=15, max=900),
) -> None:
    """Continuously collect closed-candle shadow candidates. Stop with Ctrl+C."""
    settings = Settings()
    console.print("Shadow monitor started; MT5 order execution is unavailable.")
    try:
        while True:
            payload = _run_shadow_cycle(settings)
            if payload["new_candidate"] is not None or payload["resolved_candidates"]:
                _show(payload)
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        console.print("Shadow monitor stopped.")


@app.command("paper-auto-once")
def paper_auto_once() -> None:
    """Run one automatic virtual-paper cycle; no MT5 order can be sent."""
    settings = Settings()
    payload = run_auto_paper_cycle(settings)
    AuditLog(settings.audit_log).append("automatic_virtual_paper_cycle", payload)
    _show(payload)


@app.command("paper-auto-monitor")
def paper_auto_monitor(
    poll_seconds: int = typer.Option(300, min=60, max=900),
) -> None:
    """Monitor and manage simulated positions. Stop with Ctrl+C."""
    settings = Settings()
    if not settings.phase3_auto_paper_enabled:
        raise typer.BadParameter("GOLDBOT_PHASE3_AUTO_PAPER_ENABLED must be true")
    console.print("Automatic virtual paper monitor started; MT5 order execution is unavailable.")
    try:
        while True:
            try:
                payload = run_auto_paper_cycle(settings)
                AuditLog(settings.audit_log).append("automatic_virtual_paper_cycle", payload)
                if payload["opened_virtual_position"] or payload["managed_positions"]:
                    _show(payload)
            except Exception as error:
                failure = {
                    "error": type(error).__name__,
                    "message": str(error),
                    "orders_available": False,
                }
                AuditLog(settings.audit_log).append("automatic_virtual_paper_cycle_failed", failure)
                _show(failure)
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        console.print("Automatic virtual paper monitor stopped.")


@app.command("signal-monitor")
def signal_monitor(poll_seconds: int = typer.Option(60, min=10, max=900)) -> None:
    """Continuously journal independent setups; never send broker orders."""
    from goldbot.experimental.monitor import monitor_forever

    console.print("Independent strategy monitor running (read-only). Ctrl+C to stop.")
    try:
        monitor_forever(Settings(), poll_seconds=poll_seconds)
    except KeyboardInterrupt:
        console.print("Signal monitor stopped.")


@app.command("basket-paper-once")
def basket_paper_once() -> None:
    """Advance the bounded basket simulation once; never send broker orders."""
    from goldbot.scalper.monitor import run_basket_cycle

    _show(run_basket_cycle(Settings()))


@app.command("basket-paper-monitor")
def basket_paper_monitor(
    poll_seconds: float = typer.Option(2.0, min=1.0, max=30.0),
) -> None:
    """Run fast tick monitoring for the paper-only basket scalper."""
    from goldbot.scalper.monitor import monitor_basket_forever

    console.print("Bounded basket PAPER monitor started; fixed 0.01 lot and no MT5 order calls.")
    try:
        monitor_basket_forever(Settings(), poll_seconds=poll_seconds)
    except KeyboardInterrupt:
        console.print("Basket paper monitor stopped.")


@contextmanager
def _demo_terminal(settings: Settings) -> Iterator[Any]:
    """Connect to the MT5 terminal for one step and always disconnect."""
    import importlib

    mt5 = importlib.import_module("MetaTrader5")
    connected = mt5.initialize(path=settings.mt5_path) if settings.mt5_path else mt5.initialize()
    if not connected:
        raise ValueError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        yield mt5
    finally:
        mt5.shutdown()


@app.command("demo-auto-monitor")
def demo_auto_monitor(
    poll_seconds: int = typer.Option(60, min=15, max=300),
    confirm_demo_only: bool = typer.Option(
        False, "--confirm-demo-only", help="Explicitly authorize DEMO broker orders"
    ),
) -> None:
    """Opt-in autonomous execution on allowlisted MT5 DEMO account only."""
    from goldbot.execution.demo import (
        DemoExecutionLedger,
        ExecutionResult,
        attempt_demo_execution,
    )
    from goldbot.execution.multi_demo import (
        close_expired_multi_positions,
        multi_demo_candidates,
        multi_demo_problem,
    )
    from goldbot.execution.portfolio_demo import (
        PORTFOLIO_DEMO_MAGIC,
        RETRY_SECONDS,
        close_finished_portfolio_positions,
        portfolio_demo_candidates,
        protect_profitable_portfolio_positions,
        wait_for_portfolio_entry,
    )
    from goldbot.execution.portfolio_exits import (
        apply_structure_levels,
        manage_portfolio_exits,
    )
    from goldbot.execution.shadow_pullbacks import pullback_demo_candidates
    from goldbot.experimental.monitor import run_signal_cycle

    settings = Settings()
    if not confirm_demo_only or not settings.demo_auto_execution_enabled:
        raise typer.BadParameter(
            "Set GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=true and pass --confirm-demo-only"
        )
    pullbacks = settings.demo_shadow_pullbacks_enabled
    portfolio_demo = settings.demo_shadow_portfolio_enabled
    if (pullbacks or portfolio_demo) and settings.demo_unprotected_test_mode:
        raise typer.BadParameter("Shadow-sourced demo requires broker-attached SL and TP")
    if portfolio_demo and PORTFOLIO_DEMO_MAGIC in (
        settings.demo_magic_number, settings.hedging_v1_magic_number,
    ):
        raise typer.BadParameter("The portfolio demo requires a distinct broker magic number")
    execution_settings = settings.model_copy(update={
        "demo_fixed_profit_target_usd": None,
        "demo_daily_loss_limit_enabled": True,
        "demo_max_open_positions": 1,
        "demo_max_lot": min(settings.demo_max_lot, 0.01),
        "demo_magic_number": PORTFOLIO_DEMO_MAGIC if portfolio_demo else settings.demo_magic_number,
    }) if pullbacks or portfolio_demo else settings
    multi_demo = settings.demo_multi_strategy_enabled
    if multi_demo:
        execution_settings = settings.model_copy(update={
            "demo_fixed_profit_target_usd": None,
            "demo_daily_loss_limit_enabled": True,
            "demo_max_lot": min(settings.demo_max_lot, 0.01),
        })
        if problem := multi_demo_problem(execution_settings):
            raise typer.BadParameter(f"Multi-strategy demo: {problem}")
    activated = datetime.now(UTC)
    peaks: dict[int, float] = {}
    own_exits = (
        settings.demo_portfolio_structure_exits_enabled
        or settings.demo_vwap_reversal_exit_enabled
    )

    def watch_exits() -> bool:
        with _demo_terminal(settings) as mt5:
            holding, steps = manage_portfolio_exits(
                execution_settings, mt5=mt5, now=datetime.now(UTC), peaks=peaks,
            )
        for step in steps:
            AuditLog(settings.audit_log).append("demo_portfolio_exit", step)
            _show({"portfolio_exit": step})
        return holding

    console.print("MT5 DEMO-ONLY auto monitor; ensure no other execution monitor is running.")
    try:
        while True:
            tried: set[str] = set()
            wait = float(poll_seconds)
            holding = False
            try:
                now = datetime.now(UTC)
                if multi_demo:
                    with _demo_terminal(settings) as mt5:
                        closed = close_expired_multi_positions(
                            execution_settings, mt5=mt5, now=now,
                        )
                    for close in closed:
                        AuditLog(settings.audit_log).append("demo_time_limit_close", close)
                    candidates = multi_demo_candidates(settings, now=now, activated=activated)
                    signal_time = now.isoformat()
                elif portfolio_demo:
                    with _demo_terminal(settings) as mt5:
                        finished = close_finished_portfolio_positions(
                            execution_settings, mt5=mt5, now=now,
                        )
                    for close in finished:
                        AuditLog(settings.audit_log).append("demo_portfolio_close", close)
                    with _demo_terminal(settings) as mt5:
                        protections = protect_profitable_portfolio_positions(
                            execution_settings, mt5=mt5, now=now,
                        )
                    for protection in protections:
                        AuditLog(settings.audit_log).append(
                            "demo_portfolio_breakeven", protection,
                        )
                    if own_exits:
                        holding = watch_exits()
                    candidates = portfolio_demo_candidates(settings, now=now, activated=activated)
                    if candidates and settings.demo_portfolio_structure_exits_enabled:
                        with _demo_terminal(settings) as mt5:
                            candidates = apply_structure_levels(settings, candidates, mt5=mt5)
                    signal_time = now.isoformat()
                elif pullbacks:
                    candidates = pullback_demo_candidates(settings, now=now, activated=activated)
                    signal_time = now.isoformat()
                else:
                    result = run_signal_cycle(settings)
                    candidates = result["qualified"]
                    signal_time = result["timestamp"]
                execution = attempt_demo_execution(execution_settings, candidates)
                DemoExecutionLedger(settings.demo_execution_db).record_cycle(
                    execution, datetime.now(UTC)
                )
                payload = {
                    "signal_time": signal_time, "shadow_pullbacks": pullbacks,
                    "shadow_portfolio": portfolio_demo,
                    "multi_strategy": multi_demo,
                    **execution.to_dict(),
                }
                AuditLog(settings.audit_log).append("demo_execution_cycle", payload)
                _show(payload)
                tried = {str(item["event_id"]) for item in candidates}
                if portfolio_demo and (execution.details or {}).get("skip_reasons"):
                    # The price had moved away. It often comes back while the entry is fresh.
                    wait = min(wait, RETRY_SECONDS)
                holding = holding or execution.status == "FILLED"
            except Exception as exc:
                failure = {"error": f"{type(exc).__name__}: {exc}"}
                DemoExecutionLedger(settings.demo_execution_db).record_cycle(
                    ExecutionResult("ERROR", failure["error"]), datetime.now(UTC)
                )
                AuditLog(settings.audit_log).append("demo_execution_cycle_failed", failure)
                _show(failure)
            if portfolio_demo:
                wait_for_portfolio_entry(
                    settings, wait, activated=activated, seen=tried,
                    watch=watch_exits if holding and own_exits else None,
                )
            else:
                time.sleep(poll_seconds)
    except KeyboardInterrupt:
        console.print("Demo auto monitor stopped.")


@app.command("micro-scalper-demo-monitor")
def micro_scalper_demo_monitor(
    poll_seconds: float = typer.Option(0.5, min=0.2, max=2.0),
    confirm_demo_only: bool = typer.Option(
        False, "--confirm-demo-only", help="Explicitly authorize DEMO broker orders"
    ),
) -> None:
    """Tick-pressure micro-scalper restricted to the allowlisted MT5 demo account."""
    import importlib

    from goldbot.data.quote_clock import validated_quote_age
    from goldbot.execution.demo import (
        DemoExecutionLedger,
        ExecutionResult,
        attempt_demo_execution,
        close_demo_position,
        protect_demo_position_at_breakeven,
        restore_demo_position_protection,
    )
    from goldbot.scalper.m1_prediction import PredictionTickWindow, next_m1_estimate
    from goldbot.scalper.micro import (
        QuoteTick,
        TickPressureDetector,
        build_demo_candidate,
        closed_m1_context,
        entry_quality_rejection,
        is_extreme_range_entry,
        price_distance_for_cash,
        update_momentum_reversal,
    )
    from goldbot.scalper.micro_audit import MicroScalperAuditLedger, finite_quote_time
    from goldbot.scalper.micro_shadow import (
        confirmed_buy_momentum_v2,
        confirmed_micro_reversal,
        confirmed_momentum_v3,
        confirmed_momentum_v4,
        confirmed_momentum_v5,
        fast_tick_momentum,
        m1_m5_liquidity_sweep,
        m1_trend_pullback,
        m5_ema20_three_step,
        m5_ema_vwap_m1_pullback,
        reversed_tick_momentum,
        sell_ema20_extension_filter_v1,
    )

    settings = Settings()
    if (
        not confirm_demo_only
        or not settings.demo_auto_execution_enabled
        or not settings.micro_scalper_demo_enabled
    ):
        raise typer.BadParameter(
            "Enable both demo execution and the micro scalper, then pass --confirm-demo-only"
        )
    mt5 = importlib.import_module("MetaTrader5")
    initialized = mt5.initialize(path=settings.mt5_path) if settings.mt5_path else mt5.initialize()
    if not initialized:
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    account = mt5.account_info()
    account_check = DemoAccountGuard(
        settings.allowed_demo_logins, settings.allowed_demo_servers
    ).inspect_for_execution(account)
    if not account_check.allowed:
        mt5.shutdown()
        raise RuntimeError("XM demo verification failed: " + "; ".join(account_check.reasons))
    detector = TickPressureDetector(
        window_seconds=settings.micro_scalper_tick_window_seconds,
        minimum_ticks=settings.micro_scalper_min_ticks,
        pressure_threshold=settings.micro_scalper_pressure_threshold,
        minimum_move=settings.micro_scalper_min_move_usd,
    )
    shadow_detector = TickPressureDetector(
        window_seconds=10,
        minimum_ticks=settings.micro_scalper_min_ticks,
        pressure_threshold=0.58,
        minimum_move=0.14,
    )
    confirmed_buy_detector = TickPressureDetector(
        window_seconds=10,
        minimum_ticks=settings.micro_scalper_min_ticks,
        pressure_threshold=0.58,
        minimum_move=0.14,
    )
    prediction_window = PredictionTickWindow(
        window_seconds=settings.micro_scalper_tick_window_seconds,
        minimum_ticks=settings.micro_scalper_min_ticks,
    )
    last_attempt = datetime.min.replace(tzinfo=UTC)
    last_context_second = -1
    context: dict[str, float | str] | None = None
    m1_rates: Any = None
    m5_rates: Any = None
    execution_settings = settings.model_copy(
        update={"demo_fixed_profit_target_usd": settings.micro_scalper_target_usd}
    )
    audit = MicroScalperAuditLedger(settings.micro_scalper_audit_db)
    audit.backfill_demo_cycles(settings.demo_execution_db)
    audit.reconcile(mt5, timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds)
    last_heartbeat = datetime.min.replace(tzinfo=UTC)
    position_peaks: dict[int, float] = {}
    protected_profit_floors: dict[int, float] = {}
    reversal_started_at: dict[int, datetime] = {}
    uncertain_closes: set[int] = set()
    console.print("EXPERIMENTAL MT5 DEMO micro-scalper started; one protected position maximum.")
    try:
        while True:
            now = datetime.now(UTC)
            raw_tick = mt5.symbol_info_tick(settings.symbol)
            info = mt5.symbol_info(settings.symbol)
            if raw_tick is None or info is None:
                audit.record_skip("BROKER_QUOTE_OR_SYMBOL_UNAVAILABLE", now)
                time.sleep(poll_seconds)
                continue
            try:
                quote_age = validated_quote_age(
                    int(raw_tick.time_msc),
                    now,
                    settings.mt5_tick_timestamp_offset_seconds,
                    max_age=settings.demo_max_tick_age_seconds,
                    max_future=5,
                )
            except (TypeError, ValueError) as exc:
                audit.record_skip(f"STALE_OR_INVALID_TICK: {exc}", now)
                time.sleep(poll_seconds)
                continue
            quote_time = finite_quote_time(
                int(raw_tick.time_msc), settings.mt5_tick_timestamp_offset_seconds
            )
            current_tick = QuoteTick(
                int(raw_tick.time_msc), float(raw_tick.bid), float(raw_tick.ask)
            )
            signal = detector.add(current_tick)
            confirmed_buy_selected = settings.micro_scalper_execution_strategy == "CONFIRMED_BUY_V2"
            confirmed_buy_signal = (
                confirmed_buy_detector.add_mt5_quote(mt5, settings.symbol, current_tick)
                if confirmed_buy_selected else confirmed_buy_detector.add(current_tick)
            )
            prediction_window.add(current_tick)
            managed_positions = [
                item
                for item in (mt5.positions_get(symbol=settings.symbol) or ())
                if int(getattr(item, "magic", -1)) == settings.demo_magic_number
                and (
                    not settings.rsi_reversed_m5_demo_only
                    or audit.requested_protection(int(item.ticket)) is not None
                )
            ]
            direction_controls = audit.direction_controls(
                default_buy=settings.micro_scalper_buy_execution_enabled,
                default_sell=settings.micro_scalper_sell_execution_enabled,
            )
            buy_execution_enabled = (
                not settings.rsi_reversed_m5_demo_only and bool(direction_controls["buy_enabled"])
            )
            sell_execution_enabled = (
                not settings.rsi_reversed_m5_demo_only and bool(direction_controls["sell_enabled"])
            )
            closed_this_cycle = False
            protection_failed = False
            for position in managed_positions:
                ticket = int(position.ticket)
                if float(position.sl) <= 0:
                    requested = audit.requested_protection(ticket)
                    if requested is None:
                        protection_result = ExecutionResult(
                            "BLOCKED",
                            "requested broker protection is unavailable",
                            ticket=ticket,
                        )
                    else:
                        protection_result = restore_demo_position_protection(
                            execution_settings,
                            position_ticket=ticket,
                            stop_loss=requested[0],
                            take_profit=requested[1],
                            mt5=mt5,
                            now=now,
                        )
                    DemoExecutionLedger(settings.demo_execution_db).record_cycle(
                        protection_result, now
                    )
                    audit.record_skip(
                        f"POSITION_PROTECTION_{protection_result.status}: "
                        f"{protection_result.reason}",
                        now,
                    )
                    if protection_result.status != "PROTECTED":
                        protection_failed = True
                        continue
                profit = float(position.profit)
                audit.record_open_excursion(ticket, profit)
                peak = max(position_peaks.get(ticket, profit), profit)
                position_peaks[ticket] = peak
                opened_at = datetime.fromtimestamp(
                    int(position.time) - settings.mt5_tick_timestamp_offset_seconds, UTC
                )
                age = max(0.0, (now - opened_at).total_seconds())
                position_direction = (
                    "BUY" if int(position.type) == int(mt5.ORDER_TYPE_BUY) else "SELL"
                )
                observed_direction = None if signal is None else signal.direction
                reversal_start, reversal_confirmed = update_momentum_reversal(
                    position_direction=position_direction,
                    observed_direction=observed_direction,
                    started_at=reversal_started_at.get(ticket),
                    now=now,
                    confirmation_seconds=(
                        settings.micro_scalper_momentum_exit_confirmation_seconds
                    ),
                )
                if reversal_start is None:
                    reversal_started_at.pop(ticket, None)
                else:
                    reversal_started_at[ticket] = reversal_start

                entry = float(getattr(position, "price_open", 0.0) or 0.0)
                current_stop = float(getattr(position, "sl", 0.0) or 0.0)
                broker_breakeven = entry > 0 and (
                    current_stop >= entry
                    if position_direction == "BUY"
                    else 0 < current_stop <= entry
                )
                if broker_breakeven:
                    protected_profit_floors.setdefault(ticket, 0.0)
                requested_profit_floor: float | None = None
                if (
                    settings.micro_scalper_active_exit_enabled
                    and settings.micro_scalper_profit_floor_enabled
                    and profit >= settings.micro_scalper_profit_floor_trigger_usd
                ):
                    requested_profit_floor = settings.micro_scalper_profit_floor_lock_usd
                elif (
                    settings.micro_scalper_active_exit_enabled
                    and settings.micro_scalper_breakeven_protection_enabled
                    and profit >= settings.micro_scalper_breakeven_trigger_usd
                ):
                    requested_profit_floor = 0.0
                if (
                    requested_profit_floor is not None
                    and protected_profit_floors.get(ticket, -1.0) < requested_profit_floor
                ):
                    breakeven_result = protect_demo_position_at_breakeven(
                        execution_settings,
                        position_ticket=ticket,
                        locked_profit_usd=requested_profit_floor,
                        mt5=mt5,
                        now=now,
                    )
                    DemoExecutionLedger(settings.demo_execution_db).record_cycle(
                        breakeven_result, now
                    )
                    audit.record_skip(
                        f"POSITION_BREAKEVEN_{breakeven_result.status}: {breakeven_result.reason}",
                        now,
                        position_direction,
                    )
                    if breakeven_result.status == "PROTECTED":
                        protected_profit_floors[ticket] = requested_profit_floor
                close_reason = None
                if settings.micro_scalper_active_exit_enabled:
                    if (
                        settings.micro_scalper_momentum_exit_enabled
                        and age >= settings.micro_scalper_momentum_exit_min_age_seconds
                        and reversal_confirmed
                    ):
                        close_reason = "MICRO_MOMENTUM_FAILURE"
                    elif (
                        settings.micro_scalper_legacy_profit_lock_enabled
                        and peak >= settings.micro_scalper_profit_lock_trigger_usd
                        and profit <= peak - settings.micro_scalper_profit_lock_retrace_usd
                    ):
                        close_reason = "MICRO_PROFIT_LOCK"
                    elif (
                        settings.micro_scalper_max_hold_exit_enabled
                        and age >= settings.micro_scalper_max_hold_seconds
                    ):
                        close_reason = "MICRO_MAX_HOLD"
                if close_reason is not None and ticket not in uncertain_closes:
                    close_result = close_demo_position(
                        execution_settings,
                        position_ticket=ticket,
                        reason=close_reason,
                        mt5=mt5,
                        now=now,
                    )
                    DemoExecutionLedger(settings.demo_execution_db).record_cycle(close_result, now)
                    audit.record_skip(
                        f"POSITION_EXIT_{close_result.status}: {close_result.reason}", now
                    )
                    if close_result.status == "UNCERTAIN":
                        uncertain_closes.add(ticket)
                    elif close_result.status == "CLOSED":
                        position_peaks.pop(ticket, None)
                        protected_profit_floors.pop(ticket, None)
                        reversal_started_at.pop(ticket, None)
                        closed_this_cycle = True
                        audit.reconcile(
                            mt5,
                            timestamp_offset_seconds=(settings.mt5_tick_timestamp_offset_seconds),
                        )
            open_tickets = {int(item.ticket) for item in managed_positions}
            position_peaks = {
                ticket: peak for ticket, peak in position_peaks.items() if ticket in open_tickets
            }
            protected_profit_floors = {
                ticket: floor
                for ticket, floor in protected_profit_floors.items()
                if ticket in open_tickets
            }
            reversal_started_at = {
                ticket: started
                for ticket, started in reversal_started_at.items()
                if ticket in open_tickets
            }
            if closed_this_cycle:
                last_attempt = now
                time.sleep(poll_seconds)
                continue
            if protection_failed:
                time.sleep(poll_seconds)
                continue
            minute_key = int(now.timestamp()) // 60
            if minute_key != last_context_second:
                m1_rates = mt5.copy_rates_from_pos(settings.symbol, mt5.TIMEFRAME_M1, 0, 100)
                # One UTC day for VWAP plus the forming bar. Keep other strategies' history fixed.
                session_rates = mt5.copy_rates_from_pos(settings.symbol, mt5.TIMEFRAME_M5, 0, 289)
                m5_rates = session_rates[-80:] if session_rates is not None else None
                context = (
                    closed_m1_context(
                        m1_rates,
                        now=now,
                        timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
                    )
                    if m1_rates is not None
                    else None
                )
                if settings.micro_scalper_shadow_strategies_enabled:
                    tick_value = float(info.trade_tick_value_loss or info.trade_tick_value)
                    stop_distance = price_distance_for_cash(
                        settings.micro_scalper_emergency_stop_usd,
                        volume=settings.demo_max_lot,
                        tick_size=float(info.trade_tick_size),
                        tick_value=tick_value,
                    )
                    target_distance = price_distance_for_cash(
                        settings.micro_scalper_target_usd,
                        volume=settings.demo_max_lot,
                        tick_size=float(info.trade_tick_size),
                        tick_value=float(info.trade_tick_value_profit or info.trade_tick_value),
                    )
                    ema20_stop_distance = price_distance_for_cash(
                        settings.micro_scalper_ema20_video_stop_usd,
                        volume=settings.demo_max_lot,
                        tick_size=float(info.trade_tick_size),
                        tick_value=tick_value,
                    )
                    ema20_target_distance = price_distance_for_cash(
                        settings.micro_scalper_ema20_video_target_usd,
                        volume=settings.demo_max_lot,
                        tick_size=float(info.trade_tick_size),
                        tick_value=float(info.trade_tick_value_profit or info.trade_tick_value),
                    )
                    has_position = bool(mt5.positions_get(symbol=settings.symbol) or ())
                    evaluations = [
                        m1_trend_pullback(
                            m1_rates,
                            now=now,
                            bid=float(raw_tick.bid),
                            ask=float(raw_tick.ask),
                            timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
                            stop_floor=stop_distance,
                            target_distance=target_distance,
                        ),
                        m1_m5_liquidity_sweep(
                            m1_rates,
                            m5_rates,
                            now=now,
                            bid=float(raw_tick.bid),
                            ask=float(raw_tick.ask),
                            timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
                            stop_buffer=float(info.point) * 10,
                            target_distance=target_distance,
                        ),
                        m5_ema_vwap_m1_pullback(
                            m1_rates,
                            session_rates,
                            now=now,
                            bid=float(raw_tick.bid),
                            ask=float(raw_tick.ask),
                            timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
                            stop_floor=stop_distance,
                            target_distance=target_distance,
                        ),
                    ]
                    if settings.micro_scalper_confirmed_reversal_shadow_enabled:
                        evaluations.append(
                            confirmed_micro_reversal(
                                m1_rates,
                                m5_rates,
                                signal,
                                now=now,
                                bid=float(raw_tick.bid),
                                ask=float(raw_tick.ask),
                                timestamp_offset_seconds=(
                                    settings.mt5_bar_timestamp_offset_seconds
                                ),
                                stop_buffer=float(info.point) * 10,
                                target_distance=target_distance,
                            )
                        )
                    if settings.micro_scalper_ema20_video_shadow_enabled:
                        evaluations.append(
                            m5_ema20_three_step(
                                m5_rates,
                                now=now,
                                bid=float(raw_tick.bid),
                                ask=float(raw_tick.ask),
                                timestamp_offset_seconds=(
                                    settings.mt5_bar_timestamp_offset_seconds
                                ),
                                stop_distance=ema20_stop_distance,
                                target_distance=ema20_target_distance,
                            )
                        )
                    for evaluation in evaluations:
                        audit.record_shadow_evaluation(
                            evaluation,
                            now=now,
                            has_open_position=has_position,
                            duplicate_seconds=settings.micro_scalper_shadow_duplicate_seconds,
                            price_tolerance=settings.micro_scalper_shadow_price_tolerance_usd,
                        )
                last_context_second = minute_key
            if settings.micro_scalper_shadow_strategies_enabled:
                shadow_signal = shadow_detector.add(current_tick)
                tick_value = float(info.trade_tick_value_loss or info.trade_tick_value)
                stop_distance = price_distance_for_cash(
                    settings.micro_scalper_emergency_stop_usd,
                    volume=settings.demo_max_lot,
                    tick_size=float(info.trade_tick_size),
                    tick_value=tick_value,
                )
                target_distance = price_distance_for_cash(
                    settings.micro_scalper_target_usd,
                    volume=settings.demo_max_lot,
                    tick_size=float(info.trade_tick_size),
                    tick_value=float(info.trade_tick_value_profit or info.trade_tick_value),
                )
                evaluation = fast_tick_momentum(
                    shadow_signal,
                    now=now,
                    bid=float(raw_tick.bid),
                    ask=float(raw_tick.ask),
                    detector_reason=shadow_detector.last_reason,
                    stop_distance=stop_distance,
                    target_distance=target_distance,
                )
                audit.record_shadow_evaluation(
                    evaluation,
                    now=now,
                    has_open_position=bool(mt5.positions_get(symbol=settings.symbol) or ()),
                    duplicate_seconds=settings.micro_scalper_shadow_duplicate_seconds,
                    price_tolerance=settings.micro_scalper_shadow_price_tolerance_usd,
                )
                if settings.micro_scalper_sell_extension_shadow_enabled:
                    sell_extension = sell_ema20_extension_filter_v1(
                        shadow_signal,
                        context=context or {},
                        now=now,
                        bid=float(raw_tick.bid),
                        ask=float(raw_tick.ask),
                        detector_reason=shadow_detector.last_reason,
                        stop_distance=stop_distance,
                        target_distance=target_distance,
                        maximum_extension_atr=(settings.micro_scalper_sell_extension_threshold_atr),
                    )
                    audit.record_shadow_evaluation(
                        sell_extension,
                        now=now,
                        has_open_position=bool(mt5.positions_get(symbol=settings.symbol) or ()),
                        duplicate_seconds=(settings.micro_scalper_shadow_duplicate_seconds),
                        price_tolerance=(settings.micro_scalper_shadow_price_tolerance_usd),
                    )
                if settings.micro_scalper_reverse_shadow_enabled:
                    reversed_evaluation = reversed_tick_momentum(
                        signal,
                        now=now,
                        bid=float(raw_tick.bid),
                        ask=float(raw_tick.ask),
                        detector_reason=detector.last_reason,
                        stop_distance=stop_distance,
                        target_distance=target_distance,
                    )
                    audit.record_shadow_evaluation(
                        reversed_evaluation,
                        now=now,
                        has_open_position=bool(mt5.positions_get(symbol=settings.symbol) or ()),
                        duplicate_seconds=(settings.micro_scalper_shadow_duplicate_seconds),
                        price_tolerance=(settings.micro_scalper_shadow_price_tolerance_usd),
                    )
                challenger = confirmed_buy_momentum_v2(
                    shadow_signal,
                    context_direction=str((context or {}).get("direction") or "UNKNOWN"),
                    now=now,
                    bid=float(raw_tick.bid),
                    ask=float(raw_tick.ask),
                    stop_distance=stop_distance,
                    target_distance=target_distance,
                    detector_reason=shadow_detector.last_reason,
                )
                audit.record_shadow_evaluation(
                    challenger,
                    now=now,
                    has_open_position=bool(mt5.positions_get(symbol=settings.symbol) or ()),
                    duplicate_seconds=settings.micro_scalper_shadow_duplicate_seconds,
                    price_tolerance=settings.micro_scalper_shadow_price_tolerance_usd,
                )
                if settings.micro_scalper_quality_v3_shadow_enabled:
                    quality_v3 = confirmed_momentum_v3(
                        shadow_signal,
                        context=context or {},
                        now=now,
                        bid=float(raw_tick.bid),
                        ask=float(raw_tick.ask),
                        stop_distance=stop_distance,
                        target_distance=target_distance,
                    )
                    audit.record_shadow_evaluation(
                        quality_v3,
                        now=now,
                        has_open_position=bool(mt5.positions_get(symbol=settings.symbol) or ()),
                        duplicate_seconds=(settings.micro_scalper_shadow_duplicate_seconds),
                        price_tolerance=(settings.micro_scalper_shadow_price_tolerance_usd),
                    )
                if settings.micro_scalper_quality_v4_shadow_enabled:
                    quality_v4 = confirmed_momentum_v4(
                        shadow_signal,
                        context=context or {},
                        now=now,
                        bid=float(raw_tick.bid),
                        ask=float(raw_tick.ask),
                        stop_distance=stop_distance,
                        target_distance=target_distance,
                    )
                    audit.record_shadow_evaluation(
                        quality_v4,
                        now=now,
                        has_open_position=bool(mt5.positions_get(symbol=settings.symbol) or ()),
                        duplicate_seconds=(settings.micro_scalper_shadow_duplicate_seconds),
                        price_tolerance=(settings.micro_scalper_shadow_price_tolerance_usd),
                    )
                if settings.micro_scalper_quality_v5_shadow_enabled:
                    quality_v5 = confirmed_momentum_v5(
                        shadow_signal,
                        context=context or {},
                        now=now,
                        bid=float(raw_tick.bid),
                        ask=float(raw_tick.ask),
                        stop_distance=stop_distance,
                        target_distance=target_distance,
                        detector_reason=shadow_detector.last_reason,
                    )
                    audit.record_shadow_evaluation(
                        quality_v5,
                        now=now,
                        has_open_position=bool(mt5.positions_get(symbol=settings.symbol) or ()),
                        duplicate_seconds=(settings.micro_scalper_shadow_duplicate_seconds),
                        price_tolerance=(settings.micro_scalper_shadow_price_tolerance_usd),
                    )
                audit.update_shadow_trades(
                    now=now,
                    bid=float(raw_tick.bid),
                    ask=float(raw_tick.ask),
                    volume=settings.demo_max_lot,
                    tick_size=float(info.trade_tick_size),
                    tick_value=float(info.trade_tick_value_profit or info.trade_tick_value),
                )
                audit.expire_shadow_candidates(now)
            if context is None:
                audit.record_skip("M1_CONTEXT_UNAVAILABLE", now)
                time.sleep(poll_seconds)
                continue
            if (
                float(context.get("age_seconds", math.inf))
                > settings.micro_scalper_max_m1_age_seconds
            ):
                audit.record_skip("M1_CONTEXT_STALE", now)
                time.sleep(poll_seconds)
                continue
            execution_signal = signal
            strategy_rejection: str | None = None
            if settings.micro_scalper_execution_strategy == "CONFIRMED_BUY_V2":
                tick_value = float(info.trade_tick_value_loss or info.trade_tick_value)
                challenger_stop_distance = price_distance_for_cash(
                    settings.micro_scalper_emergency_stop_usd,
                    volume=settings.demo_max_lot,
                    tick_size=float(info.trade_tick_size),
                    tick_value=tick_value,
                )
                challenger_target_distance = price_distance_for_cash(
                    settings.micro_scalper_target_usd,
                    volume=settings.demo_max_lot,
                    tick_size=float(info.trade_tick_size),
                    tick_value=float(info.trade_tick_value_profit or info.trade_tick_value),
                )
                execution_evaluation = confirmed_buy_momentum_v2(
                    confirmed_buy_signal,
                    context_direction=str(context.get("direction") or "UNKNOWN"),
                    now=now,
                    bid=float(raw_tick.bid),
                    ask=float(raw_tick.ask),
                    stop_distance=challenger_stop_distance,
                    target_distance=challenger_target_distance,
                    detector_reason=confirmed_buy_detector.last_reason,
                )
                if execution_evaluation["status"] != "QUALIFIED":
                    execution_signal = None
                    strategy_rejection = str(execution_evaluation["reason"])
                else:
                    execution_signal = confirmed_buy_signal
            cooled = (now - last_attempt).total_seconds() >= settings.micro_scalper_cooldown_seconds
            latest_stop = audit.latest_stop_closed_at() if execution_signal is not None else None
            stop_cooldown_remaining = (
                0.0
                if latest_stop is None
                else settings.micro_scalper_post_stop_cooldown_seconds
                - (now - latest_stop).total_seconds()
            )
            quality_rejection = (
                entry_quality_rejection(
                    execution_signal,
                    minimum_pressure=(
                        0.65
                        if settings.micro_scalper_execution_strategy == "CONFIRMED_BUY_V2"
                        else settings.micro_scalper_min_execution_pressure
                    ),
                    extreme_range_limit=settings.micro_scalper_extreme_range_limit,
                    reject_extreme=(settings.micro_scalper_extreme_range_rejection_enabled),
                    stop_cooldown_remaining=stop_cooldown_remaining,
                )
                if execution_signal is not None
                and settings.micro_scalper_entry_quality_filter_enabled
                else None
            )
            execution_direction = None
            if execution_signal is not None:
                execution_direction = execution_signal.direction
                if settings.micro_scalper_execution_strategy == "REVERSED":
                    execution_direction = "SELL" if execution_signal.direction == "BUY" else "BUY"
            if (
                execution_signal is not None
                and settings.micro_scalper_entry_quality_filter_enabled
                and is_extreme_range_entry(
                    execution_signal, settings.micro_scalper_extreme_range_limit
                )
            ):
                audit.record_quality_observation(
                    "ENTRY_NEAR_SHORT_TERM_EXTREME_WARNING",
                    now,
                    execution_direction or execution_signal.direction,
                )
            if execution_signal is None:
                rejection = strategy_rejection or detector.last_reason
                if rejection != "DUPLICATE_OR_OUT_OF_ORDER_TICK":
                    audit.record_skip(rejection, now)
            elif not cooled:
                audit.record_skip(
                    "COOLDOWN_ACTIVE", now, execution_direction or execution_signal.direction
                )
            elif quality_rejection is not None:
                audit.record_skip(
                    quality_rejection,
                    now,
                    execution_direction or execution_signal.direction,
                )
            elif (execution_direction == "BUY" and not buy_execution_enabled) or (
                execution_direction == "SELL" and not sell_execution_enabled
            ):
                audit.record_skip(
                    "DIRECTION_EXECUTION_PAUSED",
                    now,
                    execution_direction or execution_signal.direction,
                )
            else:
                assert execution_direction is not None
                # Neutral closed-M1 context may stand aside; a directly opposing
                # context blocks the tick signal. Agreement is useful but not universal.
                allowed_context = (
                    (execution_direction,)
                    if settings.micro_scalper_require_exact_m1_alignment
                    else (execution_direction, "NEUTRAL")
                )
                if context["direction"] not in allowed_context:
                    audit.record_skip(
                        "M1_CONTEXT_OPPOSES_EXECUTION_DIRECTION",
                        now,
                        execution_direction,
                    )
                    time.sleep(poll_seconds)
                    continue
                tick_value = float(info.trade_tick_value_loss or info.trade_tick_value)
                stop_distance = price_distance_for_cash(
                    settings.micro_scalper_emergency_stop_usd,
                    volume=settings.demo_max_lot,
                    tick_size=float(info.trade_tick_size),
                    tick_value=tick_value,
                )
                candidate = build_demo_candidate(
                    execution_signal,
                    bid=float(raw_tick.bid),
                    ask=float(raw_tick.ask),
                    stop_distance=stop_distance,
                    now=now,
                    execution_direction=execution_direction,
                    strategy_name=(
                        "reversed_tick_pressure_micro_scalper"
                        if settings.micro_scalper_execution_strategy == "REVERSED"
                        else (
                            "confirmed_buy_momentum_v2"
                            if settings.micro_scalper_execution_strategy == "CONFIRMED_BUY_V2"
                            else "tick_pressure_micro_scalper"
                        )
                    ),
                )
                attempted_at = datetime.now(UTC)
                execution = attempt_demo_execution(
                    execution_settings, [candidate], mt5=mt5, now=attempted_at
                )
                DemoExecutionLedger(settings.demo_execution_db).record_cycle(
                    execution, attempted_at
                )
                audit.record_attempt(
                    candidate,
                    execution,
                    quote_time=quote_time,
                    bid=float(raw_tick.bid),
                    ask=float(raw_tick.ask),
                    pressure=execution_signal.pressure,
                    price_move=execution_signal.price_move,
                    tick_samples=execution_signal.ticks,
                    context=context,
                )
                if execution.status != "FILLED":
                    audit.record_skip(
                        f"EXECUTION_{execution.status}: {execution.reason}",
                        now,
                        execution_direction,
                    )
                audit.reconcile(
                    mt5,
                    timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
                )
                if execution.status == "FILLED" and execution.ticket is not None:
                    positions = mt5.positions_get(ticket=execution.ticket) or ()
                    orders = mt5.history_orders_get(position=execution.ticket) or ()
                    attached = any(float(item.sl) > 0 for item in (*positions, *orders))
                    if not attached:
                        raise RuntimeError(
                            f"broker did not confirm protective SL for {execution.ticket}"
                        )
                print(
                    {
                        "timestamp": now.isoformat(),
                        "context": context,
                        "pressure": execution_signal.pressure,
                        "move": execution_signal.price_move,
                        **execution.to_dict(),
                    },
                    flush=True,
                )
                last_attempt = now
            if (now - last_heartbeat).total_seconds() >= 2:
                audit.reconcile(
                    mt5,
                    timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
                )
                m1_prediction = next_m1_estimate(
                    observation=prediction_window.observation,
                    context=context,
                    now=now,
                )
                audit.heartbeat(
                    now,
                    {
                        "symbol": settings.symbol,
                        "execution_strategy": settings.micro_scalper_execution_strategy,
                        "quote_time": quote_time.isoformat(),
                        "quote_age_seconds": quote_age,
                        "bid": float(raw_tick.bid),
                        "ask": float(raw_tick.ask),
                        "m1_context": context,
                        "detector_reason": (
                            confirmed_buy_detector.last_reason
                            if confirmed_buy_selected else detector.last_reason
                        ),
                        "next_m1_prediction": m1_prediction,
                        "buy_execution_enabled": buy_execution_enabled,
                        "sell_execution_enabled": sell_execution_enabled,
                        "configured_buy_execution_enabled": (
                            settings.micro_scalper_buy_execution_enabled
                        ),
                        "configured_sell_execution_enabled": (
                            settings.micro_scalper_sell_execution_enabled
                        ),
                        "direction_control_updated_at": direction_controls["updated_at"],
                        "direction_control_updated_by": direction_controls["updated_by"],
                        "require_exact_m1_alignment": (
                            settings.micro_scalper_require_exact_m1_alignment
                        ),
                        "active_exit_enabled": settings.micro_scalper_active_exit_enabled,
                        "profit_target_usd": settings.micro_scalper_target_usd,
                        "emergency_stop_usd": settings.micro_scalper_emergency_stop_usd,
                        "entry_quality_filter_enabled": (
                            settings.micro_scalper_entry_quality_filter_enabled
                        ),
                        "minimum_execution_pressure": (
                            settings.micro_scalper_min_execution_pressure
                        ),
                        "extreme_range_limit": settings.micro_scalper_extreme_range_limit,
                        "extreme_range_rejection_enabled": (
                            settings.micro_scalper_extreme_range_rejection_enabled
                        ),
                        "post_stop_cooldown_seconds": (
                            settings.micro_scalper_post_stop_cooldown_seconds
                        ),
                        "breakeven_protection_enabled": (
                            settings.micro_scalper_breakeven_protection_enabled
                        ),
                        "breakeven_trigger_usd": (settings.micro_scalper_breakeven_trigger_usd),
                        "profit_floor_enabled": settings.micro_scalper_profit_floor_enabled,
                        "profit_floor_trigger_usd": (
                            settings.micro_scalper_profit_floor_trigger_usd
                        ),
                        "profit_floor_lock_usd": (settings.micro_scalper_profit_floor_lock_usd),
                        "momentum_exit_enabled": (settings.micro_scalper_momentum_exit_enabled),
                        "momentum_exit_confirmation_seconds": (
                            settings.micro_scalper_momentum_exit_confirmation_seconds
                        ),
                        "momentum_exit_min_age_seconds": (
                            settings.micro_scalper_momentum_exit_min_age_seconds
                        ),
                        "legacy_profit_lock_enabled": (
                            settings.micro_scalper_legacy_profit_lock_enabled
                        ),
                        "profit_lock_trigger_usd": (settings.micro_scalper_profit_lock_trigger_usd),
                        "profit_lock_retrace_usd": (settings.micro_scalper_profit_lock_retrace_usd),
                        "maximum_hold_exit_enabled": (settings.micro_scalper_max_hold_exit_enabled),
                        "maximum_hold_seconds": settings.micro_scalper_max_hold_seconds,
                    },
                )
                last_heartbeat = now
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        console.print("Micro-scalper stopped.")
    finally:
        mt5.shutdown()


@app.command("rsi-demo-monitor")
def rsi_demo_monitor(
    poll_seconds: int = typer.Option(15, min=5, max=60),
    confirm_demo_only: bool = typer.Option(
        False, "--confirm-demo-only", help="Explicitly authorize RSI orders on XM DEMO"
    ),
) -> None:
    """Run protected RSI and explicitly enabled EMA entries on an allowlisted XM demo."""
    from goldbot.execution.demo import (
        DemoExecutionLedger,
        ExecutionResult,
        attempt_demo_execution,
    )
    from goldbot.execution.ema_demo import (
        EMA_CROSSOVER_DEMO_MAGIC,
        promote_ema_crossover_candidates,
    )
    from goldbot.execution.rsi_demo import (
        RSI_REVERSE_ATR_STRATEGY,
        RSI_REVERSE_M5_FIXED_STRATEGY,
        promote_fresh_rsi_candidates,
    )
    from goldbot.experimental.monitor import run_signal_cycle
    from goldbot.scalper.micro_audit import MicroScalperAuditLedger

    settings = Settings()
    if (
        not confirm_demo_only
        or not settings.demo_auto_execution_enabled
        or not settings.rsi_reversal_demo_enabled
        or not settings.rsi_reversal_research_enabled
    ):
        raise typer.BadParameter(
            "Enable protected demo execution plus RSI research/demo flags, then pass "
            "--confirm-demo-only"
        )
    if settings.demo_unprotected_test_mode:
        raise typer.BadParameter("RSI demo monitoring requires mandatory broker SL/TP")
    if settings.ema_crossover_demo_enabled and EMA_CROSSOVER_DEMO_MAGIC in (
        settings.demo_magic_number, settings.hedging_v1_magic_number,
    ):
        raise typer.BadParameter("EMA demo needs a distinct broker magic number")
    rsi_feed_settings = settings.model_copy(
        update={
            "experimental_phase2_feed_enabled": False,
            "experimental_phase5_feed_enabled": (
                settings.phase2_ema_crossover_enabled and settings.ema_crossover_demo_enabled
            ),
            "experimental_intraday_confirmation_enabled": False,
            "scalper_research_enabled": False,
            "scalper_m1_fast_research_enabled": False,
            "ict_smc_research_enabled": False,
            "fibonacci_engulfing_research_enabled": False,
            "phase1_shadow_tracking_enabled": False,
            "hedging_v1_enabled": False,
            # RSI(14), ATR and EMA50 need far fewer bars than the full research
            # suite. These bounded counts keep the 15-second monitor responsive.
            "m5_bars": 500,
            "m15_bars": 250,
            "h1_bars": 250,
            "h4_bars": 250,
        }
    )
    # The dedicated RSI and EMA strategies supply their own protective levels.
    execution_settings = settings.model_copy(update={"demo_fixed_profit_target_usd": None})
    ema_execution_settings = execution_settings.model_copy(
        update={
            "demo_magic_number": EMA_CROSSOVER_DEMO_MAGIC,
            "demo_max_lot": min(settings.demo_max_lot, 0.01),
            "demo_daily_loss_limit_enabled": True,
        }
    )
    audit = MicroScalperAuditLedger(settings.micro_scalper_audit_db)
    rsi_selector = (
        "M5_RSI_REVERSAL_REVERSED_FIXED_2TP_7SL" if settings.rsi_reverse_m5_fixed_demo_enabled
        else "M5_RSI_REVERSAL_REVERSED_ATR" if settings.rsi_reverse_atr_demo_enabled
        else "RSI_REVERSAL_REVERSED" if settings.rsi_reverse_demo_enabled
        else "RSI_REVERSAL_WITH_SWEEP_MSS_BUY"
    )
    console.print(
        "RSI(14) M5/M15 XM DEMO monitor started; fresh closed-candle crosses only."
    )
    try:
        while True:
            cycle_started = time.monotonic()
            now = datetime.now(UTC)
            try:
                result = run_signal_cycle(rsi_feed_settings)
                now = datetime.now(UTC)
                rsi_candidates = promote_fresh_rsi_candidates(
                    result["qualified"],
                    now=now,
                    max_age_seconds=settings.demo_max_signal_age_seconds,
                    allow_sweep_mss_buy=settings.rsi_sweep_mss_demo_enabled,
                    reverse_reversal=settings.rsi_reverse_demo_enabled,
                    reverse_atr_m5=(
                        settings.rsi_reverse_atr_demo_enabled
                        and not settings.rsi_reverse_m5_fixed_demo_enabled
                    ),
                    reverse_fixed_m5=settings.rsi_reverse_m5_fixed_demo_enabled,
                )
                if settings.rsi_reversed_m5_demo_only:
                    selected_strategy = (
                        RSI_REVERSE_M5_FIXED_STRATEGY if settings.rsi_reverse_m5_fixed_demo_enabled
                        else RSI_REVERSE_ATR_STRATEGY
                    )
                    rsi_candidates = [
                        item for item in rsi_candidates
                        if item["strategy_name"] == selected_strategy
                    ]
                ema_candidates = [] if settings.rsi_reversed_m5_demo_only else (
                    promote_ema_crossover_candidates(
                        result["ema_crosses"]
                        if settings.ema_crossover_demo_cross_only else result["qualified"],
                        now=now, settings=settings,
                    )
                )
                ledger = DemoExecutionLedger(settings.demo_execution_db)
                ema_status = "NO_FRESH_SIGNAL"
                ema_execution = None
                if ema_candidates:
                    ema_execution = attempt_demo_execution(
                        ema_execution_settings, ema_candidates, now=now,
                    )
                    ledger.record_cycle(ema_execution, now)
                    ema_status = ema_execution.status
                    AuditLog(settings.audit_log).append(
                        "ema_crossover_demo_execution_cycle", ema_execution.to_dict(),
                    )
                if ema_execution is not None and ema_status != "SKIPPED":
                    execution = ExecutionResult("SKIPPED", f"EMA evaluated first: {ema_status}")
                else:
                    execution = attempt_demo_execution(
                        execution_settings, rsi_candidates, now=datetime.now(UTC),
                    )
                ledger.record_cycle(execution, now)
                if execution.status != "FILLED":
                    audit.record_skip(
                        f"RSI_EXECUTION_{execution.status}: {execution.reason}", now
                    )
                audit.heartbeat(
                    now,
                    {
                        "symbol": settings.symbol,
                        "execution_strategy": rsi_selector,
                        "rsi_timeframes": ["M5", "M15"],
                        "rsi_rule": "RSI14 closed-candle recovery through 30/70",
                        "sweep_mss_buy_demo_enabled": settings.rsi_sweep_mss_demo_enabled,
                        "fresh_candidates": len(rsi_candidates),
                        "last_status": execution.status,
                        "last_reason": execution.reason,
                        "ticket": execution.ticket,
                        "mandatory_broker_protection": True,
                        "maximum_open_positions": settings.demo_max_open_positions,
                    },
                )
                payload = {
                    "signal_time": result["timestamp"],
                    "strategy": rsi_selector,
                    "rsi_reverse_demo_enabled": settings.rsi_reverse_demo_enabled,
                    "rsi_reverse_atr_demo_enabled": settings.rsi_reverse_atr_demo_enabled,
                    "rsi_reverse_m5_fixed_demo_enabled": settings.rsi_reverse_m5_fixed_demo_enabled,
                    "rsi_reversed_m5_demo_only": settings.rsi_reversed_m5_demo_only,
                    "fresh_rsi_candidates": len(rsi_candidates),
                    "ema_crossover_demo_enabled": (
                        rsi_feed_settings.experimental_phase5_feed_enabled
                    ),
                    "ema_crossover_demo_cross_only": settings.ema_crossover_demo_cross_only,
                    "fresh_ema_crossover_candidates": len(ema_candidates),
                    "ema_crossover_status": ema_status,
                    **execution.to_dict(),
                }
                AuditLog(settings.audit_log).append("rsi_demo_execution_cycle", payload)
                if rsi_candidates or ema_candidates or execution.status not in {"SKIPPED"}:
                    _show(payload)
            except Exception as exc:
                failure = ExecutionResult("ERROR", f"{type(exc).__name__}: {exc}")
                DemoExecutionLedger(settings.demo_execution_db).record_cycle(failure, now)
                audit.record_skip(f"RSI_MONITOR_ERROR: {failure.reason}", now)
                audit.heartbeat(
                    now,
                    {
                        "symbol": settings.symbol,
                        "execution_strategy": "RSI_REVERSAL",
                        "last_status": "ERROR",
                        "last_reason": failure.reason,
                        "mandatory_broker_protection": True,
                    },
                )
                _show(failure.to_dict())
            time.sleep(max(0.0, poll_seconds - (time.monotonic() - cycle_started)))
    except KeyboardInterrupt:
        console.print("RSI demo monitor stopped.")


@app.command("micro-scalper-sensitivity-study")
def micro_scalper_sensitivity_study(
    hours: int = typer.Option(6, min=2, max=48),
) -> None:
    """Run the requested 36-variant chronological tick study; never sends orders."""
    from goldbot.scalper.micro_replay import run_micro_sensitivity

    settings = Settings()
    end = datetime.now(UTC) - timedelta(seconds=2)
    start = end - timedelta(hours=hours)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        check = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect(account)
        if not check.allowed:
            raise RuntimeError("sensitivity study requires a verified demo connection")
        ticks = gateway.ticks(settings.symbol, start, end)
        m1 = gateway.bars(settings.symbol, Timeframe.M1, max(600, hours * 60 + 100))
        report = run_micro_sensitivity(
            ticks,
            m1,
            spec=gateway.symbol_spec(settings.symbol),
            volume=settings.demo_max_lot,
            minimum_ticks=settings.micro_scalper_min_ticks,
            cooldown_seconds=settings.micro_scalper_cooldown_seconds,
        )
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "READ_ONLY_RESEARCH",
        "symbol": settings.symbol,
        "requested_grid": {
            "pressure": [0.55, 0.58, 0.60, 0.62],
            "minimum_move_usd": [0.10, 0.14, 0.18],
            "window_seconds": [10, 15, 20],
        },
        **report,
    }
    report_dir = Path("data/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report_path = report_dir / f"micro_scalper_sensitivity_{stamp}.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _show({"report": str(report_path), **payload})


@app.command("demo-diagnose")
def demo_diagnose() -> None:
    """One-time MT5 demo readiness and setup diagnostics; NEVER place an order."""
    from goldbot.execution.demo import attempt_demo_execution
    from goldbot.experimental.monitor import run_signal_cycle

    settings = Settings()
    result = run_signal_cycle(settings)
    qualified = result["qualified"]
    from collections import Counter

    by_side = dict(Counter(item.get("direction", "UNKNOWN") for item in qualified))
    by_strategy = dict(Counter(item.get("strategy_name", "UNKNOWN") for item in qualified))
    execution = attempt_demo_execution(settings, qualified, dry_run=True)
    _show(
        {
            "mode": "DIAGNOSTIC_ONLY_NO_ORDER_SEND",
            "symbol": settings.symbol,
            "checked_at": result["timestamp"],
            "evaluated": result["evaluated"],
            "statuses": result["statuses"],
            "qualified_by_direction": by_side,
            "qualified_by_strategy": by_strategy,
            "top_rejections": dict(sorted(result["rejections"].items(), key=lambda x: -x[1])[:10]),
            "demo_execution": execution.to_dict(),
        }
    )
