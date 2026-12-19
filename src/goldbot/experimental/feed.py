from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from goldbot.analysis.scoring import direction_score
from goldbot.config import Settings
from goldbot.domain import Decision, Timeframe
from goldbot.experimental.fibonacci_engulfing import (
    SUPPORTED_TIMEFRAMES,
    latest_engulfing_fibonacci_setup,
)
from goldbot.experimental.ict_smc import IctSmcRouter, ict_smc_strategies
from goldbot.experimental.strategies import (
    EXIT_VARIANT_VERSION,
    M5_WEIGHTED_FIXED_VERSION,
    ConfirmedIntradayMomentumStrategy,
    ExitVariantIntradayMomentumStrategy,
    IntradayMomentumStrategy,
    M15M30MomentumConfluenceStrategy,
    RsiReversalStrategy,
    WeightedIntradayMomentumStrategy,
)
from goldbot.phase2.dataset import build_phase2_research_table
from goldbot.phase2.domain import (
    MarketRegime,
    StrategyCandidate,
    StructureEvent,
    StructureEventType,
)
from goldbot.phase2.router import StrategyRouter
from goldbot.phase2.strategies import default_strategies, primary_value
from goldbot.phase2.structure import active_events_at, detect_structure_events
from goldbot.phase5.evaluation import attach_intraday_state
from goldbot.phase5.router import ExperimentalM5Router
from goldbot.phase5.strategies import (
    EMACrossoverStrategy,
    M5LocalOpenRangeBreakoutStrategy,
    experimental_m5_strategies,
)
from goldbot.research.timeframe_study import build_primary_table
from goldbot.scalper.m1_confirmation import M1Confirmation, evaluate_m1_confirmation
from goldbot.scalper.m1_strategy import M1MicroMomentumStrategy
from goldbot.scalper.strategies import scalper_v2_strategies


@dataclass(frozen=True)
class FeedCandidate:
    event_id: str
    pipeline: str
    source_timeframe: str
    strategy_name: str
    strategy_version: str
    direction: str | None
    detection_timestamp: str
    entry: float | None
    stop_loss: float | None
    take_profit: float | None
    reward_risk: float | None
    market_regime: str
    qualification_status: str
    rejection_reasons: tuple[str, ...]
    expiry: str
    invalidation: tuple[str, ...]
    structure_event_ids: tuple[str, ...]
    signal_freshness_seconds: int
    risk_warnings: tuple[str, ...] = ()
    confirmation_status: str = "INDEPENDENT"
    related_strategy_names: tuple[str, ...] = ()
    setup_group_id: str | None = None
    first_qualified_timestamp: str | None = None
    execution_eligible: bool = True
    m1_confirmation_status: str = "NOT_REQUESTED"
    m1_confirmation_score: int | None = None
    m1_confirmation_timestamp: str | None = None
    m1_confirmation_reasons: tuple[str, ...] = ()
    virtual_breakeven_trigger_distance: float | None = None
    historical_signal: bool = False
    rsi_reversed_stop: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "pipeline": self.pipeline,
            "source_timeframe": self.source_timeframe,
            "strategy_name": self.strategy_name,
            "strategy_version": self.strategy_version,
            "direction": self.direction,
            "detection_timestamp": self.detection_timestamp,
            "entry": self.entry,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "reward_risk": self.reward_risk,
            "market_regime": self.market_regime,
            "signal_freshness_seconds": self.signal_freshness_seconds,
            "historical_signal": self.historical_signal,
            "rsi_reversed_stop": self.rsi_reversed_stop,
            "qualification_status": self.qualification_status,
            "rejection_reasons": list(self.rejection_reasons),
            "expiry": self.expiry,
            "invalidation": list(self.invalidation),
            "structure_event_ids": list(self.structure_event_ids),
            "risk_warnings": list(self.risk_warnings),
            "confirmation_status": self.confirmation_status,
            "related_strategy_names": list(self.related_strategy_names),
            "setup_group_id": self.setup_group_id,
            "first_qualified_timestamp": self.first_qualified_timestamp,
            "execution_eligible": self.execution_eligible,
            "m1_confirmation_status": self.m1_confirmation_status,
            "m1_confirmation_score": self.m1_confirmation_score,
            "m1_confirmation_timestamp": self.m1_confirmation_timestamp,
            "m1_confirmation_reasons": list(self.m1_confirmation_reasons),
            "virtual_breakeven_trigger_distance": self.virtual_breakeven_trigger_distance,
            "research_only": True,
            "orders_available": False,
        }


def _event_id(
    pipeline: str,
    timeframe: str,
    timestamp: pd.Timestamp,
    candidate: StrategyCandidate,
) -> str:
    # Structure-backed candidates retain the same identity while the source event remains active.
    pattern = ",".join(candidate.structure_event_ids) or timestamp.isoformat()
    value = "|".join(
        (
            pipeline,
            timeframe,
            candidate.strategy_id,
            candidate.direction.value if candidate.direction else "WATCH",
            pattern,
        )
    )
    if candidate.strategy_version == M5_WEIGHTED_FIXED_VERSION:
        value = f"{value}|{candidate.strategy_version}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def _serialize_candidate(
    candidate: StrategyCandidate,
    *,
    pipeline: str,
    timeframe: str,
    decision_time: pd.Timestamp,
    now: datetime,
    risk_warnings: tuple[str, ...] = (),
    execution_eligible: bool = True,
    m1_confirmation: M1Confirmation | None = None,
) -> FeedCandidate:
    bar_minutes = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "M15+M30": 15}.get(timeframe, 15)
    expiry = decision_time + pd.Timedelta(
        minutes=max(1, candidate.expected_holding_bars) * bar_minutes
    )
    status = "QUALIFIED" if candidate.accepted else "REJECTED"
    # An incomplete indicator pattern is a developing observation, not a trade.
    if candidate.direction is None and not candidate.accepted:
        status = "DEVELOPING"
    if expiry <= pd.Timestamp(now):
        status = "EXPIRED"
    return FeedCandidate(
        event_id=_event_id(pipeline, timeframe, decision_time, candidate),
        pipeline=pipeline,
        source_timeframe=timeframe,
        strategy_name=candidate.strategy_id,
        strategy_version=candidate.strategy_version,
        direction=candidate.direction.value if candidate.direction else None,
        detection_timestamp=decision_time.isoformat(),
        entry=candidate.entry,
        stop_loss=candidate.stop,
        take_profit=candidate.target,
        reward_risk=candidate.reward_risk,
        market_regime=candidate.regime.value,
        qualification_status=status,
        rejection_reasons=candidate.rejection_reasons,
        expiry=expiry.isoformat(),
        invalidation=candidate.invalidation_conditions,
        structure_event_ids=candidate.structure_event_ids,
        signal_freshness_seconds=max(0, int((pd.Timestamp(now) - decision_time).total_seconds())),
        risk_warnings=risk_warnings,
        execution_eligible=execution_eligible,
        m1_confirmation_status=(
            m1_confirmation.status if m1_confirmation is not None else "NOT_REQUESTED"
        ),
        m1_confirmation_score=(
            m1_confirmation.evidence_score if m1_confirmation is not None else None
        ),
        m1_confirmation_timestamp=(
            m1_confirmation.evaluated_at if m1_confirmation is not None else None
        ),
        m1_confirmation_reasons=(m1_confirmation.reasons if m1_confirmation is not None else ()),
    )


def _execution_gates(
    candidate: StrategyCandidate,
    row: pd.Series,
    settings: Settings,
    minimum_stop_distance: float,
) -> StrategyCandidate:
    reasons = list(candidate.rejection_reasons)
    spread = float(row["spread"])
    if not math.isfinite(spread) or spread > settings.max_spread_points:
        reasons.append("spread gate failed")
    if candidate.direction is not None:
        prices = (candidate.entry, candidate.stop, candidate.target)
        if any(value is None or not math.isfinite(float(value)) for value in prices):
            reasons.append("entry/stop/target proposal is not executable")
        else:
            assert candidate.entry is not None
            assert candidate.stop is not None
            assert candidate.target is not None
            risk = abs(candidate.entry - candidate.stop)
            geometry_ok = (
                candidate.direction == Decision.BUY
                and candidate.stop < candidate.entry < candidate.target
            ) or (
                candidate.direction == Decision.SELL
                and candidate.target < candidate.entry < candidate.stop
            )
            if not geometry_ok:
                reasons.append("stop/target geometry is invalid")
            if risk < minimum_stop_distance:
                reasons.append("broker minimum stop distance is not met")
            if candidate.reward_risk is None or (
                candidate.strategy_version not in {M5_WEIGHTED_FIXED_VERSION, EXIT_VARIANT_VERSION}
                and candidate.reward_risk < settings.min_reward_risk
            ):
                reasons.append("risk/reward gate failed")
    return replace(
        candidate,
        accepted=candidate.accepted and not reasons,
        rejection_reasons=tuple(dict.fromkeys(reasons)),
    )


def _risk_warnings(row: pd.Series, candidate: StrategyCandidate) -> tuple[str, ...]:
    if candidate.direction is None:
        return ()
    warnings: list[str] = []
    expected = 1 if candidate.direction == Decision.BUY else -1
    for timeframe in ("h1", "h4"):
        try:
            score = direction_score(row, timeframe)
        except (KeyError, TypeError, ValueError):
            warnings.append(f"{timeframe.upper()} confirmation is unavailable")
            continue
        if score != 0 and int(math.copysign(1, score)) != expected:
            warnings.append(
                f"{timeframe.upper()} direction disagrees with {candidate.direction.value}"
            )
    if candidate.target is not None:
        level_name = (
            "m15_prior_resistance_20"
            if candidate.direction == Decision.BUY
            else "m15_prior_support_20"
        )
        level = float(row.get(level_name, math.nan))
        obstructed = (
            candidate.direction == Decision.BUY
            and math.isfinite(level)
            and level < candidate.target
        ) or (
            candidate.direction == Decision.SELL
            and math.isfinite(level)
            and level > candidate.target
        )
        if obstructed:
            warnings.append("nearby primary-timeframe support/resistance is before the target")
    return tuple(warnings)


class ExperimentalSignalStore:
    """Append-only, read-only-to-market journal with event-id deduplication."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experimental_signals (
                    event_id TEXT PRIMARY KEY,
                    detection_timestamp TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    seen_count INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            columns = {
                str(row[1]) for row in connection.execute("PRAGMA table_info(experimental_signals)")
            }
            if "first_qualified_at" not in columns:
                connection.execute(
                    "ALTER TABLE experimental_signals ADD COLUMN first_qualified_at TEXT"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS phase1_observations (
                    observation_id TEXT PRIMARY KEY,
                    decision_timestamp TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    blockers_json TEXT NOT NULL
                )
                """
            )

    def record(
        self, candidates: tuple[FeedCandidate, ...], now: datetime
    ) -> tuple[FeedCandidate, ...]:
        seen_at = now.astimezone(UTC).isoformat()
        hydrated: list[FeedCandidate] = []
        with self._connect() as connection:
            for candidate in candidates:
                payload = json.dumps(candidate.to_dict(), sort_keys=True)
                first_qualified = candidate.first_qualified_timestamp
                if first_qualified is None and candidate.qualification_status == "QUALIFIED":
                    first_qualified = candidate.detection_timestamp
                connection.execute(
                    """
                    INSERT INTO experimental_signals (
                        event_id, detection_timestamp, payload_json, first_seen_at,
                        last_seen_at, first_qualified_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        last_seen_at = excluded.last_seen_at,
                        first_qualified_at = COALESCE(
                            experimental_signals.first_qualified_at,
                            excluded.first_qualified_at
                        ),
                        seen_count = experimental_signals.seen_count + 1
                    """,
                    (
                        candidate.event_id,
                        candidate.detection_timestamp,
                        payload,
                        seen_at,
                        seen_at,
                        first_qualified,
                    ),
                )
                stored = connection.execute(
                    "SELECT first_qualified_at FROM experimental_signals WHERE event_id = ?",
                    (candidate.event_id,),
                ).fetchone()
                hydrated.append(
                    replace(
                        candidate,
                        first_qualified_timestamp=(
                            str(stored[0]) if stored and stored[0] else None
                        ),
                    )
                )
        return tuple(hydrated)

    def record_phase1(
        self, decision_timestamp: str, decision: str, blockers: tuple[str, ...]
    ) -> None:
        observation_id = hashlib.sha256(decision_timestamp.encode("utf-8")).hexdigest()[:24]
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO phase1_observations (
                    observation_id, decision_timestamp, decision, blockers_json
                ) VALUES (?, ?, ?, ?)
                """,
                (observation_id, decision_timestamp, decision, json.dumps(blockers)),
            )

    def latest_m1_research_candle(self, since: datetime) -> pd.Timestamp | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT MAX(detection_timestamp)
                FROM experimental_signals
                WHERE detection_timestamp >= ?
                    AND json_extract(payload_json, '$.pipeline') = 'SCALPER_M1_FAST_SHADOW'
                """,
                (since.astimezone(UTC).isoformat(),),
            ).fetchone()
        return pd.Timestamp(row[0]) if row and row[0] else None

    def dashboard_candidates(
        self, *, setups_since: datetime, watchlist_since: datetime, limit: int,
    ) -> list[dict[str, Any]]:
        """Rank separate setup and watchlist slots by their latest evaluated candle."""
        setup_start = setups_since.astimezone(UTC).isoformat()
        watchlist_start = watchlist_since.astimezone(UTC).isoformat()
        earliest = min(setup_start, watchlist_start)
        with self._connect() as connection:
            rows = connection.execute(
                """
                WITH candidates AS (
                    SELECT event_id, payload_json, first_qualified_at,
                        COALESCE(
                            json_extract(payload_json, '$.detection_timestamp'),
                            detection_timestamp
                        ) AS evaluated_at,
                        CASE WHEN json_extract(payload_json, '$.direction') IN ('BUY', 'SELL')
                            AND (
                                first_qualified_at IS NOT NULL OR
                                json_extract(payload_json, '$.qualification_status')
                                    IN ('QUALIFIED', 'INVALIDATED')
                            )
                        THEN 1 ELSE 0 END AS setup
                    FROM experimental_signals
                    WHERE detection_timestamp >= ? OR last_seen_at >= ?
                ), ranked AS (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY setup ORDER BY evaluated_at DESC, event_id
                    ) AS display_rank
                    FROM candidates
                    WHERE (setup = 1 AND evaluated_at >= ?)
                        OR (setup = 0 AND evaluated_at >= ?)
                )
                SELECT payload_json, first_qualified_at
                FROM ranked
                WHERE display_rank <= ?
                ORDER BY evaluated_at DESC, event_id
                """,
                (earliest, earliest, setup_start, watchlist_start, limit),
            ).fetchall()
        result = []
        for payload, first_qualified in rows:
            candidate = json.loads(payload)
            if first_qualified:
                candidate["first_qualified_timestamp"] = first_qualified
            result.append(candidate)
        return result

    def summary(self, start: datetime, *, limit: int) -> dict[str, Any]:
        start_text = start.astimezone(UTC).isoformat()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT payload_json, seen_count FROM experimental_signals
                WHERE detection_timestamp >= ? ORDER BY detection_timestamp DESC
                """,
                (start_text,),
            ).fetchall()
            phase1_rows = connection.execute(
                """
                SELECT decision, blockers_json FROM phase1_observations
                WHERE decision_timestamp >= ?
                """,
                (start_text,),
            ).fetchall()
        payloads = [json.loads(str(row[0])) for row in rows]
        status = Counter(str(item["qualification_status"]) for item in payloads)
        gates: Counter[str] = Counter()
        for item in payloads:
            gates.update(str(reason) for reason in item["rejection_reasons"])
        phase1_gates: Counter[str] = Counter()
        phase1_decisions: Counter[str] = Counter()
        for decision, blockers in phase1_rows:
            phase1_decisions[str(decision)] += 1
            phase1_gates.update(str(reason) for reason in json.loads(str(blockers)))
        recent = [
            item for item in payloads if item.get("pipeline") != "FIBONACCI_ENGULFING_SHADOW"
        ][:limit]
        latest_fibonacci: dict[str, dict[str, Any]] = {}
        for item in payloads:
            if item.get("pipeline") != "FIBONACCI_ENGULFING_SHADOW":
                continue
            timeframe = str(item.get("source_timeframe"))
            existing = latest_fibonacci.get(timeframe)
            candidate_key = (
                str(item.get("strategy_version") or ""),
                str(item.get("detection_timestamp") or ""),
            )
            existing_key = (
                (
                    str(existing.get("strategy_version") or ""),
                    str(existing.get("detection_timestamp") or ""),
                )
                if existing is not None
                else ("", "")
            )
            if existing is None or candidate_key > existing_key:
                latest_fibonacci[timeframe] = item
        recent.extend(latest_fibonacci.values())
        return {
            "detected": len(payloads),
            "accepted": status["QUALIFIED"],
            "rejected": status["REJECTED"],
            "developing": status["DEVELOPING"],
            "independent_qualified": sum(
                item["qualification_status"] == "QUALIFIED"
                and item.get("confirmation_status") == "INDEPENDENT"
                for item in payloads
            ),
            "confirmed_qualified": sum(
                item["qualification_status"] == "QUALIFIED"
                and item.get("confirmation_status") == "CONFIRMED"
                for item in payloads
            ),
            "expired": status["EXPIRED"],
            "duplicate_suppressed": sum(int(row[1]) > 1 for row in rows),
            "rejection_counts_by_gate": dict(gates.most_common()),
            "phase1_observations": sum(phase1_decisions.values()),
            "phase1_decisions": dict(phase1_decisions),
            "phase1_rejection_counts_by_gate": dict(phase1_gates.most_common()),
            "recent": recent,
        }

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)


def _interesting(candidate: StrategyCandidate) -> bool:
    # Every evaluated strategy is journaled; an incomplete pattern is DEVELOPING,
    # never a trade. Avoid silently hiding rejected strategy evaluations.
    return True


def _recent_rsi_reversal_evaluations(
    table: pd.DataFrame,
    strategy: RsiReversalStrategy,
    *,
    maximum_pairs: int,
) -> tuple[tuple[pd.Series, StrategyCandidate], ...]:
    """Return causal RSI crosses plus the latest observation.

    Every evaluation uses exactly two adjacent, already-closed rows. Historical
    non-signals are omitted to avoid dashboard noise, while historical crosses
    are retained so a monitor restart cannot silently skip them. The caller's
    stable candle-based event ID makes repeated catch-up scans idempotent.
    """
    if maximum_pairs < 1:
        raise ValueError("maximum_pairs must be positive")
    if len(table) < 2:
        return ()
    start = max(1, len(table) - maximum_pairs)
    latest = len(table) - 1
    evaluations: list[tuple[pd.Series, StrategyCandidate]] = []
    for index in range(start, len(table)):
        previous = table.iloc[index - 1]
        current = table.iloc[index]
        candidate = strategy.evaluate_pair(
            previous,
            current,
            MarketRegime(str(current["market_regime"])),
        )
        if candidate.direction is not None or index == latest:
            evaluations.append((current, candidate))
    return tuple(evaluations)


def _rsi_sweep_mss_buy_candidate(
    candidate: StrategyCandidate,
    events: tuple[StructureEvent, ...],
) -> StrategyCandidate | None:
    """Wrap an M5 RSI BUY with causal sweep/MSS confirmation for shadow research."""
    if candidate.direction == Decision.SELL:
        return None
    strategy_id = "m5_rsi14_sweep_mss_buy_shadow"
    version = "0.1.0-shadow"
    if candidate.direction is None:
        return replace(candidate, strategy_id=strategy_id, strategy_version=version)
    matching = tuple(
        event
        for event in events
        if event.direction == Decision.BUY
        and event.event_type
        in {StructureEventType.LIQUIDITY_SWEEP, StructureEventType.CHOCH}
    )
    if not matching:
        return replace(
            candidate,
            strategy_id=strategy_id,
            strategy_version=version,
            eligible=False,
            accepted=False,
            rejection_reasons=candidate.rejection_reasons
            + ("no active same-direction M5 liquidity sweep or CHOCH",),
            structure_event_ids=(),
        )
    return replace(
        candidate,
        strategy_id=strategy_id,
        strategy_version=version,
        structure_event_ids=tuple(event.event_id for event in matching),
    )


def _annotate_confirmation(candidates: tuple[FeedCandidate, ...]) -> tuple[FeedCandidate, ...]:
    """Annotate independent strategies on the same UTC M15 window.

    Confirmation is display metadata only. Two observations from the same
    strategy never confirm one another; rejected, expired, and developing
    candidates cannot confirm a qualified setup. Different directions are
    never grouped. This does not suppress candidates or approve trades.
    """
    groups: dict[tuple[str, str], list[FeedCandidate]] = {}
    for candidate in candidates:
        if (
            candidate.historical_signal
            or candidate.qualification_status != "QUALIFIED"
            or candidate.direction not in ("BUY", "SELL")
        ):
            continue
        prices = (candidate.entry, candidate.stop_loss, candidate.take_profit)
        if any(value is None or not math.isfinite(value) for value in prices):
            continue
        stamp = pd.Timestamp(candidate.detection_timestamp)
        if pd.isna(stamp):
            continue
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        key = (stamp.floor("15min").isoformat(), candidate.direction)
        groups.setdefault(key, []).append(candidate)

    result: list[FeedCandidate] = []
    for candidate in candidates:
        if candidate.qualification_status != "QUALIFIED" or candidate.direction not in {
            "BUY",
            "SELL",
        }:
            result.append(candidate)
            continue
        stamp = pd.Timestamp(candidate.detection_timestamp)
        if pd.isna(stamp):
            result.append(candidate)
            continue
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        key = (stamp.floor("15min").isoformat(), candidate.direction)
        peers = groups.get(key, ())
        if not any(peer.event_id == candidate.event_id for peer in peers):
            result.append(candidate)
            continue
        names = tuple(
            sorted(
                {
                    peer.strategy_name
                    for peer in peers
                    if peer.event_id != candidate.event_id
                    and peer.strategy_name != candidate.strategy_name
                }
            )
        )
        # No group identity for a standalone candidate: it is not a duplicate.
        group_id = hashlib.sha256("|".join(key).encode("utf-8")).hexdigest()[:16] if names else None
        result.append(
            replace(
                candidate,
                confirmation_status="CONFIRMED" if names else "INDEPENDENT",
                related_strategy_names=names,
                setup_group_id=group_id,
            )
        )
    return tuple(result)


def build_experimental_feed(
    bars: dict[Timeframe, pd.DataFrame],
    settings: Settings,
    *,
    now: datetime,
    minimum_stop_distance: float = 0.0,
    last_m1_research_candle: pd.Timestamp | None = None,
    ema_shadow_cross_only: bool = False,
) -> tuple[FeedCandidate, ...]:
    if not settings.experimental_signal_feed_enabled:
        return ()
    collected: list[FeedCandidate] = []
    as_of = pd.Timestamp(now)
    if settings.experimental_phase2_feed_enabled:
        m15 = build_primary_table(bars, Timeframe.M15, as_of=as_of)
        phase2 = build_phase2_research_table(
            m15,
            bars,
            pivot_radius=settings.phase2_pivot_radius,
            event_expiry_bars=settings.phase2_event_expiry_bars,
            regime_persistence=settings.phase2_regime_persistence,
        )
        row = phase2.iloc[-1]
        events_value = row.get("structure_events", ())
        events = events_value if isinstance(events_value, tuple) else ()
        regime = MarketRegime(str(row["market_regime"]))
        routed = StrategyRouter(
            default_strategies(settings.min_reward_risk),
            max_spread_points=settings.max_spread_points,
            minimum_reward_risk=settings.min_reward_risk,
        ).route(row, regime, events)
        decision_time = pd.Timestamp(row["decision_time"])
        collected.extend(
            _serialize_candidate(
                checked,
                pipeline="PHASE2_M15",
                timeframe="M15",
                decision_time=decision_time,
                now=now,
                risk_warnings=_risk_warnings(row, checked),
            )
            for candidate in routed.candidates
            if _interesting(candidate)
            for checked in (_execution_gates(candidate, row, settings, minimum_stop_distance),)
        )
    if settings.experimental_phase5_feed_enabled:
        raw_ema = (
            ema_shadow_cross_only and settings.phase2_ema_crossover_enabled
            and not settings.ema_crossover_demo_enabled
        )
        m5 = attach_intraday_state(build_primary_table(bars, Timeframe.M5, as_of=as_of))
        row = m5.iloc[-1]
        m1_row = None
        if settings.scalper_m1_confirmation_enabled:
            if Timeframe.M1 not in bars:
                raise ValueError("M1 confirmation is enabled but native M1 bars are unavailable")
            m1_row = build_primary_table(bars, Timeframe.M1, as_of=as_of).iloc[-1]
        regime = MarketRegime(str(row["market_regime"]))
        routed = ExperimentalM5Router(
            experimental_m5_strategies(
                settings.min_reward_risk,
                include_ema_crossover=settings.phase2_ema_crossover_enabled and not raw_ema,
            ),
            max_spread_points=settings.max_spread_points,
            minimum_reward_risk=settings.min_reward_risk,
        ).route(row, regime, ())
        decision_time = pd.Timestamp(row["decision_time"])
        if raw_ema:
            ema = EMACrossoverStrategy(settings.min_reward_risk, shadow_cross_only=True)
            checked = _execution_gates(
                ema.evaluate(row, regime, ()), row, settings, minimum_stop_distance,
            )
            collected.append(_serialize_candidate(
                checked, pipeline="PHASE5_M5", timeframe="M5", decision_time=decision_time,
                now=now, execution_eligible=False,
            ))
        for candidate in routed.candidates:
            if not _interesting(candidate):
                continue
            checked = _execution_gates(candidate, row, settings, minimum_stop_distance)
            confirmation = (
                evaluate_m1_confirmation(m1_row, checked.direction)
                if m1_row is not None and checked.direction is not None
                else None
            )
            warnings = list(_risk_warnings(row, checked))
            if confirmation is not None and confirmation.status != "CONFIRMED":
                warnings.append(f"M1 entry confirmation is {confirmation.status.lower()}")
            collected.append(
                _serialize_candidate(
                    checked,
                    pipeline="PHASE5_M5",
                    timeframe="M5",
                    decision_time=decision_time,
                    now=now,
                    risk_warnings=tuple(warnings),
                    execution_eligible=(
                        checked.strategy_id != EMACrossoverStrategy.strategy_id
                        and (confirmation is None or confirmation.status == "CONFIRMED")
                    ),
                    m1_confirmation=confirmation,
                )
            )
    if settings.scalper_research_enabled:
        m5 = attach_intraday_state(build_primary_table(bars, Timeframe.M5, as_of=as_of))
        row = m5.iloc[-1]
        m1_row = None
        if settings.scalper_m1_confirmation_enabled:
            if Timeframe.M1 not in bars:
                raise ValueError("M1 confirmation is enabled but native M1 bars are unavailable")
            m1_row = build_primary_table(bars, Timeframe.M1, as_of=as_of).iloc[-1]
        routed = ExperimentalM5Router(
            scalper_v2_strategies(settings.min_reward_risk),
            max_spread_points=settings.max_spread_points,
            minimum_reward_risk=settings.min_reward_risk,
        ).route(row, MarketRegime(str(row["market_regime"])), ())
        decision_time = pd.Timestamp(row["decision_time"])
        for candidate in routed.candidates:
            if not _interesting(candidate):
                continue
            checked = _execution_gates(candidate, row, settings, minimum_stop_distance)
            confirmation = (
                evaluate_m1_confirmation(m1_row, checked.direction)
                if m1_row is not None and checked.direction is not None
                else None
            )
            warnings = list(_risk_warnings(row, checked))
            if confirmation is not None and confirmation.status != "CONFIRMED":
                warnings.append(f"M1 entry confirmation is {confirmation.status.lower()}")
            collected.append(
                _serialize_candidate(
                    checked,
                    pipeline="SCALPER_M5_V2_SHADOW",
                    timeframe="M5",
                    decision_time=decision_time,
                    now=now,
                    risk_warnings=tuple(warnings),
                    # New strategy versions are never eligible for broker execution
                    # until independent evidence supports an explicit promotion step.
                    execution_eligible=False,
                    m1_confirmation=confirmation,
                )
            )
    if settings.scalper_m1_fast_research_enabled:
        if Timeframe.M1 not in bars:
            raise ValueError("M1 fast research requires native M1 bars")
        m1 = attach_intraday_state(build_primary_table(bars, Timeframe.M1, as_of=as_of))
        recent_rows = m1.iloc[-1:]
        if last_m1_research_candle is not None:
            missed = m1.iloc[:-1]
            missed = missed[missed["decision_time"] > last_m1_research_candle]
            recent_rows = pd.concat([missed, recent_rows])
        latest_stamp = pd.Timestamp(m1.iloc[-1]["decision_time"])
        m1_strategy = M1MicroMomentumStrategy(settings.min_reward_risk)
        for _, row in recent_rows.iterrows():
            stamp = pd.Timestamp(row["decision_time"])
            candidate = m1_strategy.evaluate(row, MarketRegime(str(row["market_regime"])), ())
            checked = _execution_gates(candidate, row, settings, minimum_stop_distance)
            observation = _serialize_candidate(
                checked,
                pipeline="SCALPER_M1_FAST_SHADOW",
                timeframe="M1",
                decision_time=stamp,
                now=now,
                risk_warnings=_risk_warnings(row, checked),
                execution_eligible=False,
            )
            if stamp < latest_stamp:
                observation = replace(
                    observation,
                    historical_signal=True,
                    first_qualified_timestamp=stamp.isoformat() if checked.accepted else None,
                )
            collected.append(observation)
    if settings.experimental_intraday_confirmation_enabled:
        m15_table = build_primary_table(bars, Timeframe.M15, as_of=as_of)
        m30_table = build_primary_table(bars, "M30", as_of=as_of)
        m15_row, m30_row = m15_table.iloc[-1], m30_table.iloc[-1]
        for timeframe, row in (("M15", m15_row), ("M30", m30_row)):
            regime = MarketRegime(str(row["market_regime"]))
            candidate = IntradayMomentumStrategy(timeframe, settings.min_reward_risk).evaluate(
                row, regime, ()
            )
            checked = _execution_gates(candidate, row, settings, minimum_stop_distance)
            # Record the closed-candle evaluation even when momentum is incomplete.
            # This is a REJECTED research observation, never an approved trade.
            collected.append(
                _serialize_candidate(
                    checked,
                    pipeline="INTRADAY_OPTIONAL_H1",
                    timeframe=timeframe,
                    decision_time=pd.Timestamp(row["decision_time"]),
                    now=now,
                    risk_warnings=_risk_warnings(row, checked),
                )
            )
        confluence = M15M30MomentumConfluenceStrategy(settings.min_reward_risk).evaluate_pair(
            m15_row,
            m30_row,
            MarketRegime(str(m15_row["market_regime"])),
        )
        checked = _execution_gates(confluence, m15_row, settings, minimum_stop_distance)
        # Include failed confluence observations for transparent rejection reporting.
        collected.append(
            _serialize_candidate(
                checked,
                pipeline="INTRADAY_OPTIONAL_H1",
                timeframe="M15+M30",
                decision_time=pd.Timestamp(m15_row["decision_time"]),
                now=now,
                risk_warnings=_risk_warnings(m15_row, checked),
            )
        )
    # Separate research pipeline: weighted indicators do not modify strict strategies.
    # Each timeframe is evaluated independently using its own closed candles.
    if settings.experimental_intraday_confirmation_enabled:
        for timeframe in ("M5", "M15", "M30"):
            table = build_primary_table(bars, timeframe, as_of=as_of)
            row = table.iloc[-1]
            regime = MarketRegime(str(row["market_regime"]))
            candidate = WeightedIntradayMomentumStrategy(
                timeframe, settings.min_reward_risk, fixed_m5_exits=True,
            ).evaluate(row, regime, ())
            checked = _execution_gates(candidate, row, settings, minimum_stop_distance)
            collected.append(
                _serialize_candidate(
                    checked,
                    pipeline="WEIGHTED_RESEARCH",
                    timeframe=timeframe,
                    decision_time=pd.Timestamp(row["decision_time"]),
                    now=now,
                    risk_warnings=_risk_warnings(row, checked),
                    # Weighted scoring is a diagnostic challenger and has no
                    # independent promotion evidence for broker execution.
                    execution_eligible=False,
                )
            )
    if settings.experimental_momentum_variants_enabled:
        variant_table = build_primary_table(bars, Timeframe.M15, as_of=as_of)
        variant_row = variant_table.iloc[-1]
        previous_row = variant_table.iloc[-2] if len(variant_table) > 1 else None
        for session_only in (False, True):
            variant = ConfirmedIntradayMomentumStrategy(
                "M15", settings.min_reward_risk, session_only=session_only,
            )
            candidate = variant.evaluate_confirmed(
                variant_row, previous_row, MarketRegime(str(variant_row["market_regime"])),
            )
            if candidate.direction is None:
                continue
            checked = _execution_gates(candidate, variant_row, settings, minimum_stop_distance)
            collected.append(
                _serialize_candidate(
                    checked,
                    pipeline="INTRADAY_CONFIRMED_RESEARCH",
                    timeframe="M15",
                    decision_time=pd.Timestamp(variant_row["decision_time"]),
                    now=now,
                    risk_warnings=_risk_warnings(variant_row, checked),
                    # Challenger with no promotion evidence: never broker-eligible.
                    execution_eligible=False,
                )
            )
    if settings.experimental_momentum_variants_enabled:
        m30_row = build_primary_table(bars, "M30", as_of=as_of).iloc[-1]
        for variant in ("target075", "trail"):
            exit_candidate = ExitVariantIntradayMomentumStrategy("M30", variant).evaluate(
                m30_row, MarketRegime(str(m30_row["market_regime"])), (),
            )
            if exit_candidate.direction is None:
                continue
            checked = _execution_gates(exit_candidate, m30_row, settings, minimum_stop_distance)
            collected.append(
                _serialize_candidate(
                    checked,
                    pipeline="INTRADAY_EXIT_VARIANT_RESEARCH",
                    timeframe="M30",
                    decision_time=pd.Timestamp(m30_row["decision_time"]),
                    now=now,
                    risk_warnings=_risk_warnings(m30_row, checked),
                    execution_eligible=False,
                )
            )
    if settings.experimental_orb_local_open_enabled:
        orb_row = attach_intraday_state(
            build_primary_table(bars, Timeframe.M5, as_of=as_of)
        ).iloc[-1]
        orb_candidate = M5LocalOpenRangeBreakoutStrategy(settings.min_reward_risk).evaluate(
            orb_row, MarketRegime(str(orb_row["market_regime"])), (),
        )
        if orb_candidate.direction is not None:
            checked = _execution_gates(orb_candidate, orb_row, settings, minimum_stop_distance)
            collected.append(
                _serialize_candidate(
                    checked,
                    pipeline="PHASE5_M5_LOCAL_OPEN_RESEARCH",
                    timeframe="M5",
                    decision_time=pd.Timestamp(orb_row["decision_time"]),
                    now=now,
                    risk_warnings=_risk_warnings(orb_row, checked),
                    execution_eligible=False,
                )
            )
    if settings.rsi_reversal_research_enabled:
        m5_structure_events = (
            detect_structure_events(
                bars[Timeframe.M5],
                Timeframe.M5,
                pivot_radius=settings.phase2_pivot_radius,
                expiry_bars=settings.phase2_event_expiry_bars,
            )
            if settings.rsi_sweep_mss_research_enabled
            else ()
        )
        for timeframe in ("M5", "M15"):
            table = build_primary_table(bars, timeframe, as_of=as_of)
            strategy = RsiReversalStrategy(
                timeframe,
                settings.min_reward_risk,
                require_ema_trend=settings.rsi_reversal_require_ema_trend,
            )
            timeframe_minutes = 5 if timeframe == "M5" else 15
            maximum_pairs = max(
                1,
                settings.rsi_reversal_backfill_hours * 60 // timeframe_minutes,
            )
            for current, candidate in _recent_rsi_reversal_evaluations(
                table,
                strategy,
                maximum_pairs=maximum_pairs,
            ):
                checked = _execution_gates(
                    candidate, current, settings, minimum_stop_distance
                )
                reversed_stop = None
                if (
                    settings.rsi_reverse_atr_demo_enabled and timeframe == "M5"
                    and checked.accepted and checked.entry is not None
                ):
                    atr_distance = strategy.stop_atr * primary_value(current, "atr_14")
                    if checked.direction == Decision.BUY:
                        reversed_stop = max(
                            checked.entry + atr_distance, primary_value(current, "swing_high_5"),
                        )
                    else:
                        reversed_stop = min(
                            checked.entry - atr_distance, primary_value(current, "swing_low_5"),
                        )
                collected.append(
                    replace(
                        _serialize_candidate(
                            checked,
                            pipeline="RSI_REVERSAL_SHADOW",
                            timeframe=timeframe,
                            decision_time=pd.Timestamp(current["decision_time"]),
                            now=now,
                            risk_warnings=_risk_warnings(current, checked),
                            execution_eligible=False,
                        ),
                        rsi_reversed_stop=reversed_stop,
                    )
                )
                if timeframe == "M5" and settings.rsi_sweep_mss_research_enabled:
                    decision_time = pd.Timestamp(current["decision_time"])
                    active = active_events_at(
                        m5_structure_events,
                        decision_time,
                        timeframe=Timeframe.M5,
                    )
                    shadow = _rsi_sweep_mss_buy_candidate(candidate, active)
                    if shadow is not None:
                        shadow_checked = _execution_gates(
                            shadow, current, settings, minimum_stop_distance
                        )
                        collected.append(
                            _serialize_candidate(
                                shadow_checked,
                                pipeline="RSI_SWEEP_MSS_M5_BUY_SHADOW",
                                timeframe="M5",
                                decision_time=decision_time,
                                now=now,
                                risk_warnings=_risk_warnings(current, shadow_checked),
                                execution_eligible=False,
                            )
                        )
    if settings.ict_smc_research_enabled:
        ict_table = build_phase2_research_table(
            build_primary_table(bars, Timeframe.M15, as_of=as_of),
            bars,
            pivot_radius=settings.phase2_pivot_radius,
            event_expiry_bars=settings.phase2_event_expiry_bars,
            regime_persistence=settings.phase2_regime_persistence,
        )
        row = ict_table.iloc[-1]
        events_value = row.get("structure_events", ())
        events = events_value if isinstance(events_value, tuple) else ()
        regime = MarketRegime(str(row["market_regime"]))
        routed = IctSmcRouter(
            ict_smc_strategies(settings.min_reward_risk),
            max_spread_points=settings.max_spread_points,
            minimum_reward_risk=settings.min_reward_risk,
        ).route(row, regime, events)
        decision_time = pd.Timestamp(row["decision_time"])
        for candidate in routed.candidates:
            checked = _execution_gates(candidate, row, settings, minimum_stop_distance)
            collected.append(
                _serialize_candidate(
                    checked,
                    pipeline="ICT_SMC_SHADOW",
                    timeframe="M15",
                    decision_time=decision_time,
                    now=now,
                    risk_warnings=_risk_warnings(row, checked),
                    execution_eligible=False,
                )
            )
    if settings.fibonacci_engulfing_research_enabled:
        for timeframe in SUPPORTED_TIMEFRAMES:
            if timeframe not in bars:
                raise ValueError(f"{timeframe.value} bars are required for Fibonacci research")
            setup = latest_engulfing_fibonacci_setup(
                bars[timeframe],
                timeframe,
                now=now,
                reward_risk=settings.fibonacci_engulfing_reward_risk,
                target_distance=settings.fibonacci_engulfing_target_distance,
                expiry_bars=settings.fibonacci_engulfing_expiry_bars,
            )
            if setup is None:
                continue
            detection_time = pd.Timestamp(setup.detection_time)
            collected.append(
                FeedCandidate(
                    event_id=setup.event_id,
                    pipeline="FIBONACCI_ENGULFING_SHADOW",
                    source_timeframe=timeframe.value,
                    strategy_name=f"{timeframe.value.lower()}_engulfing_fibonacci_body",
                    strategy_version="0.2.0-shadow-fixed-target-breakeven",
                    direction=setup.direction.value,
                    detection_timestamp=setup.detection_time,
                    entry=setup.entry,
                    stop_loss=setup.stop,
                    take_profit=setup.target,
                    reward_risk=setup.reward_risk,
                    market_regime="PRICE_ACTION_FIBONACCI",
                    qualification_status=setup.status,
                    rejection_reasons=setup.rejection_reasons,
                    expiry=setup.expiry,
                    invalidation=(setup.invalidation,),
                    structure_event_ids=(setup.event_id,),
                    signal_freshness_seconds=max(
                        0, int((pd.Timestamp(now) - detection_time).total_seconds())
                    ),
                    risk_warnings=(
                        "body-anchored Fibonacci research; fixed target and virtual breakeven",
                        "not promoted for execution",
                    ),
                    execution_eligible=False,
                    virtual_breakeven_trigger_distance=(
                        settings.fibonacci_engulfing_breakeven_trigger_distance
                    ),
                )
            )
    return _annotate_confirmation(tuple(collected))
