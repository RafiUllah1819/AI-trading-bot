from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.backtest.engine import RuleBacktester
from goldbot.ml.training import make_model_features


@dataclass(frozen=True)
class PendingCandidate:
    candidate_id: str
    symbol: str
    signal_time: str
    direction: str


@dataclass(frozen=True)
class ShadowCycleResult:
    new_candidate: dict[str, Any] | None
    resolved_candidates: int
    total_candidates: int
    pending_candidates: int
    completed_candidates: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ShadowStore:
    """Durable candidate store. It contains no broker order operations."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def add_candidate(
        self,
        symbol: str,
        signal_time: str,
        direction: str,
        features: dict[str, float],
        signal_bid: float | None = None,
        spread_points: float | None = None,
    ) -> tuple[str, bool]:
        candidate_id = hashlib.sha256(f"{symbol}|{signal_time}|{direction}".encode()).hexdigest()[
            :24
        ]
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO shadow_candidates (
                    candidate_id, symbol, signal_time, direction, status,
                    features_json, created_at, signal_bid, spread_points,
                    record_type
                ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?, ?, ?, 'RESEARCH_CANDIDATE')
                """,
                (
                    candidate_id,
                    symbol,
                    signal_time,
                    direction,
                    json.dumps(features, sort_keys=True),
                    datetime.now(UTC).isoformat(),
                    signal_bid,
                    spread_points,
                ),
            )
        return candidate_id, cursor.rowcount == 1

    def add_phase2_decision(
        self,
        *,
        symbol: str,
        decision_timestamp: str,
        direction: str,
        market_regime: str,
        strategy_name: str | None,
        strategy_version: str | None,
        structure_events: list[dict[str, Any]],
        entry: float | None,
        stop: float | None,
        target: float | None,
        rejection_reasons: list[str],
        data_snapshot_hash: str,
        feature_flags: dict[str, bool],
        features: dict[str, float],
    ) -> tuple[str, bool]:
        strategy_key = strategy_name or "ABSTAIN"
        candidate_id = hashlib.sha256(
            f"PHASE2|{symbol}|{decision_timestamp}|{strategy_key}|{direction}".encode()
        ).hexdigest()[:24]
        status = "RECORDED" if strategy_name is not None else "REJECTED"
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO shadow_candidates (
                    candidate_id, symbol, signal_time, direction, status,
                    features_json, created_at, record_type, market_regime,
                    strategy_name, strategy_version, structure_events_json,
                    entry_proposal, stop_proposal, target_proposal,
                    rejection_reasons_json, decision_timestamp,
                    data_snapshot_hash, feature_flags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PHASE2_DECISION', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    symbol,
                    decision_timestamp,
                    direction,
                    status,
                    json.dumps(features, sort_keys=True),
                    datetime.now(UTC).isoformat(),
                    market_regime,
                    strategy_name,
                    strategy_version,
                    json.dumps(structure_events, sort_keys=True),
                    entry,
                    stop,
                    target,
                    json.dumps(rejection_reasons),
                    decision_timestamp,
                    data_snapshot_hash,
                    json.dumps(feature_flags, sort_keys=True),
                ),
            )
        return candidate_id, cursor.rowcount == 1

    def pending(self, symbol: str) -> list[PendingCandidate]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT candidate_id, symbol, signal_time, direction
                FROM shadow_candidates
                WHERE symbol = ? AND status = 'PENDING'
                ORDER BY signal_time
                """,
                (symbol,),
            ).fetchall()
        return [PendingCandidate(*row) for row in rows]

    def resolve(
        self,
        candidate_id: str,
        outcome: str,
        result_r: float,
        exit_time: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE shadow_candidates
                SET status = 'COMPLETED', outcome = ?, result_r = ?,
                    exit_time = ?, resolved_at = ?
                WHERE candidate_id = ? AND status = 'PENDING'
                """,
                (
                    outcome,
                    result_r,
                    exit_time,
                    datetime.now(UTC).isoformat(),
                    candidate_id,
                ),
            )

    def backfill_market_context(
        self, candidate_id: str, signal_bid: float, spread_points: float
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE shadow_candidates
                SET signal_bid = COALESCE(signal_bid, ?),
                    spread_points = COALESCE(spread_points, ?)
                WHERE candidate_id = ?
                """,
                (signal_bid, spread_points, candidate_id),
            )

    def counts(self) -> tuple[int, int, int]:
        with self._connect() as connection:
            total = int(connection.execute("SELECT COUNT(*) FROM shadow_candidates").fetchone()[0])
            pending = int(
                connection.execute(
                    "SELECT COUNT(*) FROM shadow_candidates WHERE status = 'PENDING'"
                ).fetchone()[0]
            )
        return total, pending, total - pending

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT candidate_id, symbol, signal_time, direction, status,
                       signal_bid, spread_points, record_type, outcome,
                       result_r, exit_time, created_at, resolved_at,
                       market_regime, strategy_name, strategy_version,
                       entry_proposal, stop_proposal, target_proposal,
                       rejection_reasons_json, decision_timestamp,
                       data_snapshot_hash, feature_flags_json
                FROM shadow_candidates
                ORDER BY signal_time DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_since(self, start_time: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT candidate_id, symbol, signal_time, direction, status,
                       signal_bid, spread_points, record_type, outcome,
                       result_r, exit_time, created_at, resolved_at,
                       market_regime, strategy_name, strategy_version,
                       entry_proposal, stop_proposal, target_proposal,
                       rejection_reasons_json, decision_timestamp,
                       data_snapshot_hash, feature_flags_json
                FROM shadow_candidates
                WHERE signal_time >= ?
                ORDER BY signal_time DESC
                LIMIT ?
                """,
                (start_time, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS shadow_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    signal_time TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    status TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    outcome TEXT,
                    result_r REAL,
                    exit_time TEXT,
                    resolved_at TEXT
                )
                """
            )
            columns = {
                str(row[1]) for row in connection.execute("PRAGMA table_info(shadow_candidates)")
            }
            migrations = {
                "signal_bid": "ALTER TABLE shadow_candidates ADD COLUMN signal_bid REAL",
                "spread_points": ("ALTER TABLE shadow_candidates ADD COLUMN spread_points REAL"),
                "record_type": (
                    "ALTER TABLE shadow_candidates ADD COLUMN record_type TEXT "
                    "NOT NULL DEFAULT 'RESEARCH_CANDIDATE'"
                ),
                "market_regime": ("ALTER TABLE shadow_candidates ADD COLUMN market_regime TEXT"),
                "strategy_name": ("ALTER TABLE shadow_candidates ADD COLUMN strategy_name TEXT"),
                "strategy_version": (
                    "ALTER TABLE shadow_candidates ADD COLUMN strategy_version TEXT"
                ),
                "structure_events_json": (
                    "ALTER TABLE shadow_candidates ADD COLUMN structure_events_json TEXT"
                ),
                "entry_proposal": ("ALTER TABLE shadow_candidates ADD COLUMN entry_proposal REAL"),
                "stop_proposal": ("ALTER TABLE shadow_candidates ADD COLUMN stop_proposal REAL"),
                "target_proposal": (
                    "ALTER TABLE shadow_candidates ADD COLUMN target_proposal REAL"
                ),
                "rejection_reasons_json": (
                    "ALTER TABLE shadow_candidates ADD COLUMN rejection_reasons_json TEXT"
                ),
                "decision_timestamp": (
                    "ALTER TABLE shadow_candidates ADD COLUMN decision_timestamp TEXT"
                ),
                "data_snapshot_hash": (
                    "ALTER TABLE shadow_candidates ADD COLUMN data_snapshot_hash TEXT"
                ),
                "feature_flags_json": (
                    "ALTER TABLE shadow_candidates ADD COLUMN feature_flags_json TEXT"
                ),
            }
            for column, statement in migrations.items():
                if column not in columns:
                    connection.execute(statement)
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_shadow_status_time
                ON shadow_candidates(status, signal_time)
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection


class ShadowCollector:
    def __init__(
        self,
        store: ShadowStore,
        engine: RuleBacktester,
        point: float,
        horizon: int,
    ) -> None:
        self._store = store
        self._engine = engine
        self._point = point
        self._horizon = horizon

    def collect(self, symbol: str, table: pd.DataFrame) -> ShadowCycleResult:
        resolved = self._resolve_pending(symbol, table)
        latest_index = len(table) - 1
        direction = self._engine.candidate(table.iloc[latest_index])
        new_candidate: dict[str, Any] | None = None
        if direction is not None:
            feature_frame = make_model_features(table, self._point)
            latest_features = feature_frame.iloc[latest_index]
            if latest_features.notna().all():
                feature_values = {
                    str(key): float(value)
                    for key, value in latest_features.items()
                    if np.isfinite(float(value))
                }
                signal_time = pd.Timestamp(table.iloc[latest_index]["decision_time"]).isoformat()
                candidate_id, created = self._store.add_candidate(
                    symbol,
                    signal_time,
                    direction.value,
                    feature_values,
                    signal_bid=float(table.iloc[latest_index]["close"]),
                    spread_points=float(table.iloc[latest_index]["spread"]),
                )
                if created:
                    new_candidate = {
                        "candidate_id": candidate_id,
                        "signal_time": signal_time,
                        "direction": direction.value,
                        "signal_bid": float(table.iloc[latest_index]["close"]),
                    }
        total, pending, completed = self._store.counts()
        return ShadowCycleResult(
            new_candidate=new_candidate,
            resolved_candidates=resolved,
            total_candidates=total,
            pending_candidates=pending,
            completed_candidates=completed,
        )

    def _resolve_pending(self, symbol: str, table: pd.DataFrame) -> int:
        decision_times = pd.to_datetime(table["decision_time"], utc=True)
        positions = {value.isoformat(): index for index, value in enumerate(decision_times)}
        resolved = 0
        for candidate in self._store.pending(symbol):
            signal_time = pd.Timestamp(candidate.signal_time).tz_convert(UTC).isoformat()
            signal_index = positions.get(signal_time)
            if signal_index is None:
                continue
            signal_row = table.iloc[signal_index]
            self._store.backfill_market_context(
                candidate.candidate_id,
                float(signal_row["close"]),
                float(signal_row["spread"]),
            )
            if len(table) - 1 < signal_index + 1 + self._horizon:
                continue
            direction = self._engine.candidate(table.iloc[signal_index])
            if direction is None or direction.value != candidate.direction:
                continue
            trade, _ = self._engine.simulate(table, signal_index, direction)
            self._store.resolve(
                candidate.candidate_id,
                trade.reason,
                trade.result_r,
                trade.exit_time,
            )
            resolved += 1
        return resolved
