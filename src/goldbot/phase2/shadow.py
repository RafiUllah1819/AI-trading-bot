from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from goldbot.domain import Decision
from goldbot.paper.shadow import ShadowStore
from goldbot.phase2.domain import MarketRegime, StructureEvent
from goldbot.phase2.router import StrategyRouter


@dataclass(frozen=True)
class Phase2ShadowResult:
    decision_id: str
    created: bool
    decision: str
    regime: str
    strategy: str | None
    orders_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Phase2ShadowCollector:
    def __init__(
        self,
        store: ShadowStore,
        router: StrategyRouter,
        feature_flags: dict[str, bool],
    ) -> None:
        self._store = store
        self._router = router
        self._feature_flags = dict(feature_flags)

    def collect(self, symbol: str, table: pd.DataFrame) -> Phase2ShadowResult:
        row = table.iloc[-1]
        regime = MarketRegime(str(row["market_regime"]))
        raw_events = row.get("structure_events", ())
        events: tuple[StructureEvent, ...] = raw_events if isinstance(raw_events, tuple) else ()
        routed = self._router.route(row, regime, events)
        selected = routed.selected
        numeric_features = {
            str(name): float(value)
            for name, value in row.items()
            if isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(float(value))
        }
        decision_time = pd.Timestamp(row["decision_time"]).isoformat()
        snapshot_values = pd.util.hash_pandas_object(
            table.tail(250).drop(columns=["structure_events"], errors="ignore"),
            index=True,
        ).to_numpy(dtype=np.uint64)
        snapshot_payload = snapshot_values.tobytes()
        snapshot_hash = hashlib.sha256(snapshot_payload).hexdigest()
        event_payload = [event.to_dict() for event in events]
        rejection_reasons = list(routed.rejection_reasons)
        rejection_reasons.extend(
            f"{candidate.strategy_id}: {reason}"
            for candidate in routed.candidates
            for reason in candidate.rejection_reasons
        )
        decision_id, created = self._store.add_phase2_decision(
            symbol=symbol,
            decision_timestamp=decision_time,
            direction=routed.decision.value,
            market_regime=regime.value,
            strategy_name=selected.strategy_id if selected is not None else None,
            strategy_version=selected.strategy_version if selected is not None else None,
            structure_events=event_payload,
            entry=selected.entry if selected is not None else None,
            stop=selected.stop if selected is not None else None,
            target=selected.target if selected is not None else None,
            rejection_reasons=list(dict.fromkeys(rejection_reasons)),
            data_snapshot_hash=snapshot_hash,
            feature_flags=self._feature_flags,
            features=numeric_features,
        )
        return Phase2ShadowResult(
            decision_id=decision_id,
            created=created,
            decision=routed.decision.value if selected is not None else Decision.NO_TRADE.value,
            regime=regime.value,
            strategy=selected.strategy_id if selected is not None else None,
        )
