from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from goldbot.phase3.accounting import MonetaryCalculator, PaperAccountingSpec
from goldbot.phase3.domain import ExpectedValueDecision, PaperState, RiskDecision


@dataclass(frozen=True)
class PaperEvent:
    sequence: int
    position_id: str
    event_time: str
    state: PaperState
    payload: dict[str, Any]


@dataclass(frozen=True)
class PaperPosition:
    position_id: str
    state: PaperState
    direction: str
    strategy_id: str
    entry: float | None
    exit_price: float | None
    volume_lots: float
    stop: float
    target: float
    realized_pnl: float
    transaction_costs: float
    regime: str
    rejection_reasons: tuple[str, ...]
    quality_probability: float | None
    value_per_price_unit: float
    accounting_spec: PaperAccountingSpec | None
    risk_amount: float
    opened_at: str | None
    original_stop: float
    peak_favorable_price: float | None
    exit_reason: str | None
    closed_at: str | None
    last_managed_at: str | None


@dataclass(frozen=True)
class MarkPrice:
    bid: float
    ask: float
    timestamp: str


@dataclass(frozen=True)
class PaperAccount:
    initial_balance: float
    balance: float
    equity: float
    peak_equity: float
    drawdown: float
    open_positions: int
    closed_trades: int
    realized_pnl: float
    unrealized_pnl: float
    transaction_costs: float
    stale_positions: int
    currency: str
    open_risk_amount: float
    risk_utilization: float


_TRANSITIONS: dict[PaperState | None, set[PaperState]] = {
    None: {PaperState.CANDIDATE},
    PaperState.CANDIDATE: {PaperState.ACCEPTED},
    PaperState.ACCEPTED: {PaperState.VIRTUAL_OPEN},
    PaperState.VIRTUAL_OPEN: {PaperState.VIRTUAL_OPEN, PaperState.VIRTUAL_CLOSED},
    PaperState.VIRTUAL_CLOSED: set(),
}


class PaperLedger:
    """Append-only, simulation-only ledger with deterministic event replay."""

    def __init__(
        self,
        path: Path,
        initial_balance: float = 10_000.0,
        account_currency: str = "USD",
    ) -> None:
        self._path = path
        self._initial_balance = initial_balance
        self._account_currency = account_currency
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    position_id TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    state TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE
                )
                """
            )

    def append(
        self,
        position_id: str,
        state: PaperState,
        payload: dict[str, Any],
        event_time: str | None = None,
    ) -> PaperEvent:
        normalized = dict(payload)
        if state == PaperState.VIRTUAL_CLOSED:
            if "realized_pnl" not in normalized and "gross_pnl" in normalized:
                normalized["realized_pnl"] = float(normalized["gross_pnl"]) - float(
                    normalized.get("transaction_costs", 0.0)
                )
            if "realized_pnl" not in normalized:
                raise ValueError("virtual close requires realized_pnl or gross_pnl")
        timestamp = event_time or datetime.now(UTC).isoformat()
        parsed_time = datetime.fromisoformat(timestamp)
        if parsed_time.tzinfo is None:
            raise ValueError("paper event timestamps must include a timezone")
        timestamp = parsed_time.astimezone(UTC).isoformat()
        canonical = json.dumps(
            {
                "position_id": position_id,
                "event_time": timestamp,
                "state": state,
                "payload": normalized,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT sequence,position_id,event_time,state,payload_json "
                "FROM paper_events WHERE event_hash=?",
                (digest,),
            ).fetchone()
            if existing is not None:
                return PaperEvent(
                    int(existing[0]),
                    str(existing[1]),
                    str(existing[2]),
                    PaperState(str(existing[3])),
                    json.loads(str(existing[4])),
                )
            prior_row = connection.execute(
                "SELECT state,event_time FROM paper_events WHERE position_id=? "
                "ORDER BY sequence DESC LIMIT 1",
                (position_id,),
            ).fetchone()
            prior = PaperState(str(prior_row[0])) if prior_row else None
            if state not in _TRANSITIONS[prior]:
                raise ValueError(f"invalid paper transition: {prior} -> {state}")
            if prior_row and parsed_time.astimezone(UTC) < datetime.fromisoformat(
                str(prior_row[1])
            ):
                raise ValueError("paper events must be chronological per position")
            cursor = connection.execute(
                "INSERT INTO paper_events(position_id,event_time,state,payload_json,event_hash) "
                "VALUES(?,?,?,?,?)",
                (
                    position_id,
                    timestamp,
                    state.value,
                    json.dumps(normalized, sort_keys=True),
                    digest,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("paper event insert did not return a sequence")
            sequence = int(cursor.lastrowid)
        return PaperEvent(sequence, position_id, timestamp, state, normalized)

    def events(self) -> tuple[PaperEvent, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT sequence,position_id,event_time,state,payload_json "
                "FROM paper_events ORDER BY sequence"
            ).fetchall()
        return tuple(
            PaperEvent(
                int(row[0]),
                str(row[1]),
                str(row[2]),
                PaperState(str(row[3])),
                json.loads(str(row[4])),
            )
            for row in rows
        )

    def replay(
        self,
        marks: dict[str, float | MarkPrice] | None = None,
        *,
        as_of: datetime | None = None,
        stale_after: timedelta = timedelta(minutes=2),
    ) -> tuple[PaperAccount, tuple[PaperPosition, ...]]:
        records: dict[str, dict[str, Any]] = {}
        balance = self._initial_balance
        peak = balance
        realized = 0.0
        transaction_costs = 0.0
        marks = marks or {}
        for event in self.events():
            payload = event.payload
            record = records.setdefault(event.position_id, {"position_id": event.position_id})
            record.update(payload)
            record["state"] = event.state
            if event.state == PaperState.VIRTUAL_CLOSED:
                net = float(payload["realized_pnl"])
                balance += net
                realized += net
                transaction_costs += float(payload.get("transaction_costs", 0.0))
                peak = max(peak, balance)
        positions = tuple(self._position(record) for record in records.values())
        unrealized = 0.0
        stale_positions = 0
        valuation_time = (as_of or datetime.now(UTC)).astimezone(UTC)
        for position in positions:
            if position.state != PaperState.VIRTUAL_OPEN or position.entry is None:
                continue
            mark = marks.get(position.position_id)
            if isinstance(mark, MarkPrice):
                mark_time = datetime.fromisoformat(mark.timestamp)
                if mark_time.tzinfo is None:
                    raise ValueError("mark timestamps must include a timezone")
                if valuation_time - mark_time.astimezone(UTC) > stale_after:
                    stale_positions += 1
                    continue
                exit_mark = mark.bid if position.direction == "BUY" else mark.ask
            elif isinstance(mark, int | float):
                exit_mark = float(mark)
            else:
                stale_positions += 1
                continue
            if position.accounting_spec is not None:
                unrealized += MonetaryCalculator(position.accounting_spec).price_pnl(
                    entry=position.entry,
                    exit_price=exit_mark,
                    direction=position.direction,
                    volume_lots=position.volume_lots,
                )
            else:
                direction = 1.0 if position.direction == "BUY" else -1.0
                unrealized += (
                    direction
                    * (exit_mark - position.entry)
                    * position.volume_lots
                    * position.value_per_price_unit
                )
        equity = balance + unrealized
        peak = max(peak, equity)
        closed = sum(position.state == PaperState.VIRTUAL_CLOSED for position in positions)
        open_risk = sum(
            position.risk_amount
            for position in positions
            if position.state == PaperState.VIRTUAL_OPEN
        )
        account = PaperAccount(
            self._initial_balance,
            round(balance, 2),
            round(equity, 2),
            round(peak, 2),
            round(peak - equity, 2),
            sum(position.state == PaperState.VIRTUAL_OPEN for position in positions),
            closed,
            round(realized, 2),
            round(unrealized, 2),
            round(transaction_costs, 2),
            stale_positions,
            self._account_currency,
            round(open_risk, 2),
            round(open_risk / balance, 6) if balance > 0 else 1.0,
        )
        return account, positions

    def summary(self) -> dict[str, Any]:
        account, positions = self.replay()
        return {
            "simulated": True,
            "account": asdict(account),
            "candidate_gate_records": [
                asdict(item) for item in positions if item.state == PaperState.CANDIDATE
            ][-50:],
            "open_positions": [
                asdict(item) for item in positions if item.state == PaperState.VIRTUAL_OPEN
            ],
            "closed_trades": [
                asdict(item) for item in positions if item.state == PaperState.VIRTUAL_CLOSED
            ][-50:],
        }

    def _latest_state(self, position_id: str) -> PaperState | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT state FROM paper_events WHERE position_id=? ORDER BY sequence DESC LIMIT 1",
                (position_id,),
            ).fetchone()
        return PaperState(str(row[0])) if row else None

    @staticmethod
    def _position(record: dict[str, Any]) -> PaperPosition:
        return PaperPosition(
            position_id=str(record["position_id"]),
            state=PaperState(record["state"]),
            direction=str(record.get("direction", "")),
            strategy_id=str(record.get("strategy_id", "")),
            entry=float(record["entry"]) if record.get("entry") is not None else None,
            exit_price=float(record["exit_price"])
            if record.get("exit_price") is not None
            else None,
            volume_lots=float(record.get("volume_lots", 0.0)),
            stop=float(record.get("stop", 0.0)),
            target=float(record.get("target", 0.0)),
            realized_pnl=float(record.get("realized_pnl", 0.0)),
            transaction_costs=float(record.get("transaction_costs", 0.0)),
            regime=str(record.get("regime", "UNCERTAIN")),
            rejection_reasons=tuple(str(reason) for reason in record.get("rejection_reasons", ())),
            quality_probability=(
                float(record["quality_probability"])
                if record.get("quality_probability") is not None
                else None
            ),
            value_per_price_unit=float(record.get("value_per_price_unit", 0.0)),
            accounting_spec=(
                PaperAccountingSpec(**record["accounting_spec"])
                if isinstance(record.get("accounting_spec"), dict)
                else None
            ),
            risk_amount=float(record.get("risk_amount", 0.0)),
            opened_at=(str(record["opened_at"]) if record.get("opened_at") else None),
            original_stop=float(record.get("original_stop", record.get("stop", 0.0))),
            peak_favorable_price=(
                float(record["peak_favorable_price"])
                if record.get("peak_favorable_price") is not None
                else None
            ),
            exit_reason=(str(record["exit_reason"]) if record.get("exit_reason") else None),
            closed_at=(str(record["closed_at"]) if record.get("closed_at") else None),
            last_managed_at=(
                str(record["last_managed_at"]) if record.get("last_managed_at") else None
            ),
        )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)


class EventDrivenPaperTrader:
    """Coordinates virtual lifecycle events. It has no broker or MT5 dependency."""

    def __init__(
        self,
        ledger: PaperLedger,
        accounting_spec: PaperAccountingSpec | None = None,
    ) -> None:
        self._ledger = ledger
        self._accounting_spec = accounting_spec

    def submit(
        self,
        position_id: str,
        candidate: dict[str, Any],
        expected_value: ExpectedValueDecision,
        risk: RiskDecision,
        *,
        event_time: str,
    ) -> PaperState:
        rejection_reasons = [*expected_value.reasons, *risk.reasons]
        candidate_payload = {
            **candidate,
            "rejection_reasons": rejection_reasons,
            "net_expectancy_r": expected_value.net_expectancy_r,
            "conservative_expectancy_r": expected_value.conservative_expectancy_r,
        }
        self._ledger.append(
            position_id,
            PaperState.CANDIDATE,
            candidate_payload,
            event_time,
        )
        if not expected_value.accepted or not risk.accepted:
            return PaperState.CANDIDATE
        self._ledger.append(
            position_id,
            PaperState.ACCEPTED,
            {"volume_lots": risk.volume_lots, "risk_amount": risk.risk_amount},
            event_time,
        )
        self._ledger.append(
            position_id,
            PaperState.VIRTUAL_OPEN,
            {
                "entry": float(candidate["entry"]),
                "value_per_price_unit": float(candidate.get("value_per_price_unit", 0.0)),
                "accounting_spec": (
                    asdict(self._accounting_spec) if self._accounting_spec is not None else None
                ),
                "opened_at": event_time,
                "original_stop": float(candidate["stop"]),
                "peak_favorable_price": float(candidate["entry"]),
            },
            event_time,
        )
        return PaperState.VIRTUAL_OPEN

    def on_bar(
        self,
        position_id: str,
        *,
        event_time: str,
        bid_open: float,
        bid_high: float,
        bid_low: float,
        bid_close: float,
        spread_price: float,
        transaction_costs: float = 0.0,
        slippage_distance: float = 0.0,
        force_time_exit: bool = False,
        opposing_signal: bool = False,
        atr: float | None = None,
        breakeven_trigger_r: float = 0.5,
        trail_trigger_r: float = 1.0,
        trail_atr_multiple: float = 0.75,
    ) -> PaperState:
        _, positions = self._ledger.replay()
        matches = [item for item in positions if item.position_id == position_id]
        if not matches or matches[0].state != PaperState.VIRTUAL_OPEN:
            raise ValueError("paper bar requires an open virtual position")
        position = matches[0]
        assert position.entry is not None
        parsed_event_time = datetime.fromisoformat(event_time)
        if parsed_event_time.tzinfo is None:
            raise ValueError("paper management timestamps must include a timezone")
        if position.last_managed_at is not None and parsed_event_time <= datetime.fromisoformat(
            position.last_managed_at
        ):
            return PaperState.VIRTUAL_OPEN
        if min(breakeven_trigger_r, trail_trigger_r, trail_atr_multiple) <= 0:
            raise ValueError("paper profit-protection settings must be positive")
        exit_price: float | None = None
        reason: str | None = None
        if position.direction == "BUY":
            stop_hit = bid_open <= position.stop or bid_low <= position.stop
            target_hit = bid_high >= position.target
            if stop_hit:
                exit_price = min(position.stop, bid_open) - slippage_distance
                reason = "VIRTUAL_STOP"
            elif target_hit:
                exit_price = position.target
                reason = "VIRTUAL_TARGET"
            elif force_time_exit:
                exit_price = bid_close - slippage_distance
                reason = "VIRTUAL_TIME_EXIT"
            elif opposing_signal and bid_close > position.entry:
                exit_price = bid_close - slippage_distance
                reason = "VIRTUAL_PROFIT_PROTECTION"
            direction = 1.0
        else:
            ask_open = bid_open + spread_price
            ask_high = bid_high + spread_price
            ask_low = bid_low + spread_price
            stop_hit = ask_open >= position.stop or ask_high >= position.stop
            target_hit = ask_low <= position.target
            if stop_hit:
                exit_price = max(position.stop, ask_open) + slippage_distance
                reason = "VIRTUAL_STOP"
            elif target_hit:
                exit_price = position.target
                reason = "VIRTUAL_TARGET"
            elif force_time_exit:
                exit_price = bid_close + spread_price + slippage_distance
                reason = "VIRTUAL_TIME_EXIT"
            elif opposing_signal and bid_close + spread_price < position.entry:
                exit_price = bid_close + spread_price + slippage_distance
                reason = "VIRTUAL_PROFIT_PROTECTION"
            direction = -1.0
        if exit_price is None or reason is None:
            risk_distance = abs(position.entry - position.original_stop)
            if risk_distance <= 0:
                raise ValueError("virtual position original risk must be positive")
            previous_peak = position.peak_favorable_price or position.entry
            favorable = bid_high if position.direction == "BUY" else bid_low + spread_price
            peak = (
                max(previous_peak, favorable)
                if position.direction == "BUY"
                else min(previous_peak, favorable)
            )
            favorable_r = (
                (peak - position.entry) / risk_distance
                if position.direction == "BUY"
                else (position.entry - peak) / risk_distance
            )
            protected_stop = position.stop
            if favorable_r >= breakeven_trigger_r:
                protected_stop = (
                    max(protected_stop, position.entry)
                    if position.direction == "BUY"
                    else min(protected_stop, position.entry)
                )
            if favorable_r >= trail_trigger_r and atr is not None and atr > 0:
                trailing = (
                    bid_close - trail_atr_multiple * atr
                    if position.direction == "BUY"
                    else bid_close + spread_price + trail_atr_multiple * atr
                )
                protected_stop = (
                    max(protected_stop, trailing)
                    if position.direction == "BUY"
                    else min(protected_stop, trailing)
                )
            self._ledger.append(
                position_id,
                PaperState.VIRTUAL_OPEN,
                {
                    "stop": protected_stop,
                    "peak_favorable_price": peak,
                    "last_managed_at": event_time,
                },
                event_time,
            )
            return PaperState.VIRTUAL_OPEN
        if position.accounting_spec is not None:
            breakdown = MonetaryCalculator(position.accounting_spec).close_breakdown(
                entry=position.entry,
                exit_price=exit_price,
                direction=position.direction,
                volume_lots=position.volume_lots,
                spread_distance=spread_price,
                slippage_distance=slippage_distance,
            )
            gross_pnl = breakdown.gross_price_pnl
            total_costs = breakdown.commission + transaction_costs
            realized_pnl = breakdown.net_pnl - transaction_costs
            spread_cost = breakdown.spread_attribution
            slippage_cost = breakdown.slippage_attribution
        else:
            gross_pnl = (
                direction
                * (exit_price - position.entry)
                * position.volume_lots
                * position.value_per_price_unit
            )
            total_costs = transaction_costs
            realized_pnl = gross_pnl - total_costs
            spread_cost = 0.0
            slippage_cost = 0.0
        self._ledger.append(
            position_id,
            PaperState.VIRTUAL_CLOSED,
            {
                "exit_price": exit_price,
                "gross_pnl": gross_pnl,
                "realized_pnl": realized_pnl,
                "transaction_costs": total_costs,
                "spread_cost_attribution": spread_cost,
                "slippage_cost_attribution": slippage_cost,
                "exit_reason": reason,
                "closed_at": event_time,
            },
            event_time,
        )
        return PaperState.VIRTUAL_CLOSED
