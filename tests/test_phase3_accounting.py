from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from goldbot.phase3.accounting import MonetaryCalculator, PaperAccountingSpec
from goldbot.phase3.domain import ExpectedValueDecision, PaperState, RiskDecision
from goldbot.phase3.paper import EventDrivenPaperTrader, MarkPrice, PaperLedger
from goldbot.phase3.risk import (
    SymbolEconomics,
    VirtualAccountState,
    VirtualRiskConfig,
    VirtualRiskManager,
)


def _spec(**changes: object) -> PaperAccountingSpec:
    values: dict[str, object] = {
        "symbol": "XAUUSD",
        "account_currency": "USD",
        "profit_currency": "USD",
        "tick_size": 0.01,
        "tick_value_profit": 1.0,
        "tick_value_loss": 1.0,
        "contract_size": 100.0,
        "commission_per_lot_per_side": 3.5,
    }
    values.update(changes)
    return PaperAccountingSpec(**values)  # type: ignore[arg-type]


def test_mt5_tick_value_drives_profit_and_commission() -> None:
    result = MonetaryCalculator(_spec()).close_breakdown(
        entry=2_000.0,
        exit_price=2_001.0,
        direction="BUY",
        volume_lots=0.01,
        spread_distance=0.20,
        slippage_distance=0.05,
    )
    assert result.gross_price_pnl == pytest.approx(1.0)
    assert result.commission == pytest.approx(0.07)
    assert result.spread_attribution == pytest.approx(0.20)
    assert result.slippage_attribution == pytest.approx(0.05)
    assert result.net_pnl == pytest.approx(0.93)


def test_contract_size_fallback_requires_and_applies_currency_conversion() -> None:
    calculator = MonetaryCalculator(
        _spec(
            account_currency="EUR",
            profit_currency="USD",
            tick_value_profit=0.0,
            tick_value_loss=0.0,
            profit_to_account_rate=0.90,
            commission_per_lot_per_side=0.0,
        )
    )
    assert calculator.price_pnl(
        entry=2_000.0,
        exit_price=2_001.0,
        direction="BUY",
        volume_lots=0.01,
    ) == pytest.approx(0.90)
    with pytest.raises(ValueError, match="conversion"):
        MonetaryCalculator(
            _spec(
                account_currency="EUR",
                profit_currency="USD",
                tick_value_profit=0.0,
                tick_value_loss=0.0,
                profit_to_account_rate=None,
            )
        )


def test_duplicate_event_is_idempotent_and_out_of_order_event_is_rejected(
    tmp_path: Path,
) -> None:
    ledger = PaperLedger(tmp_path / "paper.db")
    first = ledger.append(
        "p1",
        PaperState.CANDIDATE,
        {"direction": "BUY", "stop": 99.0, "target": 102.0},
        "2026-01-01T00:00:00+00:00",
    )
    duplicate = ledger.append(
        "p1",
        PaperState.CANDIDATE,
        {"direction": "BUY", "stop": 99.0, "target": 102.0},
        "2026-01-01T00:00:00+00:00",
    )
    assert duplicate.sequence == first.sequence
    assert len(ledger.events()) == 1
    with pytest.raises(ValueError, match="chronological"):
        ledger.append(
            "p1",
            PaperState.ACCEPTED,
            {"volume_lots": 0.01},
            "2025-12-31T23:59:00+00:00",
        )


def test_stale_mark_is_not_used_for_equity(tmp_path: Path) -> None:
    ledger = PaperLedger(tmp_path / "paper.db", initial_balance=1_000)
    ledger.append("p1", PaperState.CANDIDATE, {"direction": "BUY", "stop": 99, "target": 102})
    ledger.append("p1", PaperState.ACCEPTED, {"volume_lots": 0.01})
    ledger.append(
        "p1",
        PaperState.VIRTUAL_OPEN,
        {"entry": 100.0, "accounting_spec": _spec().__dict__},
    )
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    account, _ = ledger.replay(
        {"p1": MarkPrice(101.0, 101.2, (now - timedelta(minutes=5)).isoformat())},
        as_of=now,
        stale_after=timedelta(minutes=2),
    )
    assert account.equity == 1_000.0
    assert account.stale_positions == 1


def test_contract_aware_paper_close_handles_gap_and_costs(tmp_path: Path) -> None:
    ledger = PaperLedger(tmp_path / "paper.db", initial_balance=1_000)
    trader = EventDrivenPaperTrader(ledger, _spec())
    state = trader.submit(
        "p1",
        {
            "direction": "BUY",
            "strategy_id": "test",
            "regime": "TRENDING_UP",
            "entry": 100.0,
            "stop": 99.0,
            "target": 102.0,
        },
        ExpectedValueDecision(True, 0.2, 0.1, 0.02, ()),
        RiskDecision(True, 0.01, 1.0, ()),
        event_time="2026-01-01T00:00:00+00:00",
    )
    assert state == PaperState.VIRTUAL_OPEN
    trader.on_bar(
        "p1",
        event_time="2026-01-01T00:15:00+00:00",
        bid_open=98.5,
        bid_high=99.0,
        bid_low=98.0,
        bid_close=98.6,
        spread_price=0.2,
        slippage_distance=0.05,
    )
    account, positions = ledger.replay()
    assert positions[0].exit_price == pytest.approx(98.45)
    assert positions[0].transaction_costs == pytest.approx(0.07)
    assert account.balance == pytest.approx(998.38)


def test_risk_manager_rejects_stale_or_disconnected_market_data() -> None:
    manager = VirtualRiskManager(VirtualRiskConfig(maximum_market_data_age_seconds=30))
    state = VirtualAccountState(
        10_000,
        10_000,
        10_000,
        0,
        0,
        0,
        0,
        market_data_age_seconds=31,
        broker_connected=False,
    )
    decision = manager.evaluate(
        state,
        SymbolEconomics(0.01, 1.0, 0.01, 100.0, 0.01),
        stop_distance=5.0,
        spread_points=20,
        expected_slippage_points=5,
    )
    assert not decision.accepted
    assert "market data is stale" in decision.reasons
    assert "broker data connection unavailable" in decision.reasons
