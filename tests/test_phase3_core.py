from __future__ import annotations

from pathlib import Path

import pytest

from goldbot.phase3.domain import (
    ExpectedValueDecision,
    PaperState,
    QualityEstimate,
    RiskDecision,
)
from goldbot.phase3.expected_value import CostAwareExpectedValueEngine, ExecutionEconomics
from goldbot.phase3.paper import EventDrivenPaperTrader, PaperLedger
from goldbot.phase3.risk import (
    SymbolEconomics,
    VirtualAccountState,
    VirtualRiskConfig,
    VirtualRiskManager,
)


def test_expected_value_gate_requires_conservative_positive_net_value() -> None:
    estimate = QualityEstimate(0.60, 0.35, 0.05, 0.54, 0.03, "test", 500)
    economics = ExecutionEconomics(
        stop_distance=10.0,
        target_distance=15.0,
        tick_size=0.01,
        spread_price=0.20,
        slippage_price=0.05,
        expected_time_exit_r=-0.1,
    )
    result = CostAwareExpectedValueEngine().evaluate(estimate, economics)
    assert result.accepted
    assert result.net_expectancy_r is not None and result.net_expectancy_r > 0
    assert result.conservative_expectancy_r is not None and result.conservative_expectancy_r > 0.05


def test_expected_value_returns_no_trade_when_uncertain() -> None:
    estimate = QualityEstimate(0.55, 0.40, 0.05, 0.42, 0.12, "test", 20)
    economics = ExecutionEconomics(10.0, 15.0, 0.01, 0.8, 0.2)
    result = CostAwareExpectedValueEngine().evaluate(estimate, economics)
    assert not result.accepted
    assert "insufficient candidate-quality sample" in result.reasons


def test_virtual_risk_manager_uses_broker_volume_steps() -> None:
    manager = VirtualRiskManager(VirtualRiskConfig(risk_fraction=0.005))
    state = VirtualAccountState(10_000, 10_000, 10_000, 0, 0, 0, 0)
    symbol = SymbolEconomics(0.01, 1.0, 0.01, 100.0, 0.01)
    decision = manager.evaluate(
        state, symbol, stop_distance=5.0, spread_points=30, expected_slippage_points=5
    )
    assert decision.accepted
    assert decision.risk_amount == 50.0
    assert decision.volume_lots == pytest.approx(0.1)


def test_virtual_risk_manager_enforces_daily_loss_and_exposure() -> None:
    manager = VirtualRiskManager(VirtualRiskConfig())
    state = VirtualAccountState(10_000, 9_700, 10_000, -250, 3, 200, 2)
    symbol = SymbolEconomics(0.01, 1.0, 0.01, 100.0, 0.01)
    decision = manager.evaluate(
        state, symbol, stop_distance=5.0, spread_points=90, expected_slippage_points=25
    )
    assert not decision.accepted
    assert "maximum daily virtual loss reached" in decision.reasons
    assert "consecutive-loss pause active" in decision.reasons
    assert "spread limit exceeded" in decision.reasons


def test_paper_ledger_replays_deterministically(tmp_path: Path) -> None:
    ledger = PaperLedger(tmp_path / "paper.db", initial_balance=1_000)
    ledger.append(
        "p1",
        PaperState.CANDIDATE,
        {"direction": "BUY", "strategy_id": "test", "stop": 99, "target": 103},
    )
    ledger.append("p1", PaperState.ACCEPTED, {"volume_lots": 1.0})
    ledger.append("p1", PaperState.VIRTUAL_OPEN, {"entry": 100.0})
    ledger.append(
        "p1",
        PaperState.VIRTUAL_CLOSED,
        {"exit_price": 102.0, "realized_pnl": 2.0, "transaction_costs": 0.2},
    )
    first = ledger.replay()
    second = ledger.replay()
    assert first == second
    assert first[0].balance == 1_002.0
    assert first[0].closed_trades == 1
    assert first[1][0].state == PaperState.VIRTUAL_CLOSED


def test_paper_ledger_rejects_invalid_transition(tmp_path: Path) -> None:
    ledger = PaperLedger(tmp_path / "paper.db")
    with pytest.raises(ValueError, match="invalid paper transition"):
        ledger.append("p1", PaperState.VIRTUAL_OPEN, {"entry": 100.0})


def test_paper_ledger_marks_unrealized_pnl_with_symbol_value(tmp_path: Path) -> None:
    ledger = PaperLedger(tmp_path / "paper.db", initial_balance=1_000)
    ledger.append(
        "p1",
        PaperState.CANDIDATE,
        {"direction": "BUY", "strategy_id": "test", "stop": 99, "target": 103},
    )
    ledger.append("p1", PaperState.ACCEPTED, {"volume_lots": 0.01})
    ledger.append(
        "p1",
        PaperState.VIRTUAL_OPEN,
        {"entry": 100.0, "value_per_price_unit": 100.0},
    )
    account, _ = ledger.replay({"p1": 102.0})
    assert account.balance == 1_000.0
    assert account.equity == 1_002.0


def test_event_driven_paper_trader_uses_stop_first_and_never_calls_broker(
    tmp_path: Path,
) -> None:
    ledger = PaperLedger(tmp_path / "paper.db", initial_balance=1_000)
    trader = EventDrivenPaperTrader(ledger)
    state = trader.submit(
        "p1",
        {
            "direction": "BUY",
            "strategy_id": "test",
            "regime": "TRENDING_UP",
            "entry": 100.0,
            "stop": 99.0,
            "target": 102.0,
            "value_per_price_unit": 100.0,
        },
        ExpectedValueDecision(True, 0.2, 0.1, 0.02, ()),
        RiskDecision(True, 0.01, 1.0, ()),
        event_time="2026-01-01T00:00:00+00:00",
    )
    assert state == PaperState.VIRTUAL_OPEN
    state = trader.on_bar(
        "p1",
        event_time="2026-01-01T00:15:00+00:00",
        bid_open=100.0,
        bid_high=103.0,
        bid_low=98.0,
        bid_close=101.0,
        spread_price=0.2,
        transaction_costs=0.1,
    )
    assert state == PaperState.VIRTUAL_CLOSED
    account, positions = ledger.replay()
    assert positions[0].exit_price == 99.0
    assert account.balance == pytest.approx(998.9)


def test_virtual_profit_protection_moves_stop_to_breakeven(tmp_path: Path) -> None:
    ledger = PaperLedger(tmp_path / "breakeven.db", initial_balance=1_000)
    trader = EventDrivenPaperTrader(ledger)
    trader.submit(
        "p1",
        {
            "direction": "BUY",
            "strategy_id": "test",
            "regime": "TRENDING_UP",
            "entry": 100.0,
            "stop": 99.0,
            "target": 103.0,
            "value_per_price_unit": 100.0,
        },
        ExpectedValueDecision(True, 0.2, 0.1, 0.02, ()),
        RiskDecision(True, 0.01, 1.0, ()),
        event_time="2026-01-01T00:00:00+00:00",
    )

    state = trader.on_bar(
        "p1",
        event_time="2026-01-01T00:15:00+00:00",
        bid_open=100.0,
        bid_high=100.6,
        bid_low=99.5,
        bid_close=100.5,
        spread_price=0.2,
    )

    assert state == PaperState.VIRTUAL_OPEN
    _, positions = ledger.replay()
    assert positions[0].stop == 100.0
    assert positions[0].peak_favorable_price == 100.6
    event_count = len(ledger.events())
    trader.on_bar(
        "p1",
        event_time="2026-01-01T00:15:00+00:00",
        bid_open=100.0,
        bid_high=100.6,
        bid_low=99.5,
        bid_close=100.5,
        spread_price=0.2,
    )
    assert len(ledger.events()) == event_count


def test_virtual_profit_protection_trails_and_closes_on_opposing_signal(
    tmp_path: Path,
) -> None:
    ledger = PaperLedger(tmp_path / "trailing.db", initial_balance=1_000)
    trader = EventDrivenPaperTrader(ledger)
    trader.submit(
        "p1",
        {
            "direction": "BUY",
            "strategy_id": "test",
            "regime": "TRENDING_UP",
            "entry": 100.0,
            "stop": 99.0,
            "target": 103.0,
            "value_per_price_unit": 100.0,
        },
        ExpectedValueDecision(True, 0.2, 0.1, 0.02, ()),
        RiskDecision(True, 0.01, 1.0, ()),
        event_time="2026-01-01T00:00:00+00:00",
    )
    trader.on_bar(
        "p1",
        event_time="2026-01-01T00:15:00+00:00",
        bid_open=100.0,
        bid_high=101.5,
        bid_low=99.5,
        bid_close=101.4,
        spread_price=0.2,
        atr=0.4,
    )
    _, positions = ledger.replay()
    assert positions[0].stop == pytest.approx(101.1)

    state = trader.on_bar(
        "p1",
        event_time="2026-01-01T00:30:00+00:00",
        bid_open=101.4,
        bid_high=101.6,
        bid_low=101.2,
        bid_close=101.3,
        spread_price=0.2,
        opposing_signal=True,
        atr=0.4,
    )

    assert state == PaperState.VIRTUAL_CLOSED
    account, positions = ledger.replay()
    assert positions[0].exit_reason == "VIRTUAL_PROFIT_PROTECTION"
    assert account.realized_pnl == pytest.approx(1.3)
