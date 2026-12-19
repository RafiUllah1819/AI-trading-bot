from __future__ import annotations

import hashlib
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from goldbot.analysis.multi_timeframe import MultiTimeframeAnalyzer
from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import Decision, Timeframe
from goldbot.phase3.accounting import PaperAccountingSpec
from goldbot.phase3.domain import ExpectedValueDecision, PaperState
from goldbot.phase3.paper import EventDrivenPaperTrader, MarkPrice, PaperLedger
from goldbot.phase3.risk import (
    SymbolEconomics,
    VirtualAccountState,
    VirtualRiskConfig,
    VirtualRiskManager,
)
from goldbot.risk.profit import price_distance_for_profit
from goldbot.safety.demo_guard import DemoAccountGuard


def _consecutive_losses(positions: tuple[Any, ...]) -> int:
    closed = sorted(
        (position for position in positions if position.state == PaperState.VIRTUAL_CLOSED),
        key=lambda position: position.closed_at or "",
        reverse=True,
    )
    count = 0
    for position in closed:
        if position.realized_pnl >= 0:
            break
        count += 1
    return count


def run_auto_paper_cycle(settings: Settings) -> dict[str, Any]:
    """Run one automatic virtual cycle. This function cannot send an MT5 order."""
    required = (
        settings.phase3_enabled,
        settings.phase3_virtual_risk_enabled,
        settings.phase3_paper_trading_enabled,
        settings.phase3_auto_paper_enabled,
    )
    if not all(required):
        raise ValueError("automatic virtual paper trading feature flags are disabled")
    guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        check = guard.inspect_for_execution(account)
        if not check.allowed or account is None:
            raise ValueError("verified allowlisted MT5 demo account is required")
        counts = {
            Timeframe.H4: settings.h4_bars,
            Timeframe.H1: settings.h1_bars,
            Timeframe.M15: settings.m15_bars,
        }
        bars = {
            timeframe: only_closed_bars(gateway.bars(settings.symbol, timeframe, count), timeframe)
            for timeframe, count in counts.items()
        }
        tick = gateway.tick(settings.symbol)
        spec = gateway.symbol_spec(settings.symbol)

    minimum_target = price_distance_for_profit(
        target_profit=settings.fixed_target_usd,
        volume_lots=settings.fixed_target_volume_lots,
        tick_size=spec.tick_size,
        tick_value=spec.tick_value,
    )
    analysis = MultiTimeframeAnalyzer(
        settings.min_reward_risk,
        settings.max_spread_points,
        minimum_target,
    ).analyze(settings.symbol, bars)
    ledger = PaperLedger(
        settings.phase3_paper_db,
        settings.phase3_virtual_initial_balance,
        account.currency,
    )
    tick_time = datetime.fromtimestamp(int(tick["time_msc"]) / 1_000, tz=UTC)
    _, positions = ledger.replay()
    marks: dict[str, float | MarkPrice] = {
        position.position_id: MarkPrice(
            bid=float(tick["bid"]),
            ask=float(tick["ask"]),
            timestamp=tick_time.isoformat(),
        )
        for position in positions
        if position.state == PaperState.VIRTUAL_OPEN
    }
    virtual_account, positions = ledger.replay(
        marks,
        as_of=datetime.now(UTC),
    )
    monetary = PaperAccountingSpec(
        symbol=spec.name,
        account_currency=account.currency,
        profit_currency=spec.profit_currency or account.currency,
        tick_size=spec.tick_size,
        tick_value_profit=spec.tick_value_profit or spec.tick_value,
        tick_value_loss=spec.tick_value_loss or spec.tick_value,
        contract_size=spec.contract_size,
    )
    trader = EventDrivenPaperTrader(ledger, monetary)
    latest = bars[Timeframe.M15].iloc[-1]
    bar_close_time = pd.Timestamp(latest["time"]) + pd.Timedelta(minutes=15)
    spread_price = float(latest["spread"]) * spec.point
    managed: list[dict[str, str]] = []
    for position in positions:
        if position.state != PaperState.VIRTUAL_OPEN:
            continue
        if position.opened_at and bar_close_time <= pd.Timestamp(position.opened_at):
            continue
        opposing = (
            analysis.decision == Decision.SELL
            if position.direction == Decision.BUY.value
            else analysis.decision == Decision.BUY
        )
        state = trader.on_bar(
            position.position_id,
            event_time=bar_close_time.isoformat(),
            bid_open=float(latest["open"]),
            bid_high=float(latest["high"]),
            bid_low=float(latest["low"]),
            bid_close=float(latest["close"]),
            spread_price=spread_price,
            slippage_distance=settings.phase1_slippage_points * spec.point,
            opposing_signal=opposing,
            atr=float(analysis.feature_snapshot.get("m15_atr", 0.0)),
            breakeven_trigger_r=settings.phase3_breakeven_trigger_r,
            trail_trigger_r=settings.phase3_trail_trigger_r,
            trail_atr_multiple=settings.phase3_trail_atr_multiple,
        )
        managed.append({"position_id": position.position_id, "state": state.value})

    virtual_account, positions = ledger.replay(marks, as_of=datetime.now(UTC))
    opened: str | None = None
    plan = analysis.plan
    open_positions = [
        position for position in positions if position.state == PaperState.VIRTUAL_OPEN
    ]
    if plan is not None and not open_positions:
        entry = float(tick["ask"] if plan.direction == Decision.BUY else tick["bid"])
        if plan.entry_low <= entry <= plan.entry_high:
            today = datetime.now(UTC).date()
            daily_pnl = sum(
                position.realized_pnl
                for position in positions
                if position.closed_at
                and datetime.fromisoformat(position.closed_at).astimezone(UTC).date() == today
            )
            data_age = max(0.0, (datetime.now(UTC) - tick_time).total_seconds())
            risk = VirtualRiskManager(
                VirtualRiskConfig(risk_fraction=settings.phase3_virtual_risk_fraction)
            ).evaluate(
                VirtualAccountState(
                    balance=virtual_account.balance,
                    equity=virtual_account.equity,
                    peak_equity=virtual_account.peak_equity,
                    daily_realized_pnl=daily_pnl,
                    consecutive_losses=_consecutive_losses(positions),
                    open_risk_amount=virtual_account.open_risk_amount,
                    open_positions=virtual_account.open_positions,
                    market_data_age_seconds=data_age,
                    broker_connected=True,
                ),
                SymbolEconomics(
                    tick_size=spec.tick_size,
                    tick_value=spec.tick_value,
                    volume_min=spec.volume_min,
                    volume_max=min(spec.volume_max, settings.phase3_virtual_max_volume_lots),
                    volume_step=spec.volume_step,
                    tick_value_loss=spec.tick_value_loss or spec.tick_value,
                    contract_size=spec.contract_size,
                    profit_to_account_rate=1.0,
                ),
                stop_distance=abs(entry - plan.stop_loss),
                spread_points=(float(tick["ask"]) - float(tick["bid"])) / spec.point,
                expected_slippage_points=settings.phase1_slippage_points,
            )
            decision_time = analysis.timestamp.astimezone(UTC).isoformat()
            position_id = hashlib.sha256(
                f"AUTO_PAPER|{settings.symbol}|{decision_time}|{plan.direction.value}".encode()
            ).hexdigest()[:24]
            state = trader.submit(
                position_id,
                {
                    "direction": plan.direction.value,
                    "strategy_id": "approved_multitimeframe_rule",
                    "strategy_version": "1.0.0-paper",
                    "regime": analysis.regime,
                    "entry": entry,
                    "stop": plan.stop_loss,
                    "target": plan.take_profit,
                    "quality_probability": None,
                    "research_notes": [
                        "rule-only virtual experiment",
                        "candidate-quality model is not promoted",
                    ],
                },
                ExpectedValueDecision(True, None, None, 0.0, ()),
                risk,
                event_time=datetime.now(UTC).isoformat(),
            )
            if state == PaperState.VIRTUAL_OPEN:
                opened = position_id
    summary = ledger.summary()
    return {
        "decision": analysis.decision.value,
        "opened_virtual_position": opened,
        "managed_positions": managed,
        "paper": summary,
        "orders_available": False,
        "mode": "AUTOMATIC_VIRTUAL_PAPER_ONLY",
        "analysis": asdict(analysis),
    }
