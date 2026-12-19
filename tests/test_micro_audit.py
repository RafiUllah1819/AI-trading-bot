import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from goldbot.execution.demo import ExecutionResult
from goldbot.scalper.micro_audit import MicroScalperAuditLedger

NOW = datetime(2026, 11, 16, 15, 20, 50, tzinfo=UTC)


def test_backfill_ignores_legacy_null_details(tmp_path: Path) -> None:
    demo_db = tmp_path / "demo.db"
    with sqlite3.connect(demo_db) as connection:
        connection.execute(
            """CREATE TABLE execution_cycles (
            cycle_id INTEGER PRIMARY KEY, checked_at TEXT, status TEXT, reason TEXT,
            candidate_id TEXT, ticket INTEGER, details_json TEXT)"""
        )
        connection.execute(
            "INSERT INTO execution_cycles VALUES (1,?,?,?,?,?,?)",
            (NOW.isoformat(), "FILLED", "legacy", "old-1", 123, "null"),
        )
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    assert ledger.backfill_demo_cycles(demo_db) == 0


def _candidate(event: str = "micro-1") -> dict[str, object]:
    return {
        "event_id": event,
        "detection_timestamp": NOW.isoformat(),
        "direction": "SELL",
        "entry": 3869.13,
        "stop_loss": 3875.13,
        "take_profit": 3866.63,
    }


def test_reconcile_records_broker_prices_costs_and_attached_stop(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    result = ExecutionResult(
        "FILLED",
        "MT5 retcode 10009",
        "micro-1",
        1086454881,
        details={"stop_loss": 3875.13, "take_profit": 3866.63},
    )
    ledger.record_attempt(
        _candidate(),
        result,
        quote_time=NOW,
        bid=3869.13,
        ask=3869.68,
        pressure=-0.67,
        price_move=-1.83,
        tick_samples=20,
        context={"direction": "SELL", "available_at": NOW.isoformat()},
    )
    open_deal = SimpleNamespace(
        entry=0,
        type=1,
        price=3869.15,
        volume=0.01,
        commission=0.0,
        swap=0.0,
        fee=0.0,
        profit=0.0,
        reason=3,
        time=int(NOW.timestamp()) + 7200,
        order=1086454881,
        ticket=1070979094,
    )
    close_deal = SimpleNamespace(
        entry=1,
        type=0,
        price=3866.68,
        volume=0.01,
        commission=-0.1,
        swap=0.0,
        fee=0.0,
        profit=2.47,
        reason=5,
        time=int(NOW.timestamp()) + 7200 + 147,
        order=1086459707,
        ticket=1070983931,
    )
    opening_order = SimpleNamespace(ticket=1086454881, sl=3875.13)
    mt5 = SimpleNamespace(
        history_deals_get=lambda **_: (open_deal, close_deal),
        history_orders_get=lambda **_: (opening_order,),
    )
    assert ledger.reconcile(mt5, timestamp_offset_seconds=7200) == 1
    summary = ledger.summary(now=NOW)
    metrics = summary["performance"]
    assert metrics["trades"] == 1
    assert metrics["net_profit"] == 2.37
    assert metrics["all_stops_attached"] is True
    assert metrics["total_commission"] == -0.1
    assert metrics["average_holding_seconds"] == 147.0
    assert metrics["exit_reasons"] == {"TAKE_PROFIT": 1}
    trade = summary["recent_trades"][0]
    assert trade["actual_entry"] == 3869.15
    assert trade["actual_exit"] == 3866.68
    assert round(trade["entry_slippage"], 2) == -0.02
    assert round(trade["exit_slippage"], 2) == 0.05
    assert trade["mfe"] == 2.37


def test_direction_metrics_drawdown_and_consecutive_losses(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    with ledger.connect() as db:
        rows = [
            (1, "BUY", 2.5),
            (2, "SELL", -6.0),
            (3, "SELL", -3.0),
            (4, "BUY", 2.0),
        ]
        for ticket, direction, pnl in rows:
            db.execute(
                """INSERT INTO micro_trades(
                position_id,direction,volume,opened_at,closed_at,actual_entry,
                commission,swap,fee,gross_profit,net_profit,broker_sl_attached)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,1)""",
                (
                    ticket,
                    direction,
                    0.01,
                    NOW.isoformat(),
                    NOW.isoformat(),
                    4000,
                    0,
                    0,
                    0,
                    pnl,
                    pnl,
                ),
            )
    summary = ledger.summary(now=NOW)
    assert summary["performance"]["maximum_drawdown"] == 9.0
    assert summary["performance"]["maximum_consecutive_losses"] == 2
    assert summary["by_direction"]["BUY"]["trades"] == 2
    assert summary["by_direction"]["SELL"]["losses"] == 2


def test_broker_results_are_grouped_by_pkt_session_and_direction(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    rows = [
        (1, "BUY", "2026-11-24T02:00:00+00:00", 4.0),
        (2, "SELL", "2026-11-24T08:00:00+00:00", -6.0),
        (3, "BUY", "2026-11-24T13:00:00+00:00", 4.0),
        (4, "SELL", "2026-11-24T22:00:00+00:00", -6.0),
    ]
    with ledger.connect() as db:
        for ticket, direction, opened_at, pnl in rows:
            db.execute(
                """INSERT INTO micro_trades(
                position_id,direction,volume,opened_at,closed_at,actual_entry,
                commission,swap,fee,gross_profit,net_profit,broker_sl_attached,strategy)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    ticket,
                    direction,
                    0.01,
                    opened_at,
                    opened_at,
                    4000,
                    0,
                    0,
                    0,
                    pnl,
                    pnl,
                    1,
                    "tick_pressure_micro_scalper",
                ),
            )
    sessions = ledger.summary(now=NOW)["broker_session_performance"]
    assert sessions["MORNING"]["by_direction"]["BUY"]["net_profit"] == 4.0
    assert sessions["AFTERNOON"]["by_direction"]["SELL"]["net_profit"] == -6.0
    assert sessions["EVENING"]["overall"]["trades"] == 1
    assert sessions["OUTSIDE"]["overall"]["status"] == "INCONCLUSIVE"


def test_latest_stop_timestamp_uses_broker_confirmed_closed_trade(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    with ledger.connect() as db:
        for ticket, reason, seconds in (
            (1, "TAKE_PROFIT", 10),
            (2, "STOP_LOSS", 20),
            (3, "STOP_LOSS", 30),
        ):
            closed = datetime.fromtimestamp(NOW.timestamp() + seconds, UTC).isoformat()
            db.execute(
                """INSERT INTO micro_trades(
                position_id,direction,volume,opened_at,closed_at,actual_entry,
                commission,swap,fee,gross_profit,net_profit,exit_reason,
                broker_sl_attached) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,1)""",
                (
                    ticket,
                    "BUY",
                    0.01,
                    NOW.isoformat(),
                    closed,
                    4000,
                    0,
                    0,
                    0,
                    -6 if reason == "STOP_LOSS" else 4,
                    -6 if reason == "STOP_LOSS" else 4,
                    reason,
                ),
            )
    expected = datetime.fromtimestamp(NOW.timestamp() + 30, UTC)
    assert ledger.latest_stop_closed_at() == expected


def test_stop_exit_slippage_is_measured_against_stop_not_target(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    result = ExecutionResult(
        "FILLED",
        "ok",
        "micro-1",
        8,
        details={"stop_loss": 3994.0, "take_profit": 4002.5},
    )
    buy = {
        **_candidate(),
        "direction": "BUY",
        "entry": 4000.0,
        "stop_loss": 3994.0,
        "take_profit": 4002.5,
    }
    ledger.record_attempt(
        buy,
        result,
        quote_time=NOW,
        bid=3999.5,
        ask=4000.0,
        pressure=0.7,
        price_move=0.5,
        tick_samples=20,
        context={"direction": "BUY", "available_at": NOW.isoformat()},
    )
    open_deal = SimpleNamespace(
        entry=0,
        price=4000.0,
        volume=0.01,
        commission=0,
        swap=0,
        fee=0,
        profit=0,
        reason=3,
        time=int(NOW.timestamp()),
        order=8,
        ticket=80,
    )
    close_deal = SimpleNamespace(
        entry=1,
        price=3993.95,
        volume=0.01,
        commission=0,
        swap=0,
        fee=0,
        profit=-6.05,
        reason=4,
        time=int(NOW.timestamp()) + 60,
        order=9,
        ticket=81,
    )
    mt5 = SimpleNamespace(
        history_deals_get=lambda **_: (open_deal, close_deal),
        history_orders_get=lambda **_: (SimpleNamespace(ticket=8, sl=3994.0),),
    )
    ledger.reconcile(mt5, timestamp_offset_seconds=0)
    trade = ledger.summary(now=NOW)["recent_trades"][0]
    assert round(trade["exit_slippage"], 2) == 0.05


def test_other_exit_is_not_mislabeled_as_tp_slippage(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    result = ExecutionResult(
        "FILLED",
        "ok",
        "micro-1",
        8,
        details={"stop_loss": 3994.0, "take_profit": 4002.5},
    )
    buy = {
        **_candidate(),
        "direction": "BUY",
        "entry": 4000.0,
        "stop_loss": 3994.0,
        "take_profit": 4002.5,
    }
    ledger.record_attempt(
        buy,
        result,
        quote_time=NOW,
        bid=3999.5,
        ask=4000.0,
        pressure=0.7,
        price_move=0.5,
        tick_samples=20,
        context={"direction": "BUY", "available_at": NOW.isoformat()},
    )
    opened = SimpleNamespace(
        entry=0,
        price=4000.0,
        volume=0.01,
        commission=0,
        swap=0,
        fee=0,
        profit=0,
        reason=3,
        time=int(NOW.timestamp()),
        order=8,
        ticket=80,
    )
    active_close = SimpleNamespace(
        entry=1,
        price=4000.4,
        volume=0.01,
        commission=0,
        swap=0,
        fee=0,
        profit=0.4,
        reason=3,
        time=int(NOW.timestamp()) + 60,
        order=9,
        ticket=81,
    )
    mt5 = SimpleNamespace(
        history_deals_get=lambda **_: (opened, active_close),
        history_orders_get=lambda **_: (SimpleNamespace(ticket=8, sl=3994.0),),
    )
    ledger.reconcile(mt5, timestamp_offset_seconds=0)
    trade = ledger.summary(now=NOW)["recent_trades"][0]
    assert trade["exit_reason"] == "OTHER"
    assert trade["exit_slippage"] is None


def test_skip_reasons_are_aggregated_by_pakistan_day(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    ledger.record_skip("SPREAD_TOO_WIDE", NOW, "BUY")
    ledger.record_skip("SPREAD_TOO_WIDE", NOW, "BUY")
    summary = ledger.summary(now=NOW)
    assert summary["today_skip_counts"][0]["count"] == 2


def test_quality_warning_is_not_counted_as_a_skipped_trade(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    ledger.record_quality_observation("ENTRY_NEAR_SHORT_TERM_EXTREME_WARNING", NOW, "BUY")
    summary = ledger.summary(now=NOW)
    assert summary["today_skip_counts"] == []
    assert summary["today_quality_observations"] == [
        {
            "reason": "ENTRY_NEAR_SHORT_TERM_EXTREME_WARNING",
            "direction": "BUY",
            "count": 1,
            "last_at": NOW.isoformat(),
        }
    ]


def test_shadow_counts_deduplicate_across_strategies(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    base = {
        "strategy_version": "1-shadow",
        "expires_at": "2026-11-16T15:21:20+00:00",
        "direction": "BUY",
        "status": "QUALIFIED",
        "entry": 4000.5,
        "stop": 3994.5,
        "target": 4003.0,
        "reason": "qualified",
        "context": {},
    }
    first = {**base, "candidate_id": "a", "strategy": "fast_tick_momentum"}
    second = {**base, "candidate_id": "b", "strategy": "m1_trend_pullback"}
    assert (
        ledger.record_shadow_evaluation(
            first, now=NOW, has_open_position=False, duplicate_seconds=30, price_tolerance=0.3
        )
        == "QUALIFIED"
    )
    assert (
        ledger.record_shadow_evaluation(
            second, now=NOW, has_open_position=False, duplicate_seconds=30, price_tolerance=0.3
        )
        == "DUPLICATE"
    )
    summary = ledger.summary(now=NOW)
    counts = {row["strategy"]: row for row in summary["strategy_counts"]}
    assert counts["fast_tick_momentum"]["qualified"] == 1
    assert counts["m1_trend_pullback"]["duplicate"] == 1


def test_requested_protection_is_read_by_ticket(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    ledger.record_attempt(
        _candidate(),
        ExecutionResult("FILLED", "ok", "micro-1", 55),
        quote_time=NOW,
        bid=3869.13,
        ask=3869.68,
        pressure=-0.7,
        price_move=-0.5,
        tick_samples=20,
        context={"direction": "SELL", "available_at": NOW.isoformat()},
    )
    assert ledger.requested_protection(55) == (3875.13, 3866.63)


def test_open_trade_excursions_are_persisted(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    with ledger.connect() as db:
        db.execute(
            """INSERT INTO micro_trades(
            position_id,direction,volume,opened_at,actual_entry,broker_sl_attached)
            VALUES(?,?,?,?,?,1)""",
            (77, "BUY", 0.01, NOW.isoformat(), 4000.0),
        )
    for profit in (-1.2, 0.8, -2.4, 0.4):
        ledger.record_open_excursion(77, profit)
    with ledger.connect() as db:
        row = db.execute("SELECT mfe,mae FROM micro_trades WHERE position_id=77").fetchone()
    assert row is not None
    assert row["mfe"] == 0.8
    assert row["mae"] == -2.4


def test_direction_controls_default_then_persist_dashboard_override(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    initial = ledger.direction_controls(default_buy=True, default_sell=False)
    assert initial["buy_enabled"] is True
    assert initial["sell_enabled"] is False
    assert initial["updated_by"] == "environment-default"

    updated = ledger.set_direction_controls(
        buy_enabled=False,
        sell_enabled=True,
        now=NOW,
        updated_by="dashboard-demo-control",
    )
    assert updated["buy_enabled"] is False
    assert updated["sell_enabled"] is True
    assert updated["updated_by"] == "dashboard-demo-control"


def test_shadow_trade_outcome_is_marked_with_executable_bid(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    evaluation = {
        "candidate_id": "shadow-1",
        "strategy": "confirmed_buy_momentum_v2",
        "strategy_version": "2-shadow",
        "expires_at": "2026-11-16T15:21:20+00:00",
        "direction": "BUY",
        "status": "QUALIFIED",
        "entry": 4000.5,
        "stop": 3994.5,
        "target": 4002.5,
        "reason": "qualified",
        "context": {},
    }
    ledger.record_shadow_evaluation(
        evaluation,
        now=NOW,
        has_open_position=False,
        duplicate_seconds=30,
        price_tolerance=0.3,
    )
    assert (
        ledger.update_shadow_trades(
            now=NOW,
            bid=4002.5,
            ask=4003.0,
            volume=0.01,
            tick_size=0.01,
            tick_value=1.0,
        )
        == 1
    )
    metrics = ledger.summary(now=NOW)["shadow_performance"]["confirmed_buy_momentum_v2"]
    assert metrics["trades"] == 1
    assert metrics["wins"] == 1
    assert metrics["net_profit"] == 2.0


def test_shadow_target_fill_does_not_credit_favorable_overshoot(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    evaluation = {
        "candidate_id": "shadow-gap",
        "strategy": "fast_tick_momentum",
        "strategy_version": "1-shadow",
        "expires_at": "2026-11-16T15:21:20+00:00",
        "direction": "BUY",
        "status": "QUALIFIED",
        "entry": 4000.5,
        "stop": 3994.5,
        "target": 4002.5,
        "reason": "qualified",
        "context": {},
    }
    ledger.record_shadow_evaluation(
        evaluation,
        now=NOW,
        has_open_position=False,
        duplicate_seconds=30,
        price_tolerance=0.3,
    )
    ledger.update_shadow_trades(
        now=NOW,
        bid=4005.5,
        ask=4006.0,
        volume=0.01,
        tick_size=0.01,
        tick_value=1.0,
    )
    summary = ledger.summary(now=NOW)
    trade = summary["shadow_trades"][0]
    assert trade["exit_price"] == 4002.5
    assert trade["pnl"] == 2.0
    metrics = summary["shadow_performance"]["fast_tick_momentum"]
    assert metrics["net_profit"] == 2.0
    assert metrics["target_overshoot_adjustment"] == 0.0


def test_exit_variants_are_compared_without_changing_live_execution(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    evaluation = {
        "candidate_id": "exit-study",
        "strategy": "fast_tick_momentum",
        "strategy_version": "1-shadow",
        "expires_at": "2026-11-16T15:21:20+00:00",
        "direction": "BUY",
        "status": "QUALIFIED",
        "entry": 4000.5,
        "stop": 3994.5,
        "target": 4006.5,
        "reason": "qualified",
        "context": {},
    }
    ledger.record_shadow_evaluation(
        evaluation,
        now=NOW,
        has_open_position=False,
        duplicate_seconds=30,
        price_tolerance=0.3,
    )
    marks = (
        (4003.5, 4004.0),  # +$3 closes only the small-target variant.
        (4002.0, 4002.5),  # $1 retrace closes the profit-lock variant.
        (4000.5, 4001.0),  # breakeven-after-$2 closes at zero.
        (4006.5, 4007.0),  # control reaches the original target.
    )
    for bid, ask in marks:
        ledger.update_shadow_trades(
            now=NOW,
            bid=bid,
            ask=ask,
            volume=0.01,
            tick_size=0.01,
            tick_value=1.0,
        )
    result = ledger.summary(now=NOW)["exit_experiment_performance"]
    assert result["target_3_stop_6"]["net_profit"] == 3.0
    assert result["profit_lock_2_5_retrace_1"]["net_profit"] == 1.5
    assert result["breakeven_after_2"]["net_profit"] == 0.0
    assert result["control_6_6"]["net_profit"] == 6.0


def test_ema20_tracks_one_setup_and_counts_profit_after_the_two_dollar_exit(tmp_path: Path) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    entry = {
        "candidate_id": "ema20-first", "strategy": "m5_ema20_three_step",
        "strategy_version": "1-shadow", "expires_at": (NOW + timedelta(minutes=1)).isoformat(),
        "direction": "SELL", "status": "QUALIFIED", "entry": 4000., "stop": 4007.,
        "target": 3998., "reason": "qualified",
        "context": {"cross_bar": "cross-1", "pullback_bar": "pullback-1"},
    }
    controls = {"has_open_position": False, "duplicate_seconds": 30, "price_tolerance": 0.3}
    assert ledger.record_shadow_evaluation(entry, now=NOW, **controls) == "QUALIFIED"
    duplicate = {**entry, "candidate_id": "later-quote", "entry": 3999.9}
    assert ledger.record_shadow_evaluation(
        duplicate, now=NOW + timedelta(minutes=1), **controls,
    ) == "DUPLICATE"

    for minute, ask in ((2, 3998.), (3, 3996.), (4, 3993.75), (5, 4007.), (6, 3991.)):
        ledger.update_shadow_trades(
            now=NOW + timedelta(minutes=minute), bid=ask - 0.5, ask=ask,
            volume=0.01, tick_size=0.01, tick_value=1.0,
        )
    milestones = ledger.summary(now=NOW + timedelta(minutes=6))["ema20_profit_milestones"]
    assert [milestones[key] for key in ("tracked", "reached_2", "reached_4", "reached_6")] == [
        1, 1, 1, 1,
    ]
    row, = milestones["recent"]
    assert row["pnl"] == 2.0
    assert row["exit_reason"] == "TARGET"
    assert row["peak_profit"] == 6.25
    assert row["reached_2_at"] == (NOW + timedelta(minutes=2)).isoformat()
    assert row["reached_4_at"] == (NOW + timedelta(minutes=3)).isoformat()
    assert row["reached_6_at"] == (NOW + timedelta(minutes=4)).isoformat()
    assert row["finished_at"] == (NOW + timedelta(minutes=5)).isoformat()

    next_setup = {**entry, "candidate_id": "ema20-next", "context": {
        "cross_bar": "cross-2", "pullback_bar": "pullback-2",
    }}
    later = NOW + timedelta(minutes=7)
    assert ledger.record_shadow_evaluation(next_setup, now=later, **controls) == "QUALIFIED"
    ledger.update_shadow_trades(
        now=later + timedelta(minutes=11), bid=3989.5, ask=3990.,
        volume=0.01, tick_size=0.01, tick_value=1.0,
    )
    milestones = ledger.summary(now=later + timedelta(minutes=11))["ema20_profit_milestones"]
    row = milestones["recent"][0]
    assert row["candidate_id"] == "ema20-next"
    assert row["peak_profit"] == 0
    assert row["finished_at"] == (later + timedelta(minutes=10)).isoformat()


def test_shadow_performance_uses_complete_history_not_recent_display_limit(
    tmp_path: Path,
) -> None:
    ledger = MicroScalperAuditLedger(tmp_path / "micro.db")
    with ledger.connect() as db:
        db.execute(
            """INSERT INTO micro_shadow_trades(
            candidate_id,strategy,direction,entry,stop,target,opened_at,close_after,status,
            exit_at,exit_price,pnl,exit_reason,mfe,mae)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "older-other",
                "m1_trend_pullback",
                "BUY",
                4000.0,
                3994.0,
                4002.0,
                "2026-11-15T00:00:00+00:00",
                "2026-11-15T00:10:00+00:00",
                "CLOSED",
                "2026-11-15T00:01:00+00:00",
                4002.0,
                2.0,
                "TARGET",
                2.0,
                0.0,
            ),
        )
        for index in range(101):
            db.execute(
                """INSERT INTO micro_shadow_trades(
                candidate_id,strategy,direction,entry,stop,target,opened_at,close_after,status,
                exit_at,exit_price,pnl,exit_reason,mfe,mae)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    f"recent-{index}",
                    "reversed_tick_momentum",
                    "SELL",
                    4000.0,
                    4006.0,
                    3998.0,
                    f"2026-11-16T00:{index % 60:02d}:00+00:00",
                    f"2026-11-16T00:{index % 60:02d}:45+00:00",
                    "CLOSED",
                    f"2026-11-16T00:{index % 60:02d}:30+00:00",
                    3998.0,
                    2.0,
                    "TARGET",
                    2.0,
                    0.0,
                ),
            )
    summary = ledger.summary(now=NOW)
    assert len(summary["shadow_trades"]) == 30
    assert summary["shadow_performance"]["m1_trend_pullback"]["trades"] == 1
    assert summary["shadow_performance"]["m1_trend_pullback"]["net_profit"] == 2.0
    assert summary["shadow_performance"]["reversed_tick_momentum"]["trades"] == 101
