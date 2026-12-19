from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from goldbot.config import Settings
from goldbot.execution.demo import (
    DemoExecutionLedger,
    attempt_demo_execution,
    close_demo_position,
    protect_demo_position_at_breakeven,
    restore_demo_position_protection,
)
from goldbot.execution.ema_demo import EMA_CROSSOVER_DEMO_MAGIC
from goldbot.execution.rsi_demo import (
    RSI_REVERSE_ATR_STRATEGY,
    RSI_REVERSE_M5_FIXED_STRATEGY,
    promote_fresh_rsi_candidates,
)
from goldbot.execution.shadow_pullbacks import PULLBACK_DEMO_PIPELINE

NOW = datetime(2026, 11, 12, 13, 0, tzinfo=UTC)


def candidate(
    *,
    direction="SELL",
    entry=4000.0,
    stop=4010.0,
    target=3980.0,
    detected=None,
    status="QUALIFIED",
    event="a",
):
    detected = detected or NOW - timedelta(minutes=1)
    return {
        "event_id": event,
        "direction": direction,
        "entry": entry,
        "stop_loss": stop,
        "take_profit": target,
        "reward_risk": 2.0,
        "detection_timestamp": detected.isoformat(),
        "expiry": (NOW + timedelta(minutes=9)).isoformat(),
        "qualification_status": status,
    }


class FakeMT5:
    SYMBOL_TRADE_MODE_FULL = 4
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_SLTP = 6
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    TRADE_RETCODE_DONE = 10009

    def __init__(self):
        self.sent = []
        self.login = 100
        self.mode = 0
        self.terminal_allowed = True
        self.bid = 4000.0
        self.ask = 4000.5
        self.positions = []
        self.tick_time = int(NOW.timestamp() * 1000)

    def account_info(self):
        return SimpleNamespace(
            login=self.login,
            server="XM-Demo",
            trade_mode=self.mode,
            trade_allowed=True,
            trade_expert=True,
            balance=1000.0,
            equity=1000.0,
            currency="USD",
        )

    def terminal_info(self):
        return SimpleNamespace(trade_allowed=self.terminal_allowed)

    def symbol_info(self, symbol):
        return SimpleNamespace(
            trade_mode=4,
            point=0.01,
            trade_tick_size=0.01,
            trade_tick_value=0.10,
            trade_tick_value_loss=0.10,
            trade_stops_level=10,
            volume_step=0.01,
            volume_min=0.01,
            volume_max=1.0,
            digits=2,
        )

    def symbol_select(self, symbol, select):
        return True

    def positions_get(self, symbol):
        return self.positions

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=self.bid, ask=self.ask, time_msc=self.tick_time)

    def order_check(self, req):
        return SimpleNamespace(retcode=0)

    def order_send(self, req):
        self.sent.append(req)
        return SimpleNamespace(retcode=10009, order=998, deal=998)


def settings(tmp_path: Path, **updates):
    options = dict(
        allowed_demo_logins=(100,),
        allowed_demo_servers=("XM-Demo",),
        demo_execution_db=tmp_path / "demo.db",
        demo_auto_execution_enabled=True,
        demo_risk_fraction=0.005,
    )
    options.update(updates)
    return Settings(_env_file=None, **options)


def test_opt_in_required(tmp_path):
    s = Settings(_env_file=None, demo_auto_execution_enabled=False)
    mt5 = FakeMT5()
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW)
    assert result.status == "BLOCKED" and not mt5.sent


def test_fixed_pullback_demo_does_not_bypass_live_reward_risk(tmp_path):
    mt5 = FakeMT5()
    s = settings(tmp_path, demo_shadow_pullbacks_enabled=True, demo_risk_fraction=0.01)
    setup = {
        **candidate(stop=4015.0, target=3985.0), "reward_risk": 1.0,
        "strategy_name": "m1_trend_pullback", "pipeline": PULLBACK_DEMO_PIPELINE,
    }
    result = attempt_demo_execution(s, [setup], mt5=mt5, now=NOW)
    assert result.details["skip_reasons"] == {"live reward/risk or broker stop distance failed": 1}
    assert not mt5.sent
    unprotected = s.model_copy(update={"demo_daily_loss_limit_enabled": False})
    assert attempt_demo_execution(unprotected, [setup], mt5=mt5, now=NOW).status == "BLOCKED"
    other = {**setup, "strategy_name": "m5_ema_crossover"}
    assert attempt_demo_execution(s, [other], mt5=mt5, now=NOW).status == "SKIPPED"
    assert not mt5.sent


def test_reversed_rsi_uses_fixed_protection_and_requires_its_demo_flag(tmp_path):
    for source, expected_side, expected_sl, expected_tp in [
        ("BUY", FakeMT5.ORDER_TYPE_SELL, 4008.0, 3998.0),
        ("SELL", FakeMT5.ORDER_TYPE_BUY, 3992.5, 4002.5),
    ]:
        original = {
            **candidate(direction=source),
            "pipeline": "RSI_REVERSAL_SHADOW",
            "strategy_name": "m5_rsi14_reversal_shadow",
            "source_timeframe": "M5",
        }
        promoted = promote_fresh_rsi_candidates(
            [original], now=NOW, max_age_seconds=360, reverse_reversal=True,
        )
        assert original["direction"] == source
        assert promoted[0]["source_direction"] == source
        mt5 = FakeMT5()
        s = settings(
            tmp_path / source, rsi_reversal_demo_enabled=True, demo_fixed_profit_target_usd=None,
        )
        assert attempt_demo_execution(s, promoted, mt5=mt5, now=NOW).status == "SKIPPED"
        assert not mt5.sent
        s = s.model_copy(update={"rsi_reverse_demo_enabled": True})
        result = attempt_demo_execution(s, promoted, mt5=mt5, now=NOW)
        assert result.status == "FILLED"
        assert mt5.sent[0]["type"] == expected_side
        assert mt5.sent[0]["sl"] == expected_sl
        assert mt5.sent[0]["tp"] == expected_tp


def test_demo_only_guard_blocks_real_and_wrong_login(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.mode = 2
    assert attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW).status == "BLOCKED"
    mt5.mode = 0
    mt5.login = 200
    assert attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW).status == "BLOCKED"
    assert not mt5.sent


def test_reversed_rsi_atr_preserves_opposite_stop_and_reprices_target(tmp_path):
    for source, opposite_stop, expected_side, expected_target in (
        ("BUY", 4007.0, FakeMT5.ORDER_TYPE_SELL, 3989.5),
        ("SELL", 3993.5, FakeMT5.ORDER_TYPE_BUY, 4011.0),
    ):
        original = {
            **candidate(direction=source),
            "pipeline": "RSI_REVERSAL_SHADOW",
            "strategy_name": "m5_rsi14_reversal_shadow",
            "source_timeframe": "M5",
            "rsi_reversed_stop": opposite_stop,
        }
        promoted = promote_fresh_rsi_candidates(
            [original], now=NOW, max_age_seconds=360, reverse_atr_m5=True,
        )
        s = settings(
            tmp_path / source, rsi_reversal_demo_enabled=True, demo_fixed_profit_target_usd=None,
        )
        mt5 = FakeMT5()
        assert attempt_demo_execution(s, promoted, mt5=mt5, now=NOW).status == "SKIPPED"
        assert not mt5.sent
        s = s.model_copy(update={"rsi_reverse_atr_demo_enabled": True})
        s = s.model_copy(update={"rsi_reversed_m5_demo_only": True})
        assert attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW).status == "SKIPPED"
        assert not mt5.sent
        result = attempt_demo_execution(s, promoted, mt5=mt5, now=NOW)
        assert result.status == "FILLED"
        assert result.details["strategy"] == RSI_REVERSE_ATR_STRATEGY
        assert result.details["source_direction"] == source
        assert mt5.sent[0]["type"] == expected_side
        assert mt5.sent[0]["sl"] == opposite_stop
        assert mt5.sent[0]["tp"] == expected_target
        assert mt5.sent[0]["volume"] <= 0.01


def test_only_reversed_m5_fixed_uses_two_point_target_and_seven_point_stop(tmp_path):
    for source, expected_side, expected_sl, expected_tp in (
        ("BUY", FakeMT5.ORDER_TYPE_SELL, 4007.0, 3998.0),
        ("SELL", FakeMT5.ORDER_TYPE_BUY, 3993.5, 4002.5),
    ):
        original = {
            **candidate(direction=source),
            "pipeline": "RSI_REVERSAL_SHADOW",
            "strategy_name": "m5_rsi14_reversal_shadow",
            "source_timeframe": "M5",
            "rsi_reversed_stop": 4007.0 if source == "BUY" else 3993.5,
        }
        new = promote_fresh_rsi_candidates(
            [original], now=NOW, max_age_seconds=360, reverse_fixed_m5=True,
        )
        atr = promote_fresh_rsi_candidates(
            [original], now=NOW, max_age_seconds=360, reverse_atr_m5=True,
        )
        mt5 = FakeMT5()
        s = settings(
            tmp_path / source, rsi_reversal_demo_enabled=True, demo_fixed_profit_target_usd=None,
            rsi_reverse_atr_demo_enabled=True, rsi_reverse_m5_fixed_demo_enabled=True,
            rsi_reversed_m5_demo_only=True,
        )
        assert attempt_demo_execution(s, atr, mt5=mt5, now=NOW).status == "SKIPPED"
        assert not mt5.sent
        result = attempt_demo_execution(s, [*new, *atr], mt5=mt5, now=NOW)
        assert result.status == "FILLED"
        assert result.details["strategy"] == RSI_REVERSE_M5_FIXED_STRATEGY
        assert len(mt5.sent) == 1
        assert mt5.sent[0]["type"] == expected_side
        assert mt5.sent[0]["sl"] == expected_sl
        assert mt5.sent[0]["tp"] == expected_tp
        assert mt5.sent[0]["volume"] <= 0.01


def test_freshness_and_entry_gate(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    old = candidate(detected=NOW - timedelta(minutes=20))
    assert attempt_demo_execution(s, [old], mt5=mt5, now=NOW).status == "SKIPPED"
    mt5.bid = 3990
    mt5.ask = 3990.5
    assert attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW).status == "SKIPPED"
    assert not mt5.sent


def test_shadow_only_candidate_never_reaches_demo_execution(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    shadow = candidate()
    shadow["execution_eligible"] = False
    result = attempt_demo_execution(s, [shadow], mt5=mt5, now=NOW)
    assert result.status == "SKIPPED"
    assert not mt5.sent


def test_research_pipeline_never_reaches_demo_execution(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    research = candidate()
    research["pipeline"] = "WEIGHTED_RESEARCH"
    research["execution_eligible"] = True
    result = attempt_demo_execution(s, [research], mt5=mt5, now=NOW)
    assert result.status == "SKIPPED"
    assert not mt5.sent


def test_one_broker_order_only_and_dedupe(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    first = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW)
    assert first.status == "FILLED", first
    assert len(mt5.sent) == 1
    assert mt5.sent[0]["sl"] == 4010.0 and mt5.sent[0]["tp"] == 3980.0
    repeated = attempt_demo_execution(s, [candidate(event="b")], mt5=mt5, now=NOW)
    assert repeated.status == "SKIPPED"
    assert len(mt5.sent) == 1


def test_invalid_live_rr_and_spread(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.ask = 4002
    assert attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW).status == "BLOCKED"
    mt5.ask = 4000.5
    setup = candidate(entry=4000, target=3991.0)
    assert attempt_demo_execution(s, [setup], mt5=mt5, now=NOW).status == "SKIPPED"
    assert not mt5.sent


def test_daily_loss_limit(tmp_path):
    ledger = DemoExecutionLedger(tmp_path / "demo.db")
    ok, _ = ledger.reserve("first", "1", NOW, equity=1000, daily_limit=0.01)
    assert ok
    ok, reason = ledger.reserve("second", "2", NOW, equity=989, daily_limit=0.01)
    assert not ok and "daily" in reason


def test_conservative_lot_size_rejects_broker_minimum(tmp_path):
    s = settings(tmp_path, demo_risk_fraction=0.0005)
    mt5 = FakeMT5()
    assert attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW).status == "SKIPPED"
    assert not mt5.sent


def test_existing_position_blocks(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.positions = [object()]
    assert attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW).status == "SKIPPED"
    assert not mt5.sent


def test_buy_side_supported_and_order_geometry(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    good_buy = candidate(direction="BUY", entry=4000.5, stop=3990.5, target=4021.0)
    result = attempt_demo_execution(s, [good_buy], mt5=mt5, now=NOW)
    assert result.status == "FILLED", result
    assert mt5.sent[0]["type"] == mt5.ORDER_TYPE_BUY
    assert mt5.sent[0]["sl"] == 3990.5
    assert mt5.sent[0]["tp"] == 4021.0


def test_rsi_buy_target_is_repriced_from_executable_ask(tmp_path):
    s = settings(tmp_path, min_reward_risk=1.5)
    mt5 = FakeMT5()
    rsi_buy = candidate(direction="BUY", entry=4000.0, stop=3990.0, target=4015.0)
    rsi_buy["reward_risk"] = 1.5
    rsi_buy["reprice_target_at_execution"] = True
    result = attempt_demo_execution(s, [rsi_buy], mt5=mt5, now=NOW)
    assert result.status == "FILLED", result
    assert mt5.sent[0]["price"] == 4000.5
    assert mt5.sent[0]["sl"] == 3990.0
    assert mt5.sent[0]["tp"] == 4016.25
    assert result.details["target_repriced_at_execution"] is True


def test_ema_demo_requires_protections_and_retains_at_least_1_5r(tmp_path):
    s = settings(
        tmp_path,
        ema_crossover_demo_enabled=True,
        phase2_ema_crossover_enabled=True,
        demo_magic_number=EMA_CROSSOVER_DEMO_MAGIC,
        min_reward_risk=1.5,
    )
    mt5 = FakeMT5()
    ema = candidate(direction="BUY", entry=4000.50, stop=3999.49, target=4002.02)
    ema.update(pipeline="EMA_CROSSOVER_DEMO", reward_risk=1.5, reprice_target_at_execution=True)
    blocked = attempt_demo_execution(
        s.model_copy(update={"demo_daily_loss_limit_enabled": False}), [ema], mt5=mt5, now=NOW,
    )
    assert blocked.status == "SKIPPED"
    assert not mt5.sent
    accepted = attempt_demo_execution(s, [ema], mt5=mt5, now=NOW)
    assert accepted.status == "FILLED", accepted
    assert mt5.sent[0]["magic"] == EMA_CROSSOVER_DEMO_MAGIC
    assert mt5.sent[0]["sl"] == 3999.49
    assert mt5.sent[0]["tp"] == 4002.02


def test_cross_only_ema_reanchors_protection_and_keeps_position_risk_limit(tmp_path):
    s = settings(
        tmp_path,
        ema_crossover_demo_enabled=True,
        ema_crossover_demo_cross_only=True,
        phase2_ema_crossover_enabled=True,
        demo_magic_number=EMA_CROSSOVER_DEMO_MAGIC,
    )
    mt5 = FakeMT5()
    ema = candidate(direction="BUY", entry=3990.0, stop=3986.0, target=3998.0)
    ema.update(pipeline="EMA_CROSSOVER_DEMO", reprice_target_at_execution=True)
    filtered = s.model_copy(update={"ema_crossover_demo_cross_only": False})
    assert attempt_demo_execution(filtered, [ema], mt5=mt5, now=NOW).status == "SKIPPED"
    high_risk = {**ema, "stop_loss": 3910.0}
    result = attempt_demo_execution(s, [high_risk], mt5=mt5, now=NOW)
    assert result.details["skip_reasons"] == {"broker minimum lot exceeds risk budget": 1}
    assert not mt5.sent
    assert attempt_demo_execution(s, [ema], mt5=mt5, now=NOW).status == "FILLED"
    assert mt5.sent[0]["sl"] == 3996.5
    assert mt5.sent[0]["tp"] == 4008.5


def test_demo_close_only_manages_goldbot_owned_position(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.positions = [
        SimpleNamespace(
            ticket=77,
            magic=s.demo_magic_number,
            type=mt5.ORDER_TYPE_BUY,
            volume=0.01,
            profit=1.2,
        )
    ]
    result = close_demo_position(
        s, position_ticket=77, reason="MICRO_PROFIT_LOCK", mt5=mt5, now=NOW
    )
    assert result.status == "CLOSED"
    assert mt5.sent[0]["position"] == 77
    assert mt5.sent[0]["type"] == mt5.ORDER_TYPE_SELL
    mt5.sent.clear()
    mt5.positions[0].magic = 123
    blocked = close_demo_position(
        s, position_ticket=77, reason="MICRO_PROFIT_LOCK", mt5=mt5, now=NOW
    )
    assert blocked.status == "BLOCKED"
    assert not mt5.sent


def test_missing_broker_stop_can_be_restored_only_for_owned_demo_position(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.positions = [
        SimpleNamespace(
            ticket=88,
            magic=s.demo_magic_number,
            type=mt5.ORDER_TYPE_BUY,
            volume=0.01,
            profit=-1.0,
            sl=0.0,
            tp=4005.0,
        )
    ]
    result = restore_demo_position_protection(
        s,
        position_ticket=88,
        stop_loss=3990.0,
        take_profit=4010.0,
        mt5=mt5,
        now=NOW,
    )
    assert result.status == "PROTECTED"
    assert mt5.sent[0]["action"] == mt5.TRADE_ACTION_SLTP
    assert mt5.sent[0]["sl"] == 3990.0


def test_breakeven_protection_moves_buy_stop_to_entry_and_preserves_tp(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.bid = 4001.5
    mt5.ask = 4002.0
    mt5.positions = [
        SimpleNamespace(
            ticket=89,
            magic=s.demo_magic_number,
            type=mt5.ORDER_TYPE_BUY,
            volume=0.01,
            profit=1.0,
            sl=3994.0,
            tp=4002.5,
            price_open=4000.0,
        )
    ]
    result = protect_demo_position_at_breakeven(s, position_ticket=89, mt5=mt5, now=NOW)
    assert result.status == "PROTECTED"
    assert mt5.sent[0]["action"] == mt5.TRADE_ACTION_SLTP
    assert mt5.sent[0]["sl"] == 4000.0
    assert mt5.sent[0]["tp"] == 4002.5


def test_breakeven_protection_is_symmetric_and_never_loosens_sell_stop(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.bid = 3998.0
    mt5.ask = 3998.5
    mt5.positions = [
        SimpleNamespace(
            ticket=90,
            magic=s.demo_magic_number,
            type=mt5.ORDER_TYPE_SELL,
            volume=0.01,
            profit=1.0,
            sl=3999.5,
            tp=3997.5,
            price_open=4000.0,
        )
    ]
    result = protect_demo_position_at_breakeven(s, position_ticket=90, mt5=mt5, now=NOW)
    assert result.status == "PROTECTED"
    assert result.reason == "broker SL is already at or beyond the requested profit floor"
    assert mt5.sent == []


def test_positive_profit_floor_advances_stop_beyond_entry(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.bid = 4002.0
    mt5.ask = 4002.5
    mt5.positions = [
        SimpleNamespace(
            ticket=91,
            magic=s.demo_magic_number,
            type=mt5.ORDER_TYPE_BUY,
            volume=0.01,
            profit=1.5,
            sl=4000.0,
            tp=4003.0,
            price_open=4000.0,
        )
    ]
    result = protect_demo_position_at_breakeven(
        s, position_ticket=91, locked_profit_usd=0.05, mt5=mt5, now=NOW
    )
    assert result.status == "PROTECTED"
    assert result.reason == "broker SL advanced to a positive profit floor"
    assert mt5.sent[0]["sl"] == 4000.5
    assert mt5.sent[0]["tp"] == 4003.0


def test_dry_run_never_calls_order_send_or_reserves(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW, dry_run=True)
    assert result.status == "READY_DEMO_ONLY", result
    assert result.details["direction"] == "SELL"
    assert result.details["estimated_stop_risk_usd"] > 0
    assert mt5.sent == []
    assert not s.demo_execution_db.exists()


def test_skip_reason_explains_minimum_lot(tmp_path):
    s = settings(tmp_path, demo_risk_fraction=0.0005)
    mt5 = FakeMT5()
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW, dry_run=True)
    assert result.status == "SKIPPED"
    assert result.details["skip_reasons"]["broker minimum lot exceeds risk budget"] == 1
    assert not mt5.sent


def test_skip_reason_explains_missed_entry(tmp_path):
    s = settings(tmp_path)
    mt5 = FakeMT5()
    mt5.bid = 3990
    mt5.ask = 3990.5
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW, dry_run=True)
    assert result.details["skip_reasons"]["quote moved beyond entry tolerance"] == 1
    assert not mt5.sent


def test_unprotected_mode_demo_only_sends_min_lot_without_sl(tmp_path):
    s = settings(tmp_path, demo_unprotected_test_mode=True, demo_risk_fraction=0.0005)
    mt5 = FakeMT5()
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW)
    assert result.status == "FILLED", result
    assert len(mt5.sent) == 1
    assert mt5.sent[0]["volume"] == 0.01
    assert mt5.sent[0]["sl"] == 0.0
    assert mt5.sent[0]["tp"] == 3980.0
    assert "TEST UNSAFE" in mt5.sent[0]["comment"]


def test_unprotected_mode_still_blocks_real_accounts(tmp_path):
    s = settings(tmp_path, demo_unprotected_test_mode=True)
    mt5 = FakeMT5()
    mt5.mode = 2
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW)
    assert result.status == "BLOCKED"
    assert not mt5.sent


def test_unprotected_mode_still_blocks_duplicates(tmp_path):
    s = settings(tmp_path, demo_unprotected_test_mode=True)
    mt5 = FakeMT5()
    assert attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW).status == "FILLED"
    assert (
        attempt_demo_execution(s, [candidate(event="second")], mt5=mt5, now=NOW).status == "SKIPPED"
    )
    assert len(mt5.sent) == 1


def test_unprotected_mode_still_rejects_missed_entry(tmp_path):
    s = settings(tmp_path, demo_unprotected_test_mode=True)
    mt5 = FakeMT5()
    mt5.bid, mt5.ask = 3990.0, 3990.5
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW)
    assert result.status == "SKIPPED"
    assert mt5.sent == []


def test_daily_limit_bypass_only_when_requested(tmp_path):
    ledger = DemoExecutionLedger(tmp_path / "equity.db")
    assert ledger.reserve("a", "a", NOW, equity=1000, daily_limit=0.01)[0]
    assert not ledger.reserve("b", "b", NOW, equity=900, daily_limit=0.01)[0]
    assert ledger.reserve("c", "c", NOW, equity=900, daily_limit=0.01, ignore_daily_limit=True)[0]


def test_fixed_six_dollar_profit_target_preserves_protective_stop(tmp_path):
    s = settings(tmp_path, demo_fixed_profit_target_usd=6.0)
    mt5 = FakeMT5()
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW)
    assert result.status == "FILLED", result
    assert mt5.sent[0]["sl"] == 4010.0
    # Fake broker: 0.01 lot * $0.10/tick and 0.01 tick size => $6 is $60.
    assert mt5.sent[0]["tp"] == 3940.0


def test_daily_loss_gate_can_be_disabled_without_unprotected_mode(tmp_path):
    s = settings(tmp_path, demo_daily_loss_limit_enabled=False)
    mt5 = FakeMT5()
    ledger = DemoExecutionLedger(s.demo_execution_db)
    assert ledger.reserve("earlier", "earlier", NOW, equity=1000, daily_limit=0.01)[0]
    mt5.account_info = lambda: SimpleNamespace(
        login=100,
        server="XM-Demo",
        trade_mode=0,
        trade_allowed=True,
        trade_expert=True,
        balance=900.0,
        equity=900.0,
        currency="USD",
    )
    result = attempt_demo_execution(s, [candidate()], mt5=mt5, now=NOW)
    assert result.status == "FILLED", result
    assert mt5.sent[0]["sl"] == 4010.0
