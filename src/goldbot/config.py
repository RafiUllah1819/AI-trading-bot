from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings. Order execution is intentionally absent in Phase 1."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="GOLDBOT_",
        extra="ignore",
    )

    # Explicit opt-in; never used by the read-only monitor or FastAPI dashboard.
    demo_auto_execution_enabled: bool = False
    demo_shadow_pullbacks_enabled: bool = False
    demo_shadow_portfolio_enabled: bool = False
    # Move an XM portfolio trade to breakeven after 0.75R. Off since 2026-12-17: no test benefit.
    demo_portfolio_breakeven_enabled: bool = False
    # Pakistan hours (0-23) in which the XM portfolio route opens nothing. Shadow records all hours.
    demo_portfolio_blocked_hours: tuple[int, ...] = Field(default_factory=tuple)
    # Per-strategy Pakistan entry hours excluded from the practice portfolio and its XM follower.
    # Source shadow journals still record these hours so the evidence can be re-evaluated.
    demo_portfolio_strategy_blocked_hours: dict[str, tuple[int, ...]] = Field(
        default_factory=dict,
    )
    # After a portfolio loss, ignore new entries briefly so an immediate opposite signal cannot
    # turn one whipsaw into two losses. Zero preserves the legacy behavior.
    demo_portfolio_loss_cooldown_minutes: int = Field(default=0, ge=0, le=240)
    # XM copies of M5 EMA/VWAP: close on a candle reversal in profit, and run past 1:1.
    demo_vwap_reversal_exit_enabled: bool = False
    # All XM portfolio copies: SL at support/resistance, TP 1:1, and profit protection from +$5.
    demo_portfolio_structure_exits_enabled: bool = False
    # Forward-only shadow A/B test; never changes the original journal or submits an order.
    portfolio_breakeven_shadow_enabled: bool = False
    # M5 EMA/VWAP practice exit: BE at +$5, lock +$5 at +$8; never used by XM.
    vwap_profit_lock_shadow_enabled: bool = False
    # Practice portfolio only, M5 EMA/VWAP: SL behind the last 20 M5 candles, TP 1:1, no lock.
    vwap_swing_exit_shadow_enabled: bool = False
    # Practice portfolio only, every strategy: TP as far as the SL, breakeven at 75% of the way.
    shadow_portfolio_one_r_breakeven_enabled: bool = False
    # Strategy names the shadow portfolio may admit and the demo follower may mirror.
    # Their order is the demo's priority when several enter together.
    # Empty keeps the original behavior (every portfolio source is eligible).
    demo_portfolio_strategies: tuple[str, ...] = Field(default_factory=tuple)
    # Strategies only the practice portfolio may also admit. The XM route never reads this list.
    shadow_portfolio_extra_strategies: tuple[str, ...] = Field(default_factory=tuple)
    # Separate opt-in route: several strategies, several open 0.01-lot demo trades.
    demo_multi_strategy_enabled: bool = False
    demo_multi_strategies: tuple[str, ...] = Field(default_factory=tuple)
    demo_multi_max_per_strategy: int = Field(default=2, ge=1, le=3)
    demo_multi_max_open: int = Field(default=4, ge=1, le=6)
    demo_multi_max_open_risk_fraction: float = Field(default=0.04, gt=0, le=0.06)
    # Demo only: opt-in testing of order plumbing, never a strategy performance mode.
    demo_unprotected_test_mode: bool = False
    demo_execution_db: Path = Path("data/demo_execution/demo_orders.db")
    demo_risk_fraction: float = Field(default=0.0025, gt=0, le=0.01)
    demo_daily_equity_loss_fraction: float = Field(default=0.01, gt=0, le=0.03)
    # Demo-execution experiment controls. Disabling the daily gate never disables
    # account allowlisting, quote freshness, duplicate protection or protective stops.
    demo_daily_loss_limit_enabled: bool = True
    demo_fixed_profit_target_usd: float | None = Field(default=None, gt=0, le=100.0)
    demo_max_open_positions: int = Field(default=1, ge=1, le=2)
    demo_max_lot: float = Field(default=0.01, gt=0, le=0.10)
    demo_max_signal_age_seconds: int = Field(default=360, ge=60, le=900)
    demo_duplicate_window_seconds: int = Field(default=900, ge=15, le=900)
    demo_max_tick_age_seconds: int = Field(default=15, ge=1, le=60)
    # Opt-in adjustment for brokers confirmed to encode server-local wall time as UTC timestamps.
    mt5_tick_timestamp_offset_seconds: int = Field(default=0, ge=-43200, le=43200)
    # Separate explicit adjustment for OHLC bar epochs. Never infer this silently.
    mt5_bar_timestamp_offset_seconds: int = Field(default=0, ge=-43200, le=43200)
    demo_max_entry_gap_usd: float = Field(default=1.0, gt=0, le=5)
    demo_max_entry_gap_r: float = Field(default=0.2, gt=0, le=0.5)
    demo_deviation_points: int = Field(default=20, ge=0, le=100)
    demo_magic_number: int = 26011201
    symbol: str = "XAUUSD"
    mt5_path: str | None = None
    oanda_practice_token: SecretStr | None = None
    allowed_demo_logins: tuple[int, ...] = Field(default_factory=tuple)
    allowed_demo_servers: tuple[str, ...] = Field(default_factory=tuple)
    audit_log: Path = Path("logs/audit.jsonl")
    min_reward_risk: float = Field(default=1.5, ge=1.0, le=5.0)
    max_spread_points: int = Field(default=80, ge=1)
    fixed_target_usd: float = Field(default=8.0, ge=1.0, le=100.0)
    fixed_target_volume_lots: float = Field(default=0.01, ge=0.01, le=1.0)
    snapshot_dir: Path = Path("data/snapshots")
    snapshot_h4_bars: int = Field(default=1_000, ge=250)
    snapshot_h1_bars: int = Field(default=3_000, ge=250)
    snapshot_m15_bars: int = Field(default=15_000, ge=500)
    shadow_db: Path = Path("data/shadow/shadow.db")
    shadow_horizon_bars: int = Field(default=24, ge=4, le=96)
    phase1_m5_enabled: bool = False
    phase1_evaluation_enabled: bool = False
    phase1_benchmark_freeze_enabled: bool = False
    phase1_corrected_strategy_enabled: bool = False
    phase1_execution_labels_enabled: bool = False
    phase1_event_purging_enabled: bool = False
    # Read-only virtual tracking for qualified conservative Phase 1 plans.
    # This never grants broker execution authority.
    phase1_shadow_tracking_enabled: bool = False
    phase1_shadow_db: Path = Path("data/shadow/phase1_virtual.sqlite")
    phase1_slippage_points: float = Field(default=5.0, ge=0.0, le=100.0)
    phase1_maximum_entry_gap_atr: float = Field(default=1.0, gt=0.0, le=10.0)
    phase2_enabled: bool = False
    phase2_structure_enabled: bool = False
    phase2_regime_enabled: bool = False
    phase2_router_enabled: bool = False
    phase2_shadow_enabled: bool = False
    phase2_evaluation_enabled: bool = False
    phase2_pivot_radius: int = Field(default=2, ge=1, le=10)
    phase2_event_expiry_bars: int = Field(default=8, ge=2, le=96)
    phase2_regime_persistence: int = Field(default=3, ge=1, le=24)
    phase3_enabled: bool = False
    phase3_diagnostics_enabled: bool = False
    phase3_candidate_ml_enabled: bool = False
    phase3_expected_value_enabled: bool = False
    phase3_virtual_risk_enabled: bool = False
    phase3_paper_trading_enabled: bool = False
    phase3_auto_paper_enabled: bool = False
    phase3_dashboard_enabled: bool = False
    phase3_virtual_initial_balance: float = Field(default=10_000.0, gt=0)
    phase3_virtual_risk_fraction: float = Field(default=0.005, gt=0, le=0.02)
    phase3_virtual_max_volume_lots: float = Field(default=0.01, ge=0.01, le=1.0)
    phase3_paper_db: Path = Path("data/paper/phase3_paper.db")
    phase3_breakeven_trigger_r: float = Field(default=0.5, gt=0.0, le=5.0)
    phase3_trail_trigger_r: float = Field(default=1.0, gt=0.0, le=10.0)
    phase3_trail_atr_multiple: float = Field(default=0.75, gt=0.0, le=10.0)
    timeframe_study_enabled: bool = False
    intraday_opportunity_study_enabled: bool = False
    experimental_signal_feed_enabled: bool = False
    experimental_phase2_feed_enabled: bool = False
    experimental_phase5_feed_enabled: bool = False
    experimental_intraday_confirmation_enabled: bool = False
    # Shadow-only M15 momentum challengers (bar-confirmed, and bar-confirmed + session).
    experimental_momentum_variants_enabled: bool = False
    # Shadow-only opening-range breakout anchored to the real London/New York opens.
    experimental_orb_local_open_enabled: bool = False
    # Simple RSI(14) recovery-cross research inspired by an MT5 EA tutorial.
    # It is shadow-only and has no route to broker execution.
    rsi_reversal_research_enabled: bool = False
    dual_rsi_research_enabled: bool = False
    rsi_reversal_require_ema_trend: bool = False
    # Experimental M5 BUY confirmation; always shadow-only and never promoted.
    rsi_sweep_mss_research_enabled: bool = False
    # Explicit opt-in for the protected XM DEMO monitor only.
    rsi_sweep_mss_demo_enabled: bool = False
    # Explicit broker-order opt-in for the dedicated RSI-only XM demo monitor.
    # The research feed and dashboard never invoke this route themselves.
    rsi_reversal_demo_enabled: bool = False
    rsi_reverse_demo_enabled: bool = False
    rsi_reverse_atr_demo_enabled: bool = False
    rsi_reverse_m5_fixed_demo_enabled: bool = False
    rsi_reversed_m5_demo_only: bool = False
    # Replays only fully closed candle pairs after a monitor interruption.
    # Event IDs deduplicate repeated scans; no broker execution is possible.
    rsi_reversal_backfill_hours: int = Field(default=24, ge=1, le=168)
    h1_confirmation_study_enabled: bool = False
    ict_smc_research_enabled: bool = False
    ict_smc_study_enabled: bool = False
    fibonacci_engulfing_research_enabled: bool = False
    fibonacci_engulfing_reward_risk: float = Field(default=1.5, ge=1.0, le=5.0)
    fibonacci_engulfing_target_distance: float = Field(default=1.0, gt=0.0, le=20.0)
    fibonacci_engulfing_breakeven_trigger_distance: float = Field(default=0.50, gt=0.0, le=10.0)
    fibonacci_engulfing_expiry_bars: int = Field(default=6, ge=1, le=24)
    fibonacci_engulfing_virtual_db: Path = Path(
        "data/shadow/fibonacci_engulfing_virtual_20261119.sqlite"
    )
    experimental_signal_db: Path = Path("data/shadow/experimental_signals.db")
    experimental_signal_history_limit: int = Field(default=40, ge=5, le=250)
    # Experimental scalper foundation. Every switch is fail-closed and disabled by default.
    scalper_research_enabled: bool = False
    scalper_m1_confirmation_enabled: bool = False
    scalper_m1_fast_research_enabled: bool = False
    scalper_ema_vwap_m1_research_enabled: bool = False
    scalper_dashboard_enabled: bool = False
    scalper_execution_enabled: bool = False

    # Strategy enable/disable flags (disable losing strategies by default)
    phase2_trend_following_enabled: bool = True
    phase2_trend_pullback_enabled: bool = False  # Losing in TRENDING_UP
    phase2_breakout_retest_enabled: bool = True  # Only in VOLATILITY_EXPANSION
    phase2_range_reversal_enabled: bool = False  # Consistently losing
    phase2_ema_crossover_enabled: bool = False  # Opt-in EMA 9/21 crossover strategy
    ema_crossover_demo_enabled: bool = False
    ema_crossover_demo_cross_only: bool = False

    # NEW: Fast scalping / quick profit strategies
    fast_scalper_enabled: bool = False
    fast_scalper_timeframe: Literal["M1", "M5"] = "M5"
    fast_scalper_profit_target_usd: float = Field(default=3.0, ge=1.0, le=10.0)
    fast_scalper_stop_loss_usd: float = Field(default=4.0, ge=2.0, le=15.0)
    fast_scalper_max_hold_seconds: int = Field(default=180, ge=30, le=600)
    fast_scalper_min_spread_points: int = Field(default=20, ge=5, le=50)
    fast_scalper_session_filter_enabled: bool = True
    fast_scalper_adx_threshold: float = Field(default=25.0, ge=15.0, le=40.0)

    # NEW: Quick profit booking strategy
    quick_profit_enabled: bool = False
    quick_profit_timeframe: Literal["M5", "M15"] = "M15"
    quick_profit_target_r: float = Field(default=0.5, ge=0.3, le=1.0)
    quick_profit_trailing_trigger_r: float = Field(default=0.3, ge=0.1, le=0.8)
    quick_profit_trailing_step_r: float = Field(default=0.1, ge=0.05, le=0.3)
    quick_profit_max_hold_minutes: int = Field(default=30, ge=5, le=120)

    # NEW: Momentum burst scalper (for trending markets)
    momentum_burst_enabled: bool = False
    momentum_burst_timeframe: Literal["M1", "M5"] = "M1"
    momentum_burst_profit_target_usd: float = Field(default=5.0, ge=2.0, le=20.0)
    momentum_burst_stop_loss_usd: float = Field(default=5.0, ge=2.0, le=20.0)
    momentum_burst_adx_min: float = Field(default=30.0, ge=20.0, le=50.0)
    momentum_burst_max_hold_seconds: int = Field(default=120, ge=30, le=300)

    micro_scalper_demo_enabled: bool = False
    micro_scalper_execution_strategy: Literal["ORIGINAL", "REVERSED", "CONFIRMED_BUY_V2"] = (
        "ORIGINAL"
    )
    micro_scalper_audit_db: Path = Path("data/demo_execution/micro_scalper.db")
    micro_scalper_target_usd: float = Field(default=2.5, ge=1.0, le=10.0)
    micro_scalper_emergency_stop_usd: float = Field(default=6.0, ge=2.0, le=20.0)
    micro_scalper_tick_window_seconds: int = Field(default=15, ge=5, le=60)
    micro_scalper_min_ticks: int = Field(default=10, ge=5, le=100)
    micro_scalper_pressure_threshold: float = Field(default=0.62, ge=0.5, le=0.95)
    micro_scalper_min_move_usd: float = Field(default=0.18, ge=0.05, le=2.0)
    # Optional live-demo entry-quality gates. They are disabled by default and
    # must never weaken the detector or execution safety checks.
    micro_scalper_entry_quality_filter_enabled: bool = False
    micro_scalper_min_execution_pressure: float = Field(default=0.70, ge=0.5, le=0.95)
    micro_scalper_extreme_range_limit: float = Field(default=0.95, ge=0.80, le=1.0)
    micro_scalper_extreme_range_rejection_enabled: bool = False
    micro_scalper_post_stop_cooldown_seconds: int = Field(default=300, ge=0, le=3600)
    micro_scalper_cooldown_seconds: int = Field(default=20, ge=5, le=300)
    micro_scalper_max_m1_age_seconds: int = Field(default=120, ge=60, le=300)
    micro_scalper_shadow_strategies_enabled: bool = False
    micro_scalper_reverse_shadow_enabled: bool = False
    # Opposite-direction research candidate requiring a closed-bar sweep,
    # reclaim and subsequent M1 structure break. It can never feed execution.
    micro_scalper_confirmed_reversal_shadow_enabled: bool = False
    # Evidence-driven symmetric momentum challenger. It is observation-only and
    # cannot feed the demo executor even when explicitly enabled.
    micro_scalper_quality_v3_shadow_enabled: bool = False
    micro_scalper_quality_v4_shadow_enabled: bool = False
    micro_scalper_quality_v5_shadow_enabled: bool = False
    # One-sided, shadow-only research gate. It never changes XM execution.
    micro_scalper_sell_extension_shadow_enabled: bool = False
    micro_scalper_sell_extension_threshold_atr: float = Field(default=1.00, ge=0.10, le=3.0)
    micro_scalper_session_research_enabled: bool = False
    micro_scalper_ema20_video_shadow_enabled: bool = False
    micro_scalper_ema20_video_target_usd: float = Field(default=2.0, ge=1.0, le=10.0)
    micro_scalper_ema20_video_stop_usd: float = Field(default=7.0, ge=2.0, le=20.0)
    micro_scalper_shadow_duplicate_seconds: int = Field(default=30, ge=5, le=120)
    micro_scalper_shadow_price_tolerance_usd: float = Field(default=0.30, ge=0.05, le=2.0)
    micro_scalper_buy_execution_enabled: bool = True
    micro_scalper_sell_execution_enabled: bool = True
    micro_scalper_require_exact_m1_alignment: bool = True
    micro_scalper_active_exit_enabled: bool = False
    micro_scalper_breakeven_protection_enabled: bool = False
    micro_scalper_breakeven_trigger_usd: float = Field(default=1.0, ge=0.5, le=5.0)
    micro_scalper_profit_floor_enabled: bool = False
    micro_scalper_profit_floor_trigger_usd: float = Field(default=1.5, ge=0.5, le=9.5)
    micro_scalper_profit_floor_lock_usd: float = Field(default=0.5, ge=0.1, le=9.0)
    micro_scalper_momentum_exit_enabled: bool = False
    micro_scalper_momentum_exit_confirmation_seconds: float = Field(default=2.0, ge=0.5, le=15.0)
    micro_scalper_momentum_exit_min_age_seconds: int = Field(default=15, ge=5, le=300)
    micro_scalper_legacy_profit_lock_enabled: bool = False
    micro_scalper_profit_lock_trigger_usd: float = Field(default=1.5, ge=0.5, le=10.0)
    micro_scalper_profit_lock_retrace_usd: float = Field(default=0.5, ge=0.1, le=5.0)
    micro_scalper_max_hold_exit_enabled: bool = False
    micro_scalper_max_hold_seconds: int = Field(default=600, ge=60, le=3600)
    scalper_max_concurrent_positions: int = Field(default=1, ge=1, le=3)
    scalper_max_total_risk_fraction: float = Field(default=0.0025, gt=0, le=0.005)
    basket_scalper_paper_enabled: bool = False
    basket_scalper_db: Path = Path("data/paper/basket_scalper.db")
    basket_scalper_fixed_lot: float = Field(default=0.01, ge=0.01, le=0.01)
    basket_scalper_max_legs: int = Field(default=3, ge=1, le=3)
    basket_scalper_profit_target_usd: float = Field(default=6.0, ge=1.0, le=20.0)
    basket_scalper_profit_lock_trigger_usd: float = Field(default=4.0, ge=1.0, le=15.0)
    basket_scalper_profit_retrace_usd: float = Field(default=1.5, ge=0.25, le=5.0)
    basket_scalper_max_loss_usd: float = Field(default=10.0, ge=2.0, le=20.0)
    basket_scalper_max_hold_minutes: int = Field(default=30, ge=5, le=120)
    basket_scalper_add_step_usd: float = Field(default=0.75, ge=0.25, le=5.0)
    basket_scalper_candidate_max_age_seconds: int = Field(default=90, ge=15, le=300)
    basket_scalper_cooldown_minutes: int = Field(default=10, ge=0, le=120)
    basket_scalper_max_daily_baskets: int = Field(default=6, ge=1, le=20)
    basket_scalper_max_daily_loss_usd: float = Field(default=20.0, ge=5.0, le=100.0)
    phase4_enabled: bool = False
    phase4_tick_collection_enabled: bool = False
    phase4_tick_snapshot_dir: Path = Path("data/tick_snapshots")
    phase4_tick_lookback_minutes: int = Field(default=60, ge=1, le=1_440)
    snapshot_m5_bars: int = Field(default=45_000, ge=1_000)
    snapshot_m1_bars: int = Field(default=90_000, ge=5_000)
    m1_bars: int = Field(default=6_000, ge=1_000)
    m5_bars: int = Field(default=3_000, ge=500)
    m30_bars: int = Field(default=2_000, ge=250)
    d1_bars: int = Field(default=750, ge=250)
    h4_bars: int = Field(default=1_000, ge=250)
    h1_bars: int = Field(default=1_000, ge=250)
    m15_bars: int = Field(default=1_000, ge=250)

    # GOLD_HEDGING_V1 - Isolated hedging strategy (SHADOW ONLY by default)
    # This strategy is completely independent and cannot interfere with existing strategies
    hedging_v1_enabled: bool = False
    hedging_v1_shadow_only: bool = True  # NEVER set to False - execution is not implemented
    hedging_v1_magic_number: int = 26011299  # Separate magic number for hedging
    hedging_v1_min_drawdown_usd: float = Field(default=10.0, ge=1.0, le=100.0)
    hedging_v1_max_hedge_ratio: float = Field(default=1.0, ge=0.1, le=2.0)
    hedging_v1_min_reward_risk: float = Field(default=1.5, ge=1.0, le=5.0)
    hedging_v1_max_hedge_age_bars: int = Field(default=96, ge=4, le=500)
    hedging_v1_require_structure_confirmation: bool = True
    hedging_v1_allowed_existing_magic_numbers: tuple[int, ...] = Field(
        default_factory=lambda: (26011201, 26011202, 26011203, 26011204, 26011205)
    )
    hedging_v1_shadow_db: Path = Path("data/shadow/hedging_v1_shadow.sqlite")
