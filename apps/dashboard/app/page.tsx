"use client";

import { AlertTriangle, Bell, BellOff, CircleDashed, RefreshCw, X } from "lucide-react";
import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";

import DayBars, { type DayResult } from "./DayBars";
import LiveChart from "./LiveChart";
import { Sidebar, useRoute } from "./Sidebar";

type TradePlan = {
  direction: string;
  entry_low: number;
  entry_high: number;
  stop_loss: number;
  take_profit: number;
  reward_risk: number;
  invalidation: string;
};

type LevelZone = {
  timeframe: string;
  side: "SUPPORT" | "RESISTANCE";
  low: number;
  high: number;
  midpoint: number;
  touches: number;
  distance_atr: number;
  strength: number;
  volume_ratio: number;
  volume_confirmed: boolean;
  role_reversed: boolean;
};

type Analysis = {
  timestamp: string;
  symbol: string;
  decision: string;
  technical_score: number;
  regime: string;
  reasons: string[];
  blockers: string[];
  plan: TradePlan | null;
  levels: LevelZone[];
  feature_snapshot: Record<string, number | string>;
};

type StrategyMetrics = {
  trades: number;
  win_rate: number;
  expectancy_r: number;
  profit_factor: number | null;
  maximum_drawdown_r: number;
  total_r: number;
};

type ExperimentalCandidate = {
  event_id: string;
  pipeline: string;
  source_timeframe: string;
  strategy_name: string;
  strategy_version: string;
  direction: "BUY" | "SELL" | null;
  detection_timestamp: string;
  entry: number | null;
  stop_loss: number | null;
  take_profit: number | null;
  reward_risk: number | null;
  market_regime: string;
  signal_freshness_seconds: number;
  qualification_status: "QUALIFIED" | "REJECTED" | "DEVELOPING" | "EXPIRED" | "INVALIDATED";
  rejection_reasons: string[];
  expiry: string;
  invalidation: string[];
  risk_warnings: string[];
  execution_readiness?: string;
  execution_reason?: string;
  current_reward_risk?: number | null;
  broker_bid?: number | null;
  broker_ask?: number | null;
  current_entry_price?: number | null;
  entry_distance?: number | null;
  entry_tolerance?: number | null;
  execution_scope?: "XM_DEMO_CONNECTED" | "SHADOW_ONLY";
  xm_demo_connected?: boolean;
  historical_signal?: boolean;
  conflicting_signals?: Array<{
    event_id: string;
    strategy_name: string;
    direction: "BUY" | "SELL";
  }>;
  setup_group_id?: string | null;
  first_qualified_timestamp?: string | null;
  shadow_outcome?: ShadowSetupOutcome;
  execution_eligible?: boolean;
  m1_confirmation_status?: string;
  m1_confirmation_score?: number | null;
  m1_confirmation_timestamp?: string | null;
  m1_confirmation_reasons?: string[];
  research_only: true;
  orders_available: false;
};

type EmaDiagnostics = {
  today?: string;
  alignment: {candle_close: string; ema9: number; ema21: number; alignment: string} | null;
  events: Array<{
    candle_open: string;
    candle_close: string;
    direction: "BUY" | "SELL";
    ema9: number;
    ema21: number;
    previous_ema9: number;
    previous_ema21: number;
    status: string;
    reason: string;
    checks: Record<string, string>;
    follow_through?: {
      status: "FAILED" | "WATCHING" | "GAP" | "HELD";
      candle_close?: string; price?: number; ema9?: number; ema21?: number;
    };
    xm_result?: {ticket: number; state: string; pnl: number | null; currency: string | null};
    shadow_outcome?: ShadowSetupOutcome;
  }>;
  error?: string;
};

type FocusedTrade = {
  recovered?: boolean | number | null;
  id?: string; opened_at: string; side: string; status: string;
  strategy?: string;
  entry: number | null; target: number | null; stop: number | null; pnl: number | null;
  closed_at?: string | null;
  peak?: number; trough?: number;
  initial_stop?: number | null;
  breakeven_trigger_r?: number | null;
  breakeven_armed?: number | boolean;
  /** Left out when the strategy may hold only two trades at a time. */
  extra?: boolean;
};

type EmaBreakoutDiagnostics = {
  status?: string; reason?: string; level?: number | null;
  side?: string; formed_at?: string;
  last_attempt?: {
    at: string; side: string; level: number; bid: number; ask: number; reason: string;
  } | null;
};

type FocusedTradeTotals = {
  trades: number; wins: number; losses: number;
  gross_profit: number; gross_loss: number; net_pnl: number | null;
};

type FocusedTradeDay = FocusedTradeTotals & { fills: FocusedTrade[] };

type FocusedTradeHistory = {
  dates: string[];
  combined_days?: Record<string, FocusedTradeTotals>;
  combined_repeats?: Record<string, number>;
  /** Main strategies with at most two open trades each; shared trades counted once. */
  limited_days?: Record<string, { trades: number; net_pnl: number }>;
  /** The newest closed shadow trades of every strategy together. */
  recent_trades?: FocusedTrade[];
  entry_hours?: Record<number, FocusedTradeTotals>;
  entry_hour_trial?: {
    start_date: string;
    groups: Record<"selected" | "remaining", { today: FocusedTradeTotals; total: FocusedTradeTotals }>;
  };
  combined_intraday?: {
    peak_pnl: number; peak_at: string | null; below_peak: number;
    strategies: { strategy: string; trades: number; net_pnl: number; since_peak: number }[];
  };
  ema915_started_at?: string | null;
  ema915_trend_started_at?: string | null;
  profit_portfolio?: {
    started_at: string; cursor_at: string; armed_at: string | null; paused_at: string | null;
    net_pnl: number; arm_profit: number; pause_profit: number; trades: FocusedTrade[];
    trend_timeout_minutes?: number | null;
    /** Closed trades by day, newest first. */
    days?: Record<string, { trades: FocusedTrade[]; net_pnl: number }>;
    daily_target_comparison?: {
      target: number; stop_pnl: number; hit_at: string | null; after_hit_pnl: number | null;
    };
  } | null;
  breakeven_comparison?: {
    started_at: string | null; trigger_r: number; lock_usd: number;
    rows: {
      strategy: string;
      original: { today: { trades: number; net_pnl: number | null }; period: { trades: number; net_pnl: number | null } };
      be075: { today: { trades: number; net_pnl: number | null }; period: { trades: number; net_pnl: number | null } };
    }[];
  };
  /** The connected demo strategies sharing one account, under the demo's own limits. */
  demo_portfolio?: {
    strategies: string[]; per_strategy: number; total: number; daily_loss: number;
    days: Record<string, { trades: number; net_pnl: number }>;
    period: { trades: number; net_pnl: number; max_drop: number };
    open_trades: FocusedTrade[]; closed_today: FocusedTrade[];
  } | null;
  strategies: Record<string, {
    days: Record<string, FocusedTradeDay>;
    open_trades: FocusedTrade[];
    /** The same record if the strategy could hold only `max_open` trades at a time. */
    limited?: {
      max_open: number; open_trades: FocusedTrade[]; skipped_open: number; last_trade?: FocusedTrade | null;
      today: { trades: number; net_pnl: number | null; wins?: number; losses?: number };
      period: {
        trades: number; net_pnl: number | null; wins: number; losses: number;
        profit_factor: number | null; max_drop: number; best_day: number | null;
      };
    };
    entry_windows?: Record<string, FocusedTradeTotals>;
    profit_hits?: Record<string, number>;
  }>;
};

type OpeningRangeTrial = {
  started_at: string; cash: number;
  original: OpeningRangeTrialResult; fixed: OpeningRangeTrialResult;
};

type OpeningRangeTrialResult = {
  entries: number; open: number; wins: number; losses: number; net_pnl: number;
  recent: FocusedTrade[];
};

type M5RetestFocus = {
  total: { trades: number; wins: number; losses: number; net_pnl: number | null };
  today: { trades: number; net_pnl: number | null };
  recent?: FocusedTrade[];
};

type Overview = {
  generated_at: string;
  mode: string;
  orders_available: boolean;
  strategy_registry: Array<{
    id: string;
    label: string;
    family: string;
    timeframe: string;
    direction: string;
    connection: string;
    status: "ACTIVE_XM_DEMO" | "AVAILABLE" | "MONITORING" | "DISABLED";
    enabled: boolean;
    can_execute: boolean;
    performance_key: string | null;
    description: string;
  }>;
  live: {
    connected: boolean;
    demo_verified: boolean;
    guard_reasons: string[];
    account: null | { server: string; currency: string; balance: number; equity: number };
    tick: null | { bid: number; ask: number; last: number; time_msc: number };
    quote_clock: {
      valid: boolean;
      configured_offset_seconds: number;
      raw_age_seconds: number | null;
      adjusted_age_seconds: number | null;
      valid_until?: string | null;
      error: string | null;
    };
    analysis: Analysis | null;
    profit_goal?: {
      target_usd: number;
      volume_lots: number;
      required_points: number;
      required_price_distance: number;
      plan_target_profit_usd: number | null;
    };
  };
  shadow: {
    total: number;
    pending: number;
    completed: number;
    recent: Array<Record<string, string | number | null>>;
    today_total: number;
    today_recent: Array<Record<string, string | number | null>>;
    journal_timezone: string;
  };
  phase1_shadow: {
    mode: "PHASE1_VIRTUAL_SHADOW_ONLY";
    orders_available: false;
    total: number;
    waiting: number;
    open: number;
    closed: number;
    missed: number;
    expired: number;
    invalidated: number;
    today_total: number;
    current: null | {
      signal_id: string;
      direction: "BUY" | "SELL";
      first_qualified_at: string;
      expires_at: string;
      entry_low: number;
      entry_high: number;
      stop_loss: number;
      take_profit: number;
      status: string;
      entry_price: number | null;
      exit_price: number | null;
      pnl: number | null;
      exit_reason: string | null;
      mfe: number;
      mae: number;
    };
    recent: Array<Record<string, string | number | null>>;
    performance: {
      trades: number;
      wins: number;
      losses: number;
      win_rate: number | null;
      net_profit: number;
      expectancy: number | null;
      profit_factor: number | null;
      maximum_drawdown: number;
    };
  };
  experimental_virtual_observations?: {
    total: number; open: number; closed: number; realized_r: number; mode: string;
    by_strategy?: Record<string, {
      trades: number; total_r: number; expectancy_r: number;
      profit_factor: number | null; win_rate: number | null;
    }>;
  };
  micro_scalper: {
    mode: "XM_DEMO_MICRO_SCALPER";
    experimental: true;
    runtime_active: boolean;
    last_update: string | null;
    runtime?: null | {
      buy_execution_enabled?: boolean;
      sell_execution_enabled?: boolean;
      configured_buy_execution_enabled?: boolean;
      configured_sell_execution_enabled?: boolean;
      require_exact_m1_alignment?: boolean;
      active_exit_enabled?: boolean;
      execution_strategy?: "ORIGINAL" | "REVERSED" | "CONFIRMED_BUY_V2" | "RSI_REVERSAL";
      last_status?: string;
      last_reason?: string;
      profit_target_usd?: number;
      emergency_stop_usd?: number;
      maximum_hold_seconds?: number;
      detector_reason?: string;
      next_m1_prediction?: {
        model_id: string;
        prediction: "BUY" | "SELL" | "NEUTRAL";
        confidence: number;
        confidence_band: "LOW" | "MEDIUM" | "HIGH";
        probabilities: { BUY: number; SELL: number; NEUTRAL: number };
        score: number;
        made_at: string;
        target_available_at: string;
        calibrated: false;
        execution_enabled: false;
        status: "OBSERVATION_ONLY";
        observation_age_seconds: number | null;
        evidence: {
          tick_pressure: number;
          recent_pressure: number;
          prior_pressure: number;
          price_move: number;
          tick_samples: number;
          path_efficiency: number | null;
          closed_m1_trend: string;
          closed_m1_candle: string;
          ema20_slope: number;
          close_minus_ema20: number;
        };
      };
      direction_control_updated_at?: string | null;
      direction_control_updated_by?: string;
    };
    performance: {
      trades: number; wins: number; losses: number; win_rate: number | null;
      gross_profit: number; gross_loss: number; net_profit: number;
      average_win: number | null; average_loss: number | null;
      profit_factor: number | null; expectancy: number | null;
      maximum_drawdown: number; maximum_consecutive_losses: number;
      all_stops_attached: boolean;
      breakeven: number; total_commission: number; total_swap: number; total_fee: number;
      average_entry_slippage: number | null; average_exit_slippage: number | null;
      average_holding_seconds: number | null; average_mfe: number | null; average_mae: number | null;
      exit_reasons: Record<string, number>;
    };
    by_direction: Record<"BUY" | "SELL", {
      trades: number; wins: number; losses: number; win_rate: number | null;
      net_profit: number; average_win: number | null; average_loss: number | null;
      profit_factor: number | null; expectancy: number | null;
      maximum_drawdown: number; maximum_consecutive_losses: number;
      all_stops_attached: boolean;
    }>;
    by_execution_strategy?: Record<string, {
      trades: number; wins: number; losses: number; win_rate: number | null;
      net_profit: number; average_win: number | null; average_loss: number | null;
      profit_factor: number | null; expectancy: number | null;
      maximum_drawdown: number; maximum_consecutive_losses: number;
      all_stops_attached: boolean;
    }>;
    broker_session_performance?: Record<string, {
      label: string;
      overall: {
        trades: number; win_rate: number | null; net_profit: number;
        expectancy: number | null; profit_factor: number | null;
        maximum_drawdown: number; status: string;
      };
      by_direction: Record<"BUY" | "SELL", {
        trades: number; win_rate: number | null; net_profit: number;
        expectancy: number | null; profit_factor: number | null;
        maximum_drawdown: number; status: string;
      }>;
    }>;
    shadow_session_performance?: Record<string, Record<string, {
      overall: {
        trades: number; win_rate: number | null; net_profit: number;
        expectancy: number | null; profit_factor: number | null;
        maximum_drawdown: number; status: string;
      };
      by_direction: Record<"BUY" | "SELL", {
        trades: number; win_rate: number | null; net_profit: number;
        expectancy: number | null; profit_factor: number | null;
        maximum_drawdown: number; status: string;
      }>;
    }>>;
    session_candidate_counts?: Record<string, {
      detected: number; qualified: number; rejected: number; expired: number;
    }>;
    today_skip_counts: Array<{ reason: string; direction: string; count: number; last_at: string }>;
    recent_trades: Array<{
      position_id: number; direction: "BUY" | "SELL"; opened_at: string; closed_at: string;
      actual_entry: number; actual_exit: number; requested_sl: number; requested_tp: number;
      net_profit: number; commission: number; swap: number; fee: number;
      entry_slippage: number; exit_slippage: number; exit_reason: string;
      mfe: number | null; mae: number | null;
      broker_sl_attached: number;
      strategy?: string;
      source_direction?: "BUY" | "SELL" | "UNKNOWN";
    }>;
    strategy_counts: Array<{
      strategy: string; evaluated: number; directional: number; qualified: number;
      rejected: number; expired: number; duplicate: number; blocked_by_position: number;
    }>;
    strategy_rejections: Array<{
      strategy: string; reason: string; count: number; last_at: string;
    }>;
    shadow_candidates: Array<{
      candidate_id: string; strategy: string; strategy_version: string;
      created_at: string; expires_at: string; direction: "BUY" | "SELL";
      status: string; entry: number; stop: number; target: number; reason: string;
      context: Record<string, string | number | boolean | null>;
    }>;
    shadow_performance: Record<string, {
      trades: number; wins: number; losses: number; win_rate: number | null;
      net_profit: number; profit_factor: number | null; expectancy: number | null;
      maximum_drawdown: number; raw_net_profit?: number; target_overshoot_adjustment?: number;
    }>;
    ema20_profit_milestones?: {
      tracked: number; reached_2: number; reached_4: number; reached_6: number;
      recent: Array<{
        candidate_id: string; opened_at: string; direction: "BUY" | "SELL";
        peak_profit: number; pnl: number | null; finished_at: string | null;
        reached_2_at: string | null; reached_4_at: string | null; reached_6_at: string | null;
      }>;
    };
    exit_experiment_performance: Record<string, {
      trades: number; wins: number; losses: number; win_rate: number | null;
      net_profit: number; profit_factor: number | null; expectancy: number | null;
      maximum_drawdown: number;
    }>;
  };
  micro_scalper_sensitivity?: null | {
    status: string;
    selected_on_development_only: string | null;
    final_holdout_used_for_selection: false;
    selected_holdout: null | {
      performance: {
        trades: number; win_rate: number | null; net_profit: number;
        profit_factor: number | null; expectancy: number | null; maximum_drawdown: number;
      };
    };
  };
  experimental_signals: {
    max_signal_age_seconds?: number;
    runtime_error?: string | null;
    enabled: boolean;
    phase2_enabled: boolean;
    phase5_enabled: boolean;
    optional_h1_intraday_enabled: boolean;
    label: string;
    orders_available: false;
    today: {
      detected: number;
      accepted: number;
      rejected: number;
      expired: number;
      duplicate_suppressed: number;
      rejection_counts_by_gate: Record<string, number>;
      phase1_observations: number;
      phase1_decisions: Record<string, number>;
      phase1_rejection_counts_by_gate: Record<string, number>;
      recent: ExperimentalCandidate[];
    };
    current: ExperimentalCandidate[];
    closed_shadow_today?: Record<string, { trades: number; net_pnl: number }> | null;
    focused_trade_history?: FocusedTradeHistory | null;
    opening_range_trial?: OpeningRangeTrial | null;
    unique_opportunities?: number;
    historical_research_audit: null | {
      accepted_candidates?: number;
      rejected_candidates?: number;
      accepted_per_day?: number;
      rejection_counts_by_gate?: Record<string, number>;
    };
    column_mapping: Record<string, string>;
  };
  backtest: null | Record<string, number | string | null>;
  entry_quality: null | {
    signals: number;
    horizons: Array<{
      hours: number;
      win_rate: number;
      mean_return_atr: number;
      profit_factor: number | null;
      mean_adverse_excursion_atr: number;
      p95_adverse_excursion_atr: number;
      maximum_adverse_excursion_atr: number;
    }>;
  };
  volume_zone_ab: null | {
    control: { signals: number; horizons: Array<{ hours: number; win_rate: number; profit_factor: number | null; maximum_adverse_excursion_atr: number }> };
    volume_filtered: { signals: number; horizons: Array<{ hours: number; win_rate: number; profit_factor: number | null; maximum_adverse_excursion_atr: number }> };
    volume_note: string;
  };
  fixed_target: null | {
    target_usd: number;
    volume_lots: number;
    target_points: number;
    horizon_hours: number;
    evaluated_trades: number;
    reached_target_within_horizon: number;
    target_reach_rate: number;
    reached_target_before_stop: number;
    before_stop_rate: number;
    stopped_before_target: number;
    time_exits: number;
    median_minutes_to_target: number | null;
    net_result_usd: number;
    profit_factor: number | null;
    maximum_drawdown_usd: number;
    average_stopped_loss_usd: number | null;
  };
  advanced_strategy: null | {
    strategy: string;
    research_rows: number;
    evaluation_rows: number;
    baseline_full: StrategyMetrics;
    advanced_full: StrategyMetrics;
    baseline_evaluation: StrategyMetrics;
    advanced_evaluation: StrategyMetrics;
    promoted: boolean;
    blockers: string[];
    methodology: string;
  };
  scalper_study: null | {
    status: string;
    promoted: boolean;
    development_only: boolean;
    execution_enabled: boolean;
    evidence_blockers: string[];
    individual_strategies: Record<string, StrategyMetrics>;
    combined_router: StrategyMetrics;
  };
  basket_scalper: {
    mode: "BASKET_SCALPER_PAPER_ONLY";
    orders_available: false;
    enabled: boolean;
    runtime_active: boolean;
    last_cycle_at: string | null;
    last_action?: string | null;
    action: string;
    active: null | {
      basket_id: string;
      setup_id: string;
      strategy_name: string;
      direction: "BUY" | "SELL";
      opened_at: string;
      legs: number;
      volume_lots: number;
      peak_pnl: number;
      unrealized_pnl: number | null;
    };
    closed_baskets: number;
    realized_pnl: number;
    win_rate: number | null;
    rules: {
      fixed_lot: number;
      maximum_legs: number;
      profit_target_usd: number;
      maximum_loss_usd: number;
      no_adding_to_losers: true;
      martingale: false;
    };
  };
  candidate_model: null | {
    report: {
      promoted: boolean;
      backtest_gate_passed: boolean;
      total_candidates: number;
      accepted_test_trades: number;
      blockers: string[];
      direction_reports: Array<Record<string, string | number | boolean | null>>;
    };
  };
  phase3: {
    experimental: boolean;
    enabled: boolean;
    auto_paper_enabled: boolean;
    execution_mode: "AUTOMATIC_VIRTUAL_PAPER_ONLY" | "DISABLED";
    orders_available: false;
    diagnostics: null | { measured?: Record<string, number | null>; not_measured?: string[] };
    candidate_quality: null | {
      status: string;
      model_version: string;
      ensemble?: { accepted: number; mean_probability: number; mean_model_disagreement: number };
      models?: Record<string, {
        expected_calibration_error: number;
        accepted: number;
        accepted_performance?: { expectancy_r: number | null; confidence_intervals: Record<string, unknown> };
        performance_by_strategy?: Record<string, unknown>;
      }>;
      folds?: Array<{ feature_drift?: { alert: boolean; alert_features: Array<{ feature: string; psi: number }> } }>;
      complexity_assessment?: { measured: string; decision: string };
    };
    paper: {
      simulated: true;
      enabled?: boolean;
      account: {
        initial_balance: number;
        balance: number;
        equity: number;
        peak_equity: number;
        drawdown: number;
        open_positions: number;
        closed_trades: number;
        realized_pnl: number;
        unrealized_pnl: number;
        transaction_costs: number;
        stale_positions: number;
        currency: string;
        open_risk_amount: number;
        risk_utilization: number;
      };
      candidate_gate_records: Array<{
        position_id: string;
        strategy_id: string;
        regime: string;
        quality_probability: number | null;
        rejection_reasons: string[];
      }>;
      open_positions: Array<Record<string, unknown>>;
      closed_trades: Array<Record<string, unknown>>;
    };
  };
  demo_execution: {
    /** Strategies allowed to send XM demo orders; null when there is no fixed list. */
    strategies?: string[] | null;
    /** Limits of the mode that follows several strategies at once; null in the one-trade mode. */
    multi_strategy?: {
      per_strategy: number; total: number;
      /** Connected strategies switched off on this dashboard; null when that could not be read. */
      switched_off?: string[] | null;
    } | null;
    /** Set when demo follows the one-at-a-time portfolio; `on` is its switch, null if unreadable. */
    portfolio?: { on: boolean | null } | null;
    enabled: boolean;
    protected_stops_required: boolean;
    account_scope: string;
    strategy_history: null | {
      currency: string;
      strategies: Array<{
        strategy: string;
        closed: number;
        open: number;
        wins: number;
        net_pnl: number | null;
        average_pnl: number | null;
      }>;
      recent: Array<{
        position_id: number;
        ticket: number;
        strategy: string;
        direction: "BUY" | "SELL";
        opened_at: string;
        entry: number;
        volume: number;
        net_pnl: number | null;
        /** True for trades of the one-at-a-time portfolio. */
        portfolio?: boolean;
        closed_at?: string;
        exit?: number;
        closed_by?: string;
        /** Only while the trade is open. */
        floating_pnl?: number;
        stop?: number;
        target?: number;
      }>;
    };
    /** What the practice portfolio may take; null when it may take any strategy. */
    practice_strategies?: string[] | null;
    last_cycle: null | {
      checked_at: string;
      status: string;
      reason: string;
      candidate_id: string | null;
      ticket: number | null;
      details: null | Record<string, string | number | boolean | null>;
    };
    recent_cycles: Array<Record<string, unknown>>;
    recent_submissions: Array<Record<string, unknown>>;
  };
  ema_diagnostics?: EmaDiagnostics;
  three_candle_shadow?: {
    timeframe: string;
    side: "BUY" | "SELL";
    formation: string;
    breakout_candle: number;
    last_candle: string | null;
    plans: ThreeCandleExitPlan[];
    research: ThreeCandleExitPlan[];
    recent: { opened: string; level: number; entry: number; tp_cash: number;
      target: number; stop: number; reason: string | null; pnl: number | null }[];
  }[];
  four_candle_shadow?: {
    name: string;
    m5_ema_trial?: {
      started_at: string; buffer: number; risk_cap: number;
      baseline: { entries: number; open: number; wins: number; losses: number; net_pnl: number };
      filtered: { entries: number; open: number; wins: number; losses: number; net_pnl: number };
      recent: {
        opens_at: string; status: string; trade_status: string | null; side: string | null;
        entry: number | null; target: number | null; stop: number | null; pnl: number | null;
      }[];
    };
    timeframes: {
      timeframe: string;
      last_candle: string | null;
      counts: Record<string, number>;
      summary?: { open: number; wins: number; losses: number; net_pnl: number } | null;
      risk_cap?: {
        usd: number; skipped: number;
        summary: { open: number; wins: number; losses: number; net_pnl: number };
      };
      recent: {
        opens_at: string;
        expires_at: string;
        high: number;
        low: number;
        buy_at: string | null;
        sell_at: string | null;
        buy_ask: number | null;
        sell_bid: number | null;
        parent_high?: number | null;
        parent_low?: number | null;
        parent_buy_at?: string | null;
        parent_sell_at?: string | null;
        first_direction?: "BUY" | "SELL" | null;
        trade_side?: "BUY" | "SELL" | null;
        trade_status?: string | null;
        entry_at?: string | null;
        closed_at?: string | null;
        trade_checked_at?: string | null;
        entry?: number | null;
        target?: number | null;
        stop?: number | null;
        pnl?: number | null;
        planned_risk?: number | null;
        risk_cap_skipped?: number;
        status: string;
      }[];
    }[];
  } | { error: string };
  forward_exits?: {
    started: string | null;
    last_candle: string | null;
    strategies: {
      id: string;
      name: string;
      cash: number;
      baseline: string;
      entries: number;
      matched: number;
      original_pnl: number | null;
      fixed_pnl: number | null;
      fixed_today?: { trades: number; net_pnl: number | null };
      recent: {
        opened: string;
        side: string;
        entry: number;
        original_pnl: number | null;
        fixed_pnl: number | null;
        original_exit: string | null;
        fixed_exit: string | null;
      }[];
    }[];
  } | { error: string };
  ema_wick_shadow?: {
    name: string;
    m5_retest_5?: M5RetestFocus;
    tracks: {
      timeframe: string;
      last_candle: string | null;
      plans?: { tp: number; wins: number; losses: number; net_pnl: number }[];
      entry_types?: {
        name: string; entries: number; open: number; closed: number;
        plans: { tp: number; wins: number; losses: number; net_pnl: number }[];
      }[];
      state: {
        status?: string; reason?: string; setup_type?: string | null; level?: number | null;
        cross_at?: string | null; cross_direction?: string | null; ema9?: number; ema21?: number;
        bid?: number | null; ask?: number | null; eligibility?: string | null;
        last_trigger_at?: string | null;
        swing_stop?: number | null;
        breakout?: EmaBreakoutDiagnostics;
      };
      trades: EmaRetestTrade[];
    }[];
    legacy_trades: EmaRetestTrade[];
  } | { error: string };
  dual_rsi?: {
    enabled: boolean; today_start: string;
    timeframes: Array<{
      timeframe: string;
      latest: {
        candle_close: string; close: number; rsi50: number; previous_rsi10: number;
        rsi10: number; direction: "BUY" | "SELL" | null;
      } | null;
      summary: DualRsiPeriod;
      today: DualRsiPeriod;
      recent: Array<{
        candle_close: string; direction: "BUY" | "SELL"; pnl_1h: number | null; pnl_2h: number | null;
        signal_price: number | null; entry_price: number | null; rsi50: number | null;
        previous_rsi10: number | null; rsi10: number | null;
      }>;
    }>;
  };
  audit: Array<{ logged_at: string; event_type: string; payload: Record<string, unknown> }>;
  hedging_v1_shadow?: {
    enabled: boolean;
    mode: "SHADOW_ONLY" | "DISABLED";
    orders_available: false;
    shadow: {
      total: number;
      active: number;
      closed: number;
      expired: number;
      invalidated: number;
      rejected: number;
      today_total: number;
      performance: {
        trades: number;
        wins: number;
        losses: number;
        win_rate: number | null;
        net_profit: number;
        avg_pnl: number;
        max_win: number;
        max_loss: number;
        maximum_drawdown: number;
        avg_mfe: number;
        avg_mae: number;
      };
      recent: Array<Record<string, string | number | null>>;
      current: null | Record<string, string | number | null>;
      monitor?: {
        checked_at: string;
        valid_until: string;
        status: "NO_OPEN_POSITIONS" | "REJECTED" | "SHADOW_QUALIFIED" | "ERROR";
        detail: string | null;
      } | null;
    };
    config: {
      min_drawdown_usd: number;
      max_hedge_ratio: number;
      min_reward_risk: number;
      max_hedge_age_bars: number;
      require_structure_confirmation: boolean;
      shadow_only: boolean;
      magic_number: number;
    };
    notice: string;
  };
};

const API = process.env.NEXT_PUBLIC_GOLDBOT_API ?? "http://127.0.0.1:8000";

const number = (value: unknown, digits = 2) =>
  typeof value === "number" ? value.toLocaleString(undefined, { maximumFractionDigits: digits }) : "—";

const signedMoney = (value: number | null | undefined, digits = 2) => {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value === 0) return "$0.00";
  const amount = Math.abs(value).toLocaleString(undefined, {
    minimumFractionDigits: Math.min(2, digits), maximumFractionDigits: digits,
  });
  return `${value > 0 ? "+" : "-"}$${amount}`;
};

const price = (value: unknown) => typeof value !== "number" ? "—"
  : value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const pnlTone = (value: number | null | undefined) =>
  typeof value !== "number" || value === 0 ? "neutral" : value > 0 ? "positive" : "negative";

const focusedSignalStrategies = [
  ["m15_momentum_optional_h1", "M15 Momentum (Optional H1)"],
  ["m5_opening_range_breakout", "M5 Opening Range Breakout"],
  ["m5_breakout_retest_continuation", "M5 Breakout Retest Continuation"],
  ["m30_weighted_momentum_research", "M30 Weighted Momentum"],
  ["ict_high_volume_breakout_retest", "ICT High-Volume Breakout Retest"],
  ["ict_liquidity_sweep_structure_shift", "ICT Liquidity Sweep / Structure Shift"],
  ["m5_ema_crossover", "M5 EMA 9/21 Crossover"],
] as const;

const focusedFixedExitStrategies = [
  ["m5_ema9_21_vwap_m1_pullback", "M5 EMA/VWAP M1 Pullback"],
  ["m1_trend_pullback", "M1 Trend Pullback"],
] as const;

const strategyLabel = (value: string) => ({
  unattributed_demo: "Strategy unverified",
  tick_pressure_micro_scalper: "Original tick momentum",
  reversed_tick_pressure_micro_scalper: "Reverse tick execution",
  reversed_tick_momentum: "Reverse tick momentum",
  confirmed_buy_momentum_v2: "Confirmed BUY momentum v2",
  confirmed_momentum_v3: "Confirmed momentum v3",
  confirmed_momentum_v4: "Confirmed momentum v4",
  confirmed_momentum_v5: "Confirmed momentum v5",
  fast_tick_momentum: "Fast tick momentum",
  m1_trend_pullback: "M1 trend pullback",
  m1_m5_liquidity_sweep: "M1/M5 liquidity sweep",
  m5_ema20_three_step: "M5 EMA20 three-step",
  m5_ema9_21_vwap_m1_pullback: "M5 EMA/VWAP pullback",
  confirmed_micro_reversal: "Confirmed micro reversal",
  m5_rsi14_reversal_shadow: "RSI(14) reversal",
  m15_rsi14_reversal_shadow: "RSI(14) reversal",
  m5_rsi14_reversal_ema50_shadow: "RSI(14) reversal + EMA50",
  m5_rsi14_reversal_reversed_demo: "M5 Reversed RSI 30/70 · Fixed TP/SL",
  m5_rsi14_reversal_reversed_atr_demo: "M5 Reversed RSI 30/70 · ATR/Swing",
  m5_rsi14_reversal_reversed_fixed_2tp_7sl_demo: "M5 Reversed RSI 30/70 · $2 TP / $7 SL",
  m15_rsi14_reversal_ema50_shadow: "RSI(14) reversal + EMA50",
  m5_rsi14_sweep_mss_buy_shadow: "RSI(14) + Sweep/MSS BUY",
  m5_ema_breakout_5: "M5 EMA 9/21 Breakout · $5 TP",
  m5_ema9_21_breakout_final: "EMA 9/21 Breakout Final · 1:1",
  m5_ema_retest_5: "M5 EMA 9/21 Retest · old rule",
  m5_weighted_momentum_research: "M5 Weighted Momentum",
  m15_weighted_momentum_research: "M15 Weighted Momentum",
  m30_momentum_optional_h1: "M30 Momentum (Optional H1)",
  m15_m30_momentum_confluence_optional_h1: "M15/M30 Momentum Confluence (Optional H1)",
}[value] ?? value.replaceAll("_", " "));


// API timestamps are ISO-8601; display fixed Pakistan time regardless of browser locale.
const pakistanDateTime = (value?: string | null) => {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat("en-PK", {
    timeZone: "Asia/Karachi",
    year: "numeric", month: "short", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: true,
  }).format(date);
};

const experimentalEntryStatuses = [
  "EXECUTABLE NOW", "WAITING FOR ENTRY", "SHADOW/HISTORICAL", "MISSED", "EXPIRED", "INVALIDATED",
] as const;

type ExperimentalEntryStatus = typeof experimentalEntryStatuses[number];

type ShadowSetupOutcome = {
  status: "WAITING" | "OPEN" | "TP" | "SL" | "BREAKEVEN_STOP" | "TRAILING_STOP" | "EXPIRED" |
    "EXPIRED_NO_ENTRY" | "INVALIDATED" | "DATA_GAP";
  signal_at: string;
  direction: "BUY" | "SELL";
  entry: number;
  stop: number;
  target: number;
  expiry: string;
  breakeven?: boolean;
  entry_at: string | null;
  entry_price: number | null;
  entry_delay_seconds: number | null;
  closed_at: string | null;
  exit_price: number | null;
  last_mark_at: string | null;
  last_mark: number | null;
  tick_size: number;
  tick_value_profit: number;
  tick_value_loss: number;
  pnl: number | null;
  pnl_r: number | null;
  volume: number;
  currency: string;
};

const shadowOutcomeLabels: Record<ShadowSetupOutcome["status"], string> = {
  WAITING: "Waiting for entry level",
  OPEN: "Level hit · Shadow trade open",
  TP: "Take profit hit",
  SL: "Stop loss hit",
  BREAKEVEN_STOP: "Breakeven stop triggered",
  TRAILING_STOP: "Trailing stop hit",
  EXPIRED: "Closed at expiry",
  EXPIRED_NO_ENTRY: "Expired without an entry hit",
  INVALIDATED: "Invalidated before entry",
  DATA_GAP: "No result · broker price data missing",
};

function shadowPnl(trade: ShadowSetupOutcome, mark = trade.last_mark) {
  if (trade.status === "OPEN" && trade.entry_price != null && mark != null) {
    const move = (mark - trade.entry_price) * (trade.direction === "SELL" ? -1 : 1);
    const tickValue = move >= 0 ? trade.tick_value_profit : trade.tick_value_loss;
    if (trade.tick_size > 0 && tickValue > 0 && trade.currency) {
      return Number((move / trade.tick_size * tickValue * trade.volume).toFixed(2));
    }
  }
  return trade.pnl;
}

const focusedTradeStatus: Record<string, string> = {
  ...shadowOutcomeLabels, "TAKE PROFIT": "Take profit hit",
  "STOP LOSS": "Stop loss hit", TIMED: "Timed exit",
};

const focusedDate = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Karachi", day: "2-digit", month: "short", year: "numeric",
});
const formatFocusDate = (date: string) => focusedDate.format(new Date(date + "T00:00:00+05:00"));

type DualRsiHorizon = "pnl_1h" | "pnl_2h";

const MONITOR_LATE_MS = 3 * 60_000;
const EMA915_TREND_STRATEGY = "m5_ema9_15_trend_1r_be5";

/** Strategies on the Now tab. `live` ones also publish a signal at every closed candle. */
const mainStrategies = [
  ...focusedSignalStrategies.map(([id, name]) => ({ id: id as string, name: name as string, live: true })),
  ...focusedFixedExitStrategies.map(([id, name]) => ({ id: id as string, name: name as string, live: false })),
  { id: "m5_ema_retest_break", name: "M5 EMA 9/21 Retest", live: false },
  { id: "m5_ema_breakout_5", name: "M5 EMA 9/21 Breakout", live: false },
  { id: "m5_ema915_trend_break", name: "M5 EMA 9/15 Trend Breakout · shadow", live: false },
  { id: "m5_ema915_second_pullback", name: "M5 EMA 9/15 Second Pullback · shadow", live: false },
  { id: "m5_ema921_trend_break", name: "M5 EMA 9/21 Trend Breakout · shadow", live: false },
  { id: "m5_ema921_second_pullback", name: "M5 EMA 9/21 Second Pullback · shadow", live: false },
  { id: "m5_ema9_21_breakout_final", name: "EMA 9/21 Breakout Final", live: false },
  { id: "m5_vwap_retest_break", name: "M5 VWAP + EMA 9 Retest", live: false },
  { id: "m5_vwap_ema_cross_balanced", name: "M5 VWAP + EMA Cross · balanced shadow", live: false },
  { id: "m5_vwap_ema_cross_positive_hours_shadow", name: "M5 VWAP + EMA Cross · hour research", live: false },
  { id: EMA915_TREND_STRATEGY, name: "M5 EMA 9/15 Trend", live: false },
];

const separateStrategies = [
  { id: "m5_ema915_base_all_hours", name: "M5 EMA 9/15 Base Breakout · all hours" },
  { id: "m5_ema915_base_pkt_morning", name: "M5 EMA 9/15 Base Breakout · 6 am to noon" },
  { id: "m5_ema_pullback", name: "M5 EMA20 Pullback" },
];

/** Research strategies whose stored names are too technical, or the same on two charts. */
const researchStrategyNames: Record<string, string> = {
  m15_momentum_confirmed: "M15 Momentum · second candle only",
  m15_momentum_confirmed_session: "M15 Momentum · second candle, busy hours",
  m30_momentum_optional_h1_target075: "M30 Momentum · closer target",
  m30_momentum_optional_h1_trail: "M30 Momentum · trailing stop",
  m5_opening_range_breakout_local_open: "M5 Opening Range Breakout · local open times",
  m5_rsi14_reversal_shadow: "M5 RSI Reversal",
  m15_rsi14_reversal_shadow: "M15 RSI Reversal",
  m5_rsi14_sweep_mss_buy_shadow: "M5 RSI and Sweep · BUY only",
  m1_micro_momentum: "M1 Micro Momentum",
  trend_following: "Trend Following",
  trend_pullback: "Trend Pullback",
  breakout_retest: "Breakout Retest",
  range_reversal: "Range Reversal",
  m5_range_mean_reversion: "M5 Range Reversal",
  m5_liquidity_sweep_shift: "M5 Liquidity Sweep",
  m15_engulfing_fibonacci_body: "M15 Engulfing Fibonacci",
  m30_engulfing_fibonacci_body: "M30 Engulfing Fibonacci",
  h1_engulfing_fibonacci_body: "H1 Engulfing Fibonacci",
  h4_engulfing_fibonacci_body: "H4 Engulfing Fibonacci",
};

const signalStrategyName = (id: string) =>
  [...mainStrategies, ...separateStrategies].find(row => row.id === id)?.name
    ?? researchStrategyNames[id] ?? strategyLabel(id);

const shortPakistanTime = (value?: string | null) => {
  const date = new Date(value ?? "");
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Karachi", day: "numeric", month: "short",
    hour: "numeric", minute: "2-digit", hour12: true,
  }).format(date);
};

/** "22 Dec, 8:31 am to 9:06 am"; the second date is shown only when the trade ran past midnight. */
const openToClose = (opened: string, closed: string) => {
  const end = shortPakistanTime(closed);
  if (Number.isNaN(Date.parse(opened)) || Number.isNaN(Date.parse(closed))) return end;
  const sameDay = pakistanDay(opened) === pakistanDay(closed);
  return `${shortPakistanTime(opened)} to ${sameDay ? end.split(", ").at(-1) : end}`;
};

const hourLabel = (hour: number) => `${hour % 12 || 12} ${hour % 24 < 12 ? "am" : "pm"}`;
const hourRange = (from: number, hours = 1) => `${hourLabel(from)} – ${hourLabel(from + hours)}`;

/** Journals without a live P/L are marked against the current quote. 0.01 lot of gold is $1 per $1. */
function openTradePnl(trade: FocusedTrade, live: Overview["live"] | undefined, now: number) {
  if (trade.pnl != null) return trade.pnl;
  const price = trade.side === "BUY" ? live?.tick?.bid : live?.tick?.ask;
  if (!live?.quote_clock?.valid || now >= Date.parse(live.quote_clock.valid_until ?? "")
    || price == null || trade.entry == null) return null;
  return Number(((price - trade.entry) * (trade.side === "BUY" ? 1 : -1)).toFixed(2));
}

type SignalColumn<Row> = {
  label: string; cell: (row: Row) => ReactNode; tone?: (row: Row) => string | undefined;
};

/** A table on wide screens, stacked cards on narrow ones. The first column names the row. */
function SignalTable<Row>({ label, rows, columns, rowKey, empty, pageSize }: {
  label: string; rows: Row[]; columns: SignalColumn<Row>[]; rowKey: (row: Row) => string;
  empty: string; pageSize?: number;
}) {
  const [shown, setShown] = useState(pageSize ?? Infinity);
  if (rows.length === 0) return <p className="signal-footnote">{empty}</p>;
  const [head, ...rest] = columns;
  return <div className="table-card">
    <table className="signal-glance" aria-label={label}>
      <thead><tr>{columns.map(column => <th scope="col" key={column.label}>{column.label}</th>)}</tr></thead>
      <tbody>{rows.slice(0, shown).map(row => <tr key={rowKey(row)}>
        <th scope="row">{head.cell(row)}</th>
        {rest.map(column => <td key={column.label} data-label={column.label} className={column.tone?.(row)}>
          {column.cell(row)}</td>)}
      </tr>)}</tbody>
    </table>
    {pageSize && rows.length > shown && <button type="button" className="signal-more"
      onClick={() => setShown(count => count + pageSize)}>Show more ({rows.length - shown} left)</button>}
  </div>;
}

const muted = (value: ReactNode) => <span className="signal-muted">{value}</span>;
const countCell = (value?: number | null) => value ? value : muted(0);

function SideTag({ side }: { side?: string | null }) {
  return side === "BUY" || side === "SELL"
    ? <span className={`signal-side ${side.toLowerCase()}`}>{side}</span> : muted(side ?? "—");
}

function SignalCard({ label, value, note, tone }: {
  label: string; value: ReactNode; note?: ReactNode; tone?: string;
}) {
  return <div className="signal-now-card">
    <span>{label}</span><strong className={tone}>{value}</strong>{note && <small>{note}</small>}
  </div>;
}

function SignalPicker({ label, value, onChange, groups }: {
  label: string; value: string; onChange: (value: string) => void;
  groups: { name: string; options: { id: string; name: string }[] }[];
}) {
  return <label className="signal-picker"><span>{label}</span>
    <select value={value} onChange={event => onChange(event.target.value)}>
      {groups.map(group => <optgroup label={group.name} key={group.name}>
        {group.options.map(option => <option value={option.id} key={option.id}>{option.name}</option>)}
      </optgroup>)}
    </select>
  </label>;
}

type DemoSwitches = { busy: boolean; onSwitch: (strategies: string[], enabled: boolean) => void };

function PortfolioSwitchButton({ on, busy, onSwitch }: DemoSwitches & { on: boolean | null }) {
  if (on == null) return muted("Unknown");
  return <button type="button" role="switch" aria-checked={on} aria-label="New XM demo trades from the portfolio"
    className={`demo-switch ${on ? "on" : ""}`} disabled={busy} onClick={() => onSwitch(["shadow_portfolio"], !on)}>
    <i aria-hidden="true" />{on ? "On" : "Off"}</button>;
}

const sentenceCase = (value: string) =>
  value.toLowerCase().replaceAll("_", " ").replace(/^./, letter => letter.toUpperCase());

const tradeTypes = {
  shadow: { name: "Shadow", title: "Shadow trades", about: "Every strategy practises here. No orders." },
  portfolio: { name: "Portfolio", title: "Portfolio trades", about: "Written down only, one at a time. No orders." },
  xm: { name: "XM demo", title: "XM demo trades", about: "Real orders on your XM demo account." },
} as const;
type TradeType = keyof typeof tradeTypes;
const tradeTypeIds = Object.keys(tradeTypes) as TradeType[];

/** Where a strategy's trades go besides the shadow record that all of them keep. Null lists mean any strategy. */
function strategyTypes(data: Overview, strategy: string): TradeType[] {
  const { strategies: demo, practice_strategies: practice, portfolio } = data.demo_execution;
  const types: TradeType[] = [];
  if (demo ? demo.includes(strategy) : Boolean(portfolio)) types.push("xm");
  if (practice ? practice.includes(strategy) : practice === null) types.push("portfolio");
  return types.length ? types : ["shadow"];
}

function TypeTags({ types }: { types: TradeType[] }) {
  return <span className="type-tags">{types.map(type =>
    <span className={`type-tag ${type}`} key={type}>{tradeTypes[type].name}</span>)}</span>;
}

function DemoSwitch({ data, strategy, busy, onSwitch }: DemoSwitches & { data: Overview; strategy: string }) {
  if (!data.demo_execution.strategies?.includes(strategy)) return muted("Off");
  const off = data.demo_execution.multi_strategy?.switched_off;
  if (!off) return data.demo_execution.multi_strategy ? muted("Unknown") : "Allowed";
  const on = !off.includes(strategy);
  return <button type="button" role="switch" aria-checked={on} aria-label={`New demo trades for ${signalStrategyName(strategy)}`}
    className={`demo-switch ${on ? "on" : ""}`} disabled={busy} onClick={() => onSwitch([strategy], !on)}>
    <i aria-hidden="true" />{on ? "On" : "Off"}</button>;
}

type FocusedCalendar = NonNullable<Overview["experimental_signals"]["focused_trade_history"]>;
type SignalCandidate = {
  candidate: ExperimentalCandidate; state: ReturnType<typeof experimentalEntryState>;
};

type XmTrade = NonNullable<Overview["demo_execution"]["strategy_history"]>["recent"][number];

const closedByNames: Record<string, string> = {
  TP: "Take profit", "TAKE PROFIT": "Take profit", SL: "Stop loss", "STOP LOSS": "Stop loss", LOCK: "Profit lock",
  TRAILING_STOP: "Profit lock", BREAKEVEN_STOP: "Breakeven stop", HAND: "You, by hand", BOT: "Bot rule or time limit",
  TIMED: "Time limit", EXPIRED: "Time limit", DATA_GAP: "No result, prices missing", BREAKEVEN: "Breakeven stop",
};
const closedBy = (value?: string | null) => closedByNames[value ?? ""] ?? value ?? "—";
const pakistanDay = (value: string) => new Date(Date.parse(value) + 5 * 3_600_000).toISOString().slice(0, 10);
const nameList = (ids?: string[] | null) => ids?.length ? ids.map(signalStrategyName).join(", ") : "any strategy";

/** Won, lost and P/L of closed trades, as the value and note of a card. */
function ResultCard({ label, results }: { label: string; results: (number | null | undefined)[] }) {
  const closed = results.filter(pnl => pnl != null);
  const net = Number(closed.reduce((sum, pnl) => sum + pnl, 0).toFixed(2));
  return <SignalCard label={label} value={signedMoney(net)} tone={pnlTone(net)}
    note={closed.length ? `${closed.filter(pnl => pnl > 0).length} won, ${closed.filter(pnl => pnl < 0).length} lost`
      : "No closed trades"} />;
}

type StrategyResult = { strategy: string; trades: number; wins: number; losses: number; pnl: number };

/** Trades, won, lost and P/L of each strategy, best first. */
function resultsByStrategy(trades: FocusedTrade[]): StrategyResult[] {
  const rows = new Map<string, StrategyResult>();
  for (const trade of trades) {
    const strategy = trade.strategy ?? "unknown";
    const row = rows.get(strategy) ?? { strategy, trades: 0, wins: 0, losses: 0, pnl: 0 };
    row.trades += 1;
    row.wins += Number((trade.pnl ?? 0) > 0);
    row.losses += Number((trade.pnl ?? 0) < 0);
    row.pnl = Number((row.pnl + (trade.pnl ?? 0)).toFixed(2));
    rows.set(strategy, row);
  }
  return [...rows.values()].sort((a, b) => b.pnl - a.pnl);
}

function StrategyResultTable({ label, rows, empty }: { label: string; rows: StrategyResult[]; empty: string }) {
  return <SignalTable label={label} rows={rows} rowKey={row => row.strategy} empty={empty}
    columns={[
      { label: "Strategy", cell: row => signalStrategyName(row.strategy) },
      { label: "Trades", cell: row => row.trades },
      { label: "Won / lost", cell: row => `${row.wins} / ${row.losses}` },
      { label: "Won / lost %", cell: row => <WinLoss wins={row.wins} losses={row.losses} trades={row.trades} /> },
      { label: "Net result", cell: row => signedMoney(row.pnl), tone: row => pnlTone(row.pnl) },
    ]} />;
}

function tradeTime(trade: Pick<FocusedTrade, "opened_at" | "recovered">) {
  return <>{shortPakistanTime(trade.opened_at)}
    {trade.recovered ? <small style={{display: "block", color: "#ffca66"}}>Reconstructed</small> : null}</>;
}

function PortfolioTradeTable({ label, rows, empty, result }: {
  label: string; rows: FocusedTrade[]; empty: string; result: (trade: FocusedTrade) => number | null | undefined;
}) {
  return <SignalTable label={label} rows={rows} pageSize={20} rowKey={trade => trade.id ?? trade.opened_at} empty={empty}
    columns={[
      { label: "Strategy", cell: trade => signalStrategyName(trade.strategy ?? "") },
      { label: "Side", cell: trade => <SideTag side={trade.side} /> },
      { label: "Opened (PKT)", cell: trade => tradeTime(trade) },
      { label: "Closed (PKT)", cell: trade => trade.closed_at ? shortPakistanTime(trade.closed_at) : "Open" },
      { label: "Entry", cell: trade => price(trade.entry) },
      { label: "Stop loss", cell: trade => <>{price(trade.initial_stop ?? trade.stop)}
        {trade.initial_stop != null && trade.initial_stop !== trade.stop && <> <small>moved to {price(trade.stop)}</small></>}</> },
      { label: "Take profit", cell: trade => price(trade.target) },
      { label: "Closed by", cell: trade => trade.closed_at ? closedBy(trade.status) : "—" },
      { label: "Result", cell: trade => signedMoney(result(trade)), tone: trade => pnlTone(result(trade)) },
    ]} />;
}

/** Trades the bot only writes down: one at a time, from the demo's strategies and the practice-only ones.
 * Today's trades are shown on their own; earlier days never mix with them. */
function OwnPortfolio({ data, portfolio, today, now }: {
  data: Overview; portfolio: NonNullable<FocusedCalendar["profit_portfolio"]>; today: string; now: number;
}) {
  const [picked, setPicked] = useState("all");
  const days = portfolio.days ?? {};
  const open = portfolio.trades.filter(trade => !trade.closed_at);
  const todayTrades = days[today]?.trades ?? [];
  const earlierDates = Object.keys(days).filter(date => date < today).sort().reverse();
  const earlier = earlierDates.filter(date => picked === "all" || date === picked).flatMap(date => days[date]?.trades ?? []);
  const earlierNet = total(earlierDates.map(date => days[date]?.net_pnl));
  const pickedName = picked === "all" ? "Earlier days" : formatFocusDate(picked);
  const result = (trade: FocusedTrade) => trade.closed_at ? trade.pnl : openTradePnl(trade, data.live, now);
  return <>
    <p className="signal-plain-note">It takes trades from the strategies marked Portfolio on the{" "}
      <a className="text-link" href="#signals">Signals page</a>. Testing since 8:50 pm on 22 Dec, for every strategy: take profit is as
      far as the stop loss (1:1), and at 75% of the way there the stop loss moves to entry plus $0.10.</p>
    <h2 className="signal-table-title">Today <span className="title-note">{formatFocusDate(today)}</span></h2>
    <div className="summary-row pair">
      <OpenTradeCard title="Open now" trade={openPortfolioTrade(data, now)} />
      <ResultCard label="Closed today" results={todayTrades.map(trade => trade.pnl)} />
    </div>
    <h2 className="signal-table-title">Today by strategy</h2>
    <StrategyResultTable label="Today by strategy" rows={resultsByStrategy(todayTrades)}
      empty="No portfolio trades closed today yet." />
    <h2 className="signal-table-title">Today&apos;s trades</h2>
    {[...open, ...todayTrades, ...earlier].some(trade => trade.recovered) && <p className="signal-plain-note">Reconstructed trades were added from historical prices after a monitoring gap. They count in simulated results and cannot open XM orders.</p>}
    <PortfolioTradeTable label="Today's portfolio trades" rows={[...open, ...todayTrades]} result={result}
      empty="No portfolio trades today yet." />
    <div className="section-split">
      <h2 className="signal-table-title">Earlier days <span className="title-note">Today is not included</span></h2>
      <SignalPicker label="Show" value={picked} onChange={setPicked} groups={[{ name: "Days", options: [
        { id: "all", name: `All earlier days: ${signedMoney(earlierNet)}` },
        ...earlierDates.map(date => ({ id: date, name: `${formatFocusDate(date)}: ${signedMoney(days[date]?.net_pnl ?? 0)}` })),
      ] }]} />
    </div>
    <h2 className="signal-table-title">{pickedName} by strategy</h2>
    <StrategyResultTable key={`strategies-${picked}`} label={`${pickedName} by strategy`} rows={resultsByStrategy(earlier)}
      empty="No portfolio trades closed on earlier days." />
    <h2 className="signal-table-title">{picked === "all" ? "Earlier trades" : `Trades on ${pickedName}`}</h2>
    <PortfolioTradeTable key={picked} label="Earlier portfolio trades" rows={earlier} result={result}
      empty="No trades closed on this day." />
    <p className="signal-footnote">A trade counts on the day it closed. Extra slippage is not included. From 10 am on 16 Dec to
      11 am on 17 Dec it took only M15 Momentum and M30 Weighted. Your two retest rules joined on 18 Dec.{" "}
      {portfolio.paused_at ? "New portfolio trades are paused until midnight."
        : `If a day reaches ${signedMoney(portfolio.arm_profit)} and falls back to ${signedMoney(portfolio.pause_profit)}, it stops until midnight.`}</p>
  </>;
}

function Ema915PortfolioHistory({ data, calendar, now }: {
  data: Overview; calendar: FocusedTradeHistory; now: number;
}) {
  const history = calendar.strategies[EMA915_TREND_STRATEGY];
  const closed = Object.values(history?.days ?? {}).flatMap(day => day.fills)
    .sort((a, b) => Date.parse(b.closed_at ?? b.opened_at) - Date.parse(a.closed_at ?? a.opened_at));
  const open = history?.open_trades ?? [];
  const rows = [...open, ...closed];
  const portfolioTrades = [
    ...(calendar.profit_portfolio?.trades ?? []),
    ...Object.values(calendar.profit_portfolio?.days ?? {}).flatMap(day => day.trades),
  ].filter(trade => trade.strategy === EMA915_TREND_STRATEGY);
  const result = (trade: FocusedTrade) => trade.closed_at ? trade.pnl : openTradePnl(trade, data.live, now);
  return <>
    <p className="signal-plain-note">Closed M5 trend crossovers, with a swing stop, a 1:1 target, and breakeven after +$10. In the
      portfolio, breakeven comes at 75% of the way to take profit.</p>
    <p className="signal-footnote">Fresh tracking began {shortPakistanTime(calendar.ema915_trend_started_at)}. Historical
      backtest trades are not inserted here; this page records only fresh forward observations.</p>
    <div className="summary-row">
      <OpenTradeCard title="Open now" trade={open[0] && { strategy: EMA915_TREND_STRATEGY, side: open[0].side,
        entry: open[0].entry ?? 0, stop: open[0].stop, target: open[0].target, pnl: result(open[0]) ?? null,
        opened_at: open[0].opened_at }} />
      <ResultCard label="All fresh shadow trades" results={closed.map(trade => trade.pnl)} />
      <SignalCard label="Taken by the portfolio" value={String(portfolioTrades.length)}
        note="The portfolio holds only one strategy trade at a time" />
    </div>
    <h2 className="signal-table-title">EMA 9/15 trades, newest first</h2>
    <SignalTable label="EMA 9/15 shadow history" rows={rows} pageSize={20}
      rowKey={trade => `${trade.opened_at}:${trade.side}`}
      empty="No fresh EMA 9/15 trend trade yet. Tracking is active and waiting for the market."
      columns={[
        { label: "Side", cell: trade => <SideTag side={trade.side} /> },
        { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
        { label: "Closed (PKT)", cell: trade => trade.closed_at ? shortPakistanTime(trade.closed_at) : "Open" },
        { label: "Entry", cell: trade => price(trade.entry) },
        { label: "Initial SL", cell: trade => price(trade.initial_stop ?? trade.stop) },
        { label: "Current/final SL", cell: trade => price(trade.stop) },
        { label: "TP (1:1)", cell: trade => price(trade.target) },
        { label: "Breakeven", cell: trade => trade.breakeven_armed || trade.status === "BREAKEVEN" ? "Armed" : "Not armed" },
        { label: "Closed by", cell: trade => trade.closed_at ? closedBy(trade.status) : "Open" },
        { label: "Result", cell: trade => signedMoney(result(trade)), tone: trade => pnlTone(result(trade)) },
      ]} />
  </>;
}

const TRIAL_HOURS = new Set([12, 13, 21]);

function SignalTrial({ calendar }: { calendar: FocusedCalendar }) {
  const trial = calendar.entry_hour_trial;
  const hours = calendar.entry_hours ?? {};
  const rows = Array.from({ length: 24 }, (_, hour) => ({ hour, totals: hours[hour] }));
  return <>
    <div className="entry-now-status blocked"><AlertTriangle size={18} /><div>
      <strong>This is not the official trial score</strong>
      <span>The trial’s locked rules count only valid days, use a fixed strategy list and charge a wider spread and slippage.
        This page shows raw results, so its numbers can be very different from the official score.</span></div></div>
    {trial && <>
      <h2 className="signal-table-title">Trial hours against the rest of the day</h2>
      <SignalTable label="Raw trial results" rowKey={row => row.name} empty="No results yet."
        rows={[
          { name: "Trial hours · 12–2 pm and 9–10 pm", results: trial.groups.selected },
          { name: "All other hours", results: trial.groups.remaining },
        ]}
        columns={[
          { label: "Trades opened in (PKT)", cell: row => row.name },
          { label: "Closed today", cell: row => countCell(row.results.today.trades) },
          { label: "Today’s P/L", cell: row => signedMoney(row.results.today.net_pnl),
            tone: row => pnlTone(row.results.today.net_pnl) },
          { label: `Closed since ${formatFocusDate(trial.start_date)}`, cell: row => countCell(row.results.total.trades) },
          { label: "P/L since then", cell: row => signedMoney(row.results.total.net_pnl),
            tone: row => pnlTone(row.results.total.net_pnl) },
        ]} />
    </>}
    <h2 className="signal-table-title">Every hour of the day, last 30 days</h2>
    <p className="signal-footnote">Trades are grouped by the hour they opened, and every signal is counted. Use this to
      look around, not to pick new hours: some hours will always look good by chance.</p>
    <SignalTable label="Shadow results by entry hour" rows={rows} rowKey={row => String(row.hour)} empty="No results yet."
      columns={[
        { label: "Opened (PKT)", cell: row => <>{hourRange(row.hour)}
          {TRIAL_HOURS.has(row.hour) && <span className="signal-demo-tag">Trial hour</span>}</> },
        { label: "Trades", cell: row => countCell(row.totals?.trades) },
        { label: "Wins", cell: row => countCell(row.totals?.wins) },
        { label: "Losses", cell: row => countCell(row.totals?.losses) },
        { label: "P/L", cell: row => signedMoney(row.totals?.net_pnl), tone: row => pnlTone(row.totals?.net_pnl) },
        { label: "Average trade", cell: row => signedMoney(row.totals?.trades
          ? Number(((row.totals.net_pnl ?? 0) / row.totals.trades).toFixed(2)) : null) },
      ]} />
  </>;
}

function SignalStrategy({ data, candidates, calendar, now, strategy, onPick, breakout }: {
  data: Overview; candidates: SignalCandidate[]; calendar: FocusedCalendar; now: number;
  strategy: string; onPick: (id: string) => void; breakout?: EmaBreakoutDiagnostics;
}) {
  const history = calendar.strategies[strategy];
  const limited = history?.limited;
  const [today, yesterday] = calendar.dates;
  const days = calendar.dates.filter(date => history?.days[date]);
  const all = {
    trades: days.reduce((sum, date) => sum + (history?.days[date]?.trades ?? 0), 0),
    pnl: Number(days.reduce((sum, date) => sum + (history?.days[date]?.net_pnl ?? 0), 0).toFixed(2)),
  };
  const closed = [...history?.days[today]?.fills ?? [], ...history?.days[yesterday]?.fills ?? []];
  const plan = candidates.find(({ candidate, state }) => candidate.strategy_name === strategy
    && state?.fresh && !candidate.historical_signal && candidate.direction != null
    && (state.status === "EXECUTABLE NOW" || state.status === "WAITING FOR ENTRY" || state.shadowAlert)
    && (!candidate.shadow_outcome || candidate.shadow_outcome.status === "WAITING"))?.candidate;
  const trial = strategy === "m5_opening_range_breakout" ? data.experimental_signals.opening_range_trial : null;
  const windows = history?.entry_windows ?? {};
  const counted: SignalColumn<FocusedTrade> = {
    label: "Counted above", cell: trade => trade.extra ? muted("No, extra") : "Yes",
  };
  return <>
    <SignalPicker label="Strategy" value={strategy} onChange={onPick} groups={[
      { name: "Main strategies", options: mainStrategies },
      { name: "Tracked separately", options: separateStrategies },
    ]} />
    {strategy === EMA915_TREND_STRATEGY ? <Ema915PortfolioHistory data={data} calendar={calendar} now={now} />
      : !history ? <p className="signal-footnote">No history for this strategy yet.</p> : <>
      <div className="signal-now">
        <SignalCard label="Open now" value={limited?.open_trades.length ?? 0}
          note={`At most ${limited?.max_open ?? 2} at a time`} />
        <SignalCard label="Closed today" value={signedMoney(limited?.today.net_pnl ?? 0)}
          tone={pnlTone(limited?.today.net_pnl)} note={`${limited?.today.trades ?? 0} shadow trades`} />
        <SignalCard label="Last 15 days" value={signedMoney(limited?.period.net_pnl ?? 0)}
          tone={pnlTone(limited?.period.net_pnl)} note={`${limited?.period.trades ?? 0} shadow trades`} />
      </div>
      {plan && <p className="signal-plain-note"><strong>{plan.direction} setup waiting for its price.</strong> Entry{" "}
        {price(plan.entry)}, take profit {price(plan.take_profit)}, stop loss {price(plan.stop_loss)}.</p>}
      {strategy === "m5_ema_breakout_5" && breakout?.status && <p className="signal-plain-note">
        <strong>{breakout.status}.</strong> {breakout.reason}
        {breakout.level != null && ` Level ${price(breakout.level)}${breakout.side ? ` for a ${breakout.side}` : ""}.`}</p>}
      {strategy === "m5_ema_retest_break" && <p className="signal-plain-note"><strong>M5 retest confirmation. It cannot
        place XM orders.</strong> After EMA 9 crosses EMA 21, it waits for a pullback, then for a candle
        to close past the first high (or low). After the next EMA touch, BUY requires a green close above EMA 9 and SELL a red close below it. The EMAs must stay aligned. Entry uses the next quote. Stop loss is past the last
        20 candles, take profit is the same distance, and from +$7 the stop follows $1 behind the best profit.</p>}
      {(strategy === "m5_ema921_trend_break" || strategy === "m5_ema915_trend_break") && <p className="signal-plain-note">Shadow only. After a crossover within 12 closed M5 bars, price pulls back and breaks the swing high or low. EMA spacing and slope must support the trend. Target 1R.</p>}
      {(strategy === "m5_ema921_second_pullback" || strategy === "m5_ema915_second_pullback") && <p className="signal-plain-note">Shadow only. After the first EMA pullback and a closed breakout, wait for a second pullback. A candle must close beyond the previous high or low in the trend direction. The second EMA touch is optional. Target 1R with the original trailing stop.</p>}
      {strategy === "m5_ema9_21_breakout_final" && <p className="signal-plain-note"><strong>It cannot place XM orders.</strong> EMA 9 must remain on the directional side of EMA 21. After any completed pullback
        (an EMA touch is optional), a fresh quote must break the pre-pullback high or low. The stop is $0.50 beyond the
        pullback swing and the target is 1:1.</p>}
      {strategy === "m5_vwap_retest_break" && <p className="signal-plain-note"><strong>M5 retest confirmation. It cannot
        place XM orders.</strong> It replaced the video strategy. After EMA 9 crosses VWAP, it waits for a
        pullback, then for a candle to close past the first high (or low). It enters as soon as price touches EMA 9 or VWAP
        again. VWAP restarts at 4 am. Stop loss is past the last 20 candles, take profit is the same distance, and from +$7 the
        stop follows $1 behind the best profit.</p>}
      {history.profit_hits && <p className="signal-plain-note">Trades that reached a profit level in the last 15 days:
        {" "}{[2, 4, 5].map(level => `$${level}: ${history.profit_hits?.[level] ?? 0}`).join(" · ")}. One trade can count at
        several levels.</p>}
      {strategy === "m5_vwap_ema_cross_balanced" && <p className="signal-plain-note"><strong>Balanced shadow challenger.</strong>{" "}
        Uses the same closed-candle confirmation, fresh quote, spread check and 2R exit as the video rule. It shortens the
        no-cross window from 2 hours to 1 hour and requires a 0.10 ATR VWAP slope instead of 0.25 ATR. It cannot place XM orders.</p>}
      {strategy === "m5_vwap_ema_cross_positive_hours_shadow" && <p className="signal-plain-note"><strong>Forward hour research only.</strong>{" "}
        Records the balanced rule at 1, 3, 13, 15, 16 and 18 Pakistan time. These hours looked positive in one two-month
        sample but failed the independent October check. This row cannot place XM orders and needs fresh evidence.</p>}

      <h2 className="signal-table-title">Open trades</h2>
      <SignalTable key={`open-${strategy}`} label="Open trades" rows={history.open_trades}
        rowKey={trade => trade.id ?? trade.opened_at} empty="No open trades."
        columns={[
          { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
          { label: "Side", cell: trade => <SideTag side={trade.side} /> },
          { label: "Entry", cell: trade => price(trade.entry) },
          { label: "Take profit", cell: trade => price(trade.target) },
          { label: "Stop loss", cell: trade => price(trade.stop) },
          counted,
          { label: "P/L now", cell: trade => signedMoney(openTradePnl(trade, data.live, now)),
            tone: trade => pnlTone(openTradePnl(trade, data.live, now)) },
        ]} />

      <h2 className="signal-table-title">Closed today and yesterday</h2>
      <SignalTable key={`closed-${strategy}`} label="Closed trades" rows={closed} pageSize={15}
        rowKey={trade => `${trade.id ?? trade.opened_at}-${trade.closed_at}`} empty="No trades closed today or yesterday."
        columns={[
          { label: "Closed (PKT)", cell: trade => shortPakistanTime(trade.closed_at) },
          { label: "Side", cell: trade => <SideTag side={trade.side} /> },
          { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
          { label: "Entry", cell: trade => price(trade.entry) },
          { label: "Result", cell: trade => focusedTradeStatus[trade.status]
            ?? trade.status.toLowerCase().replaceAll("_", " ") },
          counted,
          { label: "P/L", cell: trade => signedMoney(trade.pnl), tone: trade => pnlTone(trade.pnl) },
        ]} />

      <h2 className="signal-table-title">Day by day</h2>
      <p className="signal-footnote">These tables count every signal, even when two trades were already open:{" "}
        {signedMoney(all.pnl)} from {all.trades} trades in 15 days.</p>
      {days.length > 1 && <section className="card"><DayBars label="Profit or loss by day" days={[...days].reverse().map(date =>
        ({ date, label: dayLabel(date), pnl: history.days[date].net_pnl ?? 0, trades: history.days[date].trades }))} /></section>}
      <SignalTable key={`days-${strategy}`} label="Daily results" rows={days} rowKey={date => date}
        empty="No closed trades in the last 15 days."
        columns={[
          { label: "Date (PKT)", cell: date => formatFocusDate(date) },
          { label: "Trades", cell: date => history.days[date].trades },
          { label: "Wins", cell: date => countCell(history.days[date].wins) },
          { label: "Losses", cell: date => countCell(history.days[date].losses) },
          { label: "P/L", cell: date => signedMoney(history.days[date].net_pnl),
            tone: date => pnlTone(history.days[date].net_pnl) },
        ]} />

      <h2 className="signal-table-title">By time opened</h2>
      <SignalTable key={`windows-${strategy}`} label="Results by time opened" empty="No closed trades in the last 15 days."
        rows={Object.keys(windows).length ? Array.from({ length: 8 }, (_, index) => index * 3) : []}
        rowKey={String}
        columns={[
          { label: "Opened (PKT)", cell: hour => hourRange(hour, 3) },
          { label: "Trades", cell: hour => countCell(windows[hour]?.trades) },
          { label: "Wins", cell: hour => countCell(windows[hour]?.wins) },
          { label: "Losses", cell: hour => countCell(windows[hour]?.losses) },
          { label: "P/L", cell: hour => signedMoney(windows[hour]?.net_pnl), tone: hour => pnlTone(windows[hour]?.net_pnl) },
        ]} />

      {trial && <>
        <h2 className="signal-table-title">Exit test: normal targets against ${trial.cash} / ${trial.cash}</h2>
        <SignalTable label="Opening range exit test" rowKey={row => row.name} empty="No results yet."
          rows={[
            { name: "Normal take profit and stop loss", result: trial.original },
            { name: `$${trial.cash} take profit, $${trial.cash} stop loss`, result: trial.fixed },
          ]}
          columns={[
            { label: "Exit", cell: row => row.name },
            { label: "Trades", cell: row => countCell(row.result.entries) },
            { label: "Open", cell: row => countCell(row.result.open) },
            { label: "Wins", cell: row => countCell(row.result.wins) },
            { label: "Losses", cell: row => countCell(row.result.losses) },
            { label: "P/L", cell: row => signedMoney(row.result.net_pnl), tone: row => pnlTone(row.result.net_pnl) },
          ]} />
        <p className="signal-footnote">Since {shortPakistanTime(trial.started_at)} PKT, with one open trade per version.</p>
      </>}
    </>}
  </>;
}

const setupStatus: Record<ExperimentalEntryStatus, string> = {
  "EXECUTABLE NOW": "Ready now", "WAITING FOR ENTRY": "Waiting for price", "SHADOW/HISTORICAL": "Shadow only",
  MISSED: "Price moved away", EXPIRED: "Expired", INVALIDATED: "Cancelled",
};

function SetupList({ candidates, error }: { candidates: SignalCandidate[]; error?: string | null }) {
  const [filter, setFilter] = useState("all");
  const setups = candidates.filter(({ candidate, state }) => state
    && (filter === "all" || (filter === "fresh" ? state.fresh : candidate.shadow_outcome?.status === "OPEN")));
  return <>
    {error && <p role="alert" className="signal-runtime-error">Signal error: {error}</p>}
    <SignalPicker label="Show" value={filter} onChange={setFilter} groups={[{ name: "Setups", options: [
      { id: "all", name: "All recent setups" }, { id: "fresh", name: "New setups only" },
      { id: "open", name: "Setups with an open trade" },
    ] }]} />
    <SignalTable key={filter} label="Recent setups" rows={setups} pageSize={20}
      rowKey={({ candidate }) => candidate.event_id} empty="No setups match."
      columns={[
        { label: "Strategy", cell: ({ candidate }) => signalStrategyName(candidate.strategy_name) },
        { label: "Side", cell: ({ candidate }) => <SideTag side={candidate.direction} /> },
        { label: "Signal (PKT)", cell: ({ candidate }) =>
          shortPakistanTime(candidate.first_qualified_timestamp ?? candidate.detection_timestamp) },
        { label: "Status", cell: ({ state }) => state && <span title={state.detail}>{setupStatus[state.status]}</span> },
        { label: "Entry", cell: ({ candidate }) => price(candidate.entry) },
        { label: "Take profit", cell: ({ candidate }) => price(candidate.take_profit) },
        { label: "Stop loss", cell: ({ candidate }) => price(candidate.stop_loss) },
        { label: "Shadow trade", cell: ({ candidate }) => {
          const outcome = candidate.shadow_outcome;
          if (!outcome) return muted("None");
          const pnl = shadowPnl(outcome);
          return <>{shadowOutcomeLabels[outcome.status]}
            {pnl != null && <> <b className={pnlTone(pnl)}>{signedMoney(pnl)}</b></>}</>;
        } },
      ]} />
    <p className="signal-footnote">A setup is a signal with an entry, take profit and stop loss. None of these are orders.
      On a computer, point at a status to see the reason.</p>
  </>;
}

function SignalChecks({ candidates, today, unique }: {
  candidates: ExperimentalCandidate[]; today: Overview["experimental_signals"]["today"]; unique?: number;
}) {
  return <>
    <div className="signal-now">
      <SignalCard label="Checks today" value={number(today.detected, 0)} note="One per strategy at each closed candle" />
      <SignalCard label="Became a setup" value={number(today.accepted, 0)} note={`${number(unique, 0)} separate opportunities now`} />
      <SignalCard label="Turned down" value={number(today.rejected, 0)} note="One or more rules failed" />
      <SignalCard label="Expired" value={number(today.expired, 0)} note="Price never reached the entry in time" />
    </div>
    <h2 className="signal-table-title">Latest checks without a setup</h2>
    <SignalTable label="Checks without a setup" rows={candidates} rowKey={row => row.event_id} pageSize={20}
      empty="Every recent check produced a setup."
      columns={[
        { label: "Strategy", cell: row => signalStrategyName(row.strategy_name) },
        { label: "Side", cell: row => <SideTag side={row.direction} /> },
        { label: "Checked (PKT)", cell: row => shortPakistanTime(row.detection_timestamp) },
        { label: "Why not", cell: row => <span className="signal-wrap">
          {row.rejection_reasons[0] ?? "Conditions are still developing"}</span> },
      ]} />
  </>;
}

type ThreeCandleExitPlan = {
  tp: number; sl: number; wins: number; losses: number; open: number;
  net: number | null; drawdown: number | null;
};

function FourCandleShadow({ journal, timeframe }: {
  journal: Overview["four_candle_shadow"]; timeframe: "M3" | "M5";
}) {
  const row = journal && !("error" in journal)
    ? journal.timeframes.find(item => item.timeframe === timeframe) : undefined;
  if (!journal || "error" in journal || !row) {
    return <p className="signal-footnote">{journal && "error" in journal ? journal.error : "Waiting for the signal monitor."}</p>;
  }
  const trial = timeframe === "M5" ? journal.m5_ema_trial : undefined;
  const cap = row.risk_cap;
  const summary = cap?.summary ?? row.summary;
  return <>
    <p className="signal-plain-note">After an inside-bar pattern, it enters when candle 4 breaks candle 3’s high or low. The stop is the other side of candle 1, and the target is the same distance.
      {cap && ` Trades risking more than $${cap.usd} are skipped.`}</p>
    {summary && <div className="signal-now">
      <SignalCard label="Closed P/L" value={signedMoney(summary.net_pnl)} tone={pnlTone(summary.net_pnl)}
        note={`${summary.wins} wins, ${summary.losses} losses, ${summary.open} open`} />
      {cap && <SignalCard label="Skipped, risk too high" value={String(cap.skipped)}
        note={row.summary && `Taking them all: ${signedMoney(row.summary.net_pnl)}`} />}
    </div>}
    {trial && <>
      <h2 className="signal-table-title">Test: only trade with the trend</h2>
      <SignalTable label="Four-candle trend test" rowKey={item => item.name} empty="No results yet."
        rows={[{ name: "Normal version", result: trial.baseline },
          { name: `With the trend and $${trial.buffer} past the level`, result: trial.filtered }]}
        columns={[
          { label: "Version", cell: item => item.name },
          { label: "Trades", cell: item => countCell(item.result.entries) },
          { label: "Open", cell: item => countCell(item.result.open) },
          { label: "Wins", cell: item => countCell(item.result.wins) },
          { label: "Losses", cell: item => countCell(item.result.losses) },
          { label: "P/L", cell: item => signedMoney(item.result.net_pnl), tone: item => pnlTone(item.result.net_pnl) },
        ]} />
      <p className="signal-footnote">Both versions started {shortPakistanTime(trial.started_at)} PKT.</p>
    </>}
    <h2 className="signal-table-title">Recent patterns</h2>
    <SignalTable label="Recent four-candle patterns" rows={row.recent} rowKey={item => item.opens_at} pageSize={15}
      empty="Waiting for the first pattern."
      columns={[
        { label: "Pattern (PKT)", cell: item => shortPakistanTime(item.opens_at) },
        { label: "Side", cell: item => item.buy_at && item.sell_at && !item.trade_side ? "Both sides broke"
          : <SideTag side={item.trade_side ?? item.first_direction} /> },
        { label: "Entry", cell: item => number(cap && item.risk_cap_skipped ? null : item.entry) },
        { label: "Take profit", cell: item => number(cap && item.risk_cap_skipped ? null : item.target) },
        { label: "Stop loss", cell: item => price(item.stop) },
        { label: "Result", cell: item => cap && item.risk_cap_skipped ? "Skipped, risk too high"
          : (item.trade_status ?? item.status).toLowerCase().replaceAll("_", " ") },
        { label: "P/L", cell: item => signedMoney(cap && item.risk_cap_skipped ? null : item.pnl),
          tone: item => pnlTone(cap && item.risk_cap_skipped ? null : item.pnl) },
      ]} />
  </>;
}

function ThreeCandleShadow({ journal }: { journal: Overview["three_candle_shadow"] }) {
  const name = (row: { timeframe: string; side: string; formation: string }) =>
    `${row.timeframe} ${row.side} · ${row.formation}`;
  const plans = (journal ?? []).flatMap(row => [
    ...row.plans.map(plan => ({ ...plan, variant: name(row), main: true })),
    ...(row.research ?? []).map(plan => ({ ...plan, variant: name(row), main: false })),
  ]);
  const recent = (journal ?? []).flatMap(row => row.recent.map(trade => ({ ...trade, variant: name(row) })))
    .sort((left, right) => Date.parse(right.opened) - Date.parse(left.opened));
  return <>
    <p className="signal-plain-note">A three-candle pattern: price sweeps a wick, then closes past an earlier candle’s high or
      low. Each version is tested with several take-profit and stop-loss sizes.</p>
    <h2 className="signal-table-title">Results by version</h2>
    <SignalTable label="Three-candle results" rows={plans} rowKey={row => `${row.variant}-${row.main}-${row.tp}-${row.sl}`}
      pageSize={20} empty="Waiting for the signal monitor."
      columns={[
        { label: "Version", cell: row => row.variant },
        { label: "Take profit / stop", cell: row => <>${row.tp} / ${row.sl}{!row.main && <> <small>extra test</small></>}</> },
        { label: "Wins", cell: row => countCell(row.wins) },
        { label: "Losses", cell: row => countCell(row.losses) },
        { label: "Open", cell: row => countCell(row.open) },
        { label: "P/L", cell: row => signedMoney(row.net), tone: row => pnlTone(row.net) },
        { label: "Biggest drop", cell: row => signedMoney(row.drawdown == null ? null : -row.drawdown) },
      ]} />
    <h2 className="signal-table-title">Recent trades</h2>
    <SignalTable label="Recent three-candle trades" rows={recent} pageSize={15} empty="No trades yet."
      rowKey={row => `${row.variant}-${row.opened}-${row.tp_cash}`}
      columns={[
        { label: "Version", cell: row => row.variant },
        { label: "Opened (PKT)", cell: row => shortPakistanTime(row.opened) },
        { label: "Entry", cell: row => price(row.entry) },
        { label: "Take profit", cell: row => price(row.target) },
        { label: "Stop loss", cell: row => price(row.stop) },
        { label: "P/L", cell: row => row.pnl == null ? "Open" : signedMoney(row.pnl), tone: row => pnlTone(row.pnl) },
      ]} />
  </>;
}

function ForwardExitJournal({ journal }: { journal: Overview["forward_exits"] }) {
  if (!journal || "error" in journal) {
    return <p className="signal-footnote">{journal && "error" in journal ? journal.error : "Waiting for the signal monitor."}</p>;
  }
  const recent = journal.strategies.flatMap(row => row.recent.map(trade => ({ ...trade, name: row.name, id: row.id })))
    .sort((left, right) => Date.parse(right.opened) - Date.parse(left.opened));
  const result = (pnl: number | null, reason: string | null) =>
    pnl == null ? muted(reason === "DATA GAP" ? "Data gap" : "Open") : signedMoney(pnl);
  return <>
    <p className="signal-plain-note">The same entries with two different exits. Only trades where both exits have finished
      are compared.</p>
    <SignalTable label="Exit comparison" rows={journal.strategies} rowKey={row => row.id} empty="No results yet."
      columns={[
        { label: "Strategy", cell: row => <>{row.name} <small>{row.baseline}</small></> },
        { label: "Compared", cell: row => `${row.matched} of ${row.entries}` },
        { label: "Original exit", cell: row => signedMoney(row.original_pnl), tone: row => pnlTone(row.original_pnl) },
        { label: "Fixed exit", cell: row => <>{signedMoney(row.fixed_pnl)} <small>${row.cash} / ${row.cash}</small></>,
          tone: row => pnlTone(row.fixed_pnl) },
        { label: "Fixed exit better by", cell: row => signedMoney(row.fixed_pnl == null || row.original_pnl == null ? null
          : Number((row.fixed_pnl - row.original_pnl).toFixed(2))),
          tone: row => row.fixed_pnl == null || row.original_pnl == null ? undefined
            : pnlTone(row.fixed_pnl - row.original_pnl) },
      ]} />
    <h2 className="signal-table-title">Recent trades</h2>
    <SignalTable label="Recent exit comparison trades" rows={recent} pageSize={15} empty="No trades yet."
      rowKey={row => `${row.id}-${row.opened}`}
      columns={[
        { label: "Strategy", cell: row => row.name },
        { label: "Side", cell: row => <SideTag side={row.side} /> },
        { label: "Opened (PKT)", cell: row => shortPakistanTime(row.opened) },
        { label: "Entry", cell: row => price(row.entry) },
        { label: "Original exit", cell: row => result(row.original_pnl, row.original_exit),
          tone: row => pnlTone(row.original_pnl) },
        { label: "Fixed exit", cell: row => result(row.fixed_pnl, row.fixed_exit), tone: row => pnlTone(row.fixed_pnl) },
      ]} />
  </>;
}

type EmaRetestTrade = {
  opened_at: string; side?: string; setup_type?: string | null; tp_cash?: number;
  level: number; entry: number; stop: number; target: number; status: string;
  closed_at: string | null; pnl: number | null; peak: number; trough: number;
  touches: Record<string, string>;
};

function EmaWickShadowJournal({ journal, timeframe }: {
  journal: Overview["ema_wick_shadow"]; timeframe: "M3" | "M5";
}) {
  const track = journal && !("error" in journal)
    ? journal.tracks.find(item => item.timeframe === timeframe) : undefined;
  if (!journal || "error" in journal || !track) {
    return <p className="signal-footnote">{journal && "error" in journal ? journal.error : "Waiting for the signal monitor."}</p>;
  }
  const { state } = track;
  const results: { name: string; open: number | null; tp: number; wins: number; losses: number; net_pnl: number }[] = track.entry_types
    ? track.entry_types.flatMap(group => group.plans.map(plan => ({ ...plan, name: group.name, open: group.open })))
    : (track.plans ?? []).map(plan => ({ ...plan, name: "EMA Retest", open: null }));
  const trades = [...track.trades, ...(timeframe === "M3" ? journal.legacy_trades ?? [] : [])]
    .sort((left, right) => Date.parse(right.opened_at) - Date.parse(left.opened_at));
  return <>
    <p className="signal-plain-note"><strong>{(state.status ?? "Waiting for the signal monitor").toLowerCase()
      .replace(/^./, letter => letter.toUpperCase())}.</strong> {state.reason}
      {state.setup_type && ` Level ${price(state.level)}.`}
      {" "}EMA 9 is {price(state.ema9)} and EMA 21 is {price(state.ema21)}.</p>
    <h2 className="signal-table-title">Results by target</h2>
    <SignalTable label="EMA 9/21 results" rows={results} rowKey={row => `${row.name}-${row.tp}`} empty="No trades yet."
      columns={[
        { label: "Setup", cell: row => row.name },
        { label: "Take profit", cell: row => `$${row.tp}` },
        { label: "Wins", cell: row => countCell(row.wins) },
        { label: "Losses", cell: row => countCell(row.losses) },
        { label: "Open", cell: row => row.open == null ? "—" : countCell(row.open) },
        { label: "P/L", cell: row => signedMoney(row.net_pnl), tone: row => pnlTone(row.net_pnl) },
      ]} />
    <h2 className="signal-table-title">Recent trades</h2>
    <SignalTable label="Recent EMA 9/21 trades" rows={trades} pageSize={15} empty="No trades yet."
      rowKey={row => `${row.opened_at}-${row.setup_type ?? "early"}-${row.tp_cash ?? "original"}`}
      columns={[
        { label: "Opened (PKT)", cell: row => shortPakistanTime(row.opened_at) },
        { label: "Side", cell: row => <SideTag side={row.side ?? "SELL"} /> },
        { label: "Setup", cell: row => `${row.setup_type ?? "Early version"}${row.tp_cash != null ? ` · $${row.tp_cash}` : ""}` },
        { label: "Entry", cell: row => price(row.entry) },
        { label: "Stop loss", cell: row => price(row.stop) },
        { label: "Best", cell: row => signedMoney(row.peak) },
        { label: "Worst", cell: row => signedMoney(row.trough) },
        { label: "P/L", cell: row => row.status === "OPEN" ? <>{signedMoney(row.pnl)} <small>open</small></> : signedMoney(row.pnl),
          tone: row => pnlTone(row.pnl) },
      ]} />
    <p className="signal-footnote">Each entry is tested with a $4 and a $5 target, so it appears twice. Best and worst are the
      highest profit and loss while the trade was open.</p>
  </>;
}

type DualRsiPeriod = { signals: number } & Record<DualRsiHorizon, {
  settled: number; wins: number; losses: number; flat: number;
  gross_profit: number; gross_loss: number; net_pnl: number | null;
  average_pnl: number | null; win_rate: number | null; profit_factor: number | null;
}>;

function DualRsiJournal({ journal, now }: { journal: Overview["dual_rsi"]; now: number }) {
  const [period, setPeriod] = useState("summary");
  const [horizon, setHorizon] = useState("pnl_2h");
  if (!journal?.enabled) return <p className="signal-footnote">This strategy is turned off.</p>;
  const span = period === "today" ? "today" : "summary";
  const exit: DualRsiHorizon = horizon === "pnl_1h" ? "pnl_1h" : "pnl_2h";
  const todayStart = Date.parse(journal.today_start);
  const signals = journal.timeframes.flatMap(frame => frame.recent
    .filter(signal => span === "summary" || Date.parse(signal.candle_close) >= todayStart)
    .map(signal => ({ ...signal, timeframe: frame.timeframe })))
    .sort((left, right) => Date.parse(right.candle_close) - Date.parse(left.candle_close));
  return <>
    <p className="signal-plain-note">A momentum signal from a slow and a fast RSI. It has no take profit or stop loss yet, so
      each signal is simply closed after one or two hours.</p>
    <div className="signal-pickers">
      <SignalPicker label="Period" value={period} onChange={setPeriod} groups={[{ name: "Period", options: [
        { id: "summary", name: "Last 22 days" }, { id: "today", name: "Today" }] }]} />
      <SignalPicker label="Close after" value={horizon} onChange={setHorizon} groups={[{ name: "Close after", options: [
        { id: "pnl_1h", name: "1 hour" }, { id: "pnl_2h", name: "2 hours" }] }]} />
    </div>
    <SignalTable label="Dual RSI results" rows={journal.timeframes} rowKey={row => row.timeframe} empty="Waiting for closed candles."
      columns={[
        { label: "Chart", cell: row => row.timeframe },
        { label: "Latest signal", cell: row => row.latest?.direction ? <SideTag side={row.latest.direction} /> : muted("No signal") },
        { label: "Signals", cell: row => countCell(row[span].signals) },
        { label: "Wins", cell: row => countCell(row[span][exit].wins) },
        { label: "Losses", cell: row => countCell(row[span][exit].losses) },
        { label: "Profit factor", cell: row => number(row[span][exit].profit_factor) },
        { label: "P/L", cell: row => signedMoney(row[span][exit].net_pnl), tone: row => pnlTone(row[span][exit].net_pnl) },
      ]} />
    <h2 className="signal-table-title">Recent signals</h2>
    <SignalTable key={span} label="Recent Dual RSI signals" rows={signals} pageSize={15} empty="No signals in this period."
      rowKey={row => `${row.timeframe}-${row.candle_close}`}
      columns={[
        { label: "Signal (PKT)", cell: row => shortPakistanTime(row.candle_close) },
        { label: "Side", cell: row => <SideTag side={row.direction} /> },
        { label: "Chart", cell: row => row.timeframe },
        { label: "Entry", cell: row => price(row.entry_price) },
        ...(["pnl_1h", "pnl_2h"] as const).map((key, index) => ({
          label: `After ${index + 1} hour${index ? "s" : ""}`,
          cell: (row: typeof signals[number]) => row[key] != null ? signedMoney(row[key])
            : muted(now < Date.parse(row.candle_close) + (index + 1) * 3_600_000 ? "Waiting" : "No data"),
          tone: (row: typeof signals[number]) => pnlTone(row[key]),
        })),
      ]} />
  </>;
}

function EmaCrossoverJournal({ diagnostics }: { diagnostics: EmaDiagnostics | undefined }) {
  const alignment = diagnostics?.alignment;
  const follow = { FAILED: "Failed", WATCHING: "Watching", GAP: "Data missing", HELD: "Held for 3 candles" };
  return <>
    {diagnostics?.error && <p role="alert" className="signal-runtime-error">{diagnostics.error}</p>}
    <p className="signal-plain-note">{alignment ? <>At the last M5 candle ({shortPakistanTime(alignment.candle_close)} PKT),
      EMA 9 was {price(alignment.ema9)} and EMA 21 was {price(alignment.ema21)}:{" "}
      <strong>{alignment.alignment.toLowerCase()}</strong>.</> : "Waiting for the signal monitor."}</p>
    <SignalTable label="EMA 9/21 crosses today and yesterday" rows={diagnostics?.events ?? []} pageSize={15}
      rowKey={event => event.candle_close} empty="No crosses today or yesterday."
      columns={[
        { label: "Cross (PKT)", cell: event => shortPakistanTime(event.candle_close) },
        { label: "Side", cell: event => <SideTag side={event.direction} /> },
        { label: "Next candles", cell: event => event.follow_through ? follow[event.follow_through.status] : "—" },
        { label: "Shadow result", cell: event => event.shadow_outcome?.entry_at
          ? <>{signedMoney(shadowPnl(event.shadow_outcome))}{event.shadow_outcome.status === "OPEN" && <> <small>open</small></>}</>
          : muted(event.shadow_outcome?.status === "WAITING" ? "Waiting" : "No trade"),
          tone: event => event.shadow_outcome?.entry_at ? pnlTone(shadowPnl(event.shadow_outcome)) : undefined },
        { label: "XM demo", cell: event => event.xm_result ? signedMoney(event.xm_result.pnl) : muted("None"),
          tone: event => pnlTone(event.xm_result?.pnl) },
        { label: "Reason", cell: event => <span className="signal-wrap">{event.reason}</span> },
      ]} />
  </>;
}

const researchStrategies = [
  { id: "ema_cross", name: "M5 EMA 9/21 crosses" },
  { id: "ema_m5", name: "M5 EMA 9/21 retest and breakout" },
  { id: "ema_m3", name: "M3 EMA 9/21 retest and breakout" },
  { id: "four_m5", name: "M5 four-candle breakout" },
  { id: "four_m3", name: "M3 four-candle breakout" },
  { id: "three", name: "Three-candle wick sweep" },
  { id: "dual_rsi", name: "Dual RSI momentum" },
  { id: "exits", name: "Exit comparison" },
];

/** Rough extra cost of one 0.01-lot trade in a real market: wider spread and slippage. */
const EXTRA_COST = 0.45;
const MIN_TRADES = 30;

type LimitedPeriod = NonNullable<FocusedTradeHistory["strategies"][string]["limited"]>["period"];

function strategyVerdict(period?: LimitedPeriod): { text: string; tone: string } {
  const net = period?.net_pnl ?? 0;
  if (!period || period.trades < MIN_TRADES) return { text: "Too few trades", tone: "quiet" };
  if (net <= 0) return { text: "Losing", tone: "bad" };
  const afterCosts = net - period.trades * EXTRA_COST;
  if (afterCosts <= 0) return { text: "Too small to cover costs", tone: "warn" };
  if (afterCosts - (period.best_day ?? 0) <= 0) return { text: "Relies on one day", tone: "warn" };
  return { text: "Promising, not proven", tone: "good" };
}

/** Won % and lost % of closed trades. A trade closed at exactly $0 counts as neither. */
function WinLoss({ wins = 0, losses = 0, trades = 0 }: { wins?: number; losses?: number; trades?: number }) {
  if (!trades) return muted("—");
  return <span className="win-loss" title={`${wins} won, ${losses} lost, of ${trades} trades`}>
    <span className="positive">{percent(wins, trades)}</span><span aria-hidden="true"> / </span>
    <span className="sr-only"> won, </span><span className="negative">{percent(losses, trades)}</span>
    <span className="sr-only"> lost</span></span>;
}

const percent = (wins = 0, trades = 0) => trades ? `${number(wins / trades * 100, 0)}%` : "—";
const lossAmount = (value?: number | null) => signedMoney(value == null ? null : -value);

function experimentalEntryState(
  candidate: ExperimentalCandidate,
  now: number,
  maxSignalAge: number | undefined,
  live: Overview["live"] | undefined,
) {
  const detected = Date.parse(candidate.detection_timestamp);
  const expiry = Date.parse(candidate.expiry);
  const age = (now - detected) / 1000;
  const fresh = candidate.historical_signal === false &&
    typeof maxSignalAge === "number" && age >= 0 && age <= maxSignalAge;
  const quoteFresh = live?.quote_clock?.valid === true &&
    now < Date.parse(live.quote_clock.valid_until ?? "");
  const connected = candidate.execution_scope === "XM_DEMO_CONNECTED" &&
    candidate.xm_demo_connected === true;
  const ready = candidate.execution_readiness;
  const price = candidate.direction === "BUY" ? live?.tick?.ask : live?.tick?.bid;
  const { entry, entry_distance: distance, entry_tolerance: tolerance } = candidate;
  const withinTolerance = typeof price === "number" && Number.isFinite(price) &&
    typeof entry === "number" && Number.isFinite(entry) &&
    typeof tolerance === "number" && Number.isFinite(tolerance) && tolerance > 0 &&
    typeof distance === "number" && Number.isFinite(distance) &&
    distance >= 0 && distance <= tolerance && Math.abs(price - entry) <= tolerance;
  const result = (status: ExperimentalEntryStatus, detail: string, shadowAlert = false) =>
    ({ status, detail, age, fresh, shadowAlert });

  const qualification = candidate.qualification_status;
  if (candidate.direction !== "BUY" && candidate.direction !== "SELL") return null;
  if (qualification !== "QUALIFIED" && qualification !== "INVALIDATED" &&
      !candidate.first_qualified_timestamp) return null;
  if (candidate.qualification_status === "EXPIRED" || now >= expiry) {
    return result("EXPIRED", "The original entry window has ended.");
  }
  if (candidate.qualification_status === "INVALIDATED" || ready === "INVALIDATED" ||
      ready === "INVALID_LEVELS" || ready === "PRICE_PASSED_TARGET_OR_STOP" ||
      ready === "EXPIRED_OR_INVALID_TIME" || !Number.isFinite(expiry) || !(age >= 0)) {
    return result("INVALIDATED", candidate.execution_reason ?? "The price levels or signal times are invalid.");
  }
  if (qualification !== "QUALIFIED") {
    return result("INVALIDATED", candidate.rejection_reasons[0] ?? "The setup lost qualification.");
  }
  if (ready === "MISSED_ENTRY") {
    return result("MISSED", candidate.execution_reason ?? "The original entry is no longer available.");
  }
  if (ready === "AWAY_FROM_ENTRY" && fresh && quoteFresh) {
    return result("WAITING FOR ENTRY", candidate.execution_reason ?? "Price is outside the entry range.");
  }
  if (!connected || !fresh) {
    return result(
      "SHADOW/HISTORICAL",
      fresh ? candidate.execution_reason ?? "Shadow research observation."
        : "This signal is outside the freshness window or its age is unverified.",
      fresh && candidate.execution_scope === "SHADOW_ONLY" && quoteFresh &&
        withinTolerance && ready === "RECHECK_TRIGGER",
    );
  }
  if (ready === "EXECUTABLE" && candidate.execution_eligible === true &&
      quoteFresh && live.demo_verified && withinTolerance) {
    return result("EXECUTABLE NOW", "Fresh XM demo signal within entry tolerance.");
  }
  const detail = !quoteFresh ? "Waiting for a fresh broker quote."
    : ready === "RECHECK_TRIGGER" ? "Price is near entry. A fresh closed-candle trigger and risk checks are required."
    : ready === "EXECUTABLE" && !withinTolerance ? "Price is outside the entry tolerance."
    : candidate.execution_reason ?? "Waiting for all entry conditions.";
  return result("WAITING FOR ENTRY", detail);
}

function StatusDot({ ok }: { ok: boolean }) {
  return <span className={`status-dot ${ok ? "ok" : "bad"}`} aria-hidden="true" />;
}

/** Whether gold is trading. New York hours, because the market closes there at 5 pm and reopens at 6 pm. */
function priceState(live: Overview["live"], now: number): { text: string; tone: string } {
  if (live.quote_clock?.valid && now < Date.parse(live.quote_clock.valid_until ?? "")) return { text: "Live", tone: "good" };
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York", weekday: "short", hour: "numeric", hourCycle: "h23",
  }).formatToParts(now);
  const day = parts.find(part => part.type === "weekday")?.value;
  const hour = Number(parts.find(part => part.type === "hour")?.value);
  const closed = day === "Sat" || hour === 17 || (day === "Fri" && hour >= 17) || (day === "Sun" && hour < 18);
  return closed ? { text: "Market closed", tone: "quiet" } : { text: "Price not updating", tone: "bad" };
}

type OpenTrade = {
  strategy: string; side: string; entry: number; stop?: number | null; target?: number | null;
  pnl: number | null; opened_at: string;
};

/** Where price is between the stop loss and the take profit. 0.01 lot of gold is $1 per $1. */
function TradeTrack({ trade }: { trade: OpenTrade }) {
  const { entry, stop, target, pnl } = trade;
  if (!stop || !target || stop === target || pnl == null) return null;
  const current = entry + (trade.side === "SELL" ? -pnl : pnl);
  const at = (value: number) => Math.min(100, Math.max(0, (value - stop) / (target - stop) * 100));
  const from = Math.min(at(entry), at(current));
  return <div className="trade-track" role="img"
    aria-label={`Price is about ${price(current)}, between stop loss ${price(stop)} and take profit ${price(target)}`}>
    <div><i className={pnlTone(pnl)} style={{ left: `${from}%`, width: `${Math.abs(at(current) - at(entry))}%` }} />
      <b style={{ left: `${at(entry)}%` }} /><em className={pnlTone(pnl)} style={{ left: `${at(current)}%` }} /></div>
    <p><span>SL {price(stop)}</span><span>Entry {price(entry)}</span><span>TP {price(target)}</span></p>
  </div>;
}

function OpenTradeCard({ title, trade, unknown }: { title: string; trade?: OpenTrade; unknown?: boolean }) {
  return <article className="card open-trade">
    <header><h3>{title}</h3>{trade && <SideTag side={trade.side} />}</header>
    {!trade ? <div className="empty-state"><CircleDashed size={18} aria-hidden="true" />
      <span><strong>{unknown ? "MT5 is not answering" : "No open trade"}</strong>
        <small>{unknown ? "Trying again." : "Waiting for the next signal."}</small></span></div> : <>
      <strong className={`open-trade-result ${pnlTone(trade.pnl)}`}>{trade.pnl == null ? "Open" : signedMoney(trade.pnl)}</strong>
      <p className="signal-footnote">{signalStrategyName(trade.strategy)} · opened {shortPakistanTime(trade.opened_at)}</p>
      <TradeTrack trade={trade} />
    </>}
  </article>;
}

const xmPortfolioTrades = (data: Overview) =>
  (data.demo_execution.strategy_history?.recent ?? []).filter(trade => trade.portfolio);

function openXmTrade(data: Overview): OpenTrade | undefined {
  const trade = xmPortfolioTrades(data).find(item => item.net_pnl == null);
  return trade && { strategy: trade.strategy, side: trade.direction, entry: trade.entry, stop: trade.stop,
    target: trade.target, pnl: trade.floating_pnl ?? null, opened_at: trade.opened_at };
}

function openPortfolioTrade(data: Overview, now: number): OpenTrade | undefined {
  const trade = data.experimental_signals.focused_trade_history?.profit_portfolio?.trades.find(item => !item.closed_at);
  return trade && { strategy: trade.strategy ?? "", side: trade.side, entry: trade.entry ?? 0, stop: trade.stop,
    target: trade.target, pnl: openTradePnl(trade, data.live, now), opened_at: trade.opened_at };
}

const shortDate = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Karachi", day: "numeric", month: "short" });
const dayLabel = (date: string) => shortDate.format(new Date(date + "T00:00:00+05:00"));
const total = (values: (number | null | undefined)[]) =>
  Number(values.reduce<number>((sum, value) => sum + (value ?? 0), 0).toFixed(2));

/** Closed trades added up by Pakistan day, oldest first. */
function dailyResults(trades: { closed_at?: string | null; pnl: number | null | undefined }[]): DayResult[] {
  const days = new Map<string, (number | null | undefined)[]>();
  for (const trade of trades) {
    if (!trade.closed_at || trade.pnl == null) continue;
    const date = pakistanDay(trade.closed_at);
    days.set(date, [...days.get(date) ?? [], trade.pnl]);
  }
  return [...days].sort(([left], [right]) => left.localeCompare(right))
    .map(([date, results]) => ({ date, label: dayLabel(date), pnl: total(results), trades: results.length }));
}

type ClosedTrade = {
  id: string; strategy: string; side: string; opened_at: string; closed_at: string; pnl: number | null;
};
/** One kind of trade. `days` covers up to 15 days, oldest first; `closed` is newest first. */
type TradeBook = { known: boolean; waiting: string; open: OpenTrade[]; closed: ClosedTrade[]; days: DayResult[] };

function tradeBooks(data: Overview, rows: StrategyRow[], now: number): Record<TradeType, TradeBook> {
  const calendar = data.experimental_signals.focused_trade_history;
  const portfolio = calendar?.profit_portfolio;
  const newest = (trades: ClosedTrade[]) =>
    trades.sort((left, right) => Date.parse(right.closed_at) - Date.parse(left.closed_at));
  const closedXm = xmPortfolioTrades(data).filter(trade => trade.closed_at);
  const xm = openXmTrade(data);
  const own = openPortfolioTrade(data, now);
  const listed = new Set(rows.map(row => row.id));
  const close = (trade: FocusedTrade): ClosedTrade => ({ id: `${trade.strategy}-${trade.id ?? trade.opened_at}`,
    strategy: trade.strategy ?? "", side: trade.side, opened_at: trade.opened_at, closed_at: trade.closed_at ?? "",
    pnl: trade.pnl });
  return {
    shadow: {
      known: Boolean(calendar), waiting: "Waiting for the signal monitor.", open: openShadowTrades(data, rows, now),
      closed: newest((calendar?.recent_trades ?? []).filter(trade => listed.has(trade.strategy ?? "")).map(close)),
      days: Object.entries(calendar?.limited_days ?? {}).sort(([left], [right]) => left.localeCompare(right))
        .map(([date, day]) => ({ date, label: dayLabel(date), pnl: day.net_pnl, trades: day.trades })),
    },
    portfolio: {
      known: Boolean(portfolio), waiting: "Waiting for the signal monitor.", open: own ? [own] : [],
      closed: newest(Object.values(portfolio?.days ?? {}).flatMap(day => day.trades).map(close)),
      days: dailyResults(Object.values(portfolio?.days ?? {}).flatMap(day => day.trades)),
    },
    xm: {
      known: data.demo_execution.strategy_history != null, waiting: "MT5 is not answering. Trying again.",
      open: xm ? [xm] : [],
      closed: newest(closedXm.map(trade => ({ id: String(trade.position_id), strategy: trade.strategy,
        side: trade.direction, opened_at: trade.opened_at, closed_at: trade.closed_at ?? "", pnl: trade.net_pnl }))),
      days: dailyResults(closedXm.map(trade => ({ closed_at: trade.closed_at, pnl: trade.net_pnl }))),
    },
  };
}

/** Today and the six days before it, in Pakistan time. */
const lastWeek = (now: number) => new Set(Array.from({ length: 7 }, (_, index) =>
  pakistanDay(new Date(now - index * 86_400_000).toISOString())));

function TradeCard({ type, book, now, extra }: { type: TradeType; book: TradeBook; now: number; extra?: ReactNode }) {
  const { title, about } = tradeTypes[type];
  const days = lastWeek(now);
  const week = book.days.filter(day => days.has(day.date));
  const today = week.find(day => day.date === pakistanDay(new Date(now).toISOString()));
  const net = total(week.map(day => day.pnl));
  const count = week.reduce((sum, day) => sum + day.trades, 0);
  const open = book.open.slice(0, 3);
  return <section className="card trade-card">
    <header><h2><i className={`type-dot ${type}`} aria-hidden="true" />{title}</h2><p>{about}</p></header>
    {!book.known ? <p className="signal-footnote">{book.waiting}</p> : <>
      <div className="trade-card-result">
        <div><strong className={pnlTone(net)}>{signedMoney(net)}</strong><small>Last 7 days, {count} trades</small></div>
        <dl><div><dt>Today</dt><dd className={pnlTone(today?.pnl)}>{signedMoney(today?.pnl ?? 0)}</dd></div>{extra}</dl>
      </div>
      <h3>Open now</h3>
      {book.open.length === 0 ? <p className="trade-none">No open trade</p>
        : <ul className="trade-list">{open.map(trade => <li key={`${trade.strategy}-${trade.opened_at}`}>
          <SideTag side={trade.side} /><span title={signalStrategyName(trade.strategy)}>{signalStrategyName(trade.strategy)}
            <small>Since {shortPakistanTime(trade.opened_at)}</small></span>
          <strong className={pnlTone(trade.pnl)}>{trade.pnl == null ? "Open" : signedMoney(trade.pnl)}</strong></li>)}</ul>}
      {book.open.length === 1 && <TradeTrack trade={book.open[0]} />}
      {book.open.length > 3 && <p className="trade-none">And {book.open.length - 3} more</p>}
      <h3>Last closed</h3>
      {book.closed.length === 0 ? <p className="trade-none">No closed trades yet</p>
        : <ul className="trade-list">{book.closed.slice(0, 6 - Math.max(1, open.length)).map(trade => <li key={trade.id}>
          <SideTag side={trade.side} /><span title={signalStrategyName(trade.strategy)}>{signalStrategyName(trade.strategy)}
            <small>{openToClose(trade.opened_at, trade.closed_at)}</small></span>
          <strong className={pnlTone(trade.pnl)}>{trade.pnl == null ? muted("No result") : signedMoney(trade.pnl)}</strong></li>)}</ul>}
    </>}
    <a className="text-link" href={`#trades/${type}`}>See all {title.replace("Shadow", "shadow").replace("Portfolio", "portfolio")}</a>
  </section>;
}

function HomePage({ data, rows, now, current, signals }: {
  data: Overview; rows: StrategyRow[]; now: number; current: boolean; signals: ExperimentalCandidate[];
}) {
  const [shown, setShown] = useState<TradeType>("xm");
  const books = tradeBooks(data, rows, now);
  const { account } = data.live;
  return <>
    <div className="trade-cards">{tradeTypeIds.map(type => <TradeCard key={type} type={type} book={books[type]} now={now}
      extra={type === "xm" && <div><dt>Balance</dt><dd>{account ? `$${price(account.balance)}` : "—"}</dd></div>} />)}</div>
    <SignalBoard data={data} rows={rows} current={current} now={now} />
    <section className="card">
      <header className="card-head"><h2>Profit or loss by day</h2>
        <div className="segmented" role="group" aria-label="Which trades to show">{tradeTypeIds.map(type =>
          <button type="button" key={type} aria-pressed={shown === type} onClick={() => setShown(type)}>{tradeTypes[type].name}</button>)}</div>
      </header>
      {books[shown].known ? <DayBars key={shown} days={books[shown].days.slice(-15)} label={`${tradeTypes[shown].name} profit or loss by day`} />
        : <p className="signal-footnote">{books[shown].waiting}</p>}
    </section>
    <LiveChart api={API} signals={signals} />
  </>;
}

/** Every shadow trade, with at most two open per strategy. */
function ShadowPage({ data, rows, now }: { data: Overview; rows: StrategyRow[]; now: number }) {
  const [picked, setPicked] = useState("all");
  const calendar = data.experimental_signals.focused_trade_history;
  if (!calendar) return <p className="signal-footnote">Shadow trades are waiting for the signal monitor.</p>;
  const match = (trade: { strategy?: string }) => picked === "all" ? rows.some(row => row.id === trade.strategy)
    : trade.strategy === picked;
  const open = openShadowTrades(data, rows, now).filter(match);
  const closed = (calendar.recent_trades ?? []).filter(match);
  const today = calendar.limited_days?.[calendar.dates[0]];
  const sum = (dates: string[]) => {
    const days = dates.flatMap(date => calendar.limited_days?.[date] ?? []);
    return { pnl: total(days.map(day => day.net_pnl)), trades: days.reduce((count, day) => count + day.trades, 0) };
  };
  const week = sum(calendar.dates.slice(0, 7));
  const all = sum(calendar.dates);
  const allOpen = openShadowTrades(data, rows, now);
  return <>
    <div className="signal-now">
      <SignalCard label="Open now" value={allOpen.length} note="All strategies together" />
      <SignalCard label="Closed today" value={signedMoney(today?.net_pnl ?? 0)} tone={pnlTone(today?.net_pnl)}
        note={`${today?.trades ?? 0} trades`} />
      <SignalCard label="Last 7 days" value={signedMoney(week.pnl)} tone={pnlTone(week.pnl)} note={`${week.trades} trades`} />
      <SignalCard label="Last 15 days" value={signedMoney(all.pnl)} tone={pnlTone(all.pnl)} note={`${all.trades} trades`} />
    </div>
    <SignalPicker label="Strategy" value={picked} onChange={setPicked} groups={[
      { name: "Show", options: [{ id: "all", name: "All strategies" }] },
      ...tradeTypeIds.map(type => ({ name: tradeTypes[type].name,
        options: rows.filter(row => strategyTypes(data, row.id)[0] === type) })).filter(group => group.options.length),
    ]} />
    {[...open, ...closed].some(trade => trade.recovered) && <p className="signal-plain-note">Reconstructed trades were added from historical prices after a monitoring gap. They count in simulated results and cannot open XM orders.</p>}
    <h2 className="signal-table-title">Open trades</h2>
    <SignalTable label="Open shadow trades" rows={open} empty="No open shadow trades."
      rowKey={trade => `${trade.strategy}-${trade.opened_at}`}
      columns={[
        { label: "Strategy", cell: trade => signalStrategyName(trade.strategy) },
        { label: "Side", cell: trade => <SideTag side={trade.side} /> },
        { label: "Opened (PKT)", cell: trade => tradeTime(trade) },
        { label: "Entry", cell: trade => price(trade.entry) },
        { label: "Stop loss", cell: trade => price(trade.stop) },
        { label: "Take profit", cell: trade => price(trade.target) },
        { label: "P/L now", cell: trade => signedMoney(trade.pnl), tone: trade => pnlTone(trade.pnl) },
      ]} />
    <h2 className="signal-table-title">Closed trades</h2>
    <SignalTable key={picked} label="Closed shadow trades" rows={closed} pageSize={20} empty="No recent closed trades."
      rowKey={trade => `${trade.strategy}-${trade.id ?? trade.opened_at}`}
      columns={[
        { label: "Strategy", cell: trade => signalStrategyName(trade.strategy ?? "") },
        { label: "Side", cell: trade => <SideTag side={trade.side} /> },
        { label: "Opened (PKT)", cell: trade => tradeTime(trade) },
        { label: "Closed (PKT)", cell: trade => shortPakistanTime(trade.closed_at) },
        { label: "Entry", cell: trade => price(trade.entry) },
        { label: "Stop loss", cell: trade => price(trade.stop) },
        { label: "Take profit", cell: trade => price(trade.target) },
        { label: "Closed by", cell: trade => closedBy(trade.status) },
        { label: "Result", cell: trade => signedMoney(trade.pnl), tone: trade => pnlTone(trade.pnl) },
      ]} />
    <p className="signal-footnote">These are the newest 120 closed trades of all strategies, at 0.01 lot and with at most two open
      per strategy. When strategies take the same trade, each one lists it, but the totals count it once.</p>
  </>;
}

/** Real orders on the XM demo account, opened by the one-at-a-time portfolio. */
function XmPortfolio({ data, today, switches }: { data: Overview; today: string; switches: DemoSwitches }) {
  const history = data.demo_execution.strategy_history;
  const mode = data.demo_execution.portfolio;
  const trades = xmPortfolioTrades(data);
  const closed = trades.filter(trade => trade.closed_at);
  const byStrategy = [...new Set(closed.map(trade => trade.strategy))].map(strategy => {
    const results = closed.filter(trade => trade.strategy === strategy).map(trade => trade.net_pnl ?? 0);
    return { strategy, trades: results.length, wins: results.filter(pnl => pnl > 0).length,
      losses: results.filter(pnl => pnl < 0).length, pnl: total(results) };
  }).sort((left, right) => right.pnl - left.pnl);
  return <>
    {mode && <div className="card switch-row"><div><strong>New XM demo trades</strong>
      <small>From {nameList(data.demo_execution.strategies)}, in that order. Off leaves an open trade alone.</small></div>
      <PortfolioSwitchButton on={mode.on} {...switches} /></div>}
    {!history ? <p className="signal-footnote">MT5 did not answer just now. Trying again.</p> : <>
      <div className="summary-row">
        <OpenTradeCard title="Open now" trade={openXmTrade(data)} />
        <ResultCard label="Closed today" results={closed.filter(trade =>
          pakistanDay(trade.closed_at ?? "") === today).map(trade => trade.net_pnl)} />
        <ResultCard label="Last 7 days" results={closed.map(trade => trade.net_pnl)} />
      </div>
      <h2 className="signal-table-title">Trades</h2>
      <SignalTable label="XM demo trades" rows={trades} pageSize={20} rowKey={trade => String(trade.position_id)}
        empty="No XM trades in the last 7 days."
        columns={[
          { label: "Strategy", cell: trade => signalStrategyName(trade.strategy) },
          { label: "Side", cell: trade => <SideTag side={trade.direction} /> },
          { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
          { label: "Closed (PKT)", cell: trade => trade.closed_at ? shortPakistanTime(trade.closed_at) : "Open" },
          { label: "Entry", cell: trade => price(trade.entry) },
          { label: "Exit", cell: trade => price(trade.exit) },
          { label: "Closed by", cell: trade => trade.closed_at ? closedBy(trade.closed_by) : "—" },
          { label: "Result", cell: (trade: XmTrade) => signedMoney(trade.net_pnl ?? trade.floating_pnl),
            tone: trade => pnlTone(trade.net_pnl ?? trade.floating_pnl) },
        ]} />
      <p className="signal-footnote">Profit lock means the stop loss had already moved into profit. Results include XM’s charges.
        XM has followed the portfolio since 17 Dec.</p>
      <h2 className="signal-table-title">By strategy, last 7 days</h2>
      <SignalTable label="XM results by strategy" rows={byStrategy} rowKey={row => row.strategy} empty="No closed trades yet."
        columns={[
          { label: "Strategy", cell: row => signalStrategyName(row.strategy) },
          { label: "Trades", cell: row => row.trades },
          { label: "Won / lost", cell: row => `${row.wins} / ${row.losses}` },
          { label: "Won / lost %", cell: row => <WinLoss wins={row.wins} losses={row.losses} trades={row.trades} /> },
          { label: "Result", cell: row => signedMoney(row.pnl), tone: row => pnlTone(row.pnl) },
        ]} />
    </>}
  </>;
}

function TradesPage({ data, rows, sub, now, switches }: {
  data: Overview; rows: StrategyRow[]; sub: string; now: number; switches: DemoSwitches;
}) {
  const portfolio = data.experimental_signals.focused_trade_history?.profit_portfolio;
  const today = pakistanDay(new Date(now).toISOString());
  if (sub === "xm") return <XmPortfolio data={data} today={today} switches={switches} />;
  if (sub === "portfolio") return portfolio ? <OwnPortfolio data={data} portfolio={portfolio} today={today} now={now} />
    : <p className="signal-footnote">Portfolio trades are waiting for the signal monitor.</p>;
  return <ShadowPage data={data} rows={rows} now={now} />;
}

/** The newest record of each strategy, and its shadow trades with at most two open. */
function strategyRows(candidates: SignalCandidate[], calendar: FocusedCalendar) {
  return [...mainStrategies, ...separateStrategies.map(row => ({ ...row, live: false }))].map(({ id, name, live }) => {
    // Every closed candle writes one record, so the newest record is the current answer.
    const latest = candidates.filter(({ candidate }) => candidate.strategy_name === id)
      .sort((left, right) => Date.parse(right.candidate.detection_timestamp)
        - Date.parse(left.candidate.detection_timestamp))[0]?.candidate;
    const limited = calendar.strategies[id]?.limited;
    return {
      id, name, live, today: limited?.today, period: limited?.period,
      skipped: limited?.skipped_open ?? 0, open: limited?.open_trades ?? [],
      signal: latest?.qualification_status === "QUALIFIED" ? latest.direction : null,
      signalAt: latest?.detection_timestamp, setup: latest, last: limited?.last_trade,
    };
  });
}
type StrategyRow = ReturnType<typeof strategyRows>[number];

const signalsCurrent = (checkedAt: string | null | undefined, unavailable: boolean, now: number) =>
  !unavailable && now - Date.parse(checkedAt ?? "") <= MONITOR_LATE_MS;

function openShadowTrades(data: Overview, rows: StrategyRow[], now: number) {
  return rows.flatMap(row => row.open.map(trade => ({ strategy: row.id, recovered: trade.recovered, side: trade.side, entry: trade.entry ?? 0,
    stop: trade.stop, target: trade.target, opened_at: trade.opened_at, pnl: openTradePnl(trade, data.live, now) })))
    .sort((left, right) => Date.parse(right.opened_at) - Date.parse(left.opened_at));
}

/** A strategy's newest signal: the setup of the last candle, or the trade it last opened. */
function latestSignal(row: StrategyRow) {
  const trade = row.last;
  const { setup } = row;
  if (setup && row.signal && (!trade || Date.parse(setup.detection_timestamp) > Date.parse(trade.opened_at))) {
    return { side: row.signal as string, at: setup.detection_timestamp, entry: setup.entry, stop: setup.stop_loss,
      target: setup.take_profit, trade: null };
  }
  return trade ? { side: trade.side as string, at: trade.opened_at, entry: trade.entry, stop: trade.stop,
    target: trade.target, trade } : null;
}

/** The newest signal of every strategy, what became of it, and which kind of trades the strategy makes. */
function SignalBoard({ data, rows, current, now }: {
  data: Overview; rows: StrategyRow[]; current: boolean; now: number;
}) {
  const [picked, setPicked] = useState<"all" | TradeType>("all");
  const market = priceState(data.live, now);
  const live = current && market.tone === "good";
  const order = data.demo_execution.strategies ?? [];
  const board = rows.map(row => {
    const types = strategyTypes(data, row.id);
    const rank = types[0] === "xm" ? order.indexOf(row.id) : types[0] === "portfolio" ? 100 : 200;
    return { id: row.id, name: row.name, types, rank, signal: latestSignal(row), isNew: live && row.live && row.signal != null };
  }).sort((left, right) => left.rank - right.rank
    || Date.parse(right.signal?.at ?? "1970") - Date.parse(left.signal?.at ?? "1970"));
  const shown = board.filter(row => picked === "all" || row.types.includes(picked));
  const count = (side: string) => board.filter(row => row.isNew && row.signal?.side === side).length;
  const fresh = ["BUY", "SELL"].filter(count).map(side =>
    `${count(side)} ${count(side) === 1 ? "strategy says" : "strategies say"} ${side}`).join(", ");
  type BoardRow = typeof board[number];
  const status = ({ signal, isNew }: BoardRow) => {
    if (!signal) return muted("No signal yet");
    const { trade } = signal;
    if (trade && !trade.closed_at) {
      const pnl = openTradePnl(trade, data.live, now);
      return <><span className="perf-verdict good">In trade</span>{pnl != null && <> <b className={pnlTone(pnl)}>{signedMoney(pnl)}</b></>}</>;
    }
    if (isNew) return <span className="perf-verdict warn">New signal</span>;
    if (!trade) return muted("No trade taken");
    if (trade.pnl == null) return muted("No result");
    return <>{closedBy(trade.status)}{" "}<b className={pnlTone(trade.pnl)}>{signedMoney(trade.pnl)}</b></>;
  };
  return <section className="signal-board">
    <header className="card-head"><div><h2>Signal of every strategy</h2>
      <p>{market.tone === "quiet" ? "The market is closed. These are the last signals before it closed."
        : !current ? "The signal monitor has not checked lately, so these may be old."
        : fresh ? `New signals now: ${fresh}.` : "No new signal right now. These are the latest ones."}</p></div>
      <div className="segmented" role="group" aria-label="Which strategies to show">{(["all", ...tradeTypeIds] as const).map(type =>
        <button type="button" key={type} aria-pressed={picked === type} onClick={() => setPicked(type)}>
          {type === "all" ? "All" : tradeTypes[type].name} <small>{type === "all" ? board.length
            : board.filter(row => row.types.includes(type)).length}</small></button>)}</div>
    </header>
    <SignalTable key={picked} label="Signal of every strategy" rows={shown} rowKey={row => row.id} empty="No strategies."
      columns={[
        { label: "Strategy", cell: row => <span className="strategy-cell">
          <a className="signal-link" href={`#strategies/${row.id}`}>{row.name}</a><TypeTags types={row.types} /></span> },
        { label: "Signal", cell: row => row.signal ? <SideTag side={row.signal.side} /> : muted("—") },
        { label: "Time (PKT)", cell: row => row.signal ? shortPakistanTime(row.signal.at) : muted("—") },
        { label: "Entry", cell: row => row.signal ? price(row.signal.entry) : muted("—") },
        { label: "Stop loss", cell: row => row.signal ? price(row.signal.stop) : muted("—") },
        { label: "Take profit", cell: row => row.signal ? price(row.signal.target) : muted("—") },
        { label: "What happened", cell: status },
      ]} />
    <p className="signal-footnote"><b>Shadow</b> strategies only practise. <b>Portfolio</b> strategies also feed the portfolio.{" "}
      <b>XM demo</b> strategies also place orders on your demo account. What happened shows the shadow trade’s result.</p>
  </section>;
}

const strategyGroups = [
  ["xm", "Sent to your XM demo account, highest priority first. Also in the portfolio."],
  ["portfolio", "In the portfolio only. Never sent to XM."],
  ["shadow", "Recorded for study. Not in the portfolio, and never sent to XM."],
] as const;

/** Where one strategy's trades go, as a sentence. */
function roleNote(data: Overview, strategy: string) {
  const [type] = strategyTypes(data, strategy);
  const place = (data.demo_execution.strategies ?? []).indexOf(strategy) + 1;
  return type !== "xm" ? strategyGroups.find(([name]) => name === type)?.[1]
    : `Sent to your XM demo account${place ? `, priority ${place}` : ""}. Also in the portfolio.`;
}

function StrategiesPage({ data, rows, switches }: { data: Overview; rows: StrategyRow[]; switches: DemoSwitches }) {
  const order = data.demo_execution.strategies ?? [];
  const portfolio = data.demo_execution.portfolio;
  return <>
    {portfolio && <div className="card switch-row"><div><strong>New XM demo trades</strong>
      <small>One trade at a time. Off leaves an open trade alone.</small></div>
      <PortfolioSwitchButton on={portfolio.on} {...switches} /></div>}
    {strategyGroups.map(([type, about]) => {
      const group = rows.filter(row => strategyTypes(data, row.id)[0] === type);
      if (type === "xm") group.sort((left, right) => order.indexOf(left.id) - order.indexOf(right.id));
      return group.length > 0 && <section className="page-section" key={type}>
        <header><h2 className="signal-table-title"><TypeTags types={[type]} />{group.length}{" "}
          {group.length === 1 ? "strategy" : "strategies"}</h2><p className="signal-footnote">{about}</p></header>
        <SignalTable label={`${tradeTypes[type].name} strategies`} rows={group} rowKey={row => row.id} empty="None."
          columns={[
            { label: "Strategy", cell: row => <a className="signal-link" href={`#strategies/${row.id}`}>{row.name}</a> },
            { label: "Open", cell: row => countCell(row.open.length) },
            { label: "Today", cell: row => row.today?.trades ? signedMoney(row.today.net_pnl) : muted("—"),
              tone: row => pnlTone(row.today?.net_pnl) },
            { label: "Won / lost today", cell: row => <WinLoss wins={row.today?.wins} losses={row.today?.losses}
              trades={row.today?.trades} /> },
            { label: "Overall, 15\u00a0days", cell: row => row.period?.trades ? signedMoney(row.period.net_pnl) : muted("—"),
              tone: row => pnlTone(row.period?.net_pnl) },
            { label: "Trades", cell: row => countCell(row.period?.trades) },
            { label: "Won / lost overall", cell: row => <WinLoss wins={row.period?.wins} losses={row.period?.losses}
              trades={row.period?.trades} /> },
            ...(!portfolio && type === "xm" ? [{ label: "New demo trades", cell: (row: StrategyRow) =>
              <DemoSwitch data={data} strategy={row.id} {...switches} /> }] : []),
          ]} />
      </section>;
    })}
    <p className="signal-footnote">All results here are shadow trades at 0.01 lot, with at most two open per strategy. They are not
      money made on your account. Won / lost shows the share of closed trades that made or lost money; a trade closed at
      exactly $0 counts as neither. Select a strategy to see its trades.</p>
  </>;
}

function SignalsPage({ data, candidates, rows, current, now }: {
  data: Overview; candidates: SignalCandidate[]; rows: StrategyRow[]; current: boolean; now: number;
}) {
  return <>
    <SignalBoard data={data} rows={rows} current={current} now={now} />
    <h2 className="signal-table-title">Setups from today</h2>
    <SetupList candidates={candidates} error={data.experimental_signals.runtime_error} />
  </>;
}

function PerformancePage({ calendar }: { calendar: FocusedCalendar }) {
  const rows = mainStrategies.map(({ id, name }) => {
    const period = calendar.strategies[id]?.limited?.period;
    return { id, name, period, verdict: strategyVerdict(period) };
  }).sort((left, right) => (right.period?.net_pnl ?? 0) - (left.period?.net_pnl ?? 0));
  const days = calendar.dates.flatMap(date => {
    const day = calendar.limited_days?.[date];
    return day ? [{ date, label: dayLabel(date), pnl: day.net_pnl, trades: day.trades }] : [];
  });
  const net = total(days.map(day => day.pnl));
  const trades = days.reduce((sum, day) => sum + day.trades, 0);
  const promising = rows.filter(row => row.verdict.tone === "good").length;
  return <>
    <div className="signal-now">
      <SignalCard label="Is any strategy proven?" value="Not yet"
        note={`${promising ? `${promising} of ${rows.length} look promising` : "None look promising so far"}. Two weeks is too short to be sure`} />
      <SignalCard label="Last 15 days, all main strategies" value={signedMoney(net)} tone={pnlTone(net)}
        note={`${trades} shadow trades, shared trades counted once`} />
      <SignalCard label="With extra trading costs" value={signedMoney(total([net, -trades * EXTRA_COST]))}
        tone={pnlTone(net - trades * EXTRA_COST)} note={`Estimate: $${EXTRA_COST.toFixed(2)} less per trade`} />
      <SignalCard label="Days in profit" value={`${days.filter(day => day.pnl > 0).length} of ${days.length}`}
        note={days.length ? `Best ${signedMoney(Math.max(...days.map(day => day.pnl)))}, worst ${
          signedMoney(Math.min(...days.map(day => day.pnl)))}` : undefined} />
    </div>
    <section className="card"><header className="card-head"><h2>Profit or loss by day</h2></header>
      <DayBars days={[...days].reverse()} label="Shadow profit or loss by day" /></section>
    <h2 className="signal-table-title">Strategies, best first</h2>
    <SignalTable label="Main strategy performance" rows={rows} rowKey={row => row.id} empty="No results yet."
      columns={[
        { label: "Strategy", cell: row => <a className="signal-link" href={`#strategies/${row.id}`}>{row.name}</a> },
        { label: "So far", cell: row => <span className={`perf-verdict ${row.verdict.tone}`}>{row.verdict.text}</span> },
        { label: "Trades", cell: row => countCell(row.period?.trades) },
        { label: "Won", cell: row => percent(row.period?.wins ?? 0, row.period?.trades ?? 0) },
        { label: "P/L", cell: row => signedMoney(row.period?.net_pnl), tone: row => pnlTone(row.period?.net_pnl) },
        { label: "Profit factor", cell: row => row.period?.profit_factor == null
          ? muted(row.period?.wins ? "No losses" : "—") : number(row.period.profit_factor) },
        { label: "Biggest drop", cell: row => lossAmount(row.period?.trades ? row.period.max_drop : null) },
        { label: "Without best day", cell: row => signedMoney(row.period?.trades
          ? total([row.period.net_pnl, -(row.period.best_day ?? 0)]) : null),
          tone: row => row.period?.trades ? pnlTone((row.period.net_pnl ?? 0) - (row.period.best_day ?? 0)) : undefined },
      ]} />
    <details className="card"><summary>What these words mean</summary><dl className="perf-terms">
      <div><dt>Profit factor</dt><dd>Money won for each $1 lost. Above 1 is a profit. Below about 1.2, real costs can
        easily wipe it out.</dd></div>
      <div><dt>Biggest drop</dt><dd>The largest fall from a high point before a new high.</dd></div>
      <div><dt>Without best day</dt><dd>If this is negative or close to zero, one lucky day made most of the profit.</dd></div>
      <div><dt>Promising, not proven</dt><dd>At least {MIN_TRADES} trades, and still in profit after taking off both
        the extra costs and its best day.</dd></div>
    </dl></details>
    <h2 className="signal-table-title">Day by day</h2>
    <SignalTable label="Daily shadow results" rows={days} rowKey={day => day.date} empty="No closed trades yet."
      columns={[
        { label: "Date (PKT)", cell: day => `${formatFocusDate(day.date)}${day.date === calendar.dates[0] ? ", today" : ""}` },
        { label: "Trades", cell: day => day.trades },
        { label: "P/L", cell: day => signedMoney(day.pnl), tone: day => pnlTone(day.pnl) },
      ]} />
    <p className="signal-footnote">A trade counts on the day it closed. Extra slippage and overnight charges are not included.</p>
  </>;
}

const researchViews = [
  { id: "checks", name: "Signal checks" },
  { id: "be075", name: "Breakeven at 0.75R" },
];

function BreakevenComparison({ comparison }: { comparison: FocusedCalendar["breakeven_comparison"] }) {
  if (!comparison?.started_at) return <p className="signal-footnote">Waiting for the signal monitor.</p>;
  return <>
    <p className="signal-plain-note">The same entries and targets, but at +{comparison.trigger_r}R the stop moves to entry plus about
      ${comparison.lock_usd.toFixed(2)}. Compared since {shortPakistanTime(comparison.started_at)} PKT.</p>
    <SignalTable label="Original versus 0.75R breakeven" rows={comparison.rows}
      rowKey={row => row.strategy} empty="Waiting for new matched shadow trades."
      columns={[
        { label: "Strategy", cell: row => signalStrategyName(row.strategy) },
        { label: "Original today", cell: row => signedMoney(row.original.today.net_pnl),
          tone: row => pnlTone(row.original.today.net_pnl) },
        { label: "Breakeven today", cell: row => signedMoney(row.be075.today.net_pnl),
          tone: row => pnlTone(row.be075.today.net_pnl) },
        { label: "Original, all", cell: row => <>{signedMoney(row.original.period.net_pnl)} <small>{row.original.period.trades} trades</small></>,
          tone: row => pnlTone(row.original.period.net_pnl) },
        { label: "Breakeven, all", cell: row => <>{signedMoney(row.be075.period.net_pnl)} <small>{row.be075.period.trades} trades</small></>,
          tone: row => pnlTone(row.be075.period.net_pnl) },
      ]} />
  </>;
}

function ResearchPage({ data, developing, now }: {
  data: Overview; developing: ExperimentalCandidate[]; now: number;
}) {
  const [view, setView] = useState("ema_m5");
  const signals = data.experimental_signals;
  return <>
    <SignalPicker label="Look at" value={view} onChange={setView} groups={[
      { name: "Strategy tests", options: researchStrategies }, { name: "Other", options: researchViews },
    ]} />
    {view === "checks" && <SignalChecks candidates={developing} today={signals.today} unique={signals.unique_opportunities} />}
    {view === "be075" && <BreakevenComparison comparison={signals.focused_trade_history?.breakeven_comparison} />}
    {view === "ema_cross" && <EmaCrossoverJournal diagnostics={data.ema_diagnostics} />}
    {view === "ema_m5" && <EmaWickShadowJournal journal={data.ema_wick_shadow} timeframe="M5" />}
    {view === "ema_m3" && <EmaWickShadowJournal journal={data.ema_wick_shadow} timeframe="M3" />}
    {view === "four_m5" && <FourCandleShadow journal={data.four_candle_shadow} timeframe="M5" />}
    {view === "four_m3" && <FourCandleShadow journal={data.four_candle_shadow} timeframe="M3" />}
    {view === "three" && <ThreeCandleShadow journal={data.three_candle_shadow} />}
    {view === "dual_rsi" && <DualRsiJournal journal={data.dual_rsi} now={now} />}
    {view === "exits" && <ForwardExitJournal journal={data.forward_exits} />}
  </>;
}

const ago = (checkedAt: string | null | undefined, now: number) => {
  const seconds = Math.max(0, Math.floor((now - Date.parse(checkedAt ?? "")) / 1000));
  return !Number.isFinite(seconds) ? "No check recorded yet"
    : seconds < 60 ? `Last check ${seconds} seconds ago`
    : seconds < 3600 ? `Last check ${Math.floor(seconds / 60)} min ago` : `Last check ${shortPakistanTime(checkedAt)} PKT`;
};

function StatusPage({ data, signalCheckedAt, now }: {
  data: Overview; signalCheckedAt?: string | null; now: number;
}) {
  const demo = data.demo_execution;
  const cycle = demo.last_cycle;
  const market = priceState(data.live, now);
  const recent = (checkedAt?: string | null) => now - Date.parse(checkedAt ?? "") <= MONITOR_LATE_MS;
  const rows: { name: string; ok: boolean; text: string; note: string }[] = [
    { name: "Signal monitor", ok: recent(signalCheckedAt), text: recent(signalCheckedAt) ? "Working" : "No recent check",
      note: ago(signalCheckedAt, now) },
    { name: "XM demo monitor", ok: recent(cycle?.checked_at), text: recent(cycle?.checked_at) ? "Working" : "No recent check",
      note: ago(cycle?.checked_at, now) },
    { name: "MT5", ok: data.live.connected, text: data.live.connected ? "Connected" : "Not connected",
      note: data.live.account?.server ?? "MT5 is not answering" },
    { name: "Gold price", ok: market.tone !== "bad", text: market.text,
      note: market.tone === "quiet" ? "Gold does not trade at the weekend, or for one hour each night" : `Bid ${price(data.live.tick?.bid)}` },
    { name: "Demo account", ok: data.live.demo_verified, text: data.live.demo_verified ? "Verified" : "Not verified",
      note: data.live.demo_verified ? "On the approved demo list" : data.live.guard_reasons[0] ?? "Orders are blocked" },
    { name: "Stop loss at XM", ok: demo.protected_stops_required, text: demo.protected_stops_required ? "Required" : "Not required",
      note: "Every XM order must carry a stop loss and take profit" },
  ];
  return <>
    <ul className="card status-list">{rows.map(row => <li key={row.name}>
      <StatusDot ok={row.ok} /><span>{row.name}<small>{row.note}</small></span>
      <strong className={row.ok ? "" : "negative"}>{row.text}</strong></li>)}</ul>
    <section className="card"><header className="card-head"><h2>Last XM order check</h2>
      <span className="perf-verdict quiet">{sentenceCase(cycle?.status ?? "None yet")}</span></header>
      <p className="signal-plain-note">{cycle?.reason ? sentenceCase(cycle.reason) : "No check recorded yet"}.</p>
      <p className="signal-footnote">{pakistanDateTime(cycle?.checked_at)} PKT</p></section>
    <p className="signal-footnote">This dashboard cannot place, change or close a trade. It can only allow or stop new XM demo
      trades.</p>
  </>;
}

const pageNotes: Record<string, string> = {
  home: "Your shadow, portfolio and XM demo trades, and every strategy’s signal.",
  ...Object.fromEntries(tradeTypeIds.map(type => [type, tradeTypes[type].about])),
  strategies: "How each strategy is doing, and where its trades go.",
  signals: "The newest signal of every strategy, and what became of it.",
  chart: "Closed gold candles from XM.",
  performance: "Shadow trades from the last 15 days, at 0.01 lot. This is not money made on your account.",
  trial: "Do trades opened from 12 to 2 pm and 9 to 10 pm do better than the rest of the day?",
  research: "Side tests. They only record shadow trades.",
  status: "Whether everything is connected and running.",
};

export default function Dashboard() {
  const { page, sub, title } = useRoute();
  const [data, setData] = useState<Overview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [now, setNow] = useState(() => Date.now());
  const [alertsEnabled, setAlertsEnabled] = useState(false);
  const [demoSwitchBusy, setDemoSwitchBusy] = useState(false);
  const [toast, setToast] = useState<null | { title: string; body: string; tone: "good" | "hold" }>(null);
  const previousSetupKey = useRef<string | null | undefined>(undefined);
  const seenExperimentalAlerts = useRef<Set<string> | undefined>(undefined);
  const alertAudio = useRef<AudioContext | null>(null);

  const playSetupSound = useCallback(async (test = false) => {
    try {
      const audioWindow = window as typeof window & {
        webkitAudioContext?: typeof AudioContext;
      };
      const AudioContextClass = window.AudioContext ?? audioWindow.webkitAudioContext;
      if (!AudioContextClass) return false;
      const context = alertAudio.current ?? new AudioContextClass();
      alertAudio.current = context;
      if (context.state === "suspended") await context.resume();
      const start = context.currentTime;
      const frequencies = test ? [660, 880] : [740, 988, 1318];
      frequencies.forEach((frequency, index) => {
        const oscillator = context.createOscillator();
        const gain = context.createGain();
        const toneStart = start + index * 0.16;
        oscillator.type = "sine";
        oscillator.frequency.setValueAtTime(frequency, toneStart);
        gain.gain.setValueAtTime(0.0001, toneStart);
        gain.gain.exponentialRampToValueAtTime(0.18, toneStart + 0.025);
        gain.gain.exponentialRampToValueAtTime(0.0001, toneStart + 0.14);
        oscillator.connect(gain);
        gain.connect(context.destination);
        oscillator.start(toneStart);
        oscillator.stop(toneStart + 0.15);
      });
      return true;
    } catch {
      return false;
    }
  }, []);

  const missed = useRef(0);
  const loaded = useRef(false);
  const load = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/overview`, { cache: "no-store" });
      if (!response.ok) throw new Error(`API returned ${response.status}`);
      setData((await response.json()) as Overview);
      setError(null);
      missed.current = 0;
      loaded.current = true;
    } catch (reason) {
      // The last numbers stay on screen. One or two missed refreshes are not worth a warning.
      missed.current += 1;
      if (!loaded.current || missed.current >= 3) {
        setError(reason instanceof Error ? reason.message : "Dashboard API is unavailable");
      }
    } finally {
      setLoading(false);
    }
  }, []);

  const switchDemoStrategies = useCallback(async (strategies: string[], enabled: boolean) => {
    setDemoSwitchBusy(true);
    try {
      const response = await fetch(`${API}/api/demo-strategies/switch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ strategies, enabled, confirm_demo_only: true }),
      });
      const payload = await response.json() as { detail?: unknown };
      if (!response.ok) {
        throw new Error(typeof payload.detail === "string" ? payload.detail : `API returned ${response.status}`);
      }
      setToast({
        title: `${strategies[0] === "shadow_portfolio" ? "New XM demo trades"
          : strategies.length === 1 ? signalStrategyName(strategies[0]) : "All demo strategies"}: ${enabled ? "on" : "off"}`,
        body: enabled ? "New demo trades are allowed again. Every risk limit still applies."
          : "No new demo trades. Open trades keep their stop loss and take profit.",
        tone: enabled ? "good" : "hold",
      });
      await load();
    } catch (reason) {
      setToast({
        title: "The switch was not changed",
        body: reason instanceof Error ? reason.message : "The bot did not answer. Try again.",
        tone: "hold",
      });
    } finally {
      setDemoSwitchBusy(false);
    }
  }, [load]);
  const demoSwitches = { busy: demoSwitchBusy, onSwitch: switchDemoStrategies };

  useEffect(() => {
    load();
    const ticker = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(ticker);
  }, [load]);

  useEffect(() => {
    const interval = window.setInterval(load, 5_000);
    return () => window.clearInterval(interval);
  }, [load]);

  useEffect(() => {
    const saved = window.localStorage.getItem("goldbot:approved-alerts") === "on";
    setAlertsEnabled(saved);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const timeout = window.setTimeout(() => setToast(null), 8_000);
    return () => window.clearTimeout(timeout);
  }, [toast]);

  const toggleAlerts = useCallback(async () => {
    if (alertsEnabled) {
      window.localStorage.setItem("goldbot:approved-alerts", "off");
      setAlertsEnabled(false);
      setToast({ title: "Setup alerts paused", body: "The dashboard will continue monitoring silently.", tone: "hold" });
      return;
    }
    let notificationReady = false;
    if ("Notification" in window) {
      const permission = window.Notification.permission === "granted"
        ? "granted"
        : await window.Notification.requestPermission();
      notificationReady = permission === "granted";
    }
    window.localStorage.setItem("goldbot:approved-alerts", "on");
    setAlertsEnabled(true);
    const soundReady = await playSetupSound(true);
    setToast({
      title: soundReady ? "Setup sound enabled" : "Setup alert enabled",
      body: soundReady && notificationReady
        ? "Sound test played. New qualified Phase 1 plans will trigger sound and notification."
        : soundReady
          ? "Sound test played. Chrome notifications are blocked, but dashboard sound will still work."
          : notificationReady
            ? "Desktop notifications are enabled, but browser audio is unavailable."
            : "Keep this dashboard open to see its on-screen alert.",
      tone: soundReady ? "good" : "hold",
    });
  }, [alertsEnabled, playSetupSound]);

  const analysis = data?.live.analysis;
  const approvedPlan = analysis?.plan && (analysis.decision === "BUY" || analysis.decision === "SELL") && data?.live.demo_verified
    ? analysis.plan
    : null;
  const setupKey = approvedPlan
    ? `${analysis?.timestamp}|${analysis?.decision}|${approvedPlan.entry_low}|${approvedPlan.entry_high}`
    : null;
  const experimentalCandidates = [...(data?.experimental_signals.current ?? [])]
    .map((candidate) => ({
      candidate,
      setupAt: Date.parse(candidate.first_qualified_timestamp ?? candidate.detection_timestamp),
      state: experimentalEntryState(
        candidate, now, data?.experimental_signals.max_signal_age_seconds,
        error ? undefined : data?.live,
      ),
    })).sort((left, right) => right.setupAt - left.setupAt);
  const developingExperimentalCandidates = experimentalCandidates
    .filter(({ state }) => state === null)
    .map(({ candidate }) => candidate);
  useEffect(() => {
    if (!analysis) return;
    if (previousSetupKey.current === undefined) {
      previousSetupKey.current = setupKey;
      return;
    }
    if (setupKey === previousSetupKey.current) return;

    if (approvedPlan) {
      const title = `Approved ${approvedPlan.direction} demo setup`;
      const goal = data?.live.profit_goal;
      const body = `Entry ${number(approvedPlan.entry_low)}–${number(approvedPlan.entry_high)} · TP ${number(approvedPlan.take_profit)} · ${number(goal?.volume_lots, 2)} lot ≈ $${number(goal?.plan_target_profit_usd)}`;
      setToast({ title, body, tone: "good" });
      if (alertsEnabled) {
        void playSetupSound();
        if ("Notification" in window && window.Notification.permission === "granted") {
          new window.Notification(title, { body, tag: `goldbot-${setupKey}`, requireInteraction: true });
        }
      }
    } else if (previousSetupKey.current) {
      const title = "Setup withdrawn — NO TRADE";
      const body = analysis.blockers?.at(0) ?? "One or more strategy gates are no longer valid.";
      setToast({ title, body, tone: "hold" });
      if (alertsEnabled && "Notification" in window && window.Notification.permission === "granted") {
        new window.Notification(title, { body, tag: "goldbot-no-trade" });
      }
    }
    previousSetupKey.current = setupKey;
  }, [alertsEnabled, analysis, approvedPlan, data?.live.profit_goal, playSetupSound, setupKey]);

  useEffect(() => {
    if (!data || error) return;
    const seen = seenExperimentalAlerts.current ?? new Set<string>();
    const initialSnapshot = seenExperimentalAlerts.current === undefined;
    seenExperimentalAlerts.current = seen;
    let entryNotified = false;
    for (const candidate of data.experimental_signals.current) {
      const state = experimentalEntryState(
        candidate, Date.now(), data.experimental_signals.max_signal_age_seconds, data.live,
      );
      const executable = state?.status === "EXECUTABLE NOW";
      if (!executable && (!state?.shadowAlert ||
          !focusedSignalStrategies.some(([id]) => id === candidate.strategy_name))) continue;
      const tag = `goldbot-${executable ? "entry" : "shadow"}-${candidate.event_id}`;
      if (seen.has(tag)) continue;
      seen.add(tag);
      if (initialSnapshot || !alertsEnabled) continue;

      const title = executable
        ? `Executable now · ${candidate.direction} XM demo`
        : `Shadow research · ${candidate.direction} ${candidate.source_timeframe}`;
      const body = executable
        ? `${strategyLabel(candidate.strategy_name)} · Entry ${number(candidate.entry)}`
        : `${strategyLabel(candidate.strategy_name)} · Observation only`;
      if (executable && !entryNotified) {
        void playSetupSound();
        setToast({ title, body, tone: "good" });
        entryNotified = true;
      } else if (!entryNotified) {
        setToast({ title, body, tone: "hold" });
      }
      if ("Notification" in window && window.Notification.permission === "granted") {
        new window.Notification(title, { body, tag, silent: !executable, requireInteraction: executable });
      }
    }
  }, [alertsEnabled, data, error, playSetupSound]);

  const calendar = data?.experimental_signals.focused_trade_history;
  const signalCheckedAt = data?.hedging_v1_shadow?.shadow.monitor?.checked_at;
  const current = signalsCurrent(signalCheckedAt, Boolean(error), now);
  const rows = calendar ? strategyRows(experimentalCandidates, calendar) : [];
  const strategy = page === "strategies" ? rows.find(row => row.id === sub) : undefined;
  const emaJournal = data?.ema_wick_shadow;
  const market = data && priceState(data.live, now);
  const waiting = <p className="signal-footnote">Waiting for the signal monitor.</p>;

  useEffect(() => { window.scrollTo(0, 0); }, [page, sub]);

  return (
    <div className="shell">
      <Sidebar page={page} sub={sub} connected={error ? false : data ? data.live.connected : null}
        status={error ? "The bot is not answering" : "Demo account only"}
        openTrades={data ? { shadow: openShadowTrades(data, rows, now).length, xm: openXmTrade(data) ? 1 : 0,
          portfolio: openPortfolioTrade(data, now) ? 1 : 0 } : {}} />
      <main>
        <header className="page-head">
          <div>
            {strategy && <a className="text-link" href="#strategies">All strategies</a>}
            <h1>{strategy?.name ?? title}</h1>
            <p>{strategy && data ? roleNote(data, strategy.id) : pageNotes[page === "trades" ? sub : page]}</p>
          </div>
          <div className="page-tools">
            {market && <span className={`price-pill ${market.tone}`}><strong>{price(data.live.tick?.bid)}</strong>{market.text}</span>}
            <button type="button" className={`icon-button ${alertsEnabled ? "on" : ""}`} onClick={toggleAlerts} aria-pressed={alertsEnabled}
              aria-label="Sound alerts for new setups" title={alertsEnabled ? "Sound alerts are on" : "Sound alerts are off"}>
              {alertsEnabled ? <Bell size={18} /> : <BellOff size={18} />}</button>
            <button type="button" className="icon-button" onClick={load} aria-label="Refresh now" title="Refresh now">
              <RefreshCw size={18} className={loading ? "spin" : ""} /></button>
          </div>
        </header>

        {toast && (
          <div className={`signal-toast ${toast.tone}`} role="status" aria-live="polite">
            <span>{toast.tone === "good" ? <Bell size={18} /> : <AlertTriangle size={18} />}</span>
            <div><strong>{toast.title}</strong><small>{toast.body}</small></div>
            <button type="button" onClick={() => setToast(null)} aria-label="Close message"><X size={16} /></button>
          </div>
        )}
        {error && <p className="error-banner" role="alert"><AlertTriangle size={18} /> The dashboard cannot reach the bot.
          Trying again every 5 seconds.{data && " What you see below may be old."}</p>}

        <div className="page-body">
          {!data ? !error && <div className="signal-now" role="status" aria-label="Loading">{[1, 2, 3, 4].map(item =>
              <div className="signal-now-card skeleton" key={item} />)}</div>
            : page === "home" ? <HomePage data={data} rows={rows} now={now} current={current}
                signals={data.experimental_signals.current} />
            : page === "trades" ? <TradesPage data={data} rows={rows} sub={sub} now={now} switches={demoSwitches} />
            : page === "chart" ? <LiveChart api={API} signals={data.experimental_signals.current} tall />
            : page === "research" ? <ResearchPage data={data} developing={developingExperimentalCandidates} now={now} />
            : page === "status" ? <StatusPage data={data} signalCheckedAt={signalCheckedAt} now={now} />
            : !calendar ? waiting
            : page === "trial" ? <SignalTrial calendar={calendar} />
            : page === "performance" ? <PerformancePage calendar={calendar} />
            : page === "signals" ? <SignalsPage data={data} candidates={experimentalCandidates} rows={rows}
                current={current} now={now} />
            : strategy ? <SignalStrategy data={data} candidates={experimentalCandidates} calendar={calendar} now={now}
                strategy={strategy.id} onPick={id => { window.location.hash = `strategies/${id}`; }}
                breakout={emaJournal && "tracks" in emaJournal
                  ? emaJournal.tracks.find(track => track.timeframe === "M5")?.state.breakout : undefined} />
            : <StrategiesPage data={data} rows={rows} switches={demoSwitches} />}
        </div>
      </main>
    </div>
  );
}
