"use client";

import LiveChart from "./LiveChart";

import {
  Activity,
  AlertTriangle,
  Ban,
  Bell,
  BellOff,
  BrainCircuit,
  CheckCircle2,
  Clock3,
  Gauge,
  Pause,
  Play,
  Radio,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  TrendingDown,
  TrendingUp,
  Volume2,
  XCircle,
  Zap,
} from "lucide-react";
import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";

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
      max_open: number; open_trades: FocusedTrade[]; skipped_open: number;
      today: { trades: number; net_pnl: number | null };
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

type DashboardView =
  | "overview"
  | "portfolio"
  | "chart"
  | "signals"
  | "scalper"
  | "performance"
  | "research"
  | "journal"
  | "safety"
  | "help"
  | "hedging";

const VIEW_GUIDE: Record<DashboardView, { title: string; description: string }> = {
  overview: { title: "Overview", description: "Start here: connection, demo safety, live market status and the current conservative assessment." },
  portfolio: { title: "Portfolio Trades", description: "Your XM demo trades and your practice trades, each in its own tab." },
  chart: { title: "Gold Chart", description: "Closed XM broker candles only. Change timeframe to inspect price; the chart itself never places an order." },
  signals: { title: "Signals & Setups", description: "What the bot sees now, which shadow trades are open, and how today is going." },
  scalper: { title: "Micro Scalper", description: "Whether the fast scalper is on, how its demo trades went, and every strategy in the bot." },
  performance: { title: "Performance", description: "Which strategies are working, what your demo account has done, and how earlier tests went." },
  research: { title: "Research Lab", description: "What has been tested, what it taught us, and how the market looks now. Nothing here places orders." },
  journal: { title: "Journal", description: "Timestamped candidate history and system events for reviewing what happened and why." },
  safety: { title: "Risk & Safety", description: "Demo verification, data freshness, broker protection and system-health diagnostics." },
  help: { title: "Help & Glossary", description: "Plain-language explanations of the dashboard, trading terms and the bot's decision process." },
  hedging: { title: "Hedging V1", description: "GOLD_HEDGING_V1 isolated shadow research. Identifies counter-trend hedges against existing drawdown positions. Never executes." },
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
    minimumFractionDigits: Number.isInteger(value) ? 0 : Math.min(2, digits),
    maximumFractionDigits: digits,
  });
  return `${value > 0 ? "+" : "-"}$${amount}`;
};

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
  m5_ema_retest_5: "M5 EMA 9/21 Retest · old rule",
  m5_weighted_momentum_research: "M5 Weighted Momentum",
  m15_weighted_momentum_research: "M15 Weighted Momentum",
  m30_momentum_optional_h1: "M30 Momentum (Optional H1)",
  m15_m30_momentum_confluence_optional_h1: "M15/M30 Momentum Confluence (Optional H1)",
}[value] ?? value.replaceAll("_", " "));


const time = (value?: string) =>
  value
    ? new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" }).format(
        new Date(value),
      )
    : "—";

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

function elapsedSeconds(value: number | null, showHours = true) {
  if (value === null || !Number.isFinite(value)) return "—";
  const seconds = Math.max(0, Math.floor(value));
  if (!showHours) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  const parts = [hours ? `${hours}h` : "", hours || minutes ? `${minutes}m` : "", `${seconds % 60}s`];
  return parts.filter(Boolean).join(" ");
}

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
  { id: "m5_vwap_retest_break", name: "M5 VWAP + EMA 9 Retest", live: false },
  { id: "m5_vwap_ema_cross_balanced", name: "M5 VWAP + EMA Cross · balanced shadow", live: false },
  { id: "m5_vwap_ema_cross_positive_hours_shadow", name: "M5 VWAP + EMA Cross · hour research", live: false },
  { id: EMA915_TREND_STRATEGY, name: "M5 EMA 9/15 Trend · 1:1 · BE at +$5", live: false },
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
  return <>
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
  </>;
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

function MonitorStatus({ name, checkedAt, now }: {
  name: string; checkedAt?: string | null; now: number;
}) {
  const age = now - Date.parse(checkedAt ?? "");
  const working = age <= MONITOR_LATE_MS;
  return <div className={`signal-monitor ${working ? "working" : "late"}`}>
    <StatusDot ok={working} />
    <div><strong>{name}: {working ? "working" : "no recent check"}</strong>
      <small>{!checkedAt ? "No check recorded yet"
        : working ? `Last check ${elapsedSeconds(age / 1000)} ago`
        : `Last check ${shortPakistanTime(checkedAt)} PKT. It may be stopped, or the market may be closed.`}</small>
    </div>
  </div>;
}

type DemoSwitches = { busy: boolean; onSwitch: (strategies: string[], enabled: boolean) => void };

function PortfolioSwitchButton({ on, busy, onSwitch }: DemoSwitches & { on: boolean | null }) {
  if (on == null) return muted("Unknown");
  return <button type="button" role="switch" aria-checked={on} aria-label="New XM demo trades from the portfolio"
    className={`demo-switch ${on ? "on" : ""}`} disabled={busy} onClick={() => onSwitch(["shadow_portfolio"], !on)}>
    <i aria-hidden="true" />{on ? "On" : "Off"}</button>;
}

/** On lets a strategy open new demo trades. Off leaves its open trades and its shadow trades alone. */
function PortfolioSwitch({ data, ...switches }: DemoSwitches & { data: Overview }) {
  const mode = data.demo_execution.portfolio;
  if (!mode) return null;
  return <div className="demo-switch-all">
    <span className="signal-plain-note"><strong>Demo follows the portfolio:</strong> one trade at a time, from{" "}
      {data.demo_execution.strategies ? `these, highest priority first: ${data.demo_execution.strategies.map(signalStrategyName).join(", ")}`
        : "any strategy"}. New demo trades</span>
    <PortfolioSwitchButton on={mode.on} {...switches} />
  </div>;
}

/** In portfolio mode: whether XM demo may copy this strategy. The list follows the bot's settings. */
function demoRoute(data: Overview, strategy: string) {
  const allowed = data.demo_execution.strategies;
  return !allowed || allowed.includes(strategy) ? "XM DEMO VIA PORTFOLIO" : "SHADOW ONLY";
}

function DemoRoute({ data, strategy }: { data: Overview; strategy: string }) {
  const route = demoRoute(data, strategy);
  return <span className={`perf-verdict ${route === "SHADOW ONLY" ? "quiet" : "good"}`}>{route}</span>;
}

function DemoSwitch({ data, strategy, busy, onSwitch }: DemoSwitches & { data: Overview; strategy: string }) {
  if (data.demo_execution.portfolio) return <DemoRoute data={data} strategy={strategy} />;
  if (!data.demo_execution.strategies?.includes(strategy)) return muted("Practice only");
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

function SignalsNow({ data, candidates, calendar, signalCheckedAt, unavailable, now, onPick, switches }: {
  data: Overview; candidates: SignalCandidate[]; calendar: FocusedCalendar;
  signalCheckedAt?: string | null; unavailable: boolean; now: number; onPick: (id: string) => void;
  switches: DemoSwitches;
}) {
  const demoStrategies = data.demo_execution.strategies;
  const rows = mainStrategies.map(({ id, name, live }) => {
    // Every closed candle writes one record, so the newest record is the current answer.
    const latest = candidates.filter(({ candidate }) => candidate.strategy_name === id)
      .sort((left, right) => Date.parse(right.candidate.detection_timestamp)
        - Date.parse(left.candidate.detection_timestamp))[0]?.candidate;
    const limited = calendar.strategies[id]?.limited;
    return {
      id, name, live, today: limited?.today, period: limited?.period,
      skipped: limited?.skipped_open ?? 0, open: limited?.open_trades ?? [],
      signal: latest?.qualification_status === "QUALIFIED" ? latest.direction : null,
      signalAt: latest?.detection_timestamp,
    };
  });
  const current = !unavailable && now - Date.parse(signalCheckedAt ?? "") <= MONITOR_LATE_MS;
  const buys = rows.filter(row => row.signal === "BUY").length;
  const sells = rows.filter(row => row.signal === "SELL").length;
  const open = rows.flatMap(row => row.open.map(trade => ({
    ...trade, strategy: row.id, pnl: openTradePnl(trade, data.live, now),
  }))).sort((left, right) => Date.parse(right.opened_at) - Date.parse(left.opened_at));
  // Strategies often take the same trade. Count it once, as the daily total does.
  const unique = [...new Map(open.map(trade =>
    [`${trade.side}|${trade.opened_at}|${trade.entry}`, trade])).values()];
  const priced = unique.filter(trade => trade.pnl != null);
  const openPnl = priced.reduce((sum, trade) => sum + (trade.pnl ?? 0), 0);
  const maxOpen = Object.values(calendar.strategies).find(row => row.limited)?.limited?.max_open ?? 2;
  const skipped = rows.reduce((sum, row) => sum + row.skipped, 0);
  const today = calendar.limited_days?.[calendar.dates[0]];
  const headline = !current ? "Signals may be out of date"
    : buys && sells ? `Mixed: ${sells} say SELL, ${buys} say BUY`
    : sells ? `${sells} ${sells === 1 ? "strategy says" : "strategies say"} SELL`
    : buys ? `${buys} ${buys === 1 ? "strategy says" : "strategies say"} BUY`
    : "No signal right now";
  const headlineTone = !current ? "late" : buys && !sells ? "buy" : sells && !buys ? "sell" : "quiet";

  return <>
    <div className="signal-monitors">
      <MonitorStatus name="Signal monitor" checkedAt={signalCheckedAt} now={now} />
      <MonitorStatus name="Demo monitor" checkedAt={data.demo_execution.last_cycle?.checked_at} now={now} />
    </div>
    <div className="signal-now">
      <div className={`signal-now-card ${headlineTone}`}>
        <span>Latest signals</span><strong>{headline}</strong>
        <small>{current ? `From ${focusedSignalStrategies.length} strategies, at their last closed candle`
          : "Check the monitor status above before relying on this page"}</small>
      </div>
      <SignalCard label="Open shadow trades"
        value={<>{unique.length}{priced.length > 0 && <>{" · "}
          <b className={pnlTone(openPnl)}>{signedMoney(Number(openPnl.toFixed(2)))}</b></>}</>}
        note={<>{open.length > unique.length
          ? `${open.length} across strategies; shared trades counted once` : "Profit or loss if closed now"}
          {priced.length < unique.length && ` · ${unique.length - priced.length} without a live price`}</>} />
      <SignalCard label="Closed today" value={signedMoney(today?.net_pnl ?? 0)} tone={pnlTone(today?.net_pnl)}
        note={`${today?.trades ?? 0} trades, at most ${maxOpen} open per strategy`} />
    </div>
    <p className="signal-plain-note"><strong>Shadow means practice.</strong> These are simulated 0.01-lot trades, not
      orders on your account. Several strategies agreeing is not extra proof, because they often take the same trade.</p>

    <PortfolioSwitch data={data} {...switches} />
    <h3 className="signal-table-title">Strategies at a glance</h3>
    <SignalTable label="Strategies at a glance" rows={rows} rowKey={row => row.id} empty="No strategies."
      columns={[
        { label: "Strategy", cell: row =>
          <button type="button" className="signal-link" onClick={() => onPick(row.id)}>{row.name}</button> },
        { label: "Latest signal", cell: row => !row.live ? muted("Trades only")
          : !current ? muted("Out of date")
          : row.signal ? <span title={`Candle closed ${shortPakistanTime(row.signalAt)} PKT`}>
            <SideTag side={row.signal} /></span> : muted("No signal") },
        { label: "Open now", cell: row => countCell(row.open.length) },
        { label: "Closed today", cell: row => countCell(row.today?.trades) },
        { label: "Today’s P/L", cell: row => signedMoney(row.today?.net_pnl), tone: row => pnlTone(row.today?.net_pnl) },
        { label: "Last 15 days", cell: row => <><span className={pnlTone(row.period?.net_pnl)}>
          {signedMoney(row.period?.net_pnl)}</span> <small>{row.period?.trades ?? 0} trades</small></> },
        { label: "XM demo trades", cell: row => <DemoSwitch data={data} strategy={row.id} {...switches} /> },
      ]} />
    <p className="signal-footnote">Each strategy can hold {maxOpen} trades here, and takes a new one only after one closes.
      {skipped > 0 && ` ${skipped} extra open ${skipped === 1 ? "trade is" : "trades are"} left out right now.`}
      {" "}“Trades only” strategies do not publish a signal between trades.
      {data.demo_execution.portfolio
        ? " XM demo copies only the strategies marked XM DEMO VIA PORTFOLIO, one at a time. Off stops new demo trades only."
        : demoStrategies === undefined ? "" : demoStrategies === null
        ? " Demo orders are not limited to a fixed list, so any of these strategies may be able to send them."
        : demoStrategies.length === 0 ? " No strategy is currently allowed to send demo orders."
        : " “XM demo trades” switches new demo orders on or off. Off does not close open trades, and shadow trades continue."}
      {" "}Select a strategy to see its trades.</p>

    <h3 className="signal-table-title">Open trades</h3>
    <SignalTable label="Open shadow trades" rows={open} empty="No open shadow trades."
      rowKey={trade => `${trade.strategy}-${trade.id ?? trade.opened_at}`}
      columns={[
        { label: "Strategy", cell: trade => signalStrategyName(trade.strategy) },
        { label: "Side", cell: trade => <SideTag side={trade.side} /> },
        { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
        { label: "Entry", cell: trade => number(trade.entry) },
        { label: "Take profit", cell: trade => number(trade.target) },
        { label: "Stop loss", cell: trade => number(trade.stop) },
        { label: "P/L now", cell: trade => signedMoney(trade.pnl), tone: trade => pnlTone(trade.pnl) },
      ]} />
  </>;
}

type XmTrade = NonNullable<Overview["demo_execution"]["strategy_history"]>["recent"][number];

const closedByNames: Record<string, string> = {
  TP: "Take profit", "TAKE PROFIT": "Take profit", SL: "Stop loss", "STOP LOSS": "Stop loss", LOCK: "Profit lock",
  TRAILING_STOP: "Profit lock", BREAKEVEN_STOP: "Breakeven stop", HAND: "You, by hand", BOT: "Bot rule or time limit",
  TIMED: "Time limit", EXPIRED: "Time limit", DATA_GAP: "No result, prices missing",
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

function OpenTradeCard({ trade }: { trade?: {
  strategy: string; side: string; entry: number; stop?: number; target?: number; pnl: number | null;
} }) {
  if (!trade) return <SignalCard label="Open now" value="No open trade" note="Waiting for the next signal" />;
  return <SignalCard label="Open now" value={trade.pnl == null ? "Open" : signedMoney(trade.pnl)} tone={pnlTone(trade.pnl)}
    note={<>{signalStrategyName(trade.strategy)} · {trade.side} at {number(trade.entry)}
      {!!trade.stop && ` · SL ${number(trade.stop)}`}{!!trade.target && ` · TP ${number(trade.target)}`}</>} />;
}

/** Real orders on the XM demo account, opened by the one-at-a-time portfolio. */
function XmPortfolio({ data, today, switches }: { data: Overview; today: string; switches: DemoSwitches }) {
  const history = data.demo_execution.strategy_history;
  const mode = data.demo_execution.portfolio;
  const trades = (history?.recent ?? []).filter(trade => trade.portfolio);
  const open = trades.find(trade => trade.net_pnl == null);
  return <>
    <p className="signal-plain-note"><strong>Real orders on your XM demo account.</strong> One trade at a time, from{" "}
      {nameList(data.demo_execution.strategies)}.</p>
    {mode && <div className="demo-switch-all"><span className="signal-plain-note">New XM trades</span>
      <PortfolioSwitchButton on={mode.on} {...switches} /></div>}
    {!history ? <p className="signal-footnote">MT5 did not answer just now. Trying again.</p> : <>
      <div className="signal-now">
        <OpenTradeCard trade={open && { strategy: open.strategy, side: open.direction, entry: open.entry, stop: open.stop,
          target: open.target, pnl: open.floating_pnl ?? null }} />
        <ResultCard label="Closed today" results={trades.filter(trade => trade.closed_at
          && pakistanDay(trade.closed_at) === today).map(trade => trade.net_pnl)} />
        <ResultCard label="Last 7 days" results={trades.map(trade => trade.net_pnl)} />
      </div>
      <h3 className="signal-table-title">XM demo trades, newest first</h3>
      <SignalTable label="XM demo trades" rows={trades} pageSize={20} rowKey={trade => String(trade.position_id)}
        empty="No XM trades in the last 7 days."
        columns={[
          { label: "Strategy", cell: trade => signalStrategyName(trade.strategy) },
          { label: "Side", cell: trade => <SideTag side={trade.direction} /> },
          { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
          { label: "Closed (PKT)", cell: trade => trade.closed_at ? shortPakistanTime(trade.closed_at) : "Open" },
          { label: "Entry", cell: trade => number(trade.entry) },
          { label: "Exit", cell: trade => trade.exit == null ? "—" : number(trade.exit) },
          { label: "Closed by", cell: trade => trade.closed_at ? closedBy(trade.closed_by) : "—" },
          { label: "Result", cell: (trade: XmTrade) => signedMoney(trade.net_pnl ?? trade.floating_pnl),
            tone: trade => pnlTone(trade.net_pnl ?? trade.floating_pnl) },
        ]} />
      <p className="signal-footnote">XM started following the portfolio on 17 Dec. Profit lock means the stop loss had moved
        into profit before price hit it. Results include XM’s charges.</p>
    </>}
  </>;
}

/** Trades the bot only writes down: one at a time, from the demo's strategies and the practice-only ones. */
function PracticePortfolio({ data, portfolio, today, now }: {
  data: Overview; portfolio: NonNullable<FocusedCalendar["profit_portfolio"]>; today: string; now: number;
}) {
  const [picked, setPicked] = useState("all");
  const days = portfolio.days ?? {};
  const dates = [...new Set([today, ...Object.keys(days).sort().reverse()])];
  const open = portfolio.trades.filter(trade => !trade.closed_at);
  const closed = dates.filter(date => picked === "all" || date === picked).flatMap(date => days[date]?.trades ?? []);
  const lastThreeDates = dates.slice(0, 3);
  const lastThree = lastThreeDates.flatMap(date => days[date]?.trades ?? []);
  const strategyResults = [...lastThree.reduce((rows, trade) => {
    const strategy = trade.strategy ?? "unknown";
    const row = rows.get(strategy) ?? { strategy, trades: 0, wins: 0, losses: 0, pnl: 0 };
    row.trades += 1;
    row.wins += Number((trade.pnl ?? 0) > 0);
    row.losses += Number((trade.pnl ?? 0) < 0);
    row.pnl = Number((row.pnl + (trade.pnl ?? 0)).toFixed(2));
    rows.set(strategy, row);
    return rows;
  }, new Map<string, { strategy: string; trades: number; wins: number; losses: number; pnl: number }>()).values()]
    .sort((a, b) => b.pnl - a.pnl);
  const result = (trade: FocusedTrade) => trade.closed_at ? trade.pnl : openTradePnl(trade, data.live, now);
  return <>
    <p className="signal-plain-note"><strong>Practice only. No orders are sent to XM.</strong> The bot writes down one trade at a
      time, from {nameList(data.demo_execution.practice_strategies)}.</p>
    <div className="signal-now">
      <OpenTradeCard trade={open[0] && { strategy: open[0].strategy ?? "", side: open[0].side, entry: open[0].entry ?? 0,
        stop: open[0].stop ?? undefined, target: open[0].target ?? undefined, pnl: result(open[0]) ?? null }} />
      <ResultCard label="Closed today" results={(days[today]?.trades ?? []).map(trade => trade.pnl)} />
      <ResultCard label="Last 3 days" results={lastThree.map(trade => trade.pnl)} />
    </div>
    <h3 className="signal-table-title">Last 3 days by strategy</h3>
    <SignalTable label="Last 3 days by strategy" rows={strategyResults} rowKey={row => row.strategy}
      empty="No practice trades closed in the last three days."
      columns={[
        { label: "Strategy", cell: row => signalStrategyName(row.strategy) },
        { label: "Trades", cell: row => row.trades },
        { label: "Won / lost", cell: row => `${row.wins} / ${row.losses}` },
        { label: "Net result", cell: row => signedMoney(row.pnl), tone: row => pnlTone(row.pnl) },
      ]} />
    <h3 className="signal-table-title">Practice trades, newest first</h3>
    <SignalPicker label="Show" value={picked} onChange={setPicked} groups={[{ name: "Days", options: [
      { id: "all", name: "All days" },
      ...dates.map(date => ({ id: date,
        name: `${formatFocusDate(date)}${date === today ? " · today" : ""}: ${signedMoney(days[date]?.net_pnl ?? 0)}` })),
    ] }]} />
    <SignalTable key={picked} label="Practice trades" rows={[...picked === "all" || picked === today ? open : [], ...closed]}
      pageSize={20} rowKey={trade => trade.id ?? trade.opened_at} empty="No trades closed on this day."
      columns={[
        { label: "Strategy", cell: trade => signalStrategyName(trade.strategy ?? "") },
        { label: "Side", cell: trade => <SideTag side={trade.side} /> },
        { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
        { label: "Closed (PKT)", cell: trade => trade.closed_at ? shortPakistanTime(trade.closed_at) : "Open" },
        { label: "Entry", cell: trade => number(trade.entry) },
        { label: "Stop loss", cell: trade => number(trade.stop) },
        { label: "Take profit", cell: trade => number(trade.target) },
        { label: "Closed by", cell: trade => trade.closed_at ? closedBy(trade.status) : "—" },
        { label: "Result", cell: trade => signedMoney(result(trade)), tone: trade => pnlTone(result(trade)) },
      ]} />
    <p className="signal-footnote">A trade counts on the day it closed. Extra slippage is not included. From 10 am on 16 Dec to
      11 am on 17 Dec it took only M15 Momentum and M30 Weighted. Your two retest rules joined on 18 Dec.{" "}
      {portfolio.paused_at ? "New practice trades are paused until midnight."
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
    <p className="signal-plain-note"><strong>EMA 9/15 shadow and practice history.</strong> Closed M5 trend crossovers only,
      swing stop, 1:1 target, and virtual breakeven after +$5. It cannot place an XM order.</p>
    <p className="signal-footnote">Fresh tracking began {shortPakistanTime(calendar.ema915_trend_started_at)}. Historical
      backtest trades are not inserted here; this page records only fresh forward observations.</p>
    <div className="signal-now">
      <OpenTradeCard trade={open[0] && { strategy: EMA915_TREND_STRATEGY, side: open[0].side,
        entry: open[0].entry ?? 0, stop: open[0].stop ?? undefined, target: open[0].target ?? undefined,
        pnl: result(open[0]) ?? null }} />
      <ResultCard label="All fresh shadow trades" results={closed.map(trade => trade.pnl)} />
      <SignalCard label="Taken by practice portfolio" value={String(portfolioTrades.length)}
        note="The portfolio holds only one strategy trade at a time" />
    </div>
    <h3 className="signal-table-title">EMA 9/15 trades, newest first</h3>
    <SignalTable label="EMA 9/15 shadow history" rows={rows} pageSize={20}
      rowKey={trade => `${trade.opened_at}:${trade.side}`}
      empty="No fresh EMA 9/15 trend trade yet. Tracking is active and waiting for the market."
      columns={[
        { label: "Side", cell: trade => <SideTag side={trade.side} /> },
        { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
        { label: "Closed (PKT)", cell: trade => trade.closed_at ? shortPakistanTime(trade.closed_at) : "Open" },
        { label: "Entry", cell: trade => number(trade.entry) },
        { label: "Initial SL", cell: trade => number(trade.initial_stop ?? trade.stop) },
        { label: "Current/final SL", cell: trade => number(trade.stop) },
        { label: "TP (1:1)", cell: trade => number(trade.target) },
        { label: "Breakeven", cell: trade => trade.breakeven_armed || trade.status === "BREAKEVEN" ? "Armed" : "Not armed" },
        { label: "Closed by", cell: trade => trade.closed_at ? closedBy(trade.status) : "Open" },
        { label: "Result", cell: trade => signedMoney(result(trade)), tone: trade => pnlTone(result(trade)) },
      ]} />
  </>;
}

const portfolioTabs = [
  ["xm", "XM demo trades"], ["practice", "Practice trades"], ["ema915", "EMA 9/15 history"],
] as const;

function PortfolioPage({ data, loading, now, switches }: {
  data: Overview | null; loading: boolean; now: number; switches: DemoSwitches;
}) {
  const [tab, setTab] = useState<typeof portfolioTabs[number][0]>("xm");
  const calendar = data?.experimental_signals.focused_trade_history;
  const today = pakistanDay(new Date(now).toISOString());
  return <article className="panel tab-panel">
    <nav className="signal-tabs" aria-label="Portfolio sections">{portfolioTabs.map(([id, label]) =>
      <button type="button" key={id} className={tab === id ? "active" : ""} aria-current={tab === id ? "page" : undefined}
        onClick={() => setTab(id)}>{label}</button>)}</nav>
    {!data ? <p className="signal-footnote">{loading ? "Loading trades…" : "Trades are unavailable."}</p>
      : tab === "xm" ? <XmPortfolio data={data} today={today} switches={switches} />
      : tab === "ema915" ? calendar
        ? <Ema915PortfolioHistory data={data} calendar={calendar} now={now} />
        : <p className="signal-footnote">EMA 9/15 history is waiting for the signal monitor.</p>
      : calendar?.profit_portfolio
        ? <PracticePortfolio data={data} portfolio={calendar.profit_portfolio} today={today} now={now} />
        : <p className="signal-footnote">Practice trades are waiting for the signal monitor.</p>}
  </article>;
}

function DemoPortfolio({ portfolio, today, live, now }: {
  portfolio: NonNullable<FocusedCalendar["demo_portfolio"]>; today: string; live: Overview["live"]; now: number;
}) {
  const closed = portfolio.days[today];
  const priced = portfolio.open_trades.map(trade => openTradePnl(trade, live, now)).filter(pnl => pnl != null);
  const openPnl = Number(priced.reduce((sum, pnl) => sum + pnl, 0).toFixed(2));
  return <>
    <h3 className="signal-table-title">Demo match: your {portfolio.strategies.length} demo strategies together</h3>
    <p className="signal-plain-note">Shadow trades under your demo account’s limits: up to {portfolio.per_strategy} open per
      strategy and {portfolio.total} in total, and no new trades after losing ${number(portfolio.daily_loss, 0)} in a day.
      It includes {portfolio.strategies.map(signalStrategyName).join(", ")}.</p>
    <div className="signal-now">
      <SignalCard label="Closed today" value={signedMoney(closed?.net_pnl ?? 0)} tone={pnlTone(closed?.net_pnl)}
        note={`${closed?.trades ?? 0} trades`} />
      <SignalCard label="Open now" value={priced.length ? signedMoney(openPnl) : portfolio.open_trades.length ? "—" : "$0.00"}
        tone={pnlTone(openPnl)} note={`${portfolio.open_trades.length} of ${portfolio.total} places used`} />
      <SignalCard label="Last 15 days" value={signedMoney(portfolio.period.net_pnl)} tone={pnlTone(portfolio.period.net_pnl)}
        note={`${portfolio.period.trades} trades, biggest drop $${number(portfolio.period.max_drop)}`} />
    </div>
    <SignalTable label="Demo match trades today" rows={[...portfolio.open_trades, ...portfolio.closed_today]} pageSize={12}
      rowKey={trade => `${trade.strategy}-${trade.id ?? trade.opened_at}`} empty="No trades today."
      columns={[
        { label: "Strategy", cell: trade => signalStrategyName(trade.strategy ?? "") },
        { label: "Side", cell: trade => <SideTag side={trade.side} /> },
        { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
        { label: "Closed (PKT)", cell: trade => trade.closed_at ? shortPakistanTime(trade.closed_at) : "Open" },
        { label: "Entry", cell: trade => number(trade.entry) },
        { label: "Stop loss", cell: trade => number(trade.stop) },
        { label: "Take profit", cell: trade => number(trade.target) },
        { label: "P/L", cell: trade => signedMoney(trade.closed_at ? trade.pnl : openTradePnl(trade, live, now)),
          tone: trade => pnlTone(trade.closed_at ? trade.pnl : openTradePnl(trade, live, now)) },
      ]} />
    <p className="signal-footnote">Trades from while the bot was off or the PC was asleep are left out, because your demo account
      cannot take them. These are practice trades without extra slippage. Your demo account’s own results are on Performance,
      under Demo account.</p>
  </>;
}

function SignalResults({ calendar, live, now }: {
  calendar: FocusedCalendar; live: Overview["live"]; now: number;
}) {
  const limitedDays = calendar.limited_days ?? {};
  const allDays = calendar.combined_days ?? {};
  const [today] = calendar.dates;
  const sum = (days: Record<string, { trades: number; net_pnl: number | null }>) => ({
    trades: calendar.dates.reduce((total, date) => total + (days[date]?.trades ?? 0), 0),
    pnl: Number(calendar.dates.reduce((total, date) => total + (days[date]?.net_pnl ?? 0), 0).toFixed(2)),
  });
  const limited = sum(limitedDays);
  const all = sum(allDays);
  const repeats = calendar.combined_repeats?.[today] ?? 0;
  const traded = calendar.dates.filter(date => limitedDays[date] || allDays[date]);
  const strategies = [...calendar.combined_intraday?.strategies ?? []]
    .sort((left, right) => right.net_pnl - left.net_pnl);
  const shared = calendar.demo_portfolio;
  const breakeven = calendar.breakeven_comparison;

  return <>
    <p className="signal-plain-note">Looking for your portfolio trades? They now have their own page:{" "}
      <strong>Portfolio</strong>, at the top.</p>
    {shared && <DemoPortfolio portfolio={shared} today={today} live={live} now={now} />}
    {breakeven?.started_at && <>
      <h3 className="signal-table-title">0.75R breakeven comparison · shadow only</h3>
      <p className="signal-plain-note">Forward-only comparison from {shortPakistanTime(breakeven.started_at)}.
        The entry and target are unchanged. At +{breakeven.trigger_r}R, the comparison stop moves to entry plus
        approximately ${breakeven.lock_usd.toFixed(2)}. It cannot place an XM order.</p>
      <SignalTable label="Original versus 0.75R breakeven" rows={breakeven.rows}
        rowKey={row => row.strategy} empty="Waiting for new matched shadow trades."
        columns={[
          { label: "Strategy", cell: row => signalStrategyName(row.strategy) },
          { label: "Original today", cell: row => signedMoney(row.original.today.net_pnl),
            tone: row => pnlTone(row.original.today.net_pnl) },
          { label: "0.75R today", cell: row => signedMoney(row.be075.today.net_pnl),
            tone: row => pnlTone(row.be075.today.net_pnl) },
          { label: "Original period", cell: row => `${signedMoney(row.original.period.net_pnl)} · ${row.original.period.trades}` },
          { label: "0.75R period", cell: row => `${signedMoney(row.be075.period.net_pnl)} · ${row.be075.period.trades}` },
        ]} />
    </>}
    <h3 className="signal-table-title">All shadow strategies</h3>
    <p className="signal-plain-note">The same shadow trades can be counted in two ways.
      {" "}<strong>Max 2 open</strong> lets each main strategy hold two trades at a time, which is closer to what an
      account could do. <strong>Every signal</strong> adds up every trade from every strategy, however many are open
      together, so its wins and losses look much larger.</p>
    <div className="signal-now">
      <SignalCard label="Today · max 2 open" value={signedMoney(limitedDays[today]?.net_pnl ?? 0)}
        tone={pnlTone(limitedDays[today]?.net_pnl)} note={`${limitedDays[today]?.trades ?? 0} trades`} />
      <SignalCard label="Today · every signal" value={signedMoney(allDays[today]?.net_pnl ?? 0)}
        tone={pnlTone(allDays[today]?.net_pnl)}
        note={`${allDays[today]?.trades ?? 0} trades${repeats ? ` · ${repeats} identical copies not counted` : ""}`} />
      <SignalCard label="Last 15 days · max 2 open" value={signedMoney(limited.pnl)} tone={pnlTone(limited.pnl)}
        note={`${limited.trades} trades`} />
      <SignalCard label="Last 15 days · every signal" value={signedMoney(all.pnl)} tone={pnlTone(all.pnl)}
        note={`${all.trades} trades`} />
    </div>

    <h3 className="signal-table-title">Day by day</h3>
    <SignalTable label="Daily shadow results" rows={traded} rowKey={date => date} empty="No closed trades yet."
      columns={[
        { label: "Date (PKT)", cell: date => `${formatFocusDate(date)}${date === today ? " · today" : ""}` },
        ...(shared ? [{ label: "P/L, demo match", cell: (date: string) => signedMoney(shared.days[date]?.net_pnl),
          tone: (date: string) => pnlTone(shared.days[date]?.net_pnl) }] : []),
        { label: "Trades, max 2", cell: date => countCell(limitedDays[date]?.trades) },
        { label: "P/L, max 2", cell: date => signedMoney(limitedDays[date]?.net_pnl),
          tone: date => pnlTone(limitedDays[date]?.net_pnl) },
        { label: "Trades, every signal", cell: date => countCell(allDays[date]?.trades) },
        { label: "P/L, every signal", cell: date => signedMoney(allDays[date]?.net_pnl),
          tone: date => pnlTone(allDays[date]?.net_pnl) },
      ]} />
    <p className="signal-footnote">A trade counts on the day it closed. These results do not include extra slippage or
      overnight charges.</p>

    <h3 className="signal-table-title">Today by strategy</h3>
    <SignalTable label="Today’s results by strategy" rows={strategies} rowKey={row => row.strategy}
      pageSize={12} empty="No trades have closed today."
      columns={[
        { label: "Strategy", cell: row => signalStrategyName(row.strategy) },
        { label: "P/L, max 2", cell: row => signedMoney(calendar.strategies[row.strategy]?.limited?.today.net_pnl),
          tone: row => pnlTone(calendar.strategies[row.strategy]?.limited?.today.net_pnl) },
        { label: "Trades, every signal", cell: row => row.trades },
        { label: "P/L, every signal", cell: row => signedMoney(row.net_pnl), tone: row => pnlTone(row.net_pnl) },
      ]} />
    <p className="signal-footnote">Strategies that take the same trade each show it, so this table does not add up to
      today’s total. Strategies without a max-2 figure are research strategies that are not on the Now tab.</p>
  </>;
}

const TRIAL_HOURS = new Set([12, 13, 21]);

function SignalTrial({ calendar }: { calendar: FocusedCalendar }) {
  const trial = calendar.entry_hour_trial;
  const hours = calendar.entry_hours ?? {};
  const rows = Array.from({ length: 24 }, (_, hour) => ({ hour, totals: hours[hour] }));
  return <>
    <div className="entry-now-status blocked"><AlertTriangle size={18} /><div>
      <strong>THIS IS NOT THE OFFICIAL TRIAL SCORE</strong>
      <span>The trial asks whether trades opened from 12 to 2 pm and 9 to 10 pm do better than the rest of the day.
        Its locked rules count only valid days, use a fixed strategy list and charge a wider spread and slippage.
        This page shows raw results, so its numbers can be very different from the official score.</span></div></div>
    {trial && <>
      <h3 className="signal-table-title">Trial hours against the rest of the day</h3>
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
    <h3 className="signal-table-title">Every hour of the day, last 30 days</h3>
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
  const demo = data.demo_execution.strategies;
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
    label: "In max-2 result", cell: trade => trade.extra ? muted("No, extra") : "Yes",
  };
  return <>
    <SignalPicker label="Strategy" value={strategy} onChange={onPick} groups={[
      { name: "Main strategies", options: mainStrategies },
      { name: "Tracked separately", options: separateStrategies },
    ]} />
    <h3 className="signal-strategy-name">{signalStrategyName(strategy)}
      <span className="signal-demo-tag">{data.demo_execution.portfolio ? demoRoute(data, strategy) : !demo?.includes(strategy) ? "Shadow only"
        : data.demo_execution.multi_strategy?.switched_off?.includes(strategy) ? "XM demo off" : "XM demo allowed"}</span></h3>
    {!history ? <p className="signal-footnote">No history for this strategy yet.</p> : <>
      <div className="signal-now">
        <SignalCard label="Open now" value={limited?.open_trades.length ?? 0}
          note={`${history.open_trades.length} with every signal`} />
        <SignalCard label="Today · max 2 open" value={signedMoney(limited?.today.net_pnl)}
          tone={pnlTone(limited?.today.net_pnl)}
          note={`Every signal: ${signedMoney(history.days[today]?.net_pnl)} from ${history.days[today]?.trades ?? 0} trades`} />
        <SignalCard label="Last 15 days · max 2 open" value={signedMoney(limited?.period.net_pnl)}
          tone={pnlTone(limited?.period.net_pnl)}
          note={`${limited?.period.trades ?? 0} trades. Every signal: ${signedMoney(all.pnl)} from ${all.trades}`} />
      </div>
      {plan && <p className="signal-plain-note"><strong>{plan.direction} setup waiting for its price.</strong> Entry{" "}
        {number(plan.entry)}, take profit {number(plan.take_profit)}, stop loss {number(plan.stop_loss)}.</p>}
      {strategy === "m5_ema_breakout_5" && breakout?.status && <p className="signal-plain-note">
        <strong>{breakout.status}.</strong> {breakout.reason}
        {breakout.level != null && ` Level ${number(breakout.level)}${breakout.side ? ` for a ${breakout.side}` : ""}.`}</p>}
      {strategy === "m5_ema_retest_break" && <p className="signal-plain-note"><strong>Your rule, practice only since
        18 Dec 2026. It cannot place XM orders.</strong> After EMA 9 crosses EMA 21, it waits for a pullback, then for a candle
        to close past the first high (or low). It enters as soon as price touches EMA 9 or 21 again. Stop loss is past the last
        20 candles, take profit is the same distance, and from +$7 the stop follows $1 behind the best profit.</p>}
      {strategy === "m5_vwap_retest_break" && <p className="signal-plain-note"><strong>Your rule, practice only since
        18 Dec 2026. It cannot place XM orders.</strong> It replaced the video strategy. After EMA 9 crosses VWAP, it waits for a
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

      <h3 className="signal-table-title">Open trades</h3>
      <SignalTable key={`open-${strategy}`} label="Open trades" rows={history.open_trades}
        rowKey={trade => trade.id ?? trade.opened_at} empty="No open trades."
        columns={[
          { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
          { label: "Side", cell: trade => <SideTag side={trade.side} /> },
          { label: "Entry", cell: trade => number(trade.entry) },
          { label: "Take profit", cell: trade => number(trade.target) },
          { label: "Stop loss", cell: trade => number(trade.stop) },
          counted,
          { label: "P/L now", cell: trade => signedMoney(openTradePnl(trade, data.live, now)),
            tone: trade => pnlTone(openTradePnl(trade, data.live, now)) },
        ]} />

      <h3 className="signal-table-title">Closed today and yesterday</h3>
      <SignalTable key={`closed-${strategy}`} label="Closed trades" rows={closed} pageSize={15}
        rowKey={trade => `${trade.id ?? trade.opened_at}-${trade.closed_at}`} empty="No trades closed today or yesterday."
        columns={[
          { label: "Closed (PKT)", cell: trade => shortPakistanTime(trade.closed_at) },
          { label: "Side", cell: trade => <SideTag side={trade.side} /> },
          { label: "Opened (PKT)", cell: trade => shortPakistanTime(trade.opened_at) },
          { label: "Entry", cell: trade => number(trade.entry) },
          { label: "Result", cell: trade => focusedTradeStatus[trade.status]
            ?? trade.status.toLowerCase().replaceAll("_", " ") },
          counted,
          { label: "P/L", cell: trade => signedMoney(trade.pnl), tone: trade => pnlTone(trade.pnl) },
        ]} />

      <h3 className="signal-table-title">Day by day, every signal</h3>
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

      <h3 className="signal-table-title">By time opened, every signal</h3>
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
        <h3 className="signal-table-title">Exit test: normal targets against ${trial.cash} / ${trial.cash}</h3>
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
        { label: "Entry", cell: ({ candidate }) => number(candidate.entry) },
        { label: "Take profit", cell: ({ candidate }) => number(candidate.take_profit) },
        { label: "Stop loss", cell: ({ candidate }) => number(candidate.stop_loss) },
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
    <h3 className="signal-table-title">Latest checks without a setup</h3>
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
      <h3 className="signal-table-title">Test: only trade with the trend</h3>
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
    <h3 className="signal-table-title">Recent patterns</h3>
    <SignalTable label="Recent four-candle patterns" rows={row.recent} rowKey={item => item.opens_at} pageSize={15}
      empty="Waiting for the first pattern."
      columns={[
        { label: "Pattern (PKT)", cell: item => shortPakistanTime(item.opens_at) },
        { label: "Side", cell: item => item.buy_at && item.sell_at && !item.trade_side ? "Both sides broke"
          : <SideTag side={item.trade_side ?? item.first_direction} /> },
        { label: "Entry", cell: item => number(cap && item.risk_cap_skipped ? null : item.entry) },
        { label: "Take profit", cell: item => number(cap && item.risk_cap_skipped ? null : item.target) },
        { label: "Stop loss", cell: item => number(item.stop) },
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
    <h3 className="signal-table-title">Results by version</h3>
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
    <h3 className="signal-table-title">Recent trades</h3>
    <SignalTable label="Recent three-candle trades" rows={recent} pageSize={15} empty="No trades yet."
      rowKey={row => `${row.variant}-${row.opened}-${row.tp_cash}`}
      columns={[
        { label: "Version", cell: row => row.variant },
        { label: "Opened (PKT)", cell: row => shortPakistanTime(row.opened) },
        { label: "Entry", cell: row => number(row.entry) },
        { label: "Take profit", cell: row => number(row.target) },
        { label: "Stop loss", cell: row => number(row.stop) },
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
    <h3 className="signal-table-title">Recent trades</h3>
    <SignalTable label="Recent exit comparison trades" rows={recent} pageSize={15} empty="No trades yet."
      rowKey={row => `${row.id}-${row.opened}`}
      columns={[
        { label: "Strategy", cell: row => row.name },
        { label: "Side", cell: row => <SideTag side={row.side} /> },
        { label: "Opened (PKT)", cell: row => shortPakistanTime(row.opened) },
        { label: "Entry", cell: row => number(row.entry) },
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
      {state.setup_type && ` Level ${number(state.level)}.`}
      {" "}EMA 9 is {number(state.ema9)} and EMA 21 is {number(state.ema21)}.</p>
    <h3 className="signal-table-title">Results by target</h3>
    <SignalTable label="EMA 9/21 results" rows={results} rowKey={row => `${row.name}-${row.tp}`} empty="No trades yet."
      columns={[
        { label: "Setup", cell: row => row.name },
        { label: "Take profit", cell: row => `$${row.tp}` },
        { label: "Wins", cell: row => countCell(row.wins) },
        { label: "Losses", cell: row => countCell(row.losses) },
        { label: "Open", cell: row => row.open == null ? "—" : countCell(row.open) },
        { label: "P/L", cell: row => signedMoney(row.net_pnl), tone: row => pnlTone(row.net_pnl) },
      ]} />
    <h3 className="signal-table-title">Recent trades</h3>
    <SignalTable label="Recent EMA 9/21 trades" rows={trades} pageSize={15} empty="No trades yet."
      rowKey={row => `${row.opened_at}-${row.setup_type ?? "early"}-${row.tp_cash ?? "original"}`}
      columns={[
        { label: "Opened (PKT)", cell: row => shortPakistanTime(row.opened_at) },
        { label: "Side", cell: row => <SideTag side={row.side ?? "SELL"} /> },
        { label: "Setup", cell: row => `${row.setup_type ?? "Early version"}${row.tp_cash != null ? ` · $${row.tp_cash}` : ""}` },
        { label: "Entry", cell: row => number(row.entry) },
        { label: "Stop loss", cell: row => number(row.stop) },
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
    <h3 className="signal-table-title">Recent signals</h3>
    <SignalTable key={span} label="Recent Dual RSI signals" rows={signals} pageSize={15} empty="No signals in this period."
      rowKey={row => `${row.timeframe}-${row.candle_close}`}
      columns={[
        { label: "Signal (PKT)", cell: row => shortPakistanTime(row.candle_close) },
        { label: "Side", cell: row => <SideTag side={row.direction} /> },
        { label: "Chart", cell: row => row.timeframe },
        { label: "Entry", cell: row => number(row.entry_price) },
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
      EMA 9 was {number(alignment.ema9)} and EMA 21 was {number(alignment.ema21)}:{" "}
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

const researchViews = [
  { id: "setups", name: "Recent setups" },
  { id: "checks", name: "Signal checks" },
  { id: "conservative", name: "Conservative setup (Phase 1)" },
];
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

function SignalResearch({ data, candidates, developing, conservative, now }: {
  data: Overview; candidates: SignalCandidate[]; developing: ExperimentalCandidate[];
  conservative: ReactNode; now: number;
}) {
  const [view, setView] = useState("setups");
  const signals = data.experimental_signals;
  return <>
    <p className="signal-plain-note">Everything here is for study. These strategies only make shadow trades.</p>
    <SignalPicker label="Look at" value={view} onChange={setView} groups={[
      { name: "Signals", options: researchViews }, { name: "Research strategies", options: researchStrategies },
    ]} />
    {view === "setups" && <SetupList candidates={candidates} error={signals.runtime_error} />}
    {view === "checks" && <SignalChecks candidates={developing} today={signals.today} unique={signals.unique_opportunities} />}
    {view === "conservative" && conservative}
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

const signalTabs = [
  ["now", "Now"], ["results", "Results"], ["trial", "Trial & hours"], ["strategies", "Strategies"], ["research", "Research"],
] as const;

function SignalsPage({ data, candidates, developing, conservative, breakout, signalCheckedAt, loading, unavailable, now, switches }: {
  data: Overview | null; candidates: SignalCandidate[]; developing: ExperimentalCandidate[];
  conservative: ReactNode; breakout?: EmaBreakoutDiagnostics; signalCheckedAt?: string | null;
  loading: boolean; unavailable: boolean; now: number; switches: DemoSwitches;
}) {
  const [tab, setTab] = useState<typeof signalTabs[number][0]>("now");
  const [strategy, setStrategy] = useState(mainStrategies[0].id);
  const calendar = data?.experimental_signals.focused_trade_history;
  return <article className="panel tab-panel" id="signals-focus">
    <nav className="signal-tabs" aria-label="Signals sections">{signalTabs.map(([id, label]) =>
      <button type="button" key={id} className={tab === id ? "active" : ""} aria-current={tab === id ? "page" : undefined}
        onClick={() => setTab(id)}>{label}</button>)}</nav>
    {!data || !calendar
      ? <p className="signal-footnote">{loading ? "Loading signals…" : "Signal history is unavailable."}</p>
      : tab === "now" ? <SignalsNow data={data} candidates={candidates} calendar={calendar} now={now}
          signalCheckedAt={signalCheckedAt} unavailable={unavailable} switches={switches}
          onPick={id => { setStrategy(id); setTab("strategies"); }} />
      : tab === "results" ? <SignalResults calendar={calendar} live={data.live} now={now} />
      : tab === "trial" ? <SignalTrial calendar={calendar} />
      : tab === "strategies" ? <SignalStrategy data={data} candidates={candidates} calendar={calendar} now={now}
          strategy={strategy} onPick={setStrategy} breakout={breakout} />
      : <SignalResearch data={data} candidates={candidates} developing={developing} conservative={conservative} now={now} />}
  </article>;
}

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

const percent = (wins = 0, trades = 0) => trades ? `${number(wins / trades * 100, 0)}%` : "—";
const lossAmount = (value?: number | null) => signedMoney(value == null ? null : -value);

function PerformanceSummary({ calendar }: { calendar: FocusedCalendar }) {
  const rows = mainStrategies.map(({ id, name }) => {
    const period = calendar.strategies[id]?.limited?.period;
    return { id, name, period, verdict: strategyVerdict(period) };
  }).sort((left, right) => (right.period?.net_pnl ?? 0) - (left.period?.net_pnl ?? 0));
  const days = calendar.dates.map(date => calendar.limited_days?.[date]).filter(day => day != null);
  const net = Number(days.reduce((sum, day) => sum + day.net_pnl, 0).toFixed(2));
  const trades = days.reduce((sum, day) => sum + day.trades, 0);
  const promising = rows.filter(row => row.verdict.tone === "good");
  return <>
    <div className="signal-now">
      <div className={`signal-now-card ${promising.length ? "late" : "quiet"}`}>
        <span>Is any strategy proven?</span><strong>Not yet</strong>
        <small>{promising.length ? `${promising.length} of ${rows.length} look promising so far`
          : "None look promising so far"}. Two weeks is too short to be sure.</small>
      </div>
      <SignalCard label="Last 15 days, all main strategies" value={signedMoney(net)} tone={pnlTone(net)}
        note={`${trades} shadow trades, shared trades counted once`} />
      <SignalCard label="With extra trading costs" value={signedMoney(Number((net - trades * EXTRA_COST).toFixed(2)))}
        tone={pnlTone(net - trades * EXTRA_COST)} note={`Estimate: $${EXTRA_COST.toFixed(2)} less per trade`} />
      <SignalCard label="Days in profit" value={`${days.filter(day => day.net_pnl > 0).length} of ${days.length}`}
        note={days.length ? `Best ${signedMoney(Math.max(...days.map(day => day.net_pnl)))}, worst ${
          signedMoney(Math.min(...days.map(day => day.net_pnl)))}` : undefined} />
    </div>
    <p className="signal-plain-note"><strong>These are shadow (practice) results</strong> at 0.01 lot, with at most two
      trades open per strategy. They are not money made on your account.</p>

    <h3 className="signal-table-title">Main strategies, best first</h3>
    <SignalTable label="Main strategy performance" rows={rows} rowKey={row => row.id} empty="No results yet."
      columns={[
        { label: "Strategy", cell: row => row.name },
        { label: "So far", cell: row => <span className={`perf-verdict ${row.verdict.tone}`}>{row.verdict.text}</span> },
        { label: "Trades", cell: row => countCell(row.period?.trades) },
        { label: "Won", cell: row => percent(row.period?.wins ?? 0, row.period?.trades ?? 0) },
        { label: "P/L", cell: row => signedMoney(row.period?.net_pnl), tone: row => pnlTone(row.period?.net_pnl) },
        { label: "Profit factor", cell: row => row.period?.profit_factor == null
          ? muted(row.period?.wins ? "No losses" : "—") : number(row.period.profit_factor) },
        { label: "Biggest drop", cell: row => lossAmount(row.period?.trades ? row.period.max_drop : null) },
        { label: "Without best day", cell: row => signedMoney(row.period?.trades
          ? Number(((row.period.net_pnl ?? 0) - (row.period.best_day ?? 0)).toFixed(2)) : null),
          tone: row => row.period?.trades ? pnlTone((row.period.net_pnl ?? 0) - (row.period.best_day ?? 0)) : undefined },
      ]} />
    <dl className="perf-terms">
      <div><dt>Profit factor</dt><dd>Money won for each $1 lost. Above 1 is a profit. Below about 1.2, real costs can
        easily wipe it out.</dd></div>
      <div><dt>Biggest drop</dt><dd>The largest fall from a high point before a new high. You would have had to sit
        through it.</dd></div>
      <div><dt>Without best day</dt><dd>If this is negative or close to zero, one lucky day made most of the profit.</dd></div>
      <div><dt>Promising, not proven</dt><dd>At least {MIN_TRADES} trades, and still in profit after taking off both
        the extra costs and its best day.</dd></div>
    </dl>
  </>;
}

function PerformanceDemo({ data, switches }: { data: Overview; switches: DemoSwitches }) {
  const history = data.demo_execution.strategy_history;
  const limits = data.demo_execution.multi_strategy;
  const connected = limits ? data.demo_execution.strategies ?? [] : [];
  const off = limits?.switched_off;
  const results = new Map(history?.strategies.map(row => [row.strategy, row]));
  const others = history?.strategies.filter(row => !connected.includes(row.strategy)) ?? [];
  const micro = data.micro_scalper;
  const account = data.live.account;
  return <>
    <h3 className="signal-table-title">Your demo account now</h3>
    <div className="signal-now">
      <SignalCard label="Balance" value={account ? `$${number(account.balance)}` : "—"}
        note={!data.live.connected || !account ? "MT5 did not answer just now. Trying again."
          : data.live.demo_verified ? "Approved demo account" : "MT5 is not on an approved demo account"} />
      <SignalCard label="Bot trades, last 7 days" value={history ? history.recent.length : "—"}
        note={!history ? "History is unavailable right now" : history.recent.length ? "Opened by GoldBot on this account"
          : "GoldBot has not traded on this account yet"} />
    </div>
    <PortfolioSwitch data={data} {...switches} />
    {connected.length > 0 && <>
      <h3 className="signal-table-title">New demo trades, on or off</h3>
      <SignalTable label="Demo strategies" rows={connected} rowKey={id => id} empty="No strategies."
        columns={[
          { label: "Strategy", cell: id => signalStrategyName(id) },
          { label: "New trades", cell: id => <DemoSwitch data={data} strategy={id} {...switches} /> },
          { label: "Open", cell: id => history ? countCell(results.get(id)?.open) : "—" },
          { label: "Closed", cell: id => history ? countCell(results.get(id)?.closed) : "—" },
          { label: "Won", cell: id => percent(results.get(id)?.wins, results.get(id)?.closed) },
          { label: "P/L", cell: id => signedMoney(results.get(id)?.net_pnl), tone: id => pnlTone(results.get(id)?.net_pnl) },
        ]} />
      {off && <div className="demo-switch-all">
        <button type="button" className="signal-more" disabled={switches.busy || off.length === connected.length}
          onClick={() => switches.onSwitch(connected, false)}>Turn all off</button>
        <button type="button" className="signal-more" disabled={switches.busy || !off.length}
          onClick={() => switches.onSwitch(connected, true)}>Turn all on</button></div>}
      <p className="signal-footnote">Off stops new demo trades from that strategy. Trades already open keep their stop loss, take
        profit and time limit, and shadow trades continue. Results cover the last 7 days.</p>
    </>}
    {others.length > 0 && <SignalTable label="Demo trades by strategy" rows={others}
      rowKey={row => row.strategy} empty="No trades."
      columns={[
        { label: "Strategy", cell: row => signalStrategyName(row.strategy) },
        { label: "Open", cell: row => countCell(row.open) },
        { label: "Closed", cell: row => countCell(row.closed) },
        { label: "Won", cell: row => percent(row.wins, row.closed) },
        { label: "P/L", cell: row => signedMoney(row.net_pnl), tone: row => pnlTone(row.net_pnl) },
        { label: "Average trade", cell: row => signedMoney(row.average_pnl), tone: row => pnlTone(row.average_pnl) },
      ]} />}
    {!!history?.recent.length && <h3 className="signal-table-title">Every bot trade on this account, last 7 days</h3>}
    {!!history?.recent.length && <SignalTable label="Recent demo trades" rows={history.recent} pageSize={15}
      rowKey={row => String(row.position_id)} empty="No trades."
      columns={[
        { label: "Opened (PKT)", cell: row => shortPakistanTime(row.opened_at) },
        { label: "Side", cell: row => <SideTag side={row.direction} /> },
        { label: "Strategy", cell: row => signalStrategyName(row.strategy) },
        { label: "Entry", cell: row => number(row.entry) },
        { label: "Lots", cell: row => number(row.volume) },
        { label: "P/L", cell: row => row.net_pnl == null ? "Open" : signedMoney(row.net_pnl), tone: row => pnlTone(row.net_pnl) },
      ]} />}

    <h3 className="signal-table-title">Earlier demo trades: Micro Scalper</h3>
    <p className="signal-plain-note">Real demo trades confirmed by XM.
      {micro.recent_trades[0] && ` The latest closed ${shortPakistanTime(micro.recent_trades[0].closed_at)}.`} The Micro
      Scalper is {micro.runtime_active ? "running" : "switched off"}.</p>
    <MicroResultCards result={micro.performance} />
    <p className="signal-footnote">Every trade is on the Micro Scalper tab, under Results.</p>
  </>;
}

/** The fast versions close within minutes, unlike the strategies of the same name on Signals. */
const fastStrategyName = (id: string) => ({
  m1_trend_pullback: "M1 Trend Pullback · fast exit",
  m5_ema9_21_vwap_m1_pullback: "M5 EMA/VWAP Pullback · fast exit",
}[id] ?? strategyLabel(id));

const exitTestNames: Record<string, string> = {
  control_6_6: "$6 target, $6 stop",
  target_3_stop_6: "$3 target, $6 stop",
  breakeven_after_2: "$6 target, stop moved to entry after $2 profit",
  profit_lock_2_5_retrace_1: "After $2.50 profit, close on a $1 pullback",
};

const sessionNames: Record<string, string> = {
  MORNING: "Morning · 7 to 11 am", AFTERNOON: "Afternoon · 1 to 5 pm",
  EVENING: "Evening · 6 to 10 pm", OUTSIDE: "Other hours",
};

function PerformanceSessions({ micro }: { micro: Overview["micro_scalper"] }) {
  const [source, setSource] = useState("demo");
  const shadow = micro.shadow_session_performance ?? {};
  const strategies = [...new Set(Object.values(shadow).flatMap(rows => Object.keys(rows)))]
    .map(id => ({ id, name: fastStrategyName(id) })).sort((left, right) => left.name.localeCompare(right.name));
  const rows = Object.keys(sessionNames).flatMap(session => (["BUY", "SELL"] as const).map(side => ({
    session, side, result: source === "demo"
      ? micro.broker_session_performance?.[session]?.by_direction[side]
      : shadow[session]?.[source]?.by_direction[side],
  })));
  return <>
    <p className="signal-plain-note">How the fast strategies did at different times, Pakistan time. Most groups have few
      trades, so a good or bad time here may just be luck.</p>
    <SignalPicker label="Show" value={source} onChange={setSource} groups={[
      { name: "Demo trades", options: [{ id: "demo", name: "Micro Scalper on demo" }] },
      { name: "Shadow trades", options: strategies },
    ]} />
    <SignalTable label="Results by time of day" rows={rows} rowKey={row => `${row.session}-${row.side}`} empty="No results yet."
      columns={[
        { label: "Opened (PKT)", cell: row => sessionNames[row.session] },
        { label: "Side", cell: row => <SideTag side={row.side} /> },
        { label: "Trades", cell: row => <>{countCell(row.result?.trades)}
          {!!row.result?.trades && row.result.trades < MIN_TRADES && <> <small>too few</small></>}</> },
        { label: "Won", cell: row => row.result?.win_rate == null || !row.result.trades ? "—" : `${number(row.result.win_rate * 100, 0)}%` },
        { label: "P/L", cell: row => signedMoney(row.result?.trades ? row.result.net_profit : null),
          tone: row => pnlTone(row.result?.trades ? row.result.net_profit : null) },
        { label: "Average trade", cell: row => signedMoney(row.result?.trades ? row.result.expectancy : null) },
        { label: "Biggest drop", cell: row => lossAmount(row.result?.trades ? row.result.maximum_drawdown : null) },
      ]} />
    <p className="signal-footnote">For your main strategies, see Signals, then Trial &amp; hours or Strategies.</p>
  </>;
}

function PerformanceOlder({ data }: { data: Overview }) {
  const micro = data.micro_scalper;
  const fast = Object.entries(micro.shadow_performance ?? {}).map(([id, row]) => ({ ...row, id }))
    .sort((left, right) => right.net_profit - left.net_profit);
  const exits = Object.entries(micro.exit_experiment_performance ?? {}).map(([id, row]) => ({ ...row, id }))
    .sort((left, right) => right.net_profit - left.net_profit);
  const milestones = micro.ema20_profit_milestones;
  const model = data.candidate_model?.report;
  const factor = (value: unknown) => typeof value === "number" ? value : null;
  const tests = [
    { name: "First strategy, tested on old prices", trades: factor(data.backtest?.trades), factor: factor(data.backtest?.profit_factor) },
    { name: "The same trades with an $8 target", trades: factor(data.fixed_target?.evaluated_trades), factor: factor(data.fixed_target?.profit_factor) },
    { name: "Scalper V2, both strategies together", trades: factor(data.scalper_study?.combined_router.trades), factor: factor(data.scalper_study?.combined_router.profit_factor) },
  ].filter(row => row.trades != null);
  return <>
    <h3 className="signal-table-title">Fast strategies, shadow only</h3>
    <p className="signal-footnote">These quick in-and-out versions collect practice trades and cannot place orders. Two share a
      name with a strategy on the Signals page, but they close within minutes.</p>
    <SignalTable label="Fast shadow strategies" rows={fast} rowKey={row => row.id} empty="No trades yet."
      columns={[
        { label: "Strategy", cell: row => fastStrategyName(row.id) },
        { label: "So far", cell: row => <span className={`perf-verdict ${row.trades < MIN_TRADES ? "quiet" : row.net_profit > 0 ? "warn" : "bad"}`}>
          {row.trades < MIN_TRADES ? "Too few trades" : row.net_profit > 0 ? "Small profit, not proven" : "Losing"}</span> },
        { label: "Trades", cell: row => number(row.trades, 0) },
        { label: "Won", cell: row => percent(row.wins, row.trades) },
        { label: "P/L", cell: row => signedMoney(row.net_profit), tone: row => pnlTone(row.net_profit) },
        { label: "Profit factor", cell: row => number(row.profit_factor) },
        { label: "Biggest drop", cell: row => lossAmount(row.maximum_drawdown) },
      ]} />
    {milestones && milestones.tracked > 0 && <p className="signal-footnote">M5 EMA20 three-step: of {milestones.tracked} tracked
      {milestones.tracked === 1 ? " trade" : " trades"}, {milestones.reached_2} reached $2, {milestones.reached_4} reached $4
      and {milestones.reached_6} reached $6.</p>}

    <h3 className="signal-table-title">Exit tests on the fast strategies</h3>
    <SignalTable label="Exit tests" rows={exits} rowKey={row => row.id} empty="No results yet."
      columns={[
        { label: "Way of closing", cell: row => exitTestNames[row.id] ?? row.id.replaceAll("_", " ") },
        { label: "Trades", cell: row => number(row.trades, 0) },
        { label: "Won", cell: row => row.win_rate == null ? "—" : `${number(row.win_rate * 100, 0)}%` },
        { label: "P/L", cell: row => signedMoney(row.net_profit), tone: row => pnlTone(row.net_profit) },
        { label: "Average trade", cell: row => signedMoney(row.expectancy), tone: row => pnlTone(row.expectancy) },
        { label: "Profit factor", cell: row => number(row.profit_factor) },
      ]} />
    <p className="signal-footnote">The same entries closed in different ways.
      {exits.length > 0 && exits.every(row => row.net_profit < 0)
        && " Every way of closing lost money, so a different exit alone does not fix these entries."}</p>

    <h3 className="signal-table-title">Tests on old prices</h3>
    <SignalTable label="Historical tests" rows={tests} rowKey={row => row.name} empty="No test reports found."
      columns={[
        { label: "Test", cell: row => row.name },
        { label: "Result", cell: row => <span className={`perf-verdict ${(row.factor ?? 0) > 1 ? "warn" : "bad"}`}>
          {row.factor == null ? "No result" : row.factor > 1 ? "Profit, not proven" : "Lost money"}</span> },
        { label: "Trades", cell: row => number(row.trades, 0) },
        { label: "Profit factor", cell: row => number(row.factor) },
      ]} />
    <p className="signal-footnote">{model && `The AI trade filter ${model.promoted ? "passed" : "did not pass"} its test${
      model.promoted ? "" : ", so it is not used"}. `}Full details are on the Research tab.</p>
  </>;
}

const performanceTabs = [
  ["summary", "Summary"], ["demo", "Demo account"], ["sessions", "Time of day"], ["older", "Older tests"],
] as const;

function PerformancePage({ data, loading, switches }: { data: Overview | null; loading: boolean; switches: DemoSwitches }) {
  const [tab, setTab] = useState<typeof performanceTabs[number][0]>("summary");
  const calendar = data?.experimental_signals.focused_trade_history;
  return <article className="panel tab-panel">
    <nav className="signal-tabs" aria-label="Performance sections">{performanceTabs.map(([id, label]) =>
      <button type="button" key={id} className={tab === id ? "active" : ""} aria-current={tab === id ? "page" : undefined}
        onClick={() => setTab(id)}>{label}</button>)}</nav>
    {!data ? <p className="signal-footnote">{loading ? "Loading results…" : "Results are unavailable."}</p>
      : tab === "summary" ? calendar ? <PerformanceSummary calendar={calendar} />
        : <p className="signal-footnote">Shadow results are unavailable.</p>
      : tab === "demo" ? <PerformanceDemo data={data} switches={switches} />
      : tab === "sessions" ? <PerformanceSessions micro={data.micro_scalper} />
      : <PerformanceOlder data={data} />}
  </article>;
}

/** R is the result compared with the amount risked: -1R is a full stop loss, +2R is twice the risk. */
const signedR = (value: unknown) => typeof value !== "number" || !Number.isFinite(value) ? "—"
  : `${value > 0 ? "+" : ""}${number(value, 2)}R`;

const sentence = (value: string) => value.replace(/^./, letter => letter.toUpperCase()).replace(/([^.!?])$/, "$1.");

/** The bot's own reasons are technical. Unknown ones are shown as they are. */
const reasonPhrases: [RegExp, string][] = [
  [/^H4 and H1 direction are not sufficiently aligned$/, "The H4 and H1 charts do not agree on a direction."],
  [/^M15 entry confirmation is incomplete$/, "The M15 chart has not confirmed an entry yet."],
  [/^M15 momentum opposes the higher-timeframe direction$/, "M15 is moving against the bigger charts."],
  [/^spread is (\d+) points, above the configured (\d+)-point limit$/, "The spread is too wide: $1 points, and the limit is $2."],
  [/^M15 volatility is above its recent 95th percentile$/, "Price is moving much more wildly than usual."],
  [/^nearby (\w+) (support|resistance) leaves only ([\d.]+)R; ([\d.]+)R is required$/,
    "$1 $2 is too close. The trade could gain $3 times its risk, and it needs $4."],
  [/^nearby (\w+) (support|resistance) is before the fixed-profit target$/, "$1 $2 is in the way of the profit target."],
  [/^M15 (bearish|bullish) price action conflicts with the (BUY|SELL) context$/, "The last M15 candles look $1, against a $2."],
  [/^candidate model did not pass the cost-aware holdout gate$/, "It did not pass its final test, which includes trading costs."],
  [/^inactive directions due to insufficient recent holdout candidates: (.+)$/, "There were too few recent $1 signals to test that side."],
  [/^sustained real-time paper trading is still required$/, "It still needs a long practice run on live prices."],
];

const plainReason = (reason: string) => {
  const match = reasonPhrases.find(([pattern]) => pattern.test(reason));
  return match ? reason.replace(match[0], match[1]) : sentence(reason);
};

type StudyRow = {
  name: string; trades: number | null; factor: number | null; result: string; tone: string; lesson: string;
};

function studyVerdict(row: StudyRow, passed: boolean): { text: string; tone: string } {
  if (passed) return { text: "Passed", tone: "good" };
  if (row.trades == null || row.factor == null) return { text: "No result", tone: "quiet" };
  if (row.factor <= 1) return { text: "Lost money", tone: "bad" };
  if (row.trades < MIN_TRADES) return { text: "Too few trades", tone: "quiet" };
  return { text: "Profit, not proven", tone: "warn" };
}

function ResearchSummary({ data }: { data: Overview }) {
  const advanced = data.advanced_strategy;
  const scalper = data.scalper_study;
  const fixed = data.fixed_target;
  const entry = data.entry_quality?.horizons.at(-1);
  const control = data.volume_zone_ab?.control.horizons.at(-1);
  const filtered = data.volume_zone_ab?.volume_filtered.horizons.at(-1);
  const inR = (name: string, metrics: StrategyMetrics | undefined, lesson: string, passed = false) => metrics ? [{
    name, lesson, passed, trades: metrics.trades, factor: metrics.profit_factor,
    result: signedR(metrics.total_r), tone: pnlTone(metrics.total_r),
  }] : [];
  const scalperNames: Record<string, string> = {
    scalper_m5_trend_pullback: "M5 Scalper: trend pullback", scalper_m5_breakout_retest: "M5 Scalper: breakout retest",
  };
  const backtest = data.backtest;
  const rows: (StudyRow & { passed: boolean })[] = [
    ...inR("First strategy", typeof backtest?.trades === "number" ? backtest as unknown as StrategyMetrics : undefined,
      "The starting point. It has no reliable advantage."),
    ...(fixed ? [{
      name: `First strategy with an $${number(fixed.target_usd)} target`, passed: false, trades: fixed.evaluated_trades,
      factor: fixed.profit_factor, result: signedMoney(fixed.net_result_usd), tone: pnlTone(fixed.net_result_usd),
      lesson: `${number(fixed.target_reach_rate * 100, 0)}% of trades touched the target, but the losses were much bigger than the wins.`,
    }] : []),
    ...inR("Trend strategy with M30 check", advanced?.advanced_full, "The best trend test so far, from very few trades.", advanced?.promoted),
    ...inR("Trend strategy, newest 30% only", advanced?.advanced_evaluation, "The fairest check, because these prices came last."),
    ...Object.entries(scalper?.individual_strategies ?? {}).flatMap(([id, metrics]) =>
      inR(scalperNames[id] ?? strategyLabel(id), metrics, "Tested with spread and slippage included.")),
    ...inR("M5 Scalper: both together", scalper?.combined_router, "Combining them did not help.", scalper?.promoted),
    ...(entry ? [{
      name: `No stop loss, close after ${number(entry.hours, 0)} hours`, passed: false, trades: data.entry_quality?.signals ?? null,
      factor: entry.profit_factor, result: `${number(entry.win_rate * 100, 0)}% right`, tone: "neutral",
      lesson: `Not safe. Price once moved ${number(entry.maximum_adverse_excursion_atr, 0)} normal candles the wrong way.`,
    }] : []),
    ...(control && filtered ? [{
      name: "The same, only at high-volume prices", passed: false, trades: data.volume_zone_ab?.volume_filtered.signals ?? null,
      factor: filtered.profit_factor, result: `${number(filtered.win_rate * 100, 0)}% right`, tone: "neutral",
      lesson: (filtered.profit_factor ?? 0) > (control.profit_factor ?? 0)
        ? `Better than without the filter (${number(control.profit_factor)}).`
        : `Worse than without the filter (${number(control.profit_factor)}), so it was dropped.`,
    }] : []),
  ];
  const verdicts = rows.map(row => studyVerdict(row, row.passed));
  const passed = verdicts.filter(verdict => verdict.text === "Passed").length;
  const losing = verdicts.filter(verdict => verdict.text === "Lost money").length;
  return <>
    <div className="signal-now">
      <div className={`signal-now-card ${passed ? "buy" : "late"}`}><span>Has any test passed?</span>
        <strong>{passed ? `${passed} of ${rows.length}` : "No"}</strong>
        <small>{passed ? "These can move to the next stage" : "None of these may place orders"}</small></div>
      <SignalCard label="Tests on old prices" value={rows.length} note={`${losing} lost money`} />
    </div>
    <p className="signal-plain-note">These tests ran on old XM prices, before the shadow trading you see on the Signals page.
      They show what has already been tried, so it isn’t tried again by mistake.</p>
    <SignalTable label="Research tests" rows={rows} rowKey={row => row.name} empty="No test reports found."
      columns={[
        { label: "What was tested", cell: row => row.name },
        { label: "Verdict", cell: row => { const verdict = studyVerdict(row, row.passed);
          return <span className={`perf-verdict ${verdict.tone}`}>{verdict.text}</span>; } },
        { label: "Trades", cell: row => number(row.trades, 0) },
        { label: "Profit factor", cell: row => number(row.factor) },
        { label: "Result", cell: row => row.result, tone: row => row.tone },
        { label: "What it taught us", cell: row => <span className="signal-wrap">{row.lesson}</span> },
      ]} />
    <dl className="perf-terms">
      <div><dt>Profit factor</dt><dd>Money won for each $1 lost. Above 1 is a profit.</dd></div>
      <div><dt>R</dt><dd>The result compared with the amount risked. -1R is one full stop loss, and +2R is twice the risk.</dd></div>
      <div><dt>Profit, not proven</dt><dd>It ended in profit, but did not pass the checks needed before trading.</dd></div>
    </dl>
  </>;
}

function ResearchMarket({ data }: { data: Overview }) {
  const { analysis, tick } = data.live;
  if (!analysis) return <p className="signal-footnote">MT5 did not answer just now. Trying again.</p>;
  const snapshot = analysis.feature_snapshot ?? {};
  const charts = [["H4", "Main trend", "h4_score"], ["H1", "Confirms the trend", "h1_score"], ["M15", "Entry timing", "m15_score"]]
    .map(([chart, role, key]) => ({ chart, role, score: Number(snapshot[key] ?? 0) }));
  const direction = (score: number) => score >= 0.75 ? "Strongly up" : score >= 0.25 ? "Up"
    : score > -0.25 ? "No clear direction" : score > -0.75 ? "Down" : "Strongly down";
  const up = charts.filter(row => row.score >= 0.25).length;
  const down = charts.filter(row => row.score <= -0.25).length;
  const price = tick ? (tick.bid + tick.ask) / 2 : null;
  const rsi = Number(snapshot.m15_rsi);
  const away = (zone: LevelZone) => price == null ? null : price < zone.low ? zone.low - price : price > zone.high ? zone.high - price : 0;
  const zones = [...analysis.levels ?? []].sort((left, right) => Math.abs(away(left) ?? 0) - Math.abs(away(right) ?? 0));
  const { plan } = analysis;
  return <>
    <div className="signal-now">
      <div className={`signal-now-card ${up === 3 ? "buy" : down === 3 ? "sell" : "quiet"}`}><span>Trend</span>
        <strong>{up === 3 ? "All charts point up" : down === 3 ? "All charts point down" : "Charts disagree"}</strong>
        <small>Last closed M15 candle {shortPakistanTime(analysis.timestamp)} PKT</small></div>
      <SignalCard label="Gold price" value={tick ? number(tick.bid) : "—"}
        note={tick ? `Spread $${(tick.ask - tick.bid).toFixed(2)}` : "No live price"} />
      <SignalCard label="Speed (M15 RSI)" value={number(rsi, 0)}
        note={rsi >= 70 ? "High: it may have risen too fast" : rsi <= 30 ? "Low: it may have fallen too fast" : "Normal, between 30 and 70"} />
      <SignalCard label="Normal M15 candle" value={`$${number(snapshot.m15_atr)}`} note="Average size of recent candles" />
    </div>
    <SignalTable label="Direction by chart" rows={charts} rowKey={row => row.chart} empty="No data."
      columns={[
        { label: "Chart", cell: row => row.chart },
        { label: "Used for", cell: row => row.role },
        { label: "Direction", cell: row => direction(row.score), tone: row => pnlTone(Math.abs(row.score) < 0.25 ? 0 : row.score) },
        { label: "Score, -1 to +1", cell: row => `${row.score > 0 ? "+" : ""}${row.score.toFixed(2)}` },
      ]} />

    <h3 className="signal-table-title">Conservative setup</h3>
    {plan ? <p className="signal-plain-note"><strong>{plan.direction} setup.</strong> Entry {number(plan.entry_low)} to{" "}
      {number(plan.entry_high)}, take profit {number(plan.take_profit)}, stop loss {number(plan.stop_loss)}. {sentence(plan.invalidation)}</p>
      : <p className="signal-plain-note"><strong>No setup right now.</strong> It needs all three charts, the spread and the room to
        the target to agree.</p>}
    {!!analysis.blockers?.length && <ul className="perf-reasons">{analysis.blockers.map(blocker =>
      <li key={blocker}>{plainReason(blocker)}</li>)}</ul>}

    <h3 className="signal-table-title">Price levels to watch, nearest first</h3>
    <SignalTable label="Price levels" rows={zones} pageSize={8} empty="No clear levels right now."
      rowKey={zone => `${zone.timeframe}-${zone.side}-${zone.midpoint}`}
      columns={[
        { label: "Level", cell: zone => `${number(zone.low)} – ${number(zone.high)}` },
        { label: "Type", cell: zone => zone.side === "SUPPORT" ? "Support" : "Resistance" },
        { label: "Chart", cell: zone => zone.timeframe },
        { label: "Distance", cell: zone => { const distance = away(zone);
          return distance == null ? "—" : distance === 0 ? "Price is here" : `$${number(Math.abs(distance))} ${distance > 0 ? "above" : "below"}`; } },
        { label: "Touched", cell: zone => `${zone.touches} times` },
        { label: "High volume", cell: zone => zone.volume_confirmed ? "Yes" : muted("No") },
      ]} />
    <p className="signal-footnote">Support is a level where price has stopped falling before. Resistance is where it has stopped
      rising. A level can break at any time.</p>
  </>;
}

function ResearchModel({ data }: { data: Overview }) {
  const report = data.candidate_model?.report;
  const second = data.phase3.candidate_quality;
  if (!report) return <p className="signal-footnote">No AI filter has been trained yet.</p>;
  const sides = report.direction_reports;
  const active = sides.find(side => side.active === true);
  const tested = sides.reduce((sum, side) => sum + Number(side.test_rows ?? 0), 0);
  const drift = second?.folds?.some(fold => fold.feature_drift?.alert);
  const calibration = second?.models?.logistic?.expected_calibration_error;
  return <>
    <p className="signal-plain-note">The AI filter would look at each signal and decide whether to take it. It does not find trades
      by itself.</p>
    <div className="signal-now">
      <div className={`signal-now-card ${report.promoted ? "buy" : "late"}`}><span>Is it used for trading?</span>
        <strong>{report.promoted ? "Yes" : "No"}</strong>
        <small>{report.backtest_gate_passed ? "It passed its final test" : "It did not pass its final test"}</small></div>
      <SignalCard label="Trades it accepted in the test" value={`${number(report.accepted_test_trades, 0)} of ${number(tested, 0)}`}
        note={report.accepted_test_trades ? undefined : "It was not confident enough to take any"} />
      <SignalCard label="Skill score" value={number(active?.roc_auc)} note="0.5 is guessing, 1 is perfect" />
      <SignalCard label="Signals it learned from" value={number(report.total_candidates, 0)} note="Very few for this kind of AI" />
    </div>
    <SignalTable label="AI filter by side" rows={sides} rowKey={side => String(side.direction)} empty="No results."
      columns={[
        { label: "Side", cell: side => <SideTag side={String(side.direction)} /> },
        { label: "Signals", cell: side => number(side.candidates, 0) },
        { label: "Kept for the test", cell: side => countCell(Number(side.test_rows ?? 0)) },
        { label: "Skill score", cell: side => number(side.roc_auc) },
        { label: "Status", cell: side => side.active ? "Tested" : "Not enough signals to test" },
      ]} />
    <h3 className="signal-table-title">Why it is not used</h3>
    <ul className="perf-reasons">{report.blockers.map(blocker => <li key={blocker}>{plainReason(blocker)}</li>)}</ul>
    {second && <>
      <h3 className="signal-table-title">Second version</h3>
      <p className="signal-plain-note">Result: <strong>{second.status.toLowerCase().replaceAll("_", " ")}</strong>.
        {typeof calibration === "number" && ` On average, its confidence was wrong by ${number(calibration * 100, 0)} percentage points.`}
        {drift && " The market has also changed since it learned, so it would need new training before any use."}</p>
    </>}
  </>;
}

function ResearchSimulations({ data }: { data: Overview }) {
  const virtual = data.experimental_virtual_observations;
  const basket = data.basket_scalper;
  const portfolio = data.phase3.paper.account;
  const strategies = Object.entries(virtual?.by_strategy ?? {}).map(([id, row]) => ({ ...row, id }))
    .sort((left, right) => right.total_r - left.total_r);
  const outcomes: Record<string, string> = { STOP: "Stop loss hit", TARGET: "Take profit hit", TIME_EXIT: "Closed on time" };
  return <>
    <p className="signal-plain-note">Small side tests that never place orders. The shadow trades on the Signals page are more
      detailed, so use those to judge a strategy.</p>

    <h3 className="signal-table-title">Quick check of each strategy</h3>
    <div className="signal-now">
      <SignalCard label="Total result" value={signedR(virtual?.realized_r)} tone={pnlTone(virtual?.realized_r)}
        note={`${number(virtual?.closed, 0)} closed, ${number(virtual?.open, 0)} open`} />
    </div>
    <SignalTable label="Quick check by strategy" rows={strategies} rowKey={row => row.id} pageSize={10} empty="No results yet."
      columns={[
        { label: "Strategy", cell: row => signalStrategyName(row.id) },
        { label: "Trades", cell: row => row.trades },
        { label: "Won", cell: row => row.win_rate == null ? "—" : `${number(row.win_rate * 100, 0)}%` },
        { label: "Result", cell: row => signedR(row.total_r), tone: row => pnlTone(row.total_r) },
      ]} />
    <p className="signal-footnote">It checks the price about once a minute, so it can miss exact entries and exits. -1R is one full
      stop loss.{strategies.length > 0 && Math.max(...strategies.map(row => row.trades)) < MIN_TRADES
        ? " Every strategy here has too few trades to judge." : ""}</p>

    <h3 className="signal-table-title">First strategy, followed live</h3>
    <SignalTable label="First strategy live results" rows={data.shadow.recent} pageSize={10} empty="No signals recorded yet."
      rowKey={row => String(row.candidate_id)}
      columns={[
        { label: "Signal (PKT)", cell: row => shortPakistanTime(String(row.signal_time)) },
        { label: "Side", cell: row => <SideTag side={String(row.direction)} /> },
        { label: "Price", cell: row => number(row.signal_bid) },
        { label: "Ended by", cell: row => row.result_r == null ? "Still open" : outcomes[String(row.outcome)] ?? strategyLabel(String(row.outcome).toLowerCase()) },
        { label: "Result", cell: row => signedR(row.result_r), tone: row => pnlTone(typeof row.result_r === "number" ? row.result_r : null) },
      ]} />
    <p className="signal-footnote">The latest {data.shadow.recent.length} of {number(data.shadow.total, 0)} recorded signals.</p>

    <h3 className="signal-table-title">Switched-off simulators</h3>
    <SignalTable label="Simulators" rowKey={row => row.name} empty="None."
      rows={[
        { name: "Basket scalper", about: `Opens up to ${basket.rules.maximum_legs} small trades together`, on: basket.runtime_active,
          trades: basket.closed_baskets, pnl: basket.realized_pnl, last: basket.last_cycle_at },
        { name: "Virtual portfolio", about: `Starts with $${number(portfolio.initial_balance, 0)} of pretend money`, on: data.phase3.auto_paper_enabled,
          trades: portfolio.closed_trades, pnl: Number((portfolio.balance - portfolio.initial_balance).toFixed(2)), last: null },
      ]}
      columns={[
        { label: "Simulator", cell: row => row.name },
        { label: "What it does", cell: row => <span className="signal-wrap">{row.about}</span> },
        { label: "Status", cell: row => row.on ? "Running" : muted("Off") },
        { label: "Closed", cell: row => countCell(row.trades) },
        { label: "P/L", cell: row => signedMoney(row.trades ? row.pnl : null), tone: row => pnlTone(row.trades ? row.pnl : null) },
        { label: "Last ran (PKT)", cell: row => row.last ? shortPakistanTime(row.last) : "—" },
      ]} />
  </>;
}

const researchTabs = [
  ["learned", "What we learned"], ["market", "Market now"], ["model", "AI filter"], ["simulations", "Simulations"],
] as const;

function ResearchPage({ data, loading }: { data: Overview | null; loading: boolean }) {
  const [tab, setTab] = useState<typeof researchTabs[number][0]>("learned");
  return <article className="panel tab-panel">
    <nav className="signal-tabs" aria-label="Research sections">{researchTabs.map(([id, label]) =>
      <button type="button" key={id} className={tab === id ? "active" : ""} aria-current={tab === id ? "page" : undefined}
        onClick={() => setTab(id)}>{label}</button>)}</nav>
    {!data ? <p className="signal-footnote">{loading ? "Loading research…" : "Research data is unavailable."}</p>
      : tab === "learned" ? <ResearchSummary data={data} />
      : tab === "market" ? <ResearchMarket data={data} />
      : tab === "model" ? <ResearchModel data={data} />
      : <ResearchSimulations data={data} />}
  </article>;
}

function MicroResultCards({ result }: { result: Overview["micro_scalper"]["performance"] }) {
  return <div className="signal-now">
    <SignalCard label="Result" value={signedMoney(result.net_profit)} tone={pnlTone(result.net_profit)}
      note={`${result.trades} trades, ${signedMoney(result.expectancy)} each on average`} />
    <SignalCard label="Won" value={percent(result.wins, result.trades)}
      note={`Average win ${signedMoney(result.average_win)}, average loss ${signedMoney(result.average_loss)}`} />
    <SignalCard label="Profit factor" value={number(result.profit_factor)} note="Above 1 is a profit" />
    <SignalCard label="Biggest drop" value={lossAmount(result.maximum_drawdown)}
      note={result.all_stops_attached ? "Every trade had a stop loss" : "Some trades had no stop loss"} />
  </div>;
}

const microMethods: Record<string, { name: string; about: string }> = {
  ORIGINAL: { name: "Original tick momentum", about: "It follows the direction of the last few price ticks." },
  REVERSED: { name: "Reverse tick execution", about: "It does the opposite of the tick signal: a BUY signal opens a SELL, and a SELL signal opens a BUY." },
  CONFIRMED_BUY_V2: { name: "Confirmed BUY momentum v2", about: "It only buys, and only when the last one-minute candle agrees." },
  RSI_REVERSAL: { name: "RSI reversal", about: "It trades a turn back from a high or low RSI. It shares this status record with the Micro Scalper." },
};

function MicroNow({ micro, busy, onToggle }: {
  micro: Overview["micro_scalper"]; busy: boolean; onToggle: (side: "BUY" | "SELL") => void;
}) {
  const { runtime } = micro;
  const running = micro.runtime_active;
  const method = microMethods[runtime?.execution_strategy ?? ""];
  const prediction = running ? runtime?.next_m1_prediction : null;
  const enabled = { BUY: Boolean(runtime?.buy_execution_enabled), SELL: Boolean(runtime?.sell_execution_enabled) };
  const overridden = runtime?.configured_buy_execution_enabled !== runtime?.buy_execution_enabled
    || runtime?.configured_sell_execution_enabled !== runtime?.sell_execution_enabled;
  return <>
    <div className="signal-now">
      <div className={`signal-now-card ${running ? "buy" : "quiet"}`}><span>Micro Scalper</span>
        <strong>{running ? "Running" : "Switched off"}</strong>
        <small>Last active {shortPakistanTime(micro.last_update)} PKT</small></div>
      <SignalCard label={running ? "Method in use" : "Method last used"} value={method?.name ?? "Not recorded"}
        note={!running && runtime?.last_status === "ERROR" ? "It ended with an error" : undefined} />
      {runtime?.profit_target_usd != null && <SignalCard label="Target and stop"
        value={`$${number(runtime.profit_target_usd)} / $${number(runtime.emergency_stop_usd)}`}
        note="Take profit and stop loss, set at XM for each 0.01-lot trade" />}
    </div>
    {method && <p className="signal-plain-note">{method.about}</p>}
    {!running && runtime?.last_status === "ERROR" && runtime.last_reason && <p className="signal-footnote">Last error:{" "}
      {runtime.last_reason.includes("M5 data is stale") ? "prices had stopped updating, usually because the market was closed."
        : runtime.last_reason}</p>}

    <h3 className="signal-table-title">New trades allowed</h3>
    <div className="micro-switches">{(["BUY", "SELL"] as const).map(side =>
      <button type="button" key={side} className={`direction-control ${side.toLowerCase()} ${enabled[side] ? "enabled" : "paused"}`}
        disabled={busy || !running} aria-pressed={enabled[side]} onClick={() => onToggle(side)}>
        {side === "BUY" ? <TrendingUp size={16} /> : <TrendingDown size={16} />} {side} trades: {enabled[side] ? "on" : "off"}
      </button>)}</div>
    <p className="signal-footnote">{running
      ? "These switches only control new Micro Scalper trades on the demo account. Open trades and their stop losses are not touched."
      : "The switches work only while the Micro Scalper is running. They do not affect your other strategies."}
      {running && overridden && " They are set to something different from your saved settings."}</p>

    {prediction && <>
      <h3 className="signal-table-title">Guess for the next one-minute candle</h3>
      <div className="signal-now">
        <SignalCard label="Guess" value={prediction.prediction === "NEUTRAL" ? "No clear direction" : prediction.prediction}
          note={`For the candle closing ${shortPakistanTime(prediction.target_available_at)} PKT`} />
        {(["BUY", "NEUTRAL", "SELL"] as const).map(side => <SignalCard key={side}
          label={side === "NEUTRAL" ? "Neither" : side} value={`${number(prediction.probabilities[side] * 100, 0)}%`} />)}
      </div>
      <p className="signal-footnote">A simple estimate for watching only. The percentages are not tested chances of winning, and
        it never opens a trade.</p>
    </>}
  </>;
}

function MicroResults({ micro }: { micro: Overview["micro_scalper"] }) {
  const methods = Object.entries(micro.by_execution_strategy ?? {}).sort(([, left], [, right]) => right.trades - left.trades);
  const groups = [
    ...methods.map(([id, row]) => ({ ...row, name: strategyLabel(id) })),
    ...(["BUY", "SELL"] as const).map(side => ({ ...micro.by_direction[side], name: `All ${side} trades` })),
  ];
  const result = micro.performance;
  return <>
    <p className="signal-plain-note">Real demo trades confirmed by XM, at 0.01 lot.
      {micro.recent_trades[0] && ` The latest closed ${shortPakistanTime(micro.recent_trades[0].closed_at)} PKT.`}</p>
    <MicroResultCards result={result} />
    <SignalTable label="Micro Scalper results" rows={groups} rowKey={row => row.name} empty="No trades."
      columns={[
        { label: "Group", cell: row => row.name },
        { label: "Trades", cell: row => countCell(row.trades) },
        { label: "Won", cell: row => percent(row.wins, row.trades) },
        { label: "P/L", cell: row => signedMoney(row.net_profit), tone: row => pnlTone(row.net_profit) },
        { label: "Average trade", cell: row => signedMoney(row.expectancy), tone: row => pnlTone(row.expectancy) },
        { label: "Profit factor", cell: row => row.profit_factor == null ? muted(row.wins ? "No losses" : "—") : number(row.profit_factor) },
        { label: "Biggest drop", cell: row => lossAmount(row.maximum_drawdown) },
      ]} />
    {result.net_profit < 0 && result.wins > result.losses && <p className="signal-footnote">It won more often than it lost, but
      still lost money, because the average loss was bigger than the average win.</p>}
    <h3 className="signal-table-title">Latest trades</h3>
    <SignalTable label="Latest Micro Scalper trades" rows={micro.recent_trades} rowKey={row => String(row.position_id)}
      pageSize={10} empty="No trades."
      columns={[
        { label: "Closed (PKT)", cell: row => shortPakistanTime(row.closed_at) },
        { label: "Side", cell: row => <SideTag side={row.direction} /> },
        { label: "Method", cell: row => strategyLabel(row.strategy ?? "tick_pressure_micro_scalper") },
        { label: "Entry", cell: row => number(row.actual_entry) },
        { label: "Exit", cell: row => number(row.actual_exit) },
        { label: "Ended by", cell: row => row.exit_reason.toLowerCase().replaceAll("_", " ") },
        { label: "P/L", cell: row => signedMoney(row.net_profit), tone: row => pnlTone(row.net_profit) },
      ]} />
    <p className="signal-footnote">On average a trade lasted {number((result.average_holding_seconds ?? 0) / 60, 0)} minutes and paid{" "}
      {signedMoney(-(result.total_commission + result.total_swap + result.total_fee))} in fees. The broker’s spread is already
      inside each result.</p>
  </>;
}

function MicroPractice({ micro, sensitivity }: {
  micro: Overview["micro_scalper"]; sensitivity: Overview["micro_scalper_sensitivity"];
}) {
  const holdout = sensitivity?.selected_holdout?.performance;
  const status: Record<string, string> = { QUALIFIED: "Passed every rule", EXPIRED: "Expired", REJECTED: "Turned down" };
  return <>
    <p className="signal-plain-note">Signals from the fast strategies, recorded for practice only. They cannot place orders, and
      nothing new is added while the Micro Scalper is switched off. Their results are on the Performance tab, under Older tests.</p>
    <h3 className="signal-table-title">Latest practice signals</h3>
    <SignalTable label="Latest practice signals" rows={micro.shadow_candidates} rowKey={row => row.candidate_id} pageSize={12}
      empty="No practice signals recorded."
      columns={[
        { label: "Strategy", cell: row => fastStrategyName(row.strategy) },
        { label: "Side", cell: row => <SideTag side={row.direction} /> },
        { label: "Signal (PKT)", cell: row => shortPakistanTime(row.created_at) },
        { label: "Entry", cell: row => number(row.entry) },
        { label: "Take profit", cell: row => number(row.target) },
        { label: "Stop loss", cell: row => number(row.stop) },
        { label: "Status", cell: row => status[row.status] ?? sentence(row.status.toLowerCase().replaceAll("_", " ")).slice(0, -1) },
        { label: "Why", cell: row => <span className="signal-wrap">{sentence(row.reason)}</span> },
      ]} />
    {micro.strategy_counts.length > 0 && <>
      <h3 className="signal-table-title">Signals checked today</h3>
      <SignalTable label="Signals checked today" rows={micro.strategy_counts} rowKey={row => row.strategy} empty="None."
        columns={[
          { label: "Strategy", cell: row => fastStrategyName(row.strategy) },
          { label: "Checked", cell: row => number(row.evaluated, 0) },
          { label: "Passed", cell: row => countCell(row.qualified) },
          { label: "Turned down", cell: row => countCell(row.rejected) },
          { label: "Repeats", cell: row => countCell(row.duplicate) },
          { label: "Blocked by an open trade", cell: row => countCell(row.blocked_by_position) },
        ]} />
    </>}
    {micro.strategy_rejections.length + micro.today_skip_counts.length > 0 && <>
      <h3 className="signal-table-title">Why signals were turned down</h3>
      <SignalTable label="Why signals were turned down" pageSize={10} rowKey={row => row.key} empty="None."
        rows={[
          ...micro.strategy_rejections.map(row => ({ key: `${row.strategy}-${row.reason}`, name: fastStrategyName(row.strategy), reason: row.reason, count: row.count })),
          ...micro.today_skip_counts.map(row => ({ key: `skip-${row.reason}-${row.direction}`, name: `Micro Scalper ${row.direction}`, reason: row.reason, count: row.count })),
        ]}
        columns={[
          { label: "Strategy", cell: row => row.name },
          { label: "Times", cell: row => number(row.count, 0) },
          { label: "Reason", cell: row => <span className="signal-wrap">{sentence(row.reason)}</span> },
        ]} />
    </>}
    {holdout && <>
      <h3 className="signal-table-title">Settings test</h3>
      <p className="signal-plain-note">The best settings from one set of prices were tried on newer prices. They{" "}
        {holdout.net_profit > 0 ? "made" : "lost"} <strong>${number(Math.abs(holdout.net_profit))}</strong> in {holdout.trades} trades
        {holdout.trades < MIN_TRADES && ", which is too few to judge"}.</p>
    </>}
  </>;
}

const registryStatus: Record<string, { name: string; tone: string }> = {
  ACTIVE_XM_DEMO: { name: "Can place demo orders", tone: "good" },
  AVAILABLE: { name: "Ready, not chosen", tone: "quiet" },
  MONITORING: { name: "Practice only", tone: "quiet" },
  DISABLED: { name: "Off", tone: "quiet" },
};

function StrategyRegistry({ data }: { data: Overview }) {
  const [filter, setFilter] = useState("all");
  const { micro_scalper: micro } = data;
  const order = Object.keys(registryStatus);
  const rows = [...data.strategy_registry]
    .filter(row => filter === "all" || (filter === "demo" ? row.can_execute : !row.can_execute))
    .sort((left, right) => order.indexOf(left.status) - order.indexOf(right.status));
  const demoModes: Record<string, string> = {
    multi_strategy_demo: "Multi-strategy demo mode", shadow_profit_portfolio: "One-trade demo mode",
  };
  const allowed = data.demo_execution.strategies ?? [];
  const limits = data.demo_execution.multi_strategy;
  const following = data.strategy_registry.some(row => row.can_execute && row.id in demoModes);
  const names = allowed.map(signalStrategyName).join(", ");
  const off = limits?.switched_off ?? [];
  return <>
    <p className="signal-plain-note">Every strategy built into the bot. <strong>{following && data.demo_execution.portfolio
      ? `XM demo follows the portfolio, one trade at a time, from ${names || "any of the main ones"}.`
      : following && allowed.length
      ? `${allowed.length} are connected to XM demo: ${names}.` : "None are connected to XM demo right now."}</strong>
      {following && off.length > 0 && ` Switched off for new trades: ${off.map(signalStrategyName).join(", ")}.`} The others
      only practise.</p>
    <SignalPicker label="Show" value={filter} onChange={setFilter} groups={[{ name: "Strategies", options: [
      { id: "all", name: `All ${data.strategy_registry.length}` }, { id: "demo", name: "Can place demo orders" },
      { id: "practice", name: "Cannot place orders" },
    ] }]} />
    <SignalTable key={filter} label="All strategies" rows={rows} rowKey={row => row.id} pageSize={15} empty="None."
      columns={[
        { label: "Strategy", cell: row => demoModes[row.id] ?? row.label },
        { label: "Status", cell: row => <span className={`perf-verdict ${registryStatus[row.status]?.tone ?? "quiet"}`}>
          {registryStatus[row.status]?.name ?? row.status}</span> },
        ...(data.demo_execution.portfolio ? [{ label: "XM demo", cell: (row: typeof rows[number]) => row.id === "shadow_profit_portfolio"
          ? <span className="perf-verdict good">XM DEMO VIA PORTFOLIO</span> : <DemoRoute data={data} strategy={row.id} /> }] : []),
        { label: "Chart", cell: row => row.timeframe },
        { label: "What it does", cell: row => <span className="signal-wrap">{row.id === "multi_strategy_demo" && limits
          ? `Up to ${limits.per_strategy} open trades each and ${limits.total} in total, from ${names}.`
          : row.id === "shadow_profit_portfolio" ? "Follows one shadow trade at a time across its allowed strategies."
          : sentence(row.description)}</span> },
        { label: "Recorded result", cell: row => {
          const source = row.can_execute ? micro.by_execution_strategy : micro.shadow_performance;
          const result = row.performance_key ? source?.[row.performance_key] : undefined;
          return result ? <><span className={pnlTone(result.net_profit)}>{signedMoney(result.net_profit)}</span>{" "}
            <small>{number(result.trades, 0)} {row.can_execute ? "demo" : "practice"} trades</small></> : muted("—");
        } },
      ]} />
    <p className="signal-footnote">A demo order also needs Algo Trading to be on in MT5, and every risk check to pass. For your
      main strategies’ results, see the Performance tab.</p>
  </>;
}

const microTabs = [
  ["now", "Now"], ["results", "Results"], ["practice", "Practice signals"], ["registry", "All strategies"],
] as const;

function MicroScalperPage({ data, loading, busy, onToggle }: {
  data: Overview | null; loading: boolean; busy: boolean; onToggle: (side: "BUY" | "SELL") => void;
}) {
  const [tab, setTab] = useState<typeof microTabs[number][0]>("now");
  return <article className="panel tab-panel">
    <nav className="signal-tabs" aria-label="Micro Scalper sections">{microTabs.map(([id, label]) =>
      <button type="button" key={id} className={tab === id ? "active" : ""} aria-current={tab === id ? "page" : undefined}
        onClick={() => setTab(id)}>{label}</button>)}</nav>
    {!data ? <p className="signal-footnote">{loading ? "Loading…" : "Micro Scalper data is unavailable."}</p>
      : tab === "now" ? <MicroNow micro={data.micro_scalper} busy={busy} onToggle={onToggle} />
      : tab === "results" ? <MicroResults micro={data.micro_scalper} />
      : tab === "practice" ? <MicroPractice micro={data.micro_scalper} sensitivity={data.micro_scalper_sensitivity} />
      : <StrategyRegistry data={data} />}
  </article>;
}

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

function Metric({ label, value, note, tone = "neutral" }: { label: string; value: string; note?: string; tone?: "positive" | "negative" | "neutral" }) {
  return (
    <div className={`metric ${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
      {note && <small>{note}</small>}
    </div>
  );
}

export default function Dashboard() {
  const [data, setData] = useState<Overview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [now, setNow] = useState(() => Date.now());
  const [alertsEnabled, setAlertsEnabled] = useState(false);
  const [directionControlBusy, setDirectionControlBusy] = useState(false);
  const [demoSwitchBusy, setDemoSwitchBusy] = useState(false);
  const [activeView, setActiveView] = useState<DashboardView>("overview");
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

  const load = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/overview`, { cache: "no-store" });
      if (!response.ok) throw new Error(`API returned ${response.status}`);
      setData((await response.json()) as Overview);
      setError(null);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Dashboard API is unavailable");
    } finally {
      setLoading(false);
    }
  }, []);

  const toggleExecutionDirection = useCallback(async (side: "BUY" | "SELL") => {
    const runtime = data?.micro_scalper.runtime;
    if (!runtime || directionControlBusy) return;
    const currentlyEnabled = side === "BUY"
      ? Boolean(runtime.buy_execution_enabled)
      : Boolean(runtime.sell_execution_enabled);
    const nextEnabled = !currentlyEnabled;
    if (nextEnabled) {
      const confirmed = window.confirm(
        `Enable automatic ${side} entries on the verified XM DEMO account? ` +
        "Existing spread, M1, duplicate and broker-stop protections remain mandatory.",
      );
      if (!confirmed) return;
    }
    setDirectionControlBusy(true);
    try {
      const response = await fetch(`${API}/api/micro-scalper/direction-control`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          buy_enabled: side === "BUY" ? nextEnabled : Boolean(runtime.buy_execution_enabled),
          sell_enabled: side === "SELL" ? nextEnabled : Boolean(runtime.sell_execution_enabled),
          confirm_demo_only: true,
        }),
      });
      const payload = await response.json() as { detail?: string };
      if (!response.ok) throw new Error(payload.detail ?? `API returned ${response.status}`);
      setToast({
        title: `${side} entries ${nextEnabled ? "enabled" : "paused"}`,
        body: "XM demo direction control updated. No order was submitted by this action.",
        tone: nextEnabled ? "good" : "hold",
      });
      await load();
    } catch (reason) {
      setToast({
        title: "Direction control failed",
        body: reason instanceof Error ? reason.message : "The local API rejected the update.",
        tone: "hold",
      });
    } finally {
      setDirectionControlBusy(false);
    }
  }, [data, directionControlBusy, load]);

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
        title: `${strategies[0] === "shadow_portfolio" ? "Portfolio on demo"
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
    if (!autoRefresh) return;
    const interval = window.setInterval(load, 5_000);
    return () => window.clearInterval(interval);
  }, [autoRefresh, load]);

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
  const tick = data?.live.tick;
  const spread = tick ? tick.ask - tick.bid : null;
  const decisionTone = analysis?.decision === "BUY" ? "buy" : analysis?.decision === "SELL" ? "sell" : "wait";
  const modelReport = data?.candidate_model?.report;
  const h4Score = Number(analysis?.feature_snapshot?.h4_score ?? 0);
  const h1Score = Number(analysis?.feature_snapshot?.h1_score ?? 0);
  const m15Score = Number(analysis?.feature_snapshot?.m15_score ?? 0);
  const aligned = Math.sign(h4Score) !== 0 && Math.sign(h4Score) === Math.sign(h1Score) && Math.sign(h1Score) === Math.sign(m15Score);
  const utcHour = new Date(now).getUTCHours();
  const session = utcHour >= 12 && utcHour < 16 ? "London / New York overlap" : utcHour >= 7 && utcHour < 16 ? "London session" : utcHour >= 12 && utcHour < 21 ? "New York session" : "Asia / off-peak";
  const marketEntryPrice = analysis?.plan?.direction === "BUY" ? tick?.ask : tick?.bid;
  const marketOutsideEntryZone = analysis?.plan && typeof marketEntryPrice === "number" &&
    Number.isFinite(marketEntryPrice) &&
    (marketEntryPrice < analysis.plan.entry_low || marketEntryPrice > analysis.plan.entry_high);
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
  const emaJournal = data?.ema_wick_shadow;
  const conservativeDirection = analysis?.decision === "BUY" || analysis?.decision === "SELL"
    ? analysis.decision
    : null;
  const conservativePlan = conservativeDirection && analysis?.plan ? analysis.plan : null;
  const conservativeEntryAvailable = Boolean(
    conservativePlan &&
    data?.live.demo_verified &&
    data?.live.quote_clock?.valid &&
    typeof marketEntryPrice === "number" &&
    Number.isFinite(marketEntryPrice) &&
    !marketOutsideEntryZone,
  );
  const phase1Shadow = data?.phase1_shadow;
  const currentPhase1Shadow = phase1Shadow?.current;
  const hedging = data?.hedging_v1_shadow;
  const hedgingMonitor = hedging?.shadow.monitor;
  const hedgingCheckLabels = {
    NO_OPEN_POSITIONS: "No open positions for the monitored symbol",
    REJECTED: "No hedge qualified",
    SHADOW_QUALIFIED: "Shadow hedge qualified",
    ERROR: "Shadow monitor check failed",
  };
  let hedgingCheckHeading = "Waiting for the first shadow check";
  let hedgingCheckDetail: string | null | undefined;
  const hedgingCheckOverdue = hedgingMonitor && !(now <= Date.parse(hedgingMonitor.valid_until));
  if (error) {
    hedgingCheckHeading = "Dashboard API unavailable";
  } else if (hedgingCheckOverdue) {
    hedgingCheckHeading = "No recent shadow monitor check";
  } else if (hedgingMonitor) {
    hedgingCheckHeading = hedgingCheckLabels[hedgingMonitor.status];
    hedgingCheckDetail = hedgingMonitor.detail;
  }

  const testSetupSound = useCallback(async () => {
    const played = await playSetupSound(true);
    setToast({
      title: played ? "Setup sound test" : "Sound test unavailable",
      body: played
        ? "You should hear two tones now. This is the sound used for setup-alert testing."
        : "Check Chrome site audio permission and the Windows volume mixer.",
      tone: played ? "good" : "hold",
    });
  }, [playSetupSound]);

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

  return (
    <main className={`dashboard-view-${activeView}`}>
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><span /></div>
          <div>
            <p>AURUM INTELLIGENCE</p>
            <h1>GoldBot Demo & Research Console</h1>
          </div>
        </div>
        <div className="header-actions">
          <div className="live-pill"><StatusDot ok={Boolean(data?.live.connected)} /> MT5 LIVE</div>
          <div className="mode-pill"><ShieldCheck size={15} /> XM DEMO + SHADOW</div>
          <button className={`alert-toggle ${alertsEnabled ? "enabled" : ""}`} onClick={toggleAlerts} aria-label={alertsEnabled ? "Disable approved setup notifications" : "Enable approved setup notifications"} title={alertsEnabled ? "Approved setup alerts are on" : "Enable approved setup alerts"}>
            {alertsEnabled ? <Bell size={16} /> : <BellOff size={16} />}
            <span>{alertsEnabled ? "SETUP SOUND ON" : "ALERTS OFF"}</span>
          </button>
          <button className="alert-toggle" onClick={testSetupSound} aria-label="Play setup sound test" title="Play setup sound test">
            <Volume2 size={16} />
            <span>TEST SOUND</span>
          </button>
          <button className={`refresh ${autoRefresh ? "auto-on" : ""}`} onClick={() => setAutoRefresh((value) => !value)} aria-label={autoRefresh ? "Pause automatic refresh" : "Resume automatic refresh"}>
            {autoRefresh ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <button className="refresh" onClick={load} aria-label="Refresh dashboard">
            <RefreshCw size={17} className={loading ? "spin" : ""} />
          </button>
        </div>
      </header>

      <nav className="workspace-nav" aria-label="Dashboard workspace">
        {([
          ["overview", "Overview"],
          ["portfolio", "Portfolio"],
          ["chart", "Chart"],
          ["signals", "Signals"],
          ["scalper", "Micro Scalper"],
          ["performance", "Performance"],
          ["research", "Research"],
          ["journal", "Journal"],
          ["hedging", "Hedging V1"],
          ["safety", "Risk & Safety"],
          ["help", "Help"],
        ] as const).map(([view, label]) => (
          <button
            className={activeView === view ? "active" : ""}
            key={view}
            onClick={() => setActiveView(view)}
            type="button"
          >
            {label}
          </button>
        ))}
      </nav>

      <section className="view-intro" aria-live="polite">
        <div><span className="eyebrow">CURRENT WORKSPACE</span><h2>{VIEW_GUIDE[activeView].title}</h2></div>
        <p>{VIEW_GUIDE[activeView].description}</p>
      </section>

      {toast && (
        <div className={`signal-toast ${toast.tone}`} role="status" aria-live="polite">
          <span>{toast.tone === "good" ? <Bell size={17} /> : <AlertTriangle size={17} />}</span>
          <div><strong>{toast.title}</strong><small>{toast.body}</small></div>
          <button onClick={() => setToast(null)} aria-label="Dismiss notification"><XCircle size={15} /></button>
        </div>
      )}

      <div className="view-section view-overview view-chart">
        <LiveChart api={API} signals={data?.experimental_signals?.current ?? []} />
      </div>
      <section className="view-section view-research clean-signals-page">
        <ResearchPage data={data} loading={loading} />
      </section>

      <section className="command-strip view-section view-overview view-safety">
        <div className="command-primary"><ShieldCheck size={17} /><div><strong>DEMO SAFETY ENFORCED</strong><span>Virtual funds · No manual order endpoint</span></div></div>
        <div className="command-cell"><span>Market session</span><strong>{session}</strong></div>
        <div className="command-cell"><span>Quote freshness</span><strong className={data?.live.quote_clock?.valid ? "fresh" : "stale"}>{data?.live.quote_clock?.adjusted_age_seconds === null || data?.live.quote_clock?.adjusted_age_seconds === undefined ? "—" : `${Math.max(0, Math.round(data.live.quote_clock.adjusted_age_seconds))}s ago`}</strong></div>
        <div className="command-cell"><span>Signal refresh</span><strong>{autoRefresh ? "5 seconds" : "Paused"}</strong></div>
        <div className="orders-lock"><Ban size={14} /> MANUAL ORDERS LOCKED</div>
      </section>

      <section className="safety-banner view-section view-overview view-safety">
        <div><ShieldCheck size={18} /><strong>DEMO RESEARCH ENVIRONMENT</strong></div>
        <p>Dashboard controls can allow or pause demo directions, but cannot submit manual orders. Research scores are not calibrated probabilities.</p>
        <span>Orders unavailable</span>
      </section>

      {error && (
        <div className="error-banner"><AlertTriangle size={18} /> {error}. Start the local API on port 8000.</div>
      )}

      <section className="view-section view-signals clean-signals-page">
        <SignalsPage data={data} candidates={experimentalCandidates} developing={developingExperimentalCandidates}
          signalCheckedAt={hedgingMonitor?.checked_at} loading={loading} unavailable={Boolean(error)} now={now} switches={demoSwitches}
          breakout={emaJournal && "tracks" in emaJournal
            ? emaJournal.tracks.find(track => track.timeframe === "M5")?.state.breakout : undefined}
          conservative={<>
        <article className={`panel signal-command ${conservativeDirection ? conservativeDirection.toLowerCase() : "no-trade"}`}>
          <div className="signal-command-head">
            <div>
              <span className="eyebrow">CONSERVATIVE SIGNAL · PHASE 1</span>
              <h2>{conservativeDirection
                ? conservativeEntryAvailable
                  ? `${conservativeDirection} — VALID NOW`
                  : `${conservativeDirection} SETUP — WAIT FOR ENTRY`
                : "NO QUALIFIED PHASE 1 SETUP"}</h2>
              <p>{conservativeDirection
                ? conservativeEntryAvailable
                  ? "All conservative gates pass and the fresh broker quote is inside the entry zone."
                  : "The setup is qualified, but the current broker price is not available inside its entry zone."
                : analysis?.blockers?.at(0) ?? analysis?.reasons?.at(0) ?? "Waiting for a fully qualified closed-candle setup."}</p>
            </div>
            <div className={`signal-command-badge ${conservativeDirection?.toLowerCase() ?? "wait"}`}>
              {conservativeDirection === "BUY" ? <TrendingUp size={22} /> : conservativeDirection === "SELL" ? <TrendingDown size={22} /> : <Clock3 size={22} />}
              <strong>{conservativeEntryAvailable ? "VALID NOW" : conservativeDirection ? "WAIT ENTRY" : "WAIT"}</strong>
              <small>{analysis?.regime?.replaceAll("_", " ") ?? "AWAITING DATA"}</small>
            </div>
          </div>
          {conservativePlan ? (
            <>
              <div className="exact-signal-prices">
                <Metric label="Entry zone" value={`${number(conservativePlan.entry_low)} – ${number(conservativePlan.entry_high)}`} />
                <Metric label="Stop loss" value={number(conservativePlan.stop_loss)} />
                <Metric label="Take profit" value={number(conservativePlan.take_profit)} />
                <Metric label="Reward / risk" value={`${number(conservativePlan.reward_risk, 2)}R`} />
              </div>
              {conservativeEntryAvailable ? (
                <div className="entry-now-status valid"><CheckCircle2 size={18} /><div><strong>VALID DEMO TRADE SETUP — ENTRY AVAILABLE NOW</strong><span>The live broker price is inside the entry zone. Use the displayed stop-loss and take-profit; this is not a profit guarantee.</span></div></div>
              ) : (
                <div className="entry-now-status blocked"><Ban size={18} /><div><strong>DO NOT PLACE NOW</strong><span>{!data?.live.quote_clock?.valid ? "The broker quote is stale or unavailable." : "The current price is outside the entry zone. Wait for price to return; do not chase the move."}</span></div></div>
              )}
              <div className="signal-invalidation"><AlertTriangle size={15} /><span>Invalidation: {conservativePlan.invalidation}</span></div>
            </>
          ) : (
            <div className="no-signal-guidance"><Ban size={16} /><span>Do not treat WAIT, WATCH or DEVELOPING observations as entry signals. Exact entry, SL and TP appear here only after qualification.</span></div>
          )}
          <div className="signal-timestamp"><Radio size={13} /> Last conservative assessment: {pakistanDateTime(analysis?.timestamp)}</div>
        </article>

        <article className="panel phase1-shadow-card">
          <div className="panel-head">
            <div><span className="eyebrow">PHASE 1 · VIRTUAL SHADOW RECORD</span><h2>Entry and outcome tracking</h2></div>
            <span className="qualified-total">{currentPhase1Shadow?.status?.replaceAll("_", " ") ?? "WAITING FOR SIGNAL"}</span>
          </div>
          <div className="experimental-warning"><Ban size={14} /> Simulated observation only · never an XM order</div>
          <div className="phase1-shadow-metrics">
            <Metric label="Today’s signals" value={number(phase1Shadow?.today_total, 0)} />
            <Metric label="Waiting for entry" value={number(phase1Shadow?.waiting, 0)} />
            <Metric label="Virtual open" value={number(phase1Shadow?.open, 0)} />
            <Metric label="Completed" value={number(phase1Shadow?.closed, 0)} />
            <Metric label="Missed target" value={number(phase1Shadow?.missed, 0)} />
            <Metric label="Net simulated P/L" value={signedMoney(phase1Shadow?.performance.net_profit)} />
          </div>
          {currentPhase1Shadow ? (
            <div className="phase1-shadow-current">
              <div className="signal-detail-line"><strong>{currentPhase1Shadow.direction} · {currentPhase1Shadow.status.replaceAll("_", " ")}</strong> · {currentPhase1Shadow.exit_reason?.replaceAll("_", " ") ?? "Lifecycle is being monitored"}</div>
              <div className="signal-detail-grid">
                <span><small>First qualified</small>{pakistanDateTime(currentPhase1Shadow.first_qualified_at)}</span>
                <span><small>Observed entry</small>{currentPhase1Shadow.entry_price == null ? "Waiting" : number(currentPhase1Shadow.entry_price)}</span>
                <span><small>Simulated P/L</small>{currentPhase1Shadow.pnl == null ? "Not closed" : signedMoney(currentPhase1Shadow.pnl)}</span>
              </div>
            </div>
          ) : (
            <div className="qualified-empty"><Clock3 size={20} /><strong>No Phase 1 shadow record yet</strong><span>The next qualified plan will be persisted and followed through entry, TP, SL, expiry or invalidation.</span></div>
          )}
          <div className="results-label shadow"><BrainCircuit size={14} /><div><strong>{number(phase1Shadow?.performance.trades, 0)} COMPLETED VIRTUAL TRADES</strong><small>Wins {number(phase1Shadow?.performance.wins, 0)} · Losses {number(phase1Shadow?.performance.losses, 0)} · PF {phase1Shadow?.performance.profit_factor == null ? "—" : number(phase1Shadow.performance.profit_factor, 2)} · Drawdown {signedMoney(phase1Shadow?.performance.maximum_drawdown)}</small></div></div>
        </article>
          </>} />
      </section>

      <section className="view-section view-portfolio clean-signals-page">
        <PortfolioPage data={data} loading={loading} now={now} switches={demoSwitches} />
      </section>

      <section className="view-section view-performance clean-signals-page">
        <PerformancePage data={data} loading={loading} switches={demoSwitches} />
      </section>

      <section className="view-section view-scalper clean-signals-page">
        <MicroScalperPage data={data} loading={loading} busy={directionControlBusy} onToggle={toggleExecutionDirection} />
      </section>

      <article className="panel execution-status-panel view-section view-safety">
        <div className="panel-head">
          <div><span className="eyebrow">XM DEMO EXECUTION · PROTECTED</span><h2>Automatic execution diagnostics</h2></div>
          <ShieldCheck />
        </div>
        <div className="experimental-counts">
          <Metric label="Configured" value={!data && loading ? "CHECKING" : data?.demo_execution.enabled ? "ENABLED" : "DISABLED"} note="Monitor still requires explicit startup" />
          <Metric label="Protective stop" value={!data && loading ? "CHECKING" : data?.demo_execution.protected_stops_required ? "REQUIRED" : "UNSAFE MODE"} />
          <Metric label="Last status" value={!data && loading ? "LOADING" : data?.demo_execution.last_cycle?.status ?? "NO CYCLE"} />
          <Metric label="XM ticket" value={data?.demo_execution.last_cycle?.ticket ? String(data.demo_execution.last_cycle.ticket) : "—"} />
          <Metric label="Entry price" value={number(data?.demo_execution.last_cycle?.details?.entry_price)} />
        </div>
        <div className="experimental-warning">
          <Ban size={14} /> {data?.demo_execution.last_cycle?.reason ?? "No demo execution monitor cycle has been recorded."}
        </div>
        <div className="candidate-context">
          <span>Last checked: {pakistanDateTime(data?.demo_execution.last_cycle?.checked_at)}</span>
          <small>Account scope: {data?.demo_execution.account_scope?.replaceAll("_", " ") ?? "XM demo allowlist"}</small>
          {data?.demo_execution.last_cycle?.details && <small>Details: {JSON.stringify(data.demo_execution.last_cycle.details)}</small>}
        </div>
      </article>

      <section className="hero-grid view-section view-overview">
        <article className="panel market-panel">
          <div className="panel-head">
            <div><span className="eyebrow">LIVE MARKET</span><h2>GOLD <small>/ USD</small></h2></div>
            <div className="connection"><StatusDot ok={Boolean(data?.live.connected)} />{data?.live.connected ? "Connected" : "Offline"}</div>
          </div>
          <div className="price-row">
            <div><span>Bid</span><strong>{number(tick?.bid)}</strong></div>
            <div><span>Ask</span><strong>{number(tick?.ask)}</strong></div>
            <div><span>Spread</span><strong>{spread === null ? "—" : spread.toFixed(2)}</strong></div>
          </div>
          <div className="market-footer">
            <span><Radio size={14} /> Updated {time(data?.generated_at)}</span>
            <span>{data?.live.account?.server ?? "Terminal unavailable"}</span>
          </div>
        </article>

        <article className={`panel decision-panel ${decisionTone}`}>
          <div className="panel-head">
            <div><span className="eyebrow">CURRENT ASSESSMENT</span><h2>{analysis?.decision ?? "NO DATA"}</h2></div>
            {decisionTone === "buy" ? <TrendingUp /> : decisionTone === "sell" ? <TrendingDown /> : <Clock3 />}
          </div>
          <div className="decision-score">
            <div className="ring" style={{ "--score": `${(analysis?.technical_score ?? 0) * 100}%` } as React.CSSProperties}>
              <strong>{number((analysis?.technical_score ?? 0) * 100, 0)}</strong><span>/100</span>
            </div>
            <div><span>Directional bias strength</span><p>{analysis?.regime?.replaceAll("_", " ") ?? "Awaiting closed candle"}</p><small>Strength of indicator agreement—not win probability</small></div>
          </div>
          <div className="reason-line">{analysis?.reasons?.at(-1) ?? "Waiting for MT5 analysis"}</div>
        </article>

        <article className="panel account-panel">
          <div className="panel-head"><div><span className="eyebrow">SAFETY GATE</span><h2>Demo Account</h2></div><ShieldCheck /></div>
          <div className="verification">
            {data?.live.demo_verified ? <CheckCircle2 size={22} /> : <XCircle size={22} />}
            <div><strong>{data?.live.demo_verified ? "Verified" : "Not verified"}</strong><span>Numeric MT5 trade mode + allowlist</span></div>
          </div>
          <div className="account-values">
            <Metric label="Balance" value={`${number(data?.live.account?.balance)} ${data?.live.account?.currency ?? ""}`} />
            <Metric label="Equity" value={`${number(data?.live.account?.equity)} ${data?.live.account?.currency ?? ""}`} />
          </div>
        </article>
      </section>

      <section className="health-grid view-section view-safety">
        <div className={`health-gate ${data?.live.connected ? "pass" : "hold"}`}><span>{data?.live.connected ? <CheckCircle2 /> : <XCircle />}</span><div><strong>MT5 data feed</strong><small>{data?.live.connected ? "Terminal is responding" : "Connection unavailable"}</small></div></div>
        <div className={`health-gate ${data?.live.demo_verified ? "pass" : "hold"}`}><span>{data?.live.demo_verified ? <CheckCircle2 /> : <XCircle />}</span><div><strong>Demo firewall</strong><small>{data?.live.demo_verified ? "Allowlist and trade mode passed" : "Account blocked"}</small></div></div>
        <div className={`health-gate ${aligned ? "pass" : "hold"}`}><span>{aligned ? <CheckCircle2 /> : <AlertTriangle />}</span><div><strong>Timeframe confluence</strong><small>{aligned ? "H4, H1 and M15 agree" : "Directional conflict — stand aside"}</small></div></div>
        <div className={`health-gate ${modelReport?.promoted ? "pass" : "hold"}`}><span>{modelReport?.promoted ? <CheckCircle2 /> : <XCircle />}</span><div><strong>Model governance</strong><small>{modelReport?.promoted ? "Validation gate passed" : "Research model not promoted"}</small></div></div>
      </section>

      <section className="panel missed-panel view-section view-journal">
        <div className="panel-head">
          <div><span className="eyebrow">PAKISTAN-TIME RESEARCH LOG</span><h2>Research Candidate Journal</h2></div>
          <div className="missed-count"><strong>{number(data?.shadow.today_total, 0)}</strong><span>RAW CANDIDATES TODAY</span></div>
        </div>
        <div className="missed-note"><AlertTriangle size={14} /><strong>NOT APPROVED TRADES:</strong> these rows are loose shadow candidates. Only a plan in “Conditional Plan” can trigger an alert.</div>
        <div className="missed-table">
          <div className="missed-head"><span>TIME</span><span>DIRECTION</span><span>SIGNAL BID</span><span>SPREAD</span><span>STATUS</span><span>OUTCOME</span></div>
          {(data?.shadow.today_recent ?? []).map((candidate) => (
            <div className="missed-row" key={String(candidate.candidate_id)}>
              <time>{time(String(candidate.signal_time))}</time>
              <span className={`direction-tag ${String(candidate.direction).toLowerCase()}`}>{String(candidate.direction)}</span>
              <strong>{number(candidate.signal_bid)}</strong>
              <code>{number(candidate.spread_points, 0)} pts</code>
              <span className={`setup-status ${String(candidate.status).toLowerCase()}`}>{String(candidate.status)}</span>
              <span>{candidate.result_r === null ? "Awaiting future candles" : `${String(candidate.outcome)} · ${number(candidate.result_r)}R`}</span>
            </div>
          ))}
          {(data?.shadow.today_recent ?? []).length === 0 && <div className="missed-empty"><Clock3 size={18} />No qualifying shadow candidates have been recorded today.</div>}
        </div>
      </section>

      <section className="panel audit-panel view-section view-journal view-safety">
        <div className="panel-head"><div><span className="eyebrow">SYSTEM JOURNAL</span><h2>Recent audit events</h2></div><Activity /></div>
        <div className="audit-list">
          {(data?.audit ?? []).slice(0, 8).map((event, index) => (
            <div className="audit-event" key={`${event.logged_at}-${index}`}>
              <span className="audit-icon"><CheckCircle2 size={14} /></span>
              <div><strong>{event.event_type.replaceAll("_", " ")}</strong><small>{new Date(event.logged_at).toLocaleString()}</small></div>
              <code>recorded</code>
            </div>
          ))}
        </div>
      </section>

      <section className="view-section view-help help-workspace">
        <article className="panel help-start">
          <div className="panel-head"><div><span className="eyebrow">START HERE</span><h2>How to read this dashboard</h2></div><Sparkles /></div>
          <div className="help-steps">
            <div><strong>1</strong><span>Overview</span><p>Confirm MT5 is connected, the account says Demo Verified and quotes are fresh.</p></div>
            <div><strong>2</strong><span>Signals</span><p>Read the decision and rejection reasons. WAIT or NO TRADE means the required entry is absent.</p></div>
            <div><strong>3</strong><span>Micro Scalper</span><p>Control BUY and SELL demo entries and review actual broker-confirmed trades.</p></div>
            <div><strong>4</strong><span>Performance</span><p>Judge net profit, expectancy and drawdown together. Never use win rate alone.</p></div>
          </div>
        </article>

        <article className="panel help-flow">
          <div className="panel-head"><div><span className="eyebrow">AUTOMATIC DEMO FLOW</span><h2>When can the micro-scalper open a trade?</h2></div><Zap /></div>
          <div className="decision-flow">
            <span>Fresh XM tick</span><b>→</b><span>Directional tick pressure</span><b>→</b><span>Closed M1 confirmation</span><b>→</b><span>Spread + duplicate checks</span><b>→</b><span>XM demo verified</span><b>→</b><span>0.01-lot order with broker SL/TP</span>
          </div>
          <p className="help-callout"><ShieldCheck size={14} />The BUY/SELL buttons allow or pause new entries only. They do not force a trade, close a position or remove protection.</p>
        </article>

        <article className="panel help-glossary">
          <div className="panel-head"><div><span className="eyebrow">PLAIN-LANGUAGE GUIDE</span><h2>Important terms</h2></div><BrainCircuit /></div>
          <div className="glossary-grid">
            <div><strong>Qualified</strong><p>The strategy conditions passed. Safety and execution checks can still reject the order.</p></div>
            <div><strong>Rejected</strong><p>At least one required condition failed. The reason shown explains which condition.</p></div>
            <div><strong>Shadow</strong><p>A simulated observation used for research. It cannot place an XM order.</p></div>
            <div><strong>Tick pressure</strong><p>Direction of recent bid/ask quote changes. It is not institutional order flow.</p></div>
            <div><strong>M1 alignment</strong><p>The last fully closed one-minute trend agrees with the proposed direction.</p></div>
            <div><strong>TP / SL</strong><p>Take-profit closes a winner; stop-loss limits the loss. Both are attached at the broker.</p></div>
            <div><strong>MFE</strong><p>Maximum favorable excursion: the highest temporary profit reached during a trade.</p></div>
            <div><strong>MAE</strong><p>Maximum adverse excursion: the largest temporary loss experienced during a trade.</p></div>
            <div><strong>Expectancy</strong><p>Average net result per trade. Positive expectancy matters more than a high win rate.</p></div>
            <div><strong>Profit factor</strong><p>Gross wins divided by gross losses. Above 1 is positive historically; it is not a guarantee.</p></div>
            <div><strong>Drawdown</strong><p>The decline from a previous equity peak. Smaller drawdown generally means lower risk.</p></div>
            <div><strong>R / Reward-risk</strong><p>A normalized result compared with the amount risked, used to compare different setups.</p></div>
          </div>
        </article>

        <article className="panel help-priority">
          <div className="panel-head"><div><span className="eyebrow">WHAT MATTERS MOST</span><h2>Use the right numbers</h2></div><Gauge /></div>
          <div className="priority-grid">
            <div className="priority-good"><CheckCircle2 /><strong>Focus on</strong><p>Net P&amp;L, average win versus average loss, expectancy, drawdown, broker protection and enough trades.</p></div>
            <div className="priority-warn"><AlertTriangle /><strong>Do not trust alone</strong><p>Win rate, technical score, one successful day, one indicator or a small shadow sample.</p></div>
          </div>
        </article>
      </section>

      <section className="panel hedging-panel view-section view-hedging">
        <div className="panel-head">
          <div><span className="eyebrow">GOLD HEDGING V1</span><h2>Isolated hedging research</h2></div>
          <ShieldCheck />
        </div>
        {hedging?.enabled ? (
          <>
            <div className="experimental-warning">
              <Ban size={14} />
              <span>SHADOW ONLY · Cannot place orders or modify positions.</span>
            </div>
            <div className={`entry-now-status ${error || hedgingCheckOverdue || hedgingMonitor?.status === "ERROR" ? "blocked" : "shadow-ready"}`}>
              <Clock3 size={17} />
              <div>
                <strong>{hedgingCheckHeading}</strong>
                {hedgingCheckDetail && <span>{hedgingCheckDetail}</span>}
                {hedgingMonitor && <span>Last checked {pakistanDateTime(hedgingMonitor.checked_at)} PKT</span>}
              </div>
            </div>
            <div className="hedging-config-panel">
              <Metric label="Min position drawdown" value={`$${number(hedging.config.min_drawdown_usd)}`} />
              <Metric label="Max hedge ratio" value={`${number(hedging.config.max_hedge_ratio)}×`} />
              <Metric label="Min reward / risk" value={`${number(hedging.config.min_reward_risk, 2)}R`} />
            </div>
            <div className="experimental-counts">
              <Metric label="Candidates today (PKT)" value={number(hedging.shadow.today_total, 0)} />
              <Metric label="Active simulated hedges" value={number(hedging.shadow.active, 0)} />
              <Metric label="Closed at TP or SL" value={number(hedging.shadow.closed, 0)} />
              <Metric label="Expired" value={number(hedging.shadow.expired, 0)} />
            </div>
            {hedging.shadow.performance.trades > 0 && (
              <div className="hedging-performance">
                <h4>Simulated performance</h4>
                <div className="experimental-counts">
                  <Metric label="Net P&amp;L" value={signedMoney(hedging.shadow.performance.net_profit)} tone={pnlTone(hedging.shadow.performance.net_profit)} />
                  <Metric label="Win rate" value={hedging.shadow.performance.win_rate == null ? "—" : `${number(hedging.shadow.performance.win_rate * 100, 1)}%`} />
                  <Metric label="Average P&amp;L" value={signedMoney(hedging.shadow.performance.avg_pnl)} tone={pnlTone(hedging.shadow.performance.avg_pnl)} />
                  <Metric label="Max drawdown" value={`$${number(hedging.shadow.performance.maximum_drawdown)}`} />
                </div>
              </div>
            )}
            {hedging.shadow.current && (
              <div className="hedging-current">
                <h4>Latest active simulated hedge</h4>
                <div className="exact-signal-prices compact">
                  <Metric label="Direction" value={String(hedging.shadow.current.direction ?? "—").replaceAll("_", " ")} />
                  <Metric label="Entry" value={number(hedging.shadow.current.entry)} />
                  <Metric label="Stop" value={number(hedging.shadow.current.stop_loss)} />
                  <Metric label="Target" value={number(hedging.shadow.current.take_profit)} />
                </div>
              </div>
            )}
            {hedging.shadow.recent.length > 0 && (
              <details className="hedging-recent">
                <summary><span>Recent simulated hedges</span></summary>
                <div className="shadow-recent-table">
                  {hedging.shadow.recent.map((item, i) => (
                    <div className="shadow-recent-row" key={String(item.event_id ?? i)}>
                      <span>{pakistanDateTime(typeof item.detection_timestamp === "string" ? item.detection_timestamp : null)}</span>
                      <span>{String(item.direction ?? "—").replaceAll("_", " ")}</span>
                      <strong>{signedMoney(typeof item.pnl === "number" ? item.pnl : null)}</strong>
                      <span>{String(item.status ?? "—").replaceAll("_", " ")}</span>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </>
        ) : hedging ? (
          <div className="hedging-disabled">
            <Ban size={20} />
            <strong>GOLD_HEDGING_V1 DISABLED</strong>
            <p>{hedging.notice}</p>
            <div className="hedging-config-panel">
              <Metric label="Min position drawdown" value={`$${number(hedging.config.min_drawdown_usd)}`} />
              <Metric label="Max hedge ratio" value={`${number(hedging.config.max_hedge_ratio)}×`} />
            </div>
          </div>
        ) : <p role="status">{error ? "Hedging status unavailable." : "Loading hedging status…"}</p>}
      </section>

      <footer>
        <div><StatusDot ok={Boolean(data?.live.connected)} /> Local MT5 research node</div>
        <p>Demo-only · No guarantees · No real-money execution · Last refresh {time(data?.generated_at)} <Zap size={11} /></p>
      </footer>
    </main>
  );
}
