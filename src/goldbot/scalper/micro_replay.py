"""Causal bid/ask tick replay for the experimental micro-scalper."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from goldbot.domain import SymbolSpec
from goldbot.scalper.micro import QuoteTick, TickPressureDetector, price_distance_for_cash
from goldbot.scalper.micro_shadow import confirmed_buy_momentum_v2, confirmed_momentum_v5


@dataclass(frozen=True)
class MicroReplayConfig:
    name: str
    target_usd: float = 2.5
    stop_usd: float = 6.0
    maximum_spread_points: float = 80.0
    liquid_session_only: bool = False
    normal_volatility_only: bool = False
    maximum_hold_seconds: int | None = None
    profit_lock_trigger_usd: float | None = None
    profit_lock_retrace_usd: float | None = None
    slippage_points_per_fill: float = 0.0
    reverse_direction: bool = False
    require_exact_m1_alignment: bool = False
    sell_ema20_max_extension_atr: float | None = None
    candidate_strategy: Literal["ORIGINAL", "BUY_V2", "SYMMETRIC_V5"] = "ORIGINAL"


def run_micro_replay(
    ticks: pd.DataFrame,
    m1: pd.DataFrame,
    *,
    spec: SymbolSpec,
    config: MicroReplayConfig,
    volume: float,
    window_seconds: int,
    minimum_ticks: int,
    pressure_threshold: float,
    minimum_move: float,
    cooldown_seconds: int,
    poll_seconds: float = 0.5,
    round_turn_commission: float = 0.0,
) -> dict[str, Any]:
    if (
        config.sell_ema20_max_extension_atr is not None
        and not 0.10 <= config.sell_ema20_max_extension_atr <= 3.0
    ):
        raise ValueError("SELL EMA20 extension threshold must be between 0.10 and 3.0 ATR")
    tick_frame = _prepare_ticks(ticks, poll_seconds=poll_seconds)
    contexts = _prepare_context(m1)
    if tick_frame.empty or contexts.empty:
        raise ValueError("tick replay requires initialized tick and M1 history")
    detector = TickPressureDetector(
        window_seconds=window_seconds,
        minimum_ticks=minimum_ticks,
        pressure_threshold=pressure_threshold,
        minimum_move=minimum_move,
    )
    target_distance = price_distance_for_cash(
        config.target_usd,
        volume=volume,
        tick_size=spec.tick_size,
        tick_value=spec.tick_value_profit or spec.tick_value,
    )
    stop_distance = price_distance_for_cash(
        config.stop_usd,
        volume=volume,
        tick_size=spec.tick_size,
        tick_value=spec.tick_value_loss or spec.tick_value,
    )
    context_index = -1
    context: pd.Series | None = None
    position: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    last_exit: pd.Timestamp | None = None
    used_buckets: set[tuple[int, str]] = set()
    rejections: dict[str, int] = {}
    detector_states: dict[str, int] = {}
    evaluated = 0
    directional = 0
    accepted = 0

    def reject(reason: str) -> None:
        rejections[reason] = rejections.get(reason, 0) + 1

    for row in tick_frame.itertuples(index=False):
        evaluated += 1
        stamp = pd.Timestamp(cast(Any, row.time))
        while (
            context_index + 1 < len(contexts)
            and pd.Timestamp(cast(Any, contexts.iloc[context_index + 1]["available_at"])) <= stamp
        ):
            context_index += 1
            context = contexts.iloc[context_index]
        bid, ask = float(cast(Any, row.bid)), float(cast(Any, row.ask))
        signal = detector.add(QuoteTick(int(stamp.timestamp() * 1000), bid, ask))
        detector_states[detector.last_reason] = detector_states.get(detector.last_reason, 0) + 1
        if signal is not None:
            directional += 1
        if position is not None:
            pnl = (
                _pnl(position["direction"], position["entry"], bid, ask, volume, spec)
                - round_turn_commission
            )
            position["peak_pnl"] = max(float(position["peak_pnl"]), pnl)
            exit_reason = _exit_reason(position, bid, ask, stamp, pnl, config)
            if exit_reason is not None:
                slippage = config.slippage_points_per_fill * spec.point
                exit_price = bid - slippage if position["direction"] == "BUY" else ask + slippage
                pnl = (
                    _pnl(
                        position["direction"],
                        position["entry"],
                        exit_price if position["direction"] == "BUY" else bid,
                        exit_price if position["direction"] == "SELL" else ask,
                        volume,
                        spec,
                    )
                    - round_turn_commission
                )
                trades.append(
                    {
                        **position,
                        "exit_time": stamp,
                        "exit": exit_price,
                        "pnl": pnl,
                        "exit_reason": exit_reason,
                    }
                )
                position = None
                last_exit = stamp
            elif signal is not None:
                reject("BLOCKED_BY_OPEN_POSITION")
            continue

        if signal is None:
            continue
        if context is None:
            reject("M1_CONTEXT_UNAVAILABLE")
            continue
        strategy_context: dict[str, float | str] = {
            "direction": str(context["direction"]),
            "candle_direction": str(context["candle_direction"]),
            "close": float(cast(Any, context["close"])),
            "ema20": float(cast(Any, context["ema20"])),
            "ema20_slope": float(cast(Any, context["ema20_slope"])),
            "atr14": float(cast(Any, context["atr"])),
            "age_seconds": max(
                0.0,
                (stamp - pd.Timestamp(cast(Any, context["available_at"]))).total_seconds(),
            ),
        }
        strategy_evaluation: dict[str, Any] | None = None
        if config.candidate_strategy == "BUY_V2":
            strategy_evaluation = confirmed_buy_momentum_v2(
                signal,
                context_direction=str(context["direction"]),
                now=stamp.to_pydatetime(),
                bid=bid,
                ask=ask,
                stop_distance=stop_distance,
                target_distance=target_distance,
            )
        elif config.candidate_strategy == "SYMMETRIC_V5":
            strategy_evaluation = confirmed_momentum_v5(
                signal,
                context=strategy_context,
                now=stamp.to_pydatetime(),
                bid=bid,
                ask=ask,
                stop_distance=stop_distance,
                target_distance=target_distance,
            )
        if strategy_evaluation is not None:
            if strategy_evaluation["status"] != "QUALIFIED":
                reject(str(strategy_evaluation["reason"]))
                continue
        else:
            allowed_context = (
                (signal.direction,)
                if config.require_exact_m1_alignment
                else (signal.direction, "NEUTRAL")
            )
            if str(context["direction"]) not in allowed_context:
                reject("M1_CONTEXT_OPPOSES")
                continue
        spread_points = (ask - bid) / spec.point
        if spread_points > config.maximum_spread_points:
            reject("SPREAD_FILTER")
            continue
        if config.liquid_session_only and not 7 <= stamp.hour < 18:
            reject("SESSION_FILTER")
            continue
        percentile = float(cast(Any, context["atr_percentile"]))
        if config.normal_volatility_only and not 0.10 <= percentile <= 0.90:
            reject("VOLATILITY_FILTER")
            continue
        if last_exit is not None and (stamp - last_exit).total_seconds() < cooldown_seconds:
            reject("COOLDOWN")
            continue
        trade_direction = (
            ("SELL" if signal.direction == "BUY" else "BUY")
            if config.reverse_direction
            else signal.direction
        )
        atr = float(cast(Any, context["atr"]))
        ema20 = float(cast(Any, context["ema20"]))
        sell_extension_atr = (
            max(0.0, (ema20 - bid) / atr) if trade_direction == "SELL" and atr > 0 else None
        )
        if (
            trade_direction == "SELL"
            and config.sell_ema20_max_extension_atr is not None
            and sell_extension_atr is not None
            and sell_extension_atr > config.sell_ema20_max_extension_atr
        ):
            reject("SELL_ENTRY_EXCESSIVELY_BELOW_M1_EMA20")
            continue
        bucket = (int(stamp.timestamp()) // 60, trade_direction)
        if bucket in used_buckets:
            reject("DUPLICATE_MINUTE_DIRECTION")
            continue
        used_buckets.add(bucket)
        slippage = config.slippage_points_per_fill * spec.point
        entry = ask + slippage if trade_direction == "BUY" else bid - slippage
        position = {
            "strategy": config.candidate_strategy,
            "direction": trade_direction,
            "source_signal_direction": signal.direction,
            "entry_time": stamp,
            "entry": entry,
            "stop": entry - stop_distance if trade_direction == "BUY" else entry + stop_distance,
            "target": (
                entry + target_distance if trade_direction == "BUY" else entry - target_distance
            ),
            "spread": ask - bid,
            "pressure": signal.pressure,
            "m1_direction": str(context["direction"]),
            "atr_percentile": percentile,
            "m1_ema20": ema20,
            "m1_atr14": atr,
            "sell_extension_atr": sell_extension_atr,
            "recent_downward_displacement_atr": (
                max(0.0, (float(cast(Any, context["close_5"])) - bid) / atr)
                if trade_direction == "SELL" and atr > 0
                else None
            ),
            "distance_to_m1_support_atr": (
                (bid - float(cast(Any, context["confirmed_support"]))) / atr
                if trade_direction == "SELL" and atr > 0
                else None
            ),
            "peak_pnl": -round_turn_commission,
        }
        accepted += 1

    if position is not None:
        last = tick_frame.iloc[-1]
        pnl = (
            _pnl(
                str(position["direction"]),
                float(position["entry"]),
                float(last["bid"]),
                float(last["ask"]),
                volume,
                spec,
            )
            - round_turn_commission
        )
        trades.append(
            {
                **position,
                "exit_time": pd.Timestamp(last["time"]),
                "exit": float(last["bid"] if position["direction"] == "BUY" else last["ask"]),
                "pnl": pnl,
                "exit_reason": "END_OF_DATA",
            }
        )
    return {
        "config": asdict(config),
        "period": {
            "start": tick_frame["time"].iloc[0].isoformat(),
            "end": tick_frame["time"].iloc[-1].isoformat(),
            "ticks": len(tick_frame),
        },
        "performance": _metrics(trades),
        "by_direction": {
            side: _metrics([trade for trade in trades if trade["direction"] == side])
            for side in ("BUY", "SELL")
        },
        "rejections": rejections,
        "detector_states": detector_states,
        "candidate_counts": {
            "evaluated": evaluated,
            "directional": directional,
            "qualified": accepted,
            "rejected": sum(rejections.values()),
        },
        "input_quality": _input_quality(ticks),
        "trades": [_serialize_trade(trade) for trade in trades],
    }


def run_micro_sensitivity(
    ticks: pd.DataFrame,
    m1: pd.DataFrame,
    *,
    spec: SymbolSpec,
    volume: float,
    minimum_ticks: int,
    cooldown_seconds: int,
    poll_seconds: float = 0.5,
    development_fraction: float = 0.70,
    slippage_points_per_fill: float = 5.0,
) -> dict[str, Any]:
    """Chronological development/holdout comparison for the requested 36 variants.

    Selection is made solely on the earlier development segment. All holdout
    results are reported for transparency but never feed variant selection.
    """
    prepared = _prepare_ticks(ticks, poll_seconds=poll_seconds)
    if len(prepared) < 100:
        raise ValueError("sensitivity analysis requires at least 100 synchronized ticks")
    cut = max(1, min(len(prepared) - 1, int(len(prepared) * development_fraction)))
    development = prepared.iloc[:cut].copy()
    holdout = prepared.iloc[cut:].copy()
    base = MicroReplayConfig(
        name="sensitivity",
        target_usd=2.5,
        stop_usd=6.0,
        slippage_points_per_fill=slippage_points_per_fill,
    )
    development_results: dict[str, dict[str, Any]] = {}
    holdout_results: dict[str, dict[str, Any]] = {}
    for pressure, movement, window in product(
        (0.55, 0.58, 0.60, 0.62), (0.10, 0.14, 0.18), (10, 15, 20)
    ):
        name = f"p{pressure:.2f}_m{movement:.2f}_w{window}"
        development_results[name] = run_micro_replay(
            development,
            m1,
            spec=spec,
            config=base,
            volume=volume,
            window_seconds=window,
            minimum_ticks=minimum_ticks,
            pressure_threshold=pressure,
            minimum_move=movement,
            cooldown_seconds=cooldown_seconds,
            poll_seconds=poll_seconds,
        )
        holdout_results[name] = run_micro_replay(
            holdout,
            m1,
            spec=spec,
            config=base,
            volume=volume,
            window_seconds=window,
            minimum_ticks=minimum_ticks,
            pressure_threshold=pressure,
            minimum_move=movement,
            cooldown_seconds=cooldown_seconds,
            poll_seconds=poll_seconds,
        )
    eligible = [
        (name, result)
        for name, result in development_results.items()
        if int(result["performance"]["trades"]) >= 3
    ]
    selected = (
        None
        if not eligible
        else max(
            eligible, key=lambda item: float(item[1]["performance"]["expectancy"] or -math.inf)
        )[0]
    )
    selected_expectancy = (
        -math.inf
        if selected is None
        else float(development_results[selected]["performance"]["expectancy"] or 0.0)
    )
    return {
        "status": "INCONCLUSIVE" if selected_expectancy <= 0 else "EXPERIMENTAL_CANDIDATE",
        "selection_rule": "highest development expectancy among variants with >=3 trades",
        "selected_on_development_only": selected,
        "periods": {
            "development": [
                development["time"].iloc[0].isoformat(),
                development["time"].iloc[-1].isoformat(),
            ],
            "holdout": [
                holdout["time"].iloc[0].isoformat(),
                holdout["time"].iloc[-1].isoformat(),
            ],
        },
        "development": {
            name: _compact_study(result) for name, result in development_results.items()
        },
        "holdout": {name: _compact_study(result) for name, result in holdout_results.items()},
        "selected_holdout": None if selected is None else _compact_study(holdout_results[selected]),
        "final_holdout_used_for_selection": False,
    }


def _compact_study(result: dict[str, Any]) -> dict[str, Any]:
    trades = result["trades"]
    values = [float(trade["pnl"]) for trade in trades]
    return {
        "performance": result["performance"],
        "by_direction": result["by_direction"],
        "candidate_counts": result["candidate_counts"],
        "detector_states": result["detector_states"],
        "rejections": result["rejections"],
        "expectancy_95pct_block_bootstrap": _block_bootstrap_mean_ci(values),
    }


def _block_bootstrap_mean_ci(values: list[float], *, samples: int = 1000) -> list[float] | None:
    if len(values) < 5:
        return None
    array = np.asarray(values, dtype=float)
    block = max(2, round(math.sqrt(len(array))))
    rng = np.random.default_rng(1701)
    estimates: list[float] = []
    for _ in range(samples):
        rebuilt: list[float] = []
        while len(rebuilt) < len(array):
            start = int(rng.integers(0, max(1, len(array) - block + 1)))
            rebuilt.extend(array[start : start + block].tolist())
        estimates.append(float(np.mean(rebuilt[: len(array)])))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return [round(float(low), 4), round(float(high), 4)]


def _prepare_ticks(frame: pd.DataFrame, *, poll_seconds: float) -> pd.DataFrame:
    required = {"time", "bid", "ask"}
    if not required.issubset(frame.columns):
        raise ValueError("ticks require time, bid and ask")
    result = frame.loc[:, ["time", "bid", "ask"]].copy()
    result["time"] = pd.to_datetime(result["time"], utc=True)
    result = result.sort_values("time").drop_duplicates("time", keep="last")
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("poll seconds must be positive")
    interval_ms = max(1, round(poll_seconds * 1000))
    result["poll_bucket"] = result["time"].astype("int64") // (interval_ms * 1_000_000)
    result = result.groupby("poll_bucket", sort=True, as_index=False).tail(1)
    filtered = result.loc[
        np.isfinite(result["bid"])
        & np.isfinite(result["ask"])
        & (result["bid"] > 0)
        & (result["ask"] >= result["bid"])
    ]
    return pd.DataFrame(filtered).reset_index(drop=True)


def _input_quality(frame: pd.DataFrame) -> dict[str, int]:
    if frame.empty or not {"time", "bid", "ask"}.issubset(frame.columns):
        return {
            "raw_rows": len(frame),
            "duplicate_timestamps": 0,
            "out_of_order": 0,
            "unchanged_quotes": 0,
        }
    stamps = pd.to_datetime(frame["time"], utc=True)
    unchanged = (frame["bid"].diff().abs().fillna(1) < 1e-12) & (
        frame["ask"].diff().abs().fillna(1) < 1e-12
    )
    return {
        "raw_rows": len(frame),
        "duplicate_timestamps": int(stamps.duplicated().sum()),
        "out_of_order": int((stamps.diff().dropna() < pd.Timedelta(0)).sum()),
        "unchanged_quotes": int(unchanged.sum()),
    }


def _prepare_context(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"time", "high", "low", "close"}
    if not required.issubset(frame.columns):
        raise ValueError("M1 context requires time, high, low and close")
    result = frame.copy().sort_values("time").reset_index(drop=True)
    result["time"] = pd.to_datetime(result["time"], utc=True)
    close = result["close"].astype(float)
    result["ema20"] = close.ewm(span=20, adjust=False).mean()
    result["ema50"] = close.ewm(span=50, adjust=False).mean()
    result["ema20_previous"] = result["ema20"].shift(1)
    result["ema20_slope"] = result["ema20"] - result["ema20_previous"]
    previous_close = close.shift(1)
    open_price = result["open"].astype(float) if "open" in result else previous_close.fillna(close)
    result["candle_direction"] = np.where(
        close > open_price,
        "BUY",
        np.where(close < open_price, "SELL", "NEUTRAL"),
    )
    tr = pd.concat(
        [
            result["high"].astype(float) - result["low"].astype(float),
            (result["high"].astype(float) - previous_close).abs(),
            (result["low"].astype(float) - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    result["atr"] = tr.rolling(14, min_periods=14).mean()
    result["atr_percentile"] = result["atr"].rolling(100, min_periods=30).rank(pct=True)
    result["close_5"] = close.shift(5)
    low = result["low"].astype(float)
    pivot_low = low.shift(2).where(
        (low.shift(2) < low.shift(4))
        & (low.shift(2) <= low.shift(3))
        & (low.shift(2) < low.shift(1))
        & (low.shift(2) <= low)
    )
    result["confirmed_support"] = pivot_low.ffill().fillna(low.rolling(20, min_periods=1).min())
    buy = (
        (close > result["ema20"])
        & (result["ema20"] >= result["ema20_previous"])
        & (result["ema20"] > result["ema50"])
    )
    sell = (
        (close < result["ema20"])
        & (result["ema20"] <= result["ema20_previous"])
        & (result["ema20"] < result["ema50"])
    )
    result["direction"] = np.where(buy, "BUY", np.where(sell, "SELL", "NEUTRAL"))
    result["available_at"] = result["time"] + pd.to_timedelta(1.0, unit="min")
    return result.dropna(subset=["atr_percentile", "close_5", "confirmed_support"]).reset_index(
        drop=True
    )


def _pnl(
    direction: str,
    entry: float,
    bid: float,
    ask: float,
    volume: float,
    spec: SymbolSpec,
) -> float:
    move = bid - entry if direction == "BUY" else entry - ask
    tick_value = spec.tick_value_profit if move >= 0 else spec.tick_value_loss
    tick_value = tick_value or spec.tick_value
    return move / spec.tick_size * tick_value * volume


def _exit_reason(
    position: dict[str, Any],
    bid: float,
    ask: float,
    stamp: pd.Timestamp,
    pnl: float,
    config: MicroReplayConfig,
) -> str | None:
    if position["direction"] == "BUY":
        if bid <= position["stop"]:
            return "STOP"
        if bid >= position["target"]:
            return "TARGET"
    else:
        if ask >= position["stop"]:
            return "STOP"
        if ask <= position["target"]:
            return "TARGET"
    if (
        config.profit_lock_trigger_usd is not None
        and config.profit_lock_retrace_usd is not None
        and position["peak_pnl"] >= config.profit_lock_trigger_usd
        and pnl <= position["peak_pnl"] - config.profit_lock_retrace_usd
    ):
        return "PROFIT_LOCK"
    if (
        config.maximum_hold_seconds is not None
        and (stamp - position["entry_time"]).total_seconds() >= config.maximum_hold_seconds
    ):
        return "TIME_EXIT"
    return None


def _metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(item["pnl"]) for item in trades]
    wins = [value for value in values if value > 0]
    losses = [value for value in values if value < 0]
    equity = 0.0
    peak = 0.0
    drawdown = 0.0
    streak = 0
    maximum_streak = 0
    for value in values:
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
        streak = streak + 1 if value < 0 else 0
        maximum_streak = max(maximum_streak, streak)
    gross_profit, gross_loss = sum(wins), abs(sum(losses))
    return {
        "trades": len(values),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": None if not values else len(wins) / len(values),
        "net_profit": round(sum(values), 4),
        "average_win": None if not wins else round(sum(wins) / len(wins), 4),
        "average_loss": None if not losses else round(sum(losses) / len(losses), 4),
        "profit_factor": None if gross_loss == 0 else round(gross_profit / gross_loss, 4),
        "expectancy": None if not values else round(sum(values) / len(values), 4),
        "maximum_drawdown": round(drawdown, 4),
        "maximum_consecutive_losses": maximum_streak,
    }


def _serialize_trade(trade: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.isoformat() if isinstance(value, pd.Timestamp) else value
        for key, value in trade.items()
    }
