from __future__ import annotations

import numpy as np
import pandas as pd

from goldbot.domain import Decision


def triple_barrier_labels(
    frame: pd.DataFrame,
    point: float,
    horizon: int = 24,
    upper_atr: float = 1.5,
    lower_atr: float = 1.0,
) -> pd.Series:
    """BUY if the upper barrier wins, SELL if lower wins, otherwise NO_TRADE.

    When both barriers appear touched in one OHLC bar, the ordering is unknowable and the
    outcome is conservatively labeled NO_TRADE.
    """
    required = {"close", "high", "low", "spread", "m15_atr_14"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"label data is missing columns: {sorted(missing)}")
    labels = np.full(len(frame), "NO_TRADE", dtype=object)
    for index in range(max(0, len(frame) - 1)):
        atr = float(frame.iloc[index]["m15_atr_14"])
        if not np.isfinite(atr) or atr <= 0:
            continue
        entry = float(frame.iloc[index]["close"])
        spread_cost = float(frame.iloc[index]["spread"]) * point
        upper = entry + upper_atr * atr + spread_cost
        lower = entry - lower_atr * atr - spread_cost
        end = min(len(frame), index + horizon + 1)
        for future in range(index + 1, end):
            row = frame.iloc[future]
            upper_hit = float(row["high"]) >= upper
            lower_hit = float(row["low"]) <= lower
            if upper_hit and lower_hit:
                break
            if upper_hit:
                labels[index] = "BUY"
                break
            if lower_hit:
                labels[index] = "SELL"
                break
    return pd.Series(labels, index=frame.index, name="label")


def execution_aligned_triple_barrier_labels(
    frame: pd.DataFrame,
    point: float,
    *,
    horizon: int = 24,
    reward_risk: float = 1.5,
    stop_atr: float = 1.0,
    slippage_points: float = 0.0,
) -> pd.DataFrame:
    """Label next-bar executable BUY/SELL outcomes and record each event end time.

    OHLC is interpreted as bid pricing. BUY entries pay ask and BUY exits receive bid;
    SELL entries receive bid and SELL exits pay the contemporaneous ask. Entry and adverse
    exits include configured slippage. Same-bar ambiguity is treated stop-first.
    """
    required = {
        "time",
        "open",
        "high",
        "low",
        "close",
        "spread",
        "m15_atr_14",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"label data is missing columns: {sorted(missing)}")
    if point <= 0 or horizon <= 0 or stop_atr <= 0 or reward_risk <= 0:
        raise ValueError("point, horizon, stop ATR and reward/risk must be positive")
    if slippage_points < 0:
        raise ValueError("slippage cannot be negative")

    labels = np.full(len(frame), "NO_TRADE", dtype=object)
    event_ends = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    slippage = slippage_points * point
    for signal_index in range(max(0, len(frame) - 1)):
        atr = float(frame.iloc[signal_index]["m15_atr_14"])
        if not np.isfinite(atr) or atr <= 0:
            continue
        entry_index = signal_index + 1
        end = min(len(frame) - 1, entry_index + horizon)
        buy_win, buy_end = _direction_outcome(
            frame,
            entry_index,
            end,
            Decision.BUY,
            point=point,
            slippage=slippage,
            stop_distance=stop_atr * atr,
            reward_risk=reward_risk,
        )
        sell_win, sell_end = _direction_outcome(
            frame,
            entry_index,
            end,
            Decision.SELL,
            point=point,
            slippage=slippage,
            stop_distance=stop_atr * atr,
            reward_risk=reward_risk,
        )
        event_index = max(buy_end, sell_end)
        event_ends.iloc[signal_index] = pd.Timestamp(frame.iloc[event_index]["time"])
        if buy_win and not sell_win:
            labels[signal_index] = Decision.BUY.value
        elif sell_win and not buy_win:
            labels[signal_index] = Decision.SELL.value
        elif buy_win and sell_win and buy_end != sell_end:
            labels[signal_index] = Decision.BUY.value if buy_end < sell_end else Decision.SELL.value
    return pd.DataFrame(
        {
            "label": pd.Series(labels, index=frame.index),
            "event_end_time": event_ends,
        }
    )


def _direction_outcome(
    frame: pd.DataFrame,
    entry_index: int,
    end: int,
    direction: Decision,
    *,
    point: float,
    slippage: float,
    stop_distance: float,
    reward_risk: float,
) -> tuple[bool, int]:
    entry_row = frame.iloc[entry_index]
    spread = float(entry_row["spread"]) * point
    bid_open = float(entry_row["open"])
    entry = bid_open + spread + slippage if direction == Decision.BUY else bid_open - slippage
    stop = entry - stop_distance if direction == Decision.BUY else entry + stop_distance
    target_distance = stop_distance * reward_risk
    target = entry + target_distance if direction == Decision.BUY else entry - target_distance
    for cursor in range(entry_index, end + 1):
        row = frame.iloc[cursor]
        current_spread = float(row["spread"]) * point
        bid_open = float(row["open"])
        ask_open = bid_open + current_spread
        if direction == Decision.BUY:
            stop_hit = bid_open <= stop or float(row["low"]) <= stop
            target_hit = bid_open >= target or float(row["high"]) >= target
        else:
            stop_hit = ask_open >= stop or float(row["high"]) + current_spread >= stop
            target_hit = ask_open <= target or float(row["low"]) + current_spread <= target
        if stop_hit:
            return False, cursor
        if target_hit:
            return True, cursor
    return False, end
