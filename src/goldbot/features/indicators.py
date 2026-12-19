from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def ema_crossovers(fast: pd.Series, slow: pd.Series) -> tuple[pd.Series, pd.Series]:
    previous_fast, previous_slow = fast.shift(1), slow.shift(1)
    return (
        (previous_fast <= previous_slow) & (fast > slow),
        (previous_fast >= previous_slow) & (fast < slow),
    )


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    value = 100 - (100 / (1 + relative_strength))
    value = value.mask((loss == 0) & (gain > 0), 100.0)
    value = value.mask((gain == 0) & (loss > 0), 0.0)
    return value


def macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    line = ema(close, 12) - ema(close, 26)
    signal = ema(line, 9)
    return line, signal, line - signal


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def adx(frame: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Wilder-style ADX and directional indicators using closed OHLC bars."""
    up_move = frame["high"].diff()
    down_move = -frame["low"].diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=frame.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=frame.index,
    )
    average_range = atr(frame, period).replace(0, np.nan)
    plus_di = (
        100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / average_range
    )
    minus_di = (
        100
        * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
        / average_range
    )
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    value = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    # Preserve warm-up NaNs so callers fail closed instead of treating an
    # uninitialized trend-strength indicator as a valid zero reading.
    return value, plus_di, minus_di


def session_vwap(frame: pd.DataFrame) -> pd.Series:
    """Tick-volume session VWAP reset at each UTC calendar day."""
    times = pd.to_datetime(frame["time"], utc=True)
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3
    volume = frame["tick_volume"].astype(float).clip(lower=0)
    session = times.dt.floor("D")
    cumulative_value = (typical * volume).groupby(session).cumsum()
    cumulative_volume = volume.groupby(session).cumsum().replace(0, np.nan)
    return (cumulative_value / cumulative_volume).fillna(typical)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    volume = result["tick_volume"].astype(float)
    volume_median = volume.rolling(50, min_periods=20).median().replace(0, np.nan)
    result["tick_volume_ratio"] = (volume / volume_median).fillna(1.0)
    direction = np.sign(result["close"] - result["open"])
    result["signed_tick_volume"] = volume * direction
    # Fast EMAs are research features for the disabled-by-default M5/M1
    # pullback study. They use only the same closed-bar series as the other
    # indicators.
    result["ema_9"] = ema(result["close"], 9)
    result["ema_21"] = ema(result["close"], 21)
    result["ema_20"] = ema(result["close"], 20)
    result["ema_50"] = ema(result["close"], 50)
    result["ema_200"] = ema(result["close"], 200)
    result["rsi_14"] = rsi(result["close"])
    result["macd"], result["macd_signal"], result["macd_hist"] = macd(result["close"])
    result["atr_14"] = atr(result)
    result["adx_14"], result["plus_di_14"], result["minus_di_14"] = adx(result)
    result["atr_percentile_100"] = result["atr_14"].rolling(100, min_periods=50).rank(pct=True)
    result["session_vwap"] = session_vwap(result)
    result["support_20"] = result["low"].rolling(20, min_periods=20).min()
    result["resistance_20"] = result["high"].rolling(20, min_periods=20).max()
    result["prior_support_20"] = result["low"].shift(1).rolling(20, min_periods=20).min()
    result["prior_resistance_20"] = result["high"].shift(1).rolling(20, min_periods=20).max()
    high_activity = result["tick_volume_ratio"] >= 1.25
    positive_activity = high_activity & (result["signed_tick_volume"] > 0)
    negative_activity = high_activity & (result["signed_tick_volume"] < 0)
    result["high_volume_support_40"] = (
        result["low"].where(positive_activity).shift(1).rolling(40, min_periods=1).min()
    )
    result["high_volume_resistance_40"] = (
        result["high"].where(negative_activity).shift(1).rolling(40, min_periods=1).max()
    )
    result["swing_high_5"] = result["high"].rolling(5, min_periods=5).max()
    result["swing_low_5"] = result["low"].rolling(5, min_periods=5).min()
    result["ema_20_slope"] = result["ema_20"].diff(3)
    # Actual closed-bar EMA crossovers (single-bar events, never stale).
    result["ema_9_cross_up"], result["ema_9_cross_down"] = ema_crossovers(
        result["ema_9"], result["ema_21"],
    )
    return result
