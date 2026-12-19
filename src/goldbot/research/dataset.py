from __future__ import annotations

import pandas as pd

from goldbot.data.integrity import require_complete_history
from goldbot.data.validation import TIMEFRAME_DURATION
from goldbot.domain import Timeframe
from goldbot.features.indicators import add_features

FEATURE_COLUMNS = (
    "ema_9",
    "ema_21",
    "ema_20",
    "ema_50",
    "ema_200",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "atr_14",
    "adx_14",
    "plus_di_14",
    "minus_di_14",
    "atr_percentile_100",
    "session_vwap",
    "support_20",
    "resistance_20",
    "prior_support_20",
    "prior_resistance_20",
    "tick_volume_ratio",
    "signed_tick_volume",
    "high_volume_support_40",
    "high_volume_resistance_40",
    "swing_high_5",
    "swing_low_5",
    "ema_20_slope",
    "ema_9_cross_up",
    "ema_9_cross_down",
)


def _context_frame(frame: pd.DataFrame, timeframe: Timeframe) -> pd.DataFrame:
    enriched = add_features(frame)
    prefix = timeframe.value.lower()
    result = enriched[["time", "close", *FEATURE_COLUMNS]].copy()
    result["available_time"] = (
        pd.to_datetime(result["time"], utc=True) + TIMEFRAME_DURATION[timeframe]
    )
    result = result.drop(columns="time")
    return result.rename(columns={name: f"{prefix}_{name}" for name in ("close", *FEATURE_COLUMNS)})


def _m30_context(frame: pd.DataFrame) -> pd.DataFrame:
    indexed = frame.copy()
    indexed["time"] = pd.to_datetime(indexed["time"], utc=True)
    indexed = indexed.set_index("time").sort_index()
    grouped = indexed.resample("30min", label="left", closed="left")
    result = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        tick_volume=("tick_volume", "sum"),
        spread=("spread", "last"),
    )
    result["bar_count"] = grouped["close"].count()
    result = result[result["bar_count"] == 2].drop(columns="bar_count").reset_index()
    enriched = add_features(result)
    context = enriched[["time", "close", *FEATURE_COLUMNS]].copy()
    context["available_time"] = pd.to_datetime(context["time"], utc=True) + pd.to_timedelta(
        30, unit="m"
    )
    return context.drop(columns="time").rename(
        columns={name: f"m30_{name}" for name in ("close", *FEATURE_COLUMNS)}
    )


def build_multitimeframe_table(bars: dict[Timeframe, pd.DataFrame]) -> pd.DataFrame:
    """Join only H1/H4 candles that were closed at each M15 decision time."""
    required_timeframes = {Timeframe.M15, Timeframe.H1, Timeframe.H4}
    missing = required_timeframes.difference(bars)
    if missing:
        raise ValueError(f"missing timeframes: {sorted(item.value for item in missing)}")

    m15 = add_features(bars[Timeframe.M15]).copy()
    m15["decision_time"] = pd.to_datetime(m15["time"], utc=True) + TIMEFRAME_DURATION[Timeframe.M15]
    m15["m15_close"] = m15["close"]
    m15 = m15.rename(columns={name: f"m15_{name}" for name in FEATURE_COLUMNS})
    m15 = m15.sort_values("decision_time")

    result = m15
    m30 = _m30_context(bars[Timeframe.M15]).sort_values("available_time")
    result = pd.merge_asof(
        result,
        m30,
        left_on="decision_time",
        right_on="available_time",
        direction="backward",
        allow_exact_matches=True,
    ).drop(columns="available_time")
    for timeframe in (Timeframe.H1, Timeframe.H4):
        context = _context_frame(bars[timeframe], timeframe).sort_values("available_time")
        result = pd.merge_asof(
            result,
            context,
            left_on="decision_time",
            right_on="available_time",
            direction="backward",
            allow_exact_matches=True,
        ).drop(columns="available_time")
    required = [column for column in result.columns if "high_volume_" not in column]
    return result.dropna(subset=required).reset_index(drop=True)


def _phase1_context(
    frame: pd.DataFrame,
    *,
    prefix: str,
    duration: pd.Timedelta,
) -> pd.DataFrame:
    enriched = add_features(frame)
    result = enriched[["time", "close", *FEATURE_COLUMNS]].copy()
    result[f"{prefix}_bar_time"] = pd.to_datetime(result["time"], utc=True)
    result[f"{prefix}_available_time"] = result[f"{prefix}_bar_time"] + duration
    result = result.drop(columns="time")
    return result.rename(columns={name: f"{prefix}_{name}" for name in ("close", *FEATURE_COLUMNS)})


def _phase1_m30_from_m5(frame: pd.DataFrame) -> pd.DataFrame:
    indexed = frame.copy()
    indexed["time"] = pd.to_datetime(indexed["time"], utc=True)
    indexed = indexed.set_index("time").sort_index()
    index_times = pd.DatetimeIndex(indexed.index)
    indexed["slot_aligned"] = (
        (index_times.minute % 5 == 0) & (index_times.second == 0) & (index_times.microsecond == 0)
    )
    grouped = indexed.resample("30min", label="left", closed="left")
    result = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        tick_volume=("tick_volume", "sum"),
        spread=("spread", "last"),
    )
    result["source_count"] = grouped["close"].count()
    result["source_aligned"] = grouped["slot_aligned"].all()
    result = (
        result[(result["source_count"] == 6) & result["source_aligned"]]
        .drop(columns=["source_count", "source_aligned"])
        .reset_index()
    )
    return _phase1_context(
        result,
        prefix="m30",
        duration=pd.Timedelta(minutes=30),
    )


def build_phase1_point_in_time_table(
    bars: dict[Timeframe, pd.DataFrame],
    *,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build an M5 decision table using only context available at each decision time."""
    required_timeframes = {Timeframe.M5, Timeframe.M15, Timeframe.H1, Timeframe.H4}
    missing = required_timeframes.difference(bars)
    if missing:
        raise ValueError(f"missing timeframes: {sorted(item.value for item in missing)}")
    reference = (as_of or pd.Timestamp.now(tz="UTC")).to_pydatetime()
    clean = {
        timeframe: require_complete_history(bars[timeframe], timeframe, now=reference)
        for timeframe in required_timeframes
    }

    m5_enriched = add_features(clean[Timeframe.M5])
    anchor_columns = [
        "time",
        "open",
        "high",
        "low",
        "close",
        "tick_volume",
        "spread",
        *FEATURE_COLUMNS,
    ]
    result = m5_enriched[anchor_columns].copy()
    result["decision_time"] = pd.to_datetime(result["time"], utc=True) + pd.Timedelta(minutes=5)
    result = result.rename(
        columns={name: f"m5_{name}" for name in anchor_columns if name != "time"}
    ).rename(columns={"time": "m5_bar_time"})
    result["m5_available_time"] = result["decision_time"]
    result = result.sort_values("decision_time")

    contexts = [
        (
            _phase1_context(
                clean[Timeframe.M15],
                prefix="m15",
                duration=pd.Timedelta(minutes=15),
            ),
            pd.Timedelta(minutes=15),
        ),
        (_phase1_m30_from_m5(clean[Timeframe.M5]), pd.Timedelta(minutes=30)),
        (
            _phase1_context(
                clean[Timeframe.H1],
                prefix="h1",
                duration=pd.Timedelta(hours=1),
            ),
            pd.Timedelta(hours=1),
        ),
        (
            _phase1_context(
                clean[Timeframe.H4],
                prefix="h4",
                duration=pd.Timedelta(hours=4),
            ),
            pd.Timedelta(hours=4),
        ),
    ]
    for context, maximum_age in contexts:
        available_column = next(
            column for column in context.columns if column.endswith("_available_time")
        )
        result = pd.merge_asof(
            result,
            context.sort_values(available_column),
            left_on="decision_time",
            right_on=available_column,
            direction="backward",
            allow_exact_matches=True,
        )
        leaked = result[available_column].notna() & (
            result[available_column] > result["decision_time"]
        )
        if leaked.any():
            raise AssertionError(f"future context leaked through {available_column}")
        stale = result[available_column].notna() & (
            result["decision_time"] - result[available_column] >= maximum_age
        )
        result = result.loc[~stale].copy()

    availability = [
        "m5_available_time",
        "m15_available_time",
        "m30_available_time",
        "h1_available_time",
        "h4_available_time",
    ]
    required = [
        column
        for column in result.columns
        if "high_volume_" not in column and column not in {"m5_bar_time"}
    ]
    result = result.dropna(subset=required).reset_index(drop=True)
    if any((result[column] > result["decision_time"]).any() for column in availability):
        raise AssertionError("point-in-time availability invariant failed")
    return result
