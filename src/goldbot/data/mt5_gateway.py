from __future__ import annotations

import importlib
from datetime import UTC, datetime, timedelta
from types import ModuleType
from typing import Any

import pandas as pd

from goldbot.domain import AccountSnapshot, SymbolSpec, Timeframe


class MT5UnavailableError(RuntimeError):
    pass


class ReadOnlyMT5Gateway:
    """Read-only MT5 adapter. It intentionally defines no order-sending method."""

    def __init__(
        self,
        terminal_path: str | None = None,
        *,
        bar_timestamp_offset_seconds: int = 0,
        tick_timestamp_offset_seconds: int = 0,
    ) -> None:
        if abs(bar_timestamp_offset_seconds) > 43200 or abs(tick_timestamp_offset_seconds) > 43200:
            raise ValueError("invalid MT5 timestamp offset")
        self._terminal_path = terminal_path
        self._bar_timestamp_offset_seconds = bar_timestamp_offset_seconds
        self._tick_timestamp_offset_seconds = tick_timestamp_offset_seconds
        self._mt5: ModuleType | None = None

    def connect(self) -> None:
        try:
            mt5 = importlib.import_module("MetaTrader5")
        except ImportError as exc:
            raise MT5UnavailableError(
                "MetaTrader5 is not installed; install the project with the 'mt5' extra"
            ) from exc
        initialized = (
            mt5.initialize(path=self._terminal_path) if self._terminal_path else mt5.initialize()
        )
        if not initialized:
            raise MT5UnavailableError(f"MT5 initialize failed: {mt5.last_error()}")
        self._mt5 = mt5

    def disconnect(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None

    def __enter__(self) -> ReadOnlyMT5Gateway:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.disconnect()

    def account(self) -> AccountSnapshot | None:
        mt5 = self._require_connection()
        value = mt5.account_info()
        if value is None:
            return None
        return AccountSnapshot(
            login=int(value.login),
            server=str(value.server),
            trade_mode=int(value.trade_mode),
            trade_allowed=bool(value.trade_allowed),
            trade_expert=bool(value.trade_expert),
            balance=float(value.balance),
            equity=float(value.equity),
            currency=str(value.currency),
        )

    def positions(self, symbol: str) -> tuple[Any, ...]:
        """Read open positions for the requested symbol."""
        mt5 = self._require_connection()
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            raise MT5UnavailableError(f"MT5 positions are unavailable: {mt5.last_error()}")
        return tuple(positions)

    def deals(self, start: datetime, end: datetime) -> tuple[Any, ...]:
        """Read broker deal history across a UTC window."""
        mt5 = self._require_connection()
        offset = timedelta(seconds=self._tick_timestamp_offset_seconds)
        deals = mt5.history_deals_get(start + offset, end + offset)
        if deals is None:
            raise MT5UnavailableError(f"MT5 deal history is unavailable: {mt5.last_error()}")
        return tuple(deals)

    def bars(self, symbol: str, timeframe: Timeframe, count: int) -> pd.DataFrame:
        mt5 = self._require_connection()
        mapping = {
            Timeframe.M1: mt5.TIMEFRAME_M1,
            Timeframe.M5: mt5.TIMEFRAME_M5,
            Timeframe.M15: mt5.TIMEFRAME_M15,
            Timeframe.M30: mt5.TIMEFRAME_M30,
            Timeframe.H1: mt5.TIMEFRAME_H1,
            Timeframe.H4: mt5.TIMEFRAME_H4,
            Timeframe.D1: mt5.TIMEFRAME_D1,
        }
        native = mt5.TIMEFRAME_M3 if timeframe == Timeframe.M3 else mapping[timeframe]
        rates = mt5.copy_rates_from_pos(symbol, native, 0, count)
        if rates is None or len(rates) == 0:
            raise MT5UnavailableError(
                f"MT5 returned no {timeframe.value} bars for {symbol}: {mt5.last_error()}"
            )
        frame = pd.DataFrame(rates)
        frame["time"] = pd.to_datetime(frame["time"], unit="s", utc=True) - pd.Timedelta(
            seconds=self._bar_timestamp_offset_seconds
        )
        return frame

    def symbol_spec(self, symbol: str) -> SymbolSpec:
        mt5 = self._require_connection()
        value = mt5.symbol_info(symbol)
        if value is None:
            raise MT5UnavailableError(f"MT5 symbol is unavailable: {symbol}")
        return SymbolSpec(
            name=str(value.name),
            digits=int(value.digits),
            point=float(value.point),
            tick_size=float(value.trade_tick_size),
            tick_value=float(value.trade_tick_value),
            volume_min=float(value.volume_min),
            volume_max=float(value.volume_max),
            volume_step=float(value.volume_step),
            stops_level=int(value.trade_stops_level),
            contract_size=float(getattr(value, "trade_contract_size", 0.0)),
            tick_value_profit=float(
                getattr(value, "trade_tick_value_profit", value.trade_tick_value)
            ),
            tick_value_loss=float(getattr(value, "trade_tick_value_loss", value.trade_tick_value)),
            profit_currency=str(getattr(value, "currency_profit", "")),
        )

    def tick(self, symbol: str) -> dict[str, float | int | str]:
        mt5 = self._require_connection()
        value = mt5.symbol_info_tick(symbol)
        if value is None:
            raise MT5UnavailableError(f"MT5 tick is unavailable: {symbol}")
        return {
            "symbol": symbol,
            "time_msc": int(value.time_msc),
            "bid": float(value.bid),
            "ask": float(value.ask),
            "last": float(value.last),
            "volume": float(value.volume_real),
        }

    def ticks(
        self, symbol: str, start: datetime, end: datetime, *, allow_empty: bool = False,
    ) -> pd.DataFrame:
        """Read native broker ticks over an explicit UTC interval."""
        mt5 = self._require_connection()
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("tick interval must be timezone-aware")
        utc_start = start.astimezone(UTC)
        utc_end = end.astimezone(UTC)
        if utc_start >= utc_end:
            raise ValueError("tick interval start must precede end")
        if utc_end > datetime.now(UTC):
            raise ValueError("tick interval cannot include future time")
        # Some brokers encode server-local wall time in epochs returned by the
        # terminal. Query that same explicit wall-clock interval, then normalize
        # every returned timestamp back to real UTC before exposing the frame.
        broker_start = utc_start + timedelta(seconds=self._tick_timestamp_offset_seconds)
        broker_end = utc_end + timedelta(seconds=self._tick_timestamp_offset_seconds)
        values = mt5.copy_ticks_range(symbol, broker_start, broker_end, mt5.COPY_TICKS_ALL)
        if values is None:
            raise MT5UnavailableError(f"MT5 tick history is unavailable: {mt5.last_error()}")
        frame = pd.DataFrame(values)
        if frame.empty:
            if allow_empty:
                return frame
            raise MT5UnavailableError(f"MT5 returned no ticks for {symbol}")
        frame["time"] = pd.to_datetime(frame["time_msc"], unit="ms", utc=True) - pd.Timedelta(
            seconds=self._tick_timestamp_offset_seconds
        )
        return frame

    def _require_connection(self) -> ModuleType:
        if self._mt5 is None:
            raise MT5UnavailableError("MT5 gateway is not connected")
        return self._mt5
