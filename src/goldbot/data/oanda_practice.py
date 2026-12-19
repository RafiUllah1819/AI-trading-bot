"""Read closed XAU/USD midpoint candles from OANDA Practice."""

from __future__ import annotations

import json
from datetime import datetime
from math import isfinite
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
from pydantic import SecretStr

from goldbot.data.validation import only_closed_bars
from goldbot.domain import Timeframe


def practice_gold_bars(
    token: SecretStr, timeframe: Timeframe, count: int, now: datetime,
) -> pd.DataFrame:
    granularity = "D" if timeframe == Timeframe.D1 else timeframe.value
    params = urlencode({
        "granularity": granularity, "count": min(count, 5000), "price": "M",
        "dailyAlignment": 0, "alignmentTimezone": "UTC",
    })
    request = Request(
        f"https://api-fxpractice.oanda.com/v3/instruments/XAU_USD/candles?{params}",
        headers={"Authorization": f"Bearer {token.get_secret_value()}"},
    )
    try:
        with urlopen(request, timeout=5) as response:
            payload = json.load(response)
        if payload["instrument"] != "XAU_USD" or payload["granularity"] != granularity:
            raise ValueError("Unexpected OANDA instrument or timeframe")
        rows = []
        for bar in payload["candles"]:
            if bar["complete"] is not True:
                continue
            opening, high, low, close = (float(bar["mid"][key]) for key in ("o", "h", "l", "c"))
            if any(not isfinite(price) or price <= 0 for price in (opening, high, low, close)):
                raise ValueError("Invalid OANDA candle price")
            rows.append({
                "time": pd.Timestamp(bar["time"]),
                "open": opening,
                "high": high,
                "low": low,
                "close": close,
                "tick_volume": int(bar["volume"]),
                "spread": float("nan"),
            })
        return only_closed_bars(pd.DataFrame(rows), timeframe, now)
    except HTTPError as exc:
        raise ValueError(f"OANDA Practice candle request returned HTTP {exc.code}") from exc
    except (URLError, OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("OANDA Practice XAU/USD candles are unavailable") from exc
