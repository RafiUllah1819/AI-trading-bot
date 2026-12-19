from datetime import UTC, datetime
from io import BytesIO
from unittest.mock import MagicMock

import pandas as pd
from pydantic import SecretStr

from goldbot.api import main
from goldbot.config import Settings
from goldbot.data import oanda_practice
from goldbot.data.mt5_gateway import MT5UnavailableError
from goldbot.domain import Timeframe

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
TOKEN = SecretStr("test-practice-token")


def test_practice_request_returns_only_closed_gold_midpoint_bars(monkeypatch):
    response = BytesIO(b"""{
      "instrument": "XAU_USD", "granularity": "M5",
      "candles": [
        {"time": "2026-12-16T11:55:00Z", "complete": true, "volume": 10,
         "mid": {"o":"3700", "h":"3705", "l":"3699", "c":"3704"}},
        {"time": "2026-12-16T12:00:00Z", "complete": false, "volume": 5,
         "mid": {"o":"3704", "h":"3706", "l":"3702", "c":"3703"}}
      ]
    }""")
    fetch = MagicMock(return_value=response)
    monkeypatch.setattr(oanda_practice, "urlopen", fetch)
    bars = oanda_practice.practice_gold_bars(TOKEN, Timeframe.M5, 30, NOW)
    request = fetch.call_args.args[0]
    assert request.full_url.startswith("https://api-fxpractice.oanda.com/v3/instruments/XAU_USD/")
    assert request.get_method() == "GET"
    assert list(bars["close"]) == [3704.0]
    assert bars["spread"].isna().all()


def test_chart_uses_backup_on_xm_outage_and_returns_to_xm(monkeypatch):
    mt5 = MagicMock()
    monkeypatch.setattr(main, "ReadOnlyMT5Gateway", mt5)
    mt5.return_value.__enter__.side_effect = MT5UnavailableError("offline")
    frame = pd.DataFrame({
        "time": [NOW.replace(hour=11, minute=55)], "open": [3700.0], "close": [3704.0],
        "high": [3705.0], "low": [3699.0], "tick_volume": [10], "spread": [50],
    })
    backup = MagicMock(return_value=frame)
    monkeypatch.setattr(main, "practice_gold_bars", backup)
    settings = Settings(_env_file=None, symbol="GOLD", oanda_practice_token=TOKEN)
    monkeypatch.setattr(main, "validated_quote_age", lambda *args, **kwargs: 0.0)

    assert main._chart_data(settings, Timeframe.M5, 30, NOW)[1:] == ("OANDA_PRACTICE", None)
    mt5.return_value.__enter__.side_effect = None
    gateway = mt5.return_value.__enter__.return_value
    gateway.bars.return_value = frame
    gateway.tick.return_value = {"time_msc": int(NOW.timestamp() * 1000)}

    assert main._chart_data(settings, Timeframe.M5, 30, NOW)[1:] == ("MT5", None)
    backup.assert_called_once()

    gateway.tick.side_effect = MT5UnavailableError("no fresh XM quote")
    assert main._chart_data(settings, Timeframe.M5, 30, NOW)[1:] == ("OANDA_PRACTICE", None)
    backup.side_effect = ValueError("backup unavailable")
    retained, source, notice = main._chart_data(settings, Timeframe.M5, 30, NOW)
    assert source == "MT5"
    assert notice is not None and "last saved XM candles" in notice
    assert list(retained["close"]) == [3704.0]
