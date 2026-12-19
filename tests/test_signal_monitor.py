from __future__ import annotations

from unittest.mock import patch

import pytest

from goldbot.config import Settings
from goldbot.experimental.monitor import monitor_forever, run_signal_cycle


def test_monitor_requires_explicit_enablement() -> None:
    settings = Settings(_env_file=None, experimental_signal_feed_enabled=False)
    with pytest.raises(ValueError, match="EXPERIMENTAL_SIGNAL_FEED_ENABLED"):
        run_signal_cycle(settings)


def test_monitor_requires_strategy_pipeline() -> None:
    settings = Settings(
        _env_file=None,
        experimental_signal_feed_enabled=True,
        experimental_phase2_feed_enabled=False,
        experimental_phase5_feed_enabled=False,
        experimental_intraday_confirmation_enabled=False,
    )
    with pytest.raises(ValueError, match="strategy pipeline"):
        run_signal_cycle(settings)


def test_monitor_rejects_excessive_polling() -> None:
    with pytest.raises(ValueError, match="poll_seconds"):
        monitor_forever(Settings(_env_file=None), poll_seconds=1)


def test_monitor_never_imports_order_sending() -> None:
    import inspect

    import goldbot.experimental.monitor as monitor

    source = inspect.getsource(monitor)
    assert "order_send" not in source
    assert '"orders_available": False' in source


def test_monitor_rejects_stale_m5_data(tmp_path) -> None:
    from datetime import UTC, datetime, timedelta
    from unittest.mock import MagicMock

    import pandas as pd

    from goldbot.domain import AccountSnapshot
    from goldbot.experimental import monitor

    now = datetime.now(UTC)
    old_time = pd.Timestamp(now - timedelta(hours=8))
    frame = pd.DataFrame(
        {
            "time": [old_time],
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "tick_volume": [1],
            "spread": [1],
        }
    )
    account = AccountSnapshot(
        login=123,
        server="Test-Demo",
        trade_mode=0,
        trade_allowed=True,
        trade_expert=True,
        balance=10000,
        equity=10000,
        currency="USD",
    )
    gateway = MagicMock()
    gateway.__enter__.return_value = gateway
    gateway.account.return_value = account
    gateway.bars.return_value = frame
    gateway.symbol_spec.return_value = MagicMock(stops_level=0, point=0.01)
    settings = Settings(
        _env_file=None,
        allowed_demo_logins=(123,),
        allowed_demo_servers=("Test-Demo",),
        experimental_signal_feed_enabled=True,
        experimental_phase5_feed_enabled=True,
    )
    with (
        patch.object(monitor, "ReadOnlyMT5Gateway", return_value=gateway),
        pytest.raises(ValueError, match="stale"),
    ):
        run_signal_cycle(settings)
