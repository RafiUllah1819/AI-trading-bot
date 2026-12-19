from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from goldbot.experimental import ema915_base


@pytest.mark.parametrize(("sign", "angle_ok", "expected"), [
    (1, True, True), (1, False, False), (-1, False, True),
])
def test_ema915_base_break_uses_closed_candle_and_buy_angle(
    monkeypatch: pytest.MonkeyPatch, sign: int, angle_ok: bool, expected: bool,
) -> None:
    start = datetime(2026, 12, 7, tzinfo=UTC)
    bar = timedelta(minutes=5)
    frame = pd.DataFrame({
        "time": [start + i * bar for i in range(5)],
        "open": [100] * 5,
        "close": [100, 100, 100, 100 + sign, 100 + sign],
        "high": [100.2] * 3 + [101.05 if sign == 1 else 100.05] * 2,
        "low": [99.8] * 3 + [99.95 if sign == 1 else 98.95] * 2,
    })
    monkeypatch.setattr(ema915_base, "atr", lambda data, span: pd.Series([1.] * len(data)))
    slow_change = 1 if angle_ok else 0
    monkeypatch.setattr(
        ema915_base, "ema", lambda series, span: pd.Series(
            [100 - sign] * 3 + [100 + 2 * sign] * 2 if span == 9
            else [100] * 3 + [100 + slow_change * sign] * 2,
        )[:len(series)],
    )
    assert ema915_base.ema915_base_signals(frame.iloc[:3], 0.01, 2) == {}
    signals = ema915_base.ema915_base_signals(frame, 0.01, 2)
    wanted = {start + 4 * bar: ema915_base.BaseBreak(sign, 99.79 if sign == 1 else 100.21)}
    assert signals == (wanted if expected else {})
