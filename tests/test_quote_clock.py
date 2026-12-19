from datetime import UTC, datetime

import pytest

from goldbot.data.quote_clock import quote_age_seconds, validated_quote_age

NOW = datetime(2026, 11, 12, 17, 53, 53, tzinfo=UTC)


def ms(seconds: float) -> int:
    return int(seconds * 1000)


def test_verified_plus_two_hours_offset():
    tick_ms = ms(NOW.timestamp() + 7200)
    assert abs(validated_quote_age(tick_ms, NOW, 7200, 15)) < 0.01


def test_default_fails_closed_for_future_broker_tick():
    with pytest.raises(ValueError):
        validated_quote_age(ms(NOW.timestamp() + 7200), NOW, 0, 15)


def test_old_tick_still_fails_with_offset():
    with pytest.raises(ValueError):
        validated_quote_age(ms(NOW.timestamp() + 7200 - 120), NOW, 7200, 15)


def test_not_any_future_offset_is_valid():
    with pytest.raises(ValueError):
        validated_quote_age(ms(NOW.timestamp() + 8000), NOW, 7200, 15)


def test_invalid_offset_rejected():
    with pytest.raises(ValueError):
        quote_age_seconds(ms(NOW.timestamp()), NOW, 50000)
