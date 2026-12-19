from datetime import UTC, datetime

import pytest

from goldbot.scalper.sessions import pkt_iso, pkt_session


@pytest.mark.parametrize(
    ("stamp", "expected"),
    [
        ("2026-11-24T02:00:00+00:00", "MORNING"),
        ("2026-11-24T05:59:59+00:00", "MORNING"),
        ("2026-11-24T06:00:00+00:00", "OUTSIDE"),
        ("2026-11-24T08:00:00+00:00", "AFTERNOON"),
        ("2026-11-24T12:00:00+00:00", "OUTSIDE"),
        ("2026-11-24T13:00:00+00:00", "EVENING"),
        ("2026-11-24T17:00:00+00:00", "OUTSIDE"),
    ],
)
def test_pkt_session_boundaries(stamp: str, expected: str) -> None:
    assert pkt_session(stamp) == expected


def test_pkt_conversion_is_explicit_utc_plus_five() -> None:
    assert pkt_iso(datetime(2026, 11, 24, 13, tzinfo=UTC)).endswith("18:00:00+05:00")


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        pkt_session(datetime(2026, 11, 24, 7))
