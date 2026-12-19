"""Canonical Pakistan-time research sessions for micro-scalper diagnostics."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

PKT = ZoneInfo("Asia/Karachi")
SESSION_ORDER = ("MORNING", "AFTERNOON", "EVENING", "OUTSIDE")


def pkt_session(value: str | datetime) -> str:
    """Classify an aware timestamp using the predeclared PKT research windows."""
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if stamp.tzinfo is None:
        raise ValueError("session timestamps must be timezone-aware")
    local = stamp.astimezone(PKT)
    minute = local.hour * 60 + local.minute
    if 7 * 60 <= minute < 11 * 60:
        return "MORNING"
    if 13 * 60 <= minute < 17 * 60:
        return "AFTERNOON"
    if 18 * 60 <= minute < 22 * 60:
        return "EVENING"
    return "OUTSIDE"


def pkt_iso(value: str | datetime) -> str:
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if stamp.tzinfo is None:
        raise ValueError("PKT conversion requires a timezone-aware timestamp")
    return stamp.astimezone(PKT).isoformat()
