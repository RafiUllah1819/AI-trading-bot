from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any


def _json_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"cannot serialize {type(value).__name__}")


class AuditLog:
    def __init__(self, path: Path) -> None:
        self._path = path

    def append(self, event_type: str, payload: Any) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "logged_at": datetime.now().astimezone().isoformat(),
            "event_type": event_type,
            "payload": payload,
        }
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=_json_default, separators=(",", ":")))
            handle.write("\n")
