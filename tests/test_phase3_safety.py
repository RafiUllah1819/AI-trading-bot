from __future__ import annotations

from goldbot.api.main import app
from goldbot.config import Settings


def test_phase3_flags_are_disabled_by_default() -> None:
    settings = Settings(_env_file=None)
    assert not settings.phase3_enabled
    assert not settings.phase3_candidate_ml_enabled
    assert not settings.phase3_paper_trading_enabled
    assert not settings.phase3_dashboard_enabled
    assert not settings.phase4_enabled
    assert not settings.phase4_tick_collection_enabled


def test_api_has_no_order_routes_and_only_explicit_safe_control_mutation() -> None:
    allowed_mutations = {
        ("/api/micro-scalper/direction-control", "POST"),
        ("/api/demo-strategies/switch", "POST"),
    }
    for route in app.routes:
        methods = getattr(route, "methods", set())
        path = str(getattr(route, "path", ""))
        mutations = {method for method in methods if method in {"POST", "PUT", "PATCH", "DELETE"}}
        assert {(path, method) for method in mutations} <= allowed_mutations
        assert "order" not in path.lower()
