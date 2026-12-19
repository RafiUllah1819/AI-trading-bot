"""The dashboard's demo label must follow the settings the demo monitor uses."""

import pytest

from goldbot.api.main import _demo_strategies
from goldbot.config import Settings
from goldbot.execution.shadow_pullbacks import PULLBACK_DEMO_STRATEGIES

MOMENTUM = ("m15_momentum_optional_h1", "m30_weighted_momentum_research")


@pytest.mark.parametrize(("updates", "expected"), [
    ({}, list(MOMENTUM)),
    ({"demo_portfolio_strategies": ()}, None),
    ({"demo_shadow_pullbacks_enabled": True}, list(MOMENTUM)),
    ({"demo_shadow_portfolio_enabled": False, "demo_shadow_pullbacks_enabled": True},
     list(PULLBACK_DEMO_STRATEGIES)),
    ({"demo_shadow_portfolio_enabled": False}, None),
    ({"demo_auto_execution_enabled": False}, []),
    ({"demo_unprotected_test_mode": True}, []),
])
def test_demo_label_follows_the_demo_settings(
    updates: dict[str, object], expected: list[str] | None,
) -> None:
    values: dict[str, object] = {
        "demo_auto_execution_enabled": True,
        "demo_shadow_portfolio_enabled": True,
        "demo_shadow_pullbacks_enabled": False,
        "demo_unprotected_test_mode": False,
        "demo_portfolio_strategies": MOMENTUM,
    }
    assert _demo_strategies(Settings(_env_file=None, **{**values, **updates})) == expected
