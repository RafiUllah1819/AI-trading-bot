from datetime import UTC, datetime

from goldbot.api.main import _annotate_experimental_execution_scope
from goldbot.config import Settings


def _settings(**updates: object) -> Settings:
    values: dict[str, object] = {
        "rsi_reversal_demo_enabled": True,
        "rsi_sweep_mss_demo_enabled": False,
        "demo_max_signal_age_seconds": 360,
    }
    values.update(updates)
    return Settings(_env_file=None, **values)


def test_scope_distinguishes_shadow_from_connected_rsi_and_marks_conflict() -> None:
    candidates = [
        {
            "event_id": "weighted-sell",
            "pipeline": "WEIGHTED_RESEARCH",
            "strategy_name": "m5_weighted_momentum",
            "source_timeframe": "M5",
            "direction": "SELL",
            "entry": 3636.06,
            "qualification_status": "QUALIFIED",
            "signal_freshness_seconds": 60,
        },
        {
            "event_id": "rsi-buy",
            "pipeline": "RSI_REVERSAL_SHADOW",
            "strategy_name": "m5_rsi14_reversal_shadow",
            "source_timeframe": "M5",
            "direction": "BUY",
            "entry": 3636.06,
            "qualification_status": "QUALIFIED",
            "signal_freshness_seconds": 60,
            "execution_readiness": "RECHECK_TRIGGER",
        },
    ]

    annotated = _annotate_experimental_execution_scope(candidates, settings=_settings())

    assert annotated[0]["execution_scope"] == "SHADOW_ONLY"
    assert annotated[0]["xm_demo_connected"] is False
    assert annotated[1]["execution_scope"] == "XM_DEMO_CONNECTED"
    assert annotated[1]["xm_demo_connected"] is True
    assert annotated[0]["conflicting_signals"][0]["event_id"] == "rsi-buy"
    assert annotated[1]["conflicting_signals"][0]["event_id"] == "weighted-sell"


def test_stale_connected_rsi_card_is_never_displayed_as_executable() -> None:
    candidate = {
        "event_id": "old-rsi",
        "pipeline": "RSI_REVERSAL_SHADOW",
        "strategy_name": "m5_rsi14_reversal_shadow",
        "source_timeframe": "M5",
        "direction": "BUY",
        "qualification_status": "QUALIFIED",
        "signal_freshness_seconds": 361,
        "execution_readiness": "RECHECK_TRIGGER",
        "execution_reason": "Quote is near entry",
    }

    result = _annotate_experimental_execution_scope([candidate], settings=_settings())[0]

    assert result["historical_signal"] is True
    assert result["execution_readiness"] == "MISSED_ENTRY"
    assert "accepts only fresh signals" in result["execution_reason"]


def test_api_recomputes_age_from_the_original_detection_time() -> None:
    candidate = {
        "pipeline": "FIBONACCI_ENGULFING_SHADOW",
        "detection_timestamp": "2026-11-10T08:00:00+00:00",
        "signal_freshness_seconds": 0,
        "qualification_status": "QUALIFIED",
        "execution_readiness": "EXPIRED_OR_INVALID_TIME",
    }
    result = _annotate_experimental_execution_scope(
        [candidate], settings=_settings(), now=datetime(2026, 11, 10, 8, 7, tzinfo=UTC),
    )[0]
    assert result["signal_freshness_seconds"] == 420
    assert result["historical_signal"] is True
    assert result["execution_scope"] == "SHADOW_ONLY"
    assert result["execution_readiness"] == "EXPIRED_OR_INVALID_TIME"
