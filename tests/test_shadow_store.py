from pathlib import Path

from goldbot.paper.shadow import ShadowStore


def test_shadow_store_deduplicates_and_resolves(tmp_path: Path) -> None:
    store = ShadowStore(tmp_path / "shadow.db")
    first_id, first_created = store.add_candidate(
        "GOLD",
        "2026-01-01T10:15:00+00:00",
        "SELL",
        {"feature": 1.0},
        signal_bid=4060.25,
        spread_points=55.0,
    )
    second_id, second_created = store.add_candidate(
        "GOLD", "2026-01-01T10:15:00+00:00", "SELL", {"feature": 1.0}
    )
    assert first_created
    assert not second_created
    assert first_id == second_id
    assert store.counts() == (1, 1, 0)
    recent = store.recent_since("2026-01-01T00:00:00+00:00")
    assert recent[0]["signal_bid"] == 4060.25
    assert recent[0]["record_type"] == "RESEARCH_CANDIDATE"

    store.resolve(first_id, "TARGET", 1.5, "2026-01-01T11:00:00+00:00")
    assert store.counts() == (1, 0, 1)


def test_shadow_store_additively_records_phase2_context(tmp_path: Path) -> None:
    store = ShadowStore(tmp_path / "phase2.db")
    decision_id, created = store.add_phase2_decision(
        symbol="GOLD",
        decision_timestamp="2026-01-01T10:15:00+00:00",
        direction="NO_TRADE",
        market_regime="UNCERTAIN",
        strategy_name=None,
        strategy_version=None,
        structure_events=[],
        entry=None,
        stop=None,
        target=None,
        rejection_reasons=["router abstained"],
        data_snapshot_hash="abc123",
        feature_flags={"phase2_enabled": True},
        features={"m15_atr": 10.0},
    )
    assert created
    assert decision_id
    recent = store.recent(1)[0]
    assert recent["record_type"] == "PHASE2_DECISION"
    assert recent["market_regime"] == "UNCERTAIN"
    assert recent["data_snapshot_hash"] == "abc123"
    assert "router abstained" in recent["rejection_reasons_json"]
