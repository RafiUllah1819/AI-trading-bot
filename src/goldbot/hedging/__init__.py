"""GOLD_HEDGING_V1 - Isolated hedging strategy module.

This module implements a separate hedging strategy that operates independently
from all existing strategies. It is shadow-only by default and cannot interfere
with existing strategy execution or position management.
"""

from goldbot.hedging.hedging_v1 import HedgingCandidate, HedgingV1Strategy, build_hedging_candidate

__all__ = [
    "HedgingV1Strategy",
    "HedgingCandidate",
    "build_hedging_candidate",
]