"""GOLD_HEDGING_V1 - Isolated hedging strategy implementation.

This strategy operates completely independently from all existing strategies:
- Separate configuration namespace (GOLDBOT_HEDGING_*)
- Separate magic number for position identification
- Separate shadow database
- Separate API endpoints
- Shadow-only by default, never promotes to execution
- Cannot close, modify, or interfere with positions from other strategies
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.phase2.domain import MarketRegime, StructureEvent
from goldbot.phase2.strategies import primary_value


class HedgingDirection(Enum):
    """Hedging-specific direction types."""
    HEDGE_BUY = "HEDGE_BUY"      # Hedge against existing SELL position
    HEDGE_SELL = "HEDGE_SELL"    # Hedge against existing BUY position
    NEUTRAL = "NEUTRAL"


@dataclass(frozen=True)
class HedgingCandidate:
    """Immutable hedging candidate - never executes, only shadows."""
    event_id: str
    strategy_name: str
    strategy_version: str
    direction: HedgingDirection
    hedge_against_direction: str  # "BUY" or "SELL" - the position being hedged
    entry: float
    stop_loss: float
    take_profit: float
    reward_risk: float
    detection_timestamp: str
    expiry: str
    qualification_status: str  # Always "SHADOW_QUALIFIED" for hedging
    market_regime: str
    signal_freshness_seconds: float
    rejection_reasons: list[str]
    expiry_bars: int
    invalidation: list[str]
    risk_warnings: list[str]
    existing_position_ticket: int | None = None
    existing_position_volume: float | None = None
    existing_position_profit: float | None = None
    hedge_ratio: float = 1.0  # Volume ratio vs existing position
    research_only: bool = True
    orders_available: bool = False


class HedgingV1Strategy:
    """GOLD_HEDGING_V1 - Isolated hedging strategy for research only.

    This strategy identifies hedging opportunities when:
    1. An existing position from another strategy is in significant drawdown
    2. Market structure shows a high-probability counter-move
    3. The hedge would have favorable risk/reward

    CRITICAL: This strategy is SHADOW-ONLY and NEVER executes orders.
    It cannot modify, close, or interfere with any existing positions.
    """

    strategy_id = "gold_hedging_v1"
    version = "1.0.0-research"

    def __init__(self, reward_risk: float = 1.5, settings: Settings | None = None) -> None:
        self.reward_risk = reward_risk
        self.settings = settings or Settings()
        # Load hedging-specific settings
        self.enabled = self.settings.hedging_v1_enabled
        self.magic_number = self.settings.hedging_v1_magic_number
        self.min_drawdown_usd = self.settings.hedging_v1_min_drawdown_usd
        self.max_hedge_ratio = self.settings.hedging_v1_max_hedge_ratio
        self.min_reward_risk = self.settings.hedging_v1_min_reward_risk
        self.max_hedge_age_bars = self.settings.hedging_v1_max_hedge_age_bars
        self.require_structure_confirmation = (
            self.settings.hedging_v1_require_structure_confirmation
        )
        self.shadow_only = self.settings.hedging_v1_shadow_only
        self.allowed_existing_magic_numbers = (
            self.settings.hedging_v1_allowed_existing_magic_numbers
        )

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
        *,
        positions: tuple[Any, ...] | None = None,
    ) -> HedgingCandidate:
        """Evaluate hedging opportunity - always returns shadow candidate."""
        rejections: list[str] = []
        if not self.enabled or not self.shadow_only:
            return self._default_candidate(["Hedging V1 requires enabled shadow mode"])

        if positions is None:
            positions = self._get_existing_positions()
        existing_positions: list[dict[str, Any]] = [
            {
                "ticket": int(pos.ticket),
                "direction": "BUY" if int(pos.type) == 0 else "SELL",
                "volume": float(pos.volume),
                "profit": float(pos.profit),
            }
            for pos in positions
            if int(pos.magic) in self.allowed_existing_magic_numbers and int(pos.type) in (0, 1)
        ]
        if not existing_positions:
            return self._default_candidate(["No open positions match the hedging allowlist."])

        # Find qualifying positions to hedge
        hedge_opportunities = self._find_hedge_opportunities(existing_positions, row, regime)
        if not hedge_opportunities:
            if all(position["profit"] > -self.min_drawdown_usd for position in existing_positions):
                rejections.append("No eligible position has reached the minimum drawdown.")
            else:
                rejections.append("The hedge did not pass market-structure confirmation.")

        # Default candidate (will be replaced if opportunity found)
        candidate = self._default_candidate(rejections)

        if hedge_opportunities and not rejections:
            # Take the best opportunity (largest drawdown with structure confirmation)
            best = max(hedge_opportunities, key=lambda x: x["score"])
            candidate = self._build_candidate(best, row, regime)

        return candidate

    def _get_existing_positions(self) -> tuple[Any, ...]:
        """Read existing positions from MT5 - READ ONLY."""
        try:
            with ReadOnlyMT5Gateway(
                self.settings.mt5_path,
                bar_timestamp_offset_seconds=self.settings.mt5_bar_timestamp_offset_seconds,
            ) as gateway:
                return gateway.positions(self.settings.symbol)
        except Exception:
            return ()

    def _find_hedge_opportunities(
        self,
        positions: list[dict[str, Any]],
        row: pd.Series,
        regime: MarketRegime
    ) -> list[dict[str, Any]]:
        """Find positions that qualify for hedging."""
        opportunities = []

        for pos in positions:
            # Check drawdown threshold
            if pos["profit"] > -self.min_drawdown_usd:
                continue  # Not enough drawdown to warrant hedge

            # Determine hedge direction (opposite of existing position)
            hedge_direction = (
                HedgingDirection.HEDGE_BUY if pos["direction"] == "SELL"
                else HedgingDirection.HEDGE_SELL
            )

            # Check market structure for confirmation
            structure_score = self._assess_structure(row, hedge_direction, regime)
            if self.require_structure_confirmation and structure_score < 0.6:
                continue

            # Calculate hedge parameters
            hedge_volume = min(
                pos["volume"] * self.max_hedge_ratio,
                self.settings.demo_max_lot
            )

            # Score based on drawdown, structure, and risk/reward
            score = (
                abs(pos["profit"]) / self.min_drawdown_usd * 0.4 +
                structure_score * 0.4 +
                min(self.reward_risk / self.min_reward_risk, 2.0) * 0.2
            )

            opportunities.append({
                "position": pos,
                "hedge_direction": hedge_direction,
                "hedge_volume": hedge_volume,
                "structure_score": structure_score,
                "score": score,
            })

        return opportunities

    def _assess_structure(
        self,
        row: pd.Series,
        hedge_direction: HedgingDirection,
        regime: MarketRegime
    ) -> float:
        """Assess market structure for hedging confirmation."""
        score = 0.0

        # Get key indicators
        close = primary_value(row, "close")
        ema20 = primary_value(row, "ema_20")
        ema50 = primary_value(row, "ema_50")
        rsi = primary_value(row, "rsi_14")
        macd = primary_value(row, "macd_hist")
        adx = primary_value(row, "adx_14")
        atr = primary_value(row, "atr_14")

        if any(v is None or not np.isfinite(v) for v in [close, ema20, ema50, rsi, macd, adx, atr]):
            return 0.0

        # Structure confirmation for hedge direction
        if hedge_direction == HedgingDirection.HEDGE_BUY:
            # Looking for BUY setup to hedge SELL position
            if close > ema20 > ema50:
                score += 0.3
            if macd > 0:
                score += 0.2
            if rsi < 70 and rsi > 30:  # Not overextended
                score += 0.2
            if adx > 20:  # Trending
                score += 0.2
            if regime in (MarketRegime.TRENDING_UP, MarketRegime.VOLATILITY_EXPANSION):
                score += 0.1
        else:
            # Looking for SELL setup to hedge BUY position
            if close < ema20 < ema50:
                score += 0.3
            if macd < 0:
                score += 0.2
            if rsi > 30 and rsi < 70:
                score += 0.2
            if adx > 20:
                score += 0.2
            if regime in (MarketRegime.TRENDING_DOWN, MarketRegime.VOLATILITY_EXPANSION):
                score += 0.1

        return min(score, 1.0)

    def _build_candidate(
        self,
        opportunity: dict[str, Any],
        row: pd.Series,
        regime: MarketRegime
    ) -> HedgingCandidate:
        """Build hedging candidate from opportunity."""
        pos = opportunity["position"]
        hedge_direction = opportunity["hedge_direction"]
        hedge_volume = opportunity["hedge_volume"]

        # Get current market price for entry
        close = primary_value(row, "close")
        atr = primary_value(row, "atr_14") or 1.0

        # Calculate entry, stop, target
        if hedge_direction == HedgingDirection.HEDGE_BUY:
            entry = close
            stop_distance = atr * 1.5
            stop_loss = entry - stop_distance
            take_profit = entry + stop_distance * self.reward_risk
        else:
            entry = close
            stop_distance = atr * 1.5
            stop_loss = entry + stop_distance
            take_profit = entry - stop_distance * self.reward_risk

        now = datetime.now(UTC)
        decision_time = pd.Timestamp(row.get("decision_time", now)).to_pydatetime()
        event_id = self._generate_event_id(pos["ticket"], hedge_direction, decision_time)

        return HedgingCandidate(
            event_id=event_id,
            strategy_name=self.strategy_id,
            strategy_version=self.version,
            direction=hedge_direction,
            hedge_against_direction=pos["direction"],
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reward_risk=self.reward_risk,
            detection_timestamp=now.isoformat(),
            expiry=(now + timedelta(hours=4)).isoformat(),
            qualification_status="SHADOW_QUALIFIED",
            market_regime=regime.value,
            signal_freshness_seconds=0.0,
            rejection_reasons=[],
            expiry_bars=self.max_hedge_age_bars,
            invalidation=[f"Price moves against hedge by {stop_distance:.2f}"],
            risk_warnings=[
                f"Hedging {pos['direction']} position #{pos['ticket']} "
                f"with ${abs(pos['profit']):.2f} drawdown",
                "SHADOW ONLY - No execution possible",
                "Cannot modify or close existing position",
            ],
            existing_position_ticket=pos["ticket"],
            existing_position_volume=pos["volume"],
            existing_position_profit=pos["profit"],
            hedge_ratio=hedge_volume / pos["volume"] if pos["volume"] > 0 else 0,
        )

    def _default_candidate(self, rejections: list[str]) -> HedgingCandidate:
        """Return default unqualified candidate."""
        now = datetime.now(UTC)
        return HedgingCandidate(
            event_id="none",
            strategy_name=self.strategy_id,
            strategy_version=self.version,
            direction=HedgingDirection.NEUTRAL,
            hedge_against_direction="NONE",
            entry=0.0,
            stop_loss=0.0,
            take_profit=0.0,
            reward_risk=0.0,
            detection_timestamp=now.isoformat(),
            expiry=(now + timedelta(hours=1)).isoformat(),
            qualification_status="REJECTED",
            market_regime="UNKNOWN",
            signal_freshness_seconds=0.0,
            rejection_reasons=rejections or ["No hedging opportunity"],
            expiry_bars=0,
            invalidation=[],
            risk_warnings=["SHADOW ONLY - No execution possible"],
        )

    def _generate_event_id(self, ticket: int, direction: HedgingDirection, now: datetime) -> str:
        """Generate unique event ID for hedging candidate."""
        identity = f"hedge_v1|{ticket}|{direction.value}|{int(now.timestamp())}"
        return hashlib.sha256(identity.encode()).hexdigest()[:24]


def build_hedging_candidate(
    settings: Settings,
    existing_position_ticket: int,
    hedge_direction: HedgingDirection,
    entry: float,
    stop_loss: float,
    take_profit: float,
    reward_risk: float,
    hedge_ratio: float = 1.0,
) -> HedgingCandidate:
    """Build a hedging candidate for shadow tracking."""
    now = datetime.now(UTC)
    event_id = hashlib.sha256(
        f"hedge_v1|{existing_position_ticket}|{hedge_direction.value}|{int(now.timestamp())}".encode()
    ).hexdigest()[:24]

    return HedgingCandidate(
        event_id=event_id,
        strategy_name="gold_hedging_v1",
        strategy_version="1.0.0-research",
        direction=hedge_direction,
        hedge_against_direction="BUY" if hedge_direction == HedgingDirection.HEDGE_SELL else "SELL",
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        reward_risk=reward_risk,
        detection_timestamp=now.isoformat(),
        expiry=(now + timedelta(hours=4)).isoformat(),
        qualification_status="SHADOW_QUALIFIED",
        market_regime="HEDGING_RESEARCH",
        signal_freshness_seconds=0.0,
        rejection_reasons=[],
        expiry_bars=settings.hedging_v1_max_hedge_age_bars,
        invalidation=["Price moves against hedge"],
        risk_warnings=[
            f"Hedging position #{existing_position_ticket}",
            f"Hedge ratio: {hedge_ratio:.2f}",
            "SHADOW ONLY - No execution possible",
        ],
        existing_position_ticket=existing_position_ticket,
        hedge_ratio=hedge_ratio,
    )
