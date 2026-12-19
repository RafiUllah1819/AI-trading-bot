from __future__ import annotations

from datetime import UTC

import numpy as np
import pandas as pd

from goldbot.analysis.levels import (
    classify_price_action,
    detect_price_zones,
    nearest_opposing_zone,
)
from goldbot.analysis.scoring import direction_score, entry_score
from goldbot.domain import AnalysisResult, Decision, LevelZone, Timeframe, TradePlan
from goldbot.features.indicators import add_features


class MultiTimeframeAnalyzer:
    """Transparent Phase-1 analyzer; technical scores are not probabilities."""

    def __init__(
        self,
        min_reward_risk: float = 1.5,
        max_spread_points: int = 80,
        minimum_target_distance: float = 0.0,
    ) -> None:
        self._minimum_rr = min_reward_risk
        self._max_spread_points = max_spread_points
        self._minimum_target_distance = minimum_target_distance

    def analyze(self, symbol: str, bars: dict[Timeframe, pd.DataFrame]) -> AnalysisResult:
        required_timeframes = {Timeframe.M15, Timeframe.H1, Timeframe.H4}
        missing = required_timeframes.difference(bars)
        if missing:
            names = ", ".join(sorted(item.value for item in missing))
            raise ValueError(f"missing required timeframes: {names}")

        enriched = {timeframe: add_features(frame) for timeframe, frame in bars.items()}
        for timeframe, frame in enriched.items():
            if len(frame) < 210:
                raise ValueError(f"at least 210 closed {timeframe.value} bars are required")
            if (
                frame.iloc[-1][["ema_20", "ema_50", "ema_200", "atr_14", "rsi_14", "macd_hist"]]
                .isna()
                .any()
            ):
                raise ValueError(f"{timeframe.value} indicators are not ready")

        h4 = enriched[Timeframe.H4].iloc[-1]
        h1 = enriched[Timeframe.H1].iloc[-1]
        m15 = enriched[Timeframe.M15].iloc[-1]

        zones = tuple(
            zone
            for timeframe in (Timeframe.H4, Timeframe.H1, Timeframe.M15)
            for zone in detect_price_zones(enriched[timeframe], timeframe)
        )
        volume_zones = tuple(
            zone
            for timeframe in (Timeframe.H4, Timeframe.H1, Timeframe.M15)
            for zone in detect_price_zones(enriched[timeframe], timeframe, require_high_volume=True)
        )
        price_action = classify_price_action(enriched[Timeframe.M15])

        h4_score = direction_score(h4)
        h1_score = direction_score(h1)
        m15_score = entry_score(m15)
        combined = float(np.clip(0.45 * h4_score + 0.35 * h1_score + 0.20 * m15_score, -1, 1))

        regime = self._regime(h4, h4_score)
        reasons: list[str] = [
            f"H4 regime is {regime}",
            f"H1 directional score is {h1_score:+.2f}",
            f"M15 entry score is {m15_score:+.2f}",
            f"M15 price action is {price_action}",
        ]
        blockers: list[str] = []

        alignment = np.sign(h4_score) == np.sign(h1_score) and abs(h4_score) >= 0.25
        if not alignment:
            blockers.append("H4 and H1 direction are not sufficiently aligned")
        if abs(m15_score) < 0.20:
            blockers.append("M15 entry confirmation is incomplete")
        if np.sign(m15_score) != np.sign(combined) and abs(m15_score) >= 0.20:
            blockers.append("M15 momentum opposes the higher-timeframe direction")

        atr_value = float(m15["atr_14"])
        if atr_value <= 0:
            blockers.append("M15 volatility estimate is invalid")
        spread_points = float(m15["spread"])
        if spread_points > self._max_spread_points:
            blockers.append(
                f"spread is {spread_points:.0f} points, above the configured "
                f"{self._max_spread_points}-point limit"
            )
        recent_atr = enriched[Timeframe.M15]["atr_14"].dropna().tail(100)
        if len(recent_atr) >= 50 and atr_value > float(recent_atr.quantile(0.95)):
            blockers.append("M15 volatility is above its recent 95th percentile")

        close = float(m15["close"])
        proposed_direction = Decision.BUY if combined > 0 else Decision.SELL
        proposed_plan = self._build_plan(proposed_direction, m15, atr_value)
        opposing_zone = nearest_opposing_zone(zones, proposed_direction.value, close)
        if opposing_zone is not None:
            risk = abs(close - proposed_plan.stop_loss)
            room = (
                opposing_zone.low - close
                if proposed_direction == Decision.BUY
                else close - opposing_zone.high
            )
            available_r = room / risk if risk > 0 else 0.0
            reasons.append(
                f"nearest {opposing_zone.timeframe.value} {opposing_zone.side.lower()} "
                f"leaves {available_r:.2f}R of room"
            )
            if available_r < self._minimum_rr:
                blockers.append(
                    f"nearby {opposing_zone.timeframe.value} "
                    f"{opposing_zone.side.lower()} leaves only {available_r:.2f}R; "
                    f"{self._minimum_rr:.2f}R is required"
                )
            if self._minimum_target_distance > 0:
                target_blocked = (
                    proposed_direction == Decision.BUY
                    and opposing_zone.low < proposed_plan.take_profit
                ) or (
                    proposed_direction == Decision.SELL
                    and opposing_zone.high > proposed_plan.take_profit
                )
                if target_blocked:
                    blockers.append(
                        f"nearby {opposing_zone.timeframe.value} "
                        f"{opposing_zone.side.lower()} is before the fixed-profit target"
                    )
        if proposed_direction == Decision.BUY and price_action.startswith("BEARISH"):
            blockers.append("M15 bearish price action conflicts with the BUY context")
        if proposed_direction == Decision.SELL and price_action.startswith("BULLISH"):
            blockers.append("M15 bullish price action conflicts with the SELL context")

        decision = Decision.NO_TRADE
        plan: TradePlan | None = None
        if alignment and not blockers and abs(combined) >= 0.35:
            decision = Decision.BUY if combined > 0 else Decision.SELL
            plan = proposed_plan
            reasons.append("higher timeframes and M15 entry conditions agree")
        elif alignment and abs(combined) >= 0.20:
            decision = Decision.WAIT
            reasons.append("directional context exists but the entry is not confirmed")
        else:
            reasons.append("there is no sufficiently strong, aligned setup")

        timestamp = pd.Timestamp(m15["time"]).to_pydatetime()
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)

        return AnalysisResult(
            timestamp=timestamp,
            symbol=symbol,
            decision=decision,
            technical_score=round(abs(combined), 4),
            regime=regime,
            reasons=tuple(reasons),
            blockers=tuple(blockers),
            plan=plan,
            levels=tuple(
                LevelZone(
                    timeframe=zone.timeframe.value,
                    side=zone.side,
                    low=zone.low,
                    high=zone.high,
                    midpoint=zone.midpoint,
                    touches=zone.touches,
                    distance_atr=zone.distance_atr,
                    strength=zone.strength,
                    volume_ratio=zone.volume_ratio,
                    volume_confirmed=zone.volume_confirmed,
                    role_reversed=zone.role_reversed,
                )
                for zone in sorted(
                    (*zones, *volume_zones),
                    key=lambda item: (item.volume_confirmed, item.strength),
                    reverse=True,
                )[:12]
            ),
            feature_snapshot={
                "h4_score": round(h4_score, 4),
                "h1_score": round(h1_score, 4),
                "m15_score": round(m15_score, 4),
                "m15_close": round(float(m15["close"]), 5),
                "m15_rsi": round(float(m15["rsi_14"]), 2),
                "m15_atr": round(atr_value, 5),
                "spread_points": round(spread_points, 2),
                "price_action": price_action,
                "support_zone_count": sum(zone.side == "SUPPORT" for zone in zones),
                "resistance_zone_count": sum(zone.side == "RESISTANCE" for zone in zones),
                "high_volume_zone_count": len(volume_zones),
                "minimum_target_distance": round(self._minimum_target_distance, 5),
                "m15_tick_volume_ratio": round(float(m15.get("tick_volume_ratio", 1.0)), 3),
            },
        )

    @staticmethod
    def _regime(row: pd.Series, score: float) -> str:
        normalized_distance = abs(float(row["ema_20"] - row["ema_50"])) / float(row["atr_14"])
        if normalized_distance < 0.35:
            return "RANGE_OR_TRANSITION"
        return "BULLISH" if score > 0 else "BEARISH"

    def _build_plan(self, decision: Decision, row: pd.Series, atr_value: float) -> TradePlan:
        close = float(row["close"])
        half_zone = 0.10 * atr_value
        stop_distance = 1.25 * atr_value
        if decision == Decision.BUY:
            stop = min(close - stop_distance, float(row["swing_low_5"]))
            actual_risk = close - stop
            target_distance = max(
                actual_risk * self._minimum_rr,
                half_zone + self._minimum_target_distance,
            )
            target = close + target_distance
            invalidation = f"cancel if a closed M15 candle is below {stop:.5f}"
        else:
            stop = max(close + stop_distance, float(row["swing_high_5"]))
            actual_risk = stop - close
            target_distance = max(
                actual_risk * self._minimum_rr,
                half_zone + self._minimum_target_distance,
            )
            target = close - target_distance
            invalidation = f"cancel if a closed M15 candle is above {stop:.5f}"
        return TradePlan(
            direction=decision,
            entry_low=round(close - half_zone, 5),
            entry_high=round(close + half_zone, 5),
            stop_loss=round(stop, 5),
            take_profit=round(target, 5),
            reward_risk=round(target_distance / actual_risk, 3),
            invalidation=invalidation,
        )
