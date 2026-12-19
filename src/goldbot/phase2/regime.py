from __future__ import annotations

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime


class DeterministicRegimeClassifier:
    """Closed-feature regime classifier with minimum-persistence hysteresis."""

    def __init__(
        self,
        minimum_persistence: int = 3,
        adx_threshold: float = 20.0,
        volatility_expansion_adx: float = 20.0,
        volatility_expansion_percentile: float = 0.90,
        ranging_adx_max: float = 18.0,
        ema_distance_atr_max: float = 2.0,
        volatility_rank_max: float = 0.80,
        session_filter_enabled: bool = True,
        asian_session_start: int = 0,
        asian_session_end: int = 7,
    ) -> None:
        if minimum_persistence < 1:
            raise ValueError("minimum persistence must be positive")
        self._minimum_persistence = minimum_persistence
        self._adx_threshold = adx_threshold
        self._volatility_expansion_adx = volatility_expansion_adx
        self._volatility_expansion_percentile = volatility_expansion_percentile
        self._ranging_adx_max = ranging_adx_max
        self._ema_distance_atr_max = ema_distance_atr_max
        self._volatility_rank_max = volatility_rank_max
        self._session_filter_enabled = session_filter_enabled
        self._asian_session_start = asian_session_start
        self._asian_session_end = asian_session_end

    @classmethod
    def from_settings(cls, settings: Settings) -> "DeterministicRegimeClassifier":
        return cls(
            minimum_persistence=settings.phase2_regime_persistence,
            adx_threshold=settings.fast_scalper_adx_threshold if settings.fast_scalper_enabled else 20.0,
            session_filter_enabled=settings.fast_scalper_session_filter_enabled if settings.fast_scalper_enabled else True,
        )

    @staticmethod
    def _is_asian_session(row: pd.Series, session_start: int, session_end: int) -> bool:
        """Check if the M15 candle falls in Asian session (00:00-07:00 UTC)."""
        try:
            hour = pd.Timestamp(row["decision_time"]).hour
            return session_start <= hour < session_end
        except Exception:
            return False

    def raw_regime(self, row: pd.Series) -> MarketRegime:
        required = (
            "h4_close",
            "h4_ema_50",
            "h4_ema_200",
            "h1_adx_14",
            "h1_plus_di_14",
            "h1_minus_di_14",
            "m15_atr_percentile_100",
            "m15_atr_14",
        )
        if any(not np.isfinite(float(row[name])) for name in required):
            return MarketRegime.UNCERTAIN

        # Session filter - skip Asian chop for trend strategies
        if self._session_filter_enabled and self._is_asian_session(row, self._asian_session_start, self._asian_session_end):
            return MarketRegime.UNCERTAIN

        volatility_rank = float(row["m15_atr_percentile_100"])
        adx = float(row["h1_adx_14"])
        if volatility_rank >= self._volatility_expansion_percentile and adx >= self._volatility_expansion_adx:
            return MarketRegime.VOLATILITY_EXPANSION

        h4_up = row["h4_close"] > row["h4_ema_50"] > row["h4_ema_200"]
        h4_down = row["h4_close"] < row["h4_ema_50"] < row["h4_ema_200"]
        h1_up = row["h1_plus_di_14"] > row["h1_minus_di_14"]
        h1_down = row["h1_minus_di_14"] > row["h1_plus_di_14"]
        structure_direction = str(row.get("h1_structure_direction", "NONE"))
        structure_up_ok = structure_direction in {"NONE", Decision.BUY.value}
        structure_down_ok = structure_direction in {"NONE", Decision.SELL.value}
        if h4_up and h1_up and adx >= self._adx_threshold and structure_up_ok:
            return MarketRegime.TRENDING_UP
        if h4_down and h1_down and adx >= self._adx_threshold and structure_down_ok:
            return MarketRegime.TRENDING_DOWN

        ema_distance = abs(float(row["h4_ema_50"] - row["h4_ema_200"]))
        atr = float(row["m15_atr_14"])
        if adx < self._ranging_adx_max and ema_distance / atr < self._ema_distance_atr_max and volatility_rank < self._volatility_rank_max:
            return MarketRegime.RANGING
        return MarketRegime.UNCERTAIN

    def classify_sequence(self, table: pd.DataFrame) -> pd.Series:
        raw = [self.raw_regime(row) for _, row in table.iterrows()]
        stable = MarketRegime.UNCERTAIN
        pending = MarketRegime.UNCERTAIN
        pending_count = 0
        values: list[str] = []
        for proposed in raw:
            if proposed == stable:
                pending = proposed
                pending_count = 0
            elif proposed == pending:
                pending_count += 1
            else:
                pending = proposed
                pending_count = 1
            if pending_count >= self._minimum_persistence:
                stable = pending
                pending_count = 0
            values.append(stable.value)
        return pd.Series(values, index=table.index, name="market_regime")
