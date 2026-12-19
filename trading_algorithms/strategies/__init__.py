"""Strategy registry and public exports for trading_algorithms (19 strategies)."""

from __future__ import annotations

from typing import Any

from trading_algorithms.strategies.afterhours_catalyst_drift import AfterHoursCatalystDriftStrategy
from trading_algorithms.strategies.base import BaseStrategy
from trading_algorithms.strategies.bear_market_tactical import BearMarketTacticalStrategy
from trading_algorithms.strategies.earnings_surprise_momentum import EarningsSurpriseMomentumStrategy
from trading_algorithms.strategies.etf_dual_momentum import ETFDualMomentumStrategy
from trading_algorithms.strategies.event_driven_momentum import EventDrivenMomentumStrategy
from trading_algorithms.strategies.intraday_market_reactive import (
    IntradayMarketReactiveStrategy,
    IntradayMarketReactiveV2Baseline,
)
from trading_algorithms.strategies.leveraged_etf_daytrade import LeveragedEtfDaytradeStrategy
from trading_algorithms.strategies.leveraged_trend_sleeve import LeveragedTrendSleeveStrategy
from trading_algorithms.strategies.ontap_quant_picks import OnTapQuantPicksStrategy
from trading_algorithms.strategies.opening_range_breakout import OpeningRangeBreakoutStrategy
from trading_algorithms.strategies.premarket_gap_catalyst import PreMarketGapCatalystStrategy
from trading_algorithms.strategies.quant_alpha import QuantAlphaStrategy
from trading_algorithms.strategies.quant_on_tap import QuantOnTapStrategy
from trading_algorithms.strategies.quant_on_tap_why import QuantOnTapWhyStrategy
from trading_algorithms.strategies.relative_strength_rotation import RelativeStrengthRotationStrategy
from trading_algorithms.strategies.short_term_mean_reversion import ShortTermMeanReversionStrategy
from trading_algorithms.strategies.swing_trend_following import SwingTrendFollowingStrategy
from trading_algorithms.strategies.target_rebalance import TargetRebalanceStrategy
from trading_algorithms.strategies.volatility_contraction_breakout import VolatilityContractionBreakoutStrategy

STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    # Core 5 strategies
    IntradayMarketReactiveStrategy.strategy_id: IntradayMarketReactiveStrategy,
    OnTapQuantPicksStrategy.strategy_id: OnTapQuantPicksStrategy,
    # Standalone source-isolated On Tap strategies (eval / paper / shadow)
    QuantOnTapStrategy.strategy_id: QuantOnTapStrategy,
    QuantOnTapWhyStrategy.strategy_id: QuantOnTapWhyStrategy,
    QuantAlphaStrategy.strategy_id: QuantAlphaStrategy,
    SwingTrendFollowingStrategy.strategy_id: SwingTrendFollowingStrategy,
    ETFDualMomentumStrategy.strategy_id: ETFDualMomentumStrategy,
    TargetRebalanceStrategy.strategy_id: TargetRebalanceStrategy,
    # Aggressive 7 expansion strategies
    EarningsSurpriseMomentumStrategy.strategy_id: EarningsSurpriseMomentumStrategy,
    OpeningRangeBreakoutStrategy.strategy_id: OpeningRangeBreakoutStrategy,
    ShortTermMeanReversionStrategy.strategy_id: ShortTermMeanReversionStrategy,
    RelativeStrengthRotationStrategy.strategy_id: RelativeStrengthRotationStrategy,
    VolatilityContractionBreakoutStrategy.strategy_id: VolatilityContractionBreakoutStrategy,
    EventDrivenMomentumStrategy.strategy_id: EventDrivenMomentumStrategy,
    BearMarketTacticalStrategy.strategy_id: BearMarketTacticalStrategy,
    LeveragedTrendSleeveStrategy.strategy_id: LeveragedTrendSleeveStrategy,
    LeveragedEtfDaytradeStrategy.strategy_id: LeveragedEtfDaytradeStrategy,
    # Extended-hours tactical sleeves (Meritz 10-level orderbook)
    PreMarketGapCatalystStrategy.strategy_id: PreMarketGapCatalystStrategy,
    AfterHoursCatalystDriftStrategy.strategy_id: AfterHoursCatalystDriftStrategy,
    # Comparison-only v2 baseline
    IntradayMarketReactiveV2Baseline.strategy_id: IntradayMarketReactiveV2Baseline,
}


def get_strategy(strategy_id: str, params: dict[str, Any] | None = None) -> BaseStrategy:
    """Instantiate a registered strategy by ID with optional parameter overrides."""
    key = strategy_id.strip()
    cls = STRATEGY_REGISTRY.get(key)
    if cls is None:
        raise ValueError(f"Unknown strategy_id '{strategy_id}'. Available: {sorted(STRATEGY_REGISTRY)}")
    return cls(params=params)


def list_default_strategies() -> list[BaseStrategy]:
    """Return instances of all registered strategies (excluding comparison-only v2 baseline)."""
    return [
        cls()
        for sid, cls in STRATEGY_REGISTRY.items()
        if sid != IntradayMarketReactiveV2Baseline.strategy_id
    ]


__all__ = [
    "BaseStrategy",
    "IntradayMarketReactiveStrategy",
    "IntradayMarketReactiveV2Baseline",
    "OnTapQuantPicksStrategy",
    "QuantOnTapStrategy",
    "QuantOnTapWhyStrategy",
    "QuantAlphaStrategy",
    "SwingTrendFollowingStrategy",
    "ETFDualMomentumStrategy",
    "TargetRebalanceStrategy",
    "EarningsSurpriseMomentumStrategy",
    "OpeningRangeBreakoutStrategy",
    "ShortTermMeanReversionStrategy",
    "RelativeStrengthRotationStrategy",
    "VolatilityContractionBreakoutStrategy",
    "EventDrivenMomentumStrategy",
    "BearMarketTacticalStrategy",
    "LeveragedTrendSleeveStrategy",
    "LeveragedEtfDaytradeStrategy",
    "PreMarketGapCatalystStrategy",
    "AfterHoursCatalystDriftStrategy",
    "STRATEGY_REGISTRY",
    "get_strategy",
    "list_default_strategies",
]
