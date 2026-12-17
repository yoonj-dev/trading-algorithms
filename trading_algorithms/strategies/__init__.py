"""Strategy registry and public exports for trading_algorithms (v3)."""

from __future__ import annotations

from typing import Any

from trading_algorithms.strategies.base import BaseStrategy
from trading_algorithms.strategies.etf_dual_momentum import ETFDualMomentumStrategy
from trading_algorithms.strategies.intraday_market_reactive import (
    IntradayMarketReactiveStrategy,
    IntradayMarketReactiveV2Baseline,
)
from trading_algorithms.strategies.ontap_quant_picks import OnTapQuantPicksStrategy
from trading_algorithms.strategies.swing_trend_following import SwingTrendFollowingStrategy
from trading_algorithms.strategies.target_rebalance import TargetRebalanceStrategy

STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    IntradayMarketReactiveStrategy.strategy_id: IntradayMarketReactiveStrategy,
    IntradayMarketReactiveV2Baseline.strategy_id: IntradayMarketReactiveV2Baseline,
    OnTapQuantPicksStrategy.strategy_id: OnTapQuantPicksStrategy,
    SwingTrendFollowingStrategy.strategy_id: SwingTrendFollowingStrategy,
    ETFDualMomentumStrategy.strategy_id: ETFDualMomentumStrategy,
    TargetRebalanceStrategy.strategy_id: TargetRebalanceStrategy,
}


def get_strategy(strategy_id: str, params: dict[str, Any] | None = None) -> BaseStrategy:
    """Instantiate a registered strategy by ID with optional parameter overrides."""
    key = strategy_id.strip()
    cls = STRATEGY_REGISTRY.get(key)
    if cls is None:
        raise ValueError(f"Unknown strategy_id '{strategy_id}'. Available: {sorted(STRATEGY_REGISTRY)}")
    return cls(params=params)


def list_default_strategies() -> list[BaseStrategy]:
    """Return instances of all registered strategies (excluding comparison-only baseline)."""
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
    "SwingTrendFollowingStrategy",
    "ETFDualMomentumStrategy",
    "TargetRebalanceStrategy",
    "STRATEGY_REGISTRY",
    "get_strategy",
    "list_default_strategies",
]
