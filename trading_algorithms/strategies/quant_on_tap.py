"""Quant on Tap standalone strategy (Stock on Tap Top Picks only, no why-stock or alpha-on-tap)."""

from __future__ import annotations

from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.strategies.ontap_quant_picks import OnTapQuantPicksStrategy


class QuantOnTapStrategy(OnTapQuantPicksStrategy):
    """Pure stock-api Top Picks baseline without why-stock or alpha-on-tap signals."""

    strategy_id = "quant_on_tap"
    display_name = "Quant on Tap (Top Picks)"
    description = (
        "Standalone Stock on Tap multi-horizon quant Top Picks baseline with live intraday "
        "confirmation, net RRR gate, earnings/VIX guards, and NO why-stock or alpha-on-tap signals."
    )
    default_params: dict[str, Any] = {
        **OnTapQuantPicksStrategy.default_params,
        "enabled": False,
        "max_positions": 2,
        "position_size_pct": 0.50,
        "min_slot_ratio": 0.30,
        "use_smart_money_bonus": False,
        "use_why_catalyst_bonus": False,
        "avoid_why_negative_catalyst": False,
        "exit_on_source_drop": True,
    }

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        # Hard-isolate to Top Picks only regardless of caller overrides.
        orig_params = self.params
        self.params = {
            **orig_params,
            "use_smart_money_bonus": False,
            "use_why_catalyst_bonus": False,
            "avoid_why_negative_catalyst": False,
            "exit_on_source_drop": bool(orig_params.get("exit_on_source_drop", True)),
        }
        try:
            return super().generate_signals(as_of, market_data, portfolio, context)
        finally:
            self.params = orig_params
