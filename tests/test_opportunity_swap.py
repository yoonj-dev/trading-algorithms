"""Unit tests for Option A Dynamic Opportunity-Cost Cross-Selling (PortfolioCoordinator)."""

from __future__ import annotations

import datetime as dt

from trading_algorithms.models import OHLCVBar, OrderIntent, PortfolioState, Position
from trading_algorithms.portfolio_risk import PortfolioCoordinator, StrategySlot
from trading_algorithms.strategies.base import BaseStrategy


class _StubStrategy(BaseStrategy):
    strategy_id = "stub"

    def __init__(self, strategy_id: str, intents: list[OrderIntent]):
        self.strategy_id = strategy_id
        self.params = {"enabled": True, "capital_allocation_pct": 0.60}
        self._intents = intents

    def generate_signals(self, as_of, market_data, portfolio, context=None):
        return list(self._intents)


def _bars(start_px: float, end_px: float, days: int = 30, end_date: str = "2026-12-19") -> list[OHLCVBar]:
    d_end = dt.date.fromisoformat(end_date)
    out: list[OHLCVBar] = []
    for i in range(days):
        d = d_end - dt.timedelta(days=days - 1 - i)
        px = start_px + (end_px - start_px) * (i / max(1, days - 1))
        out.append(OHLCVBar(date=d.isoformat(), open=px, high=px * 1.01, low=px * 0.99, close=px, volume=1_000_000))
    return out


def _pos(
    symbol: str,
    qty: float,
    avg_price: float,
    current_price: float,
    owner_strategy_id: str = "swing_trend_following",
    entry_date: str = "2026-12-01",
) -> Position:
    return Position(
        symbol=symbol,
        exchange="NASD",
        qty=qty,
        sellable_qty=qty,
        avg_price=avg_price,
        current_price=current_price,
        market_value_usd=qty * current_price,
        unrealized_pnl_usd=qty * (current_price - avg_price),
        owner_strategy_id=owner_strategy_id,
        entry_date=entry_date,
    )


def _buy(sym: str, qty: float, price: float, conf: float = 0.92, strat: str = "relative_strength_rotation") -> OrderIntent:
    return OrderIntent(
        strategy_id=strat,
        symbol=sym,
        exchange="NASD",
        side="buy",
        qty=qty,
        order_type="limit",
        limit_price=price,
        confidence=conf,
        rationale_summary=f"High conviction buy {sym}",
        indicators={"quant_score": 94.0, "risk_reward_ratio": 3.0},
    )


def test_option_a_protects_uptrend_winners_from_swap():
    # Fully invested ($95k in uptrending NVDA +10% above SMA20, $5k cash -> 95% invested, no room for AVGO)
    portfolio = PortfolioState(
        as_of="2026-12-19",
        cash_usd=5_000.0,
        buying_power_usd=5_000.0,
        holdings_value_usd=95_000.0,
        total_equity_usd=100_000.0,
        positions={
            "NVDA": _pos("NVDA", 863.0, 100.0, 110.0, entry_date="2026-12-01"),
        },
    )
    md = {"NVDA": _bars(95.0, 110.0), "SPY": _bars(595.0, 600.0)}
    slot = StrategySlot(
        strategy=_StubStrategy("relative_strength_rotation", [_buy("AVGO", 100.0, 100.0, conf=0.95)]),
        priority=1,
        capital_allocation_pct=0.60,
    )
    coord = PortfolioCoordinator(
        slots=[slot],
        capital_pool_mode="shared_pool",
        soft_target_mode=True,
        max_gross_exposure_pct=0.90,
        enable_opportunity_swap=True,
        swap_min_new_signal_score=0.72,
        swap_min_score_gap=0.18,
        swap_min_holding_days=3,
        swap_protect_winner_pct=3.0,
    )
    approved, report = coord.coordinate_with_report("2026-12-19", md, portfolio)
    assert len(report.opportunity_swaps) == 0
    assert not any(it.side == "sell" for it in approved)


def test_option_a_swaps_weak_laggard_while_preserving_winner():
    # $86k in uptrending NVDA (+10%) + $10k in weak INTC (-5%, below SMA20, held 18 days), $4k cash
    # High-conviction AVGO ($10k) is blocked by BP_OR_GROSS_CAP -> INTC swapped, NVDA untouched
    portfolio = PortfolioState(
        as_of="2026-12-19",
        cash_usd=4_000.0,
        buying_power_usd=4_000.0,
        holdings_value_usd=96_000.0,
        total_equity_usd=100_000.0,
        positions={
            "NVDA": _pos("NVDA", 780.0, 100.0, 110.0, entry_date="2026-12-01"),
            "INTC": _pos("INTC", 100.0, 100.0, 95.0, entry_date="2026-12-01"),
        },
    )
    md = {
        "NVDA": _bars(95.0, 110.0),
        "INTC": _bars(105.0, 95.0),
        "SPY": _bars(595.0, 600.0),
    }
    slot = StrategySlot(
        strategy=_StubStrategy("relative_strength_rotation", [_buy("AVGO", 100.0, 100.0, conf=0.94)]),
        priority=1,
        capital_allocation_pct=0.60,
    )
    coord = PortfolioCoordinator(
        slots=[slot],
        capital_pool_mode="shared_pool",
        soft_target_mode=True,
        max_gross_exposure_pct=0.90,
        enable_opportunity_swap=True,
        swap_min_new_signal_score=0.72,
        swap_min_score_gap=0.18,
        swap_min_holding_days=3,
        swap_protect_winner_pct=3.0,
    )
    approved, report = coord.coordinate_with_report("2026-12-19", md, portfolio)
    assert len(report.opportunity_swaps) == 1
    swap = report.opportunity_swaps[0]
    assert swap["sell_symbol"] == "INTC"
    assert swap["buy_symbol"] == "AVGO"
    assert swap["score_gap"] >= 0.18
    sell_syms = [it.symbol for it in approved if it.side == "sell"]
    assert sell_syms == ["INTC"]
    assert "NVDA" not in sell_syms


def test_option_a_respects_min_holding_days_and_no_forced_sell_without_buy():
    # Weak INTC held only 1 day (entry 2026-12-18 vs as_of 2026-12-19) -> must NOT be swapped
    portfolio = PortfolioState(
        as_of="2026-12-19",
        cash_usd=2_000.0,
        buying_power_usd=2_000.0,
        holdings_value_usd=98_000.0,
        total_equity_usd=100_000.0,
        positions={
            "INTC": _pos("INTC", 100.0, 100.0, 95.0, entry_date="2026-12-18"),
            "NVDA": _pos("NVDA", 800.0, 100.0, 110.0, entry_date="2026-12-01"),
        },
    )
    md = {"INTC": _bars(105.0, 95.0), "NVDA": _bars(95.0, 110.0), "SPY": _bars(595.0, 600.0)}
    slot = StrategySlot(
        strategy=_StubStrategy("relative_strength_rotation", [_buy("AVGO", 100.0, 100.0, conf=0.94)]),
        priority=1,
        capital_allocation_pct=0.60,
    )
    coord = PortfolioCoordinator(
        slots=[slot],
        capital_pool_mode="shared_pool",
        soft_target_mode=True,
        max_gross_exposure_pct=0.90,
        enable_opportunity_swap=True,
        swap_min_holding_days=3,
    )
    approved, report = coord.coordinate_with_report("2026-12-19", md, portfolio)
    assert len(report.opportunity_swaps) == 0
    assert not any(it.side == "sell" for it in approved)

    # Also verify: with NO blocked BUY, weak old INTC is NEVER force-sold
    portfolio_old = PortfolioState(
        as_of="2026-12-19",
        cash_usd=2_000.0,
        buying_power_usd=2_000.0,
        holdings_value_usd=98_000.0,
        total_equity_usd=100_000.0,
        positions={"INTC": _pos("INTC", 100.0, 100.0, 95.0, entry_date="2026-12-01")},
    )
    slot_empty = StrategySlot(
        strategy=_StubStrategy("relative_strength_rotation", []),
        priority=1,
        capital_allocation_pct=0.60,
    )
    coord_empty = PortfolioCoordinator(
        slots=[slot_empty],
        capital_pool_mode="shared_pool",
        soft_target_mode=True,
        max_gross_exposure_pct=0.90,
        enable_opportunity_swap=True,
    )
    approved_empty, report_empty = coord_empty.coordinate_with_report("2026-12-19", md, portfolio_old)
    assert len(approved_empty) == 0
    assert len(report_empty.opportunity_swaps) == 0


def test_option_a_liquidates_cash_parking_etf_before_equities():
    portfolio = PortfolioState(
        as_of="2026-12-19",
        cash_usd=50.0,
        buying_power_usd=50.0,
        holdings_value_usd=99_950.0,
        total_equity_usd=100_000.0,
        positions={
            "NVDA": _pos("NVDA", 730.0, 100.0, 110.0, entry_date="2026-12-01"),
            "SGOV": _pos("SGOV", 100.0, 100.0, 100.0, entry_date="2026-12-18"),
            "INTC": _pos("INTC", 100.0, 100.0, 95.0, entry_date="2026-12-01"),
        },
    )
    md = {"NVDA": _bars(95.0, 110.0), "INTC": _bars(105.0, 95.0), "SPY": _bars(595.0, 600.0)}
    slot = StrategySlot(
        strategy=_StubStrategy("relative_strength_rotation", [_buy("AVGO", 80.0, 100.0, conf=0.94)]),
        priority=1,
        capital_allocation_pct=0.60,
    )
    coord = PortfolioCoordinator(
        slots=[slot],
        capital_pool_mode="shared_pool",
        soft_target_mode=True,
        max_gross_exposure_pct=0.90,
        enable_opportunity_swap=True,
    )
    approved, report = coord.coordinate_with_report("2026-12-19", md, portfolio)
    assert len(report.opportunity_swaps) == 1
    assert report.opportunity_swaps[0]["sell_symbol"] == "SGOV"
    assert [it.symbol for it in approved if it.side == "sell"] == ["SGOV"]
