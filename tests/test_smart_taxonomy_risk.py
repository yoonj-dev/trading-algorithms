"""Unit tests for v2.0.0 3-level GICS/Smart Taxonomy and dual-class issuer guards."""

from __future__ import annotations

import json
from pathlib import Path

from trading_algorithms.models import MarketContext, OrderIntent, PortfolioState, Position
from trading_algorithms.portfolio_risk import PortfolioCoordinator, StrategySlot
from trading_algorithms.strategies.base import BaseStrategy
from trading_algorithms.universe import (
    build_dynamic_universe,
    get_benchmark_etf,
    get_canonical_issuer,
    get_gics_sector,
    get_industry_group,
    get_smart_group,
    get_sub_industry,
    get_taxonomy_label,
    is_secondary_dual_class,
    register_sector_taxonomy,
)

STOCK_API_TAXONOMY = Path("/Users/yoonj/workspace/stock-api/sector_taxonomy.json")


class _StubStrategy(BaseStrategy):
    strategy_id = "stub"

    def __init__(self, strategy_id: str, intents: list[OrderIntent]):
        self.strategy_id = strategy_id
        self.params = {"enabled": True, "capital_allocation_pct": 0.50}
        self._intents = intents

    def generate_signals(self, as_of, market_data, portfolio, context=None):
        return list(self._intents)


def _sample_v2_payload() -> dict:
    return {
        "schema_version": "2.0.0",
        "tickers": {
            "NVDA": {
                "gics_sector": "45",
                "gics_sector_ko": "정보기술",
                "industry_group": "4530",
                "industry_group_ko": "반도체·반도체장비",
                "sub_industry": "4530_ai_fabless",
                "sub_industry_ko": "AI·데이터센터 팹리스",
                "sub_industry_en": "AI & Datacenter Fabless",
                "etf_chain": ["SOXX", "SMH", "XLK"],
                "benchmark_etf": "SOXX",
            },
            "AVGO": {
                "gics_sector": "45",
                "gics_sector_ko": "정보기술",
                "industry_group": "4530",
                "industry_group_ko": "반도체·반도체장비",
                "sub_industry": "4530_ai_fabless",
                "sub_industry_ko": "AI·데이터센터 팹리스",
                "sub_industry_en": "AI & Datacenter Fabless",
                "etf_chain": ["SOXX", "SMH", "XLK"],
                "benchmark_etf": "SOXX",
            },
            "AMD": {
                "gics_sector": "45",
                "gics_sector_ko": "정보기술",
                "industry_group": "4530",
                "industry_group_ko": "반도체·반도체장비",
                "sub_industry": "4530_ai_fabless",
                "sub_industry_ko": "AI·데이터센터 팹리스",
                "sub_industry_en": "AI & Datacenter Fabless",
                "etf_chain": ["SOXX", "SMH", "XLK"],
                "benchmark_etf": "SOXX",
            },
            "MU": {
                "gics_sector": "45",
                "gics_sector_ko": "정보기술",
                "industry_group": "4530",
                "industry_group_ko": "반도체·반도체장비",
                "sub_industry": "4530_memory",
                "sub_industry_ko": "메모리·스토리지칩",
                "sub_industry_en": "Memory & Storage Chips",
                "etf_chain": ["SOXX", "SMH", "XLK"],
                "benchmark_etf": "SOXX",
            },
            "ASML": {
                "gics_sector": "45",
                "gics_sector_ko": "정보기술",
                "industry_group": "4530",
                "industry_group_ko": "반도체·반도체장비",
                "sub_industry": "4530_equip",
                "sub_industry_ko": "반도체 장비·EDA",
                "sub_industry_en": "Semiconductor Equipment & EDA",
                "etf_chain": ["SOXX", "SMH", "XLK"],
                "benchmark_etf": "SOXX",
            },
            "COST": {
                "gics_sector": "30",
                "industry_group": "3010",
                "sub_industry": "3010",
                "sub_industry_ko": "필수소비재 유통",
            },
            "CEG": {
                "gics_sector": "55",
                "industry_group": "5510",
                "sub_industry": "5510_ipp",
                "sub_industry_ko": "민자발전·원전",
            },
            "VST": {
                "gics_sector": "55",
                "industry_group": "5510",
                "sub_industry": "5510_ipp",
                "sub_industry_ko": "민자발전·원전",
            },
            "BR": {
                "gics_sector": "45",
                "industry_group": "4510",
                "sub_industry": "4510_itserv",
                "sub_industry_ko": "IT 서비스·컨설팅",
            },
            "GOOGL": {
                "gics_sector": "50",
                "industry_group": "5020",
                "sub_industry": "5020_platform_ads",
                "sub_industry_ko": "빅테크·디지털광고",
            },
            "GOOG": {
                "gics_sector": "50",
                "industry_group": "5020",
                "sub_industry": "5020_platform_ads",
                "sub_industry_ko": "빅테크·디지털광고",
            },
        },
    }


def _pos(symbol: str, qty: float, avg_price: float, current_price: float, owner_strategy_id: str) -> Position:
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
    )


def _intent(sym: str, side: str, qty: float, price: float, strat: str = "relative_strength_rotation", conf: float = 0.65) -> OrderIntent:
    return OrderIntent(
        strategy_id=strat,
        symbol=sym,
        exchange="NASD",
        side=side,
        qty=qty,
        order_type="limit",
        limit_price=price,
        confidence=conf,
        rationale_summary=f"{strat} {side} {sym}",
    )


def test_register_v2_taxonomy_and_curated_overrides():
    if STOCK_API_TAXONOMY.exists():
        payload = json.loads(STOCK_API_TAXONOMY.read_text(encoding="utf-8"))
        count = register_sector_taxonomy(payload, clear_existing=True)
        # 729 GICS equity tickers out of 792 total (excluding ETFs/indices)
        assert count >= 700
    else:
        count = register_sector_taxonomy(_sample_v2_payload(), clear_existing=True)
        assert count >= 10

    assert get_gics_sector("NVDA") == "XLK"
    assert get_industry_group("NVDA") == "4530"
    assert get_sub_industry("NVDA") == "4530_ai_fabless"
    assert get_smart_group("NVDA") == "4530_ai_fabless"
    assert "팹리스" in get_taxonomy_label("4530_ai_fabless", "ko")
    assert get_benchmark_etf("NVDA") in ("SOXX", "SMH", "XLK")

    # Curated overrides preserved for backward compatibility
    assert get_gics_sector("COST") == "XLP"
    assert get_gics_sector("CEG") == "XLU"
    assert get_gics_sector("VST") == "XLU"
    assert get_gics_sector("BR") == "XLI"


def test_dual_class_issuer_normalization_and_exit_safety():
    register_sector_taxonomy(_sample_v2_payload(), clear_existing=True)

    assert get_canonical_issuer("GOOG") == "GOOGL"
    assert get_canonical_issuer("BRK-A") == "BRK-B"
    assert get_canonical_issuer("FOX") == "FOXA"
    assert get_canonical_issuer("NWS") == "NWSA"
    assert is_secondary_dual_class("GOOG") is True
    assert is_secondary_dual_class("GOOGL") is False

    # Secondary classes excluded from dynamic candidate universe
    ctx = MarketContext(
        fetched_at="2026-12-19T15:00:00Z",
        top_picks={
            "overall": [
                {"ticker": "GOOG", "score": 95.0, "passed_gate": True},
                {"ticker": "GOOGL", "score": 94.0, "passed_gate": True},
                {"ticker": "BRK-A", "score": 92.0, "passed_gate": True},
                {"ticker": "FOX", "score": 90.0, "passed_gate": True},
                {"ticker": "NWS", "score": 89.0, "passed_gate": True},
            ]
        },
    )
    dyn = build_dynamic_universe(
        seed_symbols=["GOOG", "GOOGL", "BRK-A", "FOX", "NWS", "NVDA"],
        context=ctx,
        include_top_picks=True,
    )
    for sec in ("GOOG", "BRK-A", "FOX", "NWS"):
        assert sec not in dyn
    assert "GOOGL" in dyn

    # Holding GOOGL blocks cross-strategy GOOG buy and enforces combined single cap
    portfolio_googl = PortfolioState(
        as_of="2026-12-19",
        cash_usd=88_000.0,
        buying_power_usd=88_000.0,
        holdings_value_usd=12_000.0,
        total_equity_usd=100_000.0,
        positions={
            "GOOGL": _pos("GOOGL", 60.0, 200.0, 200.0, "swing_trend_following"),
        },
    )
    slot_other = StrategySlot(
        strategy=_StubStrategy("relative_strength_rotation", [_intent("GOOG", "buy", 10.0, 200.0, strat="relative_strength_rotation")]),
        priority=1,
        capital_allocation_pct=0.50,
    )
    coord = PortfolioCoordinator(
        slots=[slot_other],
        max_single_position_pct=0.12,
        soft_target_mode=False,
        capital_pool_mode="shared_pool",
    )
    approved, report = coord.coordinate_with_report("2026-12-19", {}, portfolio_googl)
    assert len(approved) == 0
    assert any(
        b.get("reason") in ("OWNED_BY_OTHER_STRATEGY", "SINGLE_POSITION_CAP", "DUPLICATE_CROSS_STRATEGY_BUY")
        for b in report.rejected_intents
    )

    # Same-strategy GOOG buy when GOOGL is already at 12% cap must be blocked by SINGLE_POSITION_CAP
    slot_same = StrategySlot(
        strategy=_StubStrategy("swing_trend_following", [_intent("GOOG", "buy", 10.0, 200.0, strat="swing_trend_following")]),
        priority=1,
        capital_allocation_pct=0.50,
    )
    coord_same = PortfolioCoordinator(
        slots=[slot_same],
        max_single_position_pct=0.12,
        soft_target_mode=False,
        capital_pool_mode="shared_pool",
    )
    approved_cap, report_cap = coord_same.coordinate_with_report("2026-12-19", {}, portfolio_googl)
    assert len(approved_cap) == 0
    assert any(b.get("reason") == "SINGLE_POSITION_CAP" for b in report_cap.rejected_intents)

    # Existing GOOG position MUST be allowed to SELL cleanly
    portfolio_goog_held = PortfolioState(
        as_of="2026-12-19",
        cash_usd=90_000.0,
        buying_power_usd=90_000.0,
        holdings_value_usd=10_000.0,
        total_equity_usd=100_000.0,
        positions={
            "GOOG": _pos("GOOG", 50.0, 200.0, 200.0, "swing_trend_following"),
        },
    )
    slot_sell = StrategySlot(
        strategy=_StubStrategy("swing_trend_following", [_intent("GOOG", "sell", 50.0, 200.0, strat="swing_trend_following")]),
        priority=1,
        capital_allocation_pct=0.50,
    )
    coord_sell = PortfolioCoordinator(slots=[slot_sell], max_single_position_pct=0.12)
    approved_sell, _ = coord_sell.coordinate_with_report("2026-12-19", {}, portfolio_goog_held)
    assert len(approved_sell) == 1
    assert approved_sell[0].symbol == "GOOG"
    assert approved_sell[0].side == "sell"


def test_l3_sub_industry_cap_allows_adjacent_memory_and_equip():
    register_sector_taxonomy(_sample_v2_payload(), clear_existing=True)

    # NVDA ($10k) + AVGO ($10k) = $20k (20% of $100k) -> fills 4530_ai_fabless L3 cap (20%)
    # L2 (4530) cap is 35%, L1 (XLK) cap is 45% -> MU (4530_memory) and ASML (4530_equip) should pass, AMD blocked
    portfolio = PortfolioState(
        as_of="2026-12-19",
        cash_usd=80_000.0,
        buying_power_usd=80_000.0,
        holdings_value_usd=20_000.0,
        total_equity_usd=100_000.0,
        positions={
            "NVDA": _pos("NVDA", 100.0, 100.0, 100.0, "s1"),
            "AVGO": _pos("AVGO", 100.0, 100.0, 100.0, "s1"),
        },
    )
    intents = [
        _intent("AMD", "buy", 50.0, 100.0, strat="relative_strength_rotation", conf=0.65),   # 4530_ai_fabless -> blocked
        _intent("MU", "buy", 50.0, 100.0, strat="relative_strength_rotation", conf=0.65),    # 4530_memory -> approved ($5k)
        _intent("ASML", "buy", 50.0, 100.0, strat="relative_strength_rotation", conf=0.65),  # 4530_equip -> approved ($5k)
    ]
    slot = StrategySlot(
        strategy=_StubStrategy("relative_strength_rotation", intents),
        priority=1,
        capital_allocation_pct=0.60,
    )
    coord = PortfolioCoordinator(
        slots=[slot],
        max_single_position_pct=0.12,
        max_sub_industry_exposure_pct=0.20,
        max_industry_group_exposure_pct=0.35,
        max_sector_exposure_pct=0.45,
        max_gross_exposure_pct=0.90,
        soft_target_mode=False,
        capital_pool_mode="shared_pool",
    )
    approved, report = coord.coordinate_with_report("2026-12-19", {}, portfolio)
    approved_syms = {it.symbol for it in approved}
    assert "AMD" not in approved_syms
    assert "MU" in approved_syms
    assert "ASML" in approved_syms
    assert any(b.get("symbol") == "AMD" and b.get("reason") == "SUB_INDUSTRY_CONCENTRATION_CAP" for b in report.rejected_intents)


def test_soft_target_mode_never_emits_forced_trim_sells_above_caps():
    register_sector_taxonomy(_sample_v2_payload(), clear_existing=True)

    # Appreciated holdings exceed L3 (50% > 20%), L2 (50% > 28%), and L1 (50% > 35%)
    portfolio = PortfolioState(
        as_of="2026-12-19",
        cash_usd=50_000.0,
        buying_power_usd=50_000.0,
        holdings_value_usd=50_000.0,
        total_equity_usd=100_000.0,
        positions={
            "NVDA": _pos("NVDA", 250.0, 80.0, 100.0, "s1"),
            "AVGO": _pos("AVGO", 250.0, 80.0, 100.0, "s1"),
        },
    )
    slot = StrategySlot(
        strategy=_StubStrategy("relative_strength_rotation", []),
        priority=1,
        capital_allocation_pct=0.60,
    )
    coord = PortfolioCoordinator(
        slots=[slot],
        max_single_position_pct=0.12,
        max_sub_industry_exposure_pct=0.20,
        max_industry_group_exposure_pct=0.28,
        max_sector_exposure_pct=0.35,
        soft_target_mode=True,
    )
    approved, _ = coord.coordinate_with_report("2026-12-19", {}, portfolio)
    assert len(approved) == 0
    assert not any(it.side == "sell" for it in approved)
