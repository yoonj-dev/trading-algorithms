"""Unit tests for v3.2 Shared Capital Pool, Risk-Bucket Caps, Auto-Resizing, and Signal-Score Priority."""

from __future__ import annotations

import pytest

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState, Position
from trading_algorithms.portfolio_risk import (
    RISK_BUCKET_CORE_SHARED,
    RISK_BUCKET_EXTERNAL_QUANT,
    RISK_BUCKET_LEVERAGED_INVERSE,
    PortfolioCoordinator,
    StrategySlot,
    classify_risk_bucket,
)
from trading_algorithms.strategies.base import BaseStrategy


class _StubStrategy(BaseStrategy):
    def __init__(self, strategy_id: str, intents: list[OrderIntent], params: dict | None = None) -> None:
        self.strategy_id = strategy_id
        self.display_name = strategy_id
        super().__init__(params=params or {})
        self._intents = list(intents)
        self.seen_alloc_pct: float | None = None

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        self.seen_alloc_pct = float(self.params.get("capital_allocation_pct", 0.0))
        return [
            OrderIntent(
                strategy_id=it.strategy_id,
                symbol=it.symbol,
                exchange=it.exchange,
                side=it.side,
                qty=it.qty,
                limit_price=it.limit_price,
                confidence=it.confidence,
                indicators=dict(it.indicators),
                rationale_summary=it.rationale_summary,
            )
            for it in self._intents
        ]


def _mk_portfolio(cash_usd: float = 10000.0, positions: dict[str, Position] | None = None) -> PortfolioState:
    pos_map = positions or {}
    hold_val = sum(float(p.market_value_usd) for p in pos_map.values())
    return PortfolioState(
        as_of="2026-12-18",
        cash_usd=cash_usd,
        buying_power_usd=cash_usd,
        holdings_value_usd=hold_val,
        total_equity_usd=cash_usd + hold_val,
        positions=pos_map,
    )


def test_shared_pool_eliminates_idle_sleeve_starvation_and_ranks_by_signal_score() -> None:
    """Core strategies share the account pool dynamically and rank competing BUYs by signal_score, not fixed priority."""
    pf = _mk_portfolio(cash_usd=10000.0)

    # VCP has worse static priority (35) and tiny saved sleeve (0.05 = $500),
    # while Swing has better static priority (10) and larger sleeve (0.50),
    # yet VCP emits a MUCH stronger signal (confidence=0.95, live_rrr=3.2) vs Swing (confidence=0.45, live_rrr=1.1)
    # on the SAME symbol (NVDA), plus RS Rotation deploys across multiple sectors beyond its 20% saved sleeve!
    vcp_nvda = OrderIntent(
        strategy_id="volatility_contraction_breakout",
        symbol="NVDA",
        exchange="OQ",
        side="buy",
        qty=10.0,
        limit_price=110.0,  # $1,100 (11% of $10,000 -> exceeds old 5% $500 sleeve, fits 12% single-stock cap!)
        confidence=0.95,
        indicators={"live_rrr": 3.2, "score": 93.0, "stop_loss": 104.5},
    )
    swing_nvda = OrderIntent(
        strategy_id="swing_trend_following",
        symbol="NVDA",
        exchange="OQ",
        side="buy",
        qty=8.0,
        limit_price=110.0,
        confidence=0.45,
        indicators={"live_rrr": 1.1, "stop_loss": 104.5},
    )
    rs_jpm = OrderIntent(
        strategy_id="relative_strength_rotation",
        symbol="JPM",
        exchange="NY",
        side="buy",
        qty=5.0,
        limit_price=220.0,  # $1,100 (11%)
        confidence=0.88,
        indicators={"rs_score": 21.0, "stop_loss": 210.0},
    )
    rs_lly = OrderIntent(
        strategy_id="relative_strength_rotation",
        symbol="LLY",
        exchange="NY",
        side="buy",
        qty=2.0,
        limit_price=550.0,  # $1,100 (11% -> RS total $2,200 = 22%, exceeding its old 20% fixed sleeve!)
        confidence=0.86,
        indicators={"rs_score": 20.0, "stop_loss": 525.0},
    )

    s_vcp = _StubStrategy("volatility_contraction_breakout", [vcp_nvda])
    s_swing = _StubStrategy("swing_trend_following", [swing_nvda])
    s_rs = _StubStrategy("relative_strength_rotation", [rs_jpm, rs_lly])

    coord = PortfolioCoordinator(
        [
            StrategySlot(s_swing, enabled=True, priority=10, capital_allocation_pct=0.50),
            StrategySlot(s_rs, enabled=True, priority=15, capital_allocation_pct=0.20),
            StrategySlot(s_vcp, enabled=True, priority=35, capital_allocation_pct=0.05),
        ],
        capital_pool_mode="shared_pool",
        max_portfolio_open_risk_pct=10.0,
        max_gross_exposure_pct=0.95,
        max_single_position_pct=0.12,
        max_sector_exposure_pct=0.35,
    )

    accepted, report = coord.coordinate_with_report("2026-12-18", {}, pf)
    assert report.capital_pool_mode == "shared_pool"

    # VCP saw unstarved virtual sizing base (>= 0.45) instead of 0.05
    assert s_vcp.seen_alloc_pct is not None and s_vcp.seen_alloc_pct >= 0.45

    # Higher signal-score VCP won NVDA over higher static-priority Swing, AND exceeded its old 5% fixed sleeve!
    nvda_orders = [it for it in accepted if it.symbol == "NVDA"]
    assert len(nvda_orders) == 1
    assert nvda_orders[0].strategy_id == "volatility_contraction_breakout"
    assert nvda_orders[0].qty == pytest.approx(10.0)

    # RS Rotation deployed both JPM and LLY ($2,200 = 22% > old 20% sleeve) from the shared pool!
    rs_syms = {it.symbol for it in accepted if it.strategy_id == "relative_strength_rotation"}
    assert rs_syms == {"JPM", "LLY"}


def test_risk_bucket_caps_enforce_quant_5_15_leveraged_15_and_auto_resize_single_and_sector() -> None:
    """Enforce external_quant <=5% each / <=15% total, leveraged <=15%, and auto-resize oversized orders to 12%/35%."""
    # Pre-hold $1,200 (12%) in quant_on_tap + quant_on_tap_why on a $10,000 account -> only $300 (3%) left in 15% quant bucket!
    positions = {
        "BR": Position(
            symbol="BR",
            exchange="NY",
            qty=3.0,
            sellable_qty=3.0,
            avg_price=200.0,
            current_price=200.0,
            market_value_usd=600.0,  # 6% (already over 5% due to rally)
            unrealized_pnl_usd=0.0,
            owner_strategy_id="quant_on_tap",
        ),
        "CRDO": Position(
            symbol="CRDO",
            exchange="OQ",
            qty=6.0,
            sellable_qty=6.0,
            avg_price=100.0,
            current_price=100.0,
            market_value_usd=600.0,  # 6%
            unrealized_pnl_usd=0.0,
            owner_strategy_id="quant_on_tap_why",
        ),
    }
    pf = _mk_portfolio(cash_usd=8800.0, positions=positions)  # total_equity = $10,000

    # 1) quant_alpha requests 5 shares @ $100 = $500 (5%), but external_quant bucket only has $300 (3%) left -> resized to 3 shares ($300)!
    qa_buy = OrderIntent(
        strategy_id="quant_alpha",
        symbol="PCG",
        exchange="NY",
        side="buy",
        qty=5.0,
        limit_price=100.0,
        confidence=0.85,
        indicators={"stop_loss": 95.0},
    )
    # 2) leveraged_trend_sleeve requests 20 shares of TQQQ @ $100 = $2,000 (20%) -> resized to 15 shares ($1,500 = 15.0% leveraged bucket cap)!
    lev_buy = OrderIntent(
        strategy_id="leveraged_trend_sleeve",
        symbol="TQQQ",
        exchange="OQ",
        side="buy",
        qty=20.0,
        limit_price=100.0,
        confidence=0.90,
        indicators={"stop_loss": 94.0},
    )
    # 3) RS Rotation requests 20 shares of META @ $100 = $2,000 (20%) -> resized to 12 shares ($1,200 = 12.0% single-stock cap)!
    rs_meta = OrderIntent(
        strategy_id="relative_strength_rotation",
        symbol="META",
        exchange="OQ",
        side="buy",
        qty=20.0,
        limit_price=100.0,
        confidence=0.92,
        indicators={"stop_loss": 95.0},
    )

    coord = PortfolioCoordinator(
        [
            StrategySlot(_StubStrategy("quant_alpha", [qa_buy]), enabled=True, priority=20, capital_allocation_pct=0.05),
            StrategySlot(_StubStrategy("leveraged_trend_sleeve", [lev_buy]), enabled=True, priority=14, capital_allocation_pct=0.15),
            StrategySlot(_StubStrategy("relative_strength_rotation", [rs_meta]), enabled=True, priority=12, capital_allocation_pct=0.50),
        ],
        capital_pool_mode="shared_pool",
        max_portfolio_open_risk_pct=15.0,
        max_gross_exposure_pct=0.98,
        max_single_position_pct=0.12,
        max_sector_exposure_pct=0.35,
        max_leveraged_exposure_pct=0.15,
    )

    accepted, report = coord.coordinate_with_report("2026-12-18", {}, pf)
    by_sym = {it.symbol: it for it in accepted}

    assert by_sym["PCG"].qty == pytest.approx(3.0)
    assert by_sym["PCG"].indicators["coord_limiting_cap"] == f"RISK_BUCKET_CAP:{RISK_BUCKET_EXTERNAL_QUANT}"

    assert by_sym["TQQQ"].qty == pytest.approx(15.0)
    assert by_sym["TQQQ"].indicators["coord_limiting_cap"] in ("LEVERAGED_ETF_CAP", "STRATEGY_CAPITAL_CAP")

    assert by_sym["META"].qty == pytest.approx(12.0)
    assert by_sym["META"].indicators["coord_limiting_cap"] == "SINGLE_POSITION_CAP"

    assert classify_risk_bucket("quant_alpha", "PCG") == RISK_BUCKET_EXTERNAL_QUANT
    assert classify_risk_bucket("leveraged_trend_sleeve", "TQQQ") == RISK_BUCKET_LEVERAGED_INVERSE
    assert classify_risk_bucket("relative_strength_rotation", "META") == RISK_BUCKET_CORE_SHARED
    assert report.risk_bucket_used_usd[RISK_BUCKET_EXTERNAL_QUANT] == pytest.approx(1500.0)
    assert report.risk_bucket_used_usd[RISK_BUCKET_LEVERAGED_INVERSE] == pytest.approx(1500.0)


def test_rs_rotation_post_deposit_topup_scales_in_undersized_full_slots() -> None:
    """When all entry_top_n slots hold pre-deposit small lots, RS Rotation emits top-up BUYs after a deposit."""
    import datetime as dt
    from trading_algorithms.strategies.relative_strength_rotation import RelativeStrengthRotationStrategy

    leaders = ["PLTR", "META", "COHR", "WDC", "AVGO"]
    base_date = dt.date(2026, 8, 3)

    def _bars(start_px: float, step: float) -> list[OHLCVBar]:
        out: list[OHLCVBar] = []
        d = base_date
        px = start_px
        for _ in range(70):
            while d.weekday() >= 5:
                d += dt.timedelta(days=1)
            out.append(
                OHLCVBar(
                    date=d.isoformat(),
                    open=px,
                    high=px * 1.01,
                    low=px * 0.99,
                    close=px,
                    volume=2_000_000.0,
                )
            )
            px += step
            d += dt.timedelta(days=1)
        return out

    market_data: dict[str, list[OHLCVBar]] = {"SPY": _bars(500.0, 0.8), "QQQ": _bars(450.0, 0.8), "IWM": _bars(210.0, 0.3)}
    for idx, sym in enumerate(leaders):
        market_data[sym] = _bars(100.0, 1.8 - idx * 0.15)
    as_of = market_data["SPY"][-1].date

    positions = {}
    for sym in leaders:
        px = market_data[sym][-1].close
        positions[sym] = Position(
            symbol=sym,
            exchange="OQ",
            qty=2.0,
            sellable_qty=2.0,
            avg_price=px * 0.97,
            current_price=px,
            market_value_usd=2.0 * px,
            unrealized_pnl_usd=2.0 * px * 0.03,
            entry_date=market_data[sym][-5].date,
            owner_strategy_id="relative_strength_rotation",
        )
    pf = _mk_portfolio(cash_usd=12000.0, positions=positions)
    pf.as_of = as_of

    strat = RelativeStrengthRotationStrategy(
        params={
            "enabled": True,
            "capital_allocation_pct": 0.85,
            "universe": leaders,
            "entry_top_n": 5,
            "allow_deposit_topup": True,
            "topup_min_deficit_ratio": 0.40,
        }
    )
    intents = strat.generate_signals(as_of, market_data, pf, context=MarketContext(fetched_at=f"{as_of}T15:00:00+00:00", vix=16.5))
    topup_buys = [it for it in intents if it.side == "buy"]
    assert len(topup_buys) >= 3
    assert all(bool(it.indicators.get("is_topup")) for it in topup_buys)


def test_soft_target_mode_90pct_gross_target_no_forced_sell_and_conviction_flex() -> None:
    """Verify 90% target gross exposure (10% cash reserve target) never force-sells >90% holdings,
    holds ordinary buys at 90%, and lets high-conviction signals flex autonomously within elastic bounds.
    """
    # Portfolio already at 91% invested ($9,100 holdings + $900 cash = $10,000 equity)
    positions = {
        "JPM": Position(
            symbol="JPM",
            exchange="NY",
            qty=45.5,
            sellable_qty=45.5,
            avg_price=190.0,
            current_price=200.0,
            market_value_usd=9100.0,
            unrealized_pnl_usd=455.0,
            owner_strategy_id="relative_strength_rotation",
        )
    }
    pf = _mk_portfolio(cash_usd=900.0, positions=positions)

    # 1) Ordinary low-conviction signal (confidence=0.45 -> score < 0.72): respects 90% target (0 new shares, 0 forced sells)
    ordinary_buy = OrderIntent(
        strategy_id="swing_trend_following",
        symbol="LLY",
        exchange="NY",
        side="buy",
        qty=3.0,
        limit_price=100.0,
        confidence=0.45,
        indicators={"live_rrr": 1.1, "stop_loss": 96.0},
    )
    # 2) High-conviction A+ signal (confidence=0.96, live_rrr=3.5, score=96 -> coord_signal_score ~0.91):
    #    flexes autonomously into the +5%p elastic band above 90% without exceeding real $900 buying power
    elite_buy = OrderIntent(
        strategy_id="volatility_contraction_breakout",
        symbol="XOM",
        exchange="NY",
        side="buy",
        qty=5.0,
        limit_price=100.0,
        confidence=0.96,
        indicators={"live_rrr": 3.5, "score": 96.0, "stop_loss": 96.0},
    )

    coord = PortfolioCoordinator(
        [
            StrategySlot(_StubStrategy("swing_trend_following", [ordinary_buy]), enabled=True, priority=20, capital_allocation_pct=0.25),
            StrategySlot(_StubStrategy("volatility_contraction_breakout", [elite_buy]), enabled=True, priority=15, capital_allocation_pct=0.25),
        ],
        capital_pool_mode="shared_pool",
        soft_target_mode=True,
        max_gross_exposure_pct=0.90,  # 90% target invested / 10% target cash
        max_single_position_pct=0.12,
        max_sector_exposure_pct=0.35,
        max_portfolio_open_risk_pct=15.0,
    )

    accepted, report = coord.coordinate_with_report("2026-12-18", {}, pf)
    assert report.soft_target_mode is True
    assert report.target_gross_exposure_pct == pytest.approx(0.90)
    # Zero forced sells even though holdings started at 91% (> 90% target)
    assert [it for it in accepted if it.side == "sell"] == []
    # High-conviction XOM flexed into elastic band (resized cleanly within 90%+flex), while ordinary LLY stayed blocked at target
    accepted_syms = {it.symbol: it for it in accepted if it.side == "buy"}
    assert "XOM" in accepted_syms
    assert 1.0 <= accepted_syms["XOM"].qty <= 5.0
    assert accepted_syms["XOM"].indicators["coord_soft_flex_scale"] > 0.5
    assert "LLY" not in accepted_syms


