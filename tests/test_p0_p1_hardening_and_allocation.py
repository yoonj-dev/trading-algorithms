"""Comprehensive tests for P0 safety hardening, P1 leverage/cash/regime/schema, and Auto-Allocation Engine."""

from __future__ import annotations

import datetime as dt

from trading_algorithms.allocation import (
    ALLOCATION_PRESETS,
    AllocationPreferences,
    apply_auto_allocations_to_configs,
    compute_auto_allocations,
)
from trading_algorithms.config_schema import (
    ALLOCATION_PREFERENCE_SPECS,
    export_config_schema,
    validate_allocation_preferences,
    validate_strategy_config,
)
from trading_algorithms.data_quality import (
    is_point_in_time_available,
    validate_vix_and_underlying,
)
from trading_algorithms.evaluation import (
    generate_multi_regime_dataset,
    run_strategy_backtest,
)
from trading_algorithms.models import (
    AccountRiskState,
    BacktestConfig,
    FeedStatus,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    OrderIntent,
    PendingOrder,
    PortfolioState,
    Position,
)
from trading_algorithms.portfolio_risk import (
    PortfolioCoordinator,
    StrategySlot,
    compute_portfolio_risk_snapshot,
)
from trading_algorithms.strategies.base import BaseStrategy, bars_up_to
from trading_algorithms.strategies.etf_dual_momentum import ETFDualMomentumStrategy
from trading_algorithms.strategies.leveraged_trend_sleeve import LeveragedTrendSleeveStrategy
from trading_algorithms.strategies.swing_trend_following import SwingTrendFollowingStrategy
from trading_algorithms.strategies.volatility_contraction_breakout import VolatilityContractionBreakoutStrategy
from trading_algorithms.universe import is_cash_parking_etf


def _make_bars(
    start_px: float,
    n: int = 80,
    step: float = 0.5,
    volume: float = 2_000_000.0,
    start_date: dt.date = dt.date(2025, 1, 2),
) -> list[OHLCVBar]:
    bars: list[OHLCVBar] = []
    cur = start_date
    px = start_px
    while len(bars) < n:
        if cur.weekday() < 5:
            o = max(1.0, px)
            c = max(1.0, px + step)
            h = max(o, c) * 1.01
            l = min(o, c) * 0.99
            bars.append(OHLCVBar(cur.isoformat(), o, h, l, c, volume))
            px = c
        cur += dt.timedelta(days=1)
    return bars


class _StubStrategy(BaseStrategy):
    def __init__(self, sid: str, intents: list[OrderIntent]) -> None:
        super().__init__(params={"enabled": True})
        self.strategy_id = sid
        self.display_name = sid
        self._intents = intents

    def generate_signals(self, as_of, market_data, portfolio, context=None):
        return list(self._intents)


# =====================================================================
# P0: Common Algorithm Safety
# =====================================================================

def test_p0_live_and_paper_fail_closed_on_missing_risk_session_or_outage_while_allowing_exits() -> None:
    bars = _make_bars(100.0, n=70, step=0.6)
    as_of = bars[-1].date
    # Drop last bar to trigger hard stop-loss on held position
    bars_drop = list(bars[:-1]) + [OHLCVBar(as_of, 90.0, 91.0, 88.0, 89.0, 2_000_000.0)]
    spy = _make_bars(500.0, n=70, step=0.5)

    strat = SwingTrendFollowingStrategy(params={"enabled": True, "universe": ["NVDA", "MSFT"], "capital_allocation_pct": 1.0})

    # 1) Missing account_risk in live mode -> blocks BUYs
    pf_no_risk = PortfolioState(
        as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0,
        holdings_value_usd=0.0, total_equity_usd=10000.0, account_risk=None,
    )
    ctx_live = MarketContext(
        fetched_at=f"{as_of}T15:00:00Z",
        execution_mode="live",
        market_session={"session": "regular", "is_open": True},
        live_quotes={"NVDA": bars[-1].close, "MSFT": bars[-1].close, "SPY": spy[-1].close},
    )
    assert [it for it in strat.generate_signals(as_of, {"NVDA": bars, "MSFT": bars, "SPY": spy}, pf_no_risk, ctx_live) if it.side == "buy"] == []

    # 2) Missing market_session in paper mode -> blocks BUYs
    pf_ok = PortfolioState(
        as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0,
        holdings_value_usd=0.0, total_equity_usd=10000.0, account_risk=AccountRiskState(),
    )
    ctx_no_sess = MarketContext(
        fetched_at=f"{as_of}T15:00:00Z",
        execution_mode="paper",
        market_session={},
        live_quotes={"NVDA": bars[-1].close, "SPY": spy[-1].close},
    )
    assert [it for it in strat.generate_signals(as_of, {"NVDA": bars, "SPY": spy}, pf_ok, ctx_no_sess) if it.side == "buy"] == []

    # 3) Market data outage blocks BUYs WITHOUT halting stop-loss SELL of existing position
    held_pos = Position(
        symbol="NVDA", exchange="OQ", qty=10, sellable_qty=10,
        avg_price=135.0, current_price=89.0, market_value_usd=890.0, unrealized_pnl_usd=-460.0,
        entry_date=bars[-5].date, peak_price=135.0, owner_strategy_id="swing_trend_following",
        initial_stop_loss=120.0,
    )
    pf_held = PortfolioState(
        as_of=as_of, cash_usd=9000.0, buying_power_usd=9000.0,
        holdings_value_usd=890.0, total_equity_usd=9890.0,
        positions={"NVDA": held_pos}, account_risk=AccountRiskState(),
    )
    ctx_outage = MarketContext(
        fetched_at=f"{as_of}T15:00:00Z",
        execution_mode="live",
        market_session={"session": "regular", "is_open": True},
        statuses={"market_data": FeedStatus(name="market_data", source="test", status="offline")},
    )
    signals = strat.generate_signals(as_of, {"NVDA": bars_drop, "MSFT": bars, "SPY": spy}, pf_held, ctx_outage)
    sells = [it for it in signals if it.side == "sell" and it.symbol == "NVDA"]
    buys = [it for it in signals if it.side == "buy"]
    assert len(sells) == 1
    assert buys == []


def test_p0_coordinator_final_stage_ownership_pending_and_bull_bear_conflict() -> None:
    as_of = "2025-05-01"
    pos_other = Position("AAPL", "OQ", 10, 10, 200.0, 205.0, 2050.0, 50.0, owner_strategy_id="other_strat")
    pos_mine = Position("MSFT", "OQ", 10, 10, 400.0, 405.0, 4050.0, 50.0, owner_strategy_id="s1")
    pf = PortfolioState(
        as_of=as_of,
        cash_usd=20000.0,
        buying_power_usd=20000.0,
        holdings_value_usd=6100.0,
        total_equity_usd=26100.0,
        positions={"AAPL": pos_other, "MSFT": pos_mine},
        pending_orders=[
            PendingOrder(order_id="p1", symbol="MSFT", side="sell", qty=7.0, limit_price=405.0, owner_strategy_id="s1", status="open"),
            PendingOrder(order_id="p2", symbol="SQQQ", side="buy", qty=50.0, limit_price=20.0, owner_strategy_id="bear_market_tactical", status="open"),
        ],
        account_risk=AccountRiskState(),
    )
    ctx = MarketContext(
        fetched_at=f"{as_of}T15:00:00Z",
        execution_mode="live",
        market_session={"session": "regular", "is_open": True},
        live_quotes={"AAPL": 205.0, "MSFT": 405.0, "TQQQ": 60.0, "SQQQ": 20.0},
    )
    stub = _StubStrategy(
        "s1",
        [
            OrderIntent("s1", "AAPL", "OQ", "sell", 5, "market", 205.0, 0.0, "wrong owner sell"),
            OrderIntent("s1", "MSFT", "OQ", "sell", 10, "market", 405.0, 0.0, "trim msft"),
            OrderIntent("s1", "TQQQ", "OQ", "buy", 10, "limit", 60.0, 0.05, "bull buy"),
        ],
    )
    coord = PortfolioCoordinator(
        [StrategySlot(stub, priority=10, capital_allocation_pct=0.5, enabled=True)],
        max_leveraged_exposure_pct=0.15,
    )
    approved, report = coord.coordinate_with_report(as_of, {}, pf, context=ctx)
    assert any(r["symbol"] == "AAPL" and "OWNERSHIP" in r["reason"] for r in report.rejected_intents)
    assert any(r["symbol"] == "MSFT" and "PENDING_SELL" in r["reason"] for r in report.rejected_intents)
    assert any(r["symbol"] == "TQQQ" and "BULL_BEAR_ETF_CONFLICT" in r["reason"] for r in report.rejected_intents)


def test_p0_point_in_time_lookahead_and_vcp_missing_volume_rejected() -> None:
    # 1) PIT helper blocks future timestamp & same-day AMC
    ok_future, _ = is_point_in_time_available(
        available_at="2025-05-02T14:00:00Z",
        as_of="2025-05-01",
        now_utc="2025-05-01T15:00:00Z",
    )
    assert ok_future is False

    ok_amc, _ = is_point_in_time_available(
        event_date="2025-05-01",
        announcement_session="AMC",
        as_of="2025-05-01",
        now_utc="2025-05-01T15:00:00Z",
        market_session={"session": "regular"},
    )
    assert ok_amc is False

    ok_past, _ = is_point_in_time_available(
        available_at="2025-05-01T12:00:00Z",
        as_of="2025-05-01",
        now_utc="2025-05-01T15:00:00Z",
    )
    assert ok_past is True

    # 2) bars_up_to filters out bars with available_at > as_of timestamp
    b1 = OHLCVBar("2025-05-01", 100, 102, 99, 101, 1000, available_at="2025-05-01T20:00:00Z")
    b0 = OHLCVBar("2025-04-30", 98, 100, 97, 99, 1000, available_at="2025-04-30T20:00:00Z")
    filtered = bars_up_to([b0, b1], "2025-05-01T15:00:00Z")
    assert [b.date for b in filtered] == ["2025-04-30"]

    # 3) VCP rejects missing volume (volume=0) instead of assuming 1.5x
    bars_novol = _make_bars(100.0, n=70, step=0.4, volume=0.0)
    # Build classic VCP contraction (wide prior range -> tight recent range) + breakout on last bar with 0 volume
    for i in range(45, 55):
        b = bars_novol[i]
        bars_novol[i] = OHLCVBar(b.date, b.open, b.close * 1.05, b.close * 0.95, b.close, 0.0)
    pivot_hi = max(b.high for b in bars_novol[55:69])
    for i in range(55, 69):
        b = bars_novol[i]
        c = bars_novol[54].close + 0.05 * (i - 54)
        bars_novol[i] = OHLCVBar(b.date, c, c * 1.004, c * 0.996, c, 0.0)
    last_b = bars_novol[-1]
    brk = max(pivot_hi, bars_novol[-2].high) * 1.03
    bars_novol[-1] = OHLCVBar(last_b.date, brk * 0.99, brk * 1.01, brk * 0.985, brk, 0.0)
    as_of = bars_novol[-1].date
    spy = _make_bars(500.0, n=70, step=0.3)
    pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
    ctx = MarketContext(fetched_at=f"{as_of}T15:00:00Z", execution_mode="backtest")
    vcp = VolatilityContractionBreakoutStrategy(params={"enabled": True, "universe": ["NVDA"], "capital_allocation_pct": 1.0})
    buys = [it for it in vcp.generate_signals(as_of, {"NVDA": bars_novol, "SPY": spy}, pf, ctx) if it.side == "buy"]
    assert buys == []
    diag = ctx.strategy_diagnostics.get("volatility_contraction_breakout", {})
    assert any("MISSING_VOLUME_DATA" in e.get("reason", "") for e in diag.get("exclusions", []))


# =====================================================================
# P1: Leveraged ETF Improvements
# =====================================================================

def test_p1_leveraged_vix_staleness_gap_down_and_tech_overlap() -> None:
    # 1) VIX missing/stale validation
    qqq = _make_bars(400.0, n=80, step=1.0)
    as_of = qqq[-1].date
    ctx_no_vix = MarketContext(fetched_at=f"{as_of}T15:00:00Z", vix=None, execution_mode="live")
    ok, reasons = validate_vix_and_underlying(ctx_no_vix, qqq, as_of, require_vix=True)
    assert not ok and "VIX_MISSING_OR_INVALID" in reasons

    ctx_stale_vix = MarketContext(
        fetched_at=f"{as_of}T15:00:00Z",
        vix=18.0,
        execution_mode="live",
        statuses={"vix": FeedStatus(name="vix", source="test", status="stale")},
    )
    ok_stale, reasons_stale = validate_vix_and_underlying(ctx_stale_vix, qqq, as_of, require_vix=True)
    assert not ok_stale and any("VIX_FEED_INVALID" in r for r in reasons_stale)

    # 2) Overnight gap-down triggers immediate exit on held TQQQ
    tqqq = _make_bars(50.0, n=80, step=0.4)
    prev_tqqq_close = tqqq[-2].close
    gap_px = round(prev_tqqq_close * 0.91, 2)  # -9% overnight gap-down > 6% threshold
    pf_gap = PortfolioState(
        as_of=as_of, cash_usd=8500.0, buying_power_usd=8500.0,
        holdings_value_usd=1500.0, total_equity_usd=10000.0,
        positions={"TQQQ": Position("TQQQ", "OQ", 20, 20, prev_tqqq_close, gap_px, 20 * gap_px, -100.0, entry_date=qqq[-10].date, owner_strategy_id="leveraged_trend_sleeve")},
        account_risk=AccountRiskState(),
    )
    ctx_gap = MarketContext(
        fetched_at=f"{as_of}T14:00:00Z",
        vix=18.0,
        execution_mode="backtest",
        live_quotes={"TQQQ": gap_px, "QQQ": qqq[-1].close},
        live_quote_details={"TQQQ": LiveQuote("TQQQ", gap_px, prev_close=prev_tqqq_close, as_of=f"{as_of}T14:00:00Z")},
    )
    lts = LeveragedTrendSleeveStrategy(params={"enabled": True, "overnight_gap_stop_pct": 6.0, "strict_live_quotes": False})
    gap_intents = lts.generate_signals(as_of, {"QQQ": qqq, "SPY": qqq, "TQQQ": tqqq}, pf_gap, ctx_gap)
    assert any(it.side == "sell" and it.symbol == "TQQQ" and "overnight_gap_down" in it.rationale_summary.lower() for it in gap_intents)

    # 3) Underlying tech overlap computation between ordinary tech stocks & leveraged ETFs
    pf_overlap = PortfolioState(
        as_of=as_of, cash_usd=2000.0, buying_power_usd=2000.0,
        holdings_value_usd=8000.0, total_equity_usd=10000.0,
        positions={
            "NVDA": Position("NVDA", "OQ", 40, 40, 100.0, 100.0, 4000.0, 0.0),
            "TQQQ": Position("TQQQ", "OQ", 25, 25, 60.0, 60.0, 1500.0, 0.0),
            "JPM": Position("JPM", "NY", 10, 10, 250.0, 250.0, 2500.0, 0.0),
        },
    )
    snap = compute_portfolio_risk_snapshot(pf_overlap)
    assert snap.tech_overlap_effective_usd > 6500.0
    assert snap.tech_overlap_effective_pct > 0.65
    assert "NASDAQ100" in snap.underlying_overlap_exposure_usd


# =====================================================================
# P1: Cash / Idle Funds Policy (Meritz Foreign Currency RP Separation)
# =====================================================================

def test_p1_cash_parking_off_by_default_and_broker_orderable_cash() -> None:
    assert is_cash_parking_etf("SGOV") is True
    assert is_cash_parking_etf("BIL") is True
    assert is_cash_parking_etf("QQQ") is False

    # Defaults are OFF across strategies and schema
    assert ETFDualMomentumStrategy.default_params["park_in_safe_asset"] is False
    assert LeveragedTrendSleeveStrategy.default_params["park_in_safe_asset"] is False
    assert validate_strategy_config({}).resolved_params["park_in_safe_asset"] is False

    # ETF Dual Momentum holds USD cash (0 buys) in downtrend by default
    spy_dn = _make_bars(500.0, n=80, step=-1.2)
    qqq_dn = _make_bars(450.0, n=80, step=-1.2)
    sgov = _make_bars(100.0, n=80, step=0.01)
    as_of = spy_dn[-1].date
    pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
    edm = ETFDualMomentumStrategy(params={"enabled": True, "universe": ["SPY", "QQQ"], "safe_asset": "SGOV"})
    assert [it for it in edm.generate_signals(as_of, {"SPY": spy_dn, "QQQ": qqq_dn, "SGOV": sgov}, pf) if it.side == "buy"] == []

    # Coordinator blocks autonomous SGOV parking when allow_cash_parking_etfs=False,
    # but permits explicit investment selection (is_investment_selection=True)
    stub = _StubStrategy(
        "etf_dual_momentum",
        [
            OrderIntent("etf_dual_momentum", "SGOV", "AM", "buy", 10, "limit", 100.0, 0.1, "park idle", indicators={"is_cash_parking": True}),
            OrderIntent("etf_dual_momentum", "BIL", "AM", "buy", 5, "limit", 91.5, 0.05, "selected bond etf", indicators={"is_investment_selection": True, "is_cash_parking": False}),
        ],
    )
    coord = PortfolioCoordinator(
        [StrategySlot(stub, priority=10, capital_allocation_pct=0.5)],
        allow_cash_parking_etfs=False,
    )
    approved, rep = coord.coordinate_with_report(as_of, {}, pf)
    assert any(r["symbol"] == "SGOV" and "CASH_PARKING_DISABLED" in r["reason"] for r in rep.rejected_intents)
    assert any(it.symbol == "BIL" and it.side == "buy" for it in approved)

    # Broker orderable cash supersedes raw cash_usd (RP separated into broker domain)
    pf_rp = PortfolioState(
        as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0,
        holdings_value_usd=0.0, total_equity_usd=10000.0,
        broker_orderable_cash_usd=2500.0, broker_rp_balance_usd=7500.0,
    )
    assert pf_rp.effective_available_buying_power_usd() == 2500.0

    # Backtest separates RP interest income without distorting algorithm equity
    ds = generate_multi_regime_dataset("downtrend", n_days=30, warmup_days=60, seed=7)
    cfg0 = BacktestConfig(start_date=ds.dates[60], end_date=ds.dates[-1], initial_capital_usd=10000.0, rp_annual_yield_pct=0.0)
    cfg4 = BacktestConfig(start_date=ds.dates[60], end_date=ds.dates[-1], initial_capital_usd=10000.0, rp_annual_yield_pct=4.5)
    r0 = run_strategy_backtest(ETFDualMomentumStrategy(params={"enabled": True}), ds, config=cfg0)
    r4 = run_strategy_backtest(ETFDualMomentumStrategy(params={"enabled": True}), ds, config=cfg4)
    assert r0.final_equity_usd == r4.final_equity_usd  # RP never contaminates algorithm return
    assert r4.rp_interest_income_usd > 0.0
    assert r4.avg_idle_cash_pct > 0.0


# =====================================================================
# P1: Market Regime Sizing (No Double-Counting) & Korean Config Schema
# =====================================================================

def test_p1_regime_scaling_no_double_counting_and_korean_schema_completeness() -> None:
    as_of = "2025-05-01"
    pf = PortfolioState(
        as_of=as_of, cash_usd=20000.0, buying_power_usd=20000.0,
        holdings_value_usd=0.0, total_equity_usd=20000.0,
    )
    ctx_chop = MarketContext(
        fetched_at=f"{as_of}T15:00:00Z",
        execution_mode="backtest",
        market_regime={"regime": "NEUTRAL_ROTATION"},
    )
    stub_a = _StubStrategy("relative_strength_rotation", [OrderIntent("relative_strength_rotation", "NVDA", "OQ", "buy", 10, "limit", 100.0, 0.05, "a")])
    stub_b = _StubStrategy("relative_strength_rotation", [OrderIntent("relative_strength_rotation", "MSFT", "OQ", "buy", 10, "limit", 100.0, 0.05, "b")])

    # Regime NEUTRAL_ROTATION suitability for relative_strength_rotation is 0.6
    coord_scaled = PortfolioCoordinator(
        [StrategySlot(stub_a, priority=10, capital_allocation_pct=0.5, regime_pre_applied=False)],
        apply_regime_suitability=True,
        allocation_scoring_mode="risk_adjusted",
    )
    approved_scaled, _ = coord_scaled.coordinate_with_report(as_of, {}, pf, context=ctx_chop)

    coord_pre = PortfolioCoordinator(
        [StrategySlot(stub_b, priority=10, capital_allocation_pct=0.5, regime_pre_applied=True)],
        apply_regime_suitability=True,
        allocation_scoring_mode="risk_adjusted",
    )
    approved_pre, _ = coord_pre.coordinate_with_report(as_of, {}, pf, context=ctx_chop)

    assert approved_scaled[0].qty == 6.0  # 10 * 0.6
    assert approved_pre[0].qty == 10.0    # not double-counted

    # Schema completeness: all registered strategies + 100% Korean label_ko & description_ko
    from trading_algorithms import list_default_strategies

    schema = export_config_schema()
    assert len(schema["strategies"]) == len(list_default_strategies()) >= 18
    assert len(schema["allocation_preferences"]) == len(ALLOCATION_PREFERENCE_SPECS)
    assert set(schema["allocation_presets"].keys()) == {"conservative", "balanced", "aggressive", "ultra_aggressive"}
    for group_name in ("safety_guards", "policy_fields", "allocation_preferences"):
        for field_dict in schema[group_name]:
            assert field_dict["label_ko"], f"Missing label_ko for {group_name}.{field_dict['key']}"
            assert field_dict["description_ko"], f"Missing description_ko for {group_name}.{field_dict['key']}"
    for sid, specs in schema["strategies"].items():
        for field_dict in specs:
            assert field_dict["label_ko"], f"Missing label_ko for {sid}.{field_dict['key']}"
            assert field_dict["description_ko"], f"Missing description_ko for {sid}.{field_dict['key']}"


# =====================================================================
# Preference-Driven Automatic Capital Allocation Engine
# =====================================================================

def test_auto_allocation_toggle_off_redistributes_and_leaves_cash_when_capped() -> None:
    base_cfgs = {
        "intraday_market_reactive": {"enabled": True, "capital_allocation_pct": 0.30, "enable_leveraged_intraday_sleeve": True},
        "ontap_quant_picks": {"enabled": True, "capital_allocation_pct": 0.25},
        "swing_trend_following": {"enabled": True, "capital_allocation_pct": 0.25},
        "etf_dual_momentum": {"enabled": True, "capital_allocation_pct": 0.20},
    }
    prefs = AllocationPreferences(
        allocation_mode="auto",
        aggressiveness=75.0,
        leverage_preference_pct=0.125,
        max_leveraged_exposure_pct=0.15,
        max_single_strategy_allocation_pct=0.45,
    )
    res_all = compute_auto_allocations(base_cfgs, prefs)
    assert abs(res_all.total_allocated_pct - 1.0) < 1e-3
    assert res_all.unallocated_cash_pct < 1e-3

    # Toggle two strategies OFF -> remaining two hit 0.45 cap each (total 0.90), 0.10 stays USD cash!
    toggled = {k: dict(v) for k, v in base_cfgs.items()}
    toggled["swing_trend_following"]["enabled"] = False
    toggled["etf_dual_momentum"]["enabled"] = False
    res_toggled = compute_auto_allocations(toggled, prefs)
    assert res_toggled.allocations["swing_trend_following"] == 0.0
    assert res_toggled.allocations["etf_dual_momentum"] == 0.0
    assert res_toggled.allocations["intraday_market_reactive"] == 0.45
    assert res_toggled.allocations["ontap_quant_picks"] == 0.45
    assert abs(res_toggled.unallocated_cash_pct - 0.10) < 1e-3


def test_auto_allocation_aggressiveness_shifts_toward_high_beta_strategies() -> None:
    cfgs = {
        "target_rebalance": {"enabled": True},
        "etf_dual_momentum": {"enabled": True},
        "relative_strength_rotation": {"enabled": True},
        "event_driven_momentum": {"enabled": True},
    }
    res_low = compute_auto_allocations(
        cfgs,
        AllocationPreferences(allocation_mode="auto", aggressiveness=15.0, max_single_strategy_allocation_pct=0.80),
    )
    res_high = compute_auto_allocations(
        cfgs,
        AllocationPreferences(allocation_mode="auto", aggressiveness=95.0, max_single_strategy_allocation_pct=0.80),
    )
    high_beta_low = res_low.allocations["relative_strength_rotation"] + res_low.allocations["event_driven_momentum"]
    high_beta_high = res_high.allocations["relative_strength_rotation"] + res_high.allocations["event_driven_momentum"]
    assert high_beta_high > high_beta_low + 0.15


def test_auto_allocation_leverage_preference_respects_unified_cap() -> None:
    cfgs = {
        "intraday_market_reactive": {"enabled": True, "enable_leveraged_intraday_sleeve": True},
        "leveraged_trend_sleeve": {"enabled": True},
        "ontap_quant_picks": {"enabled": True},
        "swing_trend_following": {"enabled": True},
    }
    res_low_lev = compute_auto_allocations(
        cfgs,
        AllocationPreferences(allocation_mode="auto", leverage_preference_pct=0.06, max_leveraged_exposure_pct=0.15),
    )
    res_high_lev = compute_auto_allocations(
        cfgs,
        AllocationPreferences(allocation_mode="auto", leverage_preference_pct=0.20, max_leveraged_exposure_pct=0.15),
    )
    assert res_low_lev.total_leveraged_target_pct <= 0.06 + 1e-4
    assert res_high_lev.total_leveraged_target_pct > res_low_lev.total_leveraged_target_pct
    assert res_high_lev.total_leveraged_target_pct <= 0.15 + 1e-4
    assert res_high_lev.leveraged_sleeve_targets["intraday_market_reactive"] > 0.0
    assert res_high_lev.leveraged_sleeve_targets["leveraged_trend_sleeve"] > 0.0


def test_manual_mode_never_overwrites_saved_allocations_and_presets_validate() -> None:
    saved = {
        "intraday_market_reactive": {"enabled": True, "capital_allocation_pct": 0.37, "leveraged_sleeve_target_pct": 0.07},
        "ontap_quant_picks": {"enabled": True, "capital_allocation_pct": 0.23},
        "leveraged_trend_sleeve": {"enabled": False, "capital_allocation_pct": 0.15},
    }
    updated, res = apply_auto_allocations_to_configs(
        saved,
        AllocationPreferences(allocation_mode="manual", aggressiveness=95.0, leverage_preference_pct=0.15),
    )
    assert res.allocation_mode == "manual"
    assert updated["intraday_market_reactive"]["capital_allocation_pct"] == 0.37
    assert updated["ontap_quant_picks"]["capital_allocation_pct"] == 0.23
    assert updated["leveraged_trend_sleeve"]["capital_allocation_pct"] == 0.15

    for preset_id, pdata in ALLOCATION_PRESETS.items():
        vr = validate_allocation_preferences({"allocation_mode": "auto", **pdata})
        assert vr.valid is True, f"Preset {preset_id} failed validation: {vr.errors}"
