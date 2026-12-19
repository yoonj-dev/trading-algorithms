"""Comprehensive tests for all 12 strategies (5 core + 7 aggressive), unified leverage cap, and evaluation."""

from __future__ import annotations

import datetime as dt
import pytest

from trading_algorithms import (
    AccountRiskState,
    BearMarketTacticalStrategy,
    EarningsSurpriseMomentumStrategy,
    EventDrivenMomentumStrategy,
    LeveragedEtfDaytradeStrategy,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    OpeningRangeBreakoutStrategy,
    OrderIntent,
    PortfolioCoordinator,
    PortfolioState,
    Position,
    RelativeStrengthRotationStrategy,
    ShortTermMeanReversionStrategy,
    StrategySlot,
    VolatilityContractionBreakoutStrategy,
    compute_portfolio_risk_snapshot,
    export_config_schema,
    is_bear_leveraged_etf,
    is_bull_leveraged_etf,
    is_leveraged_etf,
    list_default_strategies,
)
from trading_algorithms.evaluation import run_twelve_strategy_evaluation
from trading_algorithms.strategies.base import BaseStrategy


def _bars(start_price: float, n: int = 70, step: float = 0.25, *, start_date: str = "2026-01-02", volume: float = 1_500_000.0) -> list[OHLCVBar]:
    out: list[OHLCVBar] = []
    d = dt.date.fromisoformat(start_date)
    for i in range(n):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        px = max(1.0, start_price + i * step)
        out.append(OHLCVBar(d.isoformat(), px - 0.15, px + 0.4, px - 0.4, px, volume))
        d += dt.timedelta(days=1)
    return out


class _Stub(BaseStrategy):
    def __init__(self, sid: str, intents: list[OrderIntent]) -> None:
        super().__init__()
        self.strategy_id = sid
        self._intents = intents

    def generate_signals(self, as_of, market_data, portfolio, context=None):
        return list(self._intents)


class TestTwelveStrategyRegistryAndSchema:
    def test_registry_and_korean_schema_cover_all_12_strategies(self) -> None:
        strats = list_default_strategies()
        assert len(strats) == 19
        sids = {s.strategy_id for s in strats}
        expected = {
            "intraday_market_reactive",
            "ontap_quant_picks",
            "quant_on_tap",
            "quant_on_tap_why",
            "quant_alpha",
            "swing_trend_following",
            "etf_dual_momentum",
            "target_rebalance",
            "earnings_surprise_momentum",
            "opening_range_breakout",
            "short_term_mean_reversion",
            "relative_strength_rotation",
            "volatility_contraction_breakout",
            "event_driven_momentum",
            "bear_market_tactical",
            "leveraged_trend_sleeve",
            "leveraged_etf_daytrade",
            "premarket_gap_catalyst",
            "afterhours_catalyst_drift",
        }
        assert sids == expected
        schema = export_config_schema()
        assert set(schema["strategies"].keys()) == expected
        # Verify Korean labels & descriptions on new aggressive, leveraged daytrade & extended-hours strategies
        for sid in ("earnings_surprise_momentum", "opening_range_breakout", "short_term_mean_reversion", "relative_strength_rotation", "volatility_contraction_breakout", "event_driven_momentum", "bear_market_tactical", "leveraged_trend_sleeve", "leveraged_etf_daytrade", "premarket_gap_catalyst", "afterhours_catalyst_drift"):
            fields = schema["strategies"][sid]
            assert any(f.get("label_ko") and f.get("description_ko") for f in fields)


class TestPhase1AggressiveStrategies:
    def test_pead_blocks_future_earnings_and_buys_point_in_time_beat(self) -> None:
        bars = _bars(100.0, n=30, step=0.2)
        last = bars[-1]
        # Gap up +4% on strong volume, closing near high
        bars[-1] = OHLCVBar(last.date, last.close * 1.04, last.close * 1.06, last.close * 1.035, last.close * 1.055, 4_000_000.0)
        spy = _bars(500.0, n=30, step=0.1)
        as_of = last.date
        pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        ctx = MarketContext(
            fetched_at=f"{as_of}T15:00:00Z",
            live_quote_details={
                "NVDA": LiveQuote("NVDA", bars[-1].close, prev_close=bars[-2].close, open_price=bars[-1].open, vwap=bars[-1].open, volume=4_000_000.0, as_of=f"{as_of}T15:00:00Z"),
                "FUTR": LiveQuote("FUTR", bars[-1].close, prev_close=bars[-2].close, open_price=bars[-1].open, vwap=bars[-1].open, volume=4_000_000.0, as_of=f"{as_of}T15:00:00Z"),
            },
            earnings_results={
                "NVDA": {"announced_date": as_of, "eps_surprise_pct": 14.0, "revenue_surprise_pct": 5.0, "revenue_growth_yoy_pct": 28.0, "guidance": "raised"},
                "FUTR": {"announced_date": "2099-01-01", "eps_surprise_pct": 50.0, "revenue_surprise_pct": 20.0, "revenue_growth_yoy_pct": 40.0, "guidance": "raised"},
            },
        )
        strat = EarningsSurpriseMomentumStrategy(params={"enabled": True, "capital_allocation_pct": 1.0})
        intents = strat.generate_signals(as_of, {"NVDA": bars, "FUTR": bars, "SPY": spy}, pf, context=ctx)
        assert [it.symbol for it in intents if it.side == "buy"] == ["NVDA"]
        assert "earnings_surprise_momentum" in ctx.strategy_diagnostics

    def test_mean_reversion_forbids_averaging_down_and_requires_bounce(self) -> None:
        bars = _bars(120.0, n=30, step=0.2)
        # Create sharp 4-day oversold plunge + intraday bounce on last bar
        for idx, px in zip((-4, -3, -2), (118.0, 112.0, 105.0)):
            b = bars[idx]
            bars[idx] = OHLCVBar(b.date, px + 1.0, px + 1.5, px - 1.0, px, 2_000_000.0)
        b_last = bars[-1]
        bars[-1] = OHLCVBar(b_last.date, 101.0, 103.5, 99.5, 102.5, 3_000_000.0)
        as_of = b_last.date
        spy = _bars(500.0, n=30, step=0.1)

        # Already held -> MUST NOT average down / martingale!
        pos_held = Position("AAPL", "OQ", 10, 10, 115.0, 102.5, 1025.0, -125.0, owner_strategy_id="short_term_mean_reversion")
        pf_held = PortfolioState(as_of=as_of, cash_usd=8000.0, buying_power_usd=8000.0, holdings_value_usd=1025.0, total_equity_usd=9025.0, positions={"AAPL": pos_held})
        strat = ShortTermMeanReversionStrategy(params={"enabled": True, "universe": ["AAPL"], "capital_allocation_pct": 1.0})
        buys_held = [it for it in strat.generate_signals(as_of, {"AAPL": bars, "SPY": spy}, pf_held) if it.side == "buy"]
        assert buys_held == []

        # Flat portfolio with bounce confirmed -> buys!
        pf_flat = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        buys_flat = [it for it in strat.generate_signals(as_of, {"AAPL": bars, "SPY": spy}, pf_flat) if it.side == "buy"]
        assert len(buys_flat) == 1 and buys_flat[0].symbol == "AAPL"

        # Stale/halted live quote in live mode must record exclusion without AttributeError on QuoteValidationResult
        pf_flat_live = PortfolioState(
            as_of=as_of,
            cash_usd=10000.0,
            buying_power_usd=10000.0,
            holdings_value_usd=0.0,
            total_equity_usd=10000.0,
            account_risk=AccountRiskState(),
        )
        ctx_bad = MarketContext(
            fetched_at=f"{as_of}T15:00:00Z",
            execution_mode="live",
            market_session={"session": "regular", "is_open": True, "minutes_to_regular_close": 180},
            live_quote_details={"AAPL": LiveQuote("AAPL", 102.5, halted=True, as_of=f"{as_of}T15:00:00Z")},
        )
        assert strat.generate_signals(as_of, {"AAPL": bars, "SPY": spy}, pf_flat_live, context=ctx_bad) == []
        assert any("INVALID_QUOTE" in e["reason"] for e in ctx_bad.strategy_diagnostics["short_term_mean_reversion"]["exclusions"])

    def test_orb_breakout_entry_and_eod_flatten(self) -> None:
        bars = _bars(100.0, n=25, step=0.2)
        spy = _bars(500.0, n=25, step=0.2)
        as_of = bars[-1].date
        pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        ctx = MarketContext(
            fetched_at=f"{as_of}T14:00:00Z",
            market_session={"session": "regular", "minutes_to_regular_close": 240},
            opening_ranges={"NVDA": {"high": 106.0, "low": 104.5, "premarket_gap_pct": 1.5, "rvol": 1.8}},
            live_quote_details={
                "NVDA": LiveQuote("NVDA", 106.4, prev_close=104.0, open_price=105.0, vwap=105.6, volume=3_000_000.0, as_of=f"{as_of}T14:00:00Z"),
                "SPY": LiveQuote("SPY", 506.0, prev_close=504.0, open_price=504.5, vwap=505.0, as_of=f"{as_of}T14:00:00Z"),
            },
        )
        strat = OpeningRangeBreakoutStrategy(params={"enabled": True, "capital_allocation_pct": 1.0})
        buys = [it for it in strat.generate_signals(as_of, {"NVDA": bars, "SPY": spy}, pf, context=ctx) if it.side == "buy"]
        assert len(buys) == 1 and buys[0].symbol == "NVDA"

        # Near EOD -> flattens owned position and blocks new buys
        pos = Position("NVDA", "OQ", 10, 10, 106.4, 107.0, 1070.0, 6.0, owner_strategy_id="opening_range_breakout")
        pf_eod = PortfolioState(as_of=as_of, cash_usd=8000.0, buying_power_usd=8000.0, holdings_value_usd=1070.0, total_equity_usd=9070.0, positions={"NVDA": pos})
        ctx.market_session = {"session": "regular", "minutes_to_regular_close": 10}
        eod_intents = strat.generate_signals(as_of, {"NVDA": bars, "SPY": spy}, pf_eod, context=ctx)
        assert [it.side for it in eod_intents] == ["sell"]


class TestPhase2And3AggressiveStrategies:
    def test_rs_rotation_and_vcp_breakout(self) -> None:
        spy = _bars(500.0, n=70, step=0.1)
        ldr = _bars(100.0, n=70, step=0.8)
        lag = _bars(100.0, n=70, step=-0.1)
        as_of = spy[-1].date
        pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        rs_strat = RelativeStrengthRotationStrategy(params={"enabled": True, "universe": ["NVDA", "INTC"], "entry_top_n": 1, "capital_allocation_pct": 1.0})
        buys = [it for it in rs_strat.generate_signals(as_of, {"SPY": spy, "NVDA": ldr, "INTC": lag}, pf) if it.side == "buy"]
        assert len(buys) == 1 and buys[0].symbol == "NVDA"

        # VCP: Stage-2 uptrend -> wide volatility earlier -> tight contraction last 15 bars -> high-volume breakout
        vcp_bars = _bars(100.0, n=70, step=0.5, volume=1_000_000.0)
        # Earlier volatility (bars -35 to -16) wide range
        for i in range(-35, -16):
            b = vcp_bars[i]
            vcp_bars[i] = OHLCVBar(b.date, b.close, b.close + 4.0, b.close - 4.0, b.close, 1_500_000.0)
        # Tight consolidation (bars -16 to -1) narrow range + dry volume
        pivot = vcp_bars[-16].close
        for i in range(-16, -1):
            b = vcp_bars[i]
            vcp_bars[i] = OHLCVBar(b.date, pivot, pivot + 0.5, pivot - 0.5, pivot, 600_000.0)
        # Breakout bar on high volume
        b_end = vcp_bars[-1]
        vcp_bars[-1] = OHLCVBar(b_end.date, pivot + 0.2, pivot + 2.5, pivot + 0.1, pivot + 2.2, 2_000_000.0)
        vcp_strat = VolatilityContractionBreakoutStrategy(params={"enabled": True, "universe": ["AVGO"], "capital_allocation_pct": 1.0})
        vcp_buys = [it for it in vcp_strat.generate_signals(b_end.date, {"SPY": spy, "AVGO": vcp_bars}, pf) if it.side == "buy"]
        assert len(vcp_buys) == 1 and vcp_buys[0].symbol == "AVGO"

    def test_bear_tactical_unified_leverage_cap_and_bull_bear_conflict(self) -> None:
        assert is_leveraged_etf("SQQQ") and is_bear_leveraged_etf("SQQQ")
        assert is_leveraged_etf("SOXL") and is_bull_leveraged_etf("SOXL")

        # Unified 15% cap across BOTH bull (SOXL) + bear (SQQQ)
        pos_soxl = Position("SOXL", "AX", 20, 20, 50.0, 50.0, 1000.0, 0.0, owner_strategy_id="intraday_market_reactive")
        pf = PortfolioState(as_of="2026-06-15", cash_usd=9000.0, buying_power_usd=9000.0, holdings_value_usd=1000.0, total_equity_usd=10000.0, positions={"SOXL": pos_soxl})
        snap = compute_portfolio_risk_snapshot(pf)
        assert snap.leveraged_exposure_pct == pytest.approx(10.0)

        # Opposing bull-leveraged (SOXL held) blocks bear-inverse (SQQQ) buy in PortfolioCoordinator!
        buy_sqqq = OrderIntent("bear_market_tactical", "SQQQ", "OQ", "buy", 10, "01", 40.0, indicators={"stop_loss": 38.0})
        coord = PortfolioCoordinator([StrategySlot(_Stub("bear_market_tactical", [buy_sqqq]), enabled=True, priority=10, capital_allocation_pct=1.0)])
        _intents, report = coord.coordinate_with_report("2026-06-15", {}, pf)
        assert report.accepted_buys == []
        assert any(r["reason"] == "OPPOSING_BULL_BEAR_ETF_CONFLICT" for r in report.rejected_intents)

        # Confirmed multi-signal bear market -> BearMarketTactical enters within unified 15% cap
        spy_down = _bars(550.0, n=60, step=-1.5)
        qqq_down = _bars(480.0, n=60, step=-1.5)
        sqqq_up = _bars(30.0, n=60, step=0.3)
        as_of = spy_down[-1].date
        pf_flat = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        ctx = MarketContext(
            fetched_at=f"{as_of}T15:00:00Z",
            vix=29.0,
            live_quote_details={
                "SPY": LiveQuote("SPY", spy_down[-1].close, prev_close=spy_down[-2].close, vwap=spy_down[-1].close + 2.0, as_of=f"{as_of}T15:00:00Z"),
                "QQQ": LiveQuote("QQQ", qqq_down[-1].close * 0.985, prev_close=qqq_down[-2].close, vwap=qqq_down[-1].close + 2.0, as_of=f"{as_of}T15:00:00Z"),
                "SQQQ": LiveQuote("SQQQ", sqqq_up[-1].close, prev_close=sqqq_up[-2].close, as_of=f"{as_of}T15:00:00Z"),
            },
        )
        bear_strat = BearMarketTacticalStrategy(params={"enabled": True, "capital_allocation_pct": 1.0})
        bear_buys = [it for it in bear_strat.generate_signals(as_of, {"SPY": spy_down, "QQQ": qqq_down, "SQQQ": sqqq_up}, pf_flat, context=ctx) if it.side == "buy"]
        assert len(bear_buys) >= 1
        sqqq_order = next(it for it in bear_buys if it.symbol == "SQQQ")
        assert (sqqq_order.qty * float(sqqq_order.limit_price or 0.0)) <= 1500.0 + 1e-6

    def test_event_driven_momentum_blocks_without_news_and_filters_rumors(self) -> None:
        bars = _bars(100.0, n=25, step=0.2)
        spy = _bars(500.0, n=25, step=0.1)
        as_of = bars[-1].date
        pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        strat = EventDrivenMomentumStrategy(params={"enabled": True, "capital_allocation_pct": 1.0})

        # No news -> must block entries
        ctx_empty = MarketContext(fetched_at=f"{as_of}T15:00:00Z")
        assert strat.generate_signals(as_of, {"NVDA": bars, "SPY": spy}, pf, context=ctx_empty) == []
        assert ctx_empty.strategy_diagnostics["event_driven_momentum"]["status"] == "blocked_no_news_data"

        # Verified fresh catalyst + price/volume reaction -> buys; rumor -> excluded
        ctx_news = MarketContext(
            fetched_at=f"{as_of}T15:00:00Z",
            live_quote_details={
                "NVDA": LiveQuote("NVDA", 110.0, prev_close=105.0, vwap=108.5, volume=3_500_000.0, as_of=f"{as_of}T15:00:00Z"),
                "RUMR": LiveQuote("RUMR", 110.0, prev_close=105.0, vwap=108.5, volume=3_500_000.0, as_of=f"{as_of}T15:00:00Z"),
            },
            news_events=[
                {"symbol": "NVDA", "event_type": "large_contract", "importance": 0.9, "credibility": 0.95, "novelty": 0.9, "relevance": 0.95, "sentiment": 0.85, "published_at": f"{as_of}T13:00:00Z"},
                {"symbol": "RUMR", "event_type": "m_and_a", "importance": 0.95, "credibility": 0.9, "novelty": 0.9, "relevance": 0.9, "sentiment": 0.9, "is_rumor": True, "published_at": f"{as_of}T13:00:00Z"},
            ],
        )
        buys = [it for it in strat.generate_signals(as_of, {"NVDA": bars, "RUMR": bars, "SPY": spy}, pf, context=ctx_news) if it.side == "buy"]
        assert [it.symbol for it in buys] == ["NVDA"]


    def test_leveraged_etf_daytrade_5pct_cap_opposing_inverse_and_eod_flatten(self) -> None:
        assert is_leveraged_etf("TQQQ") and is_bull_leveraged_etf("TQQQ")
        assert is_leveraged_etf("UPRO") and is_bull_leveraged_etf("UPRO")
        assert is_leveraged_etf("SOXL") and is_bull_leveraged_etf("SOXL")

        spy = _bars(500.0, n=35, step=0.6)
        qqq = _bars(450.0, n=35, step=0.7)
        smh = _bars(240.0, n=35, step=0.5)
        tqqq = _bars(70.0, n=35, step=0.3)
        upro = _bars(80.0, n=35, step=0.3)
        soxl = _bars(40.0, n=35, step=0.3)
        as_of = spy[-1].date
        md = {"SPY": spy, "QQQ": qqq, "SMH": smh, "TQQQ": tqqq, "UPRO": upro, "SOXL": soxl}

        pf = PortfolioState(
            as_of=as_of,
            cash_usd=10000.0,
            buying_power_usd=10000.0,
            holdings_value_usd=0.0,
            total_equity_usd=10000.0,
            account_risk=AccountRiskState(),
        )
        ctx = MarketContext(
            fetched_at=f"{as_of}T15:00:00Z",
            execution_mode="live",
            vix=17.5,
            market_session={"session": "regular", "is_open": True, "minutes_to_regular_close": 180},
            live_quote_details={
                "SPY": LiveQuote("SPY", 525.0, prev_close=520.0, open_price=521.0, vwap=522.5, bid=524.95, ask=525.05, as_of=f"{as_of}T15:00:00Z"),
                "QQQ": LiveQuote("QQQ", 478.0, prev_close=472.0, open_price=473.5, vwap=475.0, bid=477.95, ask=478.05, as_of=f"{as_of}T15:00:00Z"),
                "SMH": LiveQuote("SMH", 262.0, prev_close=255.0, open_price=256.5, vwap=258.5, bid=261.95, ask=262.05, as_of=f"{as_of}T15:00:00Z"),
                "TQQQ": LiveQuote("TQQQ", 83.0, prev_close=80.0, open_price=80.8, vwap=81.6, bid=82.97, ask=83.03, volume=9_000_000.0, as_of=f"{as_of}T15:00:00Z"),
                "UPRO": LiveQuote("UPRO", 92.5, prev_close=90.0, open_price=90.6, vwap=91.3, bid=92.47, ask=92.53, volume=4_000_000.0, as_of=f"{as_of}T15:00:00Z"),
                "SOXL": LiveQuote("SOXL", 53.5, prev_close=50.0, open_price=51.0, vwap=52.0, bid=53.47, ask=53.53, volume=15_000_000.0, as_of=f"{as_of}T15:00:00Z"),
            },
        )
        # Even if caller passes 20%, strategy hard-clamps deployable sleeve to <= 5% ($500 on $10,000)
        strat = LeveragedEtfDaytradeStrategy(params={"enabled": True, "capital_allocation_pct": 0.20})
        buys = [it for it in strat.generate_signals(as_of, md, pf, context=ctx) if it.side == "buy"]
        assert len(buys) == 1
        assert buys[0].symbol == "SOXL"
        assert buys[0].qty * float(buys[0].limit_price or 0.0) <= 500.0 + 1e-6

        # Unified 15% cap: if leveraged_trend_sleeve already holds $1,300 (13%), remaining room is $200 (2%)
        pos_qld = Position("QLD", "AX", 13, 13, 100.0, 100.0, 1300.0, 0.0, owner_strategy_id="leveraged_trend_sleeve")
        pf_partial = PortfolioState(
            as_of=as_of, cash_usd=8700.0, buying_power_usd=8700.0, holdings_value_usd=1300.0, total_equity_usd=10000.0,
            positions={"QLD": pos_qld}, account_risk=AccountRiskState(),
        )
        buys_capped = [it for it in strat.generate_signals(as_of, md, pf_partial, context=ctx) if it.side == "buy"]
        assert len(buys_capped) == 1
        assert buys_capped[0].qty * float(buys_capped[0].limit_price or 0.0) <= 200.0 + 1e-6

        # Opposing inverse held -> blocks entry
        pos_sqqq = Position("SQQQ", "OQ", 10, 10, 30.0, 30.0, 300.0, 0.0, owner_strategy_id="bear_market_tactical")
        pf_inv = PortfolioState(
            as_of=as_of, cash_usd=9700.0, buying_power_usd=9700.0, holdings_value_usd=300.0, total_equity_usd=10000.0,
            positions={"SQQQ": pos_sqqq}, account_risk=AccountRiskState(),
        )
        assert strat.generate_signals(as_of, md, pf_inv, context=ctx) == []

        # Mandatory EOD flatten 15m before regular close
        pos_soxl = Position("SOXL", "AX", 9, 9, 52.0, 53.5, 481.5, 13.5, entry_date=as_of, owner_strategy_id="leveraged_etf_daytrade")
        pf_eod = PortfolioState(
            as_of=as_of, cash_usd=9518.5, buying_power_usd=9518.5, holdings_value_usd=481.5, total_equity_usd=10000.0,
            positions={"SOXL": pos_soxl}, account_risk=AccountRiskState(),
        )
        ctx.market_session = {"session": "regular", "is_open": True, "minutes_to_regular_close": 10}
        eod_sells = strat.generate_signals(as_of, md, pf_eod, context=ctx)
        assert len(eod_sells) == 1 and eod_sells[0].side == "sell" and eod_sells[0].symbol == "SOXL"


class TestTwelveStrategyEvaluation:
    def test_twelve_strategy_evaluation_returns_extended_metrics_and_correlations(self) -> None:
        res = run_twelve_strategy_evaluation(n_days=20, warmup_days=35, seed=19)
        assert res["evaluation_kind"] == "synthetic_stress_test"
        assert res["strategy_count"] == 19
        assert len(res["individual_strategies"]) == 19
        assert len(res["strategy_correlation_matrix"]) == 19
        for metric_key in ("return_pct", "cagr_pct", "mdd_pct", "sharpe", "sortino", "calmar", "profit_factor", "win_rate_pct"):
            assert metric_key in res["all_12_combined"]
        assert "delta_return_pct" in res["incremental_12_vs_5"]
