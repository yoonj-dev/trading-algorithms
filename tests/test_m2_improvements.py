"""Milestone 2 unit, bug-fix, R3-constraint, and regression tests."""

from __future__ import annotations

import datetime as dt
import pytest

from trading_algorithms import (
    BearMarketTacticalStrategy,
    ETFDualMomentumStrategy,
    IntradayMarketReactiveStrategy,
    LeveragedTrendSleeveStrategy,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    OrderIntent,
    PortfolioCoordinator,
    PortfolioState,
    Position,
    REGIME_STRATEGY_SUITABILITY,
    RelativeStrengthRotationStrategy,
    StrategySlot,
    compute_portfolio_risk_snapshot,
    validate_multi_strategy_config,
)
from trading_algorithms.strategies.base import BaseStrategy


def _trend_bars(
    start_price: float,
    n: int = 80,
    step: float = 0.4,
    *,
    start_date: str = "2026-01-02",
    volume: float = 2_000_000.0,
) -> list[OHLCVBar]:
    out: list[OHLCVBar] = []
    d = dt.date.fromisoformat(start_date)
    for i in range(n):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        px = max(1.0, start_price + i * step)
        out.append(OHLCVBar(d.isoformat(), px - 0.15, px + 0.35, px - 0.35, px, volume))
        d += dt.timedelta(days=1)
    return out


class _Stub(BaseStrategy):
    def __init__(self, sid: str, intents: list[OrderIntent]) -> None:
        super().__init__()
        self.strategy_id = sid
        self._intents = intents

    def generate_signals(self, as_of, market_data, portfolio, context=None):
        return list(self._intents)


def test_h1_intraday_single_scaling_and_h4_leveraged_isolation() -> None:
    """Verify H1 (no double alloc_scale) and H4 (regular loop skips leveraged ETFs; sleeve not starved)."""
    bars = {
        "SPY": _trend_bars(500.0, n=35, step=0.5),
        "QQQ": _trend_bars(440.0, n=35, step=0.5),
        "IWM": _trend_bars(200.0, n=35, step=0.3),
        "XLK": _trend_bars(200.0, n=35, step=0.4),
        "XLF": _trend_bars(40.0, n=35, step=0.1),
        "XLI": _trend_bars(120.0, n=35, step=0.2),
        "XLY": _trend_bars(180.0, n=35, step=0.2),
        "XLC": _trend_bars(80.0, n=35, step=0.2),
        "SMH": _trend_bars(220.0, n=35, step=0.5),
        "NVDA": _trend_bars(100.0, n=35, step=0.6),
        "SOXL": _trend_bars(30.0, n=35, step=0.2),
    }
    as_of = bars["SPY"][-1].date
    now_iso = f"{as_of}T15:30:00+00:00"
    quotes = {
        "SPY": LiveQuote("SPY", 520.0, prev_close=517.0, open_price=518.0, change_pct=0.58, as_of=now_iso),
        "QQQ": LiveQuote("QQQ", 461.0, prev_close=457.0, open_price=458.0, change_pct=0.88, as_of=now_iso),
        "IWM": LiveQuote("IWM", 212.0, prev_close=210.0, open_price=211.0, change_pct=0.95, as_of=now_iso),
        "XLK": LiveQuote("XLK", 216.0, prev_close=214.0, open_price=214.5, change_pct=0.93, as_of=now_iso),
        "XLF": LiveQuote("XLF", 43.9, prev_close=43.5, open_price=43.6, change_pct=0.92, as_of=now_iso),
        "XLI": LiveQuote("XLI", 127.8, prev_close=126.8, open_price=127.0, change_pct=0.79, as_of=now_iso),
        "XLY": LiveQuote("XLY", 188.3, prev_close=186.8, open_price=187.0, change_pct=0.80, as_of=now_iso),
        "XLC": LiveQuote("XLC", 87.8, prev_close=87.0, open_price=87.2, change_pct=0.92, as_of=now_iso),
        "SMH": LiveQuote("SMH", 241.0, prev_close=237.5, open_price=238.0, change_pct=1.47, as_of=now_iso),
        "NVDA": LiveQuote("NVDA", 122.0, prev_close=120.4, open_price=120.8, vwap=121.3, volume=3_500_000.0, change_pct=1.33, as_of=now_iso),
        "SOXL": LiveQuote("SOXL", 38.5, prev_close=36.8, open_price=37.2, vwap=37.8, volume=4_000_000.0, change_pct=4.62, as_of=now_iso),
    }
    ctx = MarketContext(fetched_at=now_iso, vix=15.0, live_quotes={k: v.price for k, v in quotes.items()}, live_quote_details=quotes)
    pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)

    # H1: With alloc=0.50, single-scaled max single position = 0.18 * 0.50 = 9% ($900), NOT 0.18 * 0.50^2 = 4.5% ($450)
    # Also H4: max_positions=1 with NVDA filling the 1 regular slot must NOT starve the leveraged sleeve,
    # and SOXL must NEVER enter via regular loop even when included in params["universe"].
    strat = IntradayMarketReactiveStrategy(params={
        "universe": ["NVDA", "SOXL"],
        "capital_allocation_pct": 0.50,
        "max_positions": 1,
        "max_single_position_pct": 0.18,
        "risk_per_trade_pct": 2.0,
        "max_sector_exposure_pct": 0.50,
        "enable_leveraged_intraday_sleeve": True,
        "leveraged_sleeve_target_pct": 0.125,
        "max_leveraged_exposure_pct": 0.15,
        "strict_live_quotes": False,
        "allow_sector_etf_fallback": False,
        "upgrade_persistence": 1,
    })
    intents = strat.generate_signals(as_of, bars, pf, context=ctx)
    nvda_buys = [it for it in intents if it.symbol == "NVDA" and it.side == "buy"]
    soxl_buys = [it for it in intents if it.symbol == "SOXL" and it.side == "buy"]
    assert len(nvda_buys) == 1
    assert nvda_buys[0].qty * 122.0 > 550.0  # Would have been <= $450 (3 shares) under H1 double-scaling
    assert len(soxl_buys) == 1
    assert soxl_buys[0].indicators.get("sleeve") == "leveraged_intraday"
    assert soxl_buys[0].qty * 38.5 <= 1500.0 + 1e-6


def test_h3_bear_market_tactical_sector_breadth_and_r3_constraints() -> None:
    """Verify H3 sector_breadth signal fires and R3 constraints (1x only, >=4 signals, 5% alloc) hold."""
    spy_down = _trend_bars(550.0, n=60, step=-1.5)
    qqq_down = _trend_bars(480.0, n=60, step=-1.5)
    sh_up = _trend_bars(40.0, n=60, step=0.2)
    xlk_down = _trend_bars(220.0, n=60, step=-1.0)
    xlf_down = _trend_bars(50.0, n=60, step=-0.3)
    as_of = spy_down[-1].date
    now_iso = f"{as_of}T15:00:00Z"
    ctx = MarketContext(
        fetched_at=now_iso,
        vix=28.0,
        live_quote_details={
            "SPY": LiveQuote("SPY", spy_down[-1].close, prev_close=spy_down[-2].close, vwap=spy_down[-1].close + 2.0, as_of=now_iso),
            "QQQ": LiveQuote("QQQ", qqq_down[-1].close * 0.985, prev_close=qqq_down[-2].close, vwap=qqq_down[-1].close + 2.0, as_of=now_iso),
            "XLK": LiveQuote("XLK", xlk_down[-1].close * 0.99, prev_close=xlk_down[-2].close, as_of=now_iso),
            "XLF": LiveQuote("XLF", xlf_down[-1].close * 0.99, prev_close=xlf_down[-2].close, as_of=now_iso),
            "SH": LiveQuote("SH", sh_up[-1].close, prev_close=sh_up[-2].close, as_of=now_iso),
        },
    )
    pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
    strat = BearMarketTacticalStrategy(params={
        "enabled": True,
        "capital_allocation_pct": 0.05,
        "enable_leveraged_inverse": False,
        "min_bear_signals": 4,
        "max_positions": 1,
    })
    buys = [it for it in strat.generate_signals(as_of, {"SPY": spy_down, "QQQ": qqq_down, "XLK": xlk_down, "XLF": xlf_down, "SH": sh_up}, pf, context=ctx) if it.side == "buy"]
    assert len(buys) == 1
    assert buys[0].symbol == "SH"
    assert "weak_sector_breadth" in buys[0].indicators["bear_signals"]
    assert buys[0].qty * sh_up[-1].close <= 500.0 + 1e-6


def test_portfolio_coordinator_neutral_rotation_and_leveraged_exemption() -> None:
    """Verify NEUTRAL_ROTATION suitability key and leveraged-sleeve exemption without starving XLK."""
    assert "NEUTRAL_ROTATION" in REGIME_STRATEGY_SUITABILITY
    assert "CHOPPY_NEUTRAL" not in REGIME_STRATEGY_SUITABILITY

    as_of = "2026-06-15"
    # Existing XLK holding ($3000 = 30%), SOXL ($1400 = 14%, 3x = $4200 eff XLK)
    # With exempt_leveraged_from_sector_caps=True and max_sector_exposure_pct=0.35:
    # 1) SOXL buy ($1400 <= 15% lev cap) is accepted even though 3x*$1400 = 42% > 35% sector cap!
    # 2) Subsequent NVDA buy ($500) fits under 35% unleveraged XLK cap ($3000 + $500 = $3500 <= $3500)!
    pf = PortfolioState(
        as_of=as_of,
        cash_usd=7000.0,
        buying_power_usd=7000.0,
        holdings_value_usd=3000.0,
        total_equity_usd=10000.0,
        positions={"AAPL": Position("AAPL", "OQ", 15, 15, 200.0, 200.0, 3000.0, 0.0, owner_strategy_id="rs")},
    )
    buy_soxl = OrderIntent("lev_sleeve", "SOXL", "AX", "buy", 35, "01", 40.0, indicators={"stop_loss": 38.0})
    buy_nvda = OrderIntent("rs", "NVDA", "OQ", "buy", 5, "01", 100.0, indicators={"stop_loss": 95.0})
    coord = PortfolioCoordinator(
        [
            StrategySlot(_Stub("lev_sleeve", [buy_soxl]), enabled=True, priority=10, capital_allocation_pct=0.15),
            StrategySlot(_Stub("rs", [buy_nvda]), enabled=True, priority=20, capital_allocation_pct=0.45),
        ],
        max_portfolio_open_risk_pct=10.0,
        max_sector_exposure_pct=0.35,
        max_sub_industry_exposure_pct=0.25,
        max_leveraged_exposure_pct=0.15,
        exempt_leveraged_from_sector_caps=True,
    )
    _intents, report = coord.coordinate_with_report(as_of, {}, pf)
    assert [b.symbol for b in report.accepted_buys] == ["SOXL", "NVDA"]

    # Exceeding 15% leveraged cap is still strictly rejected!
    buy_tqqq_over = OrderIntent("lev_sleeve", "TQQQ", "OQ", "buy", 50, "01", 40.0, indicators={"stop_loss": 36.0})
    coord_over = PortfolioCoordinator([StrategySlot(_Stub("lev_sleeve", [buy_tqqq_over]), enabled=True, priority=10, capital_allocation_pct=0.25)])
    _intents2, rep2 = coord_over.coordinate_with_report(as_of, {}, PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0))
    assert any(r["reason"] == "LEVERAGED_ETF_CAP" for r in rep2.rejected_intents)


def test_leveraged_trend_sleeve_entry_trim_and_r3_safety() -> None:
    """Verify LeveragedTrendSleeveStrategy trend-gating, <=15% cap, drift trim, and inverse conflict block."""
    qqq = _trend_bars(400.0, n=80, step=1.0)
    xlk = _trend_bars(200.0, n=80, step=0.3)
    tqqq = _trend_bars(50.0, n=80, step=0.4)
    bil = _trend_bars(91.5, n=80, step=0.01)
    as_of = qqq[-1].date
    md = {"SPY": qqq, "QQQ": qqq, "XLK": xlk, "TQQQ": tqqq, "BIL": bil}

    strat = LeveragedTrendSleeveStrategy(params={
        "enabled": True,
        "capital_allocation_pct": 0.15,
        "leveraged_sleeve_target_pct": 0.125,
        "max_leveraged_exposure_pct": 0.15,
        "candidates": [["TQQQ", "QQQ"], ["TECL", "XLK"]],
        "safe_asset": "BIL",
        "strict_live_quotes": False,
    })

    # 1) Uptrend -> buys TQQQ within 12.5% target <= 15% cap
    pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
    intents = strat.generate_signals(as_of, md, pf)
    buys = [it for it in intents if it.side == "buy"]
    assert len(buys) == 1 and buys[0].symbol == "TQQQ"
    assert buys[0].qty * tqqq[-1].close <= 1500.0 + 1e-6

    # 2) Appreciated TQQQ (> 14.1% of equity) triggers partial R3 trim back toward target
    tqqq_px = tqqq[-1].close
    qty_over = 25.0  # ~25 * 81.6 = $2040 (> 14.1% of $10,000)
    pf_over = PortfolioState(
        as_of=as_of,
        cash_usd=10000.0 - qty_over * tqqq_px,
        buying_power_usd=10000.0 - qty_over * tqqq_px,
        holdings_value_usd=qty_over * tqqq_px,
        total_equity_usd=10000.0,
        positions={"TQQQ": Position("TQQQ", "OQ", qty_over, qty_over, 60.0, tqqq_px, qty_over * tqqq_px, 0.0, entry_date=qqq[10].date, owner_strategy_id="leveraged_trend_sleeve")},
    )
    trim_intents = strat.generate_signals(as_of, md, pf_over)
    trims = [it for it in trim_intents if it.side == "sell" and it.symbol == "TQQQ"]
    assert len(trims) == 1 and trims[0].qty < qty_over
    assert (qty_over - trims[0].qty) * tqqq_px <= 1410.0

    # 3) Downtrend holds USD cash by default (park_in_safe_asset=False); optional parking buys BIL when enabled
    qqq_dn = _trend_bars(500.0, n=80, step=-1.0)
    xlk_dn = _trend_bars(220.0, n=80, step=-0.5)
    md_dn = {**md, "QQQ": qqq_dn, "SPY": qqq_dn, "XLK": xlk_dn}
    default_dn_buys = [it for it in strat.generate_signals(as_of, md_dn, pf) if it.side == "buy"]
    assert default_dn_buys == []  # Default OFF holds USD cash instead of BIL

    strat_park = LeveragedTrendSleeveStrategy(params={
        **strat.params,
        "park_in_safe_asset": True,
    })
    park_buys = [it for it in strat_park.generate_signals(as_of, md_dn, pf) if it.side == "buy"]
    assert len(park_buys) == 1 and park_buys[0].symbol == "BIL"

    # 4) Live config schema validation passes for recommended M2 stance=100 mix
    val = validate_multi_strategy_config(
        {
            "relative_strength_rotation": {"enabled": True, "capital_allocation_pct": 0.45},
            "etf_dual_momentum": {"enabled": True, "capital_allocation_pct": 0.35},
            "leveraged_trend_sleeve": {"enabled": True, "capital_allocation_pct": 0.15, "leveraged_sleeve_target_pct": 0.125, "max_leveraged_exposure_pct": 0.15},
            "bear_market_tactical": {"enabled": True, "capital_allocation_pct": 0.05, "enable_leveraged_inverse": False, "min_bear_signals": 4},
        },
        execution_mode="live",
    )
    assert val.valid is True


def test_rs_rotation_dynamic_slot_concentration_and_edm_single_day_crisis_guard() -> None:
    """Verify H2 dynamic slot concentration in RS Rotation and EDM single-day bull crisis suppression."""
    spy = _trend_bars(500.0, n=80, step=2.0)
    nvda = _trend_bars(400.0, n=80, step=2.0)
    as_of = spy[-1].date
    # With $1,200 allocated equity and entry_top_n=3, $400/slot cannot buy 1 share of $518 NVDA.
    # Dynamic min_slot_usd=800 concentrates into 1 slot ($1,200), allowing 2 shares!
    rs = RelativeStrengthRotationStrategy(params={
        "enabled": True,
        "universe": ["NVDA"],
        "entry_top_n": 3,
        "capital_allocation_pct": 0.12,
        "min_slot_usd": 800.0,
    })
    pf_10k = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
    rs_buys = [it for it in rs.generate_signals(as_of, {"SPY": spy, "NVDA": nvda}, pf_10k) if it.side == "buy"]
    assert len(rs_buys) == 1 and rs_buys[0].symbol == "NVDA" and rs_buys[0].qty >= 2

    # EDM: Single-day -2.2% dip in a structural BULL market with VIX=18 must NOT trigger emergency liquidation
    edm = ETFDualMomentumStrategy(params={
        "enabled": True,
        "universe": ["QQQ", "SPY"],
        "safe_asset": "SGOV",
        "eval_frequency": "weekly",
        "emergency_on_crisis_only_in_bear": True,
        "use_etf_api_dynamic_universe": False,
        "use_etf_api_consensus": False,
        "enforce_feed_freshness": False,
    })
    qqq_bull = _trend_bars(450.0, n=80, step=0.8)
    # Mid-week day with -2.2% single-day dip while structural trend is BULL and VIX=18
    last = qqq_bull[-1]
    qqq_bull[-1] = OHLCVBar(last.date, last.close * 0.98, last.close * 0.985, last.close * 0.975, last.close * 0.978, 2_000_000.0)
    mid_as_of = last.date
    pf_held = PortfolioState(
        as_of=mid_as_of,
        cash_usd=100.0,
        buying_power_usd=100.0,
        holdings_value_usd=5000.0,
        total_equity_usd=5100.0,
        positions={"QQQ": Position("QQQ", "OQ", 10, 10, 480.0, last.close * 0.978, 5000.0, 0.0, owner_strategy_id="etf_dual_momentum")},
    )
    ctx_dip = MarketContext(
        fetched_at=f"{mid_as_of}T15:00:00Z",
        vix=18.0,
        live_quotes={"SPY": spy[-1].close * 0.978, "QQQ": last.close * 0.978},
    )
    assert edm.generate_signals(mid_as_of, {"SPY": spy, "QQQ": qqq_bull, "SGOV": _trend_bars(100.0, n=80, step=0.01)}, pf_held, context=ctx_dip) == []


def test_non_finite_bar_close_inf_and_nan_regression() -> None:
    """Bug 3 regression: inf/nan bar closes and quotes never raise ValueError in strategies."""
    spy = _trend_bars(500.0, n=120, step=0.5, start_date="2026-01-02")
    as_of = "2026-06-15"
    sgov = _trend_bars(100.0, n=120, step=0.01, start_date="2026-01-02")
    xlk = _trend_bars(200.0, n=120, step=0.3, start_date="2026-01-02")
    tqqq = _trend_bars(50.0, n=120, step=0.4, start_date="2026-01-02")
    sh = _trend_bars(40.0, n=120, step=0.1, start_date="2026-01-02")

    for bad_close in (float("inf"), float("nan")):
        qqq_bad = [
            OHLCVBar(b.date, b.open, b.high, b.low, bad_close, b.volume)
            for b in _trend_bars(440.0, n=120, step=0.5, start_date="2026-01-02")
        ]
        # Also test mixed series where only the latest bar on as_of is non-finite
        qqq_tail_bad = _trend_bars(440.0, n=120, step=0.5, start_date="2026-01-02")
        tail = qqq_tail_bad[-1]
        qqq_tail_bad[-1] = OHLCVBar(as_of, tail.open, tail.high, tail.low, bad_close, tail.volume)

        pf_empty = PortfolioState(
            as_of=as_of,
            cash_usd=10000.0,
            buying_power_usd=10000.0,
            holdings_value_usd=0.0,
            total_equity_usd=10000.0,
        )
        ctx_bad = MarketContext(
            fetched_at=f"{as_of}T15:30:00Z",
            vix=18.0,
            live_quotes={"SPY": spy[-1].close, "QQQ": bad_close, "SGOV": sgov[-1].close},
        )

        # 1) ETFDualMomentumStrategy: all-bad QQQ bars and tail-bad QQQ bars return gracefully
        edm = ETFDualMomentumStrategy(params={
            "enabled": True,
            "universe": ["QQQ", "SPY"],
            "safe_asset": "SGOV",
            "top_n": 2,
            "use_etf_api_dynamic_universe": False,
            "use_etf_api_consensus": False,
            "enforce_feed_freshness": False,
        })
        for md_qqq in (qqq_bad, qqq_tail_bad):
            md = {"SPY": spy, "QQQ": md_qqq, "SGOV": sgov}
            intents = edm.generate_signals(as_of, md, pf_empty, context=ctx_bad)
            assert isinstance(intents, list)
            assert all(it.symbol != "QQQ" or it.side != "buy" for it in intents) or md_qqq is qqq_tail_bad

        # 2) LeveragedTrendSleeveStrategy: entry & held-position trim/exit paths handle inf/nan safely
        lts = LeveragedTrendSleeveStrategy(params={
            "enabled": True,
            "capital_allocation_pct": 0.15,
            "leveraged_sleeve_target_pct": 0.125,
            "max_leveraged_exposure_pct": 0.15,
            "candidates": [["TQQQ", "QQQ"], ["TECL", "XLK"]],
            "safe_asset": "SGOV",
            "strict_live_quotes": False,
        })
        tqqq_bad = [
            OHLCVBar(b.date, b.open, b.high, b.low, bad_close, b.volume)
            for b in tqqq
        ]
        md_lts = {"SPY": spy, "QQQ": qqq_bad, "XLK": xlk, "TQQQ": tqqq_bad, "SGOV": sgov}
        lts_intents = lts.generate_signals(as_of, md_lts, pf_empty, context=ctx_bad)
        assert isinstance(lts_intents, list)

        pf_held_tqqq = PortfolioState(
            as_of=as_of,
            cash_usd=8000.0,
            buying_power_usd=8000.0,
            holdings_value_usd=2000.0,
            total_equity_usd=10000.0,
            positions={
                "TQQQ": Position(
                    "TQQQ", "OQ", 25.0, 25.0, 60.0, 80.0, 2000.0, 500.0,
                    entry_date=tqqq[10].date, owner_strategy_id="leveraged_trend_sleeve",
                ),
            },
        )
        lts_exit_intents = lts.generate_signals(as_of, md_lts, pf_held_tqqq, context=ctx_bad)
        assert isinstance(lts_exit_intents, list)

        # 3) RelativeStrengthRotationStrategy & BearMarketTacticalStrategy audit coverage
        rs = RelativeStrengthRotationStrategy(params={
            "enabled": True,
            "universe": ["QQQ", "XLK"],
            "capital_allocation_pct": 0.45,
        })
        assert isinstance(rs.generate_signals(as_of, {"SPY": spy, "QQQ": qqq_bad, "XLK": xlk}, pf_empty, context=ctx_bad), list)

        bear = BearMarketTacticalStrategy(params={
            "enabled": True,
            "capital_allocation_pct": 0.05,
            "enable_leveraged_inverse": False,
        })
        assert isinstance(bear.generate_signals(as_of, {"SPY": spy, "QQQ": qqq_bad, "SH": sh}, pf_empty, context=ctx_bad), list)
