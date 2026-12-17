"""Tests for IntradayMarketReactiveStrategy including a Dec 16, 2026 market replay."""

from __future__ import annotations

import datetime as dt

from trading_algorithms.models import LiveQuote, MarketContext, OHLCVBar, PortfolioState, Position
from trading_algorithms.strategies.intraday_market_reactive import IntradayMarketReactiveStrategy


def _trend_bars(base_price: float, days: int = 25, end_date: str = "2026-12-15") -> list[OHLCVBar]:
    d_end = dt.date.fromisoformat(end_date)
    bars: list[OHLCVBar] = []
    for i in range(days):
        d = d_end - dt.timedelta(days=days - 1 - i)
        px = base_price * (0.95 + 0.05 * (i / max(1, days - 1)))
        bars.append(OHLCVBar(date=d.isoformat(), open=px * 0.995, high=px * 1.01, low=px * 0.99, close=px, volume=2_000_000))
    return bars


def test_dec16_replay_buys_chip_leaders_and_rejects_falling_defensives():
    """On a +1.48% Nasdaq / +1.17% S&P chip rally, buy AMD/NVDA/AVGO/META and NEVER buy falling CMCSA/ICE."""
    market_data = {
        "SPY": _trend_bars(600.0),
        "QQQ": _trend_bars(500.0),
        "SMH": _trend_bars(240.0),
        "XLK": _trend_bars(230.0),
        "XLC": _trend_bars(100.0),
        "XLF": _trend_bars(50.0),
        "AMD": _trend_bars(120.0),
        "NVDA": _trend_bars(130.0),
        "AVGO": _trend_bars(180.0),
        "META": _trend_bars(600.0),
        "ORCL": _trend_bars(170.0),
        "CMCSA": _trend_bars(26.12),
        "ICE": _trend_bars(178.81),
        "PDD": _trend_bars(87.29),
    }
    ctx = MarketContext(
        fetched_at="2026-12-16T15:00:00Z",
        vix=23.77,
        top_picks={
            "short_term": [
                {"ticker": "CMCSA", "score": 96.3, "passed_gate": True, "chasing_risk": "LOW"},
                {"ticker": "ICE", "score": 89.4, "passed_gate": True, "chasing_risk": "LOW"},
                {"ticker": "PDD", "score": 92.8, "passed_gate": True, "chasing_risk": "LOW"},
            ]
        },
        live_quote_details={
            "SPY": LiveQuote("SPY", price=607.02, prev_close=600.0, open_price=603.0, as_of="2026-12-16T15:00:00Z"),
            "QQQ": LiveQuote("QQQ", price=507.40, prev_close=500.0, open_price=503.0, as_of="2026-12-16T15:00:00Z"),
            "SMH": LiveQuote("SMH", price=250.08, prev_close=240.0, open_price=244.0, as_of="2026-12-16T15:00:00Z"),
            "XLK": LiveQuote("XLK", price=235.06, prev_close=230.0, open_price=232.0, as_of="2026-12-16T15:00:00Z"),
            "XLC": LiveQuote("XLC", price=102.00, prev_close=100.0, open_price=100.8, as_of="2026-12-16T15:00:00Z"),
            "XLF": LiveQuote("XLF", price=49.70, prev_close=50.0, open_price=50.0, as_of="2026-12-16T15:00:00Z"),
            "AMD": LiveQuote("AMD", price=131.16, prev_close=120.0, open_price=124.0, as_of="2026-12-16T15:00:00Z"),   # +9.3%
            "ORCL": LiveQuote("ORCL", price=176.46, prev_close=170.0, open_price=172.0, as_of="2026-12-16T15:00:00Z"), # +3.8%
            "NVDA": LiveQuote("NVDA", price=134.42, prev_close=130.0, open_price=131.5, as_of="2026-12-16T15:00:00Z"), # +3.4%
            "AVGO": LiveQuote("AVGO", price=185.58, prev_close=180.0, open_price=182.0, as_of="2026-12-16T15:00:00Z"), # +3.1%
            "META": LiveQuote("META", price=618.60, prev_close=600.0, open_price=606.0, as_of="2026-12-16T15:00:00Z"), # +3.1%
            "CMCSA": LiveQuote("CMCSA", price=25.40, prev_close=26.12, open_price=26.0, as_of="2026-12-16T15:00:00Z"), # -2.76%
            "ICE": LiveQuote("ICE", price=173.51, prev_close=178.81, open_price=178.0, as_of="2026-12-16T15:00:00Z"),  # -2.96%
            "PDD": LiveQuote("PDD", price=86.53, prev_close=87.29, open_price=87.0, as_of="2026-12-16T15:00:00Z"),     # -0.87%
        },
    )
    portfolio = PortfolioState(
        as_of="2026-12-16",
        cash_usd=10_000.0,
        buying_power_usd=10_000.0,
        holdings_value_usd=0.0,
        total_equity_usd=10_000.0,
        positions={},
    )
    # v2 baseline selects all 5 chip/tech leaders without sector caps or ATR anti-chasing
    from trading_algorithms.strategies.intraday_market_reactive import IntradayMarketReactiveV2Baseline

    v2_intents = IntradayMarketReactiveV2Baseline().generate_signals("2026-12-16", market_data, portfolio, context=ctx)
    v2_bought = [it.symbol for it in v2_intents if it.side == "buy"]
    assert len(v2_bought) == 5
    assert set(v2_bought) == {"AMD", "NVDA", "AVGO", "ORCL", "META"}

    # v3 buys non-extended leaders while enforcing ATR anti-chasing (skips +9.3% AMD) and 35% GICS sector cap
    strat = IntradayMarketReactiveStrategy()
    intents = strat.generate_signals("2026-12-16", market_data, portfolio, context=ctx)

    bought = [it.symbol for it in intents if it.side == "buy"]
    assert len(bought) >= 3
    assert {"ORCL", "NVDA", "META"}.issubset(set(bought))
    assert "AMD" not in bought  # Anti-chasing ATR extension guard blocks +9.3% vertical spike
    assert "CMCSA" not in bought
    assert "ICE" not in bought
    assert "PDD" not in bought


def test_intraday_laggard_cut_exits_weak_holdings_on_rally_day():
    """On a +1.17% SPY / +1.48% QQQ day, cut held CMCSA (-2.76%) and ICE (-2.96%) immediately."""
    market_data = {
        "SPY": _trend_bars(600.0),
        "QQQ": _trend_bars(500.0),
        "SMH": _trend_bars(240.0),
        "CMCSA": _trend_bars(26.12),
        "ICE": _trend_bars(178.81),
        "BR": _trend_bars(190.25),
    }
    ctx = MarketContext(
        fetched_at="2026-12-16T15:30:00Z",
        vix=23.77,
        live_quote_details={
            "SPY": LiveQuote("SPY", price=607.02, prev_close=600.0),
            "QQQ": LiveQuote("QQQ", price=507.40, prev_close=500.0),
            "SMH": LiveQuote("SMH", price=250.08, prev_close=240.0),
            "CMCSA": LiveQuote("CMCSA", price=25.40, prev_close=26.12),
            "ICE": LiveQuote("ICE", price=173.51, prev_close=178.81),
            "BR": LiveQuote("BR", price=191.19, prev_close=190.25),
        },
    )
    portfolio = PortfolioState(
        as_of="2026-12-16",
        cash_usd=2_000.0,
        buying_power_usd=2_000.0,
        holdings_value_usd=600.0,
        total_equity_usd=2_600.0,
        positions={
            "CMCSA": Position("CMCSA", "OQ", 8.0, 8.0, 26.12, 25.40, 203.2, -5.76, entry_date="2026-12-16"),
            "ICE": Position("ICE", "NY", 1.0, 1.0, 178.81, 173.51, 173.51, -5.30, entry_date="2026-12-16"),
            "BR": Position("BR", "NY", 1.0, 1.0, 190.25, 191.19, 191.19, 0.94, entry_date="2026-12-16"),
        },
    )
    strat = IntradayMarketReactiveStrategy(params={"allow_sector_etf_fallback": False, "universe": []})
    intents = strat.generate_signals("2026-12-16", market_data, portfolio, context=ctx)
    sells = {it.symbol: it.rationale_summary for it in intents if it.side == "sell"}
    assert "CMCSA" in sells and "intraday_laggard_cut" in sells["CMCSA"]
    assert "ICE" in sells and ("stop_loss" in sells["ICE"] or "intraday_laggard_cut" in sells["ICE"])
    assert "BR" not in sells


def test_crisis_halt_blocks_all_new_buys_and_cuts_losers():
    market_data = {
        "SPY": _trend_bars(600.0),
        "QQQ": _trend_bars(500.0),
        "NVDA": _trend_bars(130.0),
        "AAPL": _trend_bars(220.0),
    }
    ctx = MarketContext(
        fetched_at="2026-12-16T15:30:00Z",
        vix=34.0,
        live_quote_details={
            "SPY": LiveQuote("SPY", price=585.0, prev_close=600.0),
            "QQQ": LiveQuote("QQQ", price=485.0, prev_close=500.0),
            "NVDA": LiveQuote("NVDA", price=135.0, prev_close=130.0, open_price=131.0),
            "AAPL": LiveQuote("AAPL", price=215.0, prev_close=220.0),
        },
    )
    portfolio = PortfolioState(
        as_of="2026-12-16",
        cash_usd=5_000.0,
        buying_power_usd=5_000.0,
        holdings_value_usd=215.0,
        total_equity_usd=5_215.0,
        positions={
            "AAPL": Position("AAPL", "OQ", 1.0, 1.0, 220.0, 215.0, 215.0, -5.0),
        },
    )
    strat = IntradayMarketReactiveStrategy()
    intents = strat.generate_signals("2026-12-16", market_data, portfolio, context=ctx)
    assert [it.symbol for it in intents if it.side == "buy"] == []
    assert [it.symbol for it in intents if it.side == "sell"] == ["AAPL"]
