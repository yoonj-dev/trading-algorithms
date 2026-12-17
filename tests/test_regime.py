"""Tests for live intraday market regime classification, sector momentum, and relative strength."""

from __future__ import annotations

from trading_algorithms.models import LiveQuote, MarketContext, OHLCVBar
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime


def _bars(sym_close: float, date: str = "2026-12-15") -> list[OHLCVBar]:
    return [OHLCVBar(date=date, open=sym_close, high=sym_close, low=sym_close, close=sym_close, volume=1_000_000)]


def test_risk_on_trend_dec16_chip_rally():
    market_data = {
        "SPY": _bars(100.0),
        "QQQ": _bars(100.0),
        "IWM": _bars(100.0),
        "SMH": _bars(100.0),
        "XLK": _bars(100.0),
        "XLC": _bars(100.0),
        "XLF": _bars(100.0),
        "XLE": _bars(100.0),
    }
    ctx = MarketContext(
        fetched_at="2026-12-16T15:00:00Z",
        vix=23.77,
        live_quotes={
            "SPY": 101.17,
            "QQQ": 101.48,
            "IWM": 100.82,
            "SMH": 104.20,
            "XLK": 102.10,
            "XLC": 101.80,
            "XLF": 99.60,
            "XLE": 99.20,
        },
    )
    snap = evaluate_market_regime("2026-12-16", market_data, ctx)
    assert snap.regime == "RISK_ON_TREND"
    assert snap.allow_new_entries is True
    assert snap.size_multiplier == 1.0
    assert snap.leading_sectors[:3] == ["SMH", "XLK", "XLC"]
    assert "XLE" in snap.lagging_sectors


def test_risk_off_and_crisis_halt():
    market_data = {"SPY": _bars(100.0), "QQQ": _bars(100.0), "SMH": _bars(100.0)}
    ctx_off = MarketContext(
        fetched_at="2026-12-16T15:00:00Z",
        vix=27.5,
        live_quotes={"SPY": 99.1, "QQQ": 98.8, "SMH": 97.5},
    )
    snap_off = evaluate_market_regime("2026-12-16", market_data, ctx_off)
    assert snap_off.regime == "RISK_OFF_DEFENSIVE"
    assert snap_off.allow_new_entries is True
    assert snap_off.size_multiplier == 0.45

    ctx_crisis = MarketContext(
        fetched_at="2026-12-16T15:00:00Z",
        vix=33.0,
        live_quotes={"SPY": 97.5, "QQQ": 96.8, "SMH": 94.0},
    )
    snap_crisis = evaluate_market_regime("2026-12-16", market_data, ctx_crisis)
    assert snap_crisis.regime == "CRISIS_HALT"
    assert snap_crisis.allow_new_entries is False
    assert snap_crisis.size_multiplier == 0.0


def test_compute_intraday_metrics_uses_live_quote_detail():
    ctx = MarketContext(
        fetched_at="2026-12-16T15:00:00Z",
        live_quote_details={
            "NVDA": LiveQuote(symbol="NVDA", price=134.42, prev_close=130.0, open_price=131.0),
        },
    )
    m = compute_intraday_metrics("NVDA", "2026-12-16", {}, ctx)
    assert m["price"] == 134.42
    assert round(m["change_pct"], 2) == 3.40
    assert round(m["from_open_pct"], 2) == 2.61
