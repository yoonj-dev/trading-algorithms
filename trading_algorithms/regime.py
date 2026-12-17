"""Live intraday market regime, sector momentum, and relative strength engine.

Evaluates real-time index/sector ETF tape against prior-day closes so strategies
adapt to actual intraday market conditions rather than relying on stale daily batches.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from trading_algorithms.models import LiveQuote, MarketContext, OHLCVBar

BENCHMARK_ETFS: tuple[str, ...] = ("SPY", "QQQ", "IWM")

SECTOR_ETFS: dict[str, str] = {
    "SMH": "Semiconductors",
    "XLK": "Technology",
    "XLC": "Communication Services",
    "XLY": "Consumer Discretionary",
    "XLF": "Financials",
    "XLI": "Industrials",
    "XLE": "Energy",
    "XLV": "Healthcare",
}

TICKER_SECTOR_MAP: dict[str, str] = {
    # Semiconductors / AI Hardware (SMH)
    "NVDA": "SMH",
    "AMD": "SMH",
    "AVGO": "SMH",
    "MU": "SMH",
    "TSM": "SMH",
    "MRVL": "SMH",
    "KLAC": "SMH",
    "LRCX": "SMH",
    "AMAT": "SMH",
    "QCOM": "SMH",
    "ARM": "SMH",
    "SMH": "SMH",
    # Technology / Software / Cloud (XLK)
    "AAPL": "XLK",
    "MSFT": "XLK",
    "ORCL": "XLK",
    "PLTR": "XLK",
    "CRWD": "XLK",
    "PANW": "XLK",
    "CRM": "XLK",
    "NOW": "XLK",
    "ADBE": "XLK",
    "APP": "XLK",
    "XLK": "XLK",
    # Communication Services (XLC)
    "META": "XLC",
    "GOOGL": "XLC",
    "GOOG": "XLC",
    "NFLX": "XLC",
    "SPOT": "XLC",
    "CMCSA": "XLC",
    "DIS": "XLC",
    "TMUS": "XLC",
    "XLC": "XLC",
    # Consumer Discretionary (XLY)
    "AMZN": "XLY",
    "TSLA": "XLY",
    "HD": "XLY",
    "COST": "XLY",
    "BKNG": "XLY",
    "PDD": "XLY",
    "MELI": "XLY",
    "XLY": "XLY",
    # Financials (XLF)
    "JPM": "XLF",
    "GS": "XLF",
    "MS": "XLF",
    "V": "XLF",
    "MA": "XLF",
    "ICE": "XLF",
    "BR": "XLF",
    "BLK": "XLF",
    "SCHW": "XLF",
    "XLF": "XLF",
    # Industrials (XLI)
    "GE": "XLI",
    "CAT": "XLI",
    "RTX": "XLI",
    "UBER": "XLI",
    "ETN": "XLI",
    "DE": "XLI",
    "XLI": "XLI",
    # Energy (XLE)
    "XOM": "XLE",
    "CVX": "XLE",
    "SLB": "XLE",
    "CEG": "XLE",
    "VST": "XLE",
    "XLE": "XLE",
    # Healthcare (XLV)
    "LLY": "XLV",
    "UNH": "XLV",
    "ISRG": "XLV",
    "ABBV": "XLV",
    "TMO": "XLV",
    "XLV": "XLV",
}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def resolve_prior_close(
    symbol: str,
    as_of: str,
    market_data: dict[str, list[OHLCVBar]],
    quote_detail: LiveQuote | None = None,
) -> float | None:
    """Resolve the prior trading session's close for intraday change calculations."""
    if quote_detail is not None and quote_detail.prev_close is not None and quote_detail.prev_close > 0:
        return float(quote_detail.prev_close)

    bars = market_data.get(symbol.strip().upper()) or []
    cutoff = as_of[:10]
    valid = [b for b in bars if b.close > 0 and b.date[:10] <= cutoff]
    if not valid:
        return None
    # If the latest bar is already dated today (as_of), use the previous bar as prior close
    if valid[-1].date[:10] == cutoff:
        if len(valid) >= 2:
            return float(valid[-2].close)
        if valid[-1].open > 0:
            return float(valid[-1].open)
        return float(valid[-1].close)
    return float(valid[-1].close)


def compute_intraday_metrics(
    symbol: str,
    as_of: str,
    market_data: dict[str, list[OHLCVBar]],
    context: MarketContext | None = None,
) -> dict[str, float | None]:
    """Compute live price, prior close, intraday % change, and open-to-last % change."""
    sym = symbol.strip().upper()
    detail = (context.live_quote_details.get(sym) if context and context.live_quote_details else None)
    raw_live = _safe_float((context.live_quotes if context else {}).get(sym))

    price: float | None = None
    if detail is not None and detail.price > 0:
        price = float(detail.price)
    elif raw_live is not None and raw_live > 0:
        price = float(raw_live)

    bars = market_data.get(sym) or []
    cutoff = as_of[:10]
    valid_bars = [b for b in bars if b.close > 0 and b.date[:10] <= cutoff]

    if price is None and valid_bars:
        price = float(valid_bars[-1].close)

    prev_close = resolve_prior_close(sym, as_of, market_data, quote_detail=detail)

    open_price: float | None = None
    if detail is not None and detail.open_price is not None and detail.open_price > 0:
        open_price = float(detail.open_price)
    elif valid_bars and valid_bars[-1].date[:10] == cutoff and valid_bars[-1].open > 0:
        open_price = float(valid_bars[-1].open)

    change_pct: float | None = None
    if detail is not None and detail.change_pct is not None:
        change_pct = float(detail.change_pct)
    elif price is not None and prev_close is not None and prev_close > 0:
        change_pct = ((price / prev_close) - 1.0) * 100.0

    from_open_pct: float | None = None
    if price is not None and open_price is not None and open_price > 0:
        from_open_pct = ((price / open_price) - 1.0) * 100.0

    return {
        "price": price,
        "prev_close": prev_close,
        "open_price": open_price,
        "change_pct": round(change_pct, 4) if change_pct is not None else None,
        "from_open_pct": round(from_open_pct, 4) if from_open_pct is not None else None,
    }


@dataclass(slots=True)
class MarketRegimeSnapshot:
    regime: str  # "RISK_ON_TREND" | "NEUTRAL_ROTATION" | "RISK_OFF_DEFENSIVE" | "CRISIS_HALT"
    allow_new_entries: bool
    size_multiplier: float
    max_positions_scale: float
    spy_change_pct: float | None
    qqq_change_pct: float | None
    iwm_change_pct: float | None
    benchmark_change_pct: float | None
    vix: float | None
    sector_breadth: float | None  # fraction of sector ETFs green (0.0 .. 1.0)
    sector_changes: dict[str, float] = field(default_factory=dict)
    leading_sectors: list[str] = field(default_factory=list)
    lagging_sectors: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_market_regime(
    as_of: str,
    market_data: dict[str, list[OHLCVBar]],
    context: MarketContext | None = None,
    *,
    vix_defensive_threshold: float = 26.0,
    vix_crisis_threshold: float = 32.0,
) -> MarketRegimeSnapshot:
    """Classify live intraday US market regime and rank sector ETF momentum."""
    spy_m = compute_intraday_metrics("SPY", as_of, market_data, context)
    qqq_m = compute_intraday_metrics("QQQ", as_of, market_data, context)
    iwm_m = compute_intraday_metrics("IWM", as_of, market_data, context)

    spy_chg = spy_m["change_pct"]
    qqq_chg = qqq_m["change_pct"]
    iwm_chg = iwm_m["change_pct"]

    # Fallback to context.indices if live benchmark quotes aren't available
    if context and context.indices:
        if spy_chg is None:
            for key in ("SPY", "S&P 500", "^GSPC", "GSPC"):
                if key in context.indices and isinstance(context.indices[key], dict):
                    spy_chg = _safe_float(
                        context.indices[key].get("change_pct") or context.indices[key].get("changePercent")
                    )
                    if spy_chg is not None:
                        break
        if qqq_chg is None:
            for key in ("QQQ", "NASDAQ", "Nasdaq", "^IXIC", "IXIC"):
                if key in context.indices and isinstance(context.indices[key], dict):
                    qqq_chg = _safe_float(
                        context.indices[key].get("change_pct") or context.indices[key].get("changePercent")
                    )
                    if qqq_chg is not None:
                        break

    bench_vals = [x for x in (spy_chg, qqq_chg) if x is not None]
    benchmark_chg = round(sum(bench_vals) / len(bench_vals), 4) if bench_vals else None

    sector_changes: dict[str, float] = {}
    for etf in SECTOR_ETFS:
        m = compute_intraday_metrics(etf, as_of, market_data, context)
        if m["change_pct"] is not None:
            sector_changes[etf] = round(float(m["change_pct"]), 4)

    ranked_sectors = sorted(sector_changes.items(), key=lambda kv: (-kv[1], kv[0]))
    leading_sectors = [etf for etf, chg in ranked_sectors[:3] if chg > 0.0]
    lagging_sectors = [etf for etf, chg in ranked_sectors if chg <= -0.5]

    sector_breadth: float | None = None
    if sector_changes:
        green_count = sum(1 for chg in sector_changes.values() if chg > 0.0)
        sector_breadth = round(green_count / float(len(sector_changes)), 4)

    vix = _safe_float(context.vix) if context else None
    reasons: list[str] = []

    # 1. CRISIS_HALT
    if (
        (vix is not None and vix >= vix_crisis_threshold)
        or (spy_chg is not None and spy_chg <= -2.0)
        or (qqq_chg is not None and qqq_chg <= -2.5)
    ):
        if vix is not None and vix >= vix_crisis_threshold:
            reasons.append(f"vix={vix:.1f}>={vix_crisis_threshold:.1f}")
        if spy_chg is not None and spy_chg <= -2.0:
            reasons.append(f"spy={spy_chg:+.2f}%<=-2.0%")
        if qqq_chg is not None and qqq_chg <= -2.5:
            reasons.append(f"qqq={qqq_chg:+.2f}%<=-2.5%")
        return MarketRegimeSnapshot(
            regime="CRISIS_HALT",
            allow_new_entries=False,
            size_multiplier=0.0,
            max_positions_scale=0.0,
            spy_change_pct=spy_chg,
            qqq_change_pct=qqq_chg,
            iwm_change_pct=iwm_chg,
            benchmark_change_pct=benchmark_chg,
            vix=vix,
            sector_breadth=sector_breadth,
            sector_changes=sector_changes,
            leading_sectors=leading_sectors,
            lagging_sectors=lagging_sectors,
            reasons=reasons,
        )

    # 2. RISK_OFF_DEFENSIVE
    if (
        (vix is not None and vix >= vix_defensive_threshold)
        or (spy_chg is not None and spy_chg <= -0.7)
        or (qqq_chg is not None and qqq_chg <= -1.0)
        or (benchmark_chg is not None and benchmark_chg < 0.0 and sector_breadth is not None and sector_breadth < 0.25)
    ):
        if vix is not None and vix >= vix_defensive_threshold:
            reasons.append(f"vix={vix:.1f}>={vix_defensive_threshold:.1f}")
        if spy_chg is not None and spy_chg <= -0.7:
            reasons.append(f"spy={spy_chg:+.2f}%<=-0.7%")
        if qqq_chg is not None and qqq_chg <= -1.0:
            reasons.append(f"qqq={qqq_chg:+.2f}%<=-1.0%")
        if sector_breadth is not None and sector_breadth < 0.25:
            reasons.append(f"weak_breadth={sector_breadth:.0%}")
        return MarketRegimeSnapshot(
            regime="RISK_OFF_DEFENSIVE",
            allow_new_entries=True,
            size_multiplier=0.45,
            max_positions_scale=0.5,
            spy_change_pct=spy_chg,
            qqq_change_pct=qqq_chg,
            iwm_change_pct=iwm_chg,
            benchmark_change_pct=benchmark_chg,
            vix=vix,
            sector_breadth=sector_breadth,
            sector_changes=sector_changes,
            leading_sectors=leading_sectors,
            lagging_sectors=lagging_sectors,
            reasons=reasons,
        )

    # 3. RISK_ON_TREND
    is_risk_on_tape = (
        (spy_chg is not None and spy_chg >= 0.25)
        or (qqq_chg is not None and qqq_chg >= 0.40)
    )
    breadth_ok = sector_breadth is None or sector_breadth >= 0.50
    if is_risk_on_tape and breadth_ok:
        if spy_chg is not None:
            reasons.append(f"spy={spy_chg:+.2f}%")
        if qqq_chg is not None:
            reasons.append(f"qqq={qqq_chg:+.2f}%")
        if sector_breadth is not None:
            reasons.append(f"breadth={sector_breadth:.0%}")
        if leading_sectors:
            reasons.append(f"leaders={','.join(leading_sectors)}")
        return MarketRegimeSnapshot(
            regime="RISK_ON_TREND",
            allow_new_entries=True,
            size_multiplier=1.0,
            max_positions_scale=1.0,
            spy_change_pct=spy_chg,
            qqq_change_pct=qqq_chg,
            iwm_change_pct=iwm_chg,
            benchmark_change_pct=benchmark_chg,
            vix=vix,
            sector_breadth=sector_breadth,
            sector_changes=sector_changes,
            leading_sectors=leading_sectors,
            lagging_sectors=lagging_sectors,
            reasons=reasons,
        )

    # 4. NEUTRAL_ROTATION
    reasons.append("mixed_or_flat_tape")
    if leading_sectors:
        reasons.append(f"leaders={','.join(leading_sectors)}")
    return MarketRegimeSnapshot(
        regime="NEUTRAL_ROTATION",
        allow_new_entries=True,
        size_multiplier=0.75,
        max_positions_scale=0.8,
        spy_change_pct=spy_chg,
        qqq_change_pct=qqq_chg,
        iwm_change_pct=iwm_chg,
        benchmark_change_pct=benchmark_chg,
        vix=vix,
        sector_breadth=sector_breadth,
        sector_changes=sector_changes,
        leading_sectors=leading_sectors,
        lagging_sectors=lagging_sectors,
        reasons=reasons,
    )


def get_ticker_sector(symbol: str) -> str | None:
    """Return the mapped sector ETF for a US ticker symbol, if known."""
    return TICKER_SECTOR_MAP.get(symbol.strip().upper())
