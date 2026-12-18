"""v3 Live intraday market regime, structural trend, GICS 11-sector & sub-industry momentum engine.

Key v3 upgrades over v2:
  1. Separates Long-Term Structural Trend (SPY/QQQ vs SMA50/SMA200) from Intraday Flow (SPY/QQQ/IWM/breadth/VIX).
  2. Asymmetric hysteresis & persistence: risk downgrades (toward RISK_OFF / CRISIS_HALT) fire
     immediately, while upgrades require consecutive confirming readings (`upgrade_persistence`).
  3. Uses GICS 11 sectors (`XLK..XLU`) separated from sub-industry ETFs (`SMH`, `IGV`, `XBI`, `KRE`).
  4. Validates live quote freshness (`LiveQuote.as_of`) and never silently treats daily closes as live tape
     when `strict_live_quotes=True`.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from trading_algorithms.data_quality import parse_iso_utc, validate_live_quote
from trading_algorithms.models import LiveQuote, MarketContext, OHLCVBar
from trading_algorithms.universe import (
    GICS_SECTOR_ETFS,
    SECTOR_ETFS,
    SUB_INDUSTRY_ETFS,
    TICKER_GICS_SECTOR_MAP,
    get_gics_sector,
    get_sub_industry,
)

BENCHMARK_ETFS: tuple[str, ...] = ("SPY", "QQQ", "IWM")
TICKER_SECTOR_MAP: dict[str, str] = TICKER_GICS_SECTOR_MAP

REGIME_SEVERITY: dict[str, int] = {
    "RISK_ON_TREND": 0,
    "NEUTRAL_ROTATION": 1,
    "RISK_OFF_DEFENSIVE": 2,
    "CRISIS_HALT": 3,
}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _completed_daily_bars(bars: list[OHLCVBar] | None, as_of: str) -> list[OHLCVBar]:
    """Return strictly completed daily bars (date < as_of) to avoid incomplete intraday bar distortion."""
    if not bars:
        return []
    cutoff = as_of[:10]
    return [b for b in bars if math.isfinite(b.close) and b.close > 0 and b.date[:10] < cutoff]


def _calc_sma_closes(bars: list[OHLCVBar], period: int) -> float | None:
    if period <= 0 or len(bars) < period:
        return None
    closes = [b.close for b in bars[-period:] if math.isfinite(b.close) and b.close > 0]
    if len(closes) < period:
        return None
    val = sum(closes) / float(period)
    return val if math.isfinite(val) else None


def resolve_prior_close(
    symbol: str,
    as_of: str,
    market_data: dict[str, list[OHLCVBar]],
    quote_detail: LiveQuote | None = None,
) -> float | None:
    """Resolve the prior trading session's close for intraday change calculations."""
    if (
        quote_detail is not None
        and quote_detail.prev_close is not None
        and math.isfinite(quote_detail.prev_close)
        and quote_detail.prev_close > 0
    ):
        return float(quote_detail.prev_close)

    bars = market_data.get(symbol.strip().upper()) or []
    cutoff = as_of[:10]
    valid = [b for b in bars if math.isfinite(b.close) and b.close > 0 and b.date[:10] <= cutoff]
    if not valid:
        return None
    if valid[-1].date[:10] == cutoff:
        if len(valid) >= 2:
            return float(valid[-2].close)
        if math.isfinite(valid[-1].open) and valid[-1].open > 0:
            return float(valid[-1].open)
        return float(valid[-1].close)
    return float(valid[-1].close)


def compute_intraday_metrics(
    symbol: str,
    as_of: str,
    market_data: dict[str, list[OHLCVBar]],
    context: MarketContext | None = None,
    *,
    strict_live_quotes: bool = False,
    max_quote_age_seconds: float = 120.0,
    require_quote_timestamp: bool = False,
) -> dict[str, Any]:
    """Compute live price, prior close, intraday % change, open-to-last %, VWAP, and data-quality flags.

    When `strict_live_quotes=True`, NEVER substitutes a daily bar close for a missing or invalid live quote.
    """
    sym = symbol.strip().upper()
    detail = context.live_quote_details.get(sym) if (context and context.live_quote_details) else None
    raw_live = _safe_float((context.live_quotes if context else {}).get(sym))

    # Synthesize LiveQuote wrapper when only float live_quotes[sym] is supplied (v2 compatibility)
    if detail is None and raw_live is not None and raw_live > 0:
        detail = LiveQuote(
            symbol=sym,
            price=float(raw_live),
            as_of=context.fetched_at if context else None,
        )

    is_live = detail is not None
    quote_valid = False
    quote_reasons: list[str] = []
    spread_bps: float | None = None

    if detail is not None:
        q_val = validate_live_quote(
            detail,
            now_utc=context.fetched_at if context else None,
            max_age_seconds=max_quote_age_seconds,
            require_timestamp=require_quote_timestamp,
        )
        quote_valid = q_val.valid
        quote_reasons = q_val.reasons
        spread_bps = q_val.spread_bps
    else:
        quote_reasons = ["MISSING_LIVE_QUOTE"]

    bars = market_data.get(sym) or []
    cutoff = as_of[:10]
    valid_bars = [b for b in bars if math.isfinite(b.close) and b.close > 0 and b.date[:10] <= cutoff]

    price: float | None = None
    if detail is not None and quote_valid and math.isfinite(detail.price) and detail.price > 0:
        price = float(detail.price)
    elif (
        not strict_live_quotes
        and detail is not None
        and math.isfinite(detail.price)
        and detail.price > 0
        and not detail.halted
    ):
        price = float(detail.price)
    elif not strict_live_quotes and valid_bars:
        price = float(valid_bars[-1].close)

    prev_close = resolve_prior_close(sym, as_of, market_data, quote_detail=detail)

    open_price: float | None = None
    if (
        detail is not None
        and detail.open_price is not None
        and math.isfinite(detail.open_price)
        and detail.open_price > 0
    ):
        open_price = float(detail.open_price)
    elif (
        not strict_live_quotes
        and valid_bars
        and valid_bars[-1].date[:10] == cutoff
        and math.isfinite(valid_bars[-1].open)
        and valid_bars[-1].open > 0
    ):
        open_price = float(valid_bars[-1].open)

    vwap_price: float | None = None
    if detail is not None and detail.vwap is not None and math.isfinite(detail.vwap) and detail.vwap > 0:
        vwap_price = float(detail.vwap)
    elif (
        not strict_live_quotes
        and valid_bars
        and valid_bars[-1].date[:10] == cutoff
        and valid_bars[-1].vwap is not None
        and math.isfinite(valid_bars[-1].vwap)
        and valid_bars[-1].vwap > 0
    ):
        vwap_price = float(valid_bars[-1].vwap)

    change_pct: float | None = None
    if price is not None:
        if detail is not None and detail.change_pct is not None and math.isfinite(detail.change_pct):
            change_pct = float(detail.change_pct)
        elif prev_close is not None and prev_close > 0:
            raw_chg = ((price / prev_close) - 1.0) * 100.0
            if math.isfinite(raw_chg):
                change_pct = raw_chg

    from_open_pct: float | None = None
    if price is not None and open_price is not None and open_price > 0:
        raw_open = ((price / open_price) - 1.0) * 100.0
        if math.isfinite(raw_open):
            from_open_pct = raw_open

    from_vwap_pct: float | None = None
    if price is not None and vwap_price is not None and vwap_price > 0:
        raw_vwap = ((price / vwap_price) - 1.0) * 100.0
        if math.isfinite(raw_vwap):
            from_vwap_pct = raw_vwap

    return {
        "price": price,
        "prev_close": prev_close,
        "open_price": open_price,
        "vwap": vwap_price,
        "change_pct": round(change_pct, 4) if change_pct is not None else None,
        "from_open_pct": round(from_open_pct, 4) if from_open_pct is not None else None,
        "from_vwap_pct": round(from_vwap_pct, 4) if from_vwap_pct is not None else None,
        "is_live": is_live,
        "quote_valid": quote_valid,
        "quote_reasons": quote_reasons,
        "spread_bps": spread_bps,
        "halted": bool(detail.halted) if detail is not None else False,
    }


def evaluate_structural_trend(
    as_of: str,
    market_data: dict[str, list[OHLCVBar]],
) -> tuple[str, dict[str, Any]]:
    """Classify long-term structural market trend (BULL / NEUTRAL / BEAR) using completed daily bars."""
    details: dict[str, Any] = {}
    bull_votes = 0
    bear_votes = 0
    checked = 0

    for bench in ("SPY", "QQQ"):
        bars = _completed_daily_bars(market_data.get(bench), as_of)
        if not bars:
            # Allow using bars <= as_of if no strictly prior bars exist (e.g., short synthetic series)
            raw = [
                b
                for b in (market_data.get(bench) or [])
                if math.isfinite(b.close) and b.close > 0 and b.date[:10] <= as_of[:10]
            ]
            bars = raw
        if len(bars) < 20:
            continue
        checked += 1
        last_close = bars[-1].close
        sma50 = _calc_sma_closes(bars, 50)
        sma200 = _calc_sma_closes(bars, 200)
        sma20 = _calc_sma_closes(bars, 20)
        ref_ma = sma50 if sma50 is not None else sma20
        details[bench] = {
            "close": round(last_close, 4),
            "sma20": round(sma20, 4) if sma20 else None,
            "sma50": round(sma50, 4) if sma50 else None,
            "sma200": round(sma200, 4) if sma200 else None,
        }
        if sma200 is not None and sma50 is not None:
            if last_close > sma50 and sma50 >= sma200:
                bull_votes += 1
            elif last_close < sma50 and last_close < sma200:
                bear_votes += 1
        elif ref_ma is not None:
            if last_close > ref_ma * 1.005:
                bull_votes += 1
            elif last_close < ref_ma * 0.995:
                bear_votes += 1

    if checked == 0:
        return "NEUTRAL", details
    if bear_votes >= 1 and bull_votes == 0:
        return "BEAR", details
    if bull_votes == checked:
        return "BULL", details
    return "NEUTRAL", details


@dataclass(slots=True)
class MarketRegimeSnapshot:
    regime: str  # "RISK_ON_TREND" | "NEUTRAL_ROTATION" | "RISK_OFF_DEFENSIVE" | "CRISIS_HALT"
    raw_regime: str
    structural_trend: str  # "BULL" | "NEUTRAL" | "BEAR"
    allow_new_entries: bool
    size_multiplier: float
    max_positions_scale: float
    spy_change_pct: float | None
    qqq_change_pct: float | None
    iwm_change_pct: float | None
    benchmark_change_pct: float | None
    vix: float | None
    sector_breadth: float | None
    sector_changes: dict[str, float] = field(default_factory=dict)
    sub_industry_changes: dict[str, float] = field(default_factory=dict)
    leading_sectors: list[str] = field(default_factory=list)
    lagging_sectors: list[str] = field(default_factory=list)
    hysteresis_applied: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _regime_profile(
    regime: str,
    structural_trend: str,
    stance: int | None = None,
) -> tuple[bool, float, float]:
    """Map (regime, structural_trend, stance) -> (allow_new_entries, size_multiplier, max_positions_scale)."""
    if regime == "CRISIS_HALT":
        return False, 0.0, 0.0

    # Base conservative/balanced profile (preserved when stance is None or < 65)
    if regime == "RISK_OFF_DEFENSIVE":
        mult = 0.35 if structural_trend == "BEAR" else 0.45
        pos_scale = 0.5
    elif regime == "RISK_ON_TREND":
        if structural_trend == "BEAR":
            mult = 0.70
            pos_scale = 0.8
        else:
            mult = 1.0
            pos_scale = 1.0
    else:
        # NEUTRAL_ROTATION
        mult = 0.60 if structural_trend == "BEAR" else 0.75
        pos_scale = 0.8

    # Stance-aware floor for Aggressive (65..89) and Ultra-Aggressive (90..100) profiles
    if stance is not None:
        s = max(0, min(100, int(stance)))
        if s >= 90:
            if regime == "RISK_OFF_DEFENSIVE":
                mult = max(mult, 0.55 if structural_trend == "BEAR" else 0.65)
                pos_scale = max(pos_scale, 0.75)
            elif regime == "RISK_ON_TREND":
                mult = max(mult, 0.95 if structural_trend == "BEAR" else 1.0)
                pos_scale = 1.0
            else:
                mult = max(mult, 0.90 if structural_trend == "BEAR" else 1.0)
                pos_scale = 1.0
        elif s >= 65:
            if regime == "RISK_OFF_DEFENSIVE":
                mult = max(mult, 0.45 if structural_trend == "BEAR" else 0.55)
                pos_scale = max(pos_scale, 0.65)
            elif regime == "RISK_ON_TREND":
                mult = max(mult, 0.85 if structural_trend == "BEAR" else 1.0)
                pos_scale = 1.0
            else:
                mult = max(mult, 0.80 if structural_trend == "BEAR" else 0.90)
                pos_scale = 1.0

    return True, mult, pos_scale


def apply_regime_hysteresis(
    raw_regime: str,
    regime_history: list[dict[str, Any]] | None,
    *,
    upgrade_persistence: int = 2,
    now_utc: str | dt.datetime | None = None,
    min_upgrade_elapsed_seconds: float = 0.0,
) -> tuple[str, bool]:
    """Downgrade immediately on risk spikes; require distinct confirming readings & elapsed time to upgrade."""
    if not regime_history or upgrade_persistence <= 1:
        return raw_regime, False

    last_effective = str(regime_history[-1].get("regime") or raw_regime)
    prev_sev = REGIME_SEVERITY.get(last_effective, 1)
    raw_sev = REGIME_SEVERITY.get(raw_regime, 1)

    # Risk downgrade (higher severity): immediate!
    if raw_sev >= prev_sev:
        return raw_regime, False

    cur_ts = parse_iso_utc(now_utc) if isinstance(now_utc, str) else now_utc
    if cur_ts is not None and cur_ts.tzinfo is None:
        cur_ts = cur_ts.replace(tzinfo=dt.timezone.utc)

    # Risk upgrade (lower severity): require consecutive confirming raw_regime readings
    # with distinct valid timestamps (when timestamps are provided) and minimum elapsed time.
    seen_timestamps: set[str] = set()
    if cur_ts is not None:
        seen_timestamps.add(cur_ts.isoformat())
    earliest_confirm_ts: dt.datetime | None = cur_ts

    confirming = 1  # current observation counts as 1
    for entry in reversed(regime_history):
        hist_raw = str(entry.get("raw_regime") or entry.get("regime") or "")
        if REGIME_SEVERITY.get(hist_raw, 3) > raw_sev:
            break
        entry_ts_raw = entry.get("as_of") or entry.get("fetched_at")
        entry_ts = parse_iso_utc(entry_ts_raw) if isinstance(entry_ts_raw, str) else None
        if entry_ts is not None:
            iso_key = entry_ts.isoformat()
            if iso_key in seen_timestamps:
                continue  # Duplicate quote timestamp does not count as a fresh confirmation
            seen_timestamps.add(iso_key)
            if earliest_confirm_ts is None or entry_ts < earliest_confirm_ts:
                earliest_confirm_ts = entry_ts
        confirming += 1

    if confirming < upgrade_persistence:
        return last_effective, True

    if min_upgrade_elapsed_seconds > 0 and cur_ts is not None and earliest_confirm_ts is not None:
        elapsed = (cur_ts - earliest_confirm_ts).total_seconds()
        if elapsed < min_upgrade_elapsed_seconds:
            return last_effective, True

    return raw_regime, False


def evaluate_market_regime(
    as_of: str,
    market_data: dict[str, list[OHLCVBar]],
    context: MarketContext | None = None,
    *,
    vix_defensive_threshold: float = 26.0,
    vix_crisis_threshold: float = 32.0,
    strict_live_quotes: bool = False,
    upgrade_persistence: int = 2,
) -> MarketRegimeSnapshot:
    """Classify v3 structural trend + live intraday market regime with asymmetric hysteresis."""
    structural_trend, _ = evaluate_structural_trend(as_of, market_data)

    spy_m = compute_intraday_metrics("SPY", as_of, market_data, context, strict_live_quotes=strict_live_quotes)
    qqq_m = compute_intraday_metrics("QQQ", as_of, market_data, context, strict_live_quotes=strict_live_quotes)
    iwm_m = compute_intraday_metrics("IWM", as_of, market_data, context, strict_live_quotes=strict_live_quotes)

    spy_chg = spy_m["change_pct"]
    qqq_chg = qqq_m["change_pct"]
    iwm_chg = iwm_m["change_pct"]

    if not strict_live_quotes and context and context.indices:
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

    # Track GICS 11 sectors & sub-industries separately
    sector_changes: dict[str, float] = {}
    for etf in GICS_SECTOR_ETFS:
        m = compute_intraday_metrics(etf, as_of, market_data, context, strict_live_quotes=strict_live_quotes)
        if m["change_pct"] is not None:
            sector_changes[etf] = round(float(m["change_pct"]), 4)

    sub_industry_changes: dict[str, float] = {}
    for etf in SUB_INDUSTRY_ETFS:
        m = compute_intraday_metrics(etf, as_of, market_data, context, strict_live_quotes=strict_live_quotes)
        if m["change_pct"] is not None:
            sub_industry_changes[etf] = round(float(m["change_pct"]), 4)

    # Combined ranking for leader/laggard visibility (GICS sectors + SMH sub-industry)
    all_sector_scores = {**sector_changes, **sub_industry_changes}
    ranked_sectors = sorted(all_sector_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    leading_sectors = [etf for etf, chg in ranked_sectors[:3] if chg > 0.0]
    lagging_sectors = [etf for etf, chg in ranked_sectors if chg <= -0.5]

    # Breadth computed strictly on GICS 11 sectors (fallback to combined if GICS subset sparse)
    breadth_pool = sector_changes if sector_changes else all_sector_scores
    sector_breadth: float | None = None
    if breadth_pool:
        green_count = sum(1 for chg in breadth_pool.values() if chg > 0.0)
        sector_breadth = round(green_count / float(len(breadth_pool)), 4)

    vix = _safe_float(context.vix) if context else None
    reasons: list[str] = [f"structural={structural_trend}"]

    # Classify raw intraday regime
    if (
        (vix is not None and vix >= vix_crisis_threshold)
        or (spy_chg is not None and spy_chg <= -2.0)
        or (qqq_chg is not None and qqq_chg <= -2.5)
    ):
        raw_regime = "CRISIS_HALT"
        if vix is not None and vix >= vix_crisis_threshold:
            reasons.append(f"vix={vix:.1f}>={vix_crisis_threshold:.1f}")
        if spy_chg is not None and spy_chg <= -2.0:
            reasons.append(f"spy={spy_chg:+.2f}%<=-2.0%")
        if qqq_chg is not None and qqq_chg <= -2.5:
            reasons.append(f"qqq={qqq_chg:+.2f}%<=-2.5%")
    elif (
        (vix is not None and vix >= vix_defensive_threshold)
        or (spy_chg is not None and spy_chg <= -0.7)
        or (qqq_chg is not None and qqq_chg <= -1.0)
        or (iwm_chg is not None and iwm_chg <= -1.5 and spy_chg is not None and spy_chg < 0.0)
        or (benchmark_chg is not None and benchmark_chg < 0.0 and sector_breadth is not None and sector_breadth < 0.30)
    ):
        raw_regime = "RISK_OFF_DEFENSIVE"
        if vix is not None and vix >= vix_defensive_threshold:
            reasons.append(f"vix={vix:.1f}>={vix_defensive_threshold:.1f}")
        if spy_chg is not None and spy_chg <= -0.7:
            reasons.append(f"spy={spy_chg:+.2f}%<=-0.7%")
        if qqq_chg is not None and qqq_chg <= -1.0:
            reasons.append(f"qqq={qqq_chg:+.2f}%<=-1.0%")
        if sector_breadth is not None and sector_breadth < 0.30:
            reasons.append(f"weak_breadth={sector_breadth:.0%}")
    else:
        is_risk_on_tape = (
            (spy_chg is not None and spy_chg >= 0.25)
            or (qqq_chg is not None and qqq_chg >= 0.40)
        )
        breadth_ok = sector_breadth is None or sector_breadth >= 0.50
        iwm_ok = iwm_chg is None or iwm_chg > -0.75
        if is_risk_on_tape and breadth_ok and iwm_ok:
            raw_regime = "RISK_ON_TREND"
            if spy_chg is not None:
                reasons.append(f"spy={spy_chg:+.2f}%")
            if qqq_chg is not None:
                reasons.append(f"qqq={qqq_chg:+.2f}%")
            if sector_breadth is not None:
                reasons.append(f"breadth={sector_breadth:.0%}")
        else:
            raw_regime = "NEUTRAL_ROTATION"
            reasons.append("mixed_or_flat_tape")

    eff_regime, hyst_applied = apply_regime_hysteresis(
        raw_regime,
        context.regime_history if context else None,
        upgrade_persistence=upgrade_persistence,
    )
    if hyst_applied:
        reasons.append(f"hysteresis_hold({raw_regime}->{eff_regime})")
    if leading_sectors:
        reasons.append(f"leaders={','.join(leading_sectors)}")

    eff_stance = getattr(context, "portfolio_stance", None) if context is not None else None
    allow_entries, size_mult, max_pos_scale = _regime_profile(eff_regime, structural_trend, stance=eff_stance)

    # P0: Fail closed when strict_live_quotes=True and benchmark live quotes are missing/invalid
    if strict_live_quotes:
        valid_benchmarks = sum(1 for m in (spy_m, qqq_m, iwm_m) if m.get("quote_valid") and m.get("price"))
        if valid_benchmarks < 2:
            allow_entries = False
            size_mult = 0.0
            max_pos_scale = 0.0
            reasons.append(f"INSUFFICIENT_LIVE_BENCHMARK_QUOTES:{valid_benchmarks}/3")

    return MarketRegimeSnapshot(
        regime=eff_regime,
        raw_regime=raw_regime,
        structural_trend=structural_trend,
        allow_new_entries=allow_entries,
        size_multiplier=size_mult,
        max_positions_scale=max_pos_scale,
        spy_change_pct=spy_chg,
        qqq_change_pct=qqq_chg,
        iwm_change_pct=iwm_chg,
        benchmark_change_pct=benchmark_chg,
        vix=vix,
        sector_breadth=sector_breadth,
        sector_changes=all_sector_scores,
        sub_industry_changes=sub_industry_changes,
        leading_sectors=leading_sectors,
        lagging_sectors=lagging_sectors,
        hysteresis_applied=hyst_applied,
        reasons=reasons,
    )


def get_ticker_sector(symbol: str) -> str | None:
    """Return GICS sector ETF (backward-compatible helper)."""
    return get_gics_sector(symbol)


__all__ = [
    "BENCHMARK_ETFS",
    "GICS_SECTOR_ETFS",
    "SUB_INDUSTRY_ETFS",
    "SECTOR_ETFS",
    "TICKER_SECTOR_MAP",
    "MarketRegimeSnapshot",
    "apply_regime_hysteresis",
    "compute_intraday_metrics",
    "evaluate_market_regime",
    "evaluate_structural_trend",
    "get_gics_sector",
    "get_sub_industry",
    "get_ticker_sector",
    "resolve_prior_close",
]
