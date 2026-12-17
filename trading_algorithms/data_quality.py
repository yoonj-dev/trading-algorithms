"""P0 Data-quality, freshness, future-timestamp, anomaly, and feed-health guards."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

from trading_algorithms.models import FeedStatus, LiveQuote, MarketContext


def parse_iso_utc(raw: str | None) -> dt.datetime | None:
    """Parse an ISO-8601 timestamp into timezone-aware UTC datetime."""
    if not raw or not isinstance(raw, str):
        return None
    txt = raw.strip()
    if not txt:
        return None
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(txt)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


@dataclass(slots=True)
class QuoteValidationResult:
    valid: bool
    reasons: list[str]
    age_seconds: float | None = None
    spread_bps: float | None = None

    @property
    def reason(self) -> str:
        return ",".join(self.reasons)


def validate_live_quote(
    quote: LiveQuote | None,
    *,
    now_utc: dt.datetime | str | None = None,
    max_age_seconds: float = 120.0,
    max_future_skew_seconds: float = 15.0,
    max_abs_change_pct: float = 50.0,
    max_spread_bps: float = 100.0,
    require_timestamp: bool = True,
) -> QuoteValidationResult:
    """Validate a LiveQuote for staleness, future skew, halt status, and price/spread anomalies."""
    reasons: list[str] = []
    if quote is None:
        return QuoteValidationResult(valid=False, reasons=["MISSING_LIVE_QUOTE"])

    if quote.halted:
        reasons.append("SYMBOL_TRADING_HALTED")

    if not math.isfinite(quote.price) or quote.price <= 0:
        reasons.append("INVALID_PRICE")

    if quote.prev_close is not None:
        if not math.isfinite(quote.prev_close) or quote.prev_close <= 0:
            reasons.append("INVALID_PREV_CLOSE")
        elif math.isfinite(quote.price) and quote.price > 0:
            jump_pct = abs(((quote.price / quote.prev_close) - 1.0) * 100.0)
            if jump_pct > max_abs_change_pct:
                reasons.append(f"ANOMALOUS_PRICE_JUMP:{jump_pct:.1f}%>{max_abs_change_pct:.1f}%")

    if quote.high_price is not None and quote.low_price is not None:
        if quote.high_price > 0 and quote.low_price > 0 and quote.low_price > quote.high_price * 1.001:
            reasons.append("INVERTED_HIGH_LOW")

    spread_bps: float | None = None
    if quote.bid is not None and quote.ask is not None and quote.bid > 0 and quote.ask > 0:
        if quote.bid > quote.ask * 1.001:
            reasons.append("CROSSED_BID_ASK")
        else:
            mid = (quote.bid + quote.ask) / 2.0
            if mid > 0:
                spread_bps = ((quote.ask - quote.bid) / mid) * 10000.0
                if spread_bps > max_spread_bps:
                    reasons.append(f"WIDE_SPREAD:{spread_bps:.1f}bps>{max_spread_bps:.1f}bps")

    age_seconds: float | None = None
    ref_now = parse_iso_utc(now_utc) if isinstance(now_utc, str) else now_utc
    if ref_now is not None and ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=dt.timezone.utc)

    q_ts = parse_iso_utc(quote.as_of)
    if require_timestamp and q_ts is None:
        reasons.append("MISSING_QUOTE_TIMESTAMP")
    elif q_ts is not None and ref_now is not None:
        delta = (ref_now - q_ts).total_seconds()
        age_seconds = round(delta, 2)
        if delta < -abs(max_future_skew_seconds):
            reasons.append(f"FUTURE_QUOTE_TIMESTAMP:{delta:.1f}s")
        elif delta > max_age_seconds:
            reasons.append(f"STALE_LIVE_QUOTE:{delta:.1f}s>{max_age_seconds:.1f}s")

    return QuoteValidationResult(
        valid=len(reasons) == 0,
        reasons=reasons,
        age_seconds=age_seconds,
        spread_bps=round(spread_bps, 2) if spread_bps is not None else None,
    )


def is_feed_fresh(
    context: MarketContext | None,
    feed_name: str,
    *,
    max_age_hours: float = 36.0,
    allow_missing_status: bool = True,
    now_utc: dt.datetime | str | None = None,
) -> tuple[bool, str]:
    """Check FeedStatus health, age_hours, and as_of timestamp before trusting external feeds."""
    if context is None or not context.statuses:
        return (True, "no_status_metadata") if allow_missing_status else (False, "MISSING_FEED_STATUS")

    st: FeedStatus | None = context.statuses.get(feed_name)
    if st is None:
        return (True, "feed_status_not_tracked") if allow_missing_status else (False, f"MISSING_FEED:{feed_name}")

    status_l = str(st.status or "").strip().lower()
    if status_l in ("offline", "missing", "error", "failed"):
        return False, f"FEED_{status_l.upper()}:{feed_name}"
    if status_l == "stale":
        return False, f"FEED_STALE:{feed_name}"

    age_h: float | None = float(st.age_hours) if st.age_hours is not None else None
    if age_h is None and st.as_of:
        ts = parse_iso_utc(st.as_of)
        ref = (
            (parse_iso_utc(now_utc) if isinstance(now_utc, str) else now_utc)
            or (parse_iso_utc(context.fetched_at) if context.fetched_at else None)
            or dt.datetime.now(dt.timezone.utc)
        )
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=dt.timezone.utc)
        if ts is not None:
            age_h = (ref - ts).total_seconds() / 3600.0

    if age_h is not None and age_h > max_age_hours:
        return False, f"FEED_TOO_OLD:{feed_name}({age_h:.1f}h>{max_age_hours:.1f}h)"
    return True, "healthy"


def has_sufficient_live_coverage(
    symbols: list[str],
    context: MarketContext | None,
    *,
    now_utc: dt.datetime | str | None = None,
    min_valid_ratio: float = 0.5,
    max_age_seconds: float = 120.0,
    require_timestamp: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Verify sufficient fresh live quotes exist across benchmarks/universe before allowing new buys."""
    if not symbols:
        return True, {"checked": 0, "valid": 0, "ratio": 1.0}
    if context is None:
        return False, {"checked": len(symbols), "valid": 0, "ratio": 0.0, "reason": "NO_CONTEXT"}

    ref_now = now_utc or context.fetched_at
    valid_count = 0
    invalid_details: dict[str, list[str]] = {}
    for sym in symbols:
        s = sym.strip().upper()
        q = context.live_quote_details.get(s)
        res = validate_live_quote(
            q,
            now_utc=ref_now,
            max_age_seconds=max_age_seconds,
            require_timestamp=require_timestamp,
        )
        if res.valid:
            valid_count += 1
        else:
            invalid_details[s] = res.reasons

    ratio = valid_count / float(len(symbols))
    return ratio >= min_valid_ratio, {
        "checked": len(symbols),
        "valid": valid_count,
        "ratio": round(ratio, 4),
        "invalid_sample": dict(list(invalid_details.items())[:5]),
    }
