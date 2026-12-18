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


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def evaluate_why_catalyst(
    context: MarketContext | None,
    symbol: str,
    *,
    max_age_hours: float = 36.0,
) -> dict[str, Any]:
    """Evaluate normalized why-stock catalyst signal for a symbol (graceful when absent/stale)."""
    empty: dict[str, Any] = {
        "available": False,
        "status": "missing",
        "direction": "neutral",
        "is_positive_catalyst": False,
        "is_negative_catalyst": False,
        "has_structural_negative": False,
        "confidence": "low",
        "trigger_score": 0.0,
        "headline": "",
        "categories": [],
    }
    if context is None or not context.why_stock_by_ticker:
        return empty
    if context.statuses and "why_stock" in context.statuses:
        if not is_feed_fresh(context, "why_stock", max_age_hours=max_age_hours)[0]:
            return empty

    sym = symbol.strip().upper()
    entry = context.why_stock_by_ticker.get(sym)
    if not isinstance(entry, dict):
        return empty

    age_h = _finite_float(entry.get("age_hours"))
    if entry.get("is_fresh") is False or (age_h is not None and age_h > max_age_hours):
        return empty

    # Point-in-time look-ahead check for why-stock catalyst timestamp
    ref_now = parse_iso_utc(context.fetched_at) if context.fetched_at else None
    for ts_key in ("available_at", "published_at", "as_of"):
        ev_ts = parse_iso_utc(entry.get(ts_key))
        if ev_ts is not None and ref_now is not None:
            delta_s = (ref_now - ev_ts).total_seconds()
            if delta_s < -60.0 or (delta_s / 3600.0) > max_age_hours:
                return empty

    status = str(entry.get("status") or "no_clear_catalyst").strip().lower()
    confidence = str(entry.get("confidence") or "low").strip().lower()
    direction = str(entry.get("catalyst_direction") or "neutral").strip().lower()
    trigger_score = _finite_float(entry.get("trigger_score")) or 0.0
    headline = str(entry.get("headline_ko") or entry.get("headline") or "").strip()
    categories = [str(c).strip().lower() for c in (entry.get("categories") or []) if str(c).strip()]

    is_catalyst = status == "catalyst_found"
    is_pos = bool(is_catalyst and direction == "positive" and confidence in ("high", "medium"))
    is_neg = bool(is_catalyst and direction == "negative")
    has_struct_neg = bool(entry.get("has_structural_negative", False)) or bool(
        is_neg and (confidence in ("high", "medium") or any(c in ("earnings", "regulatory", "analyst") for c in categories))
    )

    return {
        "available": True,
        "status": status,
        "direction": direction,
        "is_positive_catalyst": is_pos,
        "is_negative_catalyst": is_neg,
        "has_structural_negative": has_struct_neg,
        "confidence": confidence,
        "trigger_score": trigger_score,
        "headline": headline,
        "categories": categories,
    }


def effective_quant_pick_score(
    item: dict[str, Any],
    min_quant_score: float,
    *,
    min_data_quality_score: float = 65.0,
    require_rrr_gate: bool = True,
) -> tuple[bool, float]:
    """Validate and normalize a top_picks item across Champion v1 (with Shadow Challenger) and Challenger v2."""
    if not isinstance(item, dict) or not bool(item.get("passed_gate", False)):
        return False, 0.0

    quality_status = str(item.get("quality_status") or "").strip().upper()
    if quality_status == "FAIL":
        return False, 0.0
    dq = _finite_float(item.get("data_quality_score"))
    if dq is not None and dq < min_data_quality_score:
        return False, 0.0

    if require_rrr_gate:
        ref = item.get("reference_levels") if isinstance(item.get("reference_levels"), dict) else {}
        rrr_flag = ref.get("rrr_meets_minimum")
        if rrr_flag is None:
            rrr_flag = item.get("rrr_meets_minimum")
        if rrr_flag is False:
            return False, 0.0

    score = _finite_float(item.get("score"))
    if score is None:
        return False, 0.0

    model_ver = str(item.get("model_version") or "").strip().lower()
    if model_ver == "challenger-v2":
        action_sig = str(item.get("action_signal") or "").strip().upper()
        if action_sig == "AVOID":
            return False, score
        hz_thresh = _finite_float(item.get("horizon_threshold")) or 68.0
        eff_min = max(hz_thresh, min_quant_score - 15.0)
        if score < eff_min:
            return False, score
        return True, min(100.0, score + 15.0)

    # Champion v1 or legacy payload
    if score >= min_quant_score:
        return True, score

    hz_thresh = _finite_float(item.get("horizon_threshold"))
    chal = item.get("challenger_v2") if isinstance(item.get("challenger_v2"), dict) else None
    if (
        hz_thresh is not None
        and hz_thresh < min_quant_score
        and score >= hz_thresh
        and chal is not None
        and bool(chal.get("confirmed", False))
        and str(chal.get("action_signal") or "").strip().upper() == "ACCUMULATE"
    ):
        return True, max(score, min_quant_score)

    return False, score


def is_point_in_time_available(
    *,
    as_of: str,
    available_at: str | None = None,
    event_date: str | None = None,
    now_utc: dt.datetime | str | None = None,
    announcement_session: str | None = None,
    market_session: dict[str, Any] | None = None,
    max_age_hours: float | None = None,
    max_age_days: int | None = None,
    require_timestamp: bool = False,
    max_future_skew_seconds: float = 60.0,
) -> tuple[bool, str]:
    """Gate earnings, news, or event records strictly on point-in-time availability timestamps.

    Prevents look-ahead bias by rejecting:
      - Future availability/publication timestamps (`available_ts > ref_now`).
      - After-market (`amc`/`after_market`) announcements on the same calendar day during
        pre-market or regular trading hours.
      - Missing timestamps when `require_timestamp=True`.
    """
    ref_now = parse_iso_utc(now_utc) if isinstance(now_utc, str) else now_utc
    if ref_now is None and as_of and ("T" in as_of or " " in as_of):
        ref_now = parse_iso_utc(as_of)
    if ref_now is not None and ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=dt.timezone.utc)

    avail_ts = parse_iso_utc(available_at)
    if avail_ts is not None:
        if ref_now is not None:
            delta_s = (ref_now - avail_ts).total_seconds()
            if delta_s < -abs(max_future_skew_seconds):
                return False, f"FUTURE_TIMESTAMP_LOOKAHEAD:{delta_s:.0f}s"
            if max_age_hours is not None and (delta_s / 3600.0) > max_age_hours:
                return False, f"STALE_EVENT_TIMESTAMP:{delta_s / 3600.0:.1f}h>{max_age_hours:.1f}h"
        elif as_of:
            ev_d = avail_ts.date().isoformat()
            if ev_d > as_of[:10]:
                return False, f"FUTURE_DATE_LOOKAHEAD:{ev_d}>{as_of[:10]}"
    elif require_timestamp:
        return False, "MISSING_AVAILABILITY_TIMESTAMP"

    ev_date_str = str(event_date or "").strip()[:10]
    cur_date_str = str(as_of or "").strip()[:10]
    if ev_date_str and cur_date_str:
        if len(ev_date_str) < 10 or ev_date_str > cur_date_str:
            return False, f"FUTURE_DATE_LOOKAHEAD:{ev_date_str}>{cur_date_str}"
        ann_sess = str(announcement_session or "").strip().lower()
        cur_sess = str((market_session or {}).get("session") or "").strip().lower()
        if ev_date_str == cur_date_str and ann_sess in ("amc", "after_market", "post_market", "after_hours"):
            if cur_sess in ("pre_market", "regular"):
                return False, "AMC_NOT_YET_ANNOUNCED_IN_SESSION"
        if max_age_days is not None:
            try:
                delta_days = (dt.date.fromisoformat(cur_date_str) - dt.date.fromisoformat(ev_date_str)).days
            except ValueError:
                return False, "INVALID_EVENT_DATE"
            if delta_days < 0 or delta_days > max_age_days:
                return False, f"EVENT_OUT_OF_WINDOW:{delta_days}d"
    elif avail_ts is None:
        return False, "MISSING_EVENT_DATE_AND_TIMESTAMP"

    return True, "ok"


def validate_vix_and_underlying(
    context: MarketContext | None,
    underlying_bars: list[Any] | None,
    as_of: str,
    *,
    require_vix: bool = False,
    max_vix_age_hours: float = 24.0,
    max_underlying_bar_gap_days: int = 5,
) -> tuple[bool, list[str]]:
    """Validate VIX availability/freshness and underlying index bar recency for leveraged ETFs."""
    reasons: list[str] = []
    vix_val = _finite_float(context.vix) if context is not None else None

    if context is not None and context.statuses:
        for feed_key in ("vix", "indices_summary"):
            if feed_key in context.statuses:
                ok_f, f_reason = is_feed_fresh(context, feed_key, max_age_hours=max_vix_age_hours)
                if not ok_f:
                    reasons.append(f"VIX_FEED_INVALID:{f_reason}")
                    break

    if require_vix and (vix_val is None or vix_val <= 0.0):
        reasons.append("VIX_MISSING_OR_INVALID")

    if not underlying_bars:
        reasons.append("UNDERLYING_BARS_MISSING")
    else:
        last_date = str(getattr(underlying_bars[-1], "date", "") or "")[:10]
        cur_date = str(as_of or "")[:10]
        if last_date and cur_date:
            try:
                gap = (dt.date.fromisoformat(cur_date) - dt.date.fromisoformat(last_date)).days
                if gap > max_underlying_bar_gap_days:
                    reasons.append(f"UNDERLYING_BARS_STALE:{gap}d>{max_underlying_bar_gap_days}d")
            except ValueError:
                reasons.append("UNDERLYING_BAR_DATE_INVALID")

    return len(reasons) == 0, reasons
