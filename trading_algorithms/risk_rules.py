"""Broker-agnostic US session classification and asymmetric pre-trade risk rules.

Key design fixes over v1:
  1. Sell-side exemption from `min_order_usd`: liquidating small residual holdings
     (e.g., 1 share at $2.68) is never blocked by minimum buy-order notional limits.
  2. Asymmetric session discipline (`entry_session_policy`):
     - `regular_after_open` (default for buys): blocks new entries during thin
       pre-market/after-market spreads AND the opening 15-minute volatility window
       (09:30-09:45 ET), while allowing exits (stop-loss / trailing / laggard cuts)
       across the full extended session.
"""

from __future__ import annotations

import datetime as dt
from typing import Any
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
KST_TZ = ZoneInfo("Asia/Seoul")
US_EXCHANGES = {"OQ", "NY", "AX"}

EXCHANGE_ALIAS_TO_PRICE: dict[str, str] = {
    "NASDAQ": "OQ",
    "OQ": "OQ",
    "NYSE": "NY",
    "NY": "NY",
    "AMEX": "AX",
    "AX": "AX",
}


def _easter_sunday(year: int) -> dt.date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _observed_fixed_holiday(year: int, month: int, day: int) -> dt.date:
    d = dt.date(year, month, day)
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + (n - 1) * 7)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    next_first = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    last = next_first - dt.timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - dt.timedelta(days=offset)


def us_market_holidays(year: int) -> set[dt.date]:
    """Return NYSE/NASDAQ full-day closure holidays for the given calendar year."""
    holidays: set[dt.date] = set()
    nyd = _observed_fixed_holiday(year, 1, 1)
    if nyd.year == year:
        holidays.add(nyd)
    next_nyd = _observed_fixed_holiday(year + 1, 1, 1)
    if next_nyd.year == year:
        holidays.add(next_nyd)
    holidays.add(_nth_weekday_of_month(year, 1, 0, 3))  # MLK Day
    holidays.add(_nth_weekday_of_month(year, 2, 0, 3))  # Presidents' Day
    holidays.add(_easter_sunday(year) - dt.timedelta(days=2))  # Good Friday
    holidays.add(_last_weekday_of_month(year, 5, 0))  # Memorial Day
    if year >= 2022:
        holidays.add(_observed_fixed_holiday(year, 6, 19))  # Juneteenth
    holidays.add(_observed_fixed_holiday(year, 7, 4))  # Independence Day
    holidays.add(_nth_weekday_of_month(year, 9, 0, 1))  # Labor Day
    holidays.add(_nth_weekday_of_month(year, 11, 3, 4))  # Thanksgiving
    holidays.add(_observed_fixed_holiday(year, 12, 25))  # Christmas
    return holidays


def is_us_market_holiday(date_et: dt.date) -> bool:
    return date_et in us_market_holidays(date_et.year)


def get_us_session(now_et: dt.datetime | None = None) -> dict[str, Any]:
    """Classify the current US equity session (DST-aware via America/New_York)."""
    if now_et is None:
        et_dt = dt.datetime.now(NY_TZ)
    elif now_et.tzinfo is None:
        et_dt = now_et.replace(tzinfo=NY_TZ)
    else:
        et_dt = now_et.astimezone(NY_TZ)

    kst_dt = et_dt.astimezone(KST_TZ)
    is_weekend = et_dt.weekday() >= 5
    is_holiday = is_us_market_holiday(et_dt.date())

    if is_weekend or is_holiday:
        return {
            "session": "closed",
            "is_open_regular": False,
            "is_open_extended": False,
            "allow_limit": False,
            "allow_market": False,
            "is_holiday": is_holiday,
            "minutes_since_regular_open": None,
            "et_time": et_dt.isoformat(),
            "kst_time": kst_dt.isoformat(),
        }

    t = et_dt.time()
    if dt.time(4, 0) <= t < dt.time(9, 30):
        return {
            "session": "pre_market",
            "is_open_regular": False,
            "is_open_extended": True,
            "allow_limit": True,
            "allow_market": False,
            "is_holiday": False,
            "minutes_since_regular_open": None,
            "et_time": et_dt.isoformat(),
            "kst_time": kst_dt.isoformat(),
        }
    if dt.time(9, 30) <= t < dt.time(16, 0):
        mins = (t.hour * 60 + t.minute) - (9 * 60 + 30)
        return {
            "session": "regular",
            "is_open_regular": True,
            "is_open_extended": True,
            "allow_limit": True,
            "allow_market": True,
            "is_holiday": False,
            "minutes_since_regular_open": mins,
            "et_time": et_dt.isoformat(),
            "kst_time": kst_dt.isoformat(),
        }
    if (
        dt.time(16, 0) <= t < dt.time(20, 0)
        and kst_dt.date() > et_dt.date()
        and kst_dt.time() < dt.time(8, 40)
    ):
        return {
            "session": "after_market",
            "is_open_regular": False,
            "is_open_extended": True,
            "allow_limit": True,
            "allow_market": False,
            "is_holiday": False,
            "minutes_since_regular_open": None,
            "et_time": et_dt.isoformat(),
            "kst_time": kst_dt.isoformat(),
        }

    return {
        "session": "closed",
        "is_open_regular": False,
        "is_open_extended": False,
        "allow_limit": False,
        "allow_market": False,
        "is_holiday": False,
        "minutes_since_regular_open": None,
        "et_time": et_dt.isoformat(),
        "kst_time": kst_dt.isoformat(),
    }


def check_session_entry_exit_rule(
    *,
    side: str,
    order_type: str,
    session_info: dict[str, Any],
    session_policy: str = "extended",
    entry_session_policy: str = "regular_after_open",
    opening_range_minutes: int = 15,
    is_manual: bool = False,
) -> list[str]:
    """Evaluate market-session rules with asymmetric buy/sell protection.

    - Sells (exits) follow `session_policy` (default `extended` so stops fire immediately).
    - Automated buys follow `entry_session_policy`:
        * `regular_after_open` (default): requires regular session AND at least
          `opening_range_minutes` (default 15m -> 09:45 ET) past the opening bell.
        * `regular`: requires regular session (09:30-16:00 ET).
        * `extended`: allows pre/regular/after limit orders.
    """
    reasons: list[str] = []
    pol = session_policy.strip().lower()
    ent_pol = entry_session_policy.strip().lower()
    side_norm = side.strip().lower()

    if pol == "extended":
        if not session_info.get("is_open_extended"):
            reasons.append("US_MARKET_HOLIDAY" if session_info.get("is_holiday") else "OUTSIDE_US_MARKET_HOURS")
            return reasons
        if session_info.get("session") in ("pre_market", "after_market") and str(order_type).strip() == "05":
            reasons.append("MARKET_ORDER_REGULAR_HOURS_ONLY")
    else:
        if not session_info.get("is_open_regular"):
            reasons.append("US_MARKET_HOLIDAY" if session_info.get("is_holiday") else "OUTSIDE_US_MARKET_HOURS")
            return reasons

    if side_norm == "buy" and not is_manual:
        if ent_pol == "regular_after_open":
            if session_info.get("session") != "regular":
                reasons.append(f"ENTRY_REGULAR_HOURS_ONLY:{session_info.get('session')}")
            else:
                mins = session_info.get("minutes_since_regular_open")
                if mins is not None and int(mins) < max(0, int(opening_range_minutes)):
                    reasons.append(
                        f"ENTRY_OPENING_RANGE_WAIT:{int(mins)}m<{int(opening_range_minutes)}m"
                    )
        elif ent_pol == "regular":
            if session_info.get("session") != "regular":
                reasons.append(f"ENTRY_REGULAR_HOURS_ONLY:{session_info.get('session')}")

    return reasons


def check_min_order_notional(
    *,
    side: str,
    notional_usd: float,
    min_order_usd: float,
) -> str | None:
    """Enforce minimum order notional on BUYS only; SELLS are always exempt so small positions can exit."""
    if side.strip().lower() == "sell":
        return None
    if notional_usd < float(min_order_usd):
        return f"BELOW_MIN_ORDER_USD:${notional_usd:.2f}<${float(min_order_usd):.2f}"
    return None
