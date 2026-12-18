"""v3 Broker-agnostic US exchange calendar (incl. early closes) and risk-aware pre-trade rules.

Key v3 additions over v2:
  1. NYSE/NASDAQ early-close (13:00 ET) calendar: Jul 3 weekday, Black Friday, Dec 24 weekday.
  2. End-of-day new-entry cutoff (`no_new_entry_before_close_minutes = 15`).
  3. Account-level risk guard (`evaluate_account_risk_guard`) separating entry blocks
     (daily loss limit, consecutive order failures, daily trade cap, stop-out re-entry lock,
     duplicate pending orders) from risk-reducing exits (always permitted unless kill switch).
  4. Trading-halt block (`SYMBOL_TRADING_HALTED`).
"""

from __future__ import annotations

import datetime as dt
from typing import Any
from zoneinfo import ZoneInfo

from trading_algorithms.models import AccountRiskState, LiveQuote, PortfolioState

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


def us_early_close_dates(year: int) -> set[dt.date]:
    """Return NYSE/NASDAQ scheduled 13:00 ET early-close dates for the given calendar year."""
    holidays = us_market_holidays(year)
    early: set[dt.date] = set()

    # Day before Independence Day (Jul 3 if Mon-Fri and not already observed holiday)
    jul3 = dt.date(year, 7, 3)
    if jul3.weekday() < 5 and jul3 not in holidays:
        early.add(jul3)

    # Black Friday (day after Thanksgiving)
    thanksgiving = _nth_weekday_of_month(year, 11, 3, 4)
    black_friday = thanksgiving + dt.timedelta(days=1)
    if black_friday.weekday() < 5 and black_friday not in holidays:
        early.add(black_friday)

    # Christmas Eve (Dec 24 if Mon-Fri and not already observed holiday)
    dec24 = dt.date(year, 12, 24)
    if dec24.weekday() < 5 and dec24 not in holidays:
        early.add(dec24)

    return early


def is_us_market_holiday(date_et: dt.date) -> bool:
    return date_et in us_market_holidays(date_et.year)


def is_us_early_close(date_et: dt.date) -> bool:
    return date_et in us_early_close_dates(date_et.year)


def get_us_session(
    now_et: dt.datetime | None = None,
    *,
    broker_after_close_kst: dt.time | None = dt.time(8, 40),
) -> dict[str, Any]:
    """Classify current US equity session (DST-aware, holiday-aware, early-close-aware).

    Pass `broker_after_close_kst=None` for pure NYSE/NASDAQ 20:00 ET extended hours,
    or keep the default `08:40 KST` cutoff for Korean broker after-market order windows.
    """
    if now_et is None:
        et_dt = dt.datetime.now(NY_TZ)
    elif now_et.tzinfo is None:
        et_dt = now_et.replace(tzinfo=NY_TZ)
    else:
        et_dt = now_et.astimezone(NY_TZ)

    kst_dt = et_dt.astimezone(KST_TZ)
    is_weekend = et_dt.weekday() >= 5
    is_holiday = is_us_market_holiday(et_dt.date())
    early_close = is_us_early_close(et_dt.date()) if not (is_weekend or is_holiday) else False
    reg_close_time = dt.time(13, 0) if early_close else dt.time(16, 0)
    after_close_time = dt.time(17, 0) if early_close else dt.time(20, 0)

    if is_weekend or is_holiday:
        return {
            "session": "closed",
            "is_open_regular": False,
            "is_open_extended": False,
            "allow_limit": False,
            "allow_market": False,
            "is_holiday": is_holiday,
            "is_early_close": False,
            "regular_close_et": reg_close_time.strftime("%H:%M"),
            "minutes_since_regular_open": None,
            "minutes_to_regular_close": None,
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
            "is_early_close": early_close,
            "regular_close_et": reg_close_time.strftime("%H:%M"),
            "minutes_since_regular_open": None,
            "minutes_to_regular_close": None,
            "et_time": et_dt.isoformat(),
            "kst_time": kst_dt.isoformat(),
        }
    if dt.time(9, 30) <= t < reg_close_time:
        cur_mins = t.hour * 60 + t.minute
        mins_since = cur_mins - (9 * 60 + 30)
        mins_to_close = (reg_close_time.hour * 60 + reg_close_time.minute) - cur_mins
        return {
            "session": "regular",
            "is_open_regular": True,
            "is_open_extended": True,
            "allow_limit": True,
            "allow_market": True,
            "is_holiday": False,
            "is_early_close": early_close,
            "regular_close_et": reg_close_time.strftime("%H:%M"),
            "minutes_since_regular_open": mins_since,
            "minutes_to_regular_close": mins_to_close,
            "et_time": et_dt.isoformat(),
            "kst_time": kst_dt.isoformat(),
        }
    broker_after_ok = (
        True
        if broker_after_close_kst is None
        else (early_close or (kst_dt.date() > et_dt.date() and kst_dt.time() < broker_after_close_kst))
    )
    if reg_close_time <= t < after_close_time and broker_after_ok:
        return {
            "session": "after_market",
            "is_open_regular": False,
            "is_open_extended": True,
            "allow_limit": True,
            "allow_market": False,
            "is_holiday": False,
            "is_early_close": early_close,
            "regular_close_et": reg_close_time.strftime("%H:%M"),
            "minutes_since_regular_open": None,
            "minutes_to_regular_close": 0,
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
        "is_early_close": early_close,
        "regular_close_et": reg_close_time.strftime("%H:%M"),
        "minutes_since_regular_open": None,
        "minutes_to_regular_close": None,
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
    no_new_entry_before_close_minutes: int = 15,
    is_manual: bool = False,
) -> list[str]:
    """Evaluate market-session rules with asymmetric buy/sell protection and early-close awareness."""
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
                mins_to_close = session_info.get("minutes_to_regular_close")
                if (
                    mins_to_close is not None
                    and no_new_entry_before_close_minutes > 0
                    and int(mins_to_close) <= int(no_new_entry_before_close_minutes)
                ):
                    reasons.append(
                        f"ENTRY_TOO_CLOSE_TO_CLOSE:{int(mins_to_close)}m<={int(no_new_entry_before_close_minutes)}m"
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
    """Enforce minimum order notional on BUYS only; SELLS are always exempt."""
    if side.strip().lower() == "sell":
        return None
    if notional_usd < float(min_order_usd):
        return f"BELOW_MIN_ORDER_USD:${notional_usd:.2f}<${float(min_order_usd):.2f}"
    return None


def evaluate_account_risk_guard(
    *,
    symbol: str,
    side: str,
    portfolio: PortfolioState,
    quote: LiveQuote | None = None,
    max_daily_loss_pct: float = 2.5,
    max_consecutive_failures: int = 3,
    max_daily_trades: int = 40,
    is_manual: bool = False,
) -> list[str]:
    """Enforce account-wide risk limits while keeping risk-reducing sells unblocked."""
    reasons: list[str] = []
    sym = symbol.strip().upper()
    side_norm = side.strip().lower()
    risk: AccountRiskState = portfolio.account_risk

    if risk.kill_switch_active:
        reasons.append("KILL_SWITCH_ACTIVE")
        return reasons

    if quote is not None and quote.halted:
        reasons.append(f"SYMBOL_TRADING_HALTED:{sym}")
        return reasons

    # Pending order duplicate check (applies to both buys and sells)
    if side_norm == "buy" and sym in portfolio.pending_buy_symbols:
        reasons.append(f"PENDING_BUY_EXISTS:{sym}")
    if side_norm == "sell" and sym in portfolio.pending_sell_symbols:
        reasons.append(f"PENDING_SELL_EXISTS:{sym}")

    # Risk-reducing sells bypass entry-only circuit breakers
    if side_norm == "sell" or is_manual:
        return reasons

    if risk.daily_total_pnl_pct <= -abs(max_daily_loss_pct):
        reasons.append(
            f"ACCOUNT_DAILY_LOSS_LIMIT:{risk.daily_total_pnl_pct:.2f}%<=-{abs(max_daily_loss_pct):.2f}%"
        )
    if risk.consecutive_order_failures >= max_consecutive_failures:
        reasons.append(
            f"CONSECUTIVE_ORDER_FAILURES:{risk.consecutive_order_failures}>={max_consecutive_failures}"
        )
    if risk.daily_trade_count >= max_daily_trades:
        reasons.append(f"MAX_DAILY_TRADES_REACHED:{risk.daily_trade_count}>={max_daily_trades}")
    if sym in risk.stopped_out_today:
        reasons.append(f"STOP_OUT_REENTRY_LOCK:{sym}")

    return reasons
