"""Tests for asymmetric session guards and sell-side min_order_usd exemption."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

from trading_algorithms.risk_rules import (
    check_min_order_notional,
    check_session_entry_exit_rule,
    get_us_session,
)

NY_TZ = ZoneInfo("America/New_York")


def test_sell_is_exempt_from_min_order_usd():
    # GRAB 1 share at $2.68 must NEVER be blocked on sell
    assert check_min_order_notional(side="sell", notional_usd=2.68, min_order_usd=25.0) is None
    # Buys below $25 are still blocked
    err = check_min_order_notional(side="buy", notional_usd=2.68, min_order_usd=25.0)
    assert err is not None and "BELOW_MIN_ORDER_USD" in err


def test_asymmetric_session_blocks_premarket_and_opening_noise_buys_but_allows_sells():
    # 04:28 ET = 18:28 KST (pre-market)
    pre_et = dt.datetime(2026, 12, 16, 4, 28, tzinfo=NY_TZ)
    pre_info = get_us_session(pre_et)
    assert pre_info["session"] == "pre_market"

    buy_reasons = check_session_entry_exit_rule(
        side="buy", order_type="01", session_info=pre_info,
        session_policy="extended", entry_session_policy="regular_after_open",
    )
    assert any("ENTRY_REGULAR_HOURS_ONLY" in r for r in buy_reasons)

    sell_reasons = check_session_entry_exit_rule(
        side="sell", order_type="01", session_info=pre_info,
        session_policy="extended", entry_session_policy="regular_after_open",
    )
    assert sell_reasons == []

    # 09:35 ET (inside opening 15-minute volatility window)
    open_noise_et = dt.datetime(2026, 12, 16, 9, 35, tzinfo=NY_TZ)
    open_info = get_us_session(open_noise_et)
    noise_buy = check_session_entry_exit_rule(
        side="buy", order_type="01", session_info=open_info,
        session_policy="extended", entry_session_policy="regular_after_open",
        opening_range_minutes=15,
    )
    assert any("ENTRY_OPENING_RANGE_WAIT" in r for r in noise_buy)

    # 09:46 ET (after opening range confirmation)
    confirmed_et = dt.datetime(2026, 12, 16, 9, 46, tzinfo=NY_TZ)
    confirmed_info = get_us_session(confirmed_et)
    ok_buy = check_session_entry_exit_rule(
        side="buy", order_type="01", session_info=confirmed_info,
        session_policy="extended", entry_session_policy="regular_after_open",
        opening_range_minutes=15,
    )
    assert ok_buy == []
