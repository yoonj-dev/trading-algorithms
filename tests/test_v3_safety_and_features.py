"""Comprehensive v3 unit tests covering P0 safety, P1 strategy upgrades, P2 alignment & evaluation."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

from trading_algorithms import (
    AccountRiskState,
    FeedStatus,
    IntradayMarketReactiveStrategy,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    OnTapQuantPicksStrategy,
    PortfolioState,
    Position,
    SwingTrendFollowingStrategy,
    apply_regime_hysteresis,
    build_dynamic_universe,
    calculate_risk_based_size,
    evaluate_account_risk_guard,
    get_ticker_gics_sector,
    get_us_session,
    is_us_early_close,
    validate_live_quote,
)
from trading_algorithms.evaluation import run_full_v2_vs_v3_evaluation

NY_TZ = ZoneInfo("America/New_York")


def _make_bars(
    start_price: float,
    n: int = 65,
    step: float = 0.25,
    volume: float = 2_000_000.0,
    end_date: str = "2026-12-16",
) -> list[OHLCVBar]:
    end_d = dt.date.fromisoformat(end_date)
    dates: list[str] = []
    cur = end_d
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur -= dt.timedelta(days=1)
    dates.reverse()
    bars: list[OHLCVBar] = []
    for i, d_str in enumerate(dates):
        c = round(start_price + i * step, 2)
        bars.append(
            OHLCVBar(
                date=d_str,
                open=round(c * 0.995, 2),
                high=round(c * 1.01, 2),
                low=round(c * 0.99, 2),
                close=c,
                volume=volume,
            )
        )
    return bars


def test_p0_live_quote_validation_blocks_stale_future_wide_spread_and_halt():
    now_utc = dt.datetime(2026, 12, 16, 15, 30, 0, tzinfo=dt.timezone.utc)

    fresh = LiveQuote(
        symbol="NVDA",
        price=140.0,
        prev_close=137.0,
        bid=139.98,
        ask=140.02,
        as_of="2026-12-16T15:29:00+00:00",
    )
    res = validate_live_quote(fresh, now_utc=now_utc, max_age_seconds=180.0, max_spread_bps=35.0)
    assert res.valid and res.reasons == []

    stale = LiveQuote(symbol="NVDA", price=140.0, as_of="2026-12-16T15:10:00+00:00")
    res_s = validate_live_quote(stale, now_utc=now_utc, max_age_seconds=180.0)
    assert not res_s.valid and any("STALE" in x for x in res_s.reasons)

    future = LiveQuote(symbol="NVDA", price=140.0, as_of="2026-12-16T15:35:00+00:00")
    res_f = validate_live_quote(future, now_utc=now_utc)
    assert not res_f.valid and any("FUTURE" in x for x in res_f.reasons)

    wide = LiveQuote(symbol="NVDA", price=140.0, bid=138.0, ask=142.0, as_of="2026-12-16T15:29:30+00:00")
    res_w = validate_live_quote(wide, now_utc=now_utc, max_spread_bps=35.0)
    assert not res_w.valid and any("SPREAD" in x for x in res_w.reasons)

    halted = LiveQuote(symbol="NVDA", price=140.0, halted=True, as_of="2026-12-16T15:29:30+00:00")
    res_h = validate_live_quote(halted, now_utc=now_utc)
    assert not res_h.valid and any("HALT" in x for x in res_h.reasons)


def test_p0_position_ownership_isolation_protects_manual_and_other_strategy():
    strat = IntradayMarketReactiveStrategy(params={"strict_live_quotes": False})
    bars = {"SPY": _make_bars(500.0), "AAPL": _make_bars(200.0), "MSFT": _make_bars(400.0)}
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    ctx = MarketContext(
        fetched_at=now_iso,
        live_quotes={"SPY": 520.0, "AAPL": 180.0, "MSFT": 360.0},
        live_quote_details={
            "SPY": LiveQuote(symbol="SPY", price=520.0, prev_close=515.0, change_pct=0.97, as_of=now_iso),
            "AAPL": LiveQuote(symbol="AAPL", price=180.0, prev_close=200.0, change_pct=-10.0, as_of=now_iso),
            "MSFT": LiveQuote(symbol="MSFT", price=360.0, prev_close=400.0, change_pct=-10.0, as_of=now_iso),
        },
    )
    portfolio = PortfolioState(
        as_of="2026-12-16",
        cash_usd=5000.0,
        buying_power_usd=5000.0,
        holdings_value_usd=3600.0,
        total_equity_usd=10000.0,
        positions={
            "AAPL": Position(
                symbol="AAPL",
                exchange="OQ",
                qty=10,
                sellable_qty=10,
                avg_price=200.0,
                current_price=180.0,
                market_value_usd=1800.0,
                unrealized_pnl_usd=-200.0,
                owner_strategy_id="manual",
            ),
            "MSFT": Position(
                symbol="MSFT",
                exchange="OQ",
                qty=5,
                sellable_qty=5,
                avg_price=400.0,
                current_price=360.0,
                market_value_usd=1800.0,
                unrealized_pnl_usd=-200.0,
                owner_strategy_id="intraday_market_reactive",
            ),
        },
    )
    intents = strat.generate_signals("2026-12-16", bars, portfolio, context=ctx)
    sell_syms = {it.symbol for it in intents if it.side == "sell"}
    assert "MSFT" in sell_syms
    assert "AAPL" not in sell_syms  # manual holding is never touched


def test_p0_account_risk_guard_blocks_buys_but_allows_risk_reducing_sells():
    acct = AccountRiskState(daily_realized_pnl_pct=-3.5, stopped_out_today={"NVDA"})
    pf = PortfolioState(
        as_of="2026-12-16",
        cash_usd=10000.0,
        buying_power_usd=10000.0,
        holdings_value_usd=0.0,
        total_equity_usd=10000.0,
        account_risk=acct,
    )
    buy_reasons = evaluate_account_risk_guard(
        symbol="NVDA",
        side="buy",
        portfolio=pf,
        max_daily_loss_pct=3.0,
    )
    sell_reasons = evaluate_account_risk_guard(
        symbol="NVDA",
        side="sell",
        portfolio=pf,
        max_daily_loss_pct=3.0,
    )
    assert any("DAILY_LOSS_LIMIT" in r for r in buy_reasons)
    assert any("REENTRY_LOCK" in r or "STOPPED_OUT" in r for r in buy_reasons)
    assert sell_reasons == []


def test_p0_early_close_calendar_and_session():
    # Christmas Eve 2026 (Thursday Dec 24, 2026) closes at 13:00 ET
    assert is_us_early_close(dt.date(2026, 12, 24))
    at_1230 = dt.datetime(2026, 12, 24, 12, 30, tzinfo=NY_TZ)
    at_1330 = dt.datetime(2026, 12, 24, 13, 30, tzinfo=NY_TZ)
    s_open = get_us_session(at_1230)
    s_after = get_us_session(at_1330)
    assert s_open["session"] == "regular" and s_open["is_early_close"] is True
    assert s_after["session"] == "after_market" and s_after["is_open_regular"] is False


def test_p1_gics_sector_fixes_and_dynamic_universe():
    assert get_ticker_gics_sector("COST") == "XLP"
    assert get_ticker_gics_sector("CEG") == "XLU"
    assert get_ticker_gics_sector("VST") == "XLU"
    assert get_ticker_gics_sector("BR") == "XLI"

    bars = {
        "NVDA": _make_bars(130.0, volume=5_000_000.0),
        "ILLIQ": _make_bars(5.0, volume=10_000.0),
    }
    dyn = build_dynamic_universe(["NVDA", "ILLIQ"], bars, min_avg_dollar_volume_usd=20_000_000.0)
    assert "NVDA" in dyn and "ILLIQ" not in dyn


def test_p1_regime_hysteresis_immediate_downgrade_cautious_upgrade():
    reg1, _ = apply_regime_hysteresis("CRISIS_HALT", [{"regime": "RISK_ON_TREND"}], upgrade_persistence=2)
    assert reg1 == "CRISIS_HALT"

    reg2, _ = apply_regime_hysteresis(
        "RISK_ON_TREND",
        [{"regime": "RISK_OFF_DEFENSIVE", "raw_regime": "RISK_OFF_DEFENSIVE"}],
        upgrade_persistence=2,
    )
    assert reg2 == "RISK_OFF_DEFENSIVE"

    reg3, _ = apply_regime_hysteresis(
        "RISK_ON_TREND",
        [{"regime": "RISK_OFF_DEFENSIVE", "raw_regime": "RISK_ON_TREND"}],
        upgrade_persistence=2,
    )
    assert reg3 == "RISK_ON_TREND"


def test_p1_risk_based_position_sizing_caps():
    pf = PortfolioState(
        as_of="2026-12-16",
        cash_usd=10000.0,
        buying_power_usd=10000.0,
        holdings_value_usd=0.0,
        total_equity_usd=10000.0,
    )
    res = calculate_risk_based_size(
        symbol="NVDA",
        entry_price=100.0,
        stop_price=95.0,
        portfolio=pf,
        available_buying_power=10000.0,
        risk_per_trade_pct=1.0,
        max_single_position_pct=0.18,
    )
    # Risk budget = $100, stop dist = $5 -> 20 shares ($2000), capped by 18% single-name ($1800 -> <= 18 shares)
    assert res.qty <= 18
    assert res.notional_usd <= 1800.0 + 1e-6


def test_p1_leveraged_intraday_sleeve_respects_15pct_cap_and_bull_only():
    strat = IntradayMarketReactiveStrategy(
        params={
            "strict_live_quotes": False,
            "enable_leveraged_intraday_sleeve": True,
            "leveraged_sleeve_target_pct": 0.125,
            "max_leveraged_exposure_pct": 0.15,
            "upgrade_persistence": 1,
            "universe": ["SPY", "QQQ", "IWM"],
            "allow_sector_etf_fallback": False,
        }
    )
    now_iso = "2026-12-16T15:30:00+00:00"
    bars = {
        "SPY": _make_bars(500.0, step=0.5),
        "QQQ": _make_bars(440.0, step=0.5),
        "IWM": _make_bars(200.0, step=0.3),
        "XLK": _make_bars(200.0, step=0.4),
        "XLF": _make_bars(40.0, step=0.1),
        "XLI": _make_bars(120.0, step=0.2),
        "XLY": _make_bars(180.0, step=0.2),
        "XLC": _make_bars(80.0, step=0.2),
        "SMH": _make_bars(220.0, step=0.5),
        "SOXL": _make_bars(30.0, step=0.1),
    }
    quotes = {
        "SPY": LiveQuote(symbol="SPY", price=540.0, prev_close=532.0, open_price=534.0, change_pct=1.5, as_of=now_iso),
        "QQQ": LiveQuote(symbol="QQQ", price=482.0, prev_close=472.0, open_price=474.0, change_pct=2.1, as_of=now_iso),
        "IWM": LiveQuote(symbol="IWM", price=224.0, prev_close=219.0, open_price=220.0, change_pct=2.2, as_of=now_iso),
        "XLK": LiveQuote(symbol="XLK", price=230.0, prev_close=225.0, open_price=226.0, change_pct=2.2, as_of=now_iso),
        "XLF": LiveQuote(symbol="XLF", price=47.5, prev_close=46.5, open_price=46.7, change_pct=2.1, as_of=now_iso),
        "XLI": LiveQuote(symbol="XLI", price=135.0, prev_close=133.0, open_price=133.5, change_pct=1.5, as_of=now_iso),
        "XLY": LiveQuote(symbol="XLY", price=196.0, prev_close=193.0, open_price=193.5, change_pct=1.5, as_of=now_iso),
        "XLC": LiveQuote(symbol="XLC", price=95.0, prev_close=93.0, open_price=93.5, change_pct=2.1, as_of=now_iso),
        "SMH": LiveQuote(symbol="SMH", price=258.0, prev_close=252.0, open_price=253.0, change_pct=2.4, as_of=now_iso),
        "SOXL": LiveQuote(
            symbol="SOXL",
            price=38.0,
            prev_close=36.5,
            open_price=37.0,
            vwap=37.5,
            change_pct=4.1,
            as_of=now_iso,
        ),
    }
    ctx = MarketContext(
        fetched_at=now_iso,
        vix=14.5,
        live_quotes={k: v.price for k, v in quotes.items()},
        live_quote_details=quotes,
    )
    pf = PortfolioState(
        as_of="2026-12-16",
        cash_usd=10000.0,
        buying_power_usd=10000.0,
        holdings_value_usd=0.0,
        total_equity_usd=10000.0,
    )
    intents = strat.generate_signals("2026-12-16", bars, pf, context=ctx)
    lev_buys = [it for it in intents if it.symbol == "SOXL" and it.side == "buy"]
    assert len(lev_buys) == 1
    notional = lev_buys[0].qty * 38.0
    assert notional <= 1500.0 + 1e-6  # Strictly <= 15% of $10,000 equity
    assert lev_buys[0].indicators.get("overnight_hold_policy") == "flatten_eod_mandatory"


def test_p2_ontap_quant_picks_freshness_and_live_rrr():
    strat = OnTapQuantPicksStrategy()
    assert strat.default_params["exclude_high_chasing_risk"] is True

    bars = {"SPY": _make_bars(500.0), "NVDA": _make_bars(100.0)}
    stale_ctx = MarketContext(
        fetched_at="2026-12-16T15:30:00+00:00",
        top_picks={
            "short_term": [
                {
                    "ticker": "NVDA",
                    "passed_gate": True,
                    "score": 92.0,
                    "stop_loss": 95.0,
                    "target": 120.0,
                    "risk_reward_ratio": 4.0,
                }
            ]
        },
        statuses={
            "stock_api_top_picks": FeedStatus(
                name="stock_api_top_picks",
                status="ok",
                source="stock_api",
                as_of="2020-01-01T00:00:00+00:00",
            )
        },
    )
    pf = PortfolioState(
        as_of="2026-12-16",
        cash_usd=10000.0,
        buying_power_usd=10000.0,
        holdings_value_usd=0.0,
        total_equity_usd=10000.0,
    )
    intents = strat.generate_signals("2026-12-16", bars, pf, context=stale_ctx)
    assert intents == []


def test_p2_swing_excludes_incomplete_today_bar_and_scales_slots():
    strat = SwingTrendFollowingStrategy(params={"max_positions": 5})
    bars = _make_bars(100.0, n=65, end_date="2026-12-16")
    completed = strat._completed_daily_bars(
        bars,
        "2026-12-16",
        exclude_incomplete_today=True,
        is_intraday_session=True,
    )
    assert completed[-1].date == "2026-12-15"


def test_multi_regime_evaluation_and_ablation_runs_cleanly():
    report = run_full_v2_vs_v3_evaluation(n_days=40, warmup_days=55, seed=42)
    assert set(report["regimes"].keys()) == {"uptrend", "downtrend", "sideways_chop", "sharp_reversal"}
    assert len(report["ablation_sharp_reversal"]) == 5


def test_review_fixes_leveraged_eod_flatten_feed_error_and_no_double_reserve():
    from trading_algorithms.data_quality import is_feed_fresh

    # 1) Leveraged ETF mandatory EOD flatten when minutes_to_regular_close <= 15
    now_iso = "2026-12-16T20:50:00+00:00"
    strat = IntradayMarketReactiveStrategy(params={"strict_live_quotes": True})
    bars = {"SPY": _make_bars(500.0), "SOXL": _make_bars(35.0)}
    ctx = MarketContext(
        fetched_at=now_iso,
        market_session={"session": "regular", "minutes_to_regular_close": 10},
        live_quotes={"SPY": 520.0, "SOXL": 38.0},
        live_quote_details={
            "SPY": LiveQuote(symbol="SPY", price=520.0, prev_close=515.0, as_of=now_iso),
            "SOXL": LiveQuote(symbol="SOXL", price=38.0, prev_close=36.0, as_of=now_iso),
        },
    )
    pf = PortfolioState(
        as_of="2026-12-16",
        cash_usd=8800.0,
        buying_power_usd=8800.0,
        holdings_value_usd=1200.0,
        total_equity_usd=10000.0,
        positions={
            "SOXL": Position(
                symbol="SOXL",
                exchange="AX",
                qty=30.0,
                sellable_qty=30.0,
                avg_price=37.0,
                current_price=38.0,
                market_value_usd=1140.0,
                unrealized_pnl_usd=30.0,
                owner_strategy_id="intraday_market_reactive",
            )
        },
    )
    intents = strat.generate_signals("2026-12-16", bars, pf, context=ctx)
    sells = [it for it in intents if it.side == "sell" and it.symbol == "SOXL"]
    assert len(sells) == 1
    assert "leveraged_eod_flatten" in sells[0].rationale_summary

    # 2) is_feed_fresh rejects status="error" and stale as_of without age_hours
    err_ctx = MarketContext(
        fetched_at="2026-12-16T15:30:00+00:00",
        statuses={
            "realtime_quotes": FeedStatus(name="realtime_quotes", status="error", source="none"),
            "stock_api_top_picks": FeedStatus(
                name="stock_api_top_picks", status="ok", source="stock_api", as_of="2020-01-01T00:00:00+00:00"
            ),
        },
    )
    assert is_feed_fresh(err_ctx, "realtime_quotes")[0] is False
    assert is_feed_fresh(err_ctx, "stock_api_top_picks", max_age_hours=24.0)[0] is False

    # 3) calculate_risk_based_size does not double-subtract reserved_buying_power_usd
    pf_res = PortfolioState(
        as_of="2026-12-16",
        cash_usd=2000.0,
        buying_power_usd=2000.0,
        holdings_value_usd=8000.0,
        total_equity_usd=10000.0,
        reserved_buying_power_usd=1000.0,
    )
    sized = calculate_risk_based_size(
        symbol="NVDA",
        entry_price=100.0,
        stop_price=95.0,
        portfolio=pf_res,
        available_buying_power=1000.0,  # already net of reserved_buying_power_usd
        risk_per_trade_pct=1.0,
        max_single_position_pct=0.18,
        max_gross_exposure_pct=1.0,
    )
    assert sized.qty == 9.0


def test_audit_fixes_unit_coverage_rvol_and_leveraged_caps():
    # 1) risk_per_trade_pct default is percentage points (0.75), no silent <0.05 x100 cliff
    strat_default = IntradayMarketReactiveStrategy()
    assert strat_default.default_params["risk_per_trade_pct"] == 0.75
    assert strat_default.default_params["enable_leveraged_intraday_sleeve"] is False

    # 2) Coverage gate blocks buys even when context.live_quotes is non-empty if benchmark live_quote_details are stale
    now_iso = "2026-12-16T15:30:00+00:00"
    stale_iso = "2026-12-16T14:00:00+00:00"
    strat = IntradayMarketReactiveStrategy(params={"strict_live_quotes": True, "upgrade_persistence": 1})
    bars = {
        "SPY": _make_bars(500.0, step=0.5),
        "QQQ": _make_bars(440.0, step=0.5),
        "IWM": _make_bars(200.0, step=0.3),
        "NVDA": _make_bars(130.0, step=0.4),
    }
    stale_quotes = {
        "SPY": LiveQuote(symbol="SPY", price=540.0, prev_close=532.0, change_pct=1.5, as_of=stale_iso),
        "QQQ": LiveQuote(symbol="QQQ", price=482.0, prev_close=472.0, change_pct=2.1, as_of=stale_iso),
        "IWM": LiveQuote(symbol="IWM", price=224.0, prev_close=219.0, change_pct=2.2, as_of=stale_iso),
        "NVDA": LiveQuote(
            symbol="NVDA",
            price=160.0,
            prev_close=155.0,
            open_price=156.0,
            vwap=158.0,
            change_pct=3.2,
            as_of=now_iso,
        ),
    }
    ctx_stale = MarketContext(
        fetched_at=now_iso,
        vix=14.0,
        live_quotes={k: v.price for k, v in stale_quotes.items()},
        live_quote_details=stale_quotes,
    )
    pf = PortfolioState(
        as_of="2026-12-16",
        cash_usd=10000.0,
        buying_power_usd=10000.0,
        holdings_value_usd=0.0,
        total_equity_usd=10000.0,
    )
    intents = strat.generate_signals("2026-12-16", bars, pf, context=ctx_stale)
    assert [it for it in intents if it.side == "buy"] == []

    # 3) Leveraged sleeve respects available_slots & max_sector_exposure_pct (XLK already at 35%)
    strat_lev = IntradayMarketReactiveStrategy(
        params={
            "strict_live_quotes": False,
            "enable_leveraged_intraday_sleeve": True,
            "max_sector_exposure_pct": 0.35,
            "upgrade_persistence": 1,
            "universe": ["SPY", "QQQ", "IWM"],
            "allow_sector_etf_fallback": False,
        }
    )
    fresh_quotes = {
        "SPY": LiveQuote(symbol="SPY", price=540.0, prev_close=532.0, open_price=534.0, change_pct=1.5, as_of=now_iso),
        "QQQ": LiveQuote(symbol="QQQ", price=482.0, prev_close=472.0, open_price=474.0, change_pct=2.1, as_of=now_iso),
        "IWM": LiveQuote(symbol="IWM", price=224.0, prev_close=219.0, open_price=220.0, change_pct=2.2, as_of=now_iso),
        "SMH": LiveQuote(symbol="SMH", price=258.0, prev_close=252.0, open_price=253.0, change_pct=2.4, as_of=now_iso),
        "SOXL": LiveQuote(symbol="SOXL", price=38.0, prev_close=36.5, open_price=37.0, vwap=37.5, change_pct=4.1, as_of=now_iso),
    }
    ctx_fresh = MarketContext(
        fetched_at=now_iso,
        vix=14.0,
        live_quotes={k: v.price for k, v in fresh_quotes.items()},
        live_quote_details=fresh_quotes,
    )
    pf_xlk_full = PortfolioState(
        as_of="2026-12-16",
        cash_usd=6500.0,
        buying_power_usd=6500.0,
        holdings_value_usd=3500.0,
        total_equity_usd=10000.0,
        positions={
            "NVDA": Position(
                symbol="NVDA",
                exchange="OQ",
                qty=25.0,
                sellable_qty=25.0,
                avg_price=140.0,
                current_price=140.0,
                market_value_usd=3500.0,
                unrealized_pnl_usd=0.0,
                owner_strategy_id="intraday_market_reactive",
            )
        },
    )
    bars_lev = {**bars, "SMH": _make_bars(220.0, step=0.5), "SOXL": _make_bars(30.0, step=0.1)}
    intents_lev = strat_lev.generate_signals("2026-12-16", bars_lev, pf_xlk_full, context=ctx_fresh)
    assert [it for it in intents_lev if it.symbol == "SOXL" and it.side == "buy"] == []
