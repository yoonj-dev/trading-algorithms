"""Unit tests for PreMarketGapCatalystStrategy and AfterHoursCatalystDriftStrategy."""

from __future__ import annotations

import datetime as dt

from trading_algorithms import (
    AfterHoursCatalystDriftStrategy,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    PortfolioState,
    Position,
    PreMarketGapCatalystStrategy,
    get_strategy,
    list_default_strategies,
)


def _make_bars(symbol: str, base: float = 100.0, n: int = 60) -> list[OHLCVBar]:
    bars: list[OHLCVBar] = []
    start = dt.date(2026, 9, 1)
    for i in range(n):
        d = start + dt.timedelta(days=i)
        c = base * (1.0 + 0.001 * i)
        bars.append(
            OHLCVBar(
                date=d.isoformat(),
                open=c * 0.998,
                high=c * 1.01,
                low=c * 0.99,
                close=c,
                volume=5_000_000.0,
            )
        )
    return bars


def _make_portfolio(equity: float = 10000.0, positions: dict[str, Position] | None = None) -> PortfolioState:
    pos = positions or {}
    h_val = sum(p.market_value_usd for p in pos.values())
    cash = max(0.0, equity - h_val)
    return PortfolioState(
        as_of="2026-12-18",
        cash_usd=cash,
        buying_power_usd=cash,
        holdings_value_usd=h_val,
        total_equity_usd=equity,
        positions=pos,
        source="simulated",
    )


def test_registry_includes_extended_hours_strategies() -> None:
    ids = {s.strategy_id for s in list_default_strategies()}
    assert "premarket_gap_catalyst" in ids
    assert "afterhours_catalyst_drift" in ids
    assert isinstance(get_strategy("premarket_gap_catalyst"), PreMarketGapCatalystStrategy)
    assert isinstance(get_strategy("afterhours_catalyst_drift"), AfterHoursCatalystDriftStrategy)


def test_premarket_strategy_buys_healthy_gap_with_tight_orderbook_and_blocks_outside_window() -> None:
    strat = PreMarketGapCatalystStrategy(params={"enabled": True, "capital_allocation_pct": 0.10})
    now_iso = "2026-12-18T13:10:00+00:00"  # 08:10 ET
    bars_map = {"SPY": _make_bars("SPY", 500.0), "QQQ": _make_bars("QQQ", 450.0), "NVDA": _make_bars("NVDA", 120.0)}
    prev_nvda = bars_map["NVDA"][-1].close
    gap_px = round(prev_nvda * 1.04, 2)

    ctx = MarketContext(
        fetched_at=now_iso,
        execution_mode="live",
        vix=17.0,
        market_session={
            "session": "pre_market",
            "is_open_extended": True,
            "is_open_regular": False,
            "et_time": "2026-12-18T08:10:00-05:00",
        },
        live_quotes={"NVDA": gap_px},
        live_quote_details={
            "NVDA": LiveQuote(
                symbol="NVDA",
                price=gap_px,
                prev_close=prev_nvda,
                bid=round(gap_px - 0.02, 2),
                ask=round(gap_px + 0.02, 2),
                bid_qty=600.0,
                ask_qty=300.0,
                as_of=now_iso,
                source="meritz_orderbook",
            )
        },
        why_stock_by_ticker={
            "NVDA": {
                "status": "catalyst_found",
                "catalyst_direction": "positive",
                "confidence": "high",
                "trigger_score": 180.0,
            }
        },
    )
    pf = _make_portfolio(10000.0)
    intents = strat.generate_signals("2026-12-18", bars_map, pf, context=ctx)
    buys = [i for i in intents if i.side == "buy"]
    assert len(buys) == 1
    assert buys[0].symbol == "NVDA"
    assert buys[0].order_type == "01"

    # Outside pre-market (in regular session) -> no new entries
    ctx.market_session = {
        "session": "regular",
        "is_open_extended": True,
        "is_open_regular": True,
        "et_time": "2026-12-18T10:30:00-05:00",
    }
    assert strat.generate_signals("2026-12-18", bars_map, pf, context=ctx) == []


def test_premarket_strategy_rejects_wide_spread_and_weak_book() -> None:
    strat = PreMarketGapCatalystStrategy(params={"enabled": True, "capital_allocation_pct": 0.10})
    now_iso = "2026-12-18T13:10:00+00:00"
    bars_map = {"SPY": _make_bars("SPY", 500.0), "QQQ": _make_bars("QQQ", 450.0), "NVDA": _make_bars("NVDA", 120.0)}
    prev_nvda = bars_map["NVDA"][-1].close
    gap_px = round(prev_nvda * 1.04, 2)

    ctx = MarketContext(
        fetched_at=now_iso,
        execution_mode="live",
        vix=17.0,
        market_session={
            "session": "pre_market",
            "is_open_extended": True,
            "is_open_regular": False,
            "et_time": "2026-12-18T08:10:00-05:00",
        },
        live_quotes={"NVDA": gap_px},
        live_quote_details={
            "NVDA": LiveQuote(
                symbol="NVDA",
                price=gap_px,
                prev_close=prev_nvda,
                bid=round(gap_px - 0.80, 2),
                ask=round(gap_px + 0.80, 2),  # > 120bps spread
                bid_qty=600.0,
                ask_qty=300.0,
                as_of=now_iso,
                source="meritz_orderbook",
            )
        },
    )
    assert strat.generate_signals("2026-12-18", bars_map, _make_portfolio(10000.0), context=ctx) == []


def test_afterhours_catalyst_drift_and_oversold_bounce_and_exit() -> None:
    strat = AfterHoursCatalystDriftStrategy(params={"enabled": True, "capital_allocation_pct": 0.10})
    now_iso = "2026-12-18T21:30:00+00:00"  # 16:30 ET
    bars_map = {
        "SPY": _make_bars("SPY", 500.0),
        "QQQ": _make_bars("QQQ", 450.0),
        "MSFT": _make_bars("MSFT", 400.0),
        "AAPL": _make_bars("AAPL", 220.0),
    }
    msft_prev = bars_map["MSFT"][-1].close
    msft_ah = round(msft_prev * 1.045, 2)
    aapl_prev = bars_map["AAPL"][-1].close
    aapl_dip = round(aapl_prev * 0.955, 2)  # -4.5% catalyst-free dip

    ctx = MarketContext(
        fetched_at=now_iso,
        execution_mode="live",
        vix=18.0,
        market_session={
            "session": "after_market",
            "is_open_extended": True,
            "is_open_regular": False,
            "et_time": "2026-12-18T16:30:00-05:00",
        },
        live_quotes={"MSFT": msft_ah, "AAPL": aapl_dip},
        live_quote_details={
            "MSFT": LiveQuote(
                symbol="MSFT",
                price=msft_ah,
                prev_close=msft_prev,
                bid=round(msft_ah - 0.05, 2),
                ask=round(msft_ah + 0.05, 2),
                bid_qty=500.0,
                ask_qty=300.0,
                as_of=now_iso,
                source="meritz_orderbook",
            ),
            "AAPL": LiveQuote(
                symbol="AAPL",
                price=aapl_dip,
                prev_close=aapl_prev,
                bid=round(aapl_dip - 0.03, 2),
                ask=round(aapl_dip + 0.03, 2),
                bid_qty=450.0,
                ask_qty=350.0,
                as_of=now_iso,
                source="meritz_orderbook",
            ),
        },
        why_stock_by_ticker={
            "MSFT": {
                "status": "catalyst_found",
                "catalyst_direction": "positive",
                "confidence": "high",
                "trigger_score": 210.0,
            },
        },
    )
    intents = strat.generate_signals("2026-12-18", bars_map, _make_portfolio(20000.0), context=ctx)
    buy_syms = {i.symbol for i in intents if i.side == "buy"}
    assert "MSFT" in buy_syms
    assert "AAPL" in buy_syms

    # Owned position stop-loss exit works even during regular session
    held_pos = {
        "MSFT": Position(
            symbol="MSFT",
            exchange="OQ",
            qty=2.0,
            sellable_qty=2.0,
            avg_price=420.0,
            current_price=395.0,
            market_value_usd=790.0,
            unrealized_pnl_usd=-50.0,
            entry_date="2026-12-17",
            peak_price=420.0,
            owner_strategy_id="afterhours_catalyst_drift",
            initial_stop_loss=403.0,
        )
    }
    ctx_reg = MarketContext(
        fetched_at="2026-12-19T15:00:00+00:00",
        execution_mode="live",
        market_session={
            "session": "regular",
            "is_open_extended": True,
            "is_open_regular": True,
            "et_time": "2026-12-19T10:00:00-05:00",
        },
        live_quotes={"MSFT": 395.0},
    )
    exits = strat.generate_signals("2026-12-19", bars_map, _make_portfolio(10000.0, held_pos), context=ctx_reg)
    assert len(exits) == 1
    assert exits[0].side == "sell"
    assert exits[0].symbol == "MSFT"
