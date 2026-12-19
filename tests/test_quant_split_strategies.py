"""Unit tests verifying source isolation for quant_on_tap, quant_on_tap_why, and quant_alpha."""

from __future__ import annotations

import datetime as dt

from trading_algorithms.config_schema import STRATEGY_FIELD_SPECS
from trading_algorithms.models import FeedStatus, MarketContext, OHLCVBar, PortfolioState
from trading_algorithms.strategies import (
    STRATEGY_REGISTRY,
    OnTapQuantPicksStrategy,
    QuantAlphaStrategy,
    QuantOnTapStrategy,
    QuantOnTapWhyStrategy,
)


def _bars(price: float = 100.0, n: int = 210) -> list[OHLCVBar]:
    start = dt.date(2026, 1, 1)
    out = []
    for i in range(n):
        d = (start + dt.timedelta(days=i)).isoformat()
        p = price * (0.90 + 0.10 * (i / max(1, n - 1)))
        out.append(OHLCVBar(date=d, open=p, high=p * 1.01, low=p * 0.99, close=p, volume=1_000_000))
    return out


def _portfolio() -> PortfolioState:
    return PortfolioState(
        as_of="2026-07-30",
        cash_usd=10_000.0,
        buying_power_usd=10_000.0,
        holdings_value_usd=0.0,
        total_equity_usd=10_000.0,
        positions={},
    )


def _make_context(as_of: str = "2026-07-30T15:00:00+00:00") -> MarketContext:
    return MarketContext(
        fetched_at=as_of,
        execution_mode="backtest",
        vix=15.0,
        statuses={
            "stock_api_top_picks": FeedStatus("stock_api_top_picks", "healthy", "local", as_of=as_of, age_hours=0.5),
            "why_stock": FeedStatus("why_stock", "healthy", "local", as_of=as_of, age_hours=0.5),
            "alpha_on_tap": FeedStatus("alpha_on_tap", "healthy", "local", as_of=as_of, age_hours=1.0),
        },
        top_picks={
            "short_term": [
                {
                    "ticker": "AAA",
                    "score": 90.0,
                    "passed_gate": True,
                    "data_quality_score": 80.0,
                    "price": 100.0,
                    "entry_reference": 100.0,
                    "stop_loss": 95.0,
                    "target": 112.0,
                    "risk_reward_ratio": 2.4,
                    "rrr_meets_minimum": True,
                }
            ]
        },
        why_stock_by_ticker={
            "AAA": {
                "ticker": "AAA",
                "status": "catalyst_found",
                "catalyst_direction": "negative",
                "confidence": "high",
                "trigger_score": 250.0,
                "is_fresh": True,
                "age_hours": 0.5,
                "headline": "Negative rumor",
            },
            "BBB": {
                "ticker": "BBB",
                "status": "catalyst_found",
                "catalyst_direction": "positive",
                "confidence": "high",
                "trigger_score": 220.0,
                "is_fresh": True,
                "age_hours": 0.5,
                "headline": "Guidance raised",
            },
        },
        smart_money={
            "AAA": {"ticker": "AAA", "holder_count": 3, "guru_held_by": ["G1"], "buyCount": 2, "sellCount": 0},
            "CCC": {"ticker": "CCC", "holder_count": 4, "guru_held_by": ["G1", "G2"], "buyCount": 3, "sellCount": 0},
            "DDD": {"ticker": "DDD", "holder_count": 2, "guru_held_by": [], "buyCount": 0, "sellCount": 2},
        },
        live_quotes={"AAA": 100.5, "BBB": 101.0, "CCC": 100.8, "DDD": 100.5},
    )


def test_registry_and_schema_defaults() -> None:
    assert "ontap_quant_picks" in STRATEGY_REGISTRY
    for sid in ("quant_on_tap", "quant_on_tap_why", "quant_alpha"):
        assert sid in STRATEGY_REGISTRY
        assert sid in STRATEGY_FIELD_SPECS
        enabled_spec = next(s for s in STRATEGY_FIELD_SPECS[sid] if s.key == "enabled")
        assert enabled_spec.default is False


def test_quant_on_tap_ignores_why_and_alpha() -> None:
    strat = QuantOnTapStrategy(
        params={
            "enabled": True,
            "use_why_catalyst_bonus": True,
            "avoid_why_negative_catalyst": True,
            "use_smart_money_bonus": True,
        }
    )
    market_data = {"SPY": _bars(500.0), "QQQ": _bars(450.0), "AAA": _bars(100.0), "BBB": _bars(100.0), "CCC": _bars(100.0)}
    intents = strat.generate_signals("2026-07-30", market_data, _portfolio(), _make_context())
    buys = [i for i in intents if i.side == "buy"]
    # AAA still bought despite negative why-stock catalyst; BBB & CCC ignored
    assert [b.symbol for b in buys] == ["AAA"]
    assert "why_stock" not in buys[0].feeds_used
    assert "alpha_on_tap" not in buys[0].feeds_used
    assert buys[0].indicators["smart_money_hit"] is False
    assert buys[0].indicators["why_catalyst"] is None


def test_quant_on_tap_why_isolated_to_why_stock() -> None:
    strat = QuantOnTapWhyStrategy(params={"enabled": True})
    market_data = {"SPY": _bars(500.0), "QQQ": _bars(450.0), "AAA": _bars(100.0), "BBB": _bars(100.0), "CCC": _bars(100.0)}
    intents = strat.generate_signals("2026-07-30", market_data, _portfolio(), _make_context())
    buys = [i for i in intents if i.side == "buy"]
    assert [b.symbol for b in buys] == ["BBB"]
    assert "why_stock" in buys[0].feeds_used
    assert "stock_api" not in buys[0].feeds_used
    assert "alpha_on_tap" not in buys[0].feeds_used


def test_quant_alpha_isolated_to_smart_money() -> None:
    strat = QuantAlphaStrategy(params={"enabled": True})
    market_data = {
        "SPY": _bars(500.0),
        "QQQ": _bars(450.0),
        "AAA": _bars(100.0),
        "BBB": _bars(100.0),
        "CCC": _bars(100.0),
        "DDD": _bars(100.0),
    }
    intents = strat.generate_signals("2026-07-30", market_data, _portfolio(), _make_context())
    buys = [i for i in intents if i.side == "buy"]
    bought = [b.symbol for b in buys]
    assert "CCC" in bought
    assert "AAA" in bought
    assert "BBB" not in bought  # why_stock only
    assert "DDD" not in bought  # net selling excluded
    for b in buys:
        assert "alpha_on_tap" in b.feeds_used
        assert "stock_api" not in b.feeds_used
        assert "why_stock" not in b.feeds_used


def test_split_strategies_exit_immediately_on_source_drop_even_above_sma20() -> None:
    from trading_algorithms.models import Position

    # Price is trending UP (100 -> above SMA20), yet dropped from source feed -> MUST sell immediately!
    market_data = {
        "SPY": _bars(500.0),
        "QQQ": _bars(450.0),
        "GONE_TP": _bars(100.0),
        "GONE_WHY": _bars(100.0),
        "GONE_SM": _bars(100.0),
        "AAA": _bars(100.0),
    }
    pf = PortfolioState(
        as_of="2026-07-30",
        cash_usd=5000.0,
        buying_power_usd=5000.0,
        holdings_value_usd=3000.0,
        total_equity_usd=8000.0,
        positions={
            "GONE_TP": Position("GONE_TP", "NY", 10.0, 10.0, 99.0, 101.0, 1010.0, 20.0, owner_strategy_id="quant_on_tap"),
            "GONE_WHY": Position("GONE_WHY", "NY", 10.0, 10.0, 99.0, 101.0, 1010.0, 20.0, owner_strategy_id="quant_on_tap_why"),
            "GONE_SM": Position("GONE_SM", "NY", 10.0, 10.0, 99.0, 101.0, 1010.0, 20.0, owner_strategy_id="quant_alpha"),
        },
    )
    ctx = _make_context()
    ctx.live_quotes.update({"GONE_TP": 101.0, "GONE_WHY": 101.0, "GONE_SM": 101.0})

    sells_tp = [i for i in QuantOnTapStrategy(params={"enabled": False}).generate_signals("2026-07-30", market_data, pf, ctx) if i.side == "sell"]
    assert len(sells_tp) == 1 and sells_tp[0].symbol == "GONE_TP"
    assert "dropped_from_top_picks" in sells_tp[0].rationale_summary

    sells_why = [i for i in QuantOnTapWhyStrategy(params={"enabled": False}).generate_signals("2026-07-30", market_data, pf, ctx) if i.side == "sell"]
    assert len(sells_why) == 1 and sells_why[0].symbol == "GONE_WHY"
    assert "dropped_from_why_catalyst" in sells_why[0].rationale_summary

    sells_sm = [i for i in QuantAlphaStrategy(params={"enabled": False}).generate_signals("2026-07-30", market_data, pf, ctx) if i.side == "sell"]
    assert len(sells_sm) == 1 and sells_sm[0].symbol == "GONE_SM"
    assert "dropped_from_smart_money" in sells_sm[0].rationale_summary

    # Offline/empty feed must NOT panic-sell
    empty_ctx = MarketContext(fetched_at="2026-07-30T15:00:00+00:00", execution_mode="backtest")
    assert QuantOnTapStrategy(params={"enabled": False}).generate_signals("2026-07-30", market_data, pf, empty_ctx) == []


def test_gics_sector_coverage_and_dynamic_registration_preserves_curated_overrides() -> None:
    from trading_algorithms.universe import (
        DYNAMIC_TICKER_GICS_SECTOR_MAP,
        get_gics_sector,
        normalize_gics_sector_code,
        register_dynamic_gics_sectors,
    )

    # All previously unmapped held / active tickers now resolve to official GICS 11 SPDR ETFs
    expected = {
        "ANT": "XLK",
        "APO": "XLF",
        "APP": "XLK",
        "AXON": "XLI",
        "BB": "XLK",
        "BR": "XLI",
        "CEG": "XLU",
        "COHR": "XLK",
        "COST": "XLP",
        "CRDO": "XLK",
        "IONQ": "XLK",
        "PCG": "XLU",
        "VST": "XLU",
        "WDC": "XLK",
    }
    for sym, sec in expected.items():
        assert get_gics_sector(sym) == sec, f"{sym} expected {sec}, got {get_gics_sector(sym)}"

    assert normalize_gics_sector_code("Technology") == "XLK"
    assert normalize_gics_sector_code("Financial Services") == "XLF"
    assert normalize_gics_sector_code("Consumer Cyclical") == "XLY"
    assert normalize_gics_sector_code("Consumer Defensive") == "XLP"
    assert normalize_gics_sector_code("Basic Materials") == "XLB"

    # Dynamic registration maps brand-new tickers while strictly preserving curated overrides
    saved_dyn = dict(DYNAMIC_TICKER_GICS_SECTOR_MAP)
    try:
        added = register_dynamic_gics_sectors(
            {
                "ZZNEWTECH": "Technology",
                "BR": "Technology",           # Curated XLI must win!
                "APP": "Communication Services",  # Curated XLK must win!
                "COST": "Consumer Cyclical",  # Curated XLP must win!
            }
        )
        assert added == 1
        assert get_gics_sector("ZZNEWTECH") == "XLK"
        assert get_gics_sector("BR") == "XLI"
        assert get_gics_sector("APP") == "XLK"
        assert get_gics_sector("COST") == "XLP"
    finally:
        DYNAMIC_TICKER_GICS_SECTOR_MAP.clear()
        DYNAMIC_TICKER_GICS_SECTOR_MAP.update(saved_dyn)


def test_quant_split_2pos_50pct_dust_slot_floor_and_no_double_regime_discount() -> None:
    from trading_algorithms.models import Position
    from trading_algorithms.portfolio_risk import PortfolioCoordinator, StrategySlot

    for cls in (QuantOnTapStrategy, QuantOnTapWhyStrategy, QuantAlphaStrategy):
        assert cls.default_params["max_positions"] == 0
        assert cls.default_params["position_size_pct"] == 0.50
        assert cls.default_params["min_slot_ratio"] == 0.30

    # On a $15,000 account, 5% sleeve = $750 -> min_slot_ratio 0.30 = $225 floor.
    # If buying power is only $80, quant_on_tap_why must NOT open an $80 dust micro-position!
    dust_pf = PortfolioState(
        as_of="2026-07-30",
        cash_usd=80.0,
        buying_power_usd=80.0,
        holdings_value_usd=14_920.0,
        total_equity_usd=15_000.0,
        positions={},
    )
    strat_why = QuantOnTapWhyStrategy(params={"enabled": True, "capital_allocation_pct": 0.05})
    ctx = _make_context()
    ctx.live_quotes["BBB"] = 35.0
    market_data = {"SPY": _bars(500.0), "QQQ": _bars(450.0), "BBB": _bars(35.0)}
    assert strat_why.generate_signals("2026-07-30", market_data, dust_pf, ctx) == []

    # PortfolioCoordinator must NOT resize an external_quant order down to a $70 leftover crumb when 5% sleeve is nearly full
    almost_full_pf = PortfolioState(
        as_of="2026-07-30",
        cash_usd=5000.0,
        buying_power_usd=5000.0,
        holdings_value_usd=10_000.0,
        total_equity_usd=15_000.0,  # 5% sleeve = $750; $670 already used -> only $80 room left (< $225 floor)
        positions={
            "HELD1": Position("HELD1", "NY", 10.0, 10.0, 67.0, 67.0, 670.0, 0.0, owner_strategy_id="quant_on_tap_why"),
        },
    )
    coord = PortfolioCoordinator(
        [StrategySlot(QuantOnTapWhyStrategy(params={"enabled": True, "max_positions": 2}), enabled=True, priority=18, capital_allocation_pct=0.05)],
        capital_pool_mode="shared_pool",
    )
    accepted, rep = coord.coordinate_with_report("2026-07-30", market_data, almost_full_pf, context=ctx)
    assert [a for a in accepted if a.side == "buy"] == []
    assert any(r["symbol"] == "BBB" and r["reason"] == "STRATEGY_CAPITAL_CAP" for r in rep.rejected_intents)

    # With max_positions=0 (unbounded count), strategy itself skips leftover $80 crumb (< $225 floor),
    # YET if 3 small legacy positions only use $400 of the $750 sleeve ($350 room >= $225 floor),
    # it CAN deploy the remaining $350 without being artificially blocked by a 2-stock count cap!
    coord_unbounded_full = PortfolioCoordinator(
        [StrategySlot(QuantOnTapWhyStrategy(params={"enabled": True, "max_positions": 0}), enabled=True, priority=18, capital_allocation_pct=0.05)],
        capital_pool_mode="shared_pool",
    )
    acc_uf, _ = coord_unbounded_full.coordinate_with_report("2026-07-30", market_data, almost_full_pf, context=ctx)
    assert [a for a in acc_uf if a.side == "buy"] == []

    three_small_pf = PortfolioState(
        as_of="2026-07-30",
        cash_usd=5000.0,
        buying_power_usd=5000.0,
        holdings_value_usd=10_000.0,
        total_equity_usd=15_000.0,  # 5% sleeve = $750; 3 small lots use $400 -> $350 room (>= $225 floor)
        positions={
            "H1": Position("H1", "NY", 2.0, 2.0, 50.0, 50.0, 100.0, 0.0, owner_strategy_id="quant_on_tap_why"),
            "H2": Position("H2", "NY", 4.0, 4.0, 50.0, 50.0, 200.0, 0.0, owner_strategy_id="quant_on_tap_why"),
            "H3": Position("H3", "NY", 2.0, 2.0, 50.0, 50.0, 100.0, 0.0, owner_strategy_id="quant_on_tap_why"),
        },
    )
    ctx_3 = _make_context()
    ctx_3.why_stock_by_ticker.update(
        {
            "H1": {"trigger_score": 120.0, "confidence": "high", "direction": "up", "headline": "h1"},
            "H2": {"trigger_score": 120.0, "confidence": "high", "direction": "up", "headline": "h2"},
            "H3": {"trigger_score": 120.0, "confidence": "high", "direction": "up", "headline": "h3"},
        }
    )
    ctx_3.live_quotes.update({"BBB": 35.0, "H1": 50.0, "H2": 50.0, "H3": 50.0})
    md_3 = {**market_data, "H1": _bars(50.0), "H2": _bars(50.0), "H3": _bars(50.0)}
    acc_3, _ = coord_unbounded_full.coordinate_with_report("2026-07-30", md_3, three_small_pf, context=ctx_3)
    buys_3 = [a for a in acc_3 if a.side == "buy"]
    assert len(buys_3) == 1 and buys_3[0].symbol == "BBB"
    assert 225.0 <= (buys_3[0].qty * 35.0) <= 350.0 + 1e-6


def test_event_driven_momentum_blocks_extended_hours_and_exhausted_spikes_by_default() -> None:
    from trading_algorithms.models import AccountRiskState, LiveQuote, Position
    from trading_algorithms.strategies.event_driven_momentum import EventDrivenMomentumStrategy

    bars = _bars(100.0, n=30)
    spy = _bars(500.0, n=30)
    as_of = bars[-1].date
    strat = EventDrivenMomentumStrategy(params={"enabled": True, "capital_allocation_pct": 0.10})
    assert strat.params["allow_extended_entries"] is False
    assert strat.params["max_price_reaction_pct"] == 10.0

    pf = PortfolioState(
        as_of=as_of,
        cash_usd=10_000.0,
        buying_power_usd=10_000.0,
        holdings_value_usd=1_000.0,
        total_equity_usd=11_000.0,
        positions={
            "WINR": Position("WINR", "OQ", 10.0, 10.0, 100.0, 111.0, 1110.0, 110.0, owner_strategy_id="event_driven_momentum"),
        },
        account_risk=AccountRiskState(),
    )
    # In live after_market: new BUY is blocked, while risk-reducing take-profit SELL (+11% >= +10% TP) STILL fires!
    ctx_after = MarketContext(
        fetched_at=f"{as_of}T22:30:00+00:00",
        execution_mode="live",
        market_session={"session": "after_market", "is_open_extended": True, "is_open_regular": False},
        live_quotes={"NVDA": 105.0, "WINR": 111.0},
        live_quote_details={
            "NVDA": LiveQuote("NVDA", 105.0, prev_close=100.0, vwap=103.0, volume=3_000_000.0, as_of=f"{as_of}T22:30:00+00:00"),
            "WINR": LiveQuote("WINR", 111.0, prev_close=100.0, vwap=108.0, volume=2_000_000.0, as_of=f"{as_of}T22:30:00+00:00"),
        },
        news_events=[
            {"symbol": "NVDA", "event_type": "large_contract", "importance": 0.9, "credibility": 0.9, "novelty": 0.9, "relevance": 0.9, "sentiment": 0.85, "published_at": f"{as_of}T21:30:00+00:00"},
        ],
    )
    after_intents = strat.generate_signals(as_of, {"NVDA": bars, "WINR": bars, "SPY": spy}, pf, context=ctx_after)
    assert [i.symbol for i in after_intents if i.side == "buy"] == []
    assert [i.symbol for i in after_intents if i.side == "sell"] == ["WINR"]
    assert "event_take_profit" in after_intents[0].rationale_summary


def test_rs_rotation_unbounded_entry_top_n_zero_scales_beyond_five_leaders() -> None:
    from trading_algorithms.config_schema import validate_strategy_config
    from trading_algorithms.strategies.relative_strength_rotation import RelativeStrengthRotationStrategy

    val = validate_strategy_config({"entry_top_n": 0, "exit_rank_threshold": 12}, strategy_id="relative_strength_rotation")
    assert val.valid, val.errors

    syms = ["NVDA", "AVGO", "META", "PLTR", "MSFT", "AMZN", "GOOGL", "AAPL"]
    md = {"SPY": _bars(500.0, n=65)}
    for idx, sym in enumerate(syms):
        # Create upward trending bars so RS > 0 and above SMA20
        base = 80.0 + idx * 5.0
        md[sym] = [
            OHLCVBar(
                date=b.date,
                open=round(base + i * 0.9, 2),
                high=round(base + i * 0.9 + 1.0, 2),
                low=round(base + i * 0.9 - 0.5, 2),
                close=round(base + i * 0.9, 2),
                volume=3_000_000.0,
            )
            for i, b in enumerate(md["SPY"])
        ]
    as_of = md["SPY"][-1].date
    pf = PortfolioState(
        as_of=as_of,
        cash_usd=20_000.0,
        buying_power_usd=20_000.0,
        holdings_value_usd=0.0,
        total_equity_usd=20_000.0,
    )
    rs = RelativeStrengthRotationStrategy(
        params={
            "enabled": True,
            "universe": syms,
            "entry_top_n": 0,
            "exit_rank_threshold": 12,
            "position_size_pct": 0.12,
            "min_slot_usd": 600.0,
            "capital_allocation_pct": 1.0,
        }
    )
    buys = [i for i in rs.generate_signals(as_of, md, pf) if i.side == "buy"]
    # Unbounded entry_top_n=0 allows > 6 qualifying leaders when capital & min_slot_usd permit
    assert len(buys) >= 7



