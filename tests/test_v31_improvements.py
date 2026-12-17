"""Comprehensive tests for Trading Algorithms v3.1 (P0 safety, P1 portfolio risk/config, P2 event backtest)."""

from __future__ import annotations

import datetime as dt
import pytest

from trading_algorithms import (
    AccountRiskState,
    EventBacktestConfig,
    IntradayBar,
    IntradayMarketReactiveStrategy,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    PendingOrder,
    PortfolioCoordinator,
    PortfolioState,
    Position,
    StrategySlot,
    apply_regime_hysteresis,
    compute_portfolio_risk_snapshot,
    compute_rvol,
    export_config_schema,
    run_event_intraday_backtest,
    validate_strategy_config,
)
from trading_algorithms.evaluation import run_full_v2_vs_v3_evaluation
from trading_algorithms.universe import LEVERAGED_ETF_META, get_leverage_factor


def _bars(start_price: float, n: int = 30, step: float = 0.5, volume: float = 2_000_000.0) -> list[OHLCVBar]:
    out: list[OHLCVBar] = []
    d = dt.date(2026, 5, 1)
    for i in range(n):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        px = start_price + i * step
        out.append(OHLCVBar(date=d.isoformat(), open=px - 0.2, high=px + 0.5, low=px - 0.5, close=px, volume=volume))
        d += dt.timedelta(days=1)
    return out


class TestP0SafetyHardening:
    def test_live_mode_blocks_buys_when_live_quotes_missing_no_bypass(self) -> None:
        strat = IntradayMarketReactiveStrategy(params={"universe": ["NVDA"]})
        md = {"SPY": _bars(500.0), "QQQ": _bars(450.0), "NVDA": _bars(130.0)}
        as_of = md["SPY"][-1].date
        pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        # Live mode with empty live_quotes -> must NOT bypass strict_live_quotes!
        ctx = MarketContext(fetched_at=f"{as_of}T15:00:00Z", execution_mode="live")
        intents = strat.generate_signals(as_of, md, pf, context=ctx)
        assert [it for it in intents if it.side == "buy"] == []

    def test_strict_ownership_protects_unknown_positions_in_live_mode(self) -> None:
        strat = IntradayMarketReactiveStrategy()
        md = {"SPY": _bars(500.0), "NVDA": _bars(130.0)}
        as_of = md["NVDA"][-1].date
        pos = Position(
            symbol="NVDA", exchange="OQ", qty=10, sellable_qty=10, avg_price=150.0,
            current_price=130.0, market_value_usd=1300.0, unrealized_pnl_usd=-200.0,
            owner_strategy_id=None,  # unknown/manual ownership
        )
        pf = PortfolioState(as_of=as_of, cash_usd=5000.0, buying_power_usd=5000.0, holdings_value_usd=1300.0, total_equity_usd=6300.0, positions={"NVDA": pos})
        ctx = MarketContext(
            fetched_at=f"{as_of}T15:00:00Z",
            execution_mode="live",
            live_quote_details={"NVDA": LiveQuote("NVDA", 130.0, prev_close=150.0, as_of=f"{as_of}T15:00:00Z")},
        )
        assert strat.generate_signals(as_of, md, pf, context=ctx) == []

    def test_empty_liquidity_pool_does_not_revert_to_raw_pool(self) -> None:
        # Illiquid penny stock fails min_avg_dollar_volume_usd -> candidates_pool must stay empty
        strat = IntradayMarketReactiveStrategy(
            params={"universe": ["TINY"], "include_top_picks": False, "allow_sector_etf_fallback": False, "min_avg_dollar_volume_usd": 50_000_000.0}
        )
        md = {"SPY": _bars(500.0), "QQQ": _bars(450.0), "IWM": _bars(200.0), "TINY": _bars(15.0, volume=1000.0)}
        as_of = md["SPY"][-1].date
        pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        ctx = MarketContext(
            fetched_at=f"{as_of}T15:00:00Z",
            execution_mode="backtest",
            live_quote_details={
                "SPY": LiveQuote("SPY", 520.0, prev_close=514.0, open_price=515.0, as_of=f"{as_of}T15:00:00Z"),
                "QQQ": LiveQuote("QQQ", 470.0, prev_close=464.0, open_price=465.0, as_of=f"{as_of}T15:00:00Z"),
                "TINY": LiveQuote("TINY", 32.0, prev_close=29.5, open_price=30.0, as_of=f"{as_of}T15:00:00Z"),
            },
        )
        assert [it for it in strat.generate_signals(as_of, md, pf, context=ctx) if it.side == "buy"] == []

    def test_partial_exchange_volume_never_mixed_with_consolidated_adv(self) -> None:
        bars = _bars(100.0, volume=10_000_000.0)
        q_partial = LiveQuote("AAPL", 115.0, volume=250_000.0, source="alpaca_iex", volume_scope="partial_exchange")
        assert compute_rvol(q_partial, bars) is None

    def test_daily_pnl_accounts_for_cash_flows_and_pending_orders_reduce_bp(self) -> None:
        acct = AccountRiskState(prev_day_equity_usd=10000.0, net_cash_flow_usd=2000.0)
        # Equity rose from 10k to 11.8k, but +2k was a deposit -> actual daily PnL is -2.0%
        assert acct.compute_daily_pnl_pct(current_equity_usd=11800.0) == pytest.approx(-2.0)

        po = PendingOrder(order_id="o1", symbol="NVDA", side="buy", qty=10, filled_qty=4, limit_price=100.0, status="partial")
        assert po.remaining_qty == pytest.approx(6.0)
        pf = PortfolioState(as_of="2026-06-15", cash_usd=1000.0, buying_power_usd=1000.0, holdings_value_usd=0.0, total_equity_usd=1000.0, pending_orders=[po])
        assert pf.effective_available_buying_power_usd() == pytest.approx(400.0)


class TestP1PortfolioRiskConfigAndLeveragedETF:
    def test_portfolio_risk_snapshot_includes_leverage_and_pending_buys(self) -> None:
        assert get_leverage_factor("SOXL") == pytest.approx(3.0)
        assert LEVERAGED_ETF_META["QLD"]["leverage"] == pytest.approx(2.0)
        pos = Position("SOXL", "AX", qty=10, sellable_qty=10, avg_price=50.0, current_price=50.0, market_value_usd=500.0, unrealized_pnl_usd=0.0, initial_stop_loss=48.0)
        po = PendingOrder("p1", "TQQQ", "buy", qty=10, limit_price=50.0, stop_loss=48.0, status="open")
        pf = PortfolioState(as_of="2026-06-15", cash_usd=9000.0, buying_power_usd=9000.0, holdings_value_usd=500.0, total_equity_usd=10000.0, positions={"SOXL": pos}, pending_orders=[po])
        snap = compute_portfolio_risk_snapshot(pf)
        assert snap.leveraged_exposure_usd == pytest.approx(1000.0)
        assert snap.leveraged_exposure_pct == pytest.approx(10.0)
        # 3x SOXL ($1500) + 3x TQQQ ($1500) = $3000 effective XLK exposure
        assert snap.sector_exposure_usd["XLK"] == pytest.approx(3000.0)
        assert snap.open_stop_risk_usd == pytest.approx(40.0)

    def test_disabled_strategy_blocks_new_buys_but_preserves_risk_reducing_exits(self) -> None:
        strat = IntradayMarketReactiveStrategy(params={"enabled": False})
        md = {"SPY": _bars(500.0), "NVDA": _bars(130.0)}
        as_of = md["NVDA"][-1].date
        pos = Position("NVDA", "OQ", qty=5, sellable_qty=5, avg_price=140.0, current_price=130.0, market_value_usd=650.0, unrealized_pnl_usd=-50.0, owner_strategy_id=strat.strategy_id)
        pf = PortfolioState(as_of=as_of, cash_usd=5000.0, buying_power_usd=5000.0, holdings_value_usd=650.0, total_equity_usd=5650.0, positions={"NVDA": pos})
        ctx = MarketContext(fetched_at=f"{as_of}T15:00:00Z", execution_mode="live", live_quote_details={
            "SPY": LiveQuote("SPY", 515.0, prev_close=514.0, as_of=f"{as_of}T15:00:00Z"),
            "NVDA": LiveQuote("NVDA", 130.0, prev_close=140.0, as_of=f"{as_of}T15:00:00Z"),
        })
        coord = PortfolioCoordinator([StrategySlot(strategy=strat, enabled=False)])
        intents = coord.generate_coordinated_signals(as_of, md, pf, context=ctx)
        assert any(it.side == "sell" and it.symbol == "NVDA" for it in intents)
        assert all(it.side == "sell" for it in intents)

    def test_quote_degraded_holding_emits_risk_alert(self) -> None:
        strat = IntradayMarketReactiveStrategy()
        md = {"SPY": _bars(500.0), "SOXL": _bars(50.0)}
        as_of = md["SOXL"][-1].date
        pos = Position("SOXL", "AX", qty=5, sellable_qty=5, avg_price=50.0, current_price=50.0, market_value_usd=250.0, unrealized_pnl_usd=0.0, owner_strategy_id=strat.strategy_id)
        pf = PortfolioState(as_of=as_of, cash_usd=5000.0, buying_power_usd=5000.0, holdings_value_usd=250.0, total_equity_usd=5250.0, positions={"SOXL": pos})
        ctx = MarketContext(fetched_at=f"{as_of}T15:00:00Z", execution_mode="live")  # Missing SOXL quote!
        strat.generate_signals(as_of, md, pf, context=ctx)
        assert any(a["type"] == "QUOTE_FAILURE_HOLDING_EXPOSED" and a["symbol"] == "SOXL" for a in ctx.risk_alerts)

    def test_hysteresis_requires_distinct_timestamps_and_elapsed_time(self) -> None:
        hist = [
            {"regime": "RISK_OFF_DEFENSIVE", "raw_regime": "RISK_ON_TREND", "as_of": "2026-06-15T14:00:00Z"},
        ]
        # Same timestamp -> duplicate reading does NOT upgrade
        eff, applied = apply_regime_hysteresis("RISK_ON_TREND", hist, upgrade_persistence=2, now_utc="2026-06-15T14:00:00Z", min_upgrade_elapsed_seconds=300.0)
        assert eff == "RISK_OFF_DEFENSIVE" and applied is True
        # Distinct timestamp but only 60s elapsed (< 300s) -> does NOT upgrade
        eff2, applied2 = apply_regime_hysteresis("RISK_ON_TREND", hist, upgrade_persistence=2, now_utc="2026-06-15T14:01:00Z", min_upgrade_elapsed_seconds=300.0)
        assert eff2 == "RISK_OFF_DEFENSIVE" and applied2 is True
        # Distinct timestamp + 360s elapsed (>= 300s) -> upgrades!
        eff3, applied3 = apply_regime_hysteresis("RISK_ON_TREND", hist, upgrade_persistence=2, now_utc="2026-06-15T14:06:00Z", min_upgrade_elapsed_seconds=300.0)
        assert eff3 == "RISK_ON_TREND" and applied3 is False

    def test_config_schema_validates_policy_and_blocks_safety_guard_bypass(self) -> None:
        schema = export_config_schema()
        assert schema["schema_version"] == "3.1.0"
        assert len(schema["safety_guards"]) >= 4
        assert len(schema["policy_fields"]) >= 20

        ok = validate_strategy_config({"leveraged_sleeve_target_pct": 0.12, "max_leveraged_exposure_pct": 0.15}, execution_mode="live")
        assert ok.valid is True
        assert len(ok.config_hash) == 16

        bad = validate_strategy_config({"strict_live_quotes_in_live": False}, execution_mode="live")
        assert bad.valid is False
        assert any("SAFETY_GUARD_IMMUTABLE" in e for e in bad.errors)


class TestP2EventBacktestAndSyntheticLabeling:
    def test_event_backtest_executes_next_bar_with_costs_and_synthetic_labeled(self) -> None:
        strat = IntradayMarketReactiveStrategy(params={"universe": ["NVDA"], "use_dynamic_universe": False, "include_top_picks": False})
        daily = {"SPY": _bars(500.0), "QQQ": _bars(450.0), "IWM": _bars(200.0), "NVDA": _bars(130.0)}
        d_str = "2026-06-15"
        intraday = {
            f"{d_str}T14:00:00Z": {
                "SPY": IntradayBar("SPY", f"{d_str}T14:00:00Z", d_str, 514.0, 516.0, 513.5, 515.5, 1_000_000, vwap=514.8, bid=515.4, ask=515.6, prev_close=512.0),
                "QQQ": IntradayBar("QQQ", f"{d_str}T14:00:00Z", d_str, 464.0, 467.0, 463.5, 466.5, 1_000_000, vwap=465.5, bid=466.4, ask=466.6, prev_close=462.0),
                "IWM": IntradayBar("IWM", f"{d_str}T14:00:00Z", d_str, 214.0, 216.0, 213.5, 215.5, 500_000, vwap=214.8, bid=215.4, ask=215.6, prev_close=213.0),
                "NVDA": IntradayBar("NVDA", f"{d_str}T14:00:00Z", d_str, 146.0, 148.5, 145.5, 148.0, 3_000_000, vwap=147.0, bid=147.9, ask=148.1, prev_close=144.0),
            },
            f"{d_str}T14:05:00Z": {
                "SPY": IntradayBar("SPY", f"{d_str}T14:05:00Z", d_str, 515.6, 516.5, 515.0, 516.0, 1_000_000, vwap=515.2, bid=515.9, ask=516.1, prev_close=512.0),
                "QQQ": IntradayBar("QQQ", f"{d_str}T14:05:00Z", d_str, 466.6, 467.5, 466.0, 467.0, 1_000_000, vwap=466.0, bid=466.9, ask=467.1, prev_close=462.0),
                "IWM": IntradayBar("IWM", f"{d_str}T14:05:00Z", d_str, 215.6, 216.5, 215.0, 216.0, 500_000, vwap=215.2, bid=215.9, ask=216.1, prev_close=213.0),
                "NVDA": IntradayBar("NVDA", f"{d_str}T14:05:00Z", d_str, 148.2, 149.5, 148.0, 149.0, 3_000_000, vwap=147.5, bid=148.9, ask=149.1, prev_close=144.0),
            },
        }
        res = run_event_intraday_backtest(
            strat,
            intraday_bars_by_ts=intraday,
            daily_history=daily,
            config=EventBacktestConfig(initial_capital_usd=10000.0, fee_bps=4.0, spread_bps=4.0, slippage_bps=3.0),
        )
        assert res.final_equity_usd > 0
        assert len(res.daily_equity_curve) == 2

        synth = run_full_v2_vs_v3_evaluation(n_days=20, warmup_days=30, seed=7)
        assert synth["evaluation_kind"] == "synthetic_stress_test"
        assert "cash_baseline" in synth["regimes"]["uptrend"]
        assert "v3_1_full" in synth["regimes"]["uptrend"]
