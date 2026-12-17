"""Comprehensive tests for Multi-Strategy v3.1 architecture & all 5 strategies."""

from __future__ import annotations

import datetime as dt
import pytest

from trading_algorithms import (
    AccountRiskState,
    ETFDualMomentumStrategy,
    FeedStatus,
    IntradayMarketReactiveStrategy,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    OnTapQuantPicksStrategy,
    OrderIntent,
    PendingOrder,
    PortfolioCoordinator,
    PortfolioState,
    Position,
    StrategySlot,
    SwingTrendFollowingStrategy,
    TargetRebalanceStrategy,
    compute_return_correlation,
    export_config_schema,
    validate_multi_strategy_config,
)
from trading_algorithms.evaluation import run_multi_strategy_evaluation
from trading_algorithms.strategies.base import BaseStrategy


def _make_bars(
    start_price: float,
    n: int = 80,
    step: float = 0.25,
    *,
    start_date: str = "2026-01-02",
    volume: float = 1_000_000.0,
) -> list[OHLCVBar]:
    out: list[OHLCVBar] = []
    d = dt.date.fromisoformat(start_date)
    for i in range(n):
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        px = max(1.0, start_price + i * step)
        out.append(
            OHLCVBar(
                date=d.isoformat(),
                open=px - 0.15,
                high=px + 0.35,
                low=px - 0.35,
                close=px,
                volume=volume,
            )
        )
        d += dt.timedelta(days=1)
    return out


class _StubStrategy(BaseStrategy):
    def __init__(self, sid: str, intents: list[OrderIntent]) -> None:
        super().__init__()
        self.strategy_id = sid
        self._intents = intents

    def generate_signals(self, as_of, market_data, portfolio, context=None):
        return list(self._intents)


class TestCommonMultiStrategyArchitecture:
    def test_conflict_resolution_dedup_allocation_and_risk_budget(self) -> None:
        as_of = "2026-06-15"
        pf = PortfolioState(
            as_of=as_of,
            cash_usd=10000.0,
            buying_power_usd=10000.0,
            holdings_value_usd=0.0,
            total_equity_usd=10000.0,
        )
        # Strat A (priority 10) sells NVDA and buys AAPL ($2000, risk $100 = 1.0%)
        # Strat B (priority 20) tries to buy NVDA (conflicts with SELL), AAPL (duplicate BUY), and MSFT ($2500 > 20% cap)
        sell_nvda = OrderIntent("strat_a", "NVDA", "OQ", "sell", 5, "01", 120.0, is_risk_reducing=True)
        buy_aapl_a = OrderIntent("strat_a", "AAPL", "OQ", "buy", 10, "01", 200.0, indicators={"stop_loss": 190.0})
        buy_nvda_b = OrderIntent("strat_b", "NVDA", "OQ", "buy", 5, "01", 120.0, indicators={"stop_loss": 115.0})
        buy_aapl_b = OrderIntent("strat_b", "AAPL", "OQ", "buy", 5, "01", 200.0, indicators={"stop_loss": 190.0})
        buy_msft_b = OrderIntent("strat_b", "MSFT", "OQ", "buy", 10, "01", 250.0, indicators={"stop_loss": 240.0})

        coord = PortfolioCoordinator(
            [
                StrategySlot(_StubStrategy("strat_a", [sell_nvda, buy_aapl_a]), enabled=True, priority=10, capital_allocation_pct=0.35, risk_budget_pct=1.5),
                StrategySlot(_StubStrategy("strat_b", [buy_nvda_b, buy_aapl_b, buy_msft_b]), enabled=True, priority=20, capital_allocation_pct=0.20, risk_budget_pct=1.0),
            ],
            max_portfolio_open_risk_pct=4.0,
        )
        intents, report = coord.coordinate_with_report(as_of, {}, pf)

        assert [it.symbol for it in report.accepted_sells] == ["NVDA"]
        assert [it.symbol for it in report.accepted_buys] == ["AAPL"]
        reasons = {r["symbol"]: r["reason"] for r in report.rejected_intents}
        assert reasons["NVDA"] == "CONFLICT_WITH_SELL_SIGNAL"
        assert reasons["AAPL"] == "DUPLICATE_CROSS_STRATEGY_BUY"
        assert reasons["MSFT"] == "STRATEGY_CAPITAL_CAP"
        assert len(intents) == 2

    def test_correlation_concentration_cap_blocks_highly_correlated_buy(self) -> None:
        # Build two perfectly correlated series with varying daily returns
        bars_a: list[OHLCVBar] = []
        bars_b: list[OHLCVBar] = []
        d = dt.date(2026, 3, 2)
        px_a, px_b = 100.0, 200.0
        rets = [0.01, -0.015, 0.02, 0.005, -0.01, 0.018, -0.008, 0.012, -0.02, 0.015] * 4
        for r in rets:
            while d.weekday() >= 5:
                d += dt.timedelta(days=1)
            px_a *= 1.0 + r
            px_b *= 1.0 + r
            bars_a.append(OHLCVBar(d.isoformat(), px_a, px_a + 1, px_a - 1, px_a, 1_000_000))
            bars_b.append(OHLCVBar(d.isoformat(), px_b, px_b + 1, px_b - 1, px_b, 1_000_000))
            d += dt.timedelta(days=1)

        as_of = bars_a[-1].date
        corr = compute_return_correlation(bars_a, bars_b, as_of, lookback=30)
        assert corr is not None and corr > 0.99

        pos_a = Position("AAA", "OQ", 30, 30, 100.0, 100.0, 3000.0, 0.0, owner_strategy_id="strat_a")
        pf = PortfolioState(as_of=as_of, cash_usd=7000.0, buying_power_usd=7000.0, holdings_value_usd=3000.0, total_equity_usd=10000.0, positions={"AAA": pos_a})
        buy_b = OrderIntent("strat_a", "BBB", "OQ", "buy", 10, "01", 200.0, indicators={"stop_loss": 195.0})
        coord = PortfolioCoordinator(
            [StrategySlot(_StubStrategy("strat_a", [buy_b]), enabled=True, priority=10, capital_allocation_pct=1.0)],
            max_correlated_exposure_pct=0.40,
            correlation_threshold=0.80,
        )
        _intents, report = coord.coordinate_with_report(as_of, {"AAA": bars_a, "BBB": bars_b}, pf)
        assert report.accepted_buys == []
        assert any(r["reason"] == "CORRELATION_CONCENTRATION_CAP" for r in report.rejected_intents)

    def test_multi_strategy_config_schema_covers_all_5_strategies(self) -> None:
        schema = export_config_schema()
        expected = {
            "intraday_market_reactive",
            "ontap_quant_picks",
            "swing_trend_following",
            "etf_dual_momentum",
            "target_rebalance",
        }
        assert expected <= set(schema["strategies"].keys())

        ok = validate_multi_strategy_config(
            {
                "intraday_market_reactive": {"enabled": True, "capital_allocation_pct": 0.35},
                "ontap_quant_picks": {"enabled": True, "capital_allocation_pct": 0.25},
                "swing_trend_following": {"enabled": True, "capital_allocation_pct": 0.20},
                "etf_dual_momentum": {"enabled": True, "capital_allocation_pct": 0.15},
                "target_rebalance": {"enabled": True, "capital_allocation_pct": 0.05},
            },
            execution_mode="live",
        )
        assert ok.valid is True

        over = validate_multi_strategy_config(
            {
                "intraday_market_reactive": {"enabled": True, "capital_allocation_pct": 0.60},
                "ontap_quant_picks": {"enabled": True, "capital_allocation_pct": 0.60},
            },
            execution_mode="live",
        )
        assert over.valid is False
        assert any("CROSS_STRATEGY" in e for e in over.errors)


class TestPerStrategyImprovements:
    def test_ontap_quant_picks_never_widens_stop_and_applies_net_rrr(self) -> None:
        bars = _make_bars(100.0, n=30, step=0.2)
        as_of = bars[-1].date
        # Existing position has initial_stop_loss = 97.0; Stock on Tap lowers recommended stop to 85.0
        # Live price is 96.5 -> must still trigger stop_loss because 96.5 <= 97.0!
        pos = Position(
            symbol="NVDA", exchange="OQ", qty=10, sellable_qty=10, avg_price=100.0,
            current_price=96.5, market_value_usd=965.0, unrealized_pnl_usd=-35.0,
            owner_strategy_id="ontap_quant_picks", initial_stop_loss=97.0,
        )
        pf = PortfolioState(as_of=as_of, cash_usd=9000.0, buying_power_usd=9000.0, holdings_value_usd=965.0, total_equity_usd=9965.0, positions={"NVDA": pos})
        ctx = MarketContext(
            fetched_at=f"{as_of}T15:00:00Z",
            execution_mode="live",
            live_quotes={"NVDA": 96.5, "AAPL": 100.0},
            top_picks={
                "short_term": [
                    {"ticker": "NVDA", "score": 92.0, "passed_gate": True, "reference_levels": {"stop_loss": 85.0, "target": 120.0}},
                    # Marginal pick: gross RRR = (101.21-100)/(100-99) = 1.21 >= 1.2,
                    # but net of 20bps cost: (1.21-0.20)/(1.00+0.20) = 0.84 < 1.2 -> blocked!
                    {"ticker": "AAPL", "score": 92.0, "passed_gate": True, "reference_levels": {"stop_loss": 99.0, "target": 101.21}},
                ]
            },
        )
        strat = OnTapQuantPicksStrategy(params={"min_risk_reward": 1.2, "cost_bps": 20.0})
        intents = strat.generate_signals(as_of, {"NVDA": bars, "AAPL": bars}, pf, context=ctx)
        assert any(it.side == "sell" and it.symbol == "NVDA" for it in intents)
        assert not any(it.side == "buy" and it.symbol == "AAPL" for it in intents)

    def test_swing_prevents_atr_stop_widening_and_filters_false_breakout(self) -> None:
        # 1) ATR spike must not lower initial_stop_loss
        bars = _make_bars(100.0, n=60, step=0.2)
        # Inject huge volatility on last 5 bars to spike ATR
        for i in range(-5, 0):
            b = bars[i]
            bars[i] = OHLCVBar(b.date, b.close, b.close + 15.0, b.close - 15.0, b.close, 2_000_000.0)
        as_of = bars[-1].date
        pos = Position(
            "AAPL", "OQ", 10, 10, avg_price=110.0, current_price=107.0,
            market_value_usd=1070.0, unrealized_pnl_usd=-30.0,
            entry_date=bars[-10].date, owner_strategy_id="swing_trend_following",
            initial_stop_loss=108.0,
        )
        pf = PortfolioState(as_of=as_of, cash_usd=8000.0, buying_power_usd=8000.0, holdings_value_usd=1070.0, total_equity_usd=9070.0, positions={"AAPL": pos})
        ctx = MarketContext(fetched_at=f"{as_of}T15:00:00Z", execution_mode="live", live_quotes={"AAPL": 107.0})
        strat = SwingTrendFollowingStrategy(params={"exclude_incomplete_today_bar": False})
        sells = [it for it in strat.generate_signals(as_of, {"AAPL": bars}, pf, context=ctx) if it.side == "sell"]
        assert len(sells) == 1 and sells[0].symbol == "AAPL"

        # 2) False breakout with low volume & faded upper wick (close near low) is rejected
        bo_bars = _make_bars(100.0, n=60, step=0.2, volume=1_000_000.0)
        last = bo_bars[-1]
        # Shooting star: high=120, low=112, close=113 (close_loc = 1/8 = 0.125 < 0.60) and low volume
        bo_bars[-1] = OHLCVBar(last.date, 113.0, 120.0, 112.0, 113.0, 400_000.0)
        pf_empty = PortfolioState(as_of=last.date, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        strat_bo = SwingTrendFollowingStrategy(params={"universe": ["MSFT"], "use_top_picks": False, "exclude_incomplete_today_bar": False})
        buys = [it for it in strat_bo.generate_signals(last.date, {"MSFT": bo_bars}, pf_empty) if it.side == "buy"]
        assert buys == []

    def test_etf_dual_momentum_dedup_underlying_min_history_and_emergency_exit(self) -> None:
        # SPY and VOO are both SP500; QQQ is NASDAQ100; NEW_ETF has only 20 bars (< min_history_bars=63)
        spy_bars = _make_bars(500.0, n=140, step=0.8)
        voo_bars = _make_bars(460.0, n=140, step=0.75)
        qqq_bars = _make_bars(420.0, n=140, step=0.5)
        new_bars = _make_bars(50.0, n=20, step=2.0, start_date=spy_bars[-20].date)
        sgov_bars = _make_bars(100.0, n=140, step=0.01)
        as_of = spy_bars[-1].date

        md = {"SPY": spy_bars, "VOO": voo_bars, "QQQ": qqq_bars, "NEW_ETF": new_bars, "SGOV": sgov_bars}
        pf = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        strat = ETFDualMomentumStrategy(
            params={
                "universe": ["SPY", "VOO", "QQQ", "NEW_ETF"],
                "top_n": 2,
                "min_history_bars": 63,
                "max_per_underlying_group": 1,
                "use_etf_api_dynamic_universe": False,
            }
        )
        intents = strat.generate_signals(as_of, md, pf)
        bought = {it.symbol for it in intents if it.side == "buy"}
        assert "NEW_ETF" not in bought
        assert not ({"SPY", "VOO"} <= bought)  # Never hold duplicate SP500 ETFs
        assert "QQQ" in bought

        # Mid-month emergency risk reduction when VIX >= threshold
        mid_date = spy_bars[-1].date
        pos_spy = Position("SPY", "AX", 10, 10, 550.0, 560.0, 5600.0, 100.0, owner_strategy_id="etf_dual_momentum")
        pos_foreign = Position("QQQ", "OQ", 5, 5, 450.0, 460.0, 2300.0, 50.0, owner_strategy_id="swing_trend_following")
        pf_mid = PortfolioState(
            as_of=mid_date, cash_usd=2100.0, buying_power_usd=2100.0, holdings_value_usd=7900.0, total_equity_usd=10000.0,
            positions={"SPY": pos_spy, "QQQ": pos_foreign},
        )
        ctx_emerg = MarketContext(
            fetched_at=f"{mid_date}T15:00:00Z",
            execution_mode="live",
            vix=32.0,
            statuses={"etf_api": FeedStatus("etf_api", "stale", "local", age_hours=96.0)},
        )
        emerg_intents = strat.generate_signals(mid_date, md, pf_mid, context=ctx_emerg)
        assert any(it.side == "sell" and it.symbol == "SPY" and it.indicators.get("emergency_risk_reduction") for it in emerg_intents)
        assert not any(it.symbol == "QQQ" for it in emerg_intents)  # Foreign strategy position untouched!
        assert not any(it.side == "buy" for it in emerg_intents)  # Emergency mode emits exits only

    def test_target_rebalance_ownership_weight_sum_allocated_capital_and_no_unsettled_bp(self) -> None:
        bars_spy = _make_bars(500.0, n=10, step=0.5)
        bars_nvda = _make_bars(130.0, n=10, step=0.5)
        as_of = bars_spy[-1].date

        # Invalid weight sum > 1.0 -> returns []
        bad_strat = TargetRebalanceStrategy(params={"targets": {"SPY": 0.70, "QQQ": 0.50}})
        pf_empty = PortfolioState(as_of=as_of, cash_usd=10000.0, buying_power_usd=10000.0, holdings_value_usd=0.0, total_equity_usd=10000.0)
        assert bad_strat.generate_signals(as_of, {"SPY": bars_spy}, pf_empty) == []

        # Foreign / manual holding (NVDA) must NEVER be sold by target_rebalance
        pos_manual = Position("NVDA", "OQ", 10, 10, 130.0, 134.0, 1340.0, 40.0, owner_strategy_id=None)
        pos_other = Position("AAPL", "OQ", 10, 10, 200.0, 200.0, 2000.0, 0.0, owner_strategy_id="swing_trend_following")
        pos_owned = Position("SPY", "AX", 5, 5, 500.0, 504.5, 2522.5, 22.5, owner_strategy_id="target_rebalance")
        pf = PortfolioState(
            as_of=as_of,
            cash_usd=100.0,  # Low cash: even after selling SPY, unsettled proceeds must NOT fund new buys!
            buying_power_usd=100.0,
            holdings_value_usd=5862.5,
            total_equity_usd=5962.5,
            positions={"NVDA": pos_manual, "AAPL": pos_other, "SPY": pos_owned},
        )
        ctx = MarketContext(fetched_at=f"{as_of}T15:00:00Z", execution_mode="live", live_quotes={"SPY": 504.5, "QQQ": 400.0})
        strat = TargetRebalanceStrategy(
            params={
                "targets": {"SPY": 0.20, "QQQ": 0.80},
                "capital_allocation_pct": 0.50,
                "drift_threshold_pct": 5.0,
            }
        )
        intents = strat.generate_signals(as_of, {"SPY": bars_spy, "NVDA": bars_nvda}, pf, context=ctx)
        assert not any(it.symbol in ("NVDA", "AAPL") for it in intents)
        assert any(it.side == "sell" and it.symbol == "SPY" for it in intents)
        # Buying power is $100 (< $400 QQQ), so unsettled SPY sell proceeds must NOT fund a QQQ buy!
        assert not any(it.side == "buy" and it.symbol == "QQQ" for it in intents)


class TestMultiStrategyEvaluation:
    def test_five_strategy_individual_and_combined_evaluation(self) -> None:
        res = run_multi_strategy_evaluation(n_days=20, warmup_days=35, seed=11)
        assert res["evaluation_kind"] == "synthetic_stress_test"
        expected_sids = {
            "intraday_market_reactive",
            "ontap_quant_picks",
            "swing_trend_following",
            "etf_dual_momentum",
            "target_rebalance",
        }
        assert set(res["individual_strategies"].keys()) == expected_sids
        assert set(res["strategy_correlation_matrix"].keys()) == expected_sids
        assert "combined_portfolio" in res
        assert "alpha_on_tap_ablation" in res
        assert "with_smart_money_bonus" in res["alpha_on_tap_ablation"]
        assert "without_smart_money_bonus" in res["alpha_on_tap_ablation"]
