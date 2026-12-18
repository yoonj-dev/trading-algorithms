"""Black-box acceptance & regression suite for R1/R2/R3 and M1/M2 contracts."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import pytest

from trading_algorithms import (
    BacktestConfig,
    BearMarketTacticalStrategy,
    IntradayMarketReactiveStrategy,
    LeveragedTrendSleeveStrategy,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    OrderIntent,
    PortfolioCoordinator,
    PortfolioState,
    Position,
    StrategySlot,
    compute_portfolio_risk_snapshot,
    is_leveraged_etf,
    validate_multi_strategy_config,
)
from trading_algorithms.evaluation import (
    RegimeDataset,
    _compute_sortino_and_calmar,
    _daily_returns_from_curve,
    generate_multi_regime_dataset,
    run_strategy_backtest,
)
from trading_algorithms.strategies.base import BaseStrategy
from trading_algorithms.universe import GICS_SECTOR_ETFS, INVERSE_ETFS, LEVERAGED_INVERSE_ETFS

REPO_ROOT = Path(__file__).resolve().parents[1]
ETF_SERIES_DIR = Path("/Users/yoonj/workspace/etf-api/data/series_cache")
M2_CONFIG_PATH = Path(
    "/Users/yoonj/.gemini/antigravity/scratch/teamwork/"
    "2c97e70e-70c5-4d47-931a-9d7fc071e98b/.agents/teamwork/"
    "teamwork_orchestrator_r1/diagnostics/m2_recommended_config.json"
)


def _weekdays(start_date: str, count: int) -> list[str]:
    dates: list[str] = []
    cur = dt.date.fromisoformat(start_date)
    while len(dates) < count:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return dates


def _make_bars(
    dates: list[str],
    closes: list[float],
    *,
    volume: float = 2_000_000.0,
) -> list[OHLCVBar]:
    bars: list[OHLCVBar] = []
    for d, c in zip(dates, closes):
        bars.append(
            OHLCVBar(
                date=d,
                open=round(c * 0.998, 4),
                high=round(c * 1.005, 4),
                low=round(c * 0.995, 4),
                close=round(c, 4),
                volume=volume,
            )
        )
    return bars


class _BuyHoldSellStub(BaseStrategy):
    """Deterministic stub emitting scripted intents by evaluation date."""

    strategy_id = "stub_buy_hold_sell"

    def __init__(self, script: dict[str, list[OrderIntent]]) -> None:
        super().__init__()
        self._script = script

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        return list(self._script.get(as_of[:10], []))


def _build_3day_dataset(symbol: str = "TQQQ", prices: tuple[float, float, float] = (50.0, 52.0, 55.0)) -> RegimeDataset:
    dates = _weekdays("2026-06-01", 5)
    # 2 warmup days + 3 eval days
    all_px = [prices[0], prices[0], prices[0], prices[1], prices[2]]
    bars = _make_bars(dates, all_px)
    quotes: dict[str, dict[str, LiveQuote]] = {}
    for i, d in enumerate(dates):
        prev_c = all_px[max(0, i - 1)]
        px = all_px[i]
        quotes[d] = {
            symbol: LiveQuote(
                symbol=symbol,
                price=px,
                prev_close=prev_c,
                open_price=px,
                as_of=f"{d}T15:30:00+00:00",
            ),
            "SPY": LiveQuote(
                symbol="SPY",
                price=500.0 + i,
                prev_close=500.0 + max(0, i - 1),
                open_price=500.0 + i,
                as_of=f"{d}T15:30:00+00:00",
            ),
        }
    return RegimeDataset(
        name="synthetic_3day",
        dates=dates,
        market_data={symbol: bars, "SPY": _make_bars(dates, [500.0 + i for i in range(5)])},
        intraday_quotes=quotes,
        vix_by_date={d: 16.0 for d in dates},
    )


class TestR1M1Contracts:
    def test_sell_sec_bps_deducts_only_on_sell_and_flatten_leveraged_eod_controls_hold(self) -> None:
        # 1) Regular stock: buy on day 0, sell on day 2 -> sell_sec_bps charged ONLY on sell
        ds_eq = _build_3day_dataset("AAPL", (100.0, 100.0, 100.0))
        d0, _d1, d2 = ds_eq.dates[2], ds_eq.dates[3], ds_eq.dates[4]

        buy_only_strat = _BuyHoldSellStub(
            {d0: [OrderIntent(strategy_id="stub", symbol="AAPL", exchange="OQ", side="buy", qty=10.0, limit_price=100.0)]}
        )
        res_buy_0 = run_strategy_backtest(
            buy_only_strat,
            ds_eq,
            start_idx=2,
            config=BacktestConfig(initial_capital_usd=10000.0, fee_bps=0.0, slippage_bps=0.0, spread_bps=0.0, sell_sec_bps=0.0),
        )
        res_buy_sec = run_strategy_backtest(
            buy_only_strat,
            ds_eq,
            start_idx=2,
            config=BacktestConfig(initial_capital_usd=10000.0, fee_bps=0.0, slippage_bps=0.0, spread_bps=0.0, sell_sec_bps=100.0),
        )
        assert res_buy_0.total_fees_usd == 0.0
        assert res_buy_sec.total_fees_usd == 0.0
        assert res_buy_sec.final_equity_usd == res_buy_0.final_equity_usd

        roundtrip_strat = _BuyHoldSellStub(
            {
                d0: [OrderIntent(strategy_id="stub", symbol="AAPL", exchange="OQ", side="buy", qty=10.0, limit_price=100.0)],
                d2: [OrderIntent(strategy_id="stub", symbol="AAPL", exchange="OQ", side="sell", qty=10.0, limit_price=100.0)],
            }
        )
        res_rt_0 = run_strategy_backtest(
            roundtrip_strat,
            ds_eq,
            start_idx=2,
            config=BacktestConfig(initial_capital_usd=10000.0, fee_bps=0.0, slippage_bps=0.0, spread_bps=0.0, sell_sec_bps=0.0),
        )
        res_rt_sec = run_strategy_backtest(
            roundtrip_strat,
            ds_eq,
            start_idx=2,
            config=BacktestConfig(initial_capital_usd=10000.0, fee_bps=0.0, slippage_bps=0.0, spread_bps=0.0, sell_sec_bps=100.0),
        )
        # 10 shares * $100 = $1000 sell notional; 100 bps = $10.00 SEC fee
        assert res_rt_0.total_fees_usd == 0.0
        assert res_rt_sec.total_fees_usd == pytest.approx(10.0, abs=1e-6)
        assert res_rt_sec.final_equity_usd == pytest.approx(res_rt_0.final_equity_usd - 10.0, abs=1e-6)

        # 2) Leveraged ETF EOD flatten toggle: True flattens day 0 EOD; False holds multi-day
        ds_lev = _build_3day_dataset("TQQQ", (50.0, 55.0, 60.0))
        ld0 = ds_lev.dates[2]
        lev_buy_strat = _BuyHoldSellStub(
            {ld0: [OrderIntent(strategy_id="stub", symbol="TQQQ", exchange="OQ", side="buy", qty=20.0, limit_price=50.0)]}
        )
        res_flat = run_strategy_backtest(
            lev_buy_strat,
            ds_lev,
            start_idx=2,
            config=BacktestConfig(
                initial_capital_usd=10000.0,
                fee_bps=0.0,
                slippage_bps=0.0,
                spread_bps=0.0,
                sell_sec_bps=0.0,
                flatten_leveraged_eod=True,
            ),
        )
        res_hold = run_strategy_backtest(
            lev_buy_strat,
            ds_lev,
            start_idx=2,
            config=BacktestConfig(
                initial_capital_usd=10000.0,
                fee_bps=0.0,
                slippage_bps=0.0,
                spread_bps=0.0,
                sell_sec_bps=0.0,
                flatten_leveraged_eod=False,
            ),
        )
        assert res_flat.trade_count == 2  # buy + forced EOD sell on day 0
        assert res_flat.avg_market_exposure_pct == 0.0
        assert res_flat.final_equity_usd == pytest.approx(10000.0, abs=1e-6)

        assert res_hold.trade_count == 1  # held across day 0..day 2
        assert res_hold.avg_market_exposure_pct > 0.0
        # 20 shares bought at $50 -> $60 at day 2 close = +$200 gain
        assert res_hold.final_equity_usd == pytest.approx(10200.0, abs=1e-6)

    def test_backtest_result_populates_sortino_calmar_and_daily_returns_curve_keys(self) -> None:
        ds = generate_multi_regime_dataset("sharp_reversal", n_days=40, warmup_days=60, seed=7)
        strat = IntradayMarketReactiveStrategy()
        res = run_strategy_backtest(strat, ds, start_idx=60)
        expected_sortino, expected_calmar = _compute_sortino_and_calmar(res)
        assert math.isfinite(res.sortino_ratio) and res.sortino_ratio != 0.0
        assert math.isfinite(res.calmar_ratio) and res.calmar_ratio != 0.0
        # run_strategy_backtest includes day-0 return vs initial_capital (N=40) while _daily_returns_from_curve uses N-1=39 points
        assert abs(res.sortino_ratio - expected_sortino) < 0.25
        assert res.calmar_ratio == pytest.approx(expected_calmar, abs=0.02)

        curve_eq = [
            {"date": "2026-01-02", "equity": 10000.0},
            {"date": "2026-01-05", "equity": 10200.0},
            {"date": "2026-01-06", "equity": 9996.0},
        ]
        curve_eq_usd = [
            {"date": "2026-01-02", "equity_usd": 10000.0},
            {"date": "2026-01-05", "equity_usd": 10200.0},
            {"date": "2026-01-06", "equity_usd": 9996.0},
        ]
        rets_eq = _daily_returns_from_curve(curve_eq)
        rets_usd = _daily_returns_from_curve(curve_eq_usd)
        assert rets_eq == pytest.approx(rets_usd, abs=1e-12)
        assert rets_eq["2026-01-05"] == pytest.approx(0.02, abs=1e-12)
        assert rets_eq["2026-01-06"] == pytest.approx(-0.02, abs=1e-12)

    def test_zero_lookahead_bar_slicing_equivalence(self) -> None:
        ds_base = generate_multi_regime_dataset("uptrend", n_days=30, warmup_days=60, seed=11)
        ds_mutated = generate_multi_regime_dataset("uptrend", n_days=30, warmup_days=60, seed=11)

        start_idx = 60
        end_idx = 75
        # Corrupt all bars & quotes strictly after end_idx
        for future_idx in range(end_idx, len(ds_mutated.dates)):
            d_str = ds_mutated.dates[future_idx]
            ds_mutated.vix_by_date[d_str] = 85.0
            for sym, bars in ds_mutated.market_data.items():
                b = bars[future_idx]
                bars[future_idx] = OHLCVBar(
                    date=b.date,
                    open=b.open * 0.1,
                    high=b.high * 5.0,
                    low=b.low * 0.05,
                    close=b.close * 0.1,
                    volume=b.volume * 50.0,
                )
            for sym, q in ds_mutated.intraday_quotes[d_str].items():
                ds_mutated.intraday_quotes[d_str][sym] = LiveQuote(
                    symbol=sym,
                    price=q.price * 0.1,
                    prev_close=q.prev_close,
                    open_price=q.open_price * 0.1 if q.open_price else None,
                    as_of=q.as_of,
                )

        res_base = run_strategy_backtest(
            IntradayMarketReactiveStrategy(),
            ds_base,
            start_idx=start_idx,
            end_idx=end_idx,
        )
        res_mut = run_strategy_backtest(
            IntradayMarketReactiveStrategy(),
            ds_mutated,
            start_idx=start_idx,
            end_idx=end_idx,
        )
        assert res_mut.final_equity_usd == res_base.final_equity_usd
        assert res_mut.total_return_pct == res_base.total_return_pct
        assert res_mut.sharpe_ratio == res_base.sharpe_ratio
        assert res_mut.trade_count == res_base.trade_count
        assert res_mut.daily_equity_curve == res_base.daily_equity_curve


class TestR2R3PolicyInvariants:
    @staticmethod
    def _canonical_m2_configs() -> dict[str, dict[str, Any]]:
        try:
            has_m2 = M2_CONFIG_PATH.exists()
        except OSError:
            has_m2 = False
        if has_m2:
            raw = json.loads(M2_CONFIG_PATH.read_text(encoding="utf-8"))
            return {sp["strategy_id"]: dict(sp["params"]) for sp in raw["active_strategies"]}
        return {
            "relative_strength_rotation": {
                "enabled": True,
                "capital_allocation_pct": 0.45,
                "entry_top_n": 3,
                "exit_rank_threshold": 8,
                "max_holding_days": 20,
            },
            "etf_dual_momentum": {
                "enabled": True,
                "capital_allocation_pct": 0.35,
                "top_n": 3,
                "eval_frequency": "weekly",
            },
            "leveraged_trend_sleeve": {
                "enabled": True,
                "capital_allocation_pct": 0.15,
                "leveraged_sleeve_target_pct": 0.12,
                "max_leveraged_exposure_pct": 0.15,
                "trailing_stop_pct": 10.0,
                "vix_max_entry": 25.0,
            },
            "bear_market_tactical": {
                "enabled": True,
                "capital_allocation_pct": 0.05,
                "enable_leveraged_inverse": False,
                "min_bear_signals": 4,
            },
        }

    def test_m2_recommended_config_live_schema_and_r3_allocations(self) -> None:
        cfg_by_sid = self._canonical_m2_configs()
        res = validate_multi_strategy_config(cfg_by_sid, execution_mode="live")
        assert res.valid is True, f"Schema validation errors: {res.errors}"
        assert res.errors == []

        alloc_sum = sum(
            float(p.get("capital_allocation_pct", 0.0))
            for p in cfg_by_sid.values()
            if p.get("enabled", False)
        )
        assert alloc_sum == pytest.approx(1.0, abs=1e-6)

        lev_p = cfg_by_sid["leveraged_trend_sleeve"]
        assert 0.10 <= float(lev_p["leveraged_sleeve_target_pct"]) <= 0.15
        assert float(lev_p["max_leveraged_exposure_pct"]) <= 0.15

        bear_p = cfg_by_sid["bear_market_tactical"]
        assert bear_p["enable_leveraged_inverse"] is False
        assert float(bear_p["capital_allocation_pct"]) == pytest.approx(0.05, abs=1e-6)
        assert int(bear_p["min_bear_signals"]) >= 4

    def test_leveraged_sleeve_and_coordinator_enforce_15pct_cap_with_concurrent_tech(self) -> None:
        dates = _weekdays("2026-01-02", 75)
        spy_closes = [500.0 + i * 0.4 for i in range(75)]
        qqq_closes = [400.0 + i * 0.8 for i in range(75)]
        xlk_closes = [200.0 + i * 0.35 for i in range(75)]
        tqqq_closes = [50.0 + i * 0.25 for i in range(75)]
        soxl_closes = [30.0 + i * 0.15 for i in range(75)]
        md = {
            "SPY": _make_bars(dates, spy_closes),
            "QQQ": _make_bars(dates, qqq_closes),
            "XLK": _make_bars(dates, xlk_closes),
            "TQQQ": _make_bars(dates, tqqq_closes),
            "SOXL": _make_bars(dates, soxl_closes),
            "BIL": _make_bars(dates, [91.5] * 75),
        }
        as_of = dates[-1]
        ctx = MarketContext(
            fetched_at=f"{as_of}T15:30:00+00:00",
            vix=15.0,
            execution_mode="backtest",
            live_quote_details={
                sym: LiveQuote(
                    symbol=sym,
                    price=bars[-1].close,
                    prev_close=bars[-2].close,
                    open_price=bars[-1].open,
                    as_of=f"{as_of}T15:30:00+00:00",
                )
                for sym, bars in md.items()
            },
        )

        # Even if oversized config values are passed, LeveragedTrendSleeveStrategy clamps max <= 0.15
        strat = LeveragedTrendSleeveStrategy(
            params={
                "enabled": True,
                "capital_allocation_pct": 0.40,
                "leveraged_sleeve_target_pct": 0.25,
                "max_leveraged_exposure_pct": 0.30,
                "candidates": [["TQQQ", "QQQ"], ["SOXL", "XLK"]],
                "safe_asset": "BIL",
            }
        )
        pf_empty = PortfolioState(
            as_of=as_of,
            cash_usd=20000.0,
            buying_power_usd=20000.0,
            holdings_value_usd=0.0,
            total_equity_usd=20000.0,
        )
        intents = strat.generate_signals(as_of, md, pf_empty, context=ctx)
        buys = [it for it in intents if it.side == "buy"]
        assert len(buys) == 1
        assert is_leveraged_etf(buys[0].symbol)
        buy_notional = buys[0].qty * float(buys[0].limit_price or 0.0)
        assert buy_notional <= 20000.0 * 0.15 + 1e-6

        # Concurrent non-leveraged tech positions (~40% XLK) + exempt_leveraged_from_sector_caps=True
        # Coordinator must allow <=15% leveraged buy alongside tech, and reject if leveraged cap exceeded
        tech_pos = {
            "NVDA": Position(
                symbol="NVDA",
                exchange="OQ",
                qty=20.0,
                sellable_qty=20.0,
                avg_price=190.0,
                current_price=200.0,
                market_value_usd=4000.0,
                unrealized_pnl_usd=200.0,
                owner_strategy_id="relative_strength_rotation",
                initial_stop_loss=185.0,
            ),
            "MSFT": Position(
                symbol="MSFT",
                exchange="OQ",
                qty=10.0,
                sellable_qty=10.0,
                avg_price=390.0,
                current_price=400.0,
                market_value_usd=4000.0,
                unrealized_pnl_usd=100.0,
                owner_strategy_id="relative_strength_rotation",
                initial_stop_loss=375.0,
            ),
        }
        pf_with_tech = PortfolioState(
            as_of=as_of,
            cash_usd=12000.0,
            buying_power_usd=12000.0,
            holdings_value_usd=8000.0,
            total_equity_usd=20000.0,
            positions=tech_pos,
        )

        # Case A: 12% target leveraged sleeve accepted alongside 40% tech
        lev_12 = LeveragedTrendSleeveStrategy(
            params={
                "enabled": True,
                "capital_allocation_pct": 0.15,
                "leveraged_sleeve_target_pct": 0.12,
                "max_leveraged_exposure_pct": 0.15,
                "candidates": [["TQQQ", "QQQ"], ["SOXL", "XLK"]],
            }
        )
        coord_ok = PortfolioCoordinator(
            [StrategySlot(strategy=lev_12, enabled=True, priority=24, capital_allocation_pct=0.15)],
            max_portfolio_open_risk_pct=25.0,
            max_gross_exposure_pct=0.98,
            max_sector_exposure_pct=0.65,
            max_sub_industry_exposure_pct=0.50,
            max_leveraged_exposure_pct=0.15,
            exempt_leveraged_from_sector_caps=True,
        )
        coord_intents, report_ok = coord_ok.coordinate_with_report(as_of, md, pf_with_tech, context=ctx)
        assert len(report_ok.accepted_buys) == 1
        assert is_leveraged_etf(coord_intents[0].symbol)
        assert coord_intents[0].qty * float(coord_intents[0].limit_price or 0.0) <= 20000.0 * 0.15 + 1e-6

        # Case B: Existing 14% SOXL + stub trying to buy another 5% TQQQ -> Coordinator rejects via LEVERAGED_ETF_CAP
        pf_near_cap = PortfolioState(
            as_of=as_of,
            cash_usd=9200.0,
            buying_power_usd=9200.0,
            holdings_value_usd=10800.0,
            total_equity_usd=20000.0,
            positions={
                **tech_pos,
                "SOXL": Position(
                    symbol="SOXL",
                    exchange="AX",
                    qty=70.0,
                    sellable_qty=70.0,
                    avg_price=38.0,
                    current_price=40.0,
                    market_value_usd=2800.0,  # 14% of $20,000
                    unrealized_pnl_usd=140.0,
                    owner_strategy_id="leveraged_trend_sleeve",
                    initial_stop_loss=36.0,
                ),
            },
        )
        snap = compute_portfolio_risk_snapshot(pf_near_cap)
        assert snap.leveraged_exposure_pct == pytest.approx(14.0, abs=0.01)

        over_cap_stub = _BuyHoldSellStub(
            {
                as_of: [
                    OrderIntent(
                        strategy_id="stub_lev",
                        symbol="TQQQ",
                        exchange="OQ",
                        side="buy",
                        qty=20.0,
                        limit_price=50.0,  # $1000 -> would reach 19% leveraged
                        indicators={"stop_loss": 45.0},
                    )
                ]
            }
        )
        over_cap_stub.strategy_id = "stub_lev"
        coord_block = PortfolioCoordinator(
            [StrategySlot(strategy=over_cap_stub, enabled=True, priority=10, capital_allocation_pct=0.20)],
            max_portfolio_open_risk_pct=25.0,
            max_gross_exposure_pct=0.98,
            max_sector_exposure_pct=0.65,
            max_sub_industry_exposure_pct=0.50,
            max_leveraged_exposure_pct=0.15,
            exempt_leveraged_from_sector_caps=True,
        )
        _, report_block = coord_block.coordinate_with_report(as_of, md, pf_near_cap, context=ctx)
        assert report_block.accepted_buys == []
        assert any(r["reason"] == "LEVERAGED_ETF_CAP" for r in report_block.rejected_intents)

    def test_bear_market_tactical_r3_conservative_constraints_and_sector_breadth(self) -> None:
        dates = _weekdays("2026-01-02", 65)
        # SPY downtrend below SMA20 and SMA50
        spy_closes = [520.0 - i * 0.4 for i in range(65)]
        qqq_closes = [440.0 - i * 0.5 for i in range(65)]
        sh_closes = [15.0 + i * 0.02 for i in range(65)]
        psq_closes = [12.0 + i * 0.02 for i in range(65)]
        rwm_closes = [20.0 + i * 0.02 for i in range(65)]
        sqqq_closes = [10.0 + i * 0.05 for i in range(65)]

        md: dict[str, list[OHLCVBar]] = {
            "SPY": _make_bars(dates, spy_closes),
            "QQQ": _make_bars(dates, qqq_closes),
            "SH": _make_bars(dates, sh_closes),
            "PSQ": _make_bars(dates, psq_closes),
            "RWM": _make_bars(dates, rwm_closes),
            "SQQQ": _make_bars(dates, sqqq_closes),
        }
        for sec in GICS_SECTOR_ETFS:
            md[sec] = _make_bars(dates, [100.0 - i * 0.1 for i in range(65)])

        as_of = dates[-1]
        pf = PortfolioState(
            as_of=as_of,
            cash_usd=20000.0,
            buying_power_usd=20000.0,
            holdings_value_usd=0.0,
            total_equity_usd=20000.0,
        )

        # Build quotes with mild negative day (not sharp bounce) and VIX=27 >= 26
        def _build_ctx(*, all_sectors_positive: bool) -> MarketContext:
            quotes: dict[str, LiveQuote] = {
                "SPY": LiveQuote("SPY", spy_closes[-1], prev_close=spy_closes[-1] * 1.003, open_price=spy_closes[-1] * 1.002, vwap=spy_closes[-1] * 1.004, as_of=f"{as_of}T15:30:00+00:00"),
                "QQQ": LiveQuote("QQQ", qqq_closes[-1], prev_close=qqq_closes[-1] * 1.003, open_price=qqq_closes[-1] * 1.002, as_of=f"{as_of}T15:30:00+00:00"),
                "SH": LiveQuote("SH", sh_closes[-1], prev_close=sh_closes[-2], open_price=sh_closes[-1], as_of=f"{as_of}T15:30:00+00:00"),
                "PSQ": LiveQuote("PSQ", psq_closes[-1], prev_close=psq_closes[-2], open_price=psq_closes[-1], as_of=f"{as_of}T15:30:00+00:00"),
                "RWM": LiveQuote("RWM", rwm_closes[-1], prev_close=rwm_closes[-2], open_price=rwm_closes[-1], as_of=f"{as_of}T15:30:00+00:00"),
                "SQQQ": LiveQuote("SQQQ", sqqq_closes[-1], prev_close=sqqq_closes[-2], open_price=sqqq_closes[-1], as_of=f"{as_of}T15:30:00+00:00"),
            }
            for sec in GICS_SECTOR_ETFS:
                s_c = md[sec][-1].close
                # When all_sectors_positive=True -> sector_breadth=1.0; when False -> sector_breadth=0.0 <= 0.35
                p_c = s_c * (0.99 if all_sectors_positive else 1.01)
                quotes[sec] = LiveQuote(sec, s_c, prev_close=p_c, open_price=s_c, as_of=f"{as_of}T15:30:00+00:00")
            return MarketContext(
                fetched_at=f"{as_of}T15:30:00+00:00",
                vix=27.0,
                execution_mode="backtest",
                live_quote_details=quotes,
            )

        # Configure vix_min_for_bear=35 (not triggered) and require 6 signals so sector_breadth tips 5 -> 6,
        # OR test min_bear_signals=4 directly with spy_below_sma20, spy_below_sma50, spy_below_vwap, weak_sector_breadth!
        strat = BearMarketTacticalStrategy(
            params={
                "enabled": True,
                "capital_allocation_pct": 0.05,
                "inverse_1x_universe": ["SH", "PSQ", "RWM"],
                "enable_leveraged_inverse": False,
                "min_bear_signals": 4,
                "vix_min_for_bear": 35.0,  # VIX=27 will NOT trigger vix_elevated
                "max_positions": 1,
            }
        )
        # 65-day steady downtrend: SPY < SMA20 and SPY < SMA50 (SMA200 is None for <200 bars)
        # Together with spy_below_vwap -> exact 3 signals when sectors are green
        spy_downtrend = [550.0 - i * 0.5 for i in range(65)]
        md["SPY"] = _make_bars(dates, spy_downtrend)
        # Keep VIX=20 (not RISK_OFF_DEFENSIVE) and QQQ intraday -0.3% (not <= -0.8%)
        ctx_3sigs = _build_ctx(all_sectors_positive=True)
        ctx_3sigs.vix = 20.0
        ctx_3sigs.live_quote_details["SPY"] = LiveQuote(
            "SPY",
            spy_downtrend[-1],
            prev_close=spy_downtrend[-1] * 1.003,
            open_price=spy_downtrend[-1] * 1.002,
            vwap=spy_downtrend[-1] * 1.004,
            as_of=f"{as_of}T15:30:00+00:00",
        )
        intents_3 = strat.generate_signals(as_of, md, pf, context=ctx_3sigs)
        assert [it for it in intents_3 if it.side == "buy"] == []
        diag_3 = ctx_3sigs.strategy_diagnostics["bear_market_tactical"]
        assert "weak_sector_breadth" not in diag_3["bear_signals"]
        assert len(diag_3["bear_signals"]) == 3  # sma20, sma50, vwap

        # Now flip sectors negative -> sector_breadth <= 0.35 adds "weak_sector_breadth" -> 4 signals -> buys 1x inverse
        ctx_4sigs = _build_ctx(all_sectors_positive=False)
        ctx_4sigs.vix = 20.0
        ctx_4sigs.live_quote_details["SPY"] = ctx_3sigs.live_quote_details["SPY"]
        intents_4 = strat.generate_signals(as_of, md, pf, context=ctx_4sigs)
        buys_4 = [it for it in intents_4 if it.side == "buy"]
        diag_4 = ctx_4sigs.strategy_diagnostics["bear_market_tactical"]
        assert "weak_sector_breadth" in diag_4["bear_signals"]
        assert len(diag_4["bear_signals"]) >= 4
        assert len(buys_4) == 1
        assert buys_4[0].symbol in INVERSE_ETFS
        assert buys_4[0].symbol not in LEVERAGED_INVERSE_ETFS
        assert buys_4[0].qty * float(buys_4[0].limit_price or 0.0) <= 20000.0 * 0.05 + 1e-6

    def test_intraday_market_reactive_never_buys_leveraged_via_regular_loop(self) -> None:
        dates = _weekdays("2026-01-02", 70)
        md = {
            "SPY": _make_bars(dates, [500.0 + i * 0.5 for i in range(70)]),
            "QQQ": _make_bars(dates, [420.0 + i * 0.6 for i in range(70)]),
            "IWM": _make_bars(dates, [200.0 + i * 0.2 for i in range(70)]),
            "SOXL": _make_bars(dates, [30.0 + i * 0.3 for i in range(70)], volume=20_000_000.0),
            "TQQQ": _make_bars(dates, [50.0 + i * 0.4 for i in range(70)], volume=20_000_000.0),
            "AAPL": _make_bars(dates, [200.0 + i * 0.4 for i in range(70)], volume=10_000_000.0),
        }
        for sec in GICS_SECTOR_ETFS:
            md[sec] = _make_bars(dates, [100.0 + i * 0.2 for i in range(70)])

        as_of = dates[-1]
        quotes = {}
        for sym, bars in md.items():
            prev_c = bars[-2].close
            # Give SOXL and TQQQ strong intraday momentum (+2.5%) to entice the regular loop if unguarded
            mult = 1.025 if sym in ("SOXL", "TQQQ") else 1.012
            px = round(prev_c * mult, 2)
            quotes[sym] = LiveQuote(
                symbol=sym,
                price=px,
                prev_close=prev_c,
                open_price=round(prev_c * 1.005, 2),
                vwap=round(prev_c * 1.008, 2),
                volume=15_000_000.0,
                avg_daily_volume=10_000_000.0,
                as_of=f"{as_of}T15:30:00+00:00",
            )
        ctx = MarketContext(
            fetched_at=f"{as_of}T15:30:00+00:00",
            vix=14.0,
            execution_mode="backtest",
            live_quote_details=quotes,
        )
        pf = PortfolioState(
            as_of=as_of,
            cash_usd=20000.0,
            buying_power_usd=20000.0,
            holdings_value_usd=0.0,
            total_equity_usd=20000.0,
        )
        strat = IntradayMarketReactiveStrategy(
            params={
                "enabled": True,
                "use_dynamic_universe": False,
                "universe": ["SOXL", "TQQQ", "AAPL"],
                "enable_leveraged_intraday_sleeve": False,
                "leveraged_eod_flatten": False,
                "include_top_picks": False,
                "allow_sector_etf_fallback": False,
                "min_avg_dollar_volume_usd": 0.0,
                "min_rvol": 0.0,
                "min_risk_reward": 0.1,
            }
        )
        intents = strat.generate_signals(as_of, md, pf, context=ctx)
        buy_syms = {it.symbol for it in intents if it.side == "buy"}
        assert "SOXL" not in buy_syms
        assert "TQQQ" not in buy_syms
        assert not any(is_leveraged_etf(s) for s in buy_syms)


@pytest.mark.skipif(not ETF_SERIES_DIR.exists(), reason="Local etf-api series_cache not present")
class TestRealDataOOSSmoke:
    def test_testbed_b_oos_m2_beats_m1_within_r3_cap(self) -> None:
        from scripts.run_real_oos_backtest import (
            M2_COORDINATOR_KWARGS,
            M2_RECOMMENDED_STANCE100_SPECS,
            PROD_STANCE100_SPECS,
            SECTOR_11_UNIVERSE,
            _backfill_sgov_with_bil,
            _parse_etf_api_series,
            _synthesize_inverse_1x,
            build_indexed_market_data,
            simulate_real_backtest,
        )

        needed_etfs = sorted(
            set(SECTOR_11_UNIVERSE) | {"SPY", "QQQ", "IWM", "SGOV", "BIL", "TQQQ", "TECL", "QLD", "SOXL"}
        )
        etf_map: dict[str, list[OHLCVBar]] = {}
        for sym in needed_etfs:
            p = ETF_SERIES_DIR / f"US_{sym}_1d_adjusted.json"
            if p.exists():
                bars = _parse_etf_api_series(p)
                if bars:
                    etf_map[sym] = bars

        assert "SPY" in etf_map and "QQQ" in etf_map, "Core benchmark ETFs missing in series_cache"
        if "SGOV" in etf_map and "BIL" in etf_map:
            etf_map["SGOV"] = _backfill_sgov_with_bil(etf_map["SGOV"], etf_map["BIL"])
        for inv_sym, base_sym in (("SH", "SPY"), ("PSQ", "QQQ"), ("RWM", "IWM")):
            if base_sym in etf_map:
                etf_map[inv_sym] = _synthesize_inverse_1x(etf_map[base_sym])

        imd_b = build_indexed_market_data(etf_map)
        tb_b_hint = set(etf_map.keys())
        m2_tb_b_norm_specs = [
            {
                **M2_RECOMMENDED_STANCE100_SPECS[1],
                "alloc": 0.80,
                "params": {**M2_RECOMMENDED_STANCE100_SPECS[1]["params"], "capital_allocation_pct": 0.80},
            },
            M2_RECOMMENDED_STANCE100_SPECS[2],
            M2_RECOMMENDED_STANCE100_SPECS[3],
        ]

        res_m1 = simulate_real_backtest(
            imd_b,
            PROD_STANCE100_SPECS,
            start_date="2023-01-03",
            end_date="2026-12-11",
            cost_preset_name="meritz_2027_prime_gt10b",
            fill_at="next_open",
            coordination_mode="uncoordinated",
            flatten_leveraged_eod=True,
            universe_symbols_hint=tb_b_hint,
        )
        res_m2 = simulate_real_backtest(
            imd_b,
            m2_tb_b_norm_specs,
            start_date="2023-01-03",
            end_date="2026-12-11",
            cost_preset_name="meritz_2027_prime_gt10b",
            fill_at="next_open",
            coordination_mode="coordinated",
            flatten_leveraged_eod=False,
            coordinator_kwargs=M2_COORDINATOR_KWARGS,
            universe_symbols_hint=tb_b_hint,
        )

        assert res_m2["return_pct"] > res_m1["return_pct"]
        assert res_m2["cagr_pct"] > res_m1["cagr_pct"]
        assert res_m2["max_leveraged_exposure_pct"] <= 15.0
