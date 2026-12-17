"""Reproducible Real-Data Multi-Year OOS Backtest Runner for trading-algorithms.

Reads locally cached daily OHLCV bars from sibling `stock-api` and `etf-api` repos
(zero network calls, strictly read-only, no secrets touched) and compares:
  - `etf_dual_momentum` (4-ETF weekly vs monthly, and 11-sector monthly)
  - `swing_trend_following` (2026 full OHLCV)
  - `intraday_market_reactive` (v3 vs v2)
  - SPY / QQQ Buy & Hold
using Meritz Super365 2027 cost presets.

Usage:
    /Users/yoonj/workspace/meritz-trading/.venv/bin/python \
        /Users/yoonj/workspace/trading-algorithms/scripts/run_real_oos_backtest.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

MERITZ_REPO = Path("/Users/yoonj/workspace/meritz-trading")
if str(MERITZ_REPO) not in sys.path:
    sys.path.insert(0, str(MERITZ_REPO))

from engine.market_data import load_daily_bars  # noqa: E402
from engine.strategies import get_strategy  # noqa: E402
from trading_algorithms.evaluation import (  # noqa: E402
    BacktestConfig,
    IntradayMarketReactiveStrategy,
    MERITZ_COST_PRESETS,
    RegimeDataset,
    benchmark_buy_and_hold,
    run_strategy_backtest,
)
from trading_algorithms.models import LiveQuote  # noqa: E402
from trading_algorithms.regime import BENCHMARK_ETFS  # noqa: E402
from trading_algorithms.universe import (  # noqa: E402
    CROSS_SECTOR_LIQUID_SEED,
    GICS_SECTOR_ETFS,
    SUB_INDUSTRY_ETFS,
)

SECTOR_11_UNIVERSE = ["SPY", "QQQ", "XLK", "SMH", "XLF", "XLI", "XLV", "XLE", "XLP", "XLU", "GLD"]


def build_real_dataset(
    name: str,
    bars_by_symbol: dict[str, list[Any]],
    syms: list[str],
    start_date: str,
    end_date: str,
) -> RegimeDataset:
    spy_bars = [b for b in bars_by_symbol["SPY"] if start_date <= b.date <= end_date]
    spy_dates = [b.date for b in spy_bars]
    date_set = set(spy_dates)
    md: dict[str, list[Any]] = {}
    intraday_quotes: dict[str, dict[str, LiveQuote]] = {d: {} for d in spy_dates}

    for s in syms:
        bs = [b for b in bars_by_symbol.get(s, []) if b.date in date_set]
        if len(bs) < 60:
            continue
        md[s] = bs
        prev_c: float | None = None
        for b in bs:
            o = b.open if b.open > 0 else b.close
            h = b.high if b.high > 0 else b.close
            l = b.low if b.low > 0 else b.close
            c = b.close
            chg = ((c / prev_c) - 1.0) * 100.0 if (prev_c and prev_c > 0) else 0.0
            vwap = (o + h + l + c) / 4.0
            half_sp = c * 0.0002
            intraday_quotes[b.date][s] = LiveQuote(
                symbol=s,
                price=c,
                prev_close=prev_c or o,
                open_price=o,
                high_price=h,
                low_price=l,
                change_pct=round(chg, 4),
                volume=b.volume if b.volume > 0 else None,
                as_of=f"{b.date}T15:30:00+00:00",
                bid=round(c - half_sp, 4),
                ask=round(c + half_sp, 4),
                vwap=round(vwap, 4),
                source="historical_daily",
            )
            prev_c = c

    vix_by_date: dict[str, float] = {}
    rets: list[float] = []
    for i, b in enumerate(spy_bars):
        if i > 0 and spy_bars[i - 1].close > 0:
            rets.append((b.close / spy_bars[i - 1].close) - 1.0)
        if len(rets) >= 20:
            w = rets[-20:]
            m = sum(w) / 20.0
            var = sum((x - m) ** 2 for x in w) / 19.0
            vix_by_date[b.date] = round(max(10.0, min(65.0, math.sqrt(var) * math.sqrt(252.0) * 100.0)), 2)
        else:
            vix_by_date[b.date] = 16.0

    return RegimeDataset(
        name=name,
        dates=spy_dates,
        market_data=md,
        intraday_quotes=intraday_quotes,
        vix_by_date=vix_by_date,
    )


def main() -> int:
    etf_syms = sorted(
        set(BENCHMARK_ETFS)
        | set(GICS_SECTOR_ETFS)
        | set(SUB_INDUSTRY_ETFS)
        | set(SECTOR_11_UNIVERSE)
        | {"SCHD", "TLT", "SGOV"}
    )
    all_syms = sorted(set(etf_syms) | set(CROSS_SECTOR_LIQUID_SEED))
    bars_all = {s: load_daily_bars(s, allow_remote=False) for s in all_syms}

    preset = MERITZ_COST_PRESETS["meritz_2027_prime_gt10b"]
    cfg_2bp = BacktestConfig(
        fee_bps=preset["fee_bps"],
        spread_bps=preset["spread_bps"],
        slippage_bps=preset["slippage_bps"],
        partial_fill_rate=0.95,
    )

    ds_9y = build_real_dataset("9Y", bars_all, etf_syms, "2017-01-01", "2026-12-16")
    idx_2018 = next(i for i, d in enumerate(ds_9y.dates) if d >= "2018-01-01")
    idx_2022 = next(i for i, d in enumerate(ds_9y.dates) if d >= "2022-01-01")
    idx_2025 = next(i for i, d in enumerate(ds_9y.dates) if d >= "2025-01-01")

    spy_5y = benchmark_buy_and_hold(ds_9y, "SPY", start_idx=idx_2022)
    qqq_5y = benchmark_buy_and_hold(ds_9y, "QQQ", start_idx=idx_2022)
    print("=== 5Y Real-Data Walk-Forward (2022~2026, Meritz 2027 PRIME 2bp) ===")
    print(f"  SPY B&H           | 5Y={spy_5y['return_pct']:+7.2f}% (MDD {spy_5y['mdd_pct']:6.2f}%, Sh {spy_5y['sharpe']:+5.2f})")
    print(f"  QQQ B&H           | 5Y={qqq_5y['return_pct']:+7.2f}% (MDD {qqq_5y['mdd_pct']:6.2f}%, Sh {qqq_5y['sharpe']:+5.2f})")

    strategies = [
        ("edm_4etf_weekly", lambda: get_strategy("etf_dual_momentum", params={"use_etf_api_dynamic_universe": False, "eval_frequency": "weekly"})),
        ("edm_4etf_monthly", lambda: get_strategy("etf_dual_momentum", params={"use_etf_api_dynamic_universe": False, "eval_frequency": "monthly"})),
        ("edm_11sec_monthly", lambda: get_strategy("etf_dual_momentum", params={"use_etf_api_dynamic_universe": False, "universe": SECTOR_11_UNIVERSE, "top_n": 3, "eval_frequency": "monthly"})),
        ("intraday_v3", lambda: IntradayMarketReactiveStrategy(params={"universe": [s for s in etf_syms if s in ds_9y.market_data]})),
    ]
    for label, make_fn in strategies:
        r_is = run_strategy_backtest(make_fn(), ds_9y, start_idx=idx_2022, end_idx=idx_2025, config=cfg_2bp)
        r_oos = run_strategy_backtest(make_fn(), ds_9y, start_idx=idx_2025, config=cfg_2bp)
        r_5y = run_strategy_backtest(make_fn(), ds_9y, start_idx=idx_2022, config=cfg_2bp)
        r_9y = run_strategy_backtest(make_fn(), ds_9y, start_idx=idx_2018, config=cfg_2bp)
        print(
            f"  {label:18s} | IS(22-24)={r_is.total_return_pct:+6.2f}% | OOS(25-26)={r_oos.total_return_pct:+6.2f}% "
            f"| 5Y={r_5y.total_return_pct:+7.2f}% (MDD {r_5y.max_drawdown_pct:6.2f}%, Sh {r_5y.sharpe_ratio:+5.2f}, tr={r_5y.trade_count:3d}) "
            f"| 9Y(18-26)={r_9y.total_return_pct:+7.2f}% (MDD {r_9y.max_drawdown_pct:6.2f}%, Sh {r_9y.sharpe_ratio:+5.2f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
