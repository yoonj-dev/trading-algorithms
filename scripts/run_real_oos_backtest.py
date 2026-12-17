"""Reproducible Real-Data IS/OOS Walk-Forward & Multi-Strategy Diagnostic Runner.

Reads locally cached daily bars strictly read-only from:
  - /Users/yoonj/workspace/stock-api/data/*.json (805 US tickers, 1Y full OHLCV)
  - /Users/yoonj/workspace/etf-api/data/series_cache/US_*_1d_adjusted.json (414 US ETFs, 10Y)
  - /Users/yoonj/workspace/stock-api/top_picks_tracker.json (point-in-time 2M quant picks)

Zero network calls, zero secrets touched, zero DB mutations.

Usage:
    /Users/yoonj/workspace/meritz-trading/.venv/bin/python \
        /Users/yoonj/workspace/trading-algorithms/scripts/run_real_oos_backtest.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TRADING_ALGO_REPO = Path("/Users/yoonj/workspace/trading-algorithms")
MERITZ_REPO = Path("/Users/yoonj/workspace/meritz-trading")
STOCK_API_DIR = Path("/Users/yoonj/workspace/stock-api")
ETF_API_DIR = Path("/Users/yoonj/workspace/etf-api")

DEFAULT_DIAG_DIR = Path(
    "/Users/yoonj/.gemini/antigravity/scratch/teamwork/"
    "2c97e70e-70c5-4d47-931a-9d7fc071e98b/.agents/teamwork/"
    "teamwork_orchestrator_r1/diagnostics"
)

if str(TRADING_ALGO_REPO) not in sys.path:
    sys.path.insert(0, str(TRADING_ALGO_REPO))
if str(MERITZ_REPO) not in sys.path:
    sys.path.insert(0, str(MERITZ_REPO))

from trading_algorithms.config_schema import validate_multi_strategy_config  # noqa: E402
from trading_algorithms.evaluation import (  # noqa: E402
    MERITZ_COST_PRESETS,
    _daily_returns_from_curve,
    _pearson_corr,
)
from trading_algorithms.models import (  # noqa: E402
    AccountRiskState,
    BacktestConfig,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    OrderIntent,
    PortfolioState,
    Position,
)
from trading_algorithms.portfolio_risk import (  # noqa: E402
    PortfolioCoordinator,
    StrategySlot,
)
from trading_algorithms.regime import (  # noqa: E402
    BENCHMARK_ETFS,
    evaluate_market_regime,
)
from trading_algorithms.strategies import get_strategy  # noqa: E402
from trading_algorithms.strategies.base import BaseStrategy, STATIC_EXCHANGE_MAP  # noqa: E402
from trading_algorithms.universe import (  # noqa: E402
    CROSS_SECTOR_LIQUID_SEED,
    GICS_SECTOR_ETFS,
    LEVERAGED_INTRADAY_ETFS,
    SUB_INDUSTRY_ETFS,
    is_leveraged_etf,
)

SECTOR_11_UNIVERSE = ["SPY", "QQQ", "XLK", "SMH", "XLF", "XLI", "XLV", "XLE", "XLP", "XLU", "GLD"]
SWING_UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "AMD", "ORCL", "COST"]

# Exact production stance=100 configuration from meritz-trading/data/trading.db (SPEC §1.1)
PROD_STANCE100_SPECS: list[dict[str, Any]] = [
    {
        "strategy_id": "intraday_market_reactive",
        "alloc": 0.3137,
        "priority": 10,
        "risk_budget_pct": 1.8,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.3137,
            "max_positions": 6,
            "position_size_pct": 0.18,
            "risk_per_trade_pct": 1.15,
            "use_risk_based_sizing": True,
            "enable_leveraged_intraday_sleeve": True,
            "leveraged_etfs": ["SOXL", "TQQQ", "TECL", "QLD"],
            "leveraged_sleeve_target_pct": 0.15,
            "max_leveraged_exposure_pct": 0.15,
            "leveraged_hard_stop_pct": 2.5,
            "leveraged_trailing_stop_pct": 1.2,
            "leveraged_take_profit_pct": 6.0,
            "hard_stop_pct": 3.5,
            "atr_stop_mult": 1.5,
            "take_profit_pct": 9.0,
            "trailing_activate_pct": 2.0,
            "trailing_stop_pct": 2.0,
            "tight_trailing_activate_pct": 5.0,
            "tight_trailing_stop_pct": 1.2,
            "enable_laggard_cut": True,
            "upgrade_persistence": 2,
            "vix_defensive_threshold": 26.0,
            "vix_crisis_threshold": 32.0,
            "est_roundtrip_cost_bps": 22.0,
            "strict_live_quotes": True,
            "require_quote_timestamp": False,
            "enforce_feed_freshness": False,
        },
    },
    {
        "strategy_id": "ontap_quant_picks",
        "alloc": 0.2029,
        "priority": 15,
        "risk_budget_pct": 1.4,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.2029,
            "max_positions": 6,
            "position_size_pct": 0.22,
            "min_quant_score": 80.0,
            "min_risk_reward": 1.2,
            "exclude_high_chasing_risk": True,
            "min_holding_days": 1,
            "cooldown_days": 1,
            "fallback_stop_loss_pct": 4.0,
            "fallback_take_profit_pct": 10.0,
            "vix_max": 28.0,
            "enforce_feed_freshness": False,
            "max_quote_age_seconds": 86400.0,
        },
    },
    {
        "strategy_id": "relative_strength_rotation",
        "alloc": 0.1845,
        "priority": 20,
        "risk_budget_pct": 1.4,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.1845,
            "entry_top_n": 3,
            "exit_rank_threshold": 8,
            "min_rotation_score_delta": 6.0,
            "min_holding_days": 3,
            "max_holding_days": 20,
            "min_rs_score": 45.0,
            "hard_stop_pct": 6.5,
            "atr_stop_mult": 2.0,
        },
    },
    {
        "strategy_id": "volatility_contraction_breakout",
        "alloc": 0.1383,
        "priority": 25,
        "risk_budget_pct": 1.2,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.1383,
            "max_positions": 4,
            "position_size_pct": 0.25,
            "max_atr_contraction_ratio": 0.85,
            "max_bb_width_pct": 14.0,
            "max_base_depth_pct": 18.0,
            "min_breakout_vol_ratio": 1.3,
            "base_lookback_days": 15,
            "max_stop_loss_pct": 7.0,
            "max_holding_days": 30,
        },
    },
    {
        "strategy_id": "short_term_mean_reversion",
        "alloc": 0.0553,
        "priority": 28,
        "risk_budget_pct": 0.8,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.0553,
            "max_positions": 3,
            "position_size_pct": 0.30,
            "rsi2_max": 15.0,
            "rsi5_max": 28.0,
            "min_atr_drop_mult": 1.8,
            "require_bounce_confirmation": True,
            "min_bounce_from_low_pct": 0.5,
            "hard_stop_pct": 4.0,
            "max_holding_days": 5,
            "allow_averaging_down": False,
        },
    },
    {
        "strategy_id": "swing_trend_following",
        "alloc": 0.0553,
        "priority": 30,
        "risk_budget_pct": 1.2,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.0553,
            "universe": list(SWING_UNIVERSE),
            "fast_ma": 20,
            "slow_ma": 50,
            "breakout_lookback": 20,
            "atr_stop_mult": 1.8,
            "atr_trail_mult": 2.0,
            "max_stop_loss_pct": 8.0,
            "min_breakout_volume_ratio": 1.15,
            "min_breakout_close_loc": 0.5,
            "max_positions": 4,
            "position_size_pct": 0.22,
            "min_quant_score": 80.0,
            "vix_max": 28.0,
            "enforce_feed_freshness": False,
        },
    },
    {
        "strategy_id": "bear_market_tactical",
        "alloc": 0.0500,
        "priority": 14,
        "risk_budget_pct": 0.5,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.0500,
            "inverse_1x_universe": ["SH", "PSQ", "RWM"],
            "enable_leveraged_inverse": False,
            "min_bear_signals": 4,
            "vix_min_for_bear": 26.0,
            "squeeze_stop_pct_1x": 1.8,
            "trailing_stop_pct_1x": 1.5,
            "max_positions": 1,
        },
    },
]

# M2 Data-Driven Recommended stance=100 configuration (R3 compliant, allocations sum to 1.0000)
M2_COORDINATOR_KWARGS: dict[str, Any] = {
    "max_portfolio_open_risk_pct": 25.0,
    "max_gross_exposure_pct": 0.98,
    "max_sector_exposure_pct": 0.65,
    "max_sub_industry_exposure_pct": 0.50,
    "max_leveraged_exposure_pct": 0.15,
    "apply_regime_suitability": True,
    "exempt_leveraged_from_sector_caps": True,
}

M2_RECOMMENDED_STANCE100_SPECS: list[dict[str, Any]] = [
    {
        "strategy_id": "relative_strength_rotation",
        "alloc": 0.4500,
        "priority": 10,
        "risk_budget_pct": None,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.4500,
            "universe": list(CROSS_SECTOR_LIQUID_SEED),
            "entry_top_n": 3,
            "exit_rank_threshold": 8,
            "min_rotation_score_delta": 6.0,
            "min_holding_days": 3,
            "max_holding_days": 20,
            "min_rs_score": 45.0,
            "hard_stop_pct": 6.5,
            "atr_stop_mult": 2.0,
            "enable_trailing_stop": False,
            "market_trend_sma_period": 100,
            "vix_max_entry": 26.0,
            "min_slot_usd": 800.0,
        },
    },
    {
        "strategy_id": "etf_dual_momentum",
        "alloc": 0.3500,
        "priority": 15,
        "risk_budget_pct": None,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.3500,
            "universe": list(SECTOR_11_UNIVERSE),
            "safe_asset": "SGOV",
            "top_n": 3,
            "eval_frequency": "weekly",
            "momentum_weights": {"63": 0.34, "126": 0.33, "252": 0.33},
            "score_hysteresis_pct": 5.0,
            "rebalance_drift_threshold_pct": 5.0,
            "vix_risk_off_threshold": 28.0,
            "enable_emergency_risk_reduction": True,
            "emergency_on_crisis_only_in_bear": True,
            "use_etf_api_dynamic_universe": False,
            "use_etf_api_consensus": False,
            "use_etf_api_regime_filter": True,
            "enforce_feed_freshness": False,
        },
    },
    {
        "strategy_id": "leveraged_trend_sleeve",
        "alloc": 0.1500,
        "priority": 24,
        "risk_budget_pct": None,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.1500,
            "leveraged_sleeve_target_pct": 0.12,
            "max_leveraged_exposure_pct": 0.15,
            "candidates": [["TQQQ", "QQQ"], ["TECL", "XLK"]],
            "safe_asset": "BIL",
            "park_in_safe_asset": True,
            "fast_sma": 10,
            "med_sma": 20,
            "slow_sma": 50,
            "mom_short_days": 21,
            "mom_mid_days": 63,
            "vix_max_entry": 25.0,
            "vix_emergency_exit": 30.0,
            "hard_stop_pct": 10.0,
            "trailing_stop_pct": 10.0,
            "switch_hysteresis_pct": 3.0,
            "strict_live_quotes": True,
            "require_quote_timestamp": False,
        },
    },
    {
        "strategy_id": "bear_market_tactical",
        "alloc": 0.0500,
        "priority": 14,
        "risk_budget_pct": None,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.0500,
            "inverse_1x_universe": ["SH", "PSQ", "RWM"],
            "enable_leveraged_inverse": False,
            "min_bear_signals": 4,
            "vix_min_for_bear": 26.0,
            "squeeze_stop_pct_1x": 3.5,
            "trailing_stop_pct_1x": 2.5,
            "sharp_bounce_pct": 2.0,
            "require_structural_bear": True,
            "exit_above_spy_sma20": True,
            "max_positions": 1,
        },
    },
]


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _parse_stock_api_file(path: Path) -> list[OHLCVBar]:
    try:
        payload = json.loads(path.read_bytes())
    except Exception:
        return []
    candles = payload.get("candles") if isinstance(payload, dict) else None
    raw = candles.get("1d") if isinstance(candles, dict) else None
    if not isinstance(raw, list):
        return []
    out: list[OHLCVBar] = []
    for r in raw:
        if not isinstance(r, dict):
            continue
        t = r.get("time") or r.get("date") or r.get("d")
        if not isinstance(t, str) or len(t) < 10:
            continue
        c = _safe_float(r.get("Close") if "Close" in r else r.get("close"))
        if c is None or c <= 0:
            continue
        o = _safe_float(r.get("Open") if "Open" in r else r.get("open"))
        h = _safe_float(r.get("High") if "High" in r else r.get("high"))
        l = _safe_float(r.get("Low") if "Low" in r else r.get("low"))
        v = _safe_float(r.get("Volume") if "Volume" in r else r.get("volume"))
        out.append(
            OHLCVBar(
                date=t[:10],
                open=o if (o is not None and o > 0) else c,
                high=h if (h is not None and h > 0) else c,
                low=l if (l is not None and l > 0) else c,
                close=c,
                volume=v if (v is not None and v >= 0) else 0.0,
                rsi=_safe_float(r.get("rsi")),
                mfi=_safe_float(r.get("mfi")),
            )
        )
    out.sort(key=lambda b: b.date)
    return out


def _parse_etf_api_series(path: Path) -> list[OHLCVBar]:
    try:
        payload = json.loads(path.read_bytes())
    except Exception:
        return []
    raw = payload.get("series") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        return []
    out: list[OHLCVBar] = []
    for r in raw:
        if not isinstance(r, dict):
            continue
        d = r.get("d") or r.get("date")
        c = _safe_float(r.get("c") if "c" in r else r.get("close"))
        if isinstance(d, str) and len(d) >= 10 and c is not None and c > 0:
            out.append(OHLCVBar(date=d[:10], open=c, high=c, low=c, close=c, volume=0.0))
    out.sort(key=lambda b: b.date)
    return out


def _merge_stock_and_etf(stock_bars: list[OHLCVBar], series_bars: list[OHLCVBar]) -> list[OHLCVBar]:
    if not stock_bars and not series_bars:
        return []
    merged: dict[str, OHLCVBar] = {}
    for b in series_bars:
        merged[b.date] = b
    for b in stock_bars:
        merged[b.date] = b
    return [merged[d] for d in sorted(merged)]


def _synthesize_inverse_1x(underlying_bars: list[OHLCVBar], annual_expense_pct: float = 0.90) -> list[OHLCVBar]:
    """Synthesize -1x daily inverse ETF bars from underlying bars minus annual expense drag."""
    if not underlying_bars:
        return []
    drag = (annual_expense_pct / 100.0) / 252.0
    nav = 100.0
    out: list[OHLCVBar] = []
    prev_c = underlying_bars[0].close
    for idx, b in enumerate(underlying_bars):
        if idx == 0 or prev_c <= 0:
            out.append(OHLCVBar(date=b.date, open=nav, high=nav, low=nav, close=nav, volume=5_000_000.0))
            prev_c = b.close
            continue
        r_close = (b.close / prev_c) - 1.0
        r_open = ((b.open if b.open > 0 else b.close) / prev_c) - 1.0
        r_high = ((b.high if b.high > 0 else b.close) / prev_c) - 1.0
        r_low = ((b.low if b.low > 0 else b.close) / prev_c) - 1.0
        open_px = max(0.5, nav * (1.0 - r_open - drag * 0.3))
        close_px = max(0.5, nav * (1.0 - r_close - drag))
        inv_from_low = max(0.5, nav * (1.0 - r_low - drag))
        inv_from_high = max(0.5, nav * (1.0 - r_high - drag))
        high_px = max(open_px, close_px, inv_from_low, inv_from_high)
        low_px = min(open_px, close_px, inv_from_low, inv_from_high)
        out.append(
            OHLCVBar(
                date=b.date,
                open=round(open_px, 4),
                high=round(high_px, 4),
                low=round(low_px, 4),
                close=round(close_px, 4),
                volume=5_000_000.0,
            )
        )
        nav = close_px
        prev_c = b.close
    return out


def _backfill_sgov_with_bil(sgov_bars: list[OHLCVBar], bil_bars: list[OHLCVBar]) -> list[OHLCVBar]:
    """Chain BIL returns backward before SGOV's inception (2020-06-01) so 10Y Testbed B has a continuous T-bill safe asset."""
    if not sgov_bars:
        return list(bil_bars)
    if not bil_bars:
        return list(sgov_bars)
    first_sgov_date = sgov_bars[0].date
    first_sgov_px = sgov_bars[0].close
    bil_map = {b.date: b for b in bil_bars}
    if first_sgov_date not in bil_map:
        return list(sgov_bars)
    scale = first_sgov_px / bil_map[first_sgov_date].close
    pre = [
        OHLCVBar(
            date=b.date,
            open=round(b.close * scale, 4),
            high=round(b.close * scale, 4),
            low=round(b.close * scale, 4),
            close=round(b.close * scale, 4),
            volume=b.volume,
        )
        for b in bil_bars
        if b.date < first_sgov_date
    ]
    return pre + list(sgov_bars)


def load_all_real_market_data() -> tuple[dict[str, list[OHLCVBar]], dict[str, list[OHLCVBar]], dict[str, Any]]:
    """Load Testbed A (805 stock-api + merged etf-api + -1x proxy) and Testbed B (10Y etf-api + -1x proxy)."""
    stock_dir = STOCK_API_DIR / "data"
    etf_dir = ETF_API_DIR / "data" / "series_cache"

    stock_map: dict[str, list[OHLCVBar]] = {}
    for p in sorted(stock_dir.glob("*.json")):
        sym = p.stem.strip().upper()
        bars = _parse_stock_api_file(p)
        if bars:
            stock_map[sym] = bars

    etf_map: dict[str, list[OHLCVBar]] = {}
    for p in sorted(etf_dir.glob("US_*_1d_adjusted.json")):
        sym = p.stem.removeprefix("US_").removesuffix("_1d_adjusted").strip().upper()
        bars = _parse_etf_api_series(p)
        if bars:
            etf_map[sym] = bars

    # Backfill SGOV pre-2020-06-01 with BIL return chain in etf_map
    if "SGOV" in etf_map and "BIL" in etf_map:
        etf_map["SGOV"] = _backfill_sgov_with_bil(etf_map["SGOV"], etf_map["BIL"])

    # Testbed A: all stock_map symbols, merged with 10Y etf_map history where available + missing ETFs (QLD, TECL, SGOV, etc.)
    testbed_a: dict[str, list[OHLCVBar]] = {}
    all_a_syms = set(stock_map.keys()) | {
        "SPY", "QQQ", "IWM", "QLD", "TECL", "SOXL", "TQQQ", "SGOV", "TLT", "GLD", "SCHD", "BIL",
        *GICS_SECTOR_ETFS.keys(), *SUB_INDUSTRY_ETFS.keys(),
    }
    for sym in sorted(all_a_syms):
        sb = stock_map.get(sym, [])
        eb = etf_map.get(sym, [])
        merged = _merge_stock_and_etf(sb, eb)
        if merged:
            testbed_a[sym] = merged

    # Synthesize -1x inverse ETFs (SH, PSQ, RWM) for Testbed A (from merged SPY/QQQ/IWM) and Testbed B (from 10Y etf_map)
    for inv_sym, base_sym in (("SH", "SPY"), ("PSQ", "QQQ"), ("RWM", "IWM")):
        if base_sym in testbed_a:
            testbed_a[inv_sym] = _synthesize_inverse_1x(testbed_a[base_sym])
        if base_sym in etf_map:
            etf_map[inv_sym] = _synthesize_inverse_1x(etf_map[base_sym])

    meta = {
        "stock_api_tickers": len(stock_map),
        "etf_api_tickers": len(etf_map),
        "testbed_a_tickers": len(testbed_a),
        "spy_1y_range": [stock_map["SPY"][0].date, stock_map["SPY"][-1].date, len(stock_map["SPY"])],
        "spy_10y_range": [etf_map["SPY"][0].date, etf_map["SPY"][-1].date, len(etf_map["SPY"])],
    }
    return testbed_a, etf_map, meta


def load_point_in_time_top_picks(
    bars_by_sym: dict[str, list[OHLCVBar]],
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Build zero-lookahead point-in-time `top_picks` replay map from `top_picks_tracker.json`.

    Strict leak-free rules:
      - Filter `signal_date <= as_of` and active as of `as_of` (`not exit_date or exit_date > as_of`).
      - Normalize `passed_gate=True`, `target=target_price`, `entry_reference=entry_price`.
      - Compute `chasing_risk` strictly from prior bars `date < as_of`.
      - Mask ALL future outcome fields (`exit_date`, `exit_price`, `final_return_pct`, `exit_reason`,
        `max_price`, `min_price`, `last_updated_session`, `current_price`, `return_pct`, etc.).
    """
    tracker_path = STOCK_API_DIR / "top_picks_tracker.json"
    raw = json.loads(tracker_path.read_bytes())
    raw_items: list[dict[str, Any]] = []
    if isinstance(raw.get("active_picks"), dict):
        raw_items.extend(raw["active_picks"].values())
    if isinstance(raw.get("history_picks"), list):
        raw_items.extend(raw["history_picks"])

    # Pre-index close map for prior-day chasing_risk calculation
    sorted_bars: dict[str, tuple[list[str], list[OHLCVBar]]] = {}
    for sym, bs in bars_by_sym.items():
        sorted_bars[sym] = ([b.date for b in bs], bs)

    spy_dates = [b.date for b in bars_by_sym.get("SPY", []) if "2026-10-21" <= b.date <= "2026-12-16"]
    picks_by_date: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for as_of in spy_dates:
        by_hz: dict[str, list[dict[str, Any]]] = {"short_term": [], "mid_term": [], "overall": [], "long_term": []}
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
            if not sym or sym not in sorted_bars:
                continue
            sig_d = str(item.get("signal_date") or item.get("entry_date") or "")[:10]
            if not sig_d or sig_d > as_of:
                continue
            exit_d = str(item.get("exit_date") or "")[:10]
            if exit_d and exit_d <= as_of:
                continue
            hz = str(item.get("horizon") or "short_term").strip()
            if hz not in by_hz:
                by_hz[hz] = []

            # Point-in-time chasing_risk from strictly prior bars (< as_of)
            chasing = "LOW"
            dates_l, bs_l = sorted_bars[sym]
            idx = bisect_left(dates_l, as_of)
            if idx >= 6:
                c_prev = bs_l[idx - 1].close
                c_5d = bs_l[idx - 6].close
                if c_5d > 0 and ((c_prev / c_5d) - 1.0) * 100.0 > 12.0:
                    chasing = "HIGH"

            target_px = _safe_float(item.get("target_price"))
            entry_px = _safe_float(item.get("entry_price"))
            stop_px = _safe_float(item.get("stop_loss"))
            rrr = _safe_float(item.get("risk_reward_ratio"))
            score = _safe_float(item.get("score")) or 0.0
            by_hz[hz].append(
                {
                    "ticker": sym,
                    "symbol": sym,
                    "score": score,
                    "passed_gate": True,
                    "horizon": hz,
                    "signal_date": sig_d,
                    "chasing_risk": chasing,
                    "strategy_tag": str(item.get("strategy_tag") or ""),
                    "reference_levels": {
                        "entry_reference": entry_px,
                        "stop_loss": stop_px,
                        "target": target_px,
                        "risk_reward_ratio": rrr,
                    },
                    "stop_loss": stop_px,
                    "target": target_px,
                    "risk_reward_ratio": rrr,
                }
            )
        for hz in by_hz:
            by_hz[hz].sort(key=lambda x: (-x["score"], x["ticker"]))
        picks_by_date[as_of] = by_hz

    summary = {
        "replay_start": spy_dates[0] if spy_dates else "",
        "replay_end": spy_dates[-1] if spy_dates else "",
        "replay_days": len(spy_dates),
        "raw_tracker_metadata": raw.get("metadata", {}),
        "avg_active_picks_per_day": round(
            sum(sum(len(v) for v in d.values()) for d in picks_by_date.values()) / max(1, len(picks_by_date)), 1
        ),
    }
    return picks_by_date, summary


@dataclass
class IndexedMarketData:
    dates: list[str]
    bars_by_sym: dict[str, list[OHLCVBar]]
    dates_by_sym: dict[str, list[str]]
    bar_map_by_sym: dict[str, dict[str, OHLCVBar]]
    prev_close_map: dict[str, dict[str, float]]
    vix_by_date: dict[str, float]


def build_indexed_market_data(bars_by_sym: dict[str, list[OHLCVBar]]) -> IndexedMarketData:
    spy_bars = bars_by_sym.get("SPY", [])
    dates = [b.date for b in spy_bars]
    dates_by_sym: dict[str, list[str]] = {}
    bar_map_by_sym: dict[str, dict[str, OHLCVBar]] = {}
    prev_close_map: dict[str, dict[str, float]] = {}

    for sym, bs in bars_by_sym.items():
        dates_by_sym[sym] = [b.date for b in bs]
        bmap: dict[str, OHLCVBar] = {}
        pmap: dict[str, float] = {}
        prev_c: float | None = None
        for b in bs:
            bmap[b.date] = b
            if prev_c is not None:
                pmap[b.date] = prev_c
            prev_c = b.close
        bar_map_by_sym[sym] = bmap
        prev_close_map[sym] = pmap

    vix_by_date: dict[str, float] = {}
    rets: list[float] = []
    for i, b in enumerate(spy_bars):
        # Zero-lookahead VIX proxy using strictly prior returns (< b.date)
        if len(rets) >= 20:
            w = rets[-20:]
            m = sum(w) / 20.0
            var = sum((x - m) ** 2 for x in w) / 19.0
            vix_by_date[b.date] = round(max(10.0, min(65.0, math.sqrt(var) * math.sqrt(252.0) * 100.0)), 2)
        else:
            vix_by_date[b.date] = 16.0
        if i > 0 and spy_bars[i - 1].close > 0:
            rets.append((b.close / spy_bars[i - 1].close) - 1.0)

    return IndexedMarketData(
        dates=dates,
        bars_by_sym=bars_by_sym,
        dates_by_sym=dates_by_sym,
        bar_map_by_sym=bar_map_by_sym,
        prev_close_map=prev_close_map,
        vix_by_date=vix_by_date,
    )


def compute_bh_metrics(
    imd: IndexedMarketData,
    symbol: str,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    bs = [b for b in imd.bars_by_sym.get(symbol, []) if start_date <= b.date <= end_date]
    if len(bs) < 2:
        return {"return_pct": 0.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "sortino": 0.0, "calmar": 0.0}
    start_px = bs[0].close
    peak = start_px
    mdd = 0.0
    rets: list[float] = []
    for i, b in enumerate(bs):
        peak = max(peak, b.close)
        dd = ((b.close / peak) - 1.0) * 100.0
        mdd = min(mdd, dd)
        if i > 0 and bs[i - 1].close > 0:
            rets.append((b.close / bs[i - 1].close) - 1.0)
    ret_pct = ((bs[-1].close / start_px) - 1.0) * 100.0
    cagr = (((bs[-1].close / start_px) ** (252.0 / max(1, len(bs) - 1))) - 1.0) * 100.0
    mean_r = sum(rets) / len(rets)
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1))
    dd_dev = math.sqrt(sum(min(0.0, r) ** 2 for r in rets) / len(rets))
    sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    sortino = (mean_r / dd_dev) * math.sqrt(252.0) if dd_dev > 1e-12 else 0.0
    calmar = (cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    return {
        "return_pct": round(ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
    }


def _build_quotes_for_day(
    imd: IndexedMarketData,
    d_str: str,
    fill_at: str,
    universe_hint: set[str],
) -> dict[str, LiveQuote]:
    quotes: dict[str, LiveQuote] = {}
    for sym in universe_hint:
        b = imd.bar_map_by_sym.get(sym, {}).get(d_str)
        if b is None or b.close <= 0:
            continue
        prev_c = imd.prev_close_map.get(sym, {}).get(d_str)
        if fill_at == "open_only":
            # Strictly leak-free intraday open snapshot: ONLY open price + prior close (NO close/H/L/V/VWAP)
            o = b.open if b.open > 0 else b.close
            chg = ((o / prev_c) - 1.0) * 100.0 if (prev_c and prev_c > 0) else 0.0
            quotes[sym] = LiveQuote(
                symbol=sym,
                price=o,
                prev_close=prev_c,
                open_price=o,
                high_price=None,
                low_price=None,
                change_pct=round(chg, 4),
                volume=None,
                vwap=None,
                as_of=f"{d_str}T14:30:00+00:00",
                source="open_only_proxy",
            )
        else:
            # Completed bar t snapshot (used at EOD t -> fills at t+1 next_open, or close mode)
            o = b.open if b.open > 0 else b.close
            h = b.high if b.high > 0 else b.close
            l = b.low if b.low > 0 else b.close
            c = b.close
            chg = ((c / prev_c) - 1.0) * 100.0 if (prev_c and prev_c > 0) else 0.0
            vwap = (o + h + l + c) / 4.0
            half_sp = c * 0.0002
            quotes[sym] = LiveQuote(
                symbol=sym,
                price=c,
                prev_close=prev_c or o,
                open_price=o,
                high_price=h,
                low_price=l,
                change_pct=round(chg, 4),
                volume=b.volume if b.volume > 0 else None,
                bid=round(c - half_sp, 4),
                ask=round(c + half_sp, 4),
                vwap=round(vwap, 4),
                as_of=f"{d_str}T20:00:00+00:00",
                source="eod_completed_bar",
            )
    return quotes


def simulate_real_backtest(
    imd: IndexedMarketData,
    strategy_specs: list[dict[str, Any]],
    *,
    start_date: str,
    end_date: str,
    cost_preset_name: str = "meritz_2027_prime_gt10b",
    initial_capital_usd: float = 10000.0,
    fill_at: str = "next_open",  # "next_open" | "open_only" | "close"
    coordination_mode: str = "uncoordinated",  # "uncoordinated" | "coordinated" | "single"
    flatten_leveraged_eod: bool = True,
    leveraged_cost_mult: float = 1.5,
    top_picks_by_date: dict[str, dict[str, list[dict[str, Any]]]] | None = None,
    coordinator_kwargs: dict[str, Any] | None = None,
    universe_symbols_hint: set[str] | None = None,
) -> dict[str, Any]:
    """Fast, zero-lookahead multi-strategy or single-strategy real-data backtest."""
    preset = MERITZ_COST_PRESETS[cost_preset_name]
    comm_rate = preset["fee_bps"] / 10000.0
    half_spread_rate = (preset["spread_bps"] / 2.0) / 10000.0
    slip_rate = preset["slippage_bps"] / 10000.0
    sell_sec_rate = preset.get("sell_sec_bps", 0.206) / 10000.0

    eval_dates = [d for d in imd.dates if start_date <= d <= end_date]
    if len(eval_dates) < 2:
        return {"error": "insufficient_dates", "start_date": start_date, "end_date": end_date}

    # Build strategy instances
    slots: list[StrategySlot] = []
    strat_objs: list[tuple[dict[str, Any], BaseStrategy]] = []
    for sp in strategy_specs:
        sid = sp["strategy_id"]
        params = dict(sp.get("params") or {})
        strat = get_strategy(sid, params=params)
        strat_objs.append((sp, strat))
        slots.append(
            StrategySlot(
                strategy=strat,
                enabled=bool(params.get("enabled", True)),
                priority=int(sp.get("priority", 10)),
                capital_allocation_pct=float(sp.get("alloc", params.get("capital_allocation_pct", 1.0))),
                risk_budget_pct=sp.get("risk_budget_pct"),
            )
        )

    coordinator = (
        PortfolioCoordinator(slots, **(coordinator_kwargs or {}))
        if coordination_mode == "coordinated"
        else None
    )

    # Precompute active symbols for LiveQuote construction
    if universe_symbols_hint is not None:
        quote_syms = set(universe_symbols_hint)
    else:
        quote_syms = set(BENCHMARK_ETFS) | set(GICS_SECTOR_ETFS.keys()) | set(SUB_INDUSTRY_ETFS.keys())
        quote_syms |= set(LEVERAGED_INTRADAY_ETFS.keys()) | set(CROSS_SECTOR_LIQUID_SEED) | set(SWING_UNIVERSE)
        quote_syms |= {"SH", "PSQ", "RWM", "SQQQ", "SOXS", "SPXS", "TZA", "SGOV", "TLT", "GLD", "SCHD", "BIL"}
        for _sp, st in strat_objs:
            for s in st.params.get("universe") or []:
                quote_syms.add(str(s).strip().upper())

    cash = float(initial_capital_usd)
    positions: dict[str, Position] = {}
    equity_curve: list[dict[str, Any]] = []
    daily_returns: list[float] = []
    exposures: list[float] = []
    lev_exposures: list[float] = []
    intraday_lev_exposures: list[float] = []
    lev_trade_count = 0
    trade_pnls: list[float] = []

    total_comm = 0.0
    total_sec = 0.0
    total_spread = 0.0
    total_slip = 0.0
    total_traded = 0.0
    trade_count = 0

    strat_realized_pnl: dict[str, float] = {sp["strategy_id"]: 0.0 for sp in strategy_specs}
    strat_trade_count: dict[str, int] = {sp["strategy_id"]: 0 for sp in strategy_specs}
    rejections_by_reason: dict[str, int] = {}
    duplicate_buy_conflicts = 0
    sell_buy_conflicts = 0
    dropped_zero_qty = 0

    regime_history: list[dict[str, Any]] = []
    last_regime_dict: dict[str, Any] = {}
    prev_equity = cash

    # For fill_at == "next_open", signal generated at end of day t executes at day t+1 open.
    # So we iterate t_idx = 0..len(eval_dates)-2 when next_open, or 0..len(eval_dates)-1 for open_only / close.
    n_eval = len(eval_dates) - 1 if fill_at == "next_open" else len(eval_dates)

    for idx_t in range(n_eval):
        d_sig = eval_dates[idx_t]
        d_exec = eval_dates[idx_t + 1] if fill_at == "next_open" else d_sig

        # Include any top_picks symbols in quote_syms dynamically for this date
        day_tp = top_picks_by_date.get(d_sig, {}) if top_picks_by_date else {}
        day_q_syms = set(quote_syms) | set(positions.keys())
        for hz_items in day_tp.values():
            for item in hz_items:
                t = str(item.get("ticker") or "").strip().upper()
                if t:
                    day_q_syms.add(t)

        # Zero-lookahead bar slicing (only slice active symbols + trailing >=320 bars for O(1) indicator cost):
        # Extend start earlier if any open position was entered before the 320-bar window (for count_trading_days_since).
        earliest_pos_date = min((p.entry_date[:10] for p in positions.values() if p.entry_date), default=None)
        past_bars: dict[str, list[OHLCVBar]] = {}
        for sym in day_q_syms:
            bs = imd.bars_by_sym.get(sym)
            if not bs:
                continue
            ds = imd.dates_by_sym[sym]
            end_i = bisect_left(ds, d_sig) if fill_at == "open_only" else bisect_right(ds, d_sig)
            start_i = max(0, end_i - 320)
            if earliest_pos_date and start_i > 0 and ds[start_i] > earliest_pos_date:
                start_i = max(0, bisect_left(ds, earliest_pos_date) - 5)
            past_bars[sym] = bs[start_i:end_i]

        day_quotes = _build_quotes_for_day(imd, d_sig, fill_at, day_q_syms)
        ctx = MarketContext(
            fetched_at=f"{d_sig}T{'14:30' if fill_at == 'open_only' else '20:00'}:00+00:00",
            vix=imd.vix_by_date.get(d_sig, 18.0),
            top_picks=day_tp,
            live_quotes={s: q.price for s, q in day_quotes.items()},
            live_quote_details=dict(day_quotes),
            market_regime=dict(last_regime_dict),
            regime_history=list(regime_history[-20:]),
            execution_mode="backtest",
        )

        # Mark-to-market positions for signal generation at decision time
        for sym, pos in positions.items():
            q = day_quotes.get(sym)
            if q is not None and q.price > 0:
                pos.current_price = q.price
                pos.market_value_usd = pos.qty * q.price
                pos.unrealized_pnl_usd = (q.price - pos.avg_price) * pos.qty
                pos.peak_price = max(pos.peak_price or q.price, q.price)

        holdings_val = sum(p.market_value_usd for p in positions.values())
        cur_equity = cash + holdings_val
        pf = PortfolioState(
            as_of=d_sig,
            cash_usd=cash,
            buying_power_usd=cash,
            holdings_value_usd=holdings_val,
            total_equity_usd=cur_equity,
            positions=positions,
            account_risk=AccountRiskState(),
        )

        # Generate signals
        if coordinator is not None:
            intents, report = coordinator.coordinate_with_report(d_sig, past_bars, pf, context=ctx)
            for rej in report.rejected_intents:
                r_key = str(rej.get("reason") or "UNKNOWN")
                rejections_by_reason[r_key] = rejections_by_reason.get(r_key, 0) + 1
                if r_key == "DUPLICATE_CROSS_STRATEGY_BUY":
                    duplicate_buy_conflicts += 1
                elif r_key == "CONFLICT_WITH_SELL_SIGNAL":
                    sell_buy_conflicts += 1
        elif coordination_mode == "single":
            intents = strat_objs[0][1].generate_signals(d_sig, past_bars, pf, context=ctx)
        else:
            # Uncoordinated runner.py loop: run all enabled strategies independently on same PortfolioState
            raw_intents: list[OrderIntent] = []
            for _sp, st in strat_objs:
                raw_intents.extend(st.generate_signals(d_sig, past_bars, pf, context=ctx))
            sells = [x for x in raw_intents if x.side == "sell"]
            buys = [x for x in raw_intents if x.side == "buy"]
            sell_syms = {x.symbol.strip().upper() for x in sells}
            seen_buy_syms: set[str] = set()
            for b in buys:
                bs = b.symbol.strip().upper()
                if bs in sell_syms:
                    sell_buy_conflicts += 1
                if bs in seen_buy_syms:
                    duplicate_buy_conflicts += 1
                seen_buy_syms.add(bs)
            intents = sells + buys

        if not ctx.market_regime:
            reg_snap = evaluate_market_regime(d_sig, past_bars, ctx)
            ctx.market_regime = reg_snap.to_dict()
        last_regime_dict = dict(ctx.market_regime)
        r_name = last_regime_dict.get("regime")
        if r_name:
            regime_history.append({"regime": str(r_name), "raw_regime": str(last_regime_dict.get("raw_regime", r_name))})

        # Track zero-qty floor drops (H2) from strategy_diagnostics if needed or estimate on small allocations
        ordered_intents = [x for x in intents if x.side == "sell"] + [x for x in intents if x.side == "buy"]

        # Execute orders on d_exec
        for it in ordered_intents:
            sym = it.symbol.strip().upper()
            exec_bar = imd.bar_map_by_sym.get(sym, {}).get(d_exec)
            if exec_bar is None:
                continue
            ref_px = (
                exec_bar.close
                if fill_at == "close"
                else (exec_bar.open if exec_bar.open > 0 else exec_bar.close)
            )
            if ref_px <= 0:
                continue

            l_mult = leveraged_cost_mult if is_leveraged_etf(sym) else 1.0
            eff_hs = half_spread_rate * l_mult
            eff_slip = slip_rate * l_mult

            if it.side == "sell":
                pos = positions.get(sym)
                if pos is None or pos.qty <= 0:
                    continue
                fill_qty = min(pos.qty, float(it.qty))
                exec_px = ref_px * (1.0 - eff_hs - eff_slip)
                gross = fill_qty * exec_px
                comm = gross * comm_rate
                sec_fee = gross * sell_sec_rate
                total_fee = comm + sec_fee
                total_comm += comm
                total_sec += sec_fee
                total_spread += fill_qty * ref_px * eff_hs
                total_slip += fill_qty * ref_px * eff_slip
                total_traded += gross
                cash += (gross - total_fee)
                pnl = (exec_px - pos.avg_price) * fill_qty - total_fee
                trade_pnls.append(pnl)
                owner = pos.owner_strategy_id or it.strategy_id
                strat_realized_pnl[owner] = strat_realized_pnl.get(owner, 0.0) + pnl
                strat_trade_count[owner] = strat_trade_count.get(owner, 0) + 1
                trade_count += 1
                rem = pos.qty - fill_qty
                if rem <= 1e-6:
                    positions.pop(sym, None)
                else:
                    pos.qty = rem
                    pos.sellable_qty = rem
            else:
                if float(it.qty) < 1.0:
                    dropped_zero_qty += 1
                    continue
                eff_qty = math.floor(float(it.qty))
                exec_px = ref_px * (1.0 + eff_hs + eff_slip)
                gross = eff_qty * exec_px
                comm = gross * comm_rate
                if gross + comm > cash:
                    eff_qty = math.floor(cash / (exec_px * (1.0 + comm_rate)))
                    if eff_qty < 1:
                        continue
                    gross = eff_qty * exec_px
                    comm = gross * comm_rate
                cash -= (gross + comm)
                total_comm += comm
                total_spread += eff_qty * ref_px * eff_hs
                total_slip += eff_qty * ref_px * eff_slip
                total_traded += gross
                trade_count += 1
                if is_leveraged_etf(sym):
                    lev_trade_count += 1
                strat_trade_count[it.strategy_id] = strat_trade_count.get(it.strategy_id, 0) + 1
                init_sl = it.indicators.get("stop_loss") if isinstance(it.indicators, dict) else None
                existing = positions.get(sym)
                if existing is not None and existing.qty > 0:
                    new_qty = existing.qty + float(eff_qty)
                    existing.avg_price = ((existing.qty * existing.avg_price) + (float(eff_qty) * exec_px)) / new_qty
                    existing.qty = new_qty
                    existing.sellable_qty += float(eff_qty)
                    existing.current_price = exec_px
                    existing.market_value_usd = new_qty * exec_px
                    existing.unrealized_pnl_usd = (exec_px - existing.avg_price) * new_qty
                    existing.peak_price = max(existing.peak_price or exec_px, exec_px)
                else:
                    positions[sym] = Position(
                        symbol=sym,
                        exchange=it.exchange,
                        qty=float(eff_qty),
                        sellable_qty=float(eff_qty),
                        avg_price=exec_px,
                        current_price=exec_px,
                        market_value_usd=gross,
                        unrealized_pnl_usd=0.0,
                        entry_date=d_exec,
                        peak_price=exec_px,
                        owner_strategy_id=it.strategy_id,
                        initial_stop_loss=float(init_sl) if init_sl is not None else None,
                    )

        # Pre-flatten intraday leveraged exposure (captures leveraged sleeve usage even when flatten_leveraged_eod=True)
        pre_flat_holdings = sum(p.qty * (imd.bar_map_by_sym.get(s, {}).get(d_exec).close if imd.bar_map_by_sym.get(s, {}).get(d_exec) else p.current_price) for s, p in positions.items())
        pre_flat_eq = cash + pre_flat_holdings
        pre_flat_lev = sum(p.qty * (imd.bar_map_by_sym.get(s, {}).get(d_exec).close if imd.bar_map_by_sym.get(s, {}).get(d_exec) else p.current_price) for s, p in positions.items() if is_leveraged_etf(s))
        intraday_lev_exposures.append((pre_flat_lev / pre_flat_eq) * 100.0 if pre_flat_eq > 0 else 0.0)

        # EOD flatten for leveraged ETFs on execution day d_exec (if enabled)
        if flatten_leveraged_eod:
            for lev_sym in [s for s in list(positions.keys()) if is_leveraged_etf(s)]:
                pos = positions.pop(lev_sym)
                eod_bar = imd.bar_map_by_sym.get(lev_sym, {}).get(d_exec)
                eod_px = eod_bar.close if eod_bar is not None else pos.current_price
                eff_hs = half_spread_rate * leveraged_cost_mult
                eff_slip = slip_rate * leveraged_cost_mult
                exec_px = eod_px * (1.0 - eff_hs - eff_slip)
                gross = pos.qty * exec_px
                comm = gross * comm_rate
                sec_fee = gross * sell_sec_rate
                total_fee = comm + sec_fee
                total_comm += comm
                total_sec += sec_fee
                total_spread += pos.qty * eod_px * eff_hs
                total_slip += pos.qty * eod_px * eff_slip
                total_traded += gross
                cash += (gross - total_fee)
                pnl = (exec_px - pos.avg_price) * pos.qty - total_fee
                trade_pnls.append(pnl)
                owner = pos.owner_strategy_id or "intraday_market_reactive"
                strat_realized_pnl[owner] = strat_realized_pnl.get(owner, 0.0) + pnl
                strat_trade_count[owner] = strat_trade_count.get(owner, 0) + 1
                trade_count += 1

        # EOD mark-to-market on d_exec
        eod_holdings = 0.0
        eod_lev = 0.0
        for sym, pos in positions.items():
            eod_bar = imd.bar_map_by_sym.get(sym, {}).get(d_exec)
            eod_px = eod_bar.close if eod_bar is not None else pos.current_price
            pos.current_price = eod_px
            pos.market_value_usd = pos.qty * eod_px
            pos.unrealized_pnl_usd = (eod_px - pos.avg_price) * pos.qty
            pos.peak_price = max(pos.peak_price or eod_px, eod_px)
            eod_holdings += pos.market_value_usd
            if is_leveraged_etf(sym):
                eod_lev += pos.market_value_usd

        eod_equity = cash + eod_holdings
        exposures.append((eod_holdings / eod_equity) * 100.0 if eod_equity > 0 else 0.0)
        lev_exposures.append((eod_lev / eod_equity) * 100.0 if eod_equity > 0 else 0.0)
        if prev_equity > 0:
            daily_returns.append((eod_equity / prev_equity) - 1.0)
        prev_equity = eod_equity
        equity_curve.append({"date": d_exec, "equity_usd": round(eod_equity, 2)})

    # Add remaining unrealized PnL to strategy attribution
    for sym, pos in positions.items():
        owner = pos.owner_strategy_id or "unassigned"
        strat_realized_pnl[owner] = strat_realized_pnl.get(owner, 0.0) + pos.unrealized_pnl_usd

    init_cap = float(initial_capital_usd)
    final_eq = equity_curve[-1]["equity_usd"] if equity_curve else init_cap
    total_ret_pct = ((final_eq / init_cap) - 1.0) * 100.0
    n_days = max(1, len(equity_curve))
    cagr_pct = (((final_eq / init_cap) ** (252.0 / n_days)) - 1.0) * 100.0 if final_eq > 0 else -100.0

    peak = init_cap
    max_dd = 0.0
    for pt in equity_curve:
        eq = pt["equity_usd"]
        peak = max(peak, eq)
        dd = ((eq / peak) - 1.0) * 100.0 if peak > 0 else 0.0
        max_dd = min(max_dd, dd)

    mean_r = sum(daily_returns) / len(daily_returns) if daily_returns else 0.0
    var_r = sum((r - mean_r) ** 2 for r in daily_returns) / max(1, len(daily_returns) - 1) if len(daily_returns) > 1 else 0.0
    std_r = math.sqrt(var_r)
    sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    dd_dev = math.sqrt(sum(min(0.0, r) ** 2 for r in daily_returns) / len(daily_returns)) if daily_returns else 0.0
    sortino = (mean_r / dd_dev) * math.sqrt(252.0) if dd_dev > 1e-12 else 0.0
    calmar = (cagr_pct / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0

    wins = [p for p in trade_pnls if p > 0]
    losses = [abs(p) for p in trade_pnls if p < 0]
    win_rate = (len(wins) / len(trade_pnls) * 100.0) if trade_pnls else 0.0
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else (99.0 if avg_win > 0 else 0.0)
    pf_ratio = (sum(wins) / sum(losses)) if losses else (99.0 if wins else 0.0)

    avg_eq = sum(pt["equity_usd"] for pt in equity_curve) / len(equity_curve) if equity_curve else init_cap
    turnover_pct = (total_traded / avg_eq) * 100.0 if avg_eq > 0 else 0.0
    total_cost_usd = total_comm + total_sec + total_spread + total_slip
    avg_exp = sum(exposures) / len(exposures) if exposures else 0.0
    avg_lev = sum(lev_exposures) / len(lev_exposures) if lev_exposures else 0.0
    max_lev = max(lev_exposures) if lev_exposures else 0.0
    avg_intra_lev = sum(intraday_lev_exposures) / len(intraday_lev_exposures) if intraday_lev_exposures else 0.0
    max_intra_lev = max(intraday_lev_exposures) if intraday_lev_exposures else 0.0

    return {
        "start_date": equity_curve[0]["date"] if equity_curve else start_date,
        "end_date": equity_curve[-1]["date"] if equity_curve else end_date,
        "trading_days": n_days,
        "cost_preset": cost_preset_name,
        "fill_at": fill_at,
        "coordination_mode": coordination_mode,
        "flatten_leveraged_eod": flatten_leveraged_eod,
        "initial_capital_usd": init_cap,
        "final_equity_usd": round(final_eq, 2),
        "return_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "mdd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "turnover_pct": round(turnover_pct, 2),
        "total_cost_usd": round(total_cost_usd, 2),
        "cost_drag_pct": round((total_cost_usd / init_cap) * 100.0, 2),
        "cost_breakdown_usd": {
            "commission": round(total_comm, 2),
            "sec_taf_sell": round(total_sec, 2),
            "spread": round(total_spread, 2),
            "slippage": round(total_slip, 2),
        },
        "trade_count": trade_count,
        "closed_trades": len(trade_pnls),
        "win_rate_pct": round(win_rate, 2),
        "payoff_ratio": round(payoff, 2),
        "profit_factor": round(pf_ratio, 2),
        "avg_exposure_pct": round(avg_exp, 2),
        "cash_drag_pct": round(max(0.0, 100.0 - avg_exp), 2),
        "avg_leveraged_exposure_pct": round(avg_lev, 2),
        "max_leveraged_exposure_pct": round(max_lev, 2),
        "avg_intraday_leveraged_exposure_pct": round(avg_intra_lev, 2),
        "max_intraday_leveraged_exposure_pct": round(max_intra_lev, 2),
        "leveraged_trade_count": lev_trade_count,
        "per_strategy_attribution_pct": {
            k: round((v / init_cap) * 100.0, 2) for k, v in strat_realized_pnl.items()
        },
        "per_strategy_trades": strat_trade_count,
        "duplicate_buy_conflicts": duplicate_buy_conflicts,
        "sell_buy_conflicts": sell_buy_conflicts,
        "coordinator_rejections": rejections_by_reason,
        "_equity_curve": equity_curve,
    }


def _strip_curve(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "_equity_curve"}


def _build_correlation_matrix(curves_by_sid: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float | None]]:
    rets_map = {sid: _daily_returns_from_curve(c) for sid, c in curves_by_sid.items()}
    sids = list(curves_by_sid.keys())
    matrix: dict[str, dict[str, float | None]] = {}
    for a in sids:
        matrix[a] = {}
        ra = rets_map[a]
        for b in sids:
            if a == b:
                matrix[a][b] = 1.0
                continue
            rb = rets_map[b]
            common = sorted(set(ra.keys()) & set(rb.keys()))
            matrix[a][b] = _pearson_corr([ra[d] for d in common], [rb[d] for d in common])
    return matrix


def _quantify_h2_zero_qty_starvation(
    imd: IndexedMarketData,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Measure exact H2 micro-allocation integer-share starvation across $10k / $25k / $100k."""
    results: dict[str, Any] = {}
    test_specs = [
        sp for sp in PROD_STANCE100_SPECS
        if sp["strategy_id"] in (
            "swing_trend_following",
            "short_term_mean_reversion",
            "volatility_contraction_breakout",
            "relative_strength_rotation",
        )
    ]
    eval_dates = [d for d in imd.dates if start_date <= d <= end_date]
    for eq in (10000.0, 25000.0, 100000.0):
        eq_key = f"${int(eq):,}"
        results[eq_key] = {}
        for sp in test_specs:
            sid = sp["strategy_id"]
            alloc = sp["alloc"]
            st_full = get_strategy(sid, params={**sp["params"], "capital_allocation_pct": 1.0})
            st_micro = get_strategy(sid, params={**sp["params"]})
            full_signals = 0
            micro_signals = 0
            pf_dummy = PortfolioState(
                as_of=start_date,
                cash_usd=eq,
                buying_power_usd=eq,
                holdings_value_usd=0.0,
                total_equity_usd=eq,
            )
            h2_syms = set(CROSS_SECTOR_LIQUID_SEED) | set(SWING_UNIVERSE) | set(BENCHMARK_ETFS) | set(GICS_SECTOR_ETFS.keys()) | set(SUB_INDUSTRY_ETFS.keys())
            for d_sig in eval_dates[::5]:  # sample every 5th trading day for fast signal count
                past_bars = {
                    sym: imd.bars_by_sym[sym][: bisect_right(imd.dates_by_sym[sym], d_sig)]
                    for sym in h2_syms
                    if sym in imd.bars_by_sym
                }
                quotes = _build_quotes_for_day(
                    imd, d_sig, "next_open", set(CROSS_SECTOR_LIQUID_SEED) | set(SWING_UNIVERSE) | set(BENCHMARK_ETFS)
                )
                ctx = MarketContext(
                    fetched_at=f"{d_sig}T20:00:00+00:00",
                    vix=imd.vix_by_date.get(d_sig, 18.0),
                    live_quotes={s: q.price for s, q in quotes.items()},
                    live_quote_details=quotes,
                )
                pf_dummy.as_of = d_sig
                b_full = [x for x in st_full.generate_signals(d_sig, past_bars, pf_dummy, context=ctx) if x.side == "buy"]
                b_micro = [x for x in st_micro.generate_signals(d_sig, past_bars, pf_dummy, context=ctx) if x.side == "buy"]
                full_signals += len(b_full)
                micro_signals += len(b_micro)
            drop_rate = round(((full_signals - micro_signals) / full_signals) * 100.0, 1) if full_signals > 0 else 0.0
            results[eq_key][sid] = {
                "alloc_pct": round(alloc * 100.0, 2),
                "full_alloc_buy_signals": full_signals,
                "micro_alloc_buy_signals": micro_signals,
                "starvation_drop_pct": drop_rate,
            }
    return results


def _run_h1_h8_ablations(
    imd_a: IndexedMarketData,
    imd_b: IndexedMarketData,
    a_full_start: str,
    a_end: str,
    b_oos_start: str,
    b_end: str,
    picks_by_date: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Run targeted quantitative ablations for H1–H8."""
    ablations: dict[str, Any] = {}

    # H1: Double-scaling in intraday_market_reactive (alloc=0.3137 current vs single-scaled)
    # Note: In current code, sizing multiplies max_single_position_pct * alloc_scale AND regime_size_multiplier * alloc_scale.
    # To quantify H1 impact cleanly in M1 without modifying intraday_market_reactive.py yet:
    # Compare alloc=0.3137 with default params (0.18, rpt=1.15) vs compensating single-scale params (max_single_position_pct / 0.3137).
    intra_spec = dict(PROD_STANCE100_SPECS[0])
    h1_cur = simulate_real_backtest(
        imd_a, [intra_spec], start_date=a_full_start, end_date=a_end,
        fill_at="open_only", coordination_mode="single", flatten_leveraged_eod=True,
    )
    h1_fixed_spec = {
        **intra_spec,
        "params": {
            **intra_spec["params"],
            # Undo the extra alloc_scale multiplication inside calculate_risk_based_size
            "max_single_position_pct": round(0.18 / 0.3137, 4),
            "risk_per_trade_pct": round(1.15 / 0.3137, 4),
        },
    }
    h1_single_scaled = simulate_real_backtest(
        imd_a, [h1_fixed_spec], start_date=a_full_start, end_date=a_end,
        fill_at="open_only", coordination_mode="single", flatten_leveraged_eod=True,
    )
    ablations["H1_double_scaling"] = {
        "current_double_scaled": _strip_curve(h1_cur),
        "single_scaled_equivalent": _strip_curve(h1_single_scaled),
        "delta_return_pct": round(h1_single_scaled["return_pct"] - h1_cur["return_pct"], 2),
        "delta_cash_drag_pct": round(h1_single_scaled["cash_drag_pct"] - h1_cur["cash_drag_pct"], 2),
    }

    # H2: Integer share floor starvation
    ablations["H2_micro_alloc_starvation"] = _quantify_h2_zero_qty_starvation(imd_a, a_full_start, a_end)

    # H3: OnTap Quant Picks (0 signals without feed vs 2M replay) + Bear Market Tactical (0 inverse bars vs -1x proxy + sector_breadth)
    ontap_spec = dict(PROD_STANCE100_SPECS[1])
    h3_ontap_nofeed = simulate_real_backtest(
        imd_a, [ontap_spec], start_date="2026-10-21", end_date=a_end,
        fill_at="next_open", coordination_mode="single", top_picks_by_date=None,
    )
    h3_ontap_2m = simulate_real_backtest(
        imd_a, [ontap_spec], start_date="2026-10-21", end_date=a_end,
        fill_at="next_open", coordination_mode="single", top_picks_by_date=picks_by_date,
    )
    h3_ontap_2m_full = simulate_real_backtest(
        imd_a, [{**ontap_spec, "alloc": 1.0, "params": {**ontap_spec["params"], "capital_allocation_pct": 1.0}}],
        start_date="2026-10-21", end_date=a_end,
        fill_at="next_open", coordination_mode="single", top_picks_by_date=picks_by_date,
    )
    bear_spec = dict(PROD_STANCE100_SPECS[6])
    h3_bear_2022_5pct = simulate_real_backtest(
        imd_b, [bear_spec], start_date="2022-01-03", end_date="2022-12-30",
        fill_at="next_open", coordination_mode="single",
    )
    h3_bear_2022_100pct = simulate_real_backtest(
        imd_b, [{**bear_spec, "alloc": 1.0, "params": {**bear_spec["params"], "capital_allocation_pct": 1.0}}],
        start_date="2022-01-03", end_date="2022-12-30",
        fill_at="next_open", coordination_mode="single",
    )
    # Check how often positive_sector_ratio bug suppresses bear signal vs real sector_breadth <= 0.35
    bear_dates = [d for d in imd_a.dates if a_full_start <= d <= a_end]
    breadth_syms = set(BENCHMARK_ETFS) | set(GICS_SECTOR_ETFS.keys()) | set(SUB_INDUSTRY_ETFS.keys())
    real_weak_breadth_days = 0
    for d_sig in bear_dates:
        past = {sym: imd_a.bars_by_sym[sym][: bisect_right(imd_a.dates_by_sym[sym], d_sig)] for sym in breadth_syms if sym in imd_a.bars_by_sym}
        qs = _build_quotes_for_day(imd_a, d_sig, "next_open", breadth_syms)
        ctx = MarketContext(fetched_at=f"{d_sig}T20:00:00+00:00", vix=imd_a.vix_by_date.get(d_sig, 18.0), live_quotes={s: q.price for s, q in qs.items()}, live_quote_details=qs)
        reg = evaluate_market_regime(d_sig, past, ctx)
        if reg.sector_breadth is not None and reg.sector_breadth <= 0.35:
            real_weak_breadth_days += 1
    ablations["H3_cash_drag_and_bear_breadth"] = {
        "ontap_no_feed_2m": _strip_curve(h3_ontap_nofeed),
        "ontap_tracker_replay_2m_20pct": _strip_curve(h3_ontap_2m),
        "ontap_tracker_replay_2m_100pct": _strip_curve(h3_ontap_2m_full),
        "bear_2022_5pct_alloc": _strip_curve(h3_bear_2022_5pct),
        "bear_2022_100pct_alloc": _strip_curve(h3_bear_2022_100pct),
        "testbed_a_days_sector_breadth_le_035": real_weak_breadth_days,
        "testbed_a_total_eval_days": len(bear_dates),
    }

    # H4: Leveraged sleeve EOD flatten=True vs False + slot isolation (10Y Testbed B OOS 2023-2026 & Testbed A)
    lev_etf_uni = ["SPY", "QQQ", "IWM", "XLK", "SMH", "XLF", "XLE", "XLV", "XLI", "SOXL", "TQQQ", "TECL", "QLD"]
    h4_base_spec = {
        **intra_spec,
        "alloc": 1.0,
        "params": {**intra_spec["params"], "capital_allocation_pct": 1.0, "universe": lev_etf_uni},
    }
    h4_eod_true = simulate_real_backtest(
        imd_b, [h4_base_spec], start_date=b_oos_start, end_date=b_end,
        fill_at="next_open", coordination_mode="single", flatten_leveraged_eod=True,
    )
    h4_eod_false = simulate_real_backtest(
        imd_b, [h4_base_spec], start_date=b_oos_start, end_date=b_end,
        fill_at="next_open", coordination_mode="single", flatten_leveraged_eod=False,
    )
    ablations["H4_leveraged_eod_flatten_vs_hold_tb_oos"] = {
        "flatten_eod_true": _strip_curve(h4_eod_true),
        "flatten_eod_false": _strip_curve(h4_eod_false),
        "delta_return_pct": round(h4_eod_false["return_pct"] - h4_eod_true["return_pct"], 2),
        "delta_cost_drag_pct": round(h4_eod_false["cost_drag_pct"] - h4_eod_true["cost_drag_pct"], 2),
    }

    # H5: Uncoordinated vs Coordinated (PortfolioCoordinator defaults) on Testbed A
    h5_uncoord = simulate_real_backtest(
        imd_a, PROD_STANCE100_SPECS, start_date=a_full_start, end_date=a_end,
        fill_at="next_open", coordination_mode="uncoordinated",
    )
    h5_coord_default = simulate_real_backtest(
        imd_a, PROD_STANCE100_SPECS, start_date=a_full_start, end_date=a_end,
        fill_at="next_open", coordination_mode="coordinated",
        coordinator_kwargs={"max_portfolio_open_risk_pct": 4.0, "max_leveraged_exposure_pct": 0.15, "apply_regime_suitability": True},
    )
    ablations["H5_uncoordinated_vs_coordinated"] = {
        "uncoordinated_runner_style": _strip_curve(h5_uncoord),
        "coordinated_default_caps": _strip_curve(h5_coord_default),
    }

    # H6: VCP trade count & RS Rotation / Intraday tight stops
    vcp_spec = dict(PROD_STANCE100_SPECS[3])
    vcp_full = simulate_real_backtest(
        imd_a, [{**vcp_spec, "alloc": 1.0, "params": {**vcp_spec["params"], "capital_allocation_pct": 1.0}}],
        start_date=a_full_start, end_date=a_end, fill_at="next_open", coordination_mode="single",
    )
    vcp_relaxed = simulate_real_backtest(
        imd_a, [{
            **vcp_spec,
            "alloc": 1.0,
            "params": {
                **vcp_spec["params"],
                "capital_allocation_pct": 1.0,
                "max_atr_contraction_ratio": 0.95,
                "max_bb_width_pct": 18.0,
                "min_breakout_vol_ratio": 1.05,
            },
        }],
        start_date=a_full_start, end_date=a_end, fill_at="next_open", coordination_mode="single",
    )
    ablations["H6_vcp_strict_vs_relaxed"] = {
        "strict_current": _strip_curve(vcp_full),
        "relaxed_filters": _strip_curve(vcp_relaxed),
    }

    # H7: Adding etf_dual_momentum to stance=100 mix on Testbed A (merged 10Y history for warmup)
    edm_spec = {
        "strategy_id": "etf_dual_momentum",
        "alloc": 0.35,
        "priority": 35,
        "risk_budget_pct": 1.5,
        "params": {
            "enabled": True,
            "capital_allocation_pct": 0.35,
            "universe": SECTOR_11_UNIVERSE,
            "safe_asset": "SGOV",
            "top_n": 3,
            "eval_frequency": "monthly",
            "use_etf_api_dynamic_universe": False,
            "use_etf_api_consensus": False,
            "use_etf_api_regime_filter": False,
            "enforce_feed_freshness": False,
        },
    }
    h7_specs = [
        {**PROD_STANCE100_SPECS[0], "alloc": 0.25, "params": {**PROD_STANCE100_SPECS[0]["params"], "capital_allocation_pct": 0.25}},
        {**PROD_STANCE100_SPECS[2], "alloc": 0.20, "params": {**PROD_STANCE100_SPECS[2]["params"], "capital_allocation_pct": 0.20}},
        {**PROD_STANCE100_SPECS[3], "alloc": 0.15, "params": {**PROD_STANCE100_SPECS[3]["params"], "capital_allocation_pct": 0.15}},
        {**PROD_STANCE100_SPECS[6], "alloc": 0.05, "params": {**PROD_STANCE100_SPECS[6]["params"], "capital_allocation_pct": 0.05}},
        edm_spec,
    ]
    h7_with_edm = simulate_real_backtest(
        imd_a, h7_specs, start_date=a_full_start, end_date=a_end,
        fill_at="next_open", coordination_mode="coordinated",
        coordinator_kwargs={"max_portfolio_open_risk_pct": 8.0, "max_sector_exposure_pct": 0.50, "max_sub_industry_exposure_pct": 0.35, "max_leveraged_exposure_pct": 0.15},
    )
    ablations["H7_enabling_etf_dual_momentum_in_mix"] = _strip_curve(h7_with_edm)

    # H8: Verify _daily_returns_from_curve fix on "equity" vs "equity_usd"
    sample_curve_eq = [{"date": "2026-01-02", "equity": 10000.0}, {"date": "2026-01-05", "equity": 10150.0}, {"date": "2026-01-06", "equity": 10050.0}]
    sample_curve_usd = [{"date": "2026-01-02", "equity_usd": 10000.0}, {"date": "2026-01-05", "equity_usd": 10150.0}, {"date": "2026-01-06", "equity_usd": 10050.0}]
    ablations["H8_daily_returns_curve_fix"] = {
        "equity_key_returns_count": len(_daily_returns_from_curve(sample_curve_eq)),
        "equity_usd_key_returns_count": len(_daily_returns_from_curve(sample_curve_usd)),
        "fixed_identical": _daily_returns_from_curve(sample_curve_eq) == _daily_returns_from_curve(sample_curve_usd),
    }

    return ablations


def _fmt_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"| {label} | {m['return_pct']:+.2f}% | {m['cagr_pct']:+.2f}% | {m['mdd_pct']:.2f}% | "
        f"{m['sharpe']:+.2f} | {m['sortino']:+.2f} | {m['calmar']:+.2f} | "
        f"{m['trade_count']} | {m['win_rate_pct']:.1f}% | {m['profit_factor']:.2f} | "
        f"{m['turnover_pct']:.1f}% | {m['cost_drag_pct']:.2f}% (${m['total_cost_usd']:.2f}) | "
        f"{m['avg_exposure_pct']:.1f}% | {m['cash_drag_pct']:.1f}% | "
        f"{m['avg_intraday_leveraged_exposure_pct']:.2f}% / {m['max_intraday_leveraged_exposure_pct']:.2f}% (EOD {m['max_leveraged_exposure_pct']:.2f}%, tr={m['leveraged_trade_count']}) |"
    )


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Milestone 1: Real-Data Quantitative Baseline Diagnostic Report")
    lines.append("")
    lines.append(f"- **Generated**: `{report['generated_at']}`")
    lines.append(f"- **Dataset Inventory**: `stock-api` {report['data_inventory']['stock_api_tickers']} tickers (`{report['data_inventory']['spy_1y_range'][0]}`..`{report['data_inventory']['spy_1y_range'][1]}`, {report['data_inventory']['spy_1y_range'][2]}d); `etf-api` {report['data_inventory']['etf_api_tickers']} ETFs (`{report['data_inventory']['spy_10y_range'][0]}`..`{report['data_inventory']['spy_10y_range'][1]}`, {report['data_inventory']['spy_10y_range'][2]}d)")
    lines.append("- **Data Caveats**: (1) `stock-api/data` reflects active Dec-2026 tickers only (survivorship bias acknowledged; 16 `top_picks_tracker.json` tickers missing from `stock-api/data`). (2) `SH`/`PSQ`/`RWM` have 0 local bars and are synthesized cleanly as `-1x` daily return minus `0.90%/252` expense drag. (3) `SGOV` starts `2020-06-01` and uses `BIL` return-chaining prior to `2020-06-01`. (4) `top_picks_tracker.json` covers `2026-10-21`..`2026-12-16` only (2 months).")
    lines.append("")

    hdr = "| Portfolio / Strategy | Return | CAGR | MDD | Sharpe | Sortino | Calmar | Trades | Win% | PF | Turnover | Cost Drag | Avg Exp | Cash Drag | Lev Avg/Max |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"

    lines.append("## 1. Testbed A — 1Y Full OHLCV Multi-Strategy Baseline (`2026-03-18`..`2026-12-16`, 60d Warmup)")
    lines.append("")
    lines.append("### 1.1 Benchmarks & Current `stance=100` Portfolio (Uncoordinated vs Coordinated, Cost Tiers & Execution Modes)")
    lines.append("")
    lines.append("| Benchmark | Return | CAGR | MDD | Sharpe | Sortino | Calmar |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for w_name, bms in report["testbed_a"]["benchmarks"].items():
        for b_sym, bm in bms.items():
            lines.append(f"| `{w_name}` `{b_sym}` B&H | {bm['return_pct']:+.2f}% | {bm['cagr_pct']:+.2f}% | {bm['mdd_pct']:.2f}% | {bm['sharpe']:+.2f} | {bm['sortino']:+.2f} | {bm['calmar']:+.2f} |")
    lines.append("")
    lines.append(hdr)
    lines.append(sep)
    for k, m in report["testbed_a"]["portfolio_runs"].items():
        lines.append(_fmt_row(f"`{k}`", m))
    lines.append("")

    lines.append("### 1.2 Individual Strategy Runs on Testbed A (`next_open`, Meritz Prime 2bp, Full `alloc=1.0` vs Current `trading.db` `alloc`)")
    lines.append("")
    lines.append(hdr)
    lines.append(sep)
    for k, m in report["testbed_a"]["individual_strategies"].items():
        lines.append(_fmt_row(f"`{k}`", m))
    lines.append("")

    lines.append("### 1.3 Inter-Strategy Daily Return Correlation Matrix (Testbed A, `alloc=1.0`)")
    lines.append("")
    corr = report["testbed_a"]["correlation_matrix"]
    sids = list(corr.keys())
    lines.append("| Strategy | " + " | ".join(f"`{s[:12]}`" for s in sids) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(sids)) + "|")
    for a in sids:
        vals = [f"{corr[a][b]:+.2f}" if corr[a][b] is not None else "N/A" for b in sids]
        lines.append(f"| `{a}` | " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## 2. Testbed B — 10Y Multi-Cycle ETF Walk-Forward (`2018-01-02`..`2026-12-11`, 2017 Warmup)")
    lines.append("")
    for win_name, win_data in report["testbed_b"].items():
        lines.append(f"### 2.{list(report['testbed_b'].keys()).index(win_name) + 1} Window: `{win_name}` (`{win_data['start']}`..`{win_data['end']}`)")
        lines.append("")
        lines.append("| Benchmark | Return | CAGR | MDD | Sharpe | Sortino | Calmar |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for b_sym, bm in win_data["benchmarks"].items():
            lines.append(f"| `{b_sym}` B&H | {bm['return_pct']:+.2f}% | {bm['cagr_pct']:+.2f}% | {bm['mdd_pct']:.2f}% | {bm['sharpe']:+.2f} | {bm['sortino']:+.2f} | {bm['calmar']:+.2f} |")
        lines.append("")
        lines.append(hdr)
        lines.append(sep)
        for k, m in win_data["strategies"].items():
            lines.append(_fmt_row(f"`{k}`", m))
        lines.append("")

    lines.append("## 3. H1–H8 Quantitative Ablations & Root-Cause Attribution")
    lines.append("")
    abl = report["ablations"]
    lines.append(f"- **H1 (Double-Scaling in `intraday_market_reactive`)**: Current double-scaled return `{abl['H1_double_scaling']['current_double_scaled']['return_pct']:+.2f}%` (cash drag `{abl['H1_double_scaling']['current_double_scaled']['cash_drag_pct']:.1f}%`) vs single-scaled equivalent `{abl['H1_double_scaling']['single_scaled_equivalent']['return_pct']:+.2f}%` (cash drag `{abl['H1_double_scaling']['single_scaled_equivalent']['cash_drag_pct']:.1f}%`, delta `{abl['H1_double_scaling']['delta_return_pct']:+.2f}%`).")
    lines.append("- **H2 (Micro-Allocation Integer Share Starvation)**:")
    for eq_k, s_map in abl["H2_micro_alloc_starvation"].items():
        summary_parts = [f"{s}: drop={v['starvation_drop_pct']}% ({v['micro_alloc_buy_signals']}/{v['full_alloc_buy_signals']})" for s, v in s_map.items()]
        lines.append(f"  - Equity `{eq_k}`: " + ", ".join(summary_parts))
    h3 = abl["H3_cash_drag_and_bear_breadth"]
    lines.append(f"- **H3 (OnTap Feed Gap & Bear Breadth Bug)**: `ontap_quant_picks` without feed = `{h3['ontap_no_feed_2m']['return_pct']:+.2f}%` ({h3['ontap_no_feed_2m']['trade_count']} trades); 2M `top_picks_tracker` replay (`alloc=0.2029`) = `{h3['ontap_tracker_replay_2m_20pct']['return_pct']:+.2f}%` ({h3['ontap_tracker_replay_2m_20pct']['trade_count']} trades, WR `{h3['ontap_tracker_replay_2m_20pct']['win_rate_pct']:.1f}%`); (`alloc=1.0`) = `{h3['ontap_tracker_replay_2m_100pct']['return_pct']:+.2f}%` (WR `{h3['ontap_tracker_replay_2m_100pct']['win_rate_pct']:.1f}%`). `bear_market_tactical` in 2022 Bear (`-1x` proxy): 5% alloc = `{h3['bear_2022_5pct_alloc']['return_pct']:+.2f}%`, 100% alloc = `{h3['bear_2022_100pct_alloc']['return_pct']:+.2f}%`; `sector_breadth <= 0.35` occurred on `{h3['testbed_a_days_sector_breadth_le_035']}/{h3['testbed_a_total_eval_days']}` Testbed A days (currently missed by `positive_sector_ratio` bug).")
    h4 = abl["H4_leveraged_eod_flatten_vs_hold_tb_oos"]
    lines.append(f"- **H4 (Leveraged EOD Flatten vs Multi-Day Hold on 2023–2026 OOS)**: `flatten_eod=True` = `{h4['flatten_eod_true']['return_pct']:+.2f}%` (cost drag `{h4['flatten_eod_true']['cost_drag_pct']:.2f}%`, trades `{h4['flatten_eod_true']['trade_count']}`) vs `flatten_eod=False` = `{h4['flatten_eod_false']['return_pct']:+.2f}%` (cost drag `{h4['flatten_eod_false']['cost_drag_pct']:.2f}%`, trades `{h4['flatten_eod_false']['trade_count']}`, delta `{h4['delta_return_pct']:+.2f}%`).")
    h5 = abl["H5_uncoordinated_vs_coordinated"]
    lines.append(f"- **H5 (Uncoordinated vs Default Coordinator on Testbed A)**: Uncoordinated = `{h5['uncoordinated_runner_style']['return_pct']:+.2f}%` (dup buys `{h5['uncoordinated_runner_style']['duplicate_buy_conflicts']}`, sell-buy conflicts `{h5['uncoordinated_runner_style']['sell_buy_conflicts']}`) vs Default Coordinator = `{h5['coordinated_default_caps']['return_pct']:+.2f}%` (rejections: `{h5['coordinated_default_caps']['coordinator_rejections']}`).")
    h6 = abl["H6_vcp_strict_vs_relaxed"]
    lines.append(f"- **H6 (VCP 6-Filter Conjunction)**: Current strict = `{h6['strict_current']['return_pct']:+.2f}%` (`{h6['strict_current']['trade_count']}` trades, exposure `{h6['strict_current']['avg_exposure_pct']:.1f}%`) vs relaxed = `{h6['relaxed_filters']['return_pct']:+.2f}%` (`{h6['relaxed_filters']['trade_count']}` trades, exposure `{h6['relaxed_filters']['avg_exposure_pct']:.1f}%`).")
    h7 = abl["H7_enabling_etf_dual_momentum_in_mix"]
    lines.append(f"- **H7 (Enabling `etf_dual_momentum` at 35% in Testbed A Mix)**: Return `{h7['return_pct']:+.2f}%`, CAGR `{h7['cagr_pct']:+.2f}%`, MDD `{h7['mdd_pct']:.2f}%`, Sharpe `{h7['sharpe']:+.2f}`, Cash Drag `{h7['cash_drag_pct']:.1f}%`.")
    h8 = abl["H8_daily_returns_curve_fix"]
    lines.append(f"- **H8 (`_daily_returns_from_curve` Key Fix)**: Verified `equity` vs `equity_usd` equivalence (`fixed_identical={h8['fixed_identical']}`, `count={h8['equity_key_returns_count']}`).")
    lines.append("")
    return "\n".join(lines)


def run_diagnostic(diag_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    testbed_a, testbed_b, inv_meta = load_all_real_market_data()
    imd_a = build_indexed_market_data(testbed_a)
    imd_b = build_indexed_market_data(testbed_b)
    picks_by_date, tracker_meta = load_point_in_time_top_picks(testbed_a)

    # Testbed A dates: 2025-12-17..2026-12-16; warmup first 60 bars -> start 2026-03-18
    a_dates_1y = [d for d in imd_a.dates if d >= "2025-12-17"]
    a_full_start = a_dates_1y[60]
    a_end = a_dates_1y[-1]
    a_eval = [d for d in a_dates_1y if d >= a_full_start]
    a_is_end = a_eval[int(len(a_eval) * 0.60) - 1]
    a_oos_start = a_eval[int(len(a_eval) * 0.60)]

    # Testbed A Benchmarks
    b1_s, b1_e = a_eval[0], a_eval[63]
    b2_s, b2_e = a_eval[64], a_eval[127]
    b3_s, b3_e = a_eval[128], a_eval[-1]
    ta_benchmarks = {
        "full_191d": {
            "SPY": compute_bh_metrics(imd_a, "SPY", a_full_start, a_end),
            "QQQ": compute_bh_metrics(imd_a, "QQQ", a_full_start, a_end),
        },
        "is_60pct": {
            "SPY": compute_bh_metrics(imd_a, "SPY", a_full_start, a_is_end),
            "QQQ": compute_bh_metrics(imd_a, "QQQ", a_full_start, a_is_end),
        },
        "oos_40pct": {
            "SPY": compute_bh_metrics(imd_a, "SPY", a_oos_start, a_end),
            "QQQ": compute_bh_metrics(imd_a, "QQQ", a_oos_start, a_end),
        },
        "rolling_block1": {
            "SPY": compute_bh_metrics(imd_a, "SPY", b1_s, b1_e),
            "QQQ": compute_bh_metrics(imd_a, "QQQ", b1_s, b1_e),
        },
        "rolling_block2": {
            "SPY": compute_bh_metrics(imd_a, "SPY", b2_s, b2_e),
            "QQQ": compute_bh_metrics(imd_a, "QQQ", b2_s, b2_e),
        },
        "rolling_block3": {
            "SPY": compute_bh_metrics(imd_a, "SPY", b3_s, b3_e),
            "QQQ": compute_bh_metrics(imd_a, "QQQ", b3_s, b3_e),
        },
        "replay_2m": {
            "SPY": compute_bh_metrics(imd_a, "SPY", "2026-10-21", a_end),
            "QQQ": compute_bh_metrics(imd_a, "QQQ", "2026-10-21", a_end),
        },
    }

    # Testbed A Portfolio Runs
    portfolio_runs: dict[str, Any] = {}
    for label, kwargs in [
        ("stance100_uncoord_next_open_prime2bp", dict(start_date=a_full_start, end_date=a_end, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b")),
        ("stance100_uncoord_open_only_prime2bp", dict(start_date=a_full_start, end_date=a_end, fill_at="open_only", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b")),
        ("stance100_uncoord_next_open_basic7bp", dict(start_date=a_full_start, end_date=a_end, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_basic_007")),
        ("stance100_coord_next_open_prime2bp", dict(start_date=a_full_start, end_date=a_end, fill_at="next_open", coordination_mode="coordinated", cost_preset_name="meritz_2027_prime_gt10b", coordinator_kwargs={"max_portfolio_open_risk_pct": 4.0, "max_leveraged_exposure_pct": 0.15})),
        ("stance100_uncoord_IS_next_open_prime2bp", dict(start_date=a_full_start, end_date=a_is_end, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b")),
        ("stance100_uncoord_OOS_next_open_prime2bp", dict(start_date=a_oos_start, end_date=a_end, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b")),
        ("stance100_uncoord_block1_next_open", dict(start_date=b1_s, end_date=b1_e, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b")),
        ("stance100_uncoord_block2_next_open", dict(start_date=b2_s, end_date=b2_e, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b")),
        ("stance100_uncoord_block3_next_open", dict(start_date=b3_s, end_date=b3_e, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b")),
        ("stance100_uncoord_2M_with_tracker_prime2bp", dict(start_date="2026-10-21", end_date=a_end, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b", top_picks_by_date=picks_by_date)),
        ("stance100_uncoord_2M_no_tracker_prime2bp", dict(start_date="2026-10-21", end_date=a_end, fill_at="next_open", coordination_mode="uncoordinated", cost_preset_name="meritz_2027_prime_gt10b", top_picks_by_date=None)),
    ]:
        res = simulate_real_backtest(imd_a, PROD_STANCE100_SPECS, **kwargs)
        portfolio_runs[label] = _strip_curve(res)

    # Individual strategies on Testbed A (full alloc=1.0 and current trading.db alloc)
    indiv_runs: dict[str, Any] = {}
    indiv_curves: dict[str, list[dict[str, Any]]] = {}
    extra_specs = [
        {
            "strategy_id": "etf_dual_momentum",
            "alloc": 1.0,
            "priority": 35,
            "params": {
                "enabled": True,
                "capital_allocation_pct": 1.0,
                "universe": SECTOR_11_UNIVERSE,
                "safe_asset": "SGOV",
                "top_n": 3,
                "eval_frequency": "monthly",
                "use_etf_api_dynamic_universe": False,
                "use_etf_api_consensus": False,
                "use_etf_api_regime_filter": False,
                "enforce_feed_freshness": False,
            },
        },
        {
            "strategy_id": "target_rebalance",
            "alloc": 1.0,
            "priority": 45,
            "params": {
                "enabled": True,
                "capital_allocation_pct": 1.0,
                "targets": {"SPY": 0.40, "QQQ": 0.25, "SCHD": 0.20, "TLT": 0.15},
            },
        },
    ]
    for sp in PROD_STANCE100_SPECS:
        sid = sp["strategy_id"]
        fill_mode = "open_only" if sid == "intraday_market_reactive" else "next_open"
        tp_arg = picks_by_date if sid == "ontap_quant_picks" else None
        s_start = "2026-10-21" if sid == "ontap_quant_picks" else a_full_start

        res_cur = simulate_real_backtest(
            imd_a, [sp], start_date=s_start, end_date=a_end,
            fill_at=fill_mode, coordination_mode="single", top_picks_by_date=tp_arg,
        )
        indiv_runs[f"{sid}_cur_alloc({sp['alloc']:.2%})"] = _strip_curve(res_cur)

        sp_full = {**sp, "alloc": 1.0, "params": {**sp["params"], "capital_allocation_pct": 1.0}}
        res_full = simulate_real_backtest(
            imd_a, [sp_full], start_date=s_start, end_date=a_end,
            fill_at=fill_mode, coordination_mode="single", top_picks_by_date=tp_arg,
        )
        indiv_runs[f"{sid}_full(100%)"] = _strip_curve(res_full)
        if sid == "intraday_market_reactive":
            res_next_open = simulate_real_backtest(
                imd_a, [sp_full], start_date=s_start, end_date=a_end,
                fill_at="next_open", coordination_mode="single", top_picks_by_date=tp_arg,
            )
            indiv_runs[f"{sid}_full(100%)_next_open"] = _strip_curve(res_next_open)
        if sid != "ontap_quant_picks":
            indiv_curves[sid] = res_full["_equity_curve"]

    for sp in extra_specs:
        sid = sp["strategy_id"]
        res_full = simulate_real_backtest(
            imd_a, [sp], start_date=a_full_start, end_date=a_end,
            fill_at="next_open", coordination_mode="single",
        )
        indiv_runs[f"{sid}_full(100%)"] = _strip_curve(res_full)
        indiv_curves[sid] = res_full["_equity_curve"]

    corr_matrix = _build_correlation_matrix(indiv_curves)

    # Testbed B (10Y ETFs): 2016-12-12..2026-12-11
    b_windows = {
        "IS_2018_2022": ("2018-01-02", "2022-12-30"),
        "OOS_2023_2026": ("2023-01-03", "2026-12-11"),
        "Bear_2022": ("2022-01-03", "2022-12-30"),
        "Recent_OOS_2025_2026": ("2025-01-02", "2026-12-11"),
        "Full_9Y_2018_2026": ("2018-01-02", "2026-12-11"),
    }
    tb_b_out: dict[str, Any] = {}
    lev_etf_uni = ["SPY", "QQQ", "IWM", "XLK", "SMH", "XLF", "XLE", "XLV", "XLI", "SOXL", "TQQQ", "TECL", "QLD"]
    tb_b_specs = [
        ("edm_11sec_monthly_prime2bp", "meritz_2027_prime_gt10b", True, {
            "strategy_id": "etf_dual_momentum", "alloc": 1.0,
            "params": {"enabled": True, "capital_allocation_pct": 1.0, "universe": SECTOR_11_UNIVERSE, "safe_asset": "SGOV", "top_n": 3, "eval_frequency": "monthly", "use_etf_api_dynamic_universe": False, "use_etf_api_consensus": False, "use_etf_api_regime_filter": False, "enforce_feed_freshness": False},
        }),
        ("edm_11sec_monthly_basic7bp", "meritz_basic_007", True, {
            "strategy_id": "etf_dual_momentum", "alloc": 1.0,
            "params": {"enabled": True, "capital_allocation_pct": 1.0, "universe": SECTOR_11_UNIVERSE, "safe_asset": "SGOV", "top_n": 3, "eval_frequency": "monthly", "use_etf_api_dynamic_universe": False, "use_etf_api_consensus": False, "use_etf_api_regime_filter": False, "enforce_feed_freshness": False},
        }),
        ("edm_11sec_weekly_prime2bp", "meritz_2027_prime_gt10b", True, {
            "strategy_id": "etf_dual_momentum", "alloc": 1.0,
            "params": {"enabled": True, "capital_allocation_pct": 1.0, "universe": SECTOR_11_UNIVERSE, "safe_asset": "SGOV", "top_n": 3, "eval_frequency": "weekly", "use_etf_api_dynamic_universe": False, "use_etf_api_consensus": False, "use_etf_api_regime_filter": False, "enforce_feed_freshness": False},
        }),
        ("edm_4etf_monthly_prime2bp", "meritz_2027_prime_gt10b", True, {
            "strategy_id": "etf_dual_momentum", "alloc": 1.0,
            "params": {"enabled": True, "capital_allocation_pct": 1.0, "universe": ["SPY", "QQQ", "TLT", "GLD"], "safe_asset": "SGOV", "top_n": 2, "eval_frequency": "monthly", "use_etf_api_dynamic_universe": False, "use_etf_api_consensus": False, "use_etf_api_regime_filter": False, "enforce_feed_freshness": False},
        }),
        ("intraday_etf_eod_flatten_prime2bp", "meritz_2027_prime_gt10b", True, {
            "strategy_id": "intraday_market_reactive", "alloc": 1.0,
            "params": {**PROD_STANCE100_SPECS[0]["params"], "capital_allocation_pct": 1.0, "universe": lev_etf_uni},
        }),
        ("intraday_etf_multiday_lev_prime2bp", "meritz_2027_prime_gt10b", False, {
            "strategy_id": "intraday_market_reactive", "alloc": 1.0,
            "params": {**PROD_STANCE100_SPECS[0]["params"], "capital_allocation_pct": 1.0, "universe": lev_etf_uni},
        }),
        ("bear_tactical_5pct_prime2bp", "meritz_2027_prime_gt10b", True, PROD_STANCE100_SPECS[6]),
        ("target_rebalance_prime2bp", "meritz_2027_prime_gt10b", True, {
            "strategy_id": "target_rebalance", "alloc": 1.0,
            "params": {"enabled": True, "capital_allocation_pct": 1.0, "targets": {"SPY": 0.40, "QQQ": 0.25, "SCHD": 0.20, "TLT": 0.15}},
        }),
    ]
    for w_name, (ws, we) in b_windows.items():
        bms = {
            "SPY": compute_bh_metrics(imd_b, "SPY", ws, we),
            "QQQ": compute_bh_metrics(imd_b, "QQQ", ws, we),
        }
        strats_res: dict[str, Any] = {}
        for label, cost_p, flat_eod, sp in tb_b_specs:
            res = simulate_real_backtest(
                imd_b, [sp], start_date=ws, end_date=we,
                cost_preset_name=cost_p, fill_at="next_open",
                coordination_mode="single", flatten_leveraged_eod=flat_eod,
                universe_symbols_hint=set(lev_etf_uni) | set(SECTOR_11_UNIVERSE) | {"SGOV", "TLT", "SCHD", "SH", "PSQ", "RWM"},
            )
            strats_res[label] = _strip_curve(res)
        tb_b_out[w_name] = {"start": ws, "end": we, "benchmarks": bms, "strategies": strats_res}

    ablations = _run_h1_h8_ablations(
        imd_a, imd_b, a_full_start, a_end, "2023-01-03", "2026-12-11", picks_by_date
    )

    report: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "data_inventory": {**inv_meta, "top_picks_tracker": tracker_meta},
        "testbed_a": {
            "window": {
                "warmup_start": a_dates_1y[0],
                "eval_start": a_full_start,
                "eval_end": a_end,
                "is_end": a_is_end,
                "oos_start": a_oos_start,
            },
            "benchmarks": ta_benchmarks,
            "portfolio_runs": portfolio_runs,
            "individual_strategies": indiv_runs,
            "correlation_matrix": corr_matrix,
        },
        "testbed_b": tb_b_out,
        "ablations": ablations,
    }

    out_dir = diag_dir or DEFAULT_DIAG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "m1_baseline_diagnostic.json"
    md_path = out_dir / "m1_baseline_diagnostic.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def run_m2_comparison(diag_dir: Path | None = None) -> dict[str, Any]:
    """Run full Before (M1) vs After (M2) real-data IS/OOS evaluation and write M2 report + config JSON."""
    t0 = time.time()
    testbed_a, testbed_b, inv_meta = load_all_real_market_data()
    imd_a = build_indexed_market_data(testbed_a)
    imd_b = build_indexed_market_data(testbed_b)

    a_dates_1y = [d for d in imd_a.dates if d >= "2025-12-17"]
    a_full_start = a_dates_1y[60]
    a_end = a_dates_1y[-1]
    a_eval = [d for d in a_dates_1y if d >= a_full_start]
    a_is_end = a_eval[int(len(a_eval) * 0.60) - 1]
    a_oos_start = a_eval[int(len(a_eval) * 0.60)]
    b1_s, b1_e = a_eval[0], a_eval[63]
    b2_s, b2_e = a_eval[64], a_eval[127]
    b3_s, b3_e = a_eval[128], a_eval[-1]

    tb_b_hint = set(SECTOR_11_UNIVERSE) | {"SPY", "QQQ", "IWM", "SGOV", "BIL", "TQQQ", "TECL", "QLD", "SOXL", "SH", "PSQ", "RWM"}
    m2_tb_b_norm_specs = [
        {**M2_RECOMMENDED_STANCE100_SPECS[1], "alloc": 0.80, "params": {**M2_RECOMMENDED_STANCE100_SPECS[1]["params"], "capital_allocation_pct": 0.80}},
        M2_RECOMMENDED_STANCE100_SPECS[2],
        M2_RECOMMENDED_STANCE100_SPECS[3],
    ]

    ta_windows = {
        "full_191d_10k_prime2bp": dict(start_date=a_full_start, end_date=a_end, initial_capital_usd=10000.0, cost_preset_name="meritz_2027_prime_gt10b", fill_at="next_open"),
        "full_191d_25k_prime2bp": dict(start_date=a_full_start, end_date=a_end, initial_capital_usd=25000.0, cost_preset_name="meritz_2027_prime_gt10b", fill_at="next_open"),
        "full_191d_100k_prime2bp": dict(start_date=a_full_start, end_date=a_end, initial_capital_usd=100000.0, cost_preset_name="meritz_2027_prime_gt10b", fill_at="next_open"),
        "full_191d_10k_basic7bp": dict(start_date=a_full_start, end_date=a_end, initial_capital_usd=10000.0, cost_preset_name="meritz_basic_007", fill_at="next_open"),
        "is_60pct_prime2bp": dict(start_date=a_full_start, end_date=a_is_end, initial_capital_usd=10000.0, cost_preset_name="meritz_2027_prime_gt10b", fill_at="next_open"),
        "oos_40pct_prime2bp": dict(start_date=a_oos_start, end_date=a_end, initial_capital_usd=10000.0, cost_preset_name="meritz_2027_prime_gt10b", fill_at="next_open"),
        "rolling_block1": dict(start_date=b1_s, end_date=b1_e, initial_capital_usd=10000.0, cost_preset_name="meritz_2027_prime_gt10b", fill_at="next_open"),
        "rolling_block2": dict(start_date=b2_s, end_date=b2_e, initial_capital_usd=10000.0, cost_preset_name="meritz_2027_prime_gt10b", fill_at="next_open"),
        "rolling_block3": dict(start_date=b3_s, end_date=b3_e, initial_capital_usd=10000.0, cost_preset_name="meritz_2027_prime_gt10b", fill_at="next_open"),
    }

    ta_comp: dict[str, dict[str, Any]] = {}
    for w_lbl, kw in ta_windows.items():
        r_m1 = _strip_curve(simulate_real_backtest(imd_a, PROD_STANCE100_SPECS, coordination_mode="uncoordinated", flatten_leveraged_eod=True, **kw))
        r_m2 = _strip_curve(simulate_real_backtest(imd_a, M2_RECOMMENDED_STANCE100_SPECS, coordination_mode="coordinated", flatten_leveraged_eod=False, coordinator_kwargs=M2_COORDINATOR_KWARGS, **kw))
        ta_comp[w_lbl] = {
            "before_m1_uncoord": r_m1,
            "after_m2_coord": r_m2,
            "spy_bh": compute_bh_metrics(imd_a, "SPY", kw["start_date"], kw["end_date"]),
            "qqq_bh": compute_bh_metrics(imd_a, "QQQ", kw["start_date"], kw["end_date"]),
        }

    tb_windows = {
        "IS_2018_2022_prime2bp": ("2018-01-02", "2022-12-30", "meritz_2027_prime_gt10b"),
        "OOS_2023_2026_prime2bp": ("2023-01-03", "2026-12-11", "meritz_2027_prime_gt10b"),
        "Bear_2022_prime2bp": ("2022-01-03", "2022-12-30", "meritz_2027_prime_gt10b"),
        "Recent_OOS_2025_2026_prime2bp": ("2025-01-02", "2026-12-11", "meritz_2027_prime_gt10b"),
        "Full_9Y_2018_2026_prime2bp": ("2018-01-02", "2026-12-11", "meritz_2027_prime_gt10b"),
        "Full_9Y_2018_2026_basic7bp": ("2018-01-02", "2026-12-11", "meritz_basic_007"),
    }
    tb_comp: dict[str, dict[str, Any]] = {}
    for w_lbl, (ws, we, cp) in tb_windows.items():
        r_m1_raw = _strip_curve(simulate_real_backtest(imd_b, PROD_STANCE100_SPECS, start_date=ws, end_date=we, cost_preset_name=cp, fill_at="next_open", coordination_mode="uncoordinated", flatten_leveraged_eod=True, universe_symbols_hint=tb_b_hint))
        r_m2_raw = _strip_curve(simulate_real_backtest(imd_b, M2_RECOMMENDED_STANCE100_SPECS, start_date=ws, end_date=we, cost_preset_name=cp, fill_at="next_open", coordination_mode="coordinated", flatten_leveraged_eod=False, coordinator_kwargs=M2_COORDINATOR_KWARGS, universe_symbols_hint=tb_b_hint))
        r_m2_norm = _strip_curve(simulate_real_backtest(imd_b, m2_tb_b_norm_specs, start_date=ws, end_date=we, cost_preset_name=cp, fill_at="next_open", coordination_mode="coordinated", flatten_leveraged_eod=False, coordinator_kwargs=M2_COORDINATOR_KWARGS, universe_symbols_hint=tb_b_hint))
        tb_comp[w_lbl] = {
            "before_m1_uncoord": r_m1_raw,
            "after_m2_coord_raw55": r_m2_raw,
            "after_m2_coord_norm100": r_m2_norm,
            "spy_bh": compute_bh_metrics(imd_b, "SPY", ws, we),
            "qqq_bh": compute_bh_metrics(imd_b, "QQQ", ws, we),
        }

    # Validate M2 config against live safety & R3 constraints
    cfg_map = {sp["strategy_id"]: sp["params"] for sp in M2_RECOMMENDED_STANCE100_SPECS}
    val_res = validate_multi_strategy_config(cfg_map, execution_mode="live")
    alloc_sum = round(sum(sp["alloc"] for sp in M2_RECOMMENDED_STANCE100_SPECS), 6)
    lev_p = cfg_map["leveraged_trend_sleeve"]
    bear_p = cfg_map["bear_market_tactical"]
    r3_checks = {
        "schema_valid_live": val_res.valid,
        "schema_errors": val_res.errors,
        "allocation_sum": alloc_sum,
        "leveraged_target_in_10_15": 0.10 <= float(lev_p["leveraged_sleeve_target_pct"]) <= 0.15,
        "leveraged_max_le_15": float(lev_p["max_leveraged_exposure_pct"]) <= 0.15,
        "observed_max_lev_testbed_a": max(v["after_m2_coord"]["max_leveraged_exposure_pct"] for v in ta_comp.values()),
        "observed_max_lev_testbed_b": max(v["after_m2_coord_norm100"]["max_leveraged_exposure_pct"] for v in tb_comp.values()),
        "bear_1x_only": bear_p["enable_leveraged_inverse"] is False,
        "bear_alloc_5pct": abs(float(bear_p["capital_allocation_pct"]) - 0.05) < 1e-6,
        "bear_min_signals_ge_4": int(bear_p["min_bear_signals"]) >= 4,
    }

    # Build machine-readable config for Milestone 3 (presets.py & data/trading.db)
    rec_config = {
        "profile": {
            "preset_id": "ultra_aggressive",
            "stance": 100,
            "stance_label": "초공격형",
            "leverage_pct": 12.0,
            "max_leveraged_exposure_pct": 15.0,
            "bear_conservative": True,
        },
        "coordinator": M2_COORDINATOR_KWARGS,
        "active_strategies": [
            {
                "strategy_id": sp["strategy_id"],
                "enabled": True,
                "allocation": sp["alloc"],
                "priority": sp["priority"],
                "risk_budget_pct": sp["risk_budget_pct"],
                "params": {
                    **sp["params"],
                    # In production live execution, enable feed consensus/freshness checks
                    **({"use_etf_api_dynamic_universe": False, "use_etf_api_consensus": False, "enforce_feed_freshness": True} if sp["strategy_id"] == "etf_dual_momentum" else {}),
                    **({"require_quote_timestamp": True} if sp["strategy_id"] == "leveraged_trend_sleeve" else {}),
                },
            }
            for sp in M2_RECOMMENDED_STANCE100_SPECS
        ],
        "disabled_strategies": [
            "intraday_market_reactive",
            "ontap_quant_picks",
            "swing_trend_following",
            "volatility_contraction_breakout",
            "short_term_mean_reversion",
            "target_rebalance",
            "earnings_surprise_momentum",
            "opening_range_breakout",
            "event_driven_momentum",
        ],
        "r3_compliance": r3_checks,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    # Render Markdown Report
    hdr = "| Case | Return | CAGR | MDD | Sharpe | Sortino | Calmar | Trades | Win% | PF | Cost Drag | Cash Drag | Lev Max |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    def _row(lbl: str, m: dict[str, Any]) -> str:
        return (
            f"| {lbl} | {m['return_pct']:+.2f}% | {m['cagr_pct']:+.2f}% | {m['mdd_pct']:.2f}% | "
            f"{m['sharpe']:+.2f} | {m['sortino']:+.2f} | {m['calmar']:+.2f} | {m['trade_count']} | "
            f"{m['win_rate_pct']:.1f}% | {m['profit_factor']:.2f} | {m['cost_drag_pct']:.2f}% | "
            f"{m['cash_drag_pct']:.1f}% | {m['max_leveraged_exposure_pct']:.1f}% |"
        )

    lines: list[str] = [
        "# Milestone 2: Data-Driven Strategy Optimization & Before/After Validation Report",
        "",
        f"- **Generated**: `{rec_config['generated_at']}` | **Elapsed**: `{round(time.time() - t0, 2)}s`",
        f"- **Dataset**: `stock-api` {inv_meta['stock_api_tickers']} tickers (`{inv_meta['spy_1y_range'][0]}`..`{inv_meta['spy_1y_range'][1]}`); `etf-api` {inv_meta['etf_api_tickers']} ETFs (`{inv_meta['spy_10y_range'][0]}`..`{inv_meta['spy_10y_range'][1]}`)",
        "- **Recommended `stance=100` Mix**: `relative_strength_rotation` (`45%`) + `etf_dual_momentum` (`35%`) + `leveraged_trend_sleeve` (`15%`, target `12.0%` / max `15.0%`) + `bear_market_tactical` (`5%`, 1x inverse only, 4+ signals)",
        "",
        "## 1. Summary of M2 Code Fixes & New Algorithm",
        "- **H1 (`intraday_market_reactive.py`)**: Eliminated double-scaling of `alloc_scale` in `calculate_risk_based_size`.",
        "- **H4 (`intraday_market_reactive.py`)**: Prevented `is_leveraged_etf(sym)` from entering via regular equity loop (which bypassed the 15% cap) and decoupled leveraged sleeve from regular equity `available_slots`.",
        "- **H3 & Bear Churn (`bear_market_tactical.py`)**: Fixed `sector_breadth` attribute lookup (replacing dead `positive_sector_ratio`), added `require_structural_bear`, `exit_above_spy_sma20`, tunable `sharp_bounce_pct`, and full slot deployment (`1x` inverse only, `5%` alloc, `>=4` signals preserved).",
        "- **Coordinator (`portfolio_risk.py`)**: Fixed `'CHOPPY_NEUTRAL'` -> `'NEUTRAL_ROTATION'` suitability key; added `exempt_leveraged_from_sector_caps` so the 10-15% leveraged sleeve is bounded by `max_leveraged_exposure_pct <= 0.15` without starving non-leveraged tech/sector holdings; set T-bill (`SGOV`/`BIL`/`SHV`) default stop risk to `0.0`.",
        "- **EDM Churn Fix (`etf_dual_momentum.py`)**: Restricted mid-period `CRISIS_HALT` emergency liquidation to `BEAR` / high-VIX conditions (stopping 1-day dip liquidate->bootstrap loops, cutting trades from `911` -> `340-460`); added `score_hysteresis_pct`, `rebalance_drift_threshold_pct`, `biweekly` schedule, and `trend_sma_period`.",
        "- **RS Rotation Improvements (`relative_strength_rotation.py`)**: Wired `min_rotation_score_delta`, added `min_slot_usd` dynamic slot concentration for `$10k-$25k` accounts (solving H2 integer-share starvation), and added `market_trend_sma_period` + `vix_max_entry` regime protection.",
        "- **New Strategy (`leveraged_trend_sleeve.py`)**: Added trend-gated multi-day `TQQQ`/`TECL` sleeve (`12.0%` target / `<=15%` hard max with automatic mark-to-market trim above `13.8%` and `BIL` T-bill parking when trend breaks).",
        "",
        "## 2. Testbed A — Before (M1 Baseline) vs After (M2 Recommended)",
        "",
        hdr,
        sep,
    ]
    for w_lbl, res in ta_comp.items():
        lines.append(_row(f"`{w_lbl}` **Before (M1)**", res["before_m1_uncoord"]))
        lines.append(_row(f"`{w_lbl}` **After (M2)**", res["after_m2_coord"]))
    lines.append("")
    lines.append("### Testbed A Full-Period Per-Strategy Attribution (M2 Coordinated, $10k Prime 2bp)")
    lines.append(f"- Attribution (% of initial equity): `{ta_comp['full_191d_10k_prime2bp']['after_m2_coord']['per_strategy_attribution_pct']}`")
    lines.append(f"- Trade counts: `{ta_comp['full_191d_10k_prime2bp']['after_m2_coord']['per_strategy_trades']}`")
    lines.append("")
    lines.append("## 3. Testbed B (10Y Multi-Cycle ETFs) — Before vs After",
    )
    lines.append("")
    lines.append(hdr)
    lines.append(sep)
    for w_lbl, res in tb_comp.items():
        lines.append(_row(f"`{w_lbl}` **Before (M1)**", res["before_m1_uncoord"]))
        lines.append(_row(f"`{w_lbl}` **After (M2 Raw 55% ETF)**", res["after_m2_coord_raw55"]))
        lines.append(_row(f"`{w_lbl}` **After (M2 Norm 100%)**", res["after_m2_coord_norm100"]))
    lines.append("")
    lines.append("## 4. R3 Policy & Schema Validation Checks")
    lines.append("")
    for k, v in r3_checks.items():
        lines.append(f"- `{k}`: `{v}`")

    out_dir = diag_dir or DEFAULT_DIAG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m2_optimization_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "m2_recommended_config.json").write_text(json.dumps(rec_config, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"elapsed_seconds": round(time.time() - t0, 2), "testbed_a": ta_comp, "testbed_b": tb_comp, "r3_checks": r3_checks}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real-data IS/OOS walk-forward baseline or M2 comparison diagnostic.")
    parser.add_argument("--diag-dir", type=str, default=str(DEFAULT_DIAG_DIR))
    parser.add_argument("--mode", choices=("m1", "m2"), default="m1")
    args = parser.parse_args()
    if args.mode == "m2":
        res = run_m2_comparison(Path(args.diag_dir))
        print(f"=== M2 Comparison Complete in {res['elapsed_seconds']}s ===")
        print("R3 Checks:", res["r3_checks"])
        for k in ("full_191d_10k_prime2bp", "full_191d_25k_prime2bp", "full_191d_100k_prime2bp", "full_191d_10k_basic7bp", "is_60pct_prime2bp", "oos_40pct_prime2bp"):
            b = res["testbed_a"][k]["before_m1_uncoord"]
            a = res["testbed_a"][k]["after_m2_coord"]
            print(f"  TA {k:24s} | M1={b['return_pct']:+6.2f}% (CAGR={b['cagr_pct']:+6.2f}%) -> M2={a['return_pct']:+6.2f}% (CAGR={a['cagr_pct']:+6.2f}%, MDD={a['mdd_pct']:6.2f}%, Sh={a['sharpe']:+5.2f}, LevMax={a['max_leveraged_exposure_pct']:4.1f}%)")
        for k in ("IS_2018_2022_prime2bp", "OOS_2023_2026_prime2bp", "Bear_2022_prime2bp", "Recent_OOS_2025_2026_prime2bp", "Full_9Y_2018_2026_prime2bp", "Full_9Y_2018_2026_basic7bp"):
            b = res["testbed_b"][k]["before_m1_uncoord"]
            a_raw = res["testbed_b"][k]["after_m2_coord_raw55"]
            a_n = res["testbed_b"][k]["after_m2_coord_norm100"]
            print(f"  TB {k:28s} | M1={b['cagr_pct']:+6.2f}% -> M2_raw={a_raw['cagr_pct']:+6.2f}% | M2_norm100={a_n['cagr_pct']:+6.2f}% (ret={a_n['return_pct']:+7.2f}%, MDD={a_n['mdd_pct']:6.2f}%, Sh={a_n['sharpe']:+5.2f}, LevMax={a_n['max_leveraged_exposure_pct']:4.1f}%)")
        return 0

    report = run_diagnostic(Path(args.diag_dir))

    print(f"=== Diagnostic Complete in {report['elapsed_seconds']}s ===")
    print("Testbed A SPY B&H (191d):", report["testbed_a"]["benchmarks"]["full_191d"]["SPY"])
    print("Testbed A QQQ B&H (191d):", report["testbed_a"]["benchmarks"]["full_191d"]["QQQ"])
    for k, v in report["testbed_a"]["portfolio_runs"].items():
        print(f"  {k:44s} | ret={v['return_pct']:+6.2f}% | cagr={v['cagr_pct']:+6.2f}% | mdd={v['mdd_pct']:6.2f}% | sh={v['sharpe']:+5.2f} | cash_drag={v['cash_drag_pct']:5.1f}% | cost={v['cost_drag_pct']:4.2f}% | tr={v['trade_count']}")
    print("Testbed B OOS (2023-2026):")
    print("  SPY B&H:", report["testbed_b"]["OOS_2023_2026"]["benchmarks"]["SPY"])
    print("  QQQ B&H:", report["testbed_b"]["OOS_2023_2026"]["benchmarks"]["QQQ"])
    for k, v in report["testbed_b"]["OOS_2023_2026"]["strategies"].items():
        print(f"  {k:36s} | ret={v['return_pct']:+7.2f}% | cagr={v['cagr_pct']:+6.2f}% | mdd={v['mdd_pct']:6.2f}% | sh={v['sharpe']:+5.2f} | tr={v['trade_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
