"""v3.2 Portfolio-Level Risk Buckets, Shared Capital Pool, Concentration & Multi-Strategy Coordinator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState, Position
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_return_pct,
    calc_sma,
    count_trading_days_since,
)
from trading_algorithms.universe import (
    ETF_UNDERLYING_GROUP_MAP,
    SECTOR_ETFS,
    get_canonical_issuer,
    get_gics_sector,
    get_industry_group,
    get_leverage_factor,
    get_smart_group,
    get_sub_industry,
    get_tech_overlap_weight,
    get_underlying_group,
    is_bull_leveraged_etf,
    is_cash_parking_etf,
    is_inverse_etf,
    is_leveraged_etf,
)

# Risk-Bucket Identifiers (3-Layer Architecture: Shared Pool + Risk-Bucket Caps + Signal-Score Priority)
RISK_BUCKET_CORE_SHARED = "core_shared_pool"
RISK_BUCKET_EXTERNAL_QUANT = "external_quant"
RISK_BUCKET_LEVERAGED_INVERSE = "leveraged_inverse"

EXTERNAL_QUANT_STRATEGY_IDS: frozenset[str] = frozenset(
    {"quant_on_tap", "quant_on_tap_why", "quant_alpha", "ontap_quant_picks"}
)
LEVERAGED_INVERSE_STRATEGY_IDS: frozenset[str] = frozenset(
    {"leveraged_trend_sleeve", "leveraged_etf_daytrade", "bear_market_tactical"}
)
EXTENDED_HOURS_STRATEGY_IDS: frozenset[str] = frozenset(
    {"premarket_gap_catalyst", "afterhours_catalyst_drift"}
)

EXTERNAL_QUANT_SINGLE_CAPS: dict[str, float] = {
    "quant_on_tap": 0.05,
    "quant_on_tap_why": 0.05,
    "quant_alpha": 0.05,
    "ontap_quant_picks": 0.0,
}

LEVERAGED_STRATEGY_SINGLE_CAPS: dict[str, float] = {
    "leveraged_etf_daytrade": 0.05,
}

DEFAULT_RISK_BUCKET_CAPS: dict[str, float] = {
    RISK_BUCKET_LEVERAGED_INVERSE: 0.15,  # Unified leveraged + inverse ETF cap (<= 15%)
    RISK_BUCKET_EXTERNAL_QUANT: 0.15,     # External quant satellite feeds combined cap (<= 15%, <= 5% each)
    "extended_hours": 0.20,               # Thin-liquidity pre/after-hours tactical sub-cap (<= 20%)
}

# Virtual sizing base (% of total equity) passed to enabled core_shared_pool strategies during Pass 1
# signal generation so each strategy sizes individual trades cleanly (~8%-12% of account equity)
# without being starved by rigid per-strategy fixed-% walls.
SHARED_POOL_SIZING_BASE_BY_STRATEGY: dict[str, float] = {
    "relative_strength_rotation": 0.60,       # 5 leaders * 0.20 = 12% per leader
    "intraday_market_reactive": 0.55,         # 0.55 * 0.18 = ~9.9% per trade
    "swing_trend_following": 0.55,            # 0.55 * 0.18 = ~9.9% per trade
    "volatility_contraction_breakout": 0.45,  # 0.45 * 0.25 = ~11.25% per trade
    "earnings_surprise_momentum": 0.45,       # 0.45 * 0.25 = ~11.25% per trade
    "opening_range_breakout": 0.36,           # 0.36 * 0.30 = ~10.8% per trade
    "event_driven_momentum": 0.36,            # 0.36 * 0.30 = ~10.8% per trade
    "short_term_mean_reversion": 0.34,        # 0.34 * 0.30 = ~10.2% per trade
    "premarket_gap_catalyst": 0.16,           # 0.16 * 0.50 = 8.0% per trade
    "afterhours_catalyst_drift": 0.16,        # 0.16 * 0.50 = 8.0% per trade
    "etf_dual_momentum": 0.60,
    "target_rebalance": 0.50,
}


def classify_risk_bucket(strategy_id: str | None, symbol: str | None = None) -> str:
    """Classify a strategy or order/position into its governing portfolio risk bucket."""
    sid = str(strategy_id or "").strip()
    sym = str(symbol or "").strip().upper()
    if sym and (is_leveraged_etf(sym) or is_inverse_etf(sym)):
        return RISK_BUCKET_LEVERAGED_INVERSE
    if sid in LEVERAGED_INVERSE_STRATEGY_IDS:
        return RISK_BUCKET_LEVERAGED_INVERSE
    if sid in EXTERNAL_QUANT_STRATEGY_IDS:
        return RISK_BUCKET_EXTERNAL_QUANT
    return RISK_BUCKET_CORE_SHARED


def is_diversified_etf(symbol: str) -> bool:
    """Return True for unleveraged broad-index, sector, bond, or commodity ETFs (exempt from single-company stock cap)."""
    sym = str(symbol or "").strip().upper()
    if not sym or is_leveraged_etf(sym) or is_inverse_etf(sym):
        return False
    return sym in ETF_UNDERLYING_GROUP_MAP or sym in SECTOR_ETFS


# Market regime suitability multipliers across all 18 strategies (0.0 = pause new entries, 1.0 = full)
REGIME_STRATEGY_SUITABILITY: dict[str, dict[str, float]] = {
    "RISK_ON_TREND": {
        "intraday_market_reactive": 1.0,
        "ontap_quant_picks": 1.0,
        "quant_on_tap": 1.0,
        "quant_on_tap_why": 1.0,
        "quant_alpha": 1.0,
        "swing_trend_following": 1.0,
        "etf_dual_momentum": 1.0,
        "target_rebalance": 1.0,
        "earnings_surprise_momentum": 1.0,
        "opening_range_breakout": 1.0,
        "short_term_mean_reversion": 0.6,
        "relative_strength_rotation": 1.0,
        "volatility_contraction_breakout": 1.0,
        "event_driven_momentum": 1.0,
        "bear_market_tactical": 0.0,
        "leveraged_trend_sleeve": 1.0,
        "leveraged_etf_daytrade": 1.0,
        "premarket_gap_catalyst": 1.0,
        "afterhours_catalyst_drift": 1.0,
    },
    "NEUTRAL_ROTATION": {
        "intraday_market_reactive": 0.6,
        "ontap_quant_picks": 0.7,
        "quant_on_tap": 0.7,
        "quant_on_tap_why": 0.7,
        "quant_alpha": 0.7,
        "swing_trend_following": 0.5,
        "etf_dual_momentum": 0.8,
        "target_rebalance": 1.0,
        "earnings_surprise_momentum": 0.8,
        "opening_range_breakout": 0.5,
        "short_term_mean_reversion": 1.0,
        "relative_strength_rotation": 0.6,
        "volatility_contraction_breakout": 0.6,
        "event_driven_momentum": 0.8,
        "bear_market_tactical": 0.0,
        "leveraged_trend_sleeve": 1.0,
        "leveraged_etf_daytrade": 0.8,
        "premarket_gap_catalyst": 0.8,
        "afterhours_catalyst_drift": 0.8,
    },
    "RISK_OFF_DEFENSIVE": {
        "intraday_market_reactive": 0.0,
        "ontap_quant_picks": 0.0,
        "quant_on_tap": 0.0,
        "quant_on_tap_why": 0.0,
        "quant_alpha": 0.0,
        "swing_trend_following": 0.0,
        "etf_dual_momentum": 1.0,
        "target_rebalance": 0.5,
        "earnings_surprise_momentum": 0.4,
        "opening_range_breakout": 0.0,
        "short_term_mean_reversion": 0.5,
        "relative_strength_rotation": 0.0,
        "volatility_contraction_breakout": 0.0,
        "event_driven_momentum": 0.4,
        "bear_market_tactical": 1.0,
        "leveraged_trend_sleeve": 0.5,
        "leveraged_etf_daytrade": 0.0,
        "premarket_gap_catalyst": 0.4,
        "afterhours_catalyst_drift": 0.4,
    },
    "CRISIS_HALT": {
        "intraday_market_reactive": 0.0,
        "ontap_quant_picks": 0.0,
        "quant_on_tap": 0.0,
        "quant_on_tap_why": 0.0,
        "quant_alpha": 0.0,
        "swing_trend_following": 0.0,
        "etf_dual_momentum": 1.0,
        "target_rebalance": 0.0,
        "earnings_surprise_momentum": 0.0,
        "opening_range_breakout": 0.0,
        "short_term_mean_reversion": 0.0,
        "relative_strength_rotation": 0.0,
        "volatility_contraction_breakout": 0.0,
        "event_driven_momentum": 0.0,
        "bear_market_tactical": 0.8,
        "leveraged_trend_sleeve": 0.0,
        "leveraged_etf_daytrade": 0.0,
        "premarket_gap_catalyst": 0.0,
        "afterhours_catalyst_drift": 0.0,
    },
}


def compute_return_correlation(
    bars_a: list[OHLCVBar] | None,
    bars_b: list[OHLCVBar] | None,
    as_of: str,
    lookback: int = 30,
) -> float | None:
    """Compute Pearson correlation of trailing daily close-to-close returns between two symbols."""
    ha = bars_up_to(bars_a, as_of)
    hb = bars_up_to(bars_b, as_of)
    if len(ha) < 6 or len(hb) < 6:
        return None
    map_a = {b.date[:10]: b.close for b in ha if b.close > 0}
    map_b = {b.date[:10]: b.close for b in hb if b.close > 0}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if len(common) < 6:
        return None
    common = common[-(lookback + 1):]
    ra: list[float] = []
    rb: list[float] = []
    for i in range(1, len(common)):
        d0, d1 = common[i - 1], common[i]
        ra.append((map_a[d1] / map_a[d0]) - 1.0)
        rb.append((map_b[d1] / map_b[d0]) - 1.0)
    n = len(ra)
    if n < 5:
        return None
    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    var_a = sum((x - mean_a) ** 2 for x in ra)
    var_b = sum((y - mean_b) ** 2 for y in rb)
    denom = math.sqrt(var_a * var_b)
    if denom <= 1e-12:
        return None
    return max(-1.0, min(1.0, cov / denom))


@dataclass(slots=True)
class PortfolioRiskSnapshot:
    total_equity_usd: float
    gross_exposure_usd: float
    effective_exposure_usd: float
    open_stop_risk_usd: float
    open_stop_risk_pct: float
    leveraged_exposure_usd: float
    leveraged_exposure_pct: float
    sector_exposure_usd: dict[str, float] = field(default_factory=dict)
    industry_group_exposure_usd: dict[str, float] = field(default_factory=dict)
    sub_industry_exposure_usd: dict[str, float] = field(default_factory=dict)
    smart_group_exposure_usd: dict[str, float] = field(default_factory=dict)
    strategy_exposure_usd: dict[str, float] = field(default_factory=dict)
    strategy_open_risk_usd: dict[str, float] = field(default_factory=dict)
    tech_overlap_effective_usd: float = 0.0
    tech_overlap_effective_pct: float = 0.0
    underlying_overlap_exposure_usd: dict[str, float] = field(default_factory=dict)
    bucket_exposure_usd: dict[str, float] = field(default_factory=dict)
    bucket_exposure_pct: dict[str, float] = field(default_factory=dict)
    extended_hours_exposure_usd: float = 0.0


def compute_portfolio_risk_snapshot(
    portfolio: PortfolioState,
    *,
    default_stop_pct: float = 3.5,
) -> PortfolioRiskSnapshot:
    """Compute account-wide open stop-loss risk, risk-bucket usages, leverage-adjusted sector/sub-industry/strategy
    exposures, and look-through underlying tech overlap between leveraged ETFs and ordinary tech equities.

    Includes both held positions and open/partial pending buy orders.
    """
    equity = max(0.0, float(portfolio.total_equity_usd))
    gross = 0.0
    effective = 0.0
    open_risk = 0.0
    lev_usd = 0.0
    ext_hours_usd = 0.0
    tech_overlap_usd = 0.0
    sector_map: dict[str, float] = {}
    ig_map: dict[str, float] = {}
    sub_map: dict[str, float] = {}
    smart_map: dict[str, float] = {}
    strat_exp: dict[str, float] = {}
    strat_risk: dict[str, float] = {}
    underlying_map: dict[str, float] = {}
    bucket_map: dict[str, float] = {
        RISK_BUCKET_CORE_SHARED: 0.0,
        RISK_BUCKET_EXTERNAL_QUANT: 0.0,
        RISK_BUCKET_LEVERAGED_INVERSE: 0.0,
    }

    for sym, pos in portfolio.positions.items():
        if float(pos.qty) <= 0:
            continue
        mv = max(0.0, float(pos.market_value_usd))
        lev = get_leverage_factor(sym)
        eff_mv = mv * lev
        gross += mv
        effective += eff_mv
        owner = str(pos.owner_strategy_id or "unassigned").strip() or "unassigned"
        bkt = classify_risk_bucket(owner, sym)
        bucket_map[bkt] = bucket_map.get(bkt, 0.0) + mv
        if owner in EXTENDED_HOURS_STRATEGY_IDS:
            ext_hours_usd += mv
        if is_leveraged_etf(sym) or is_inverse_etf(sym):
            lev_usd += mv
        tech_w = get_tech_overlap_weight(sym)
        if tech_w > 0.0:
            tech_overlap_usd += eff_mv * tech_w
        u_grp = get_underlying_group(sym)
        if u_grp and u_grp in set(ETF_UNDERLYING_GROUP_MAP.values()):
            underlying_map[u_grp] = underlying_map.get(u_grp, 0.0) + eff_mv

        sec = get_gics_sector(sym)
        if sec:
            sector_map[sec] = sector_map.get(sec, 0.0) + eff_mv
        ig = get_industry_group(sym)
        if ig:
            ig_map[ig] = ig_map.get(ig, 0.0) + eff_mv
        sub = get_sub_industry(sym)
        if sub:
            sub_map[sub] = sub_map.get(sub, 0.0) + eff_mv
        sg = get_smart_group(sym)
        if sg:
            smart_map[sg] = smart_map.get(sg, 0.0) + eff_mv

        ref_px = float(pos.current_price or pos.avg_price or 0.0)
        stop_px = pos.initial_stop_loss
        if stop_px is not None and stop_px > 0 and ref_px > stop_px:
            pos_risk = float(pos.qty) * (ref_px - float(stop_px))
        elif ref_px > 0:
            eff_def_stop = 0.0 if is_cash_parking_etf(sym) else default_stop_pct
            pos_risk = mv * (eff_def_stop / 100.0) * lev
        else:
            pos_risk = 0.0
        open_risk += pos_risk

        strat_exp[owner] = strat_exp.get(owner, 0.0) + mv
        strat_risk[owner] = strat_risk.get(owner, 0.0) + pos_risk

    for order in portfolio.pending_orders:
        if order.side.strip().lower() != "buy" or order.status not in ("open", "partial"):
            continue
        rem_qty = order.remaining_qty
        rem_val = order.remaining_notional_usd
        if rem_qty <= 0 or rem_val <= 0:
            continue
        sym = order.symbol.strip().upper()
        lev = get_leverage_factor(sym)
        eff_val = rem_val * lev
        gross += rem_val
        effective += eff_val
        owner = str(order.owner_strategy_id or "unassigned").strip() or "unassigned"
        bkt = classify_risk_bucket(owner, sym)
        bucket_map[bkt] = bucket_map.get(bkt, 0.0) + rem_val
        if owner in EXTENDED_HOURS_STRATEGY_IDS:
            ext_hours_usd += rem_val
        if is_leveraged_etf(sym) or is_inverse_etf(sym):
            lev_usd += rem_val
        tech_w = get_tech_overlap_weight(sym)
        if tech_w > 0.0:
            tech_overlap_usd += eff_val * tech_w
        u_grp = get_underlying_group(sym)
        if u_grp and u_grp in set(ETF_UNDERLYING_GROUP_MAP.values()):
            underlying_map[u_grp] = underlying_map.get(u_grp, 0.0) + eff_val

        sec = get_gics_sector(sym)
        if sec:
            sector_map[sec] = sector_map.get(sec, 0.0) + eff_val
        ig = get_industry_group(sym)
        if ig:
            ig_map[ig] = ig_map.get(ig, 0.0) + eff_val
        sub = get_sub_industry(sym)
        if sub:
            sub_map[sub] = sub_map.get(sub, 0.0) + eff_val
        sg = get_smart_group(sym)
        if sg:
            smart_map[sg] = smart_map.get(sg, 0.0) + eff_val

        if order.stop_loss is not None and order.stop_loss > 0 and order.limit_price > order.stop_loss:
            ord_risk = rem_qty * (order.limit_price - order.stop_loss)
        else:
            eff_def_stop = 0.0 if is_cash_parking_etf(sym) else default_stop_pct
            ord_risk = rem_val * (eff_def_stop / 100.0) * lev
        open_risk += ord_risk

        strat_exp[owner] = strat_exp.get(owner, 0.0) + rem_val
        strat_risk[owner] = strat_risk.get(owner, 0.0) + ord_risk

    open_risk_pct = (open_risk / equity) * 100.0 if equity > 0 else 0.0
    lev_pct = (lev_usd / equity) * 100.0 if equity > 0 else 0.0
    tech_overlap_pct = (tech_overlap_usd / equity) * 100.0 if equity > 0 else 0.0
    bucket_pct = {
        k: round((v / equity) * 100.0, 4) if equity > 0 else 0.0
        for k, v in bucket_map.items()
    }
    return PortfolioRiskSnapshot(
        total_equity_usd=equity,
        gross_exposure_usd=round(gross, 4),
        effective_exposure_usd=round(effective, 4),
        open_stop_risk_usd=round(open_risk, 4),
        open_stop_risk_pct=round(open_risk_pct, 4),
        leveraged_exposure_usd=round(lev_usd, 4),
        leveraged_exposure_pct=round(lev_pct, 4),
        sector_exposure_usd={k: round(v, 4) for k, v in sector_map.items()},
        industry_group_exposure_usd={k: round(v, 4) for k, v in ig_map.items()},
        sub_industry_exposure_usd={k: round(v, 4) for k, v in sub_map.items()},
        smart_group_exposure_usd={k: round(v, 4) for k, v in smart_map.items()},
        strategy_exposure_usd={k: round(v, 4) for k, v in strat_exp.items()},
        strategy_open_risk_usd={k: round(v, 4) for k, v in strat_risk.items()},
        tech_overlap_effective_usd=round(tech_overlap_usd, 4),
        tech_overlap_effective_pct=round(tech_overlap_pct, 4),
        underlying_overlap_exposure_usd={k: round(v, 4) for k, v in underlying_map.items()},
        bucket_exposure_usd={k: round(v, 4) for k, v in bucket_map.items()},
        bucket_exposure_pct=bucket_pct,
        extended_hours_exposure_usd=round(ext_hours_usd, 4),
    )


@dataclass(slots=True)
class StrategySlot:
    strategy: BaseStrategy
    enabled: bool = True
    priority: int = 10
    capital_allocation_pct: float = 1.0
    risk_budget_pct: float | None = None  # optional per-strategy open stop-loss risk cap (% of account equity)
    expected_sharpe: float | None = None
    performance_score: float | None = None  # normalized [0..1] optional historical quality weight
    regime_suitability: dict[str, float] | None = None  # optional per-strategy regime multiplier override
    regime_pre_applied: bool = False  # True if auto-allocation already factored regime suitability


def compute_signal_priority_score(
    slot: StrategySlot,
    intent: OrderIntent,
    suitability: float = 1.0,
) -> float:
    """Compute unified [0..1] cross-strategy signal quality score for dynamic shared-pool capital ranking.

    Blends:
      - 40% signal confidence (`intent.confidence`)
      - 25% expected reward-to-risk & domain conviction (`live_rrr`/`rrr`, `rs_score`/`quant_score`/`trigger_score`;
            passive drift rebalance receives a lower baseline so active alpha signals take priority)
      - 20% market regime suitability (`suitability`)
      - 15% strategy historical quality / priority tier (`performance_score`, `expected_sharpe`, `slot.priority`)
    """
    sid = str(intent.strategy_id or "").strip()
    conf_v = max(0.0, min(1.0, float(intent.confidence or 0.0)))
    ind = intent.indicators if isinstance(intent.indicators, dict) else {}

    raw_rrr = ind.get("live_rrr")
    if raw_rrr is None:
        raw_rrr = ind.get("rrr")
    if raw_rrr is None:
        raw_rrr = ind.get("risk_reward_ratio")
    if raw_rrr is not None:
        try:
            rrr_norm = max(0.0, min(1.0, float(raw_rrr) / 3.0))
        except (TypeError, ValueError):
            rrr_norm = 0.50
    else:
        rrr_norm = 0.25 if sid == "target_rebalance" else 0.55

    alpha_hint: float | None = None
    for key, denom in (("quant_score", 100.0), ("trigger_score", 100.0), ("score", 100.0), ("rs_score", 25.0)):
        val = ind.get(key)
        if val is not None:
            try:
                alpha_hint = max(0.0, min(1.0, float(val) / denom))
                break
            except (TypeError, ValueError):
                pass
    if sid == "target_rebalance":
        conviction_v = 0.25
    elif alpha_hint is not None:
        conviction_v = 0.60 * rrr_norm + 0.40 * alpha_hint
    else:
        conviction_v = rrr_norm

    suit_v = max(0.0, min(1.0, float(suitability)))

    prio_norm = max(0.0, min(1.0, (100.0 - float(slot.priority)) / 100.0))
    if slot.performance_score is not None:
        perf_v = 0.70 * max(0.0, min(1.0, float(slot.performance_score))) + 0.30 * prio_norm
    elif slot.expected_sharpe is not None:
        sh_norm = max(0.0, min(1.0, (float(slot.expected_sharpe) + 0.5) / 3.0))
        perf_v = 0.70 * sh_norm + 0.30 * prio_norm
    else:
        perf_v = 0.50 * (0.30 if sid == "target_rebalance" else 0.65) + 0.50 * prio_norm

    score = 0.40 * conf_v + 0.25 * conviction_v + 0.20 * suit_v + 0.15 * perf_v
    return round(max(0.0, min(1.0, score)), 6)


@dataclass(slots=True)
class CoordinationReport:
    accepted_sells: list[OrderIntent] = field(default_factory=list)
    accepted_buys: list[OrderIntent] = field(default_factory=list)
    rejected_intents: list[dict[str, Any]] = field(default_factory=list)
    conflicts_resolved: list[dict[str, Any]] = field(default_factory=list)
    resized_intents: list[dict[str, Any]] = field(default_factory=list)
    capital_pool_mode: str = "fixed_sleeve"
    soft_target_mode: bool = False
    target_gross_exposure_pct: float = 0.95
    risk_bucket_caps_pct: dict[str, float] = field(default_factory=dict)
    risk_bucket_used_usd: dict[str, float] = field(default_factory=dict)
    opportunity_swaps: list[dict[str, Any]] = field(default_factory=list)


def evaluate_position_retention_score(
    pos: Position,
    as_of: str,
    market_data: dict[str, list[OHLCVBar]],
    spy_ret10: float | None = None,
) -> tuple[float, float, int | None, bool | None]:
    """Score an existing held position's retention strength in [0.05, 0.95] (lower = weaker / more stagnant).

    Returns (retention_score, unrealized_pnl_pct, holding_days, above_sma20).
    """
    sym = str(pos.symbol or "").strip().upper()
    avg_px = float(pos.avg_price or 0.0)
    cur_px = float(pos.current_price or avg_px or 0.0)
    pnl_pct = ((cur_px - avg_px) / avg_px) * 100.0 if (avg_px > 0 and cur_px > 0) else 0.0

    bars = [b for b in bars_up_to(market_data.get(sym), as_of) if math.isfinite(b.close) and b.close > 0]
    sma20 = calc_sma(bars, 20) if len(bars) >= 20 else None
    above_sma20: bool | None = (cur_px >= sma20) if (sma20 is not None and math.isfinite(sma20) and cur_px > 0) else None
    ret5 = calc_return_pct(bars, 5) if len(bars) >= 6 else None
    ret10 = calc_return_pct(bars, 10) if len(bars) >= 11 else None

    hold_days: int | None = None
    if pos.entry_date:
        if bars:
            hold_days = count_trading_days_since(bars, pos.entry_date, as_of)
        else:
            try:
                import datetime as _dt

                d0 = _dt.date.fromisoformat(str(pos.entry_date)[:10])
                d1 = _dt.date.fromisoformat(str(as_of)[:10])
                hold_days = max(0, (d1 - d0).days)
            except ValueError:
                hold_days = None

    score = 0.50
    if pnl_pct <= -3.0:
        score -= 0.22
    elif pnl_pct <= -1.0:
        score -= 0.14
    elif pnl_pct < 0.0:
        score -= 0.08
    elif pnl_pct < 1.5:
        score -= 0.04
    elif pnl_pct >= 3.0:
        score += 0.18
    else:
        score += 0.05

    if above_sma20 is True:
        score += 0.12
    elif above_sma20 is False:
        score -= 0.12

    if ret5 is not None and math.isfinite(ret5):
        if ret5 <= -2.0:
            score -= 0.10
        elif ret5 < 0.0:
            score -= 0.05
        elif ret5 >= 2.0:
            score += 0.08

    if ret10 is not None and spy_ret10 is not None and math.isfinite(ret10) and math.isfinite(spy_ret10):
        rs10 = ret10 - spy_ret10
        if rs10 <= -2.0:
            score -= 0.08
        elif rs10 >= 2.0:
            score += 0.06

    if hold_days is not None and hold_days >= 10 and pnl_pct < 2.0:
        score -= 0.08

    return round(max(0.05, min(0.95, score)), 4), round(pnl_pct, 2), hold_days, above_sma20


class PortfolioCoordinator:
    """Coordinates multiple strategies sharing one account's buying power and open risk budget.

    Supports two capital allocation architectures:
      1. `capital_pool_mode="fixed_sleeve"` (legacy default for isolated unit tests):
         Enforces rigid per-strategy `capital_allocation_pct` walls (`STRATEGY_CAPITAL_CAP`).
      2. `capital_pool_mode="shared_pool"` (production 3-layer architecture):
         Eliminates rigid per-strategy `%` silos on `core_shared_pool` strategies so idle sleeves never trap
         cash; ranks competing signals across all enabled strategies by unified `signal_score`; enforces
         hard portfolio **Risk-Bucket Caps** (`leveraged_inverse <= 15%`, `external_quant <= 15%` & `<= 5%` each,
         `single_position <= 12%`, `sector <= 35%`, `extended_hours <= 20%`); and auto-resizes partial-fit
         orders (`resize_to_caps=True`) instead of dropping whole trades.
    """

    def __init__(
        self,
        slots: list[StrategySlot],
        *,
        max_portfolio_open_risk_pct: float = 4.0,
        max_gross_exposure_pct: float = 0.95,
        max_sector_exposure_pct: float = 0.35,
        max_industry_group_exposure_pct: float | None = None,
        max_sub_industry_exposure_pct: float = 0.25,
        max_leveraged_exposure_pct: float = 0.15,
        max_correlated_exposure_pct: float | None = None,
        correlation_threshold: float = 0.80,
        correlation_lookback_days: int = 30,
        apply_regime_suitability: bool = False,
        exempt_leveraged_from_sector_caps: bool = True,
        max_single_position_pct: float | None = None,
        max_tech_overlap_effective_pct: float | None = None,
        allow_cash_parking_etfs: bool = False,
        allocation_scoring_mode: str | None = None,
        prevent_same_underlying_group_buys: bool = True,
        capital_pool_mode: str = "fixed_sleeve",
        risk_bucket_caps_pct: dict[str, float] | None = None,
        resize_to_caps: bool | None = None,
        min_order_usd: float = 25.0,
        exempt_etfs_from_single_position_cap: bool = True,
        soft_target_mode: bool = False,
        soft_flex_min_score: float = 0.72,
        soft_gross_flex_pct: float = 0.05,
        soft_single_flex_pct: float = 0.04,
        soft_sector_flex_pct: float = 0.10,
        soft_sub_industry_flex_pct: float = 0.08,
        soft_bucket_flex_pct: float = 0.05,
        soft_strategy_flex_pct: float = 0.025,
        enable_smart_diversification_bonus: bool = False,
        enable_opportunity_swap: bool = False,
        swap_min_new_signal_score: float = 0.72,
        swap_min_score_gap: float = 0.18,
        swap_min_holding_days: int = 3,
        swap_protect_winner_pct: float = 3.0,
        swap_max_per_cycle: int = 2,
        swap_max_turnover_pct: float = 0.15,
        swap_partial_threshold_mult: float = 1.8,
    ) -> None:
        self.slots = sorted(slots, key=lambda s: (s.priority, s.strategy.strategy_id))
        self.max_portfolio_open_risk_pct = float(max_portfolio_open_risk_pct)
        self.max_gross_exposure_pct = float(max_gross_exposure_pct)
        self.max_sector_exposure_pct = float(max_sector_exposure_pct)
        self.max_industry_group_exposure_pct = (
            float(max_industry_group_exposure_pct) if max_industry_group_exposure_pct is not None else None
        )
        self.max_sub_industry_exposure_pct = float(max_sub_industry_exposure_pct)
        self.max_leveraged_exposure_pct = float(max_leveraged_exposure_pct)
        self.max_correlated_exposure_pct = (
            float(max_correlated_exposure_pct) if max_correlated_exposure_pct is not None else None
        )
        self.correlation_threshold = float(correlation_threshold)
        self.correlation_lookback_days = max(10, int(correlation_lookback_days))
        self.apply_regime_suitability = bool(apply_regime_suitability)
        self.exempt_leveraged_from_sector_caps = bool(exempt_leveraged_from_sector_caps)
        self.max_single_position_pct = (
            float(max_single_position_pct) if max_single_position_pct is not None else None
        )
        self.max_tech_overlap_effective_pct = (
            float(max_tech_overlap_effective_pct) if max_tech_overlap_effective_pct is not None else None
        )
        self.allow_cash_parking_etfs = bool(allow_cash_parking_etfs)
        self.capital_pool_mode = (
            "shared_pool" if str(capital_pool_mode or "").strip().lower() == "shared_pool" else "fixed_sleeve"
        )
        if allocation_scoring_mode is None:
            self.allocation_scoring_mode = "signal_score" if self.capital_pool_mode == "shared_pool" else "priority"
        else:
            self.allocation_scoring_mode = str(allocation_scoring_mode).strip().lower()
        self.prevent_same_underlying_group_buys = bool(prevent_same_underlying_group_buys)
        merged_buckets = dict(DEFAULT_RISK_BUCKET_CAPS)
        merged_buckets[RISK_BUCKET_LEVERAGED_INVERSE] = self.max_leveraged_exposure_pct
        if isinstance(risk_bucket_caps_pct, dict):
            for bk, bv in risk_bucket_caps_pct.items():
                if bv is not None:
                    merged_buckets[str(bk)] = max(0.0, min(1.0, float(bv)))
        merged_buckets[RISK_BUCKET_LEVERAGED_INVERSE] = min(
            merged_buckets.get(RISK_BUCKET_LEVERAGED_INVERSE, self.max_leveraged_exposure_pct),
            self.max_leveraged_exposure_pct,
        )
        self.risk_bucket_caps_pct = merged_buckets
        self.resize_to_caps = (self.capital_pool_mode == "shared_pool") if resize_to_caps is None else bool(resize_to_caps)
        self.min_order_usd = max(0.0, float(min_order_usd))
        self.exempt_etfs_from_single_position_cap = bool(exempt_etfs_from_single_position_cap)
        self.soft_target_mode = bool(soft_target_mode)
        self.soft_flex_min_score = max(0.50, min(0.95, float(soft_flex_min_score)))
        self.soft_gross_flex_pct = max(0.0, min(0.10, float(soft_gross_flex_pct)))
        self.soft_single_flex_pct = max(0.0, min(0.12, float(soft_single_flex_pct)))
        self.soft_sector_flex_pct = max(0.0, min(0.20, float(soft_sector_flex_pct)))
        self.soft_sub_industry_flex_pct = max(0.0, min(0.15, float(soft_sub_industry_flex_pct)))
        self.soft_bucket_flex_pct = max(0.0, min(0.10, float(soft_bucket_flex_pct)))
        self.soft_strategy_flex_pct = max(0.0, min(0.06, float(soft_strategy_flex_pct)))
        self.enable_smart_diversification_bonus = bool(enable_smart_diversification_bonus)
        self.enable_opportunity_swap = bool(enable_opportunity_swap)
        self.swap_min_new_signal_score = max(0.50, min(0.98, float(swap_min_new_signal_score)))
        self.swap_min_score_gap = max(0.05, min(0.60, float(swap_min_score_gap)))
        self.swap_min_holding_days = max(0, int(swap_min_holding_days))
        self.swap_protect_winner_pct = max(0.5, float(swap_protect_winner_pct))
        self.swap_max_per_cycle = max(0, int(swap_max_per_cycle))
        self.swap_max_turnover_pct = max(0.0, min(0.50, float(swap_max_turnover_pct)))
        self.swap_partial_threshold_mult = max(1.1, float(swap_partial_threshold_mult))

    def _pass1_virtual_allocation_pct(self, slot: StrategySlot) -> float:
        """Determine the sizing equity base (`capital_allocation_pct`) shown to a strategy during signal generation."""
        sid = str(slot.strategy.strategy_id)
        configured = max(0.0, min(1.0, float(slot.capital_allocation_pct)))
        if self.capital_pool_mode != "shared_pool":
            return configured
        if not slot.enabled:
            return configured
        bkt = classify_risk_bucket(sid)
        if bkt == RISK_BUCKET_EXTERNAL_QUANT:
            single_cap = EXTERNAL_QUANT_SINGLE_CAPS.get(sid, 0.05)
            eff = configured if configured > 0 else single_cap
            return min(single_cap, eff)
        if bkt == RISK_BUCKET_LEVERAGED_INVERSE:
            lev_cap = self.risk_bucket_caps_pct.get(RISK_BUCKET_LEVERAGED_INVERSE, self.max_leveraged_exposure_pct)
            single_lev_cap = LEVERAGED_STRATEGY_SINGLE_CAPS.get(sid, lev_cap)
            eff = configured if configured > 0 else min(lev_cap, single_lev_cap)
            return min(lev_cap, single_lev_cap, eff)
        # Core Shared Pool: never starve an enabled core/tactical strategy behind a 0% or tiny fixed sleeve
        if sid == "target_rebalance":
            return configured if configured > 0 else min(self.max_gross_exposure_pct, 0.50)
        base = SHARED_POOL_SIZING_BASE_BY_STRATEGY.get(sid, 0.45)
        return min(self.max_gross_exposure_pct, max(configured, base))

    def coordinate_with_report(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> tuple[list[OrderIntent], CoordinationReport]:
        snap = compute_portfolio_risk_snapshot(portfolio)
        equity = snap.total_equity_usd
        max_open_risk_usd = equity * (self.max_portfolio_open_risk_pct / 100.0)
        rem_open_risk_usd = max(0.0, max_open_risk_usd - snap.open_stop_risk_usd)
        gross_used_usd = float(snap.gross_exposure_usd)
        lev_used_usd = float(snap.leveraged_exposure_usd)
        rem_gross_usd = max(0.0, equity * self.max_gross_exposure_pct - gross_used_usd)
        rem_lev_usd = max(0.0, equity * self.max_leveraged_exposure_pct - lev_used_usd)
        rem_bp = portfolio.effective_available_buying_power_usd()

        sec_used = dict(snap.sector_exposure_usd)
        ig_used = dict(snap.industry_group_exposure_usd)
        sub_used = dict(snap.sub_industry_exposure_usd)
        smart_used = dict(snap.smart_group_exposure_usd)
        if self.exempt_leveraged_from_sector_caps:
            for s, pos in portfolio.positions.items():
                if float(pos.qty) > 0 and (is_leveraged_etf(s) or is_inverse_etf(s)):
                    eff_mv = max(0.0, float(pos.market_value_usd)) * get_leverage_factor(s)
                    sc = get_gics_sector(s)
                    if sc and sc in sec_used:
                        sec_used[sc] = max(0.0, sec_used[sc] - eff_mv)
                    igc = get_industry_group(s)
                    if igc and igc in ig_used:
                        ig_used[igc] = max(0.0, ig_used[igc] - eff_mv)
                    sb = get_sub_industry(s)
                    if sb and sb in sub_used:
                        sub_used[sb] = max(0.0, sub_used[sb] - eff_mv)
                    sg = get_smart_group(s)
                    if sg and sg in smart_used:
                        smart_used[sg] = max(0.0, smart_used[sg] - eff_mv)
            for po in portfolio.pending_orders or ():
                if (
                    po.side.strip().lower() == "buy"
                    and po.status in ("open", "partial")
                    and po.remaining_notional_usd > 0
                    and (is_leveraged_etf(po.symbol) or is_inverse_etf(po.symbol))
                ):
                    eff_mv = po.remaining_notional_usd * get_leverage_factor(po.symbol)
                    sc = get_gics_sector(po.symbol)
                    if sc and sc in sec_used:
                        sec_used[sc] = max(0.0, sec_used[sc] - eff_mv)
                    igc = get_industry_group(po.symbol)
                    if igc and igc in ig_used:
                        ig_used[igc] = max(0.0, ig_used[igc] - eff_mv)
                    sb = get_sub_industry(po.symbol)
                    if sb and sb in sub_used:
                        sub_used[sb] = max(0.0, sub_used[sb] - eff_mv)
                    sg = get_smart_group(po.symbol)
                    if sg and sg in smart_used:
                        smart_used[sg] = max(0.0, smart_used[sg] - eff_mv)

        strat_exp_used = dict(snap.strategy_exposure_usd)
        strat_risk_used = dict(snap.strategy_open_risk_usd)
        bucket_used: dict[str, float] = {
            RISK_BUCKET_CORE_SHARED: float(snap.bucket_exposure_usd.get(RISK_BUCKET_CORE_SHARED, 0.0)),
            RISK_BUCKET_EXTERNAL_QUANT: float(snap.bucket_exposure_usd.get(RISK_BUCKET_EXTERNAL_QUANT, 0.0)),
            RISK_BUCKET_LEVERAGED_INVERSE: float(snap.bucket_exposure_usd.get(RISK_BUCKET_LEVERAGED_INVERSE, 0.0)),
        }
        ext_hours_used = float(snap.extended_hours_exposure_usd)

        sym_eff_exposure: dict[str, float] = {}
        for s, pos in portfolio.positions.items():
            if float(pos.qty) > 0:
                su = s.strip().upper()
                sym_eff_exposure[su] = sym_eff_exposure.get(su, 0.0) + max(0.0, float(pos.market_value_usd)) * get_leverage_factor(su)
        for po in portfolio.pending_orders or ():
            if po.side.strip().lower() == "buy" and po.status in ("open", "partial") and po.remaining_notional_usd > 0:
                su = po.symbol.strip().upper()
                sym_eff_exposure[su] = sym_eff_exposure.get(su, 0.0) + po.remaining_notional_usd * get_leverage_factor(su)

        # Pass 1: collect all intents per slot
        raw_sells: list[tuple[StrategySlot, OrderIntent]] = []
        raw_buys: list[tuple[StrategySlot, OrderIntent]] = []
        report = CoordinationReport(
            capital_pool_mode=self.capital_pool_mode,
            soft_target_mode=self.soft_target_mode,
            target_gross_exposure_pct=self.max_gross_exposure_pct,
            risk_bucket_caps_pct=dict(self.risk_bucket_caps_pct),
        )

        for slot in self.slots:
            prev_had_alloc = "capital_allocation_pct" in slot.strategy.params
            prev_alloc = slot.strategy.params.get("capital_allocation_pct")
            slot.strategy.params["capital_allocation_pct"] = self._pass1_virtual_allocation_pct(slot)
            try:
                raw_intents = slot.strategy.generate_signals(as_of, market_data, portfolio, context=context)
            finally:
                if prev_had_alloc:
                    slot.strategy.params["capital_allocation_pct"] = prev_alloc
                else:
                    slot.strategy.params.pop("capital_allocation_pct", None)

            for intent in raw_intents:
                if intent.side.strip().lower() == "sell":
                    raw_sells.append((slot, intent))
                else:
                    raw_buys.append((slot, intent))

        # Pass 2: accept risk-reducing SELLs first
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")
        pending_sell_syms = {s.strip().upper() for s in (portfolio.pending_sell_symbols or set())}
        pending_buy_syms = {s.strip().upper() for s in (portfolio.pending_buy_symbols or set())}
        pending_buy_owner: dict[str, str] = {}
        for po in portfolio.pending_orders or ():
            if po.status in ("open", "partial") and po.remaining_qty > 0:
                psym = po.symbol.strip().upper()
                if po.side.strip().lower() == "sell":
                    pending_sell_syms.add(psym)
                elif po.side.strip().lower() == "buy":
                    pending_buy_syms.add(psym)
                    if po.owner_strategy_id:
                        pending_buy_owner[psym] = str(po.owner_strategy_id).strip()

        sold_symbols: set[str] = set()
        for slot, intent in raw_sells:
            sym = intent.symbol.strip().upper()
            sid = intent.strategy_id
            if sym in sold_symbols:
                report.conflicts_resolved.append(
                    {"symbol": sym, "strategy_id": sid, "side": "sell", "reason": "DUPLICATE_SELL"}
                )
                continue
            if sym in pending_sell_syms:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "PENDING_SELL_EXISTS"})
                continue
            held_pos = portfolio.positions.get(sym)
            if held_pos is not None:
                owner_id = str(held_pos.owner_strategy_id or "").strip()
                if owner_id and owner_id != sid:
                    report.conflicts_resolved.append(
                        {"symbol": sym, "strategy_id": sid, "side": "sell", "reason": f"SELL_OWNERSHIP_VIOLATION:{owner_id}"}
                    )
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "SELL_OWNERSHIP_VIOLATION"})
                    continue
                if is_live_or_paper and not owner_id:
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "SELL_UNKNOWN_OWNER_IN_LIVE"})
                    continue
            sold_symbols.add(sym)
            report.accepted_sells.append(intent)

        has_bull_lev = any(
            float(p.qty) > 0 and is_bull_leveraged_etf(s) for s, p in portfolio.positions.items()
        ) or any(is_bull_leveraged_etf(s) for s in pending_buy_syms)
        has_bear_inv = any(
            float(p.qty) > 0 and is_inverse_etf(s) for s, p in portfolio.positions.items()
        ) or any(is_inverse_etf(s) for s in pending_buy_syms)
        active_regime_name = str((context.market_regime or {}).get("regime") or "").strip().upper() if context else ""

        live_entry_block_reason: str | None = None
        if is_live_or_paper:
            if portfolio.account_risk is None:
                live_entry_block_reason = "MISSING_ACCOUNT_RISK_STATE"
            elif portfolio.account_risk.kill_switch_active:
                live_entry_block_reason = "KILL_SWITCH_ACTIVE"
            elif context is None or not isinstance(context.market_session, dict) or not context.market_session:
                live_entry_block_reason = "MISSING_MARKET_SESSION"
            elif str(context.market_session.get("session") or "").strip().lower() in ("", "closed"):
                live_entry_block_reason = "MARKET_SESSION_CLOSED"
            elif not (context.live_quotes or context.live_quote_details):
                live_entry_block_reason = "MISSING_LIVE_MARKET_DATA"
            elif context.statuses:
                from trading_algorithms.data_quality import is_feed_fresh

                for fk in ("market_data", "live_quotes"):
                    if fk in context.statuses and not is_feed_fresh(context, fk, max_age_hours=1.0)[0]:
                        live_entry_block_reason = f"STALE_OR_OFFLINE_FEED:{fk}"
                        break

        def _resolve_suitability(slot_obj: StrategySlot, strategy_id: str) -> float:
            if not self.apply_regime_suitability or active_regime_name not in REGIME_STRATEGY_SUITABILITY:
                return 1.0
            custom_map = slot_obj.regime_suitability or slot_obj.strategy.params.get("regime_suitability")
            if isinstance(custom_map, dict) and active_regime_name in custom_map:
                return max(0.0, min(1.5, float(custom_map[active_regime_name])))
            return float(REGIME_STRATEGY_SUITABILITY[active_regime_name].get(strategy_id, 1.0))

        # Rank competing BUYs by unified signal score (or legacy fixed priority when requested)
        ordered_buys = list(raw_buys)
        for sl_o, it_o in ordered_buys:
            suit_v = _resolve_suitability(sl_o, it_o.strategy_id)
            sig_score = compute_signal_priority_score(sl_o, it_o, suitability=suit_v)
            if self.enable_smart_diversification_bonus and self.capital_pool_mode == "shared_pool" and equity > 0:
                sg_o = get_smart_group(it_o.symbol)
                if sg_o:
                    sg_pct = smart_used.get(sg_o, 0.0) / equity
                    if sg_pct <= 1e-6:
                        sig_score = min(1.0, sig_score + 0.02)
                        it_o.indicators["coord_smart_div_bonus"] = 0.02
                    elif sg_pct >= 0.12:
                        sig_score = max(0.0, sig_score - 0.015)
                        it_o.indicators["coord_smart_div_bonus"] = -0.015
            it_o.indicators["coord_signal_score"] = round(sig_score, 4)
            it_o.indicators["risk_bucket"] = classify_risk_bucket(it_o.strategy_id, it_o.symbol)

        if self.allocation_scoring_mode in ("signal_score", "risk_adjusted", "signal_quality_weighted"):
            ordered_buys.sort(
                key=lambda item: (
                    -float(item[1].indicators.get("coord_signal_score", 0.0)),
                    item[0].priority,
                    item[1].strategy_id,
                    item[1].symbol.strip().upper(),
                )
            )

        tech_overlap_used = float(snap.tech_overlap_effective_usd)
        bought_underlying_groups: set[str] = set()
        # Pass 3: evaluate BUY intents against shared-pool / risk-bucket / concentration caps
        swap_blocked_buys: list[tuple[OrderIntent, float, float, str]] = []
        bought_symbols: set[str] = set()
        bought_issuers: set[str] = set()

        # Issuer-level exposure & ownership maps (prevents GOOGL+GOOG / BRK-B+BRK-A duplicate bypass)
        issuer_mv_used: dict[str, float] = {}
        held_issuer_owner: dict[str, str] = {}
        pending_buy_issuers: set[str] = set()
        pending_buy_issuer_owner: dict[str, str] = {}
        for ps, pos in portfolio.positions.items():
            if float(pos.qty) > 0:
                iss = get_canonical_issuer(ps)
                issuer_mv_used[iss] = issuer_mv_used.get(iss, 0.0) + max(0.0, float(pos.market_value_usd))
                if pos.owner_strategy_id and iss not in held_issuer_owner:
                    held_issuer_owner[iss] = str(pos.owner_strategy_id).strip()
        for po in portfolio.pending_orders or ():
            if po.side.strip().lower() == "buy" and po.status in ("open", "partial") and po.remaining_qty > 0:
                iss = get_canonical_issuer(po.symbol)
                pending_buy_issuers.add(iss)
                issuer_mv_used[iss] = issuer_mv_used.get(iss, 0.0) + max(0.0, float(po.remaining_notional_usd))
                if po.owner_strategy_id and iss not in pending_buy_issuer_owner:
                    pending_buy_issuer_owner[iss] = str(po.owner_strategy_id).strip()

        # Pass 3: evaluate BUYs against conflict, ownership, Risk-Bucket Caps & concentration caps
        for slot, intent in ordered_buys:
            sid = intent.strategy_id
            sym = intent.symbol.strip().upper()
            bkt = classify_risk_bucket(sid, sym)

            if not slot.enabled:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "STRATEGY_DISABLED"})
                continue

            if live_entry_block_reason is not None:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": live_entry_block_reason})
                continue

            if sym in pending_buy_syms or sym in pending_sell_syms:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "PENDING_ORDER_EXISTS"})
                continue

            if is_cash_parking_etf(sym):
                is_invest_sel = bool(intent.indicators.get("is_investment_selection", False))
                strat_park = bool(slot.strategy.params.get("park_in_safe_asset", False))
                if not is_invest_sel and not (self.allow_cash_parking_etfs or strat_park):
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "CASH_PARKING_DISABLED"})
                    continue

            suit = _resolve_suitability(slot, sid)
            if self.apply_regime_suitability and active_regime_name in REGIME_STRATEGY_SUITABILITY:
                if suit <= 0.0:
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": f"REGIME_UNSUITABLE:{active_regime_name}"})
                    continue

            if (is_bull_leveraged_etf(sym) and has_bear_inv) or (is_inverse_etf(sym) and has_bull_lev):
                report.conflicts_resolved.append(
                    {"symbol": sym, "strategy_id": sid, "side": "buy", "reason": "OPPOSING_BULL_BEAR_ETF_CONFLICT"}
                )
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "OPPOSING_BULL_BEAR_ETF_CONFLICT"})
                continue

            if sym in sold_symbols:
                report.conflicts_resolved.append(
                    {"symbol": sym, "strategy_id": sid, "side": "buy", "reason": "CONFLICT_WITH_SELL_SIGNAL"}
                )
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "CONFLICT_WITH_SELL_SIGNAL"})
                continue

            if sym in bought_symbols or get_canonical_issuer(sym) in bought_issuers:
                report.conflicts_resolved.append(
                    {"symbol": sym, "strategy_id": sid, "side": "buy", "reason": "DUPLICATE_CROSS_STRATEGY_BUY"}
                )
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "DUPLICATE_CROSS_STRATEGY_BUY"})
                continue

            issuer = get_canonical_issuer(sym)
            if issuer in pending_buy_issuers and sym not in pending_buy_syms:
                report.conflicts_resolved.append(
                    {"symbol": sym, "strategy_id": sid, "side": "buy", "reason": f"DUPLICATE_ISSUER_PENDING_BUY:{issuer}"}
                )
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "DUPLICATE_CROSS_STRATEGY_BUY"})
                continue

            u_grp = get_underlying_group(sym)
            if (
                self.prevent_same_underlying_group_buys
                and not is_leveraged_etf(sym)
                and u_grp in set(ETF_UNDERLYING_GROUP_MAP.values())
                and u_grp in bought_underlying_groups
            ):
                report.conflicts_resolved.append(
                    {"symbol": sym, "strategy_id": sid, "side": "buy", "reason": f"DUPLICATE_UNDERLYING_GROUP:{u_grp}"}
                )
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "DUPLICATE_UNDERLYING_GROUP"})
                continue

            existing_pos = portfolio.positions.get(sym)
            existing_owner = (
                str(existing_pos.owner_strategy_id).strip()
                if (existing_pos is not None and float(existing_pos.qty) > 0 and existing_pos.owner_strategy_id)
                else held_issuer_owner.get(issuer, "")
            )
            if existing_owner and existing_owner != sid:
                report.conflicts_resolved.append(
                    {
                        "symbol": sym,
                        "strategy_id": sid,
                        "side": "buy",
                        "reason": f"OWNED_BY_OTHER_STRATEGY:{existing_owner}",
                    }
                )
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "OWNED_BY_OTHER_STRATEGY"})
                continue
            if (sym in pending_buy_owner and pending_buy_owner[sym] != sid) or (
                issuer in pending_buy_issuer_owner and pending_buy_issuer_owner[issuer] != sid
            ):
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "OWNED_BY_OTHER_STRATEGY"})
                continue

            # Regime suitability sizing adjustment without double-counting
            eff_suit_for_cap = 1.0 if slot.regime_pre_applied else suit
            if (
                self.apply_regime_suitability
                and not slot.regime_pre_applied
                and active_regime_name in REGIME_STRATEGY_SUITABILITY
                and 0.0 < suit < 1.0
            ):
                raw_int_mult = intent.indicators.get("size_multiplier")
                strat_int_mult = float(raw_int_mult) if (raw_int_mult is not None and float(raw_int_mult) > 0) else 1.0
                coord_scale = min(1.0, suit / strat_int_mult)
                intent.indicators["regime_suitability_mult"] = round(suit, 4)
                intent.indicators["strategy_internal_regime_mult"] = round(strat_int_mult, 4)
                intent.indicators["coord_regime_scale"] = round(coord_scale, 4)
                intent.indicators["regime_double_count_avoided"] = True
                if coord_scale < 0.999:
                    scaled_qty = float(math.floor(float(intent.qty) * coord_scale))
                    if scaled_qty < 1.0:
                        report.rejected_intents.append(
                            {"symbol": sym, "strategy_id": sid, "reason": f"REGIME_SCALED_BELOW_MIN_QTY:{suit:.2f}"}
                        )
                        continue
                    intent.qty = scaled_qty
                    if intent.target_weight is not None:
                        intent.target_weight = round(float(intent.target_weight) * coord_scale, 6)

            px = float(intent.limit_price or 0.0)
            orig_qty = float(intent.qty)
            notional = orig_qty * px
            if px <= 0 or orig_qty <= 0:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "BP_OR_GROSS_CAP"})
                continue

            lev = get_leverage_factor(sym)
            is_lev = is_leveraged_etf(sym) or is_inverse_etf(sym)
            sec = get_gics_sector(sym)
            ig = get_industry_group(sym)
            sub = get_sub_industry(sym)
            sg = get_smart_group(sym)

            sig_score_val = float(intent.indicators.get("coord_signal_score", 0.0))
            flex_scale = (
                min(1.0, max(0.0, (sig_score_val - self.soft_flex_min_score) / max(0.05, 1.0 - self.soft_flex_min_score)))
                if (self.soft_target_mode and sig_score_val >= self.soft_flex_min_score)
                else 0.0
            )
            if self.soft_target_mode:
                intent.indicators["coord_soft_target_mode"] = True
                intent.indicators["coord_soft_flex_scale"] = round(flex_scale, 4)

            eff_gross_pct = (
                min(0.96, self.max_gross_exposure_pct + self.soft_gross_flex_pct * flex_scale)
                if flex_scale > 0.0
                else self.max_gross_exposure_pct
            )
            eff_gross_room = (
                max(0.0, equity * eff_gross_pct - gross_used_usd)
                if equity > 0
                else rem_gross_usd
            )

            # Collect all applicable USD notional caps/targets in canonical evaluation order
            cap_checks: list[tuple[float, str]] = [
                (min(rem_bp, eff_gross_room), "BP_OR_GROSS_CAP"),
            ]

            # 1) Single-position target/cap (applies to single-company equities; diversified & leveraged/inverse ETFs use ETF/bucket targets)
            if (
                self.max_single_position_pct is not None
                and equity > 0
                and not (
                    self.exempt_etfs_from_single_position_cap
                    and (is_diversified_etf(sym) or is_leveraged_etf(sym) or is_inverse_etf(sym))
                )
            ):
                existing_mv = max(
                    issuer_mv_used.get(issuer, 0.0),
                    max(0.0, float(existing_pos.market_value_usd))
                    if (existing_pos and float(existing_pos.qty) > 0)
                    else 0.0,
                )
                eff_single_pct = self.max_single_position_pct + self.soft_single_flex_pct * flex_scale
                cap_checks.append(
                    (max(0.0, equity * eff_single_pct - existing_mv), "SINGLE_POSITION_CAP")
                )

            # 2) Per-strategy vs Shared-Pool + Risk-Bucket targets/caps
            if self.capital_pool_mode == "fixed_sleeve":
                if equity > 0:
                    raw_slot_pct = max(0.0, min(1.0, float(slot.capital_allocation_pct)))
                    if sid in LEVERAGED_STRATEGY_SINGLE_CAPS:
                        raw_slot_pct = min(raw_slot_pct, LEVERAGED_STRATEGY_SINGLE_CAPS[sid])
                    eff_slot_pct = min(1.0, raw_slot_pct + self.soft_strategy_flex_pct * flex_scale)
                    slot_cap_usd = equity * eff_slot_pct * min(1.0, eff_suit_for_cap)
                    cap_checks.append(
                        (max(0.0, slot_cap_usd - strat_exp_used.get(sid, 0.0)), "STRATEGY_CAPITAL_CAP")
                    )
            else:
                # Shared Pool + Risk-Bucket Targets (with autonomous high-conviction elasticity when soft_target_mode=True)
                if equity > 0:
                    if bkt == RISK_BUCKET_EXTERNAL_QUANT:
                        bkt_cap_pct = self.risk_bucket_caps_pct.get(RISK_BUCKET_EXTERNAL_QUANT, 0.15)
                        eff_q_bkt_pct = min(0.25, bkt_cap_pct + self.soft_bucket_flex_pct * flex_scale)
                        bkt_room = max(0.0, equity * eff_q_bkt_pct - bucket_used.get(RISK_BUCKET_EXTERNAL_QUANT, 0.0))
                        cap_checks.append((bkt_room, f"RISK_BUCKET_CAP:{RISK_BUCKET_EXTERNAL_QUANT}"))

                        single_q_cap = EXTERNAL_QUANT_SINGLE_CAPS.get(sid, 0.05)
                        if float(slot.capital_allocation_pct) > 0:
                            single_q_cap = min(single_q_cap, float(slot.capital_allocation_pct))
                        eff_single_q_cap = min(0.10, single_q_cap + self.soft_strategy_flex_pct * flex_scale)
                        q_slot_room = max(
                            0.0,
                            equity * eff_single_q_cap * min(1.0, eff_suit_for_cap) - strat_exp_used.get(sid, 0.0),
                        )
                        cap_checks.append((q_slot_room, "STRATEGY_CAPITAL_CAP"))
                    elif bkt == RISK_BUCKET_LEVERAGED_INVERSE:
                        bkt_cap_pct = self.risk_bucket_caps_pct.get(
                            RISK_BUCKET_LEVERAGED_INVERSE,
                            self.max_leveraged_exposure_pct,
                        )
                        eff_lev_bkt_pct = min(0.15, bkt_cap_pct)
                        bkt_room = max(0.0, equity * eff_lev_bkt_pct - bucket_used.get(RISK_BUCKET_LEVERAGED_INVERSE, 0.0))
                        cap_checks.append((bkt_room, "LEVERAGED_ETF_CAP"))
                        single_lev_cap = LEVERAGED_STRATEGY_SINGLE_CAPS.get(sid, bkt_cap_pct)
                        lev_slot_cap = min(bkt_cap_pct, single_lev_cap)
                        if float(slot.capital_allocation_pct) > 0:
                            lev_slot_cap = min(lev_slot_cap, float(slot.capital_allocation_pct))
                        eff_lev_slot_cap = min(eff_lev_bkt_pct, lev_slot_cap + (self.soft_strategy_flex_pct * 0.8) * flex_scale)
                        if sid in LEVERAGED_STRATEGY_SINGLE_CAPS or float(slot.capital_allocation_pct) > 0:
                            lev_slot_room = max(
                                0.0,
                                equity * eff_lev_slot_cap * min(1.0, eff_suit_for_cap) - strat_exp_used.get(sid, 0.0),
                            )
                            cap_checks.append((lev_slot_room, "STRATEGY_CAPITAL_CAP"))
                    elif sid in EXTENDED_HOURS_STRATEGY_IDS:
                        ext_cap_pct = self.risk_bucket_caps_pct.get("extended_hours", 0.20)
                        eff_ext_pct = min(0.30, ext_cap_pct + self.soft_bucket_flex_pct * flex_scale)
                        ext_room = max(0.0, equity * eff_ext_pct - ext_hours_used)
                        cap_checks.append((ext_room, "RISK_BUCKET_CAP:extended_hours"))

            # 3) Unified Leveraged ETF target/cap (new BUYs <= 15%; price appreciation never force-trims when enable_cap_auto_trim=False)
            if is_leveraged_etf(sym) or is_inverse_etf(sym):
                eff_lev_total_pct = min(0.15, self.max_leveraged_exposure_pct)
                eff_lev_room = max(0.0, equity * eff_lev_total_pct - lev_used_usd) if equity > 0 else rem_lev_usd
                cap_checks.append((eff_lev_room, "LEVERAGED_ETF_CAP"))

            # 4) Optional look-through tech overlap cap
            tech_w = get_tech_overlap_weight(sym)
            if self.max_tech_overlap_effective_pct is not None and equity > 0 and tech_w > 0.0:
                eff_tech_pct = self.max_tech_overlap_effective_pct + self.soft_sector_flex_pct * flex_scale
                tech_room_eff = max(0.0, equity * eff_tech_pct - tech_overlap_used)
                cap_checks.append((tech_room_eff / (lev * tech_w), "TECH_OVERLAP_EXPOSURE_CAP"))

            # 5) 3-Level GICS sector (L1), industry group (L2) & selective sub-industry (L3) concentration caps
            if not (is_lev and self.exempt_leveraged_from_sector_caps) and sec and equity > 0:
                eff_sec_pct = self.max_sector_exposure_pct + self.soft_sector_flex_pct * flex_scale
                sec_room_eff = max(0.0, equity * eff_sec_pct - sec_used.get(sec, 0.0))
                cap_checks.append((sec_room_eff / lev, "SECTOR_CONCENTRATION_CAP"))

            if (
                not (is_lev and self.exempt_leveraged_from_sector_caps)
                and self.max_industry_group_exposure_pct is not None
                and ig
                and equity > 0
            ):
                eff_ig_pct = self.max_industry_group_exposure_pct + self.soft_sub_industry_flex_pct * flex_scale
                ig_room_eff = max(0.0, equity * eff_ig_pct - ig_used.get(ig, 0.0))
                cap_checks.append((ig_room_eff / lev, "INDUSTRY_GROUP_CONCENTRATION_CAP"))

            if not (is_lev and self.exempt_leveraged_from_sector_caps) and sub and equity > 0:
                eff_sub_pct = self.max_sub_industry_exposure_pct + self.soft_sub_industry_flex_pct * flex_scale
                sub_room_eff = max(0.0, equity * eff_sub_pct - sub_used.get(sub, 0.0))
                cap_checks.append((sub_room_eff / lev, "SUB_INDUSTRY_CONCENTRATION_CAP"))

            # 6) Pairwise return correlation concentration cap
            if self.max_correlated_exposure_pct is not None and equity > 0 and sym in market_data:
                corr_existing_eff = 0.0
                for other_sym, other_eff_usd in sym_eff_exposure.items():
                    if other_sym == sym or other_eff_usd <= 0:
                        continue
                    corr = compute_return_correlation(
                        market_data.get(sym),
                        market_data.get(other_sym),
                        as_of,
                        lookback=self.correlation_lookback_days,
                    )
                    if corr is not None and corr >= self.correlation_threshold:
                        corr_existing_eff += other_eff_usd
                corr_room_eff = max(0.0, equity * self.max_correlated_exposure_pct - corr_existing_eff)
                cap_checks.append((corr_room_eff / lev, "CORRELATION_CONCENTRATION_CAP"))

            # 7) Open stop-loss risk caps (portfolio-wide & optional per-strategy risk budget)
            sl = intent.indicators.get("stop_loss")
            if sl is not None and float(sl) > 0 and px > float(sl):
                risk_per_share = max(0.0, px - float(sl))
            elif sym in ("SGOV", "BIL", "SHV"):
                risk_per_share = 0.0
            else:
                risk_per_share = px * 0.035 * lev

            if risk_per_share > 0:
                port_risk_room_usd = (rem_open_risk_usd / risk_per_share) * px
                cap_checks.append((port_risk_room_usd, "PORTFOLIO_OPEN_RISK_CAP"))
                if slot.risk_budget_pct is not None and equity > 0:
                    slot_max_risk_usd = equity * (float(slot.risk_budget_pct) / 100.0)
                    slot_rem_risk = max(0.0, slot_max_risk_usd - strat_risk_used.get(sid, 0.0))
                    cap_checks.append(((slot_rem_risk / risk_per_share) * px, "STRATEGY_RISK_BUDGET_CAP"))

            violated = [(room, reason) for room, reason in cap_checks if notional > room + 1e-6]
            if violated:
                if not self.resize_to_caps:
                    block_reason = violated[0][1]
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": block_reason})
                    if block_reason == "BP_OR_GROSS_CAP" and sig_score_val >= self.swap_min_new_signal_score:
                        swap_blocked_buys.append((intent, sig_score_val, max(0.0, notional - violated[0][0]), block_reason))
                    continue
                tightest_room, tightest_reason = min(violated, key=lambda x: x[0])
                clamped_qty = float(math.floor((max(0.0, tightest_room) + 1e-6) / px))
                eff_min_resized_usd = float(self.min_order_usd)
                if bkt == RISK_BUCKET_EXTERNAL_QUANT and equity >= 5000.0:
                    q_cap_pct = min(
                        EXTERNAL_QUANT_SINGLE_CAPS.get(sid, 0.05),
                        float(slot.capital_allocation_pct) if float(slot.capital_allocation_pct) > 0 else 0.05,
                    )
                    eff_min_resized_usd = max(eff_min_resized_usd, equity * q_cap_pct * 0.30)
                if clamped_qty < 1.0 or clamped_qty * px < eff_min_resized_usd:
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": tightest_reason})
                    if tightest_reason == "BP_OR_GROSS_CAP" and sig_score_val >= self.swap_min_new_signal_score:
                        swap_blocked_buys.append((intent, sig_score_val, max(0.0, notional - max(0.0, tightest_room)), tightest_reason))
                    continue
                intent.qty = clamped_qty
                notional = clamped_qty * px
                if intent.target_weight is not None and orig_qty > 0:
                    intent.target_weight = round(float(intent.target_weight) * (clamped_qty / orig_qty), 6)
                intent.indicators["coord_resized_from_qty"] = orig_qty
                intent.indicators["coord_limiting_cap"] = tightest_reason
                report.resized_intents.append(
                    {
                        "symbol": sym,
                        "strategy_id": sid,
                        "from_qty": orig_qty,
                        "to_qty": clamped_qty,
                        "limiting_cap": tightest_reason,
                    }
                )

            eff_notional = notional * lev
            tech_add = eff_notional * tech_w
            est_risk = float(intent.qty) * risk_per_share

            report.accepted_buys.append(intent)
            bought_symbols.add(sym)
            bought_issuers.add(issuer)
            issuer_mv_used[issuer] = issuer_mv_used.get(issuer, 0.0) + notional
            if not is_lev and u_grp in set(ETF_UNDERLYING_GROUP_MAP.values()):
                bought_underlying_groups.add(u_grp)
            tech_overlap_used += tech_add
            rem_bp = max(0.0, rem_bp - notional)
            gross_used_usd += notional
            rem_gross_usd = max(0.0, rem_gross_usd - notional)
            rem_open_risk_usd = max(0.0, rem_open_risk_usd - est_risk)
            strat_exp_used[sid] = strat_exp_used.get(sid, 0.0) + notional
            strat_risk_used[sid] = strat_risk_used.get(sid, 0.0) + est_risk
            bucket_used[bkt] = bucket_used.get(bkt, 0.0) + notional
            if sid in EXTENDED_HOURS_STRATEGY_IDS:
                ext_hours_used += notional
            sym_eff_exposure[sym] = sym_eff_exposure.get(sym, 0.0) + eff_notional
            if is_leveraged_etf(sym) or is_inverse_etf(sym):
                lev_used_usd += notional
                rem_lev_usd = max(0.0, rem_lev_usd - notional)
            if is_bull_leveraged_etf(sym):
                has_bull_lev = True
            if is_inverse_etf(sym):
                has_bear_inv = True
            if sec and not (is_lev and self.exempt_leveraged_from_sector_caps):
                sec_used[sec] = sec_used.get(sec, 0.0) + eff_notional
            if ig and not (is_lev and self.exempt_leveraged_from_sector_caps):
                ig_used[ig] = ig_used.get(ig, 0.0) + eff_notional
            if sub and not (is_lev and self.exempt_leveraged_from_sector_caps):
                sub_used[sub] = sub_used.get(sub, 0.0) + eff_notional
            if sg and not (is_lev and self.exempt_leveraged_from_sector_caps):
                smart_used[sg] = smart_used.get(sg, 0.0) + eff_notional

        # Pass 4 (Option A): Dynamic Opportunity-Cost Cross-Selling (stagnant/weak holdings only; protects uptrend winners)
        if self.enable_opportunity_swap and swap_blocked_buys and equity > 0 and self.swap_max_per_cycle > 0:
            spy_bars = [b for b in bars_up_to(market_data.get("SPY"), as_of) if math.isfinite(b.close) and b.close > 0]
            spy_ret10 = calc_return_pct(spy_bars, 10) if len(spy_bars) >= 11 else None
            max_turnover_usd = equity * self.swap_max_turnover_pct
            swap_turnover_usd = 0.0
            swaps_done = 0

            for buy_intent, buy_score, needed_usd, block_reason in sorted(
                swap_blocked_buys, key=lambda x: (-x[1], -x[2])
            ):
                if swaps_done >= self.swap_max_per_cycle or swap_turnover_usd >= max_turnover_usd:
                    break
                if needed_usd <= 0:
                    continue
                new_sym = buy_intent.symbol.strip().upper()
                new_issuer = get_canonical_issuer(new_sym)
                new_sg = get_smart_group(new_sym)
                new_ig = get_industry_group(new_sym)

                # Build eligible swap candidates: Tier 0 (cash parking ETFs) then Tier 1 (weak/stagnant holdings)
                candidates: list[tuple[int, float, float, str, Position, float, int | None, bool | None, float]] = []
                for pos_sym_raw, pos in portfolio.positions.items():
                    pos_sym = pos_sym_raw.strip().upper()
                    if not pos_sym or pos_sym in sold_symbols or pos_sym in pending_sell_syms:
                        continue
                    if get_canonical_issuer(pos_sym) == new_issuer:
                        continue
                    sellable = float(math.floor(max(0.0, float(pos.sellable_qty))))
                    cur_px = float(pos.current_price or pos.avg_price or 0.0)
                    if sellable < 1.0 or cur_px <= 0.0:
                        continue
                    pos_mv = sellable * cur_px
                    if pos_mv < self.min_order_usd:
                        continue

                    if is_cash_parking_etf(pos_sym):
                        candidates.append((0, 0.0, 0.0, pos_sym, pos, 0.0, None, None, buy_score))
                        continue

                    ret_score, pnl_pct, hold_days, above_sma20 = evaluate_position_retention_score(
                        pos, as_of, market_data, spy_ret10=spy_ret10
                    )
                    # Option A Guard 1: minimum holding period
                    if hold_days is not None and hold_days < self.swap_min_holding_days:
                        continue
                    # Option A Guard 2: protect rising winners (+3% or healthy uptrend >= +2% above SMA20)
                    if pnl_pct >= self.swap_protect_winner_pct and (above_sma20 is True or above_sma20 is None):
                        continue
                    if pnl_pct >= 2.0 and above_sma20 is True:
                        continue
                    # Option A Guard 3: minimum conviction/opportunity gap hurdle
                    gap = buy_score - ret_score
                    if gap < self.swap_min_score_gap:
                        continue

                    # Slight tie-break priority if freeing concentration in the same smart group / industry group
                    rank_score = ret_score
                    if (new_sg and get_smart_group(pos_sym) == new_sg) or (new_ig and get_industry_group(pos_sym) == new_ig):
                        rank_score -= 0.04
                    candidates.append((1, rank_score, ret_score, pos_sym, pos, pnl_pct, hold_days, above_sma20, gap))

                candidates.sort(key=lambda c: (c[0], c[1], c[5]))
                freed_usd = 0.0
                for tier, _rk, ret_score, cand_sym, pos, pnl_pct, hold_days, above_sma20, gap in candidates:
                    if swaps_done >= self.swap_max_per_cycle or swap_turnover_usd >= max_turnover_usd:
                        break
                    if freed_usd >= needed_usd:
                        break
                    cur_px = float(pos.current_price or pos.avg_price or 0.0)
                    sellable = float(math.floor(max(0.0, float(pos.sellable_qty))))
                    pos_mv = sellable * cur_px
                    rem_turnover = max(0.0, max_turnover_usd - swap_turnover_usd)
                    if pos_mv > rem_turnover and tier != 0:
                        # Fit within daily turnover cap if partial leaves viable remainder
                        cap_qty = float(math.floor(rem_turnover / cur_px))
                        if cap_qty < 1.0 or cap_qty * cur_px < self.min_order_usd:
                            continue
                        sell_qty = cap_qty
                    elif pos_mv > (needed_usd - freed_usd) * self.swap_partial_threshold_mult:
                        partial_qty = float(math.ceil((needed_usd - freed_usd) / cur_px))
                        if partial_qty < sellable and (sellable - partial_qty) * cur_px >= self.min_order_usd:
                            sell_qty = partial_qty
                        else:
                            sell_qty = sellable
                    else:
                        sell_qty = sellable

                    sell_notional = sell_qty * cur_px
                    if sell_qty < 1.0 or sell_notional < self.min_order_usd:
                        continue

                    owner_sid = str(pos.owner_strategy_id or buy_intent.strategy_id or "portfolio_coordinator").strip()
                    swap_sell = OrderIntent(
                        strategy_id=owner_sid,
                        symbol=cand_sym,
                        exchange=str(pos.exchange or "NASD"),
                        side="sell",
                        qty=sell_qty,
                        order_type="limit",
                        limit_price=round(cur_px, 4),
                        confidence=round(buy_score, 4),
                        is_risk_reducing=True,
                        rationale_summary=(
                            f"Opportunity swap ({block_reason}): sell {cand_sym} "
                            f"(pnl={pnl_pct:+.1f}%, ret={ret_score:.2f}) -> fund {new_sym} "
                            f"(score={buy_score:.2f}, gap={gap:+.2f})"
                        ),
                        indicators={
                            "opportunity_cost_swap": True,
                            "swap_tier": "cash_parking" if tier == 0 else "stagnant_weak",
                            "swap_for_symbol": new_sym,
                            "swap_for_strategy": buy_intent.strategy_id,
                            "swap_for_score": round(buy_score, 4),
                            "retention_score": round(ret_score, 4),
                            "score_gap": round(gap, 4),
                            "unrealized_pnl_pct": round(pnl_pct, 2),
                            "holding_days": hold_days,
                            "above_sma20": above_sma20,
                            "swap_block_reason": block_reason,
                            "is_partial_swap": sell_qty < sellable,
                        },
                        feeds_used=["portfolio_coordinator", "market_data"],
                    )
                    report.accepted_sells.append(swap_sell)
                    sold_symbols.add(cand_sym)
                    freed_usd += sell_notional
                    swap_turnover_usd += sell_notional
                    swaps_done += 1
                    report.opportunity_swaps.append(
                        {
                            "sell_symbol": cand_sym,
                            "sell_qty": sell_qty,
                            "sell_notional_usd": round(sell_notional, 2),
                            "is_partial": sell_qty < sellable,
                            "sell_pnl_pct": round(pnl_pct, 2),
                            "retention_score": round(ret_score, 4),
                            "buy_symbol": new_sym,
                            "buy_strategy_id": buy_intent.strategy_id,
                            "buy_score": round(buy_score, 4),
                            "score_gap": round(gap, 4),
                            "block_reason": block_reason,
                        }
                    )

        report.risk_bucket_used_usd = {k: round(v, 4) for k, v in bucket_used.items()}
        return report.accepted_sells + report.accepted_buys, report

    def generate_coordinated_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        intents, _report = self.coordinate_with_report(as_of, market_data, portfolio, context=context)
        return intents
