"""v3.1 Portfolio-Level Risk Budget, Concentration, Correlation & Multi-Strategy Coordinator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.strategies.base import BaseStrategy, bars_up_to
from trading_algorithms.universe import (
    ETF_UNDERLYING_GROUP_MAP,
    get_gics_sector,
    get_leverage_factor,
    get_sub_industry,
    get_tech_overlap_weight,
    get_underlying_group,
    is_bull_leveraged_etf,
    is_cash_parking_etf,
    is_inverse_etf,
    is_leveraged_etf,
)

# Market regime suitability multipliers across all 12 strategies (0.0 = pause new entries, 1.0 = full)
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
    sub_industry_exposure_usd: dict[str, float] = field(default_factory=dict)
    strategy_exposure_usd: dict[str, float] = field(default_factory=dict)
    strategy_open_risk_usd: dict[str, float] = field(default_factory=dict)
    tech_overlap_effective_usd: float = 0.0
    tech_overlap_effective_pct: float = 0.0
    underlying_overlap_exposure_usd: dict[str, float] = field(default_factory=dict)


def compute_portfolio_risk_snapshot(
    portfolio: PortfolioState,
    *,
    default_stop_pct: float = 3.5,
) -> PortfolioRiskSnapshot:
    """Compute account-wide open stop-loss risk, leverage-adjusted sector/sub-industry/strategy exposures,
    and look-through underlying tech overlap between leveraged ETFs and ordinary tech equities.

    Includes both held positions and open/partial pending buy orders.
    """
    equity = max(0.0, float(portfolio.total_equity_usd))
    gross = 0.0
    effective = 0.0
    open_risk = 0.0
    lev_usd = 0.0
    tech_overlap_usd = 0.0
    sector_map: dict[str, float] = {}
    sub_map: dict[str, float] = {}
    strat_exp: dict[str, float] = {}
    strat_risk: dict[str, float] = {}
    underlying_map: dict[str, float] = {}

    for sym, pos in portfolio.positions.items():
        if float(pos.qty) <= 0:
            continue
        mv = max(0.0, float(pos.market_value_usd))
        lev = get_leverage_factor(sym)
        eff_mv = mv * lev
        gross += mv
        effective += eff_mv
        if is_leveraged_etf(sym):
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
        sub = get_sub_industry(sym)
        if sub:
            sub_map[sub] = sub_map.get(sub, 0.0) + eff_mv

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

        owner = str(pos.owner_strategy_id or "unassigned").strip() or "unassigned"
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
        if is_leveraged_etf(sym):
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
        sub = get_sub_industry(sym)
        if sub:
            sub_map[sub] = sub_map.get(sub, 0.0) + eff_val

        if order.stop_loss is not None and order.stop_loss > 0 and order.limit_price > order.stop_loss:
            ord_risk = rem_qty * (order.limit_price - order.stop_loss)
        else:
            eff_def_stop = 0.0 if is_cash_parking_etf(sym) else default_stop_pct
            ord_risk = rem_val * (eff_def_stop / 100.0) * lev
        open_risk += ord_risk

        owner = str(order.owner_strategy_id or "unassigned").strip() or "unassigned"
        strat_exp[owner] = strat_exp.get(owner, 0.0) + rem_val
        strat_risk[owner] = strat_risk.get(owner, 0.0) + ord_risk

    open_risk_pct = (open_risk / equity) * 100.0 if equity > 0 else 0.0
    lev_pct = (lev_usd / equity) * 100.0 if equity > 0 else 0.0
    tech_overlap_pct = (tech_overlap_usd / equity) * 100.0 if equity > 0 else 0.0
    return PortfolioRiskSnapshot(
        total_equity_usd=equity,
        gross_exposure_usd=round(gross, 4),
        effective_exposure_usd=round(effective, 4),
        open_stop_risk_usd=round(open_risk, 4),
        open_stop_risk_pct=round(open_risk_pct, 4),
        leveraged_exposure_usd=round(lev_usd, 4),
        leveraged_exposure_pct=round(lev_pct, 4),
        sector_exposure_usd={k: round(v, 4) for k, v in sector_map.items()},
        sub_industry_exposure_usd={k: round(v, 4) for k, v in sub_map.items()},
        strategy_exposure_usd={k: round(v, 4) for k, v in strat_exp.items()},
        strategy_open_risk_usd={k: round(v, 4) for k, v in strat_risk.items()},
        tech_overlap_effective_usd=round(tech_overlap_usd, 4),
        tech_overlap_effective_pct=round(tech_overlap_pct, 4),
        underlying_overlap_exposure_usd={k: round(v, 4) for k, v in underlying_map.items()},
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


@dataclass(slots=True)
class CoordinationReport:
    accepted_sells: list[OrderIntent] = field(default_factory=list)
    accepted_buys: list[OrderIntent] = field(default_factory=list)
    rejected_intents: list[dict[str, Any]] = field(default_factory=list)
    conflicts_resolved: list[dict[str, Any]] = field(default_factory=list)


class PortfolioCoordinator:
    """Coordinates multiple strategies sharing one account's buying power and open risk budget.

    Guarantees:
      - Independent strategy activation (`enabled=False` blocks new BUYs while preserving risk-reducing SELLs).
      - Per-strategy capital allocation (`capital_allocation_pct`) and optional per-strategy risk budget (`risk_budget_pct`).
      - Deterministic same-symbol conflict resolution: risk-reducing SELLs take precedence over BUYs;
        no two strategies can emit duplicate BUYs on the same symbol or overwrite another strategy's holding.
      - Account-wide open stop-loss risk cap, gross exposure cap, leverage-adjusted sector/sub-industry caps,
        optional correlation concentration cap, and leveraged ETF 15% cap.
    """

    def __init__(
        self,
        slots: list[StrategySlot],
        *,
        max_portfolio_open_risk_pct: float = 4.0,
        max_gross_exposure_pct: float = 0.95,
        max_sector_exposure_pct: float = 0.35,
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
        allocation_scoring_mode: str = "priority",
        prevent_same_underlying_group_buys: bool = True,
    ) -> None:
        self.slots = sorted(slots, key=lambda s: (s.priority, s.strategy.strategy_id))
        self.max_portfolio_open_risk_pct = float(max_portfolio_open_risk_pct)
        self.max_gross_exposure_pct = float(max_gross_exposure_pct)
        self.max_sector_exposure_pct = float(max_sector_exposure_pct)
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
        self.allocation_scoring_mode = str(allocation_scoring_mode or "priority").strip().lower()
        self.prevent_same_underlying_group_buys = bool(prevent_same_underlying_group_buys)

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
        rem_gross_usd = max(0.0, equity * self.max_gross_exposure_pct - snap.gross_exposure_usd)
        rem_lev_usd = max(0.0, equity * self.max_leveraged_exposure_pct - snap.leveraged_exposure_usd)
        rem_bp = portfolio.effective_available_buying_power_usd()

        sec_used = dict(snap.sector_exposure_usd)
        sub_used = dict(snap.sub_industry_exposure_usd)
        if self.exempt_leveraged_from_sector_caps:
            # Subtract leveraged ETF notional from sector/sub-industry buckets so the
            # dedicated 10-15% leveraged sleeve (strictly capped by rem_lev_usd) does not
            # starve core unleveraged tech/sector holdings.
            for s, pos in portfolio.positions.items():
                if float(pos.qty) > 0 and is_leveraged_etf(s):
                    eff_mv = max(0.0, float(pos.market_value_usd)) * get_leverage_factor(s)
                    sc = get_gics_sector(s)
                    if sc and sc in sec_used:
                        sec_used[sc] = max(0.0, sec_used[sc] - eff_mv)
                    sb = get_sub_industry(s)
                    if sb and sb in sub_used:
                        sub_used[sb] = max(0.0, sub_used[sb] - eff_mv)
            for po in portfolio.pending_orders or ():
                if po.side.strip().lower() == "buy" and po.status in ("open", "partial") and po.remaining_notional_usd > 0 and is_leveraged_etf(po.symbol):
                    eff_mv = po.remaining_notional_usd * get_leverage_factor(po.symbol)
                    sc = get_gics_sector(po.symbol)
                    if sc and sc in sec_used:
                        sec_used[sc] = max(0.0, sec_used[sc] - eff_mv)
                    sb = get_sub_industry(po.symbol)
                    if sb and sb in sub_used:
                        sub_used[sb] = max(0.0, sub_used[sb] - eff_mv)
        strat_exp_used = dict(snap.strategy_exposure_usd)
        strat_risk_used = dict(snap.strategy_open_risk_usd)

        # Track active leverage-adjusted exposure per symbol for correlation concentration checks
        sym_eff_exposure: dict[str, float] = {}
        for s, pos in portfolio.positions.items():
            if float(pos.qty) > 0:
                su = s.strip().upper()
                sym_eff_exposure[su] = sym_eff_exposure.get(su, 0.0) + max(0.0, float(pos.market_value_usd)) * get_leverage_factor(su)
        for po in portfolio.pending_orders or ():
            if po.side.strip().lower() == "buy" and po.status in ("open", "partial") and po.remaining_notional_usd > 0:
                su = po.symbol.strip().upper()
                sym_eff_exposure[su] = sym_eff_exposure.get(su, 0.0) + po.remaining_notional_usd * get_leverage_factor(su)

        # Pass 1: collect all intents per slot (temporarily applying slot.capital_allocation_pct)
        raw_sells: list[tuple[StrategySlot, OrderIntent]] = []
        raw_buys: list[tuple[StrategySlot, OrderIntent]] = []
        report = CoordinationReport()

        for slot in self.slots:
            prev_had_alloc = "capital_allocation_pct" in slot.strategy.params
            prev_alloc = slot.strategy.params.get("capital_allocation_pct")
            slot.strategy.params["capital_allocation_pct"] = max(0.0, min(1.0, float(slot.capital_allocation_pct)))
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

        # Pass 2: accept risk-reducing SELLs first (re-validate ownership, open pending sells & dedup)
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

        # P0: Track bull vs bear directional ETFs across BOTH holdings AND open/partial pending buy orders
        has_bull_lev = any(
            float(p.qty) > 0 and is_bull_leveraged_etf(s) for s, p in portfolio.positions.items()
        ) or any(is_bull_leveraged_etf(s) for s in pending_buy_syms)
        has_bear_inv = any(
            float(p.qty) > 0 and is_inverse_etf(s) for s, p in portfolio.positions.items()
        ) or any(is_inverse_etf(s) for s in pending_buy_syms)
        active_regime_name = str((context.market_regime or {}).get("regime") or "").strip().upper() if context else ""

        # P0: Live/Paper final-stage entry safety gate (exits in Pass 2 already passed!)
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

        # Optionally rank competing BUYs by risk-adjusted composite score instead of fixed priority alone
        ordered_buys = list(raw_buys)
        if self.allocation_scoring_mode in ("risk_adjusted", "signal_quality_weighted"):
            def _buy_rank_key(item: tuple[StrategySlot, OrderIntent]) -> tuple[float, int, str, str]:
                sl_o, it_o = item
                suit_v = _resolve_suitability(sl_o, it_o.strategy_id)
                conf_v = max(0.0, min(1.0, float(it_o.confidence)))
                if sl_o.performance_score is not None:
                    perf_v = max(0.0, min(1.0, float(sl_o.performance_score)))
                elif sl_o.expected_sharpe is not None:
                    perf_v = max(0.0, min(1.0, (float(sl_o.expected_sharpe) + 0.5) / 3.0))
                else:
                    perf_v = 0.5
                raw_rrr = it_o.indicators.get("live_rrr") or it_o.indicators.get("rrr")
                rrr_v = max(0.0, min(1.0, float(raw_rrr) / 3.0)) if raw_rrr is not None else 0.5
                score = 0.40 * conf_v + 0.25 * min(1.0, suit_v) + 0.20 * perf_v + 0.15 * rrr_v
                return (-round(score, 6), sl_o.priority, it_o.strategy_id, it_o.symbol.strip().upper())

            ordered_buys.sort(key=_buy_rank_key)

        tech_overlap_used = float(snap.tech_overlap_effective_usd)
        bought_underlying_groups: set[str] = set()

        # Pass 3: evaluate BUYs with conflict, ownership, pending-order, regime sizing & account-wide caps
        bought_symbols: set[str] = set()
        for slot, intent in ordered_buys:
            sid = intent.strategy_id
            sym = intent.symbol.strip().upper()
            if not slot.enabled:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "STRATEGY_DISABLED"})
                continue

            if live_entry_block_reason is not None:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": live_entry_block_reason})
                continue

            # Re-validate open/unfilled pending orders at final signal stage
            if sym in pending_buy_syms or sym in pending_sell_syms:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "PENDING_ORDER_EXISTS"})
                continue

            # Cash parking guard: block autonomous SGOV/BIL/SHV parking when parking is disabled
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

            # Opposing bull leveraged vs bear inverse conflict guard (includes holdings + pending buys)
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

            if sym in bought_symbols:
                report.conflicts_resolved.append(
                    {"symbol": sym, "strategy_id": sid, "side": "buy", "reason": "DUPLICATE_CROSS_STRATEGY_BUY"}
                )
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "DUPLICATE_CROSS_STRATEGY_BUY"})
                continue

            # Guard against duplicate ETF buys tracking the exact same underlying index in one cycle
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

            # Prevent buying a symbol already owned by a different strategy (position or pending buy)
            existing_pos = portfolio.positions.get(sym)
            if (
                existing_pos is not None
                and float(existing_pos.qty) > 0
                and existing_pos.owner_strategy_id
                and str(existing_pos.owner_strategy_id).strip() != sid
            ):
                report.conflicts_resolved.append(
                    {
                        "symbol": sym,
                        "strategy_id": sid,
                        "side": "buy",
                        "reason": f"OWNED_BY_OTHER_STRATEGY:{existing_pos.owner_strategy_id}",
                    }
                )
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "OWNED_BY_OTHER_STRATEGY"})
                continue
            if sym in pending_buy_owner and pending_buy_owner[sym] != sid:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "OWNED_BY_OTHER_STRATEGY"})
                continue

            # Apply market-regime suitability multiplier to order sizing WITHOUT double-counting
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
            notional = float(intent.qty) * px
            if notional <= 0 or notional > rem_bp or notional > rem_gross_usd:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "BP_OR_GROSS_CAP"})
                continue

            # Common portfolio-level single-stock concentration cap across all 13 strategies
            if self.max_single_position_pct is not None and equity > 0:
                existing_mv = max(0.0, float(existing_pos.market_value_usd)) if (existing_pos and float(existing_pos.qty) > 0) else 0.0
                if (existing_mv + notional) > equity * self.max_single_position_pct + 1e-6:
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "SINGLE_POSITION_CAP"})
                    continue

            # Per-strategy capital allocation cap (scaled by regime suitability when not pre-applied)
            slot_cap_usd = equity * max(0.0, min(1.0, float(slot.capital_allocation_pct))) * min(1.0, eff_suit_for_cap)
            if equity > 0 and (strat_exp_used.get(sid, 0.0) + notional) > slot_cap_usd + 1e-6:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "STRATEGY_CAPITAL_CAP"})
                continue

            lev = get_leverage_factor(sym)
            is_lev = is_leveraged_etf(sym)
            eff_notional = notional * lev
            if is_lev and notional > rem_lev_usd + 1e-6:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "LEVERAGED_ETF_CAP"})
                continue

            # Optional look-through tech overlap cap (leveraged ETFs + ordinary tech equities)
            tech_add = eff_notional * get_tech_overlap_weight(sym)
            if (
                self.max_tech_overlap_effective_pct is not None
                and equity > 0
                and tech_add > 0.0
                and (tech_overlap_used + tech_add) > equity * self.max_tech_overlap_effective_pct + 1e-6
            ):
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "TECH_OVERLAP_EXPOSURE_CAP"})
                continue

            sec = get_gics_sector(sym)
            if (
                not (is_lev and self.exempt_leveraged_from_sector_caps)
                and sec
                and equity > 0
                and (sec_used.get(sec, 0.0) + eff_notional) > equity * self.max_sector_exposure_pct + 1e-6
            ):
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "SECTOR_CONCENTRATION_CAP"})
                continue

            sub = get_sub_industry(sym)
            if (
                not (is_lev and self.exempt_leveraged_from_sector_caps)
                and sub
                and equity > 0
                and (sub_used.get(sub, 0.0) + eff_notional) > equity * self.max_sub_industry_exposure_pct + 1e-6
            ):
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "SUB_INDUSTRY_CONCENTRATION_CAP"})
                continue

            # Pairwise return correlation concentration cap
            if self.max_correlated_exposure_pct is not None and equity > 0 and sym in market_data:
                corr_cluster_usd = eff_notional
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
                        corr_cluster_usd += other_eff_usd
                if corr_cluster_usd > equity * self.max_correlated_exposure_pct + 1e-6:
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "CORRELATION_CONCENTRATION_CAP"})
                    continue

            sl = intent.indicators.get("stop_loss")
            if sl is not None and float(sl) > 0 and px > float(sl):
                est_risk = float(intent.qty) * max(0.0, px - float(sl))
            elif sym in ("SGOV", "BIL", "SHV"):
                est_risk = 0.0
            else:
                est_risk = notional * 0.035 * lev
            if est_risk > rem_open_risk_usd + 1e-6:
                report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "PORTFOLIO_OPEN_RISK_CAP"})
                continue

            if slot.risk_budget_pct is not None and equity > 0:
                slot_max_risk_usd = equity * (float(slot.risk_budget_pct) / 100.0)
                if (strat_risk_used.get(sid, 0.0) + est_risk) > slot_max_risk_usd + 1e-6:
                    report.rejected_intents.append({"symbol": sym, "strategy_id": sid, "reason": "STRATEGY_RISK_BUDGET_CAP"})
                    continue

            report.accepted_buys.append(intent)
            bought_symbols.add(sym)
            if not is_lev and u_grp in set(ETF_UNDERLYING_GROUP_MAP.values()):
                bought_underlying_groups.add(u_grp)
            tech_overlap_used += tech_add
            rem_bp = max(0.0, rem_bp - notional)
            rem_gross_usd = max(0.0, rem_gross_usd - notional)
            rem_open_risk_usd = max(0.0, rem_open_risk_usd - est_risk)
            strat_exp_used[sid] = strat_exp_used.get(sid, 0.0) + notional
            strat_risk_used[sid] = strat_risk_used.get(sid, 0.0) + est_risk
            sym_eff_exposure[sym] = sym_eff_exposure.get(sym, 0.0) + eff_notional
            if is_leveraged_etf(sym):
                rem_lev_usd = max(0.0, rem_lev_usd - notional)
            if is_bull_leveraged_etf(sym):
                has_bull_lev = True
            if is_inverse_etf(sym):
                has_bear_inv = True
            if sec and not (is_lev and self.exempt_leveraged_from_sector_caps):
                sec_used[sec] = sec_used.get(sec, 0.0) + eff_notional
            if sub and not (is_lev and self.exempt_leveraged_from_sector_caps):
                sub_used[sub] = sub_used.get(sub, 0.0) + eff_notional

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
