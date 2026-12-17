"""v3.1 Portfolio-Level Risk Budget, Concentration & Multi-Strategy Coordinator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.strategies.base import BaseStrategy
from trading_algorithms.universe import (
    get_gics_sector,
    get_leverage_factor,
    get_sub_industry,
    is_leveraged_etf,
)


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


def compute_portfolio_risk_snapshot(
    portfolio: PortfolioState,
    *,
    default_stop_pct: float = 3.5,
) -> PortfolioRiskSnapshot:
    """Compute account-wide open stop-loss risk and leverage-adjusted sector/sub-industry exposures.

    Includes both held positions and open/partial pending buy orders.
    """
    equity = max(0.0, float(portfolio.total_equity_usd))
    gross = 0.0
    effective = 0.0
    open_risk = 0.0
    lev_usd = 0.0
    sector_map: dict[str, float] = {}
    sub_map: dict[str, float] = {}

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

        sec = get_gics_sector(sym)
        if sec:
            sector_map[sec] = sector_map.get(sec, 0.0) + eff_mv
        sub = get_sub_industry(sym)
        if sub:
            sub_map[sub] = sub_map.get(sub, 0.0) + eff_mv

        ref_px = float(pos.current_price or pos.avg_price or 0.0)
        stop_px = pos.initial_stop_loss
        if stop_px is not None and stop_px > 0 and ref_px > stop_px:
            open_risk += float(pos.qty) * (ref_px - float(stop_px))
        elif ref_px > 0:
            open_risk += mv * (default_stop_pct / 100.0) * lev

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

        sec = get_gics_sector(sym)
        if sec:
            sector_map[sec] = sector_map.get(sec, 0.0) + eff_val
        sub = get_sub_industry(sym)
        if sub:
            sub_map[sub] = sub_map.get(sub, 0.0) + eff_val

        if order.stop_loss is not None and order.stop_loss > 0 and order.limit_price > order.stop_loss:
            open_risk += rem_qty * (order.limit_price - order.stop_loss)
        else:
            open_risk += rem_val * (default_stop_pct / 100.0) * lev

    open_risk_pct = (open_risk / equity) * 100.0 if equity > 0 else 0.0
    lev_pct = (lev_usd / equity) * 100.0 if equity > 0 else 0.0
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
    )


@dataclass(slots=True)
class StrategySlot:
    strategy: BaseStrategy
    enabled: bool = True
    priority: int = 10
    capital_allocation_pct: float = 1.0


class PortfolioCoordinator:
    """Coordinates multiple strategies sharing one account's buying power and open risk budget.

    When a strategy has `enabled=False`, new BUY entries are blocked while risk-reducing SELL
    exits on its owned positions are still permitted (never abandoning risk management or
    arbitrarily liquidating holdings).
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
    ) -> None:
        self.slots = sorted(slots, key=lambda s: s.priority)
        self.max_portfolio_open_risk_pct = float(max_portfolio_open_risk_pct)
        self.max_gross_exposure_pct = float(max_gross_exposure_pct)
        self.max_sector_exposure_pct = float(max_sector_exposure_pct)
        self.max_sub_industry_exposure_pct = float(max_sub_industry_exposure_pct)
        self.max_leveraged_exposure_pct = float(max_leveraged_exposure_pct)

    def generate_coordinated_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        snap = compute_portfolio_risk_snapshot(portfolio)
        equity = snap.total_equity_usd
        max_open_risk_usd = equity * (self.max_portfolio_open_risk_pct / 100.0)
        rem_open_risk_usd = max(0.0, max_open_risk_usd - snap.open_stop_risk_usd)
        rem_gross_usd = max(0.0, equity * self.max_gross_exposure_pct - snap.gross_exposure_usd)
        rem_lev_usd = max(0.0, equity * self.max_leveraged_exposure_pct - snap.leveraged_exposure_usd)
        rem_bp = portfolio.effective_available_buying_power_usd()

        sec_used = dict(snap.sector_exposure_usd)
        sub_used = dict(snap.sub_industry_exposure_usd)

        sells: list[OrderIntent] = []
        buys: list[OrderIntent] = []

        for slot in self.slots:
            raw_intents = slot.strategy.generate_signals(as_of, market_data, portfolio, context=context)
            for intent in raw_intents:
                if intent.side.strip().lower() == "sell":
                    # Risk-reducing exits are ALWAYS allowed even when strategy is disabled
                    sells.append(intent)
                    continue

                if not slot.enabled:
                    continue

                sym = intent.symbol.strip().upper()
                px = float(intent.limit_price or 0.0)
                notional = float(intent.qty) * px
                if notional <= 0 or notional > rem_bp or notional > rem_gross_usd:
                    continue

                lev = get_leverage_factor(sym)
                eff_notional = notional * lev
                if is_leveraged_etf(sym) and notional > rem_lev_usd:
                    continue

                sec = get_gics_sector(sym)
                if sec and (sec_used.get(sec, 0.0) + eff_notional) > equity * self.max_sector_exposure_pct:
                    continue

                sub = get_sub_industry(sym)
                if sub and (sub_used.get(sub, 0.0) + eff_notional) > equity * self.max_sub_industry_exposure_pct:
                    continue

                sl = intent.indicators.get("stop_loss")
                est_risk = (
                    float(intent.qty) * max(0.0, px - float(sl))
                    if (sl is not None and float(sl) > 0 and px > float(sl))
                    else notional * 0.035 * lev
                )
                if est_risk > rem_open_risk_usd + 1e-6:
                    continue

                buys.append(intent)
                rem_bp = max(0.0, rem_bp - notional)
                rem_gross_usd = max(0.0, rem_gross_usd - notional)
                rem_open_risk_usd = max(0.0, rem_open_risk_usd - est_risk)
                if is_leveraged_etf(sym):
                    rem_lev_usd = max(0.0, rem_lev_usd - notional)
                if sec:
                    sec_used[sec] = sec_used.get(sec, 0.0) + eff_notional
                if sub:
                    sub_used[sub] = sub_used.get(sub, 0.0) + eff_notional

        return sells + buys
