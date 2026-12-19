"""P1 Risk-budget position sizing with single-name, sector, and account gross exposure caps."""

from __future__ import annotations

import math
from dataclasses import dataclass

from trading_algorithms.models import PortfolioState
from trading_algorithms.universe import (
    get_canonical_issuer,
    get_gics_sector,
    get_industry_group,
    get_leverage_factor,
    get_sub_industry,
)


@dataclass(slots=True)
class SizingResult:
    qty: float
    notional_usd: float
    risk_usd: float
    target_weight: float
    capped_by: str | None = None


def calculate_risk_based_size(
    *,
    symbol: str,
    entry_price: float,
    stop_price: float,
    portfolio: PortfolioState,
    available_buying_power: float,
    regime_size_multiplier: float = 1.0,
    risk_per_trade_pct: float = 0.75,
    max_single_position_pct: float = 0.18,
    max_sector_exposure_pct: float = 0.35,
    max_gross_exposure_pct: float = 0.90,
    min_order_usd: float = 25.0,
    buffer_rate: float = 0.0020,
    pending_sector_notional: dict[str, float] | None = None,
    pending_gross_notional: float = 0.0,
    max_portfolio_open_risk_pct: float | None = None,
    current_open_risk_usd: float = 0.0,
    max_sub_industry_exposure_pct: float | None = None,
    pending_sub_industry_notional: dict[str, float] | None = None,
    max_industry_group_exposure_pct: float | None = None,
    pending_industry_group_notional: dict[str, float] | None = None,
    leverage_factor: float | None = None,
) -> SizingResult:
    """Compute share quantity from account risk budget and stop distance with portfolio caps."""
    total_equity = float(portfolio.total_equity_usd)
    if total_equity <= 0 or entry_price <= 0 or stop_price <= 0 or stop_price >= entry_price:
        return SizingResult(qty=0.0, notional_usd=0.0, risk_usd=0.0, target_weight=0.0, capped_by="invalid_inputs")

    stop_dist = entry_price - stop_price
    eff_mult = max(0.0, float(regime_size_multiplier))
    if eff_mult <= 0:
        return SizingResult(qty=0.0, notional_usd=0.0, risk_usd=0.0, target_weight=0.0, capped_by="regime_halt")

    # 1) Risk-budget notional
    risk_budget_usd = total_equity * (max(0.05, float(risk_per_trade_pct)) / 100.0) * eff_mult
    raw_shares = risk_budget_usd / stop_dist
    risk_based_notional = raw_shares * entry_price

    # 2) Single-position cap (issuer-aware so GOOGL + GOOG share one cap)
    single_cap_limit = total_equity * max(0.01, float(max_single_position_pct)) * eff_mult
    issuer = get_canonical_issuer(symbol)
    cur_issuer_mv = sum(
        max(0.0, float(p.market_value_usd))
        for s, p in portfolio.positions.items()
        if float(p.qty) > 0 and get_canonical_issuer(s) == issuer
    )
    single_cap_usd = max(0.0, single_cap_limit - cur_issuer_mv)

    # 3) Gross exposure cap
    cur_holdings = sum(max(0.0, float(p.market_value_usd)) for p in portfolio.positions.values())
    gross_cap_remaining = max(
        0.0,
        (total_equity * max(0.0, float(max_gross_exposure_pct))) - cur_holdings - pending_gross_notional,
    )

    # 4) GICS sector exposure cap (leverage-adjusted)
    lev = float(leverage_factor) if (leverage_factor is not None and leverage_factor > 0) else get_leverage_factor(symbol)
    sector = get_gics_sector(symbol)
    sector_cap_remaining = total_equity * max(0.05, float(max_sector_exposure_pct))
    if sector is not None:
        cur_sector_val = sum(
            max(0.0, float(p.market_value_usd)) * get_leverage_factor(s)
            for s, p in portfolio.positions.items()
            if get_gics_sector(s) == sector
        )
        cur_sector_val += float((pending_sector_notional or {}).get(sector, 0.0))
        sector_cap_remaining = max(0.0, (sector_cap_remaining - cur_sector_val) / lev)

    # 5) Available buying power cap (caller passes buying power already net of reserved funds)
    eff_bp = max(0.0, float(available_buying_power))

    caps = [
        ("risk_budget", risk_based_notional),
        ("single_position_cap", single_cap_usd),
        ("sector_exposure_cap", sector_cap_remaining),
        ("gross_exposure_cap", gross_cap_remaining),
        ("buying_power", eff_bp / (1.0 + buffer_rate)),
    ]

    # 6a) Optional L2 industry-group exposure cap (e.g., 4530 Semiconductors <= 28%; leverage-adjusted)
    if max_industry_group_exposure_pct is not None:
        ig = get_industry_group(symbol)
        if ig is not None:
            ig_cap_usd = total_equity * max(0.05, float(max_industry_group_exposure_pct))
            cur_ig_val = sum(
                max(0.0, float(p.market_value_usd)) * get_leverage_factor(s)
                for s, p in portfolio.positions.items()
                if get_industry_group(s) == ig
            )
            cur_ig_val += float((pending_industry_group_notional or {}).get(ig, 0.0))
            ig_rem = max(0.0, (ig_cap_usd - cur_ig_val) / lev)
            caps.append(("industry_group_exposure_cap", ig_rem))

    # 6b) Optional L3 sub-industry exposure cap (e.g., 4530_ai_fabless, SMH, IGV; leverage-adjusted)
    if max_sub_industry_exposure_pct is not None:
        sub = get_sub_industry(symbol)
        if sub is not None:
            sub_cap_usd = total_equity * max(0.05, float(max_sub_industry_exposure_pct))
            cur_sub_val = sum(
                max(0.0, float(p.market_value_usd)) * get_leverage_factor(s)
                for s, p in portfolio.positions.items()
                if get_sub_industry(s) == sub
            )
            cur_sub_val += float((pending_sub_industry_notional or {}).get(sub, 0.0))
            sub_rem = max(0.0, (sub_cap_usd - cur_sub_val) / lev)
            caps.append(("sub_industry_exposure_cap", sub_rem))

    # 7) Optional portfolio-wide open stop-loss risk budget cap
    if max_portfolio_open_risk_pct is not None and max_portfolio_open_risk_pct > 0:
        max_open_risk_usd = total_equity * (float(max_portfolio_open_risk_pct) / 100.0)
        rem_open_risk = max(0.0, max_open_risk_usd - max(0.0, float(current_open_risk_usd)))
        open_risk_notional = (rem_open_risk / stop_dist) * entry_price
        caps.append(("portfolio_open_risk_cap", open_risk_notional))
    capped_by, allowed_notional = min(caps, key=lambda kv: kv[1])

    qty = float(math.floor(allowed_notional / entry_price))
    if qty < 1.0:
        return SizingResult(qty=0.0, notional_usd=0.0, risk_usd=0.0, target_weight=0.0, capped_by=capped_by)

    notional = qty * entry_price
    if notional < min_order_usd:
        return SizingResult(qty=0.0, notional_usd=0.0, risk_usd=0.0, target_weight=0.0, capped_by="min_order_usd")

    return SizingResult(
        qty=qty,
        notional_usd=round(notional, 4),
        risk_usd=round(qty * stop_dist, 4),
        target_weight=round(notional / total_equity, 6),
        capped_by=capped_by,
    )
