"""P1 Risk-budget position sizing with single-name, sector, and account gross exposure caps."""

from __future__ import annotations

import math
from dataclasses import dataclass

from trading_algorithms.models import PortfolioState
from trading_algorithms.universe import get_gics_sector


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

    # 2) Single-position cap
    single_cap_usd = total_equity * max(0.01, float(max_single_position_pct)) * eff_mult

    # 3) Gross exposure cap
    cur_holdings = sum(max(0.0, float(p.market_value_usd)) for p in portfolio.positions.values())
    gross_cap_remaining = max(
        0.0,
        (total_equity * max(0.0, float(max_gross_exposure_pct))) - cur_holdings - pending_gross_notional,
    )

    # 4) GICS sector exposure cap
    sector = get_gics_sector(symbol)
    sector_cap_remaining = total_equity * max(0.05, float(max_sector_exposure_pct))
    if sector is not None:
        cur_sector_val = sum(
            max(0.0, float(p.market_value_usd))
            for s, p in portfolio.positions.items()
            if get_gics_sector(s) == sector
        )
        cur_sector_val += float((pending_sector_notional or {}).get(sector, 0.0))
        sector_cap_remaining = max(0.0, sector_cap_remaining - cur_sector_val)

    # 5) Available buying power cap (minus any already-reserved pending buy funds)
    eff_bp = max(0.0, float(available_buying_power) - float(portfolio.reserved_buying_power_usd))

    caps = [
        ("risk_budget", risk_based_notional),
        ("single_position_cap", single_cap_usd),
        ("sector_exposure_cap", sector_cap_remaining),
        ("gross_exposure_cap", gross_cap_remaining),
        ("buying_power", eff_bp / (1.0 + buffer_rate)),
    ]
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
