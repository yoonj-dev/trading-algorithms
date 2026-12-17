"""Shared broker-agnostic data contracts for strategies, regime engine, risk rules, and evaluation (v3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class OHLCVBar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    rsi: float | None = None
    mfi: float | None = None
    vwap: float | None = None


@dataclass(slots=True)
class LiveQuote:
    """Normalized intraday quote snapshot (broker-agnostic) with data-quality fields."""

    symbol: str
    price: float
    prev_close: float | None = None
    open_price: float | None = None
    high_price: float | None = None
    low_price: float | None = None
    change_pct: float | None = None
    volume: float | None = None
    as_of: str | None = None  # ISO-8601 UTC timestamp
    bid: float | None = None
    ask: float | None = None
    vwap: float | None = None
    avg_daily_volume: float | None = None
    halted: bool = False
    source: str = ""


@dataclass(slots=True)
class Position:
    symbol: str
    exchange: str
    qty: float
    sellable_qty: float
    avg_price: float
    current_price: float
    market_value_usd: float
    unrealized_pnl_usd: float
    entry_date: str | None = None
    peak_price: float | None = None
    owner_strategy_id: str | None = None
    initial_stop_loss: float | None = None


@dataclass(slots=True)
class AccountRiskState:
    """Account-wide risk telemetry used to separate entry blocks from risk-reducing exits."""

    daily_realized_pnl_pct: float = 0.0
    daily_unrealized_pnl_pct: float = 0.0
    consecutive_order_failures: int = 0
    daily_trade_count: int = 0
    kill_switch_active: bool = False
    stopped_out_today: set[str] = field(default_factory=set)

    @property
    def daily_total_pnl_pct(self) -> float:
        return self.daily_realized_pnl_pct + self.daily_unrealized_pnl_pct


@dataclass(slots=True)
class PortfolioState:
    as_of: str
    cash_usd: float
    buying_power_usd: float
    holdings_value_usd: float
    total_equity_usd: float
    positions: dict[str, Position] = field(default_factory=dict)
    source: str = "simulated"
    pending_buy_symbols: set[str] = field(default_factory=set)
    pending_sell_symbols: set[str] = field(default_factory=set)
    reserved_buying_power_usd: float = 0.0
    account_risk: AccountRiskState = field(default_factory=AccountRiskState)


@dataclass(slots=True)
class FeedStatus:
    name: str
    status: str  # "healthy" | "stale" | "offline" | "missing"
    source: str  # "local" | "https" | "none"
    as_of: str | None = None
    age_hours: float | None = None
    detail: str = ""
    error: str | None = None


@dataclass(slots=True)
class MarketContext:
    fetched_at: str
    statuses: dict[str, FeedStatus] = field(default_factory=dict)
    indices: dict[str, dict[str, Any]] = field(default_factory=dict)
    vix: float | None = None
    top_picks: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    earnings_by_ticker: dict[str, dict[str, Any]] = field(default_factory=dict)
    etf_regime: dict[str, Any] = field(default_factory=dict)
    etf_rankings: list[dict[str, Any]] = field(default_factory=list)
    smart_money: dict[str, dict[str, Any]] = field(default_factory=dict)
    sentiment: dict[str, Any] = field(default_factory=dict)
    exchange_map: dict[str, str] = field(default_factory=dict)
    live_quotes: dict[str, float] = field(default_factory=dict)
    live_quote_details: dict[str, LiveQuote] = field(default_factory=dict)
    market_regime: dict[str, Any] = field(default_factory=dict)
    market_session: dict[str, Any] = field(default_factory=dict)
    regime_history: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class OrderIntent:
    strategy_id: str
    symbol: str
    exchange: str  # "OQ" | "NY" | "AX"
    side: str  # "buy" | "sell"
    qty: float
    order_type: str = "01"
    limit_price: float | None = None
    target_weight: float | None = None
    drift_pct: float | None = None
    rationale_summary: str = ""
    indicators: dict[str, Any] = field(default_factory=dict)
    feeds_used: list[str] = field(default_factory=list)
    confidence: float = 0.0
    is_risk_reducing: bool = False


@dataclass(slots=True)
class RiskDecision:
    allowed: bool
    reasons: list[str]
    idempotency_key: str
    notional_usd: float
    resolved_price: float
    status_code: str  # "approved" | "blocked_kill_switch" | "duplicate_skipped" | "rejected_risk"


@dataclass(slots=True)
class BacktestConfig:
    initial_capital_usd: float = 10000.0
    fee_bps: float = 10.0
    slippage_bps: float = 7.5
    spread_bps: float = 5.0
    partial_fill_rate: float = 1.0  # 1.0 = full fill; < 1.0 simulates partial fill
    start_date: str | None = None
    end_date: str | None = None
    cooldown_trading_days: int = 2
    min_order_usd: float = 25.0
    fill_at: str = "next_open"  # "next_open" | "close"


@dataclass(slots=True)
class BacktestResult:
    strategy_id: str
    start_date: str
    end_date: str
    initial_capital_usd: float
    final_equity_usd: float
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    trade_count: int
    turnover_pct: float
    total_fees_usd: float
    total_slippage_usd: float
    daily_equity_curve: list[dict[str, Any]] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    # Extended v3 evaluation metrics
    win_rate_pct: float = 0.0
    payoff_ratio: float = 0.0
    profit_factor: float = 0.0
    avg_market_exposure_pct: float = 0.0
    max_consecutive_losses: int = 0
    total_spread_cost_usd: float = 0.0
    strategy_attribution: dict[str, float] = field(default_factory=dict)
