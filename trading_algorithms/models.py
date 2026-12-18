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
    available_at: str | None = None  # optional ISO-8601 UTC point-in-time availability timestamp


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
    bid_qty: float | None = None
    ask_qty: float | None = None
    vwap: float | None = None
    avg_daily_volume: float | None = None
    halted: bool = False
    source: str = ""
    volume_scope: str = "consolidated"  # "consolidated" | "partial_exchange" | "unknown"


@dataclass(slots=True)
class PendingOrder:
    """Open or partially filled order tracked for risk, exposure, and buying-power accounting."""

    order_id: str
    symbol: str
    side: str  # "buy" | "sell"
    qty: float
    filled_qty: float = 0.0
    limit_price: float = 0.0
    stop_loss: float | None = None
    owner_strategy_id: str | None = None
    status: str = "open"  # "open" | "partial" | "cancelled" | "filled"

    @property
    def remaining_qty(self) -> float:
        if self.status in ("cancelled", "filled"):
            return 0.0
        return max(0.0, float(self.qty) - float(self.filled_qty))

    @property
    def remaining_notional_usd(self) -> float:
        return self.remaining_qty * max(0.0, float(self.limit_price))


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
    prev_day_equity_usd: float | None = None
    net_cash_flow_usd: float = 0.0
    daily_realized_pnl_usd: float = 0.0
    daily_unrealized_pnl_usd: float = 0.0

    @property
    def daily_total_pnl_pct(self) -> float:
        return self.daily_realized_pnl_pct + self.daily_unrealized_pnl_pct

    def compute_daily_pnl_pct(self, current_equity_usd: float | None = None) -> float:
        """Compute cash-flow-adjusted daily return % from previous day's closing equity."""
        if self.prev_day_equity_usd is not None and self.prev_day_equity_usd > 0:
            if current_equity_usd is not None:
                net_pnl = float(current_equity_usd) - float(self.prev_day_equity_usd) - float(self.net_cash_flow_usd)
                return round((net_pnl / float(self.prev_day_equity_usd)) * 100.0, 4)
            if self.daily_realized_pnl_usd != 0.0 or self.daily_unrealized_pnl_usd != 0.0:
                net_pnl = float(self.daily_realized_pnl_usd) + float(self.daily_unrealized_pnl_usd)
                return round((net_pnl / float(self.prev_day_equity_usd)) * 100.0, 4)
        return self.daily_total_pnl_pct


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
    pending_orders: list[PendingOrder] = field(default_factory=list)
    account_risk: AccountRiskState | None = field(default_factory=AccountRiskState)
    # Broker-domain cash vs. foreign-currency RP separation (RP is broker-managed, never algorithm-traded)
    broker_orderable_cash_usd: float | None = None
    broker_rp_balance_usd: float = 0.0

    def effective_available_buying_power_usd(self) -> float:
        """Actual orderable USD cash net of reserved funds and open/partial pending buy orders.

        When `broker_orderable_cash_usd` is provided by the broker domain, order sizing strictly
        uses it (excluding foreign-currency RP balances managed outside algorithm scope).
        """
        pending_buy_notional = sum(
            o.remaining_notional_usd
            for o in self.pending_orders
            if o.side.strip().lower() == "buy" and o.status in ("open", "partial")
        )
        reserved = max(float(self.reserved_buying_power_usd), pending_buy_notional)
        base_cash = (
            float(self.broker_orderable_cash_usd)
            if self.broker_orderable_cash_usd is not None
            else float(self.buying_power_usd)
        )
        return max(0.0, base_cash - reserved)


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
    execution_mode: str = "backtest"  # "live" | "paper" | "backtest"
    risk_alerts: list[dict[str, Any]] = field(default_factory=list)
    # Extended event/data contracts for aggressive strategies (optional, point-in-time)
    earnings_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    opening_ranges: dict[str, dict[str, Any]] = field(default_factory=dict)
    news_events: list[dict[str, Any]] = field(default_factory=list)
    fundamentals_by_ticker: dict[str, dict[str, Any]] = field(default_factory=dict)
    strategy_diagnostics: dict[str, dict[str, Any]] = field(default_factory=dict)
    top_picks_meta: dict[str, Any] = field(default_factory=dict)
    why_stock_by_ticker: dict[str, dict[str, Any]] = field(default_factory=dict)
    portfolio_stance: int | None = None  # Optional 0..100 stance for regime sizing floor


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
    sell_sec_bps: float = 0.0
    flatten_leveraged_eod: bool = True
    # Informational broker-domain RP yield (% annualized); idle cash stays 0%-yield in strategy return
    rp_annual_yield_pct: float = 0.0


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
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    avg_market_exposure_pct: float = 0.0
    max_consecutive_losses: int = 0
    total_spread_cost_usd: float = 0.0
    strategy_attribution: dict[str, float] = field(default_factory=dict)
    # Separated broker-domain RP interest income & idle cash telemetry (excluded from strategy alpha)
    rp_interest_income_usd: float = 0.0
    avg_idle_cash_pct: float = 0.0
