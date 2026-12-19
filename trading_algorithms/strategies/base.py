"""Broker-agnostic base strategy interface and technical indicator helpers."""

from __future__ import annotations

import copy
import datetime as dt
import math
from abc import ABC, abstractmethod
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.risk_rules import EXCHANGE_ALIAS_TO_PRICE

STATIC_EXCHANGE_MAP: dict[str, str] = {
    "SPY": "AX",
    "SCHD": "AX",
    "SGOV": "NY",
    "GLD": "AX",
    "BIL": "AX",
    "IWM": "AX",
    "DIA": "AX",
    "XLK": "AX",
    "XLF": "AX",
    "XLE": "AX",
    "XLI": "AX",
    "XLV": "AX",
    "XLY": "AX",
    "XLC": "AX",
    "SMH": "OQ",
    "SOXX": "OQ",
    "SHY": "OQ",
    "IEF": "OQ",
    "TLT": "OQ",
    "QQQ": "OQ",
    "AAPL": "OQ",
    "MSFT": "OQ",
    "NVDA": "OQ",
    "AMZN": "OQ",
    "META": "OQ",
    "GOOGL": "OQ",
    "GOOG": "OQ",
    "AVGO": "OQ",
    "COST": "OQ",
    "TSLA": "OQ",
    "AMD": "OQ",
    "NFLX": "OQ",
    "MU": "OQ",
    "PLTR": "OQ",
    "CRWD": "OQ",
    "PANW": "OQ",
    "ORCL": "NY",
    "JPM": "NY",
    "GS": "NY",
    "GE": "NY",
    "CAT": "NY",
    "LLY": "NY",
    "XOM": "NY",
    "ICE": "NY",
    "BR": "NY",
    "CMCSA": "OQ",
    "PDD": "OQ",
    "SH": "AX",
    "PSQ": "OQ",
    "RWM": "AX",
    "SPXS": "AX",
    "SQQQ": "OQ",
    "SOXS": "AX",
    "TZA": "AX",
    "SOXL": "AX",
    "TQQQ": "OQ",
    "UPRO": "AX",
    "SPXL": "AX",
    "TECL": "AX",
    "QLD": "AX",
    "SSO": "AX",
    "TNA": "AX",
}


def round_us_tick(price: float) -> float:
    """Round US price to $0.01 when >= $1.00, or $0.0001 when < $1.00."""
    p = float(price)
    if p <= 0 or not math.isfinite(p):
        return 0.0
    step = Decimal("0.01") if p >= 1.0 else Decimal("0.0001")
    return float(Decimal(str(p)).quantize(step, rounding=ROUND_HALF_UP))


def deep_merge_params(base: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Deep-merge strategy parameter overrides onto defaults without mutating inputs."""
    merged = copy.deepcopy(base)
    if not overrides:
        return merged
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_params(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def resolve_available_slots(
    raw_max_positions: Any,
    occupied_count: int,
    *,
    regime_scale: float = 1.0,
) -> tuple[int | None, int | None]:
    """Resolve `(eff_max_positions, available_slots)` where `<= 0` or `None` means unbounded count.

    When `raw_max_positions` is `None` or `<= 0`, numeric stock-count limits are disabled and
    entries are governed purely by capital allocation, single-position/sector/bucket caps, and
    minimum order/slot notional floors.
    """
    if raw_max_positions is None or isinstance(raw_max_positions, bool):
        return None, None
    try:
        max_pos = int(raw_max_positions)
    except (TypeError, ValueError):
        return None, None
    if max_pos <= 0:
        return None, None
    scale = float(regime_scale) if (math.isfinite(float(regime_scale)) and float(regime_scale) > 0) else 1.0
    eff_max = max(1, int(math.floor(max_pos * scale + (0.45 if max_pos <= 2 else 1e-9))))
    avail = max(0, eff_max - max(0, int(occupied_count)))
    return eff_max, avail


def bars_up_to(bars: list[OHLCVBar] | None, as_of: str) -> list[OHLCVBar]:
    """Filter bars to point-in-time availability <= as_of and ensure ascending chronological order.

    Supports both date-only (`YYYY-MM-DD`) and ISO-8601 timestamped bars / `available_at` fields
    so intraday bars or future-timestamped records never leak ahead of `as_of`.
    """
    if not bars:
        return []
    from trading_algorithms.data_quality import parse_iso_utc

    cutoff_date = as_of[:10]
    as_of_has_time = ("T" in as_of or " " in as_of) and len(as_of.strip()) > 10
    as_of_ts = parse_iso_utc(as_of) if as_of_has_time else None

    filtered: list[OHLCVBar] = []
    for b in bars:
        if not (math.isfinite(b.close) and b.close > 0):
            continue
        if b.date[:10] > cutoff_date:
            continue
        if as_of_ts is not None:
            avail_raw = getattr(b, "available_at", None)
            if avail_raw:
                avail_ts = parse_iso_utc(avail_raw)
                if avail_ts is not None and avail_ts > as_of_ts:
                    continue
            if ("T" in b.date or " " in b.date) and len(b.date.strip()) > 10:
                bar_ts = parse_iso_utc(b.date)
                if bar_ts is not None and bar_ts > as_of_ts:
                    continue
        filtered.append(b)

    if len(filtered) >= 2:
        for i in range(1, len(filtered)):
            if filtered[i].date < filtered[i - 1].date:
                filtered.sort(key=lambda b: b.date)
                break
    return filtered


def completed_daily_bars_up_to(
    bars: list[OHLCVBar] | None,
    as_of: str,
    *,
    exclude_today: bool = False,
) -> list[OHLCVBar]:
    """Return completed daily bars up to `as_of` (strictly `< as_of[:10]` when `exclude_today=True`)."""
    all_valid = bars_up_to(bars, as_of)
    if not exclude_today:
        return all_valid
    cutoff = as_of[:10]
    return [b for b in all_valid if b.date[:10] < cutoff]


def calc_sma(bars: list[OHLCVBar], period: int) -> float | None:
    """Compute simple moving average of close prices over the trailing `period` bars."""
    if period <= 0 or len(bars) < period:
        return None
    closes = [b.close for b in bars[-period:] if math.isfinite(b.close) and b.close > 0]
    if len(closes) < period:
        return None
    val = sum(closes) / float(period)
    return val if math.isfinite(val) else None


def calc_atr(bars: list[OHLCVBar], period: int = 14) -> float | None:
    """Compute Average True Range over `period` bars."""
    if period <= 0 or len(bars) < period + 1:
        return None
    trs: list[float] = []
    start_idx = max(1, len(bars) - period)
    for i in range(start_idx, len(bars)):
        cur = bars[i]
        prev = bars[i - 1]
        if not (
            math.isfinite(cur.close)
            and cur.close > 0
            and math.isfinite(prev.close)
            and prev.close > 0
        ):
            return None
        high = cur.high if (math.isfinite(cur.high) and cur.high > 0) else cur.close
        low = cur.low if (math.isfinite(cur.low) and cur.low > 0) else cur.close
        prev_close = prev.close
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        if not math.isfinite(tr):
            return None
        trs.append(max(0.0, tr))
    if not trs:
        return None
    val = sum(trs) / float(len(trs))
    return val if math.isfinite(val) else None


def calc_highest_high(bars: list[OHLCVBar], lookback: int) -> float | None:
    """Return highest high (falling back to close) over the trailing `lookback` bars."""
    if lookback <= 0 or len(bars) < lookback:
        return None
    window = bars[-lookback:]
    vals = [
        b.high if (math.isfinite(b.high) and b.high > 0) else b.close
        for b in window
        if math.isfinite(b.close) and b.close > 0
    ]
    if len(vals) < lookback:
        return None
    res = max(vals)
    return res if math.isfinite(res) else None


def calc_return_pct(bars: list[OHLCVBar], lookback: int) -> float | None:
    """Compute trailing percentage return across `lookback` bar steps."""
    if lookback <= 0 or len(bars) <= lookback:
        return None
    base_close = bars[-1 - lookback].close
    cur_close = bars[-1].close
    if not (
        math.isfinite(base_close)
        and base_close > 0
        and math.isfinite(cur_close)
        and cur_close > 0
    ):
        return None
    ret = ((cur_close / base_close) - 1.0) * 100.0
    return ret if math.isfinite(ret) else None


def calc_rsi(bars: list[OHLCVBar], period: int = 14) -> float | None:
    """Compute Wilder-smoothed RSI over trailing `period` changes (supports RSI(2), RSI(5), RSI(14))."""
    if period <= 0 or len(bars) < period + 1:
        return None
    gains: list[float] = []
    losses: list[float] = []
    window = bars[-(period + 1):]
    for i in range(1, len(window)):
        diff = window[i].close - window[i - 1].close
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    avg_gain = sum(gains) / float(period)
    avg_loss = sum(losses) / float(period)
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def calc_bollinger_bands(
    bars: list[OHLCVBar],
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[float, float, float, float] | None:
    """Return `(middle, upper, lower, bandwidth_pct)` for Bollinger Bands."""
    if period < 2 or len(bars) < period:
        return None
    closes = [b.close for b in bars[-period:]]
    mean = sum(closes) / float(period)
    if mean <= 0:
        return None
    var = sum((c - mean) ** 2 for c in closes) / float(period)
    std = math.sqrt(max(0.0, var))
    upper = mean + num_std * std
    lower = mean - num_std * std
    bw_pct = ((upper - lower) / mean) * 100.0
    return mean, upper, lower, bw_pct


def record_diagnostic(
    context: MarketContext | None,
    strategy_id: str,
    payload: dict[str, Any],
) -> None:
    """Attach structured per-strategy decision rationale, candidate scores, and exclusions to context."""
    if context is not None and isinstance(context.strategy_diagnostics, dict):
        context.strategy_diagnostics[strategy_id] = payload


def count_trading_days_since(bars: list[OHLCVBar], entry_date: str | None, as_of: str) -> int:
    """Count trading bars strictly after entry_date up to as_of (with weekday fallback)."""
    if not entry_date:
        return 0
    ed = entry_date[:10]
    ad = as_of[:10]
    if ad <= ed:
        return 0
    if bars and bars[0].date[:10] <= ed:
        return sum(1 for b in bars if ed < b.date[:10] <= ad)
    try:
        d1 = dt.date.fromisoformat(ed)
        d2 = dt.date.fromisoformat(ad)
    except ValueError:
        return 0
    days = 0
    cur = d1 + dt.timedelta(days=1)
    while cur <= d2:
        if cur.weekday() < 5:
            days += 1
        cur += dt.timedelta(days=1)
    return days


class BaseStrategy(ABC):
    """Abstract base class for US equity trading strategies."""

    strategy_id: str = "base"
    display_name: str = "Base Strategy"
    description: str = ""
    default_params: dict[str, Any] = {}

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params: dict[str, Any] = self.merge_params(params)

    @classmethod
    def merge_params(cls, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        return deep_merge_params(cls.default_params, overrides)

    @staticmethod
    def resolve_exchange(
        symbol: str,
        context: MarketContext | None = None,
        default: str = "OQ",
    ) -> str:
        sym = symbol.strip().upper()
        if context and context.exchange_map:
            raw = context.exchange_map.get(sym)
            if raw:
                norm = EXCHANGE_ALIAS_TO_PRICE.get(raw.strip().upper(), raw.strip().upper())
                if norm in ("OQ", "NY", "AX"):
                    return norm

        if sym in STATIC_EXCHANGE_MAP:
            return STATIC_EXCHANGE_MAP[sym]

        try:
            from engine.market_data import resolve_exchange as _md_resolve_exchange

            resolved = _md_resolve_exchange(sym, default=default)
            norm = EXCHANGE_ALIAS_TO_PRICE.get(str(resolved).strip().upper(), str(resolved).strip().upper())
            if norm in ("OQ", "NY", "AX"):
                return norm
        except Exception:
            pass

        return default

    def build_intent(
        self,
        *,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        context: MarketContext | None = None,
        order_type: str = "01",
        target_weight: float | None = None,
        drift_pct: float | None = None,
        rationale_summary: str = "",
        indicators: dict[str, Any] | None = None,
        feeds_used: list[str] | None = None,
        confidence: float = 0.0,
    ) -> OrderIntent:
        sym = symbol.strip().upper()
        side_norm = side.strip().lower()
        rounded_price = round_us_tick(price) if price > 0 else None
        clean_feeds = list(dict.fromkeys(str(f) for f in (feeds_used or []) if f))
        clean_indicators = dict(indicators or {})
        summary = rationale_summary.strip() or f"{self.strategy_id} {side_norm} {sym}"

        return OrderIntent(
            strategy_id=self.strategy_id,
            symbol=sym,
            exchange=self.resolve_exchange(sym, context=context),
            side=side_norm,
            qty=float(qty),
            order_type=order_type,
            limit_price=rounded_price,
            target_weight=round(float(target_weight), 6) if target_weight is not None else None,
            drift_pct=round(float(drift_pct), 4) if drift_pct is not None else None,
            rationale_summary=summary,
            indicators=clean_indicators,
            feeds_used=clean_feeds,
            confidence=round(max(0.0, min(1.0, float(confidence))), 4),
        )

    def is_owned_by_strategy(
        self,
        owner_strategy_id: str | None,
        context: MarketContext | None = None,
    ) -> bool:
        """Unified position ownership guard across all 5 strategies.

        In `live` / `paper` execution modes, positions with missing/unknown `owner_strategy_id`
        are NEVER treated as owned (preventing accidental liquidation of manual or foreign holdings).
        """
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        enforce = bool(self.params.get("enforce_position_ownership", True)) or exec_mode in ("live", "paper")
        if not enforce:
            return True
        owner = str(owner_strategy_id or "").strip()
        if not owner:
            return exec_mode not in ("live", "paper")
        return owner == self.strategy_id

    def strategy_allocated_equity(self, portfolio: PortfolioState) -> float:
        """Return strategy-scoped equity budget (`total_equity_usd * capital_allocation_pct`)."""
        total_eq = max(0.0, float(portfolio.total_equity_usd))
        alloc_pct = float(self.params.get("capital_allocation_pct", 1.0))
        alloc_pct = max(0.0, min(1.0, alloc_pct))
        return total_eq * alloc_pct

    @staticmethod
    def effective_buying_power(portfolio: PortfolioState) -> float:
        """Return available buying power excluding reserved cash and open/partial pending buys.

        Never pre-credits unsettled sell proceeds.
        """
        return portfolio.effective_available_buying_power_usd()

    def account_risk_allows_entry(
        self,
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> bool:
        """Unified account-level risk gate for new BUY entries (exits remain permitted).

        In `live` / `paper` execution modes, missing `account_risk` state fails closed (blocks entries).
        """
        exec_mode = str(getattr(context, "execution_mode", "") or "").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper") or str(
            getattr(portfolio, "source", "") or ""
        ).strip().lower() in ("live", "paper", "meritz", "broker")
        acct = portfolio.account_risk
        if acct is None:
            return not is_live_or_paper
        if acct.kill_switch_active:
            return False
        max_dl = abs(float(self.params.get("max_daily_loss_pct", 2.5)))
        max_fail = int(self.params.get("max_consecutive_failures", 3))
        max_trades = int(self.params.get("max_daily_trades", 40))
        daily_pnl = acct.compute_daily_pnl_pct(current_equity_usd=float(portfolio.total_equity_usd))
        if daily_pnl <= -max_dl:
            return False
        if acct.consecutive_order_failures >= max_fail:
            return False
        if acct.daily_trade_count >= max_trades:
            return False
        return True

    def session_allows_entry(self, context: MarketContext | None) -> bool:
        """Unified trading session check for new BUY entries in live/paper modes (exits remain allowed).

        In `live` / `paper` modes, missing or empty `market_session` fails closed (blocks new entries).
        """
        if context is None:
            return True
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        if exec_mode not in ("live", "paper"):
            return True
        ms = context.market_session
        if not isinstance(ms, dict) or not ms:
            return False
        session = str(ms.get("session") or "").strip().lower()
        if not session or session == "closed":
            return False
        if ms.get("is_open_extended") is False and ms.get("is_open_regular") is False:
            return False
        allow_ext_entries = bool(self.params.get("allow_extended_entries", True))
        if not allow_ext_entries and session in ("pre_market", "after_hours", "after_market", "day_market"):
            return False
        return True

    @staticmethod
    def market_data_allows_entry(context: MarketContext | None) -> bool:
        """Fail-closed market data availability/freshness check for new BUY entries in live/paper modes."""
        if context is None:
            return True
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        if exec_mode not in ("live", "paper"):
            return True
        if not (context.live_quotes or context.live_quote_details):
            return False
        if context.statuses:
            from trading_algorithms.data_quality import is_feed_fresh

            for key in ("market_data", "live_quotes"):
                if key in context.statuses:
                    ok, _reason = is_feed_fresh(context, key, max_age_hours=1.0)
                    if not ok:
                        return False
        return True

    @staticmethod
    def has_pending_order_for(
        portfolio: PortfolioState,
        symbol: str,
        side: str | None = None,
    ) -> bool:
        """Check whether an open/partial pending order already exists for `symbol` (and optional `side`)."""
        sym = symbol.strip().upper()
        side_l = side.strip().lower() if side else None
        if side_l in (None, "buy") and sym in {s.strip().upper() for s in (portfolio.pending_buy_symbols or set())}:
            return True
        if side_l in (None, "sell") and sym in {s.strip().upper() for s in (portfolio.pending_sell_symbols or set())}:
            return True
        for po in portfolio.pending_orders or ():
            if po.status not in ("open", "partial"):
                continue
            if po.symbol.strip().upper() != sym:
                continue
            if side_l is None or po.side.strip().lower() == side_l:
                return True
        return False

    @abstractmethod
    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        """Generate ordered OrderIntents (sells before buys) as of trading date `as_of`."""
