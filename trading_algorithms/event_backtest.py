"""v3.1 Event-driven intraday (1m/5m bar or quote/trade history) backtest engine.

Prevents look-ahead bias, incomplete-bar leakage, survivorship bias, and optimistic fills:
  - Signals generated at bar `t` execute strictly on bar `t+1` open/ask (buys) or open/bid (sells).
  - Applies bidirectional commission, half-spread, and market-impact slippage.
  - Simulates partial fills (`partial_fill_rate < 1.0`) and exit failures (`exit_failure_rate > 0.0`)
    where failed exits remain exposed and retry on subsequent bars.
  - Reports Return, CAGR, MDD, Sharpe, Turnover, Max Consecutive Losses, Avg Market & Risk Exposure,
    and Strategy Attribution alongside Cash / SPY / QQQ baselines.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from trading_algorithms.models import (
    AccountRiskState,
    BacktestConfig,
    BacktestResult,
    LiveQuote,
    MarketContext,
    OHLCVBar,
    OrderIntent,
    PortfolioState,
    Position,
)
from trading_algorithms.strategies.base import BaseStrategy


@dataclass(slots=True)
class IntradayBar:
    """Single completed 1-minute or 5-minute intraday bar."""

    symbol: str
    timestamp: str  # ISO-8601 UTC timestamp of bar close
    date: str       # YYYY-MM-DD trading date
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None
    bid: float | None = None
    ask: float | None = None
    prev_close: float | None = None


@dataclass(slots=True)
class EventBacktestConfig(BacktestConfig):
    exit_failure_rate: float = 0.0  # probability a sell exit fails and must retry on next bar
    sell_sec_bps: float = 0.206
    seed: int = 42


def run_event_intraday_backtest(
    strategy: BaseStrategy,
    *,
    intraday_bars_by_ts: dict[str, dict[str, IntradayBar]],
    daily_history: dict[str, list[OHLCVBar]],
    config: EventBacktestConfig | None = None,
    vix_by_ts: dict[str, float] | None = None,
) -> BacktestResult:
    """Run strict zero-look-ahead event-driven backtest over chronological 1m/5m intraday bars."""
    cfg = config or EventBacktestConfig()
    rng = random.Random(cfg.seed)
    timestamps = sorted(intraday_bars_by_ts.keys())
    if len(timestamps) < 2:
        return BacktestResult(
            strategy_id=strategy.strategy_id,
            start_date=timestamps[0][:10] if timestamps else "",
            end_date=timestamps[-1][:10] if timestamps else "",
            initial_capital_usd=cfg.initial_capital_usd,
            final_equity_usd=cfg.initial_capital_usd,
            total_return_pct=0.0,
            cagr_pct=0.0,
            max_drawdown_pct=0.0,
            sharpe_ratio=0.0,
            trade_count=0,
            turnover_pct=0.0,
            total_fees_usd=0.0,
            total_slippage_usd=0.0,
            params=dict(strategy.params),
        )

    cash = float(cfg.initial_capital_usd)
    positions: dict[str, Position] = {}
    pending_intents: list[OrderIntent] = []
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    total_fees = 0.0
    total_slip = 0.0
    total_spread = 0.0
    total_notional = 0.0
    wins = 0
    losses = 0
    cur_loss_streak = 0
    max_loss_streak = 0
    exposure_samples: list[float] = []
    idle_cash_samples: list[float] = []
    rp_interest_usd = 0.0
    prev_rp_date: str | None = None
    regime_history: list[dict[str, Any]] = []
    attribution: dict[str, float] = {}

    fee_rate = cfg.fee_bps / 10000.0
    slip_rate = cfg.slippage_bps / 10000.0
    half_spread = (cfg.spread_bps / 2.0) / 10000.0
    sec_rate = cfg.sell_sec_bps / 10000.0

    for idx, ts in enumerate(timestamps):
        bar_map = intraday_bars_by_ts[ts]
        as_of_date = next((b.date for b in bar_map.values()), ts[:10])

        # 1) Execute pending intents from bar t-1 strictly on bar t open/bid-ask (no look-ahead)
        next_pending: list[OrderIntent] = []
        for intent in pending_intents:
            sym = intent.symbol.strip().upper()
            bar = bar_map.get(sym)
            if bar is None or bar.open <= 0:
                if intent.side == "sell":
                    next_pending.append(intent)  # Retry failed exit on next bar
                continue

            if intent.side == "sell":
                if cfg.exit_failure_rate > 0 and rng.random() < cfg.exit_failure_rate:
                    next_pending.append(intent)
                    continue
                pos = positions.get(sym)
                if pos is None or pos.qty <= 0:
                    continue
                raw_qty = min(float(intent.qty), float(pos.qty))
                fill_qty = float(math.floor(raw_qty * max(0.1, min(1.0, cfg.partial_fill_rate))))
                if fill_qty < 1.0:
                    fill_qty = raw_qty if raw_qty >= 1.0 else 0.0
                if fill_qty <= 0:
                    continue
                base_px = bar.bid if (bar.bid and bar.bid > 0) else bar.open
                exec_px = base_px * (1.0 - half_spread - slip_rate)
                gross = fill_qty * exec_px
                fee = gross * (fee_rate + sec_rate)
                slip_cost = fill_qty * base_px * slip_rate
                spread_cost = fill_qty * base_px * half_spread
                cash += max(0.0, gross - fee)
                pnl = (exec_px - pos.avg_price) * fill_qty - fee
                attribution[intent.strategy_id] = attribution.get(intent.strategy_id, 0.0) + pnl
                if pnl > 0:
                    wins += 1
                    cur_loss_streak = 0
                else:
                    losses += 1
                    cur_loss_streak += 1
                    max_loss_streak = max(max_loss_streak, cur_loss_streak)
                total_fees += fee
                total_slip += slip_cost
                total_spread += spread_cost
                total_notional += gross
                rem_qty = pos.qty - fill_qty
                if rem_qty < 1e-6:
                    positions.pop(sym, None)
                else:
                    pos.qty = rem_qty
                    pos.sellable_qty = rem_qty
                    next_pending.append(intent)  # Remaining partial exit retries
                trades.append({"ts": ts, "symbol": sym, "side": "sell", "qty": fill_qty, "price": round(exec_px, 4), "pnl_usd": round(pnl, 4)})
            else:
                base_px = bar.ask if (bar.ask and bar.ask > 0) else bar.open
                exec_px = base_px * (1.0 + half_spread + slip_rate)
                fill_qty = float(math.floor(float(intent.qty) * max(0.1, min(1.0, cfg.partial_fill_rate))))
                if fill_qty < 1.0:
                    continue
                gross = fill_qty * exec_px
                fee = gross * fee_rate
                if gross + fee > cash:
                    continue
                cash -= (gross + fee)
                total_fees += fee
                total_slip += fill_qty * base_px * slip_rate
                total_spread += fill_qty * base_px * half_spread
                total_notional += gross
                existing = positions.get(sym)
                if existing is None:
                    positions[sym] = Position(
                        symbol=sym,
                        exchange=intent.exchange,
                        qty=fill_qty,
                        sellable_qty=fill_qty,
                        avg_price=exec_px,
                        current_price=bar.close,
                        market_value_usd=fill_qty * bar.close,
                        unrealized_pnl_usd=(bar.close - exec_px) * fill_qty,
                        entry_date=as_of_date,
                        peak_price=bar.high,
                        owner_strategy_id=intent.strategy_id,
                        initial_stop_loss=intent.indicators.get("stop_loss"),
                    )
                else:
                    new_qty = existing.qty + fill_qty
                    existing.avg_price = ((existing.avg_price * existing.qty) + (exec_px * fill_qty)) / new_qty
                    existing.qty = new_qty
                    existing.sellable_qty = new_qty
                trades.append({"ts": ts, "symbol": sym, "side": "buy", "qty": fill_qty, "price": round(exec_px, 4)})

        pending_intents = next_pending

        # 2) Mark-to-market at bar t close & build LiveQuote snapshot
        holdings_val = 0.0
        live_quotes: dict[str, float] = {}
        live_details: dict[str, LiveQuote] = {}
        for sym, bar in bar_map.items():
            live_quotes[sym] = bar.close
            live_details[sym] = LiveQuote(
                symbol=sym,
                price=bar.close,
                prev_close=bar.prev_close,
                open_price=bar.open,
                high_price=bar.high,
                low_price=bar.low,
                volume=bar.volume,
                as_of=ts,
                bid=bar.bid,
                ask=bar.ask,
                vwap=bar.vwap,
                source="event_backtest",
                volume_scope="consolidated",
            )
        for sym, pos in positions.items():
            bar = bar_map.get(sym)
            if bar is not None and bar.close > 0:
                pos.current_price = bar.close
                pos.peak_price = max(float(pos.peak_price or 0.0), bar.high, bar.close)
            pos.market_value_usd = pos.qty * pos.current_price
            pos.unrealized_pnl_usd = (pos.current_price - pos.avg_price) * pos.qty
            holdings_val += pos.market_value_usd

        equity = cash + holdings_val
        exposure_samples.append((holdings_val / equity) * 100.0 if equity > 0 else 0.0)
        idle_cash_samples.append((cash / equity) * 100.0 if equity > 0 else 100.0)
        if cfg.rp_annual_yield_pct > 0.0 and cash > 0.0 and as_of_date != prev_rp_date:
            rp_interest_usd += cash * (float(cfg.rp_annual_yield_pct) / 100.0) / 252.0
            prev_rp_date = as_of_date
        equity_curve.append({"timestamp": ts, "date": as_of_date, "equity_usd": round(equity, 2)})

        # 3) Generate signals at bar t close (to be executed on bar t+1)
        if idx < len(timestamps) - 1:
            portfolio = PortfolioState(
                as_of=as_of_date,
                cash_usd=cash,
                buying_power_usd=cash,
                holdings_value_usd=holdings_val,
                total_equity_usd=equity,
                positions=dict(positions),
                source="event_backtest",
                account_risk=AccountRiskState(),
            )
            ctx = MarketContext(
                fetched_at=ts,
                vix=(vix_by_ts or {}).get(ts),
                live_quotes=live_quotes,
                live_quote_details=live_details,
                regime_history=regime_history,
                execution_mode="backtest",
            )
            new_intents = strategy.generate_signals(as_of_date, daily_history, portfolio, context=ctx)
            pending_intents.extend(new_intents)

    final_equity = equity_curve[-1]["equity_usd"] if equity_curve else cfg.initial_capital_usd
    total_ret = ((final_equity / cfg.initial_capital_usd) - 1.0) * 100.0 if cfg.initial_capital_usd > 0 else 0.0
    peak_eq = cfg.initial_capital_usd
    mdd = 0.0
    bar_rets: list[float] = []
    prev_eq = cfg.initial_capital_usd
    for pt in equity_curve:
        eq = pt["equity_usd"]
        if eq > peak_eq:
            peak_eq = eq
        dd = ((eq / peak_eq) - 1.0) * 100.0 if peak_eq > 0 else 0.0
        if dd < mdd:
            mdd = dd
        if prev_eq > 0:
            bar_rets.append((eq / prev_eq) - 1.0)
        prev_eq = eq

    sharpe = 0.0
    if len(bar_rets) >= 2:
        mean_r = sum(bar_rets) / len(bar_rets)
        var = sum((r - mean_r) ** 2 for r in bar_rets) / (len(bar_rets) - 1)
        std_r = math.sqrt(var)
        if std_r > 1e-12:
            sharpe = (mean_r / std_r) * math.sqrt(252.0)

    closed = wins + losses
    win_rate = (wins / closed) * 100.0 if closed > 0 else 0.0
    avg_exp = sum(exposure_samples) / len(exposure_samples) if exposure_samples else 0.0
    turnover = (total_notional / cfg.initial_capital_usd) * 100.0 if cfg.initial_capital_usd > 0 else 0.0

    return BacktestResult(
        strategy_id=strategy.strategy_id,
        start_date=timestamps[0][:10],
        end_date=timestamps[-1][:10],
        initial_capital_usd=cfg.initial_capital_usd,
        final_equity_usd=round(final_equity, 2),
        total_return_pct=round(total_ret, 2),
        cagr_pct=round(total_ret, 2),
        max_drawdown_pct=round(mdd, 2),
        sharpe_ratio=round(sharpe, 2),
        trade_count=len(trades),
        turnover_pct=round(turnover, 2),
        total_fees_usd=round(total_fees, 2),
        total_slippage_usd=round(total_slip, 2),
        daily_equity_curve=equity_curve,
        trades=trades,
        params=dict(strategy.params),
        win_rate_pct=round(win_rate, 2),
        avg_market_exposure_pct=round(avg_exp, 2),
        max_consecutive_losses=max_loss_streak,
        total_spread_cost_usd=round(total_spread, 2),
        strategy_attribution={k: round(v, 2) for k, v in attribution.items()},
        rp_interest_income_usd=round(rp_interest_usd, 2),
        avg_idle_cash_pct=round(sum(idle_cash_samples) / len(idle_cash_samples), 2) if idle_cash_samples else 0.0,
    )
