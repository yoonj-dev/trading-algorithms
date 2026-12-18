"""Multi-regime evaluation, walk-forward validation, and ablation harness for v2 vs v3.

Evaluates strategies under realistic execution friction:
  - Commission (bps) + bid-ask spread (half-spread per side) + market-impact slippage (bps)
  - Partial fill simulation (`partial_fill_rate`)
  - Strict zero-look-ahead (`bars_up_to(bars, as_of)` and no future prices)
  - Survivorship-bias guard (universe includes failing/crash-prone tickers alongside leaders)
  - Four distinct market regimes:
      1. `uptrend`: sustained broad bull rally with sector rotation
      2. `downtrend`: bear selloff with VIX spike (tests defensive/crisis protection)
      3. `sideways_chop`: range-bound whipsaw & fake morning breakouts (tests anti-chasing & hysteresis)
      4. `sharp_reversal`: gap-up open followed by intraday flush (tests anti-chasing, VWAP & stop discipline)
  - Walk-forward split: In-Sample (first 60% of days) vs Out-of-Sample (last 40% of days)
  - Baselines: v2 Baseline, v3 Full, SPY Buy & Hold, QQQ Buy & Hold, Simple Momentum
  - Ablation study: isolates each v3 upgrade's incremental impact on Return, MDD, Sharpe, and Payoff Ratio.
"""

from __future__ import annotations

import datetime as dt
import math
import random
from bisect import bisect_left
from dataclasses import dataclass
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
from trading_algorithms.strategies.base import BaseStrategy, bars_up_to, calc_return_pct
from trading_algorithms.strategies.intraday_market_reactive import (
    IntradayMarketReactiveStrategy,
    IntradayMarketReactiveV2Baseline,
)
from trading_algorithms.universe import is_leveraged_etf

# Realistic Meritz Super365 US equity cost presets (per-side commission + spread + slippage + sell-side SEC/TAF)
MERITZ_COST_PRESETS: dict[str, dict[str, float]] = {
    "meritz_2027_prime_gt10b": {"fee_bps": 2.0, "spread_bps": 4.0, "slippage_bps": 3.0, "sell_sec_bps": 0.206},
    "meritz_2027_prime_1_10b": {"fee_bps": 4.0, "spread_bps": 4.0, "slippage_bps": 3.0, "sell_sec_bps": 0.206},
    "meritz_basic_007": {"fee_bps": 7.0, "spread_bps": 4.0, "slippage_bps": 3.0, "sell_sec_bps": 0.206},
    "conservative_stress": {"fee_bps": 10.0, "spread_bps": 6.0, "slippage_bps": 5.0, "sell_sec_bps": 0.206},
}


@dataclass
class RegimeDataset:
    name: str
    dates: list[str]
    market_data: dict[str, list[OHLCVBar]]
    intraday_quotes: dict[str, dict[str, LiveQuote]]
    vix_by_date: dict[str, float]


class SimpleMomentumBaseline(BaseStrategy):
    """Naive top-3 20-day momentum baseline (no regime filter, no anti-chasing, fixed equal weight)."""

    strategy_id = "simple_momentum_baseline"
    display_name = "Simple Momentum Baseline"
    default_params: dict[str, Any] = {"top_n": 3, "lookback_days": 20}

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        top_n = int(self.params.get("top_n", 3))
        lb = int(self.params.get("lookback_days", 20))
        exclude = {"SPY", "QQQ", "IWM", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLRE", "XLB", "XLC", "SMH"}
        ranked: list[tuple[float, str, float]] = []
        for sym, bars in market_data.items():
            if sym in exclude:
                continue
            hist = bars_up_to(bars, as_of)
            ret = calc_return_pct(hist, lb)
            q = context.live_quote_details.get(sym) if context else None
            px = q.price if q is not None else (hist[-1].close if hist else 0.0)
            if ret is not None and px > 0:
                ranked.append((ret, sym, px))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        target_syms = {sym for _ret, sym, _px in ranked[:top_n]}
        intents: list[OrderIntent] = []
        for sym, pos in sorted(portfolio.positions.items()):
            if sym not in target_syms and pos.sellable_qty >= 1:
                q = context.live_quote_details.get(sym) if context else None
                px = q.price if q is not None else pos.current_price
                intents.append(
                    self.build_intent(
                        symbol=sym,
                        side="sell",
                        qty=math.floor(pos.sellable_qty),
                        price=px,
                        context=context,
                        target_weight=0.0,
                        rationale_summary=f"Simple momentum rotate out {sym}",
                    )
                )
        eq = float(portfolio.total_equity_usd)
        bp = float(portfolio.buying_power_usd)
        weight = 1.0 / max(1, top_n)
        for _ret, sym, px in ranked[:top_n]:
            if sym in portfolio.positions:
                continue
            alloc = min(eq * weight, bp)
            qty = math.floor(alloc / (px * 1.002))
            if qty >= 1:
                intents.append(
                    self.build_intent(
                        symbol=sym,
                        side="buy",
                        qty=float(qty),
                        price=px,
                        context=context,
                        target_weight=weight,
                        rationale_summary=f"Simple momentum buy {sym}",
                    )
                )
                bp = max(0.0, bp - qty * px * 1.002)
        return intents


def generate_multi_regime_dataset(
    regime_name: str,
    *,
    n_days: int = 80,
    warmup_days: int = 60,
    seed: int = 42,
) -> RegimeDataset:
    """Generate deterministic, realistic multi-asset OHLCV + intraday quote dataset for a regime."""
    rng = random.Random(seed)
    total_days = warmup_days + n_days
    start_date = dt.date(2025, 1, 2)
    dates: list[str] = []
    cur = start_date
    while len(dates) < total_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += dt.timedelta(days=1)

    regime_cfg = {
        "uptrend": {"drift": 0.0014, "vol": 0.0085, "rev_prob": 0.12, "vix": 15.5},
        "downtrend": {"drift": -0.0022, "vol": 0.0155, "rev_prob": 0.35, "vix": 29.5},
        "sideways_chop": {"drift": 0.0001, "vol": 0.0125, "rev_prob": 0.55, "vix": 20.5},
        "sharp_reversal": {"drift": -0.0004, "vol": 0.0180, "rev_prob": 0.65, "vix": 25.0},
    }[regime_name]

    symbols_meta: dict[str, tuple[float, float, float]] = {
        "SPY": (550.0, 1.00, 0.0),
        "QQQ": (480.0, 1.25, 0.0002),
        "IWM": (210.0, 1.10, -0.0001),
        # GICS 11 + SMH
        "XLK": (220.0, 1.25, 0.0003),
        "XLF": (45.0, 1.00, 0.0001),
        "XLE": (90.0, 0.75, 0.0001),
        "XLV": (145.0, 0.65, 0.0001),
        "XLI": (130.0, 1.05, 0.0002),
        "XLY": (195.0, 1.20, 0.0000),
        "XLP": (80.0, 0.45, 0.0002),
        "XLU": (75.0, 0.40, 0.0002),
        "XLRE": (42.0, 0.70, 0.0),
        "XLB": (92.0, 0.90, 0.0),
        "XLC": (88.0, 1.15, 0.0002),
        "SMH": (240.0, 1.45, 0.0004),
        # Liquid stocks across sectors
        "NVDA": (130.0, 1.55, 0.0006),
        "MSFT": (420.0, 1.10, 0.0003),
        "AAPL": (225.0, 1.05, 0.0002),
        "AVGO": (175.0, 1.40, 0.0005),
        "META": (560.0, 1.25, 0.0004),
        "AMZN": (200.0, 1.20, 0.0003),
        "JPM": (220.0, 0.95, 0.0003),
        "LLY": (850.0, 0.60, 0.0004),
        "XOM": (115.0, 0.70, 0.0002),
        "CAT": (360.0, 1.10, 0.0003),
        "COST": (880.0, 0.55, 0.0003),
        "NEE": (78.0, 0.45, 0.0002),
        # Survivorship-bias traps (gap-up fade / distressed names)
        "AMD": (155.0, 1.45, -0.0012),
        "TSLA": (260.0, 1.75, -0.0008),
    }

    market_data: dict[str, list[OHLCVBar]] = {s: [] for s in symbols_meta}
    intraday_quotes: dict[str, dict[str, LiveQuote]] = {d: {} for d in dates}
    vix_by_date: dict[str, float] = {}

    prices = {s: meta[0] for s, meta in symbols_meta.items()}

    for i, d_str in enumerate(dates):
        in_test = i >= warmup_days
        drift = regime_cfg["drift"] if in_test else 0.0008
        vol = regime_cfg["vol"] if in_test else 0.0075
        rev_prob = regime_cfg["rev_prob"] if in_test else 0.15

        spy_ret = rng.gauss(drift, vol)
        is_reversal_day = in_test and (rng.random() < rev_prob)
        vix_val = (
            max(11.0, regime_cfg["vix"] - spy_ret * 220.0 + rng.gauss(0.0, 1.5))
            if in_test
            else 15.0
        )
        vix_by_date[d_str] = round(vix_val, 2)

        for sym, (_base, beta, idio_drift) in symbols_meta.items():
            prev_c = prices[sym]
            eff_idio = idio_drift if in_test else 0.0002
            noise = rng.gauss(eff_idio, vol * (0.45 if sym in ("SPY", "QQQ", "IWM") else 0.85))
            total_ret = spy_ret * beta + noise

            if is_reversal_day and sym not in ("SPY", "QQQ", "IWM", "XLP", "XLU"):
                gap_ret = abs(rng.gauss(0.025, 0.015))
                midday_px = prev_c * (1.0 + gap_ret + rng.uniform(0.008, 0.032))
                close_px = prev_c * (1.0 - abs(rng.gauss(0.018, 0.012)))
                open_px = prev_c * (1.0 + gap_ret * 0.5)
                vwap_px = (open_px + midday_px * 0.6 + prev_c * 0.4) / 2.0
            else:
                open_px = prev_c * (1.0 + total_ret * 0.35 + rng.gauss(0.0, 0.002))
                midday_px = prev_c * (1.0 + total_ret * 0.70 + rng.gauss(0.0, 0.003))
                close_px = prev_c * (1.0 + total_ret)
                vwap_px = (open_px + midday_px) / 2.0

            open_px = max(1.0, round(open_px, 2))
            midday_px = max(1.0, round(midday_px, 2))
            close_px = max(1.0, round(close_px, 2))
            high_px = max(open_px, midday_px, close_px) * (1.0 + abs(rng.gauss(0.0, 0.003)))
            low_px = min(open_px, midday_px, close_px) * (1.0 - abs(rng.gauss(0.0, 0.003)))
            vol_sh = 1_500_000.0 * (1.2 if not is_reversal_day else 0.85) * rng.uniform(0.7, 1.6)

            market_data[sym].append(
                OHLCVBar(
                    date=d_str,
                    open=open_px,
                    high=round(high_px, 2),
                    low=round(max(0.5, low_px), 2),
                    close=close_px,
                    volume=round(vol_sh, 0),
                )
            )
            half_spread = midday_px * 0.0005
            intraday_quotes[d_str][sym] = LiveQuote(
                symbol=sym,
                price=midday_px,
                prev_close=prev_c,
                open_price=open_px,
                high_price=round(max(open_px, midday_px), 2),
                low_price=round(min(open_px, midday_px), 2),
                change_pct=round(((midday_px / prev_c) - 1.0) * 100.0, 4),
                volume=round(vol_sh * 0.55, 0),
                avg_daily_volume=1_500_000.0,
                as_of=f"{d_str}T15:30:00+00:00",
                bid=round(midday_px - half_spread, 4),
                ask=round(midday_px + half_spread, 4),
                vwap=round(vwap_px, 4),
                source="sim_intraday",
            )
            prices[sym] = close_px

    return RegimeDataset(
        name=regime_name,
        dates=dates,
        market_data=market_data,
        intraday_quotes=intraday_quotes,
        vix_by_date=vix_by_date,
    )


def run_strategy_backtest(
    strategy: BaseStrategy,
    dataset: RegimeDataset,
    *,
    start_idx: int = 60,
    end_idx: int | None = None,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run zero-look-ahead intraday backtest with fees, spread, slippage & partial fills."""
    cfg = config or BacktestConfig(
        start_date=dataset.dates[start_idx],
        end_date=dataset.dates[(end_idx or len(dataset.dates)) - 1],
        initial_capital_usd=10000.0,
        fee_bps=10.0,
        slippage_bps=5.0,
        spread_bps=6.0,
        partial_fill_rate=0.95,
    )
    end_i = end_idx if end_idx is not None else len(dataset.dates)
    eval_dates = dataset.dates[start_idx:end_i]

    cash = float(cfg.initial_capital_usd)
    positions: dict[str, Position] = {}
    equity_curve: list[dict[str, Any]] = []
    daily_returns: list[float] = []
    exposures: list[float] = []
    idle_cash_pcts: list[float] = []
    rp_interest_usd = 0.0
    trade_pnls: list[float] = []
    total_commission = 0.0
    total_slippage = 0.0
    total_spread = 0.0
    total_traded_notional = 0.0
    trade_count = 0

    regime_history: list[dict[str, Any]] = []
    last_regime_dict: dict[str, Any] = {}
    prev_equity = cash

    # Pre-index sorted bars and dates for O(log N) slicing per evaluation day
    sorted_md: dict[str, list[OHLCVBar]] = {}
    dates_md: dict[str, list[str]] = {}
    bar_map_md: dict[str, dict[str, OHLCVBar]] = {}
    for sym, bars in dataset.market_data.items():
        if not bars:
            sorted_md[sym] = []
            dates_md[sym] = []
            bar_map_md[sym] = {}
            continue
        is_sorted = all(bars[i].date <= bars[i + 1].date for i in range(len(bars) - 1))
        ordered = bars if is_sorted else sorted(bars, key=lambda b: b.date)
        sorted_md[sym] = ordered
        dates_md[sym] = [b.date for b in ordered]
        bmap: dict[str, OHLCVBar] = {}
        for b in ordered:
            bmap.setdefault(b.date, b)
        bar_map_md[sym] = bmap

    for d_str in eval_dates:
        # Strict zero-look-ahead: pass only completed bars < d_str + today's midday LiveQuote
        past_bars: dict[str, list[OHLCVBar]] = {
            sym: ordered[: bisect_left(dates_md[sym], d_str)]
            for sym, ordered in sorted_md.items()
        }
        day_quotes = dataset.intraday_quotes.get(d_str, {})
        context = MarketContext(
            fetched_at=f"{d_str}T15:30:00+00:00",
            execution_mode="backtest",
            vix=dataset.vix_by_date.get(d_str, 18.0),
            live_quotes={s: q.price for s, q in day_quotes.items()},
            live_quote_details=dict(day_quotes),
            market_regime=dict(last_regime_dict),
            regime_history=list(regime_history),
        )

        for sym, pos in positions.items():
            q = day_quotes.get(sym)
            if q is not None and q.price > 0:
                pos.current_price = q.price
                pos.market_value_usd = pos.qty * q.price
                pos.unrealized_pnl_usd = (q.price - pos.avg_price) * pos.qty
                pos.peak_price = max(pos.peak_price or q.price, q.price)

        holdings_val = sum(p.market_value_usd for p in positions.values())
        cur_equity = cash + holdings_val
        unreal_pnl_pct = (
            (sum(p.unrealized_pnl_usd for p in positions.values()) / cur_equity) * 100.0
            if cur_equity > 0
            else 0.0
        )
        acct_risk = AccountRiskState(
            daily_realized_pnl_pct=0.0,
            daily_unrealized_pnl_pct=round(unreal_pnl_pct, 4),
            daily_trade_count=0,
            stopped_out_today=set(),
        )
        portfolio = PortfolioState(
            as_of=d_str,
            cash_usd=cash,
            buying_power_usd=cash,
            holdings_value_usd=holdings_val,
            total_equity_usd=cur_equity,
            positions=positions,
            account_risk=acct_risk,
        )

        intents = strategy.generate_signals(d_str, past_bars, portfolio, context=context)
        if context.market_regime:
            last_regime_dict = dict(context.market_regime)
            r_name = last_regime_dict.get("regime")
            if r_name:
                regime_history.append(
                    {"regime": str(r_name), "raw_regime": str(last_regime_dict.get("raw_regime", r_name))}
                )

        half_spread_rate = (cfg.spread_bps / 2.0) / 10000.0
        slip_rate = cfg.slippage_bps / 10000.0
        comm_rate = cfg.fee_bps / 10000.0
        sell_sec_rate = max(0.0, float(getattr(cfg, "sell_sec_bps", 0.0) or 0.0)) / 10000.0

        for it in [x for x in intents if x.side == "sell"] + [x for x in intents if x.side == "buy"]:
            sym = it.symbol.strip().upper()
            q = day_quotes.get(sym)
            ref_px = q.price if q is not None else float(it.limit_price or 0.0)
            if ref_px <= 0:
                continue
            lev_mult = 1.5 if is_leveraged_etf(sym) else 1.0
            eff_half_spread = half_spread_rate * lev_mult
            eff_slip = slip_rate * lev_mult

            if it.side == "sell":
                pos = positions.get(sym)
                if pos is None or pos.qty <= 0:
                    continue
                fill_qty = min(pos.qty, float(it.qty))
                exec_px = ref_px * (1.0 - eff_half_spread - eff_slip)
                gross = fill_qty * exec_px
                comm = gross * comm_rate
                sec_fee = gross * sell_sec_rate
                total_fee = comm + sec_fee
                total_commission += total_fee
                total_spread += fill_qty * ref_px * eff_half_spread
                total_slippage += fill_qty * ref_px * eff_slip
                total_traded_notional += gross
                cash += (gross - total_fee)
                pnl = (exec_px - pos.avg_price) * fill_qty - total_fee
                trade_pnls.append(pnl)
                trade_count += 1
                rem = pos.qty - fill_qty
                if rem <= 1e-6:
                    positions.pop(sym, None)
                else:
                    pos.qty = rem
                    pos.sellable_qty = rem
            else:
                eff_qty = math.floor(float(it.qty) * float(cfg.partial_fill_rate))
                if eff_qty < 1:
                    eff_qty = 1 if float(it.qty) >= 1 else 0
                if eff_qty < 1:
                    continue
                exec_px = ref_px * (1.0 + eff_half_spread + eff_slip)
                gross = eff_qty * exec_px
                comm = gross * comm_rate
                if gross + comm > cash:
                    eff_qty = math.floor(cash / (exec_px * (1.0 + comm_rate)))
                    if eff_qty < 1:
                        continue
                    gross = eff_qty * exec_px
                    comm = gross * comm_rate
                cash -= (gross + comm)
                total_commission += comm
                total_spread += eff_qty * ref_px * eff_half_spread
                total_slippage += eff_qty * ref_px * eff_slip
                total_traded_notional += gross
                trade_count += 1
                init_sl = it.indicators.get("stop_loss") if isinstance(it.indicators, dict) else None
                existing = positions.get(sym)
                if existing is not None and existing.qty > 0:
                    new_qty = existing.qty + float(eff_qty)
                    existing.avg_price = (
                        ((existing.qty * existing.avg_price) + (float(eff_qty) * exec_px)) / new_qty
                    )
                    existing.qty = new_qty
                    existing.sellable_qty = existing.sellable_qty + float(eff_qty)
                    existing.current_price = exec_px
                    existing.market_value_usd = new_qty * exec_px
                    existing.unrealized_pnl_usd = (exec_px - existing.avg_price) * new_qty
                    existing.peak_price = max(existing.peak_price or exec_px, exec_px)
                    if init_sl is not None and existing.initial_stop_loss is None:
                        existing.initial_stop_loss = float(init_sl)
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
                        entry_date=d_str,
                        peak_price=exec_px,
                        owner_strategy_id=strategy.strategy_id,
                        initial_stop_loss=float(init_sl) if init_sl is not None else None,
                    )

        # Mandatory EOD flatten for any leveraged intraday ETF held at close (when enabled)
        if getattr(cfg, "flatten_leveraged_eod", True):
            for lev_sym in [s for s in list(positions.keys()) if is_leveraged_etf(s)]:
                pos = positions.pop(lev_sym)
                eod_bar = bar_map_md.get(lev_sym, {}).get(d_str)
                eod_px = eod_bar.close if eod_bar is not None else pos.current_price
                lev_spread = half_spread_rate * 1.5
                lev_slip = slip_rate * 1.5
                exec_px = eod_px * (1.0 - lev_spread - lev_slip)
                gross = pos.qty * exec_px
                comm = gross * comm_rate
                sec_fee = gross * sell_sec_rate
                total_fee = comm + sec_fee
                total_commission += total_fee
                total_spread += pos.qty * eod_px * lev_spread
                total_slippage += pos.qty * eod_px * lev_slip
                total_traded_notional += gross
                cash += (gross - total_fee)
                trade_pnls.append((exec_px - pos.avg_price) * pos.qty - total_fee)
                trade_count += 1

        eod_holdings = 0.0
        for sym, pos in positions.items():
            eod_bar = bar_map_md.get(sym, {}).get(d_str)
            eod_px = eod_bar.close if eod_bar is not None else pos.current_price
            pos.current_price = eod_px
            pos.market_value_usd = pos.qty * eod_px
            pos.unrealized_pnl_usd = (eod_px - pos.avg_price) * pos.qty
            eod_holdings += pos.market_value_usd

        eod_equity = cash + eod_holdings
        exposures.append((eod_holdings / eod_equity) * 100.0 if eod_equity > 0 else 0.0)
        idle_cash_pcts.append((cash / eod_equity) * 100.0 if eod_equity > 0 else 100.0)
        if cfg.rp_annual_yield_pct > 0.0 and cash > 0.0:
            # Separate broker-side RP interest calculation (never mixed into algorithm equity)
            rp_interest_usd += cash * (float(cfg.rp_annual_yield_pct) / 100.0) / 252.0
        if prev_equity > 0:
            daily_returns.append((eod_equity / prev_equity) - 1.0)
        prev_equity = eod_equity
        equity_curve.append({"date": d_str, "equity": round(eod_equity, 2)})

    init_cap = float(cfg.initial_capital_usd)
    final_equity = equity_curve[-1]["equity"] if equity_curve else init_cap
    total_return_pct = ((final_equity / init_cap) - 1.0) * 100.0
    n_eval = max(1, len(eval_dates))
    cagr_pct = (((final_equity / init_cap) ** (252.0 / n_eval)) - 1.0) * 100.0 if final_equity > 0 else -100.0

    peak = init_cap
    max_dd = 0.0
    for pt in equity_curve:
        eq = pt["equity"]
        if eq > peak:
            peak = eq
        dd = ((eq / peak) - 1.0) * 100.0 if peak > 0 else 0.0
        if dd < max_dd:
            max_dd = dd

    mean_r = sum(daily_returns) / len(daily_returns) if daily_returns else 0.0
    var_r = (
        sum((r - mean_r) ** 2 for r in daily_returns) / max(1, len(daily_returns) - 1)
        if len(daily_returns) > 1
        else 0.0
    )
    std_r = math.sqrt(var_r)
    sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0

    wins = [p for p in trade_pnls if p > 0]
    losses = [abs(p) for p in trade_pnls if p < 0]
    win_rate = (len(wins) / len(trade_pnls) * 100.0) if trade_pnls else 0.0
    avg_win = (sum(wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(losses) / len(losses)) if losses else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else (99.0 if avg_win > 0 else 0.0)
    profit_factor = (sum(wins) / sum(losses)) if losses else (99.0 if wins else 0.0)

    max_consec_losses = 0
    cur_losses = 0
    for p in trade_pnls:
        if p < 0:
            cur_losses += 1
            max_consec_losses = max(max_consec_losses, cur_losses)
        else:
            cur_losses = 0

    avg_eq = sum(pt["equity"] for pt in equity_curve) / len(equity_curve) if equity_curve else init_cap
    turnover_pct = (total_traded_notional / avg_eq) * 100.0 if avg_eq > 0 else 0.0

    sortino = 0.0
    if len(daily_returns) >= 2:
        downside = [min(0.0, r) ** 2 for r in daily_returns]
        dd_dev = math.sqrt(sum(downside) / len(downside))
        if dd_dev > 1e-12:
            sortino = (mean_r / dd_dev) * math.sqrt(252.0)
    mdd_abs = abs(max_dd)
    calmar = (cagr_pct / mdd_abs) if mdd_abs > 1e-6 else 0.0

    return BacktestResult(
        strategy_id=strategy.strategy_id,
        start_date=eval_dates[0] if eval_dates else "",
        end_date=eval_dates[-1] if eval_dates else "",
        initial_capital_usd=init_cap,
        final_equity_usd=round(final_equity, 2),
        total_return_pct=round(total_return_pct, 2),
        cagr_pct=round(cagr_pct, 2),
        max_drawdown_pct=round(max_dd, 2),
        sharpe_ratio=round(sharpe, 2),
        trade_count=trade_count,
        turnover_pct=round(turnover_pct, 2),
        total_fees_usd=round(total_commission, 2),
        total_slippage_usd=round(total_slippage, 2),
        daily_equity_curve=equity_curve,
        trades=[],
        params=dict(strategy.params),
        win_rate_pct=round(win_rate, 2),
        payoff_ratio=round(payoff_ratio, 2),
        profit_factor=round(profit_factor, 2),
        sortino_ratio=round(sortino, 2),
        calmar_ratio=round(calmar, 2),
        avg_market_exposure_pct=round(sum(exposures) / len(exposures), 2) if exposures else 0.0,
        max_consecutive_losses=max_consec_losses,
        total_spread_cost_usd=round(total_spread, 2),
        strategy_attribution={strategy.strategy_id: round(total_return_pct, 2)},
        rp_interest_income_usd=round(rp_interest_usd, 2),
        avg_idle_cash_pct=round(sum(idle_cash_pcts) / len(idle_cash_pcts), 2) if idle_cash_pcts else 0.0,
    )


def benchmark_buy_and_hold(
    dataset: RegimeDataset,
    symbol: str,
    *,
    start_idx: int = 60,
    end_idx: int | None = None,
) -> dict[str, float]:
    """Compute Buy & Hold return, MDD, and Sharpe for SPY or QQQ over the exact same window."""
    bars = dataset.market_data[symbol][start_idx:end_idx]
    if len(bars) < 2:
        return {"return_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0}
    start_px = bars[0].close
    peak = start_px
    mdd = 0.0
    rets: list[float] = []
    for i, b in enumerate(bars):
        if b.close > peak:
            peak = b.close
        dd = ((b.close / peak) - 1.0) * 100.0
        if dd < mdd:
            mdd = dd
        if i > 0:
            rets.append((b.close / bars[i - 1].close) - 1.0)
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
    sharpe = (mean_r / math.sqrt(var_r)) * math.sqrt(252.0) if var_r > 1e-12 else 0.0
    return {
        "return_pct": round(((bars[-1].close / start_px) - 1.0) * 100.0, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
    }


def _compute_sortino_and_calmar(res: BacktestResult) -> tuple[float, float]:
    rets = list(_daily_returns_from_curve(res.daily_equity_curve).values())
    sortino = 0.0
    if len(rets) >= 2:
        mean_r = sum(rets) / len(rets)
        downside = [min(0.0, r) ** 2 for r in rets]
        dd_dev = math.sqrt(sum(downside) / len(downside))
        if dd_dev > 1e-12:
            sortino = round((mean_r / dd_dev) * math.sqrt(252.0), 2)
    mdd_abs = abs(float(res.max_drawdown_pct or 0.0))
    calmar = round(float(res.cagr_pct) / mdd_abs, 2) if mdd_abs > 1e-6 else 0.0
    return sortino, calmar


def _summarize_res(res: BacktestResult) -> dict[str, Any]:
    sortino, calmar = _compute_sortino_and_calmar(res)
    return {
        "return_pct": res.total_return_pct,
        "cagr_pct": res.cagr_pct,
        "mdd_pct": res.max_drawdown_pct,
        "sharpe": res.sharpe_ratio,
        "sortino": sortino,
        "calmar": calmar,
        "profit_factor": res.profit_factor,
        "win_rate_pct": res.win_rate_pct,
        "payoff_ratio": res.payoff_ratio,
        "turnover_pct": res.turnover_pct,
        "exposure_pct": res.avg_market_exposure_pct,
        "costs_usd": round(res.total_fees_usd + res.total_slippage_usd + res.total_spread_cost_usd, 2),
        "max_consec_losses": res.max_consecutive_losses,
        "trades": res.trade_count,
    }


def run_full_v2_vs_v3_evaluation(
    *,
    n_days: int = 80,
    warmup_days: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 4-regime comparison (v2 vs v3 vs Simple Momentum vs SPY/QQQ) + Walk-Forward + Ablation."""
    regimes = ("uptrend", "downtrend", "sideways_chop", "sharp_reversal")
    by_regime: dict[str, Any] = {}

    for idx, reg in enumerate(regimes):
        ds = generate_multi_regime_dataset(reg, n_days=n_days, warmup_days=warmup_days, seed=seed + idx * 17)
        v2_res = run_strategy_backtest(IntradayMarketReactiveV2Baseline(), ds, start_idx=warmup_days)
        v3_res = run_strategy_backtest(IntradayMarketReactiveStrategy(), ds, start_idx=warmup_days)
        mom_res = run_strategy_backtest(SimpleMomentumBaseline(), ds, start_idx=warmup_days)
        spy_bm = benchmark_buy_and_hold(ds, "SPY", start_idx=warmup_days)
        qqq_bm = benchmark_buy_and_hold(ds, "QQQ", start_idx=warmup_days)

        split_idx = warmup_days + int(n_days * 0.60)
        v3_is = run_strategy_backtest(IntradayMarketReactiveStrategy(), ds, start_idx=warmup_days, end_idx=split_idx)
        v3_oos = run_strategy_backtest(IntradayMarketReactiveStrategy(), ds, start_idx=split_idx)

        by_regime[reg] = {
            "v2_baseline": _summarize_res(v2_res),
            "v3_full": _summarize_res(v3_res),
            "v3_1_full": _summarize_res(v3_res),
            "cash_baseline": {"return_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0},
            "simple_momentum": _summarize_res(mom_res),
            "spy_bh": spy_bm,
            "qqq_bh": qqq_bm,
            "walk_forward_v3": {
                "is_return_pct": v3_is.total_return_pct,
                "is_sharpe": v3_is.sharpe_ratio,
                "oos_return_pct": v3_oos.total_return_pct,
                "oos_sharpe": v3_oos.sharpe_ratio,
            },
        }

    stress_ds = generate_multi_regime_dataset("sharp_reversal", n_days=n_days, warmup_days=warmup_days, seed=seed + 51)
    ablation_configs: list[tuple[str, BaseStrategy]] = [
        ("v2_baseline", IntradayMarketReactiveV2Baseline()),
        (
            "v2 + risk_budget_sizing",
            IntradayMarketReactiveV2Baseline(params={"use_risk_based_sizing": True}),
        ),
        (
            "v2 + anti_chasing_vwap_atr",
            IntradayMarketReactiveV2Baseline(
                params={
                    "require_above_vwap": True,
                    "max_from_open_pct": 6.0,
                    "max_atr_extension": 2.5,
                    "min_risk_reward": 1.5,
                }
            ),
        ),
        (
            "v2 + hysteresis_and_no_unsettled_bp",
            IntradayMarketReactiveV2Baseline(
                params={"upgrade_persistence": 2, "use_unsettled_sell_proceeds": False}
            ),
        ),
        ("v3_1_full", IntradayMarketReactiveStrategy()),
    ]
    ablation: list[dict[str, Any]] = []
    for label, strat in ablation_configs:
        res = run_strategy_backtest(strat, stress_ds, start_idx=warmup_days)
        ablation.append({"variant": label, **_summarize_res(res)})

    return {
        "evaluation_kind": "synthetic_stress_test",
        "disclaimer": "Synthetic multi-regime stress test only; not evidence of live trading performance.",
        "regimes": by_regime,
        "ablation_sharp_reversal": ablation,
    }


def _daily_returns_from_curve(curve: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    prev_eq: float | None = None
    for pt in curve:
        d = str(pt.get("date") or "")[:10]
        raw_eq = pt.get("equity_usd")
        if raw_eq is None:
            raw_eq = pt.get("equity")
        eq = float(raw_eq or 0.0)
        if prev_eq is not None and prev_eq > 0 and d:
            out[d] = (eq / prev_eq) - 1.0
        prev_eq = eq
    return out


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(vx * vy)
    if denom <= 1e-12:
        return 0.0
    return round(max(-1.0, min(1.0, cov / denom)), 4)


class _CoordinatedPortfolioStrategy(BaseStrategy):
    """Adapter wrapping `PortfolioCoordinator` as a `BaseStrategy` for unified backtesting."""

    strategy_id = "multi_strategy_coordinated"
    display_name = "Multi-Strategy Coordinated Portfolio"

    def __init__(self, coordinator: Any) -> None:
        super().__init__()
        self._coordinator = coordinator

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        return self._coordinator.generate_coordinated_signals(as_of, market_data, portfolio, context=context)


def run_multi_strategy_evaluation(
    *,
    dataset: RegimeDataset | None = None,
    evaluation_kind: str | None = None,
    n_days: int = 40,
    warmup_days: int = 65,
    seed: int = 42,
    cost_config: BacktestConfig | None = None,
) -> dict[str, Any]:
    """Evaluate all 5 strategies individually and combined via PortfolioCoordinator.

    Reports Return, MDD, Sharpe, Transaction Costs, Inter-Strategy Correlation Matrix,
    Per-Strategy Portfolio Attribution, and Alpha on Tap auxiliary bonus ablation.
    """
    from trading_algorithms.portfolio_risk import PortfolioCoordinator, StrategySlot
    from trading_algorithms.strategies.etf_dual_momentum import ETFDualMomentumStrategy
    from trading_algorithms.strategies.ontap_quant_picks import OnTapQuantPicksStrategy
    from trading_algorithms.strategies.swing_trend_following import SwingTrendFollowingStrategy
    from trading_algorithms.strategies.target_rebalance import TargetRebalanceStrategy

    is_synthetic = dataset is None
    ds = dataset if dataset is not None else generate_multi_regime_dataset("uptrend", n_days=n_days, warmup_days=warmup_days, seed=seed)
    start_idx = warmup_days if is_synthetic else min(warmup_days, max(1, len(ds.dates) // 3))
    cfg = cost_config or BacktestConfig(initial_capital_usd=10000.0, fee_bps=4.0, spread_bps=4.0, slippage_bps=3.0)

    slots_spec: list[tuple[BaseStrategy, float, int, float]] = [
        (IntradayMarketReactiveStrategy(), 0.35, 10, 1.5),
        (OnTapQuantPicksStrategy(), 0.25, 20, 1.2),
        (SwingTrendFollowingStrategy(), 0.20, 30, 1.0),
        (ETFDualMomentumStrategy(), 0.15, 40, 0.8),
        (TargetRebalanceStrategy(params={"targets": {"SPY": 0.50, "QQQ": 0.50}}), 0.05, 50, 0.5),
    ]

    individual_results: dict[str, BacktestResult] = {}
    individual_summary: dict[str, Any] = {}
    daily_rets_by_strat: dict[str, dict[str, float]] = {}

    for strat, _alloc, _prio, _rb in slots_spec:
        res = run_strategy_backtest(strat, ds, config=cfg, start_idx=start_idx)
        individual_results[strat.strategy_id] = res
        individual_summary[strat.strategy_id] = _summarize_res(res)
        daily_rets_by_strat[strat.strategy_id] = _daily_returns_from_curve(res.daily_equity_curve)

    # Combined multi-strategy portfolio via PortfolioCoordinator
    coord_slots = [
        StrategySlot(
            strategy=type(strat)(params=dict(strat.params)),
            enabled=True,
            priority=prio,
            capital_allocation_pct=alloc,
            risk_budget_pct=rb,
        )
        for strat, alloc, prio, rb in slots_spec
    ]
    coordinator = PortfolioCoordinator(coord_slots, max_portfolio_open_risk_pct=4.0, max_leveraged_exposure_pct=0.15)
    combined_res = run_strategy_backtest(_CoordinatedPortfolioStrategy(coordinator), ds, config=cfg, start_idx=start_idx)

    # Inter-strategy daily return correlation matrix
    sids = [s.strategy_id for s, *_ in slots_spec]
    corr_matrix: dict[str, dict[str, float | None]] = {}
    for a in sids:
        corr_matrix[a] = {}
        ra_map = daily_rets_by_strat[a]
        for b in sids:
            if a == b:
                corr_matrix[a][b] = 1.0
                continue
            rb_map = daily_rets_by_strat[b]
            common_d = sorted(set(ra_map.keys()) & set(rb_map.keys()))
            corr_matrix[a][b] = _pearson_corr([ra_map[d] for d in common_d], [rb_map[d] for d in common_d])

    # Alpha on Tap auxiliary bonus ablation (OnTapQuantPicks with vs without smart_money bonus)
    sm_on = run_strategy_backtest(OnTapQuantPicksStrategy(params={"use_smart_money_bonus": True}), ds, config=cfg, start_idx=start_idx)
    sm_off = run_strategy_backtest(OnTapQuantPicksStrategy(params={"use_smart_money_bonus": False}), ds, config=cfg, start_idx=start_idx)

    return {
        "evaluation_kind": evaluation_kind or ("synthetic_stress_test" if is_synthetic else "historical_market_backtest"),
        "individual_strategies": individual_summary,
        "combined_portfolio": {
            **_summarize_res(combined_res),
            "strategy_attribution": dict(combined_res.strategy_attribution),
        },
        "strategy_correlation_matrix": corr_matrix,
        "alpha_on_tap_ablation": {
            "with_smart_money_bonus": _summarize_res(sm_on),
            "without_smart_money_bonus": _summarize_res(sm_off),
            "delta_return_pct": round(sm_on.total_return_pct - sm_off.total_return_pct, 4),
            "delta_sharpe": round(sm_on.sharpe_ratio - sm_off.sharpe_ratio, 4),
        },
        "benchmarks": {
            "cash_baseline": {"return_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0},
            "spy_bh": benchmark_buy_and_hold(ds, "SPY", start_idx=start_idx),
            "qqq_bh": benchmark_buy_and_hold(ds, "QQQ", start_idx=start_idx),
        },
    }


def run_twelve_strategy_evaluation(
    *,
    dataset: RegimeDataset | None = None,
    evaluation_kind: str | None = None,
    n_days: int = 35,
    warmup_days: int = 65,
    seed: int = 42,
    cost_config: BacktestConfig | None = None,
) -> dict[str, Any]:
    """Evaluate all 12 strategies individually + 5-strategy baseline vs 12-strategy combined portfolio.

    Computes Return, CAGR, MDD, Sharpe, Sortino, Calmar, Profit Factor, Win Rate, Payoff Ratio,
    Turnover, Costs, 12x12 inter-strategy correlation matrix, and 12-vs-5 incremental benefit.
    """
    from trading_algorithms.portfolio_risk import PortfolioCoordinator, StrategySlot
    from trading_algorithms.strategies import list_default_strategies

    is_synthetic = dataset is None
    ds = dataset if dataset is not None else generate_multi_regime_dataset("uptrend", n_days=n_days, warmup_days=warmup_days, seed=seed)
    start_idx = warmup_days if is_synthetic else min(warmup_days, max(1, len(ds.dates) // 3))
    cfg = cost_config or BacktestConfig(initial_capital_usd=10000.0, fee_bps=4.0, spread_bps=4.0, slippage_bps=3.0)

    core_5_ids = {
        "intraday_market_reactive",
        "ontap_quant_picks",
        "swing_trend_following",
        "etf_dual_momentum",
        "target_rebalance",
    }

    all_strats = list_default_strategies()
    indiv_summary: dict[str, Any] = {}
    daily_rets_by_strat: dict[str, dict[str, float]] = {}

    for base_s in all_strats:
        sid = base_s.strategy_id
        override: dict[str, Any] = {"enabled": True}
        if sid == "target_rebalance":
            override["targets"] = {"SPY": 0.50, "QQQ": 0.50}
        strat = type(base_s)(params=override)
        res = run_strategy_backtest(strat, ds, config=cfg, start_idx=start_idx)
        indiv_summary[sid] = _summarize_res(res)
        daily_rets_by_strat[sid] = _daily_returns_from_curve(res.daily_equity_curve)

    # 5-strategy baseline coordinated portfolio
    slots_5 = [
        StrategySlot(
            strategy=type(s)(params={"enabled": True, **({"targets": {"SPY": 0.50, "QQQ": 0.50}} if s.strategy_id == "target_rebalance" else {})}),
            enabled=True,
            priority=10 + idx * 5,
            capital_allocation_pct=0.20,
        )
        for idx, s in enumerate(s for s in all_strats if s.strategy_id in core_5_ids)
    ]
    res_5 = run_strategy_backtest(
        _CoordinatedPortfolioStrategy(PortfolioCoordinator(slots_5, max_portfolio_open_risk_pct=4.0, max_leveraged_exposure_pct=0.15)),
        ds,
        config=cfg,
        start_idx=start_idx,
    )

    # 12-strategy combined coordinated portfolio (regime suitability enabled)
    slots_12 = [
        StrategySlot(
            strategy=type(s)(params={"enabled": True, **({"targets": {"SPY": 0.50, "QQQ": 0.50}} if s.strategy_id == "target_rebalance" else {})}),
            enabled=True,
            priority=10 + idx * 5,
            capital_allocation_pct=round(1.0 / len(all_strats), 4),
        )
        for idx, s in enumerate(all_strats)
    ]
    res_12 = run_strategy_backtest(
        _CoordinatedPortfolioStrategy(
            PortfolioCoordinator(slots_12, max_portfolio_open_risk_pct=4.0, max_leveraged_exposure_pct=0.15, apply_regime_suitability=True)
        ),
        ds,
        config=cfg,
        start_idx=start_idx,
    )

    sids = [s.strategy_id for s in all_strats]
    corr_matrix: dict[str, dict[str, float | None]] = {}
    for a in sids:
        corr_matrix[a] = {}
        ra = daily_rets_by_strat[a]
        for b in sids:
            if a == b:
                corr_matrix[a][b] = 1.0
                continue
            rb = daily_rets_by_strat[b]
            common_d = sorted(set(ra.keys()) & set(rb.keys()))
            corr_matrix[a][b] = _pearson_corr([ra[d] for d in common_d], [rb[d] for d in common_d])

    return {
        "evaluation_kind": evaluation_kind or ("synthetic_stress_test" if is_synthetic else "historical_market_backtest"),
        "disclaimer": "Synthetic stress test results must not be interpreted as live trading performance." if is_synthetic else "Historical market backtest.",
        "strategy_count": len(all_strats),
        "individual_strategies": indiv_summary,
        "core_5_combined": _summarize_res(res_5),
        "all_12_combined": _summarize_res(res_12),
        "incremental_12_vs_5": {
            "delta_return_pct": round(res_12.total_return_pct - res_5.total_return_pct, 2),
            "delta_mdd_pct": round(res_12.max_drawdown_pct - res_5.max_drawdown_pct, 2),
            "delta_sharpe": round(res_12.sharpe_ratio - res_5.sharpe_ratio, 2),
        },
        "strategy_correlation_matrix": corr_matrix,
        "benchmarks": {
            "cash_baseline": {"return_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0},
            "spy_bh": benchmark_buy_and_hold(ds, "SPY", start_idx=start_idx),
            "qqq_bh": benchmark_buy_and_hold(ds, "QQQ", start_idx=start_idx),
        },
    }
