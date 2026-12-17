"""Intraday Market-Reactive Strategy: live regime, sector rotation, relative strength & laggard cuts.

Built to address the core failure mode of static daily-batch swing models:
  - Evaluates live intraday index/sector ETF tape (SPY, QQQ, IWM + 8 sector ETFs) every cycle.
  - Refuses to buy falling knives (requires positive intraday change & positive RS vs benchmark).
  - Allocates toward active intraday sector leaders and liquid high-RS stocks.
  - Cuts intraday laggards fast when the broad tape is rallying (no 3-day holding lock on laggards).
  - Applies stepped dynamic trailing stops and regime-adaptive position sizing.
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import (
    SECTOR_ETFS,
    compute_intraday_metrics,
    evaluate_market_regime,
    get_ticker_sector,
)
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_atr,
    calc_return_pct,
    calc_sma,
    round_us_tick,
)

DEFAULT_LIQUID_LEADERS: list[str] = [
    # Semiconductors / AI
    "NVDA", "AMD", "AVGO", "MU",
    # Tech / Cloud / Cyber
    "MSFT", "AAPL", "ORCL", "PLTR", "CRWD",
    # Comm / Mega Tech
    "META", "GOOGL", "NFLX",
    # Consumer / Auto
    "AMZN", "TSLA",
    # Financials / Industrials / Healthcare / Energy
    "JPM", "GS", "GE", "CAT", "LLY", "XOM",
]


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class IntradayMarketReactiveStrategy(BaseStrategy):
    """Market-reactive intraday momentum & sector-rotation strategy."""

    strategy_id = "intraday_market_reactive"
    display_name = "Intraday Market Reactive"
    description = (
        "Reacts to live US market regime, sector ETF leadership, and intraday relative strength. "
        "Buys green leaders outperforming SPY/QQQ after opening confirmation, scales sizing by regime, "
        "and rotates out of intraday laggards on up-days with tight stepped trailing stops."
    )
    default_params: dict[str, Any] = {
        "universe": list(DEFAULT_LIQUID_LEADERS),
        "include_top_picks": True,
        "top_picks_horizons": ["short_term", "mid_term", "overall"],
        "min_quant_score": 82.0,
        "allow_sector_etf_fallback": True,
        "max_positions": 5,
        "position_size_pct": 0.18,
        "cooldown_days": 0,
        "min_order_usd": 25.0,
        # Entry confirmation thresholds
        "min_intraday_change_pct": 0.30,
        "max_intraday_extension_pct": 12.0,
        "min_rs_vs_spy_pct": 0.25,
        "defensive_min_rs_vs_spy_pct": 0.75,
        "require_above_open": True,
        "open_tolerance_pct": 0.20,
        "min_sma20_ratio": 0.97,
        # Exit / risk protection thresholds
        "hard_stop_pct": 3.5,
        "atr_stop_mult": 1.5,
        "take_profit_pct": 9.0,
        "trailing_activate_pct": 2.0,
        "trailing_stop_pct": 2.0,
        "tight_trailing_activate_pct": 5.0,
        "tight_trailing_stop_pct": 1.2,
        # Intraday relative-weakness laggard cut
        "enable_laggard_cut": True,
        "laggard_market_up_pct": 0.50,
        "laggard_stock_down_pct": -1.50,
        "laggard_min_underperf_pct": 2.00,
        # Macro & event guards
        "vix_defensive_threshold": 26.0,
        "vix_crisis_threshold": 32.0,
        "use_earnings_blackout": True,
        "earnings_blackout_days": 2,
    }

    @staticmethod
    def _collect_top_picks(
        context: MarketContext | None,
        horizons: list[str],
        min_score: float,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        if context is None or not context.top_picks:
            return scores
        for hz in horizons:
            for item in context.top_picks.get(hz, []) or []:
                if not isinstance(item, dict) or not bool(item.get("passed_gate", False)):
                    continue
                sym = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
                sc = _safe_float(item.get("score"))
                if sym and sc is not None and sc >= min_score:
                    scores[sym] = max(scores.get(sym, 0.0), sc)
        return scores

    def _compute_dynamic_stop(
        self,
        entry_price: float,
        peak_price: float,
        atr14: float | None,
        params: dict[str, Any],
    ) -> tuple[float, bool]:
        hard_stop_pct = float(params.get("hard_stop_pct", 3.5))
        atr_mult = float(params.get("atr_stop_mult", 1.5))
        trail_act = float(params.get("trailing_activate_pct", 2.0))
        trail_pct = float(params.get("trailing_stop_pct", 2.0))
        tight_act = float(params.get("tight_trailing_activate_pct", 5.0))
        tight_pct = float(params.get("tight_trailing_stop_pct", 1.2))

        pct_stop = entry_price * (1.0 - hard_stop_pct / 100.0)
        if atr14 is not None and atr14 > 0:
            atr_stop = entry_price - atr_mult * atr14
            # Cap downside at hard_stop_pct; never allow a wider-than-hard-stop ATR stop
            base_stop = max(pct_stop, min(atr_stop, entry_price * 0.985))
        else:
            base_stop = pct_stop

        effective_stop = base_stop
        trailing_active = False
        gain_from_entry_pct = ((peak_price / entry_price) - 1.0) * 100.0 if entry_price > 0 else 0.0
        if gain_from_entry_pct >= tight_act:
            t_stop = peak_price * (1.0 - tight_pct / 100.0)
            if t_stop > effective_stop:
                effective_stop = t_stop
                trailing_active = True
        elif gain_from_entry_pct >= trail_act:
            t_stop = peak_price * (1.0 - trail_pct / 100.0)
            if t_stop > effective_stop:
                effective_stop = t_stop
                trailing_active = True

        return round_us_tick(effective_stop), trailing_active

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        regime = evaluate_market_regime(
            as_of,
            market_data,
            context,
            vix_defensive_threshold=float(params.get("vix_defensive_threshold", 26.0)),
            vix_crisis_threshold=float(params.get("vix_crisis_threshold", 32.0)),
        )
        if context is not None:
            context.market_regime = regime.to_dict()

        buffer_rate = 0.0020
        min_order_usd = float(params.get("min_order_usd", 25.0))

        sell_intents: list[OrderIntent] = []
        exited_symbols: set[str] = set()
        projected_bp = float(portfolio.buying_power_usd)

        take_profit_pct = float(params.get("take_profit_pct", 9.0))
        enable_laggard_cut = bool(params.get("enable_laggard_cut", True))
        laggard_mkt_up = float(params.get("laggard_market_up_pct", 0.50))
        laggard_stk_dn = float(params.get("laggard_stock_down_pct", -1.50))
        laggard_underperf = float(params.get("laggard_min_underperf_pct", 2.00))

        # ------------------------------------------------------------------
        # 1) EXITS: Hard stop, stepped trailing stop, take-profit, laggard cut
        # ------------------------------------------------------------------
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            sellable_qty = float(pos.sellable_qty)
            if sellable_qty < 1.0:
                continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            price = metrics["price"]
            if price is None or price <= 0:
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            atr14 = calc_atr(bars, 14) if len(bars) >= 15 else None

            avg_price = float(pos.avg_price or 0.0)
            ref_entry = avg_price if avg_price > 0 else price
            peak_price = max(float(pos.peak_price or 0.0), ref_entry, price)
            unrealized_pct = ((price / ref_entry) - 1.0) * 100.0 if ref_entry > 0 else 0.0
            day_chg = metrics["change_pct"]

            stop_level, trailing_active = self._compute_dynamic_stop(ref_entry, peak_price, atr14, params)
            tp_level = round_us_tick(ref_entry * (1.0 + take_profit_pct / 100.0))

            exit_reasons: list[str] = []
            if price <= stop_level:
                tag = "trailing_stop" if trailing_active else "stop_loss"
                exit_reasons.append(f"{tag}(px={price:.2f}<={stop_level:.2f}, peak={peak_price:.2f})")
            elif price >= tp_level:
                exit_reasons.append(f"take_profit(px={price:.2f}>={tp_level:.2f})")
            elif regime.regime == "CRISIS_HALT" and unrealized_pct <= -1.0:
                exit_reasons.append(f"crisis_regime_cut(regime={regime.regime}, pnl={unrealized_pct:+.2f}%)")
            elif (
                enable_laggard_cut
                and day_chg is not None
                and regime.benchmark_change_pct is not None
                and (
                    (regime.spy_change_pct is not None and regime.spy_change_pct >= laggard_mkt_up)
                    or (regime.qqq_change_pct is not None and regime.qqq_change_pct >= laggard_mkt_up + 0.30)
                )
            ):
                rs_vs_bench = day_chg - regime.benchmark_change_pct
                if day_chg <= laggard_stk_dn and rs_vs_bench <= -laggard_underperf:
                    exit_reasons.append(
                        f"intraday_laggard_cut(day={day_chg:+.2f}%, bench={regime.benchmark_change_pct:+.2f}%, "
                        f"rs={rs_vs_bench:+.2f}%)"
                    )

            if not exit_reasons:
                continue

            sell_qty = float(math.floor(sellable_qty))
            if sell_qty < 1.0:
                continue

            sell_intents.append(
                self.build_intent(
                    symbol=sym,
                    side="sell",
                    qty=sell_qty,
                    price=price,
                    context=context,
                    target_weight=0.0,
                    rationale_summary=f"Market-reactive exit {sym}: {', '.join(exit_reasons)}",
                    indicators={
                        "price": round(price, 4),
                        "avg_price": round(avg_price, 4),
                        "peak_price": round(peak_price, 4),
                        "stop_level": stop_level,
                        "take_profit": tp_level,
                        "unrealized_pnl_pct": round(unrealized_pct, 2),
                        "intraday_change_pct": day_chg,
                        "benchmark_change_pct": regime.benchmark_change_pct,
                        "regime": regime.regime,
                    },
                    feeds_used=["live_quotes", "market_regime"],
                    confidence=0.92,
                )
            )
            exited_symbols.add(sym)
            projected_bp += sell_qty * price * (1.0 - buffer_rate)

        # ------------------------------------------------------------------
        # 2) ENTRIES: Live regime + leading sectors + green high-RS leaders
        # ------------------------------------------------------------------
        total_equity = float(portfolio.total_equity_usd)
        if total_equity <= 0 or not regime.allow_new_entries:
            return sell_intents

        base_max_pos = max(1, int(params.get("max_positions", 5)))
        eff_max_pos = max(1, int(math.floor(base_max_pos * regime.max_positions_scale + 1e-9)))
        active_held = {
            s.strip().upper()
            for s, pos in portfolio.positions.items()
            if float(pos.qty) > 0 and s.strip().upper() not in exited_symbols
        }
        available_slots = max(0, eff_max_pos - len(active_held))
        if available_slots <= 0:
            return sell_intents

        # Build candidate pool: liquid leaders + qualifying top_picks + leading sector ETFs
        candidates_pool: list[str] = []
        seen: set[str] = set()
        for sym in params.get("universe") or DEFAULT_LIQUID_LEADERS:
            s = str(sym).strip().upper()
            if s and s not in seen:
                seen.add(s)
                candidates_pool.append(s)

        top_pick_scores: dict[str, float] = {}
        if bool(params.get("include_top_picks", True)):
            horizons = [str(h) for h in (params.get("top_picks_horizons") or ["short_term", "mid_term", "overall"])]
            top_pick_scores = self._collect_top_picks(context, horizons, float(params.get("min_quant_score", 82.0)))
            for sym in sorted(top_pick_scores):
                if sym not in seen:
                    seen.add(sym)
                    candidates_pool.append(sym)

        if bool(params.get("allow_sector_etf_fallback", True)):
            for etf in regime.leading_sectors:
                if etf not in seen:
                    seen.add(etf)
                    candidates_pool.append(etf)

        min_day_chg = float(params.get("min_intraday_change_pct", 0.30))
        max_day_ext = float(params.get("max_intraday_extension_pct", 12.0))
        min_rs = (
            float(params.get("defensive_min_rs_vs_spy_pct", 0.75))
            if regime.regime == "RISK_OFF_DEFENSIVE"
            else float(params.get("min_rs_vs_spy_pct", 0.25))
        )
        require_above_open = bool(params.get("require_above_open", True))
        open_tol = float(params.get("open_tolerance_pct", 0.20))
        min_sma20_ratio = float(params.get("min_sma20_ratio", 0.97))
        use_earnings_blackout = bool(params.get("use_earnings_blackout", True))
        blackout_days = max(0, int(params.get("earnings_blackout_days", 2)))

        bench_chg = regime.benchmark_change_pct if regime.benchmark_change_pct is not None else 0.0
        spy_chg = regime.spy_change_pct if regime.spy_change_pct is not None else bench_chg

        scored_candidates: list[dict[str, Any]] = []
        for sym in candidates_pool:
            if sym in active_held or sym in exited_symbols:
                continue

            # Earnings blackout guard
            if use_earnings_blackout and context and context.earnings_by_ticker:
                ev = context.earnings_by_ticker.get(sym)
                if isinstance(ev, dict) and ev.get("daysAway") is not None:
                    try:
                        days_away = int(ev["daysAway"])
                        if 0 <= days_away <= blackout_days:
                            continue
                    except (TypeError, ValueError):
                        pass

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            price = metrics["price"]
            day_chg = metrics["change_pct"]
            from_open = metrics["from_open_pct"]

            # Strictly require live positive intraday confirmation
            if price is None or price <= 0 or day_chg is None:
                continue
            if day_chg < min_day_chg or day_chg > max_day_ext:
                continue
            if require_above_open and from_open is not None and from_open < -open_tol:
                continue

            rs_vs_spy = day_chg - spy_chg
            if rs_vs_spy < min_rs:
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            sma20 = calc_sma(bars, 20)
            if sma20 is not None and price < sma20 * min_sma20_ratio:
                continue

            # --- Transparent 100-point composite score ---
            # 1) Intraday Relative Strength (40 pts)
            rs_score = _clamp(20.0 + rs_vs_spy * 6.0, 0.0, 40.0)

            # 2) Sector Tailwind (20 pts)
            sector_etf = get_ticker_sector(sym)
            sector_chg = regime.sector_changes.get(sector_etf) if sector_etf else None
            if sector_etf in regime.leading_sectors:
                sector_rank = regime.leading_sectors.index(sector_etf)
                sector_score = 20.0 - (sector_rank * 2.5)
            elif sector_etf in regime.lagging_sectors:
                sector_score = 2.0
            elif sector_chg is not None:
                sector_score = _clamp(10.0 + sector_chg * 3.0, 4.0, 16.0)
            else:
                sector_score = 10.0

            # 3) Multi-day Momentum & Trend Alignment (25 pts)
            ret5 = calc_return_pct(bars, 5)
            ret20 = calc_return_pct(bars, 20)
            trend_pts = 12.5
            if sma20 is not None and price > sma20:
                trend_pts += 4.5
            if ret5 is not None:
                trend_pts += _clamp(ret5 * 0.6, -4.0, 4.0)
            if ret20 is not None:
                trend_pts += _clamp(ret20 * 0.25, -4.0, 4.0)
            trend_score = _clamp(trend_pts, 0.0, 25.0)

            # 4) Quant & Smart Money Bonus (15 pts)
            q_score = top_pick_scores.get(sym)
            sm_hit = bool(context and context.smart_money.get(sym))
            quant_pts = 0.0
            if q_score is not None:
                quant_pts += _clamp((q_score - 70.0) * 0.35, 2.0, 10.0)
            else:
                quant_pts += 5.0  # neutral baseline for liquid leaders not in top_picks
            if sm_hit:
                quant_pts += 5.0
            quant_score = _clamp(quant_pts, 0.0, 15.0)

            composite = round(rs_score + sector_score + trend_score + quant_score, 2)
            atr14 = calc_atr(bars, 14) if len(bars) >= 15 else None
            init_stop, _ = self._compute_dynamic_stop(price, price, atr14, params)
            init_tp = round_us_tick(price * (1.0 + take_profit_pct / 100.0))

            feeds = ["live_quotes", "market_regime"]
            if bars:
                feeds.append("market_data")
            if q_score is not None:
                feeds.append("stock_api")
            if sm_hit:
                feeds.append("alpha_on_tap")

            scored_candidates.append(
                {
                    "symbol": sym,
                    "price": price,
                    "day_chg": day_chg,
                    "from_open": from_open,
                    "rs_vs_spy": round(rs_vs_spy, 2),
                    "sector_etf": sector_etf,
                    "sector_chg": sector_chg,
                    "composite": composite,
                    "rs_score": round(rs_score, 2),
                    "sector_score": round(sector_score, 2),
                    "trend_score": round(trend_score, 2),
                    "quant_score": round(quant_score, 2),
                    "stop_loss": init_stop,
                    "target": init_tp,
                    "feeds": feeds,
                    "is_etf": sym in SECTOR_ETFS,
                }
            )

        # Individual stock leaders fill slots first; sector ETFs act purely as fallback vehicles
        scored_candidates.sort(key=lambda c: (c["is_etf"], -c["composite"], -c["rs_vs_spy"], c["symbol"]))

        base_pos_pct = max(0.01, float(params.get("position_size_pct", 0.18)))
        eff_pos_pct = base_pos_pct * regime.size_multiplier

        buy_intents: list[OrderIntent] = []
        for cand in scored_candidates:
            if len(buy_intents) >= available_slots:
                break
            sym = cand["symbol"]
            price = float(cand["price"])
            alloc_usd = min(total_equity * eff_pos_pct, projected_bp)
            qty = float(math.floor(alloc_usd / (price * (1.0 + buffer_rate))))
            if qty < 1.0 or (qty * price) < min_order_usd:
                continue

            sec_txt = f" sector={cand['sector_etf']}" if cand["sector_etf"] else ""
            buy_intents.append(
                self.build_intent(
                    symbol=sym,
                    side="buy",
                    qty=qty,
                    price=price,
                    context=context,
                    target_weight=eff_pos_pct,
                    rationale_summary=(
                        f"Market-reactive buy {sym} [{regime.regime}]: day={cand['day_chg']:+.2f}%, "
                        f"RS={cand['rs_vs_spy']:+.2f}%{sec_txt}, score={cand['composite']:.1f}, "
                        f"sl=${cand['stop_loss']:.2f}, tp=${cand['target']:.2f}"
                    ),
                    indicators={
                        "regime": regime.regime,
                        "size_multiplier": regime.size_multiplier,
                        "price": round(price, 4),
                        "intraday_change_pct": cand["day_chg"],
                        "from_open_pct": cand["from_open"],
                        "rs_vs_spy_pct": cand["rs_vs_spy"],
                        "sector_etf": cand["sector_etf"],
                        "sector_change_pct": cand["sector_chg"],
                        "composite_score": cand["composite"],
                        "score_breakdown": {
                            "rs": cand["rs_score"],
                            "sector": cand["sector_score"],
                            "trend": cand["trend_score"],
                            "quant": cand["quant_score"],
                        },
                        "stop_loss": cand["stop_loss"],
                        "target": cand["target"],
                    },
                    feeds_used=cand["feeds"],
                    confidence=_clamp(cand["composite"] / 100.0, 0.55, 0.96),
                )
            )
            projected_bp = max(0.0, projected_bp - qty * price * (1.0 + buffer_rate))

        return sell_intents + buy_intents
