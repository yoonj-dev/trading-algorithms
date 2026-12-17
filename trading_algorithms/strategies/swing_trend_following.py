"""Swing Trend Following strategy (v2) with live quote awareness, regime gating, and ATR stops."""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_atr,
    calc_highest_high,
    calc_sma,
    count_trading_days_since,
)


class SwingTrendFollowingStrategy(BaseStrategy):
    """Daily MA alignment & breakout swing strategy upgraded with live quote & regime gates."""

    strategy_id = "swing_trend_following"
    display_name = "Swing Trend Following (Regime-Gated)"
    description = (
        "Daily moving-average alignment and trend breakout with live quote awareness, "
        "intraday market regime gating, ATR stop/trailing stop, and earnings/VIX filters."
    )
    default_params: dict[str, Any] = {
        "universe": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "AMD", "ORCL", "COST"],
        "fast_ma": 20,
        "slow_ma": 50,
        "breakout_lookback": 20,
        "atr_period": 14,
        "atr_stop_mult": 1.8,
        "atr_trail_mult": 2.0,
        "min_holding_days": 2,
        "cooldown_days": 1,
        "max_positions": 5,
        "position_size_pct": 0.18,
        "use_top_picks": True,
        "top_picks_horizon": "short_term",
        "min_quant_score": 80.0,
        "use_vix_filter": True,
        "vix_max": 28.0,
        "use_earnings_blackout": True,
        "earnings_blackout_days": 2,
        "use_smart_money_bonus": False,
        "require_intraday_non_falling": True,
        "max_intraday_drop_pct": -0.5,
    }

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        universe = [str(s).strip().upper() for s in (params.get("universe") or []) if str(s).strip()]
        fast_ma = max(2, int(params.get("fast_ma", 20)))
        slow_ma = max(fast_ma + 1, int(params.get("slow_ma", 50)))
        breakout_lookback = max(2, int(params.get("breakout_lookback", 20)))
        atr_period = max(2, int(params.get("atr_period", 14)))
        atr_stop_mult = float(params.get("atr_stop_mult", 1.8))
        atr_trail_mult = float(params.get("atr_trail_mult", 2.0))
        min_holding_days = max(0, int(params.get("min_holding_days", 2)))
        max_positions = max(1, int(params.get("max_positions", 5)))
        position_size_pct = max(0.01, float(params.get("position_size_pct", 0.18)))

        use_top_picks = bool(params.get("use_top_picks", True))
        top_picks_horizon = str(params.get("top_picks_horizon") or "short_term")
        min_quant_score = float(params.get("min_quant_score", 80.0))
        use_vix_filter = bool(params.get("use_vix_filter", True))
        vix_max = float(params.get("vix_max", 28.0))
        use_earnings_blackout = bool(params.get("use_earnings_blackout", True))
        earnings_blackout_days = max(0, int(params.get("earnings_blackout_days", 2)))
        use_smart_money_bonus = bool(params.get("use_smart_money_bonus", False))
        require_non_falling = bool(params.get("require_intraday_non_falling", True))
        max_intraday_drop = float(params.get("max_intraday_drop_pct", -0.5))

        regime = evaluate_market_regime(as_of, market_data, context)
        buffer_rate = 0.0020
        min_order_usd = 25.0

        sell_intents: list[OrderIntent] = []
        exited_symbols: set[str] = set()
        projected_bp = float(portfolio.buying_power_usd)

        # 1) Exits (using live quote when available, else daily close)
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            sellable_qty = float(pos.sellable_qty)
            if sellable_qty < 1.0:
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            if not bars:
                continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            close = float(metrics["price"] or bars[-1].close)
            if close <= 0:
                continue

            atr = calc_atr(bars, atr_period)
            if atr is None and len(bars) >= 3:
                atr = calc_atr(bars, len(bars) - 1)
            sma_slow = calc_sma(bars, slow_ma)

            holding_days = (
                count_trading_days_since(bars, pos.entry_date, as_of)
                if pos.entry_date
                else min_holding_days
            )
            avg_price = float(pos.avg_price or 0.0)
            peak_price = max(float(pos.peak_price or 0.0), avg_price, close)

            hard_stop = (avg_price - atr_stop_mult * atr) if (avg_price > 0 and atr is not None) else None
            trailing_stop = (peak_price - atr_trail_mult * atr) if (peak_price > 0 and atr is not None) else None

            exit_reasons: list[str] = []
            if hard_stop is not None and close < hard_stop:
                exit_reasons.append(f"hard_stop(close={close:.2f}<{hard_stop:.2f})")
            elif holding_days >= min_holding_days:
                if trailing_stop is not None and close < trailing_stop:
                    exit_reasons.append(
                        f"trailing_stop(close={close:.2f}<{trailing_stop:.2f}, peak={peak_price:.2f})"
                    )
                if sma_slow is not None and close < sma_slow:
                    exit_reasons.append(f"below_sma{slow_ma}({close:.2f}<{sma_slow:.2f})")

            if not exit_reasons:
                continue

            sell_qty = math.floor(sellable_qty)
            if sell_qty < 1:
                continue

            indicators = {
                "close": round(close, 4),
                "avg_price": round(avg_price, 4),
                "peak_price": round(peak_price, 4),
                "holding_days": holding_days,
                "min_holding_days": min_holding_days,
                "atr14": round(atr, 4) if atr is not None else None,
                "hard_stop": round(hard_stop, 4) if hard_stop is not None else None,
                "trailing_stop": round(trailing_stop, 4) if trailing_stop is not None else None,
                f"sma_{slow_ma}": round(sma_slow, 4) if sma_slow is not None else None,
                "regime": regime.regime,
            }
            intent = self.build_intent(
                symbol=sym,
                side="sell",
                qty=sell_qty,
                price=close,
                context=context,
                target_weight=0.0,
                rationale_summary=f"Swing exit {sym} (held {holding_days}d): " + ", ".join(exit_reasons),
                indicators=indicators,
                feeds_used=["market_data"],
                confidence=0.9 if hard_stop is not None and close < hard_stop else 0.8,
            )
            sell_intents.append(intent)
            exited_symbols.add(sym)
            projected_bp += sell_qty * close * (1.0 - buffer_rate)

        # 2) Entries
        total_equity = float(portfolio.total_equity_usd)
        if total_equity <= 0 or not regime.allow_new_entries:
            return sell_intents

        if use_vix_filter and context and context.vix is not None and float(context.vix) >= vix_max:
            return sell_intents

        active_held = {
            s.strip().upper()
            for s, pos in portfolio.positions.items()
            if float(pos.qty) > 0 and s.strip().upper() not in exited_symbols
        }
        available_slots = max(0, max_positions - len(active_held))
        if available_slots <= 0:
            return sell_intents

        top_picks_meta: dict[str, dict[str, Any]] = {}
        candidate_symbols: list[str] = list(universe)
        seen_candidates: set[str] = set(universe)

        if use_top_picks and context and context.top_picks:
            picks_list = context.top_picks.get(top_picks_horizon, [])
            if isinstance(picks_list, list):
                for item in picks_list:
                    if not isinstance(item, dict):
                        continue
                    sym = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
                    if not sym:
                        continue
                    passed_gate = bool(item.get("passed_gate", False))
                    try:
                        q_score = float(item.get("score") or 0.0)
                    except (TypeError, ValueError):
                        q_score = 0.0
                    if passed_gate and q_score >= min_quant_score:
                        top_picks_meta[sym] = item
                        if sym not in seen_candidates:
                            candidate_symbols.append(sym)
                            seen_candidates.add(sym)

        min_bars_required = max(fast_ma, slow_ma, breakout_lookback, atr_period + 1)
        passing_entries: list[dict[str, Any]] = []

        for sym in candidate_symbols:
            if sym in active_held or sym in exited_symbols:
                continue

            if use_earnings_blackout and context and context.earnings_by_ticker:
                ev = context.earnings_by_ticker.get(sym)
                if isinstance(ev, dict) and ev.get("daysAway") is not None:
                    try:
                        days_away = int(ev["daysAway"])
                        if 0 <= days_away <= earnings_blackout_days:
                            continue
                    except (TypeError, ValueError):
                        pass

            bars = bars_up_to(market_data.get(sym), as_of)
            if len(bars) < min_bars_required:
                continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            has_live = bool(context and (sym in context.live_quotes or sym in context.live_quote_details))
            if require_non_falling and has_live and metrics["change_pct"] is not None:
                if metrics["change_pct"] < max_intraday_drop:
                    continue

            close = float(metrics["price"] or bars[-1].close)
            if close <= 0:
                continue

            sma_fast = calc_sma(bars, fast_ma)
            sma_slow = calc_sma(bars, slow_ma)
            highest_high = calc_highest_high(bars, breakout_lookback)
            atr = calc_atr(bars, atr_period)
            if sma_fast is None or sma_slow is None or highest_high is None or atr is None:
                continue

            if not (sma_fast > sma_slow and close > sma_fast and close >= 0.99 * highest_high):
                continue

            feeds = ["market_data"]
            if has_live:
                feeds.append("live_quotes")
            if use_vix_filter and context and context.vix is not None:
                feeds.append("indices_summary")
            if use_earnings_blackout and context and context.earnings_by_ticker:
                feeds.append("earnings_calendar")

            tp_item = top_picks_meta.get(sym)
            quant_score = 0.0
            if tp_item is not None:
                feeds.append("top_picks")
                try:
                    quant_score = float(tp_item.get("score") or 0.0)
                except (TypeError, ValueError):
                    quant_score = 0.0

            smart_money_hit = False
            smart_money_holders = 0
            if use_smart_money_bonus and context and context.smart_money:
                sm_entry = context.smart_money.get(sym)
                if isinstance(sm_entry, dict) and sm_entry:
                    smart_money_hit = True
                    feeds.append("smart_money")
                    holder_count = sm_entry.get("holder_count")
                    if isinstance(holder_count, (int, float)) and not isinstance(holder_count, bool):
                        smart_money_holders = max(0, int(holder_count))
                    elif "etf_held_by" in sm_entry or "guru_held_by" in sm_entry:
                        etf_held = sm_entry.get("etf_held_by")
                        guru_held = sm_entry.get("guru_held_by")
                        smart_money_holders = (
                            (len(etf_held) if isinstance(etf_held, list) else 0)
                            + (len(guru_held) if isinstance(guru_held, list) else 0)
                        )
                    else:
                        held_by = sm_entry.get("heldBy")
                        if isinstance(held_by, list):
                            smart_money_holders = len(held_by)

            breakout_ratio = close / highest_high if highest_high > 0 else 1.0
            rank_score = quant_score + (5.0 if smart_money_hit else 0.0) + (breakout_ratio * 10.0)
            confidence = 0.72 + (0.08 if tp_item is not None else 0.0) + (0.10 if smart_money_hit else 0.0)

            passing_entries.append(
                {
                    "symbol": sym,
                    "close": close,
                    "sma_fast": sma_fast,
                    "sma_slow": sma_slow,
                    "highest_high": highest_high,
                    "atr": atr,
                    "quant_score": quant_score if tp_item is not None else None,
                    "smart_money_hit": smart_money_hit,
                    "smart_money_holders": smart_money_holders,
                    "rank_score": rank_score,
                    "confidence": min(0.98, confidence),
                    "feeds_used": feeds,
                }
            )

        passing_entries.sort(key=lambda item: item["rank_score"], reverse=True)

        buy_intents: list[OrderIntent] = []
        eff_pos_pct = position_size_pct * regime.size_multiplier
        target_usd = eff_pos_pct * total_equity

        for cand in passing_entries:
            if len(buy_intents) >= available_slots:
                break

            sym = cand["symbol"]
            close = cand["close"]
            qty_target = math.floor(target_usd / close)
            qty_cash_cap = math.floor(projected_bp / (close * (1.0 + buffer_rate)))
            qty = min(qty_target, qty_cash_cap)
            if qty < 1:
                continue
            notional = qty * close
            if notional < min_order_usd:
                continue

            projected_bp = max(0.0, projected_bp - notional * (1.0 + buffer_rate))
            indicators = {
                "close": round(close, 4),
                f"sma_{fast_ma}": round(cand["sma_fast"], 4),
                f"sma_{slow_ma}": round(cand["sma_slow"], 4),
                f"highest_high_{breakout_lookback}": round(cand["highest_high"], 4),
                f"atr_{atr_period}": round(cand["atr"], 4),
                "initial_stop": round(close - atr_stop_mult * cand["atr"], 4),
                "vix": context.vix if context else None,
                "regime": regime.regime,
                "quant_score": cand["quant_score"],
                "smart_money_bonus": cand["smart_money_hit"],
                "smart_money_holders": cand["smart_money_holders"],
            }
            rationale_parts = [
                f"Swing breakout {sym} [{regime.regime}]: SMA{fast_ma}({cand['sma_fast']:.2f})>SMA{slow_ma}({cand['sma_slow']:.2f})",
                f"close({close:.2f})>=99% HH{breakout_lookback}({cand['highest_high']:.2f})",
            ]
            if cand["quant_score"] is not None:
                rationale_parts.append(f"top_picks={cand['quant_score']:.1f}")

            intent = self.build_intent(
                symbol=sym,
                side="buy",
                qty=qty,
                price=close,
                context=context,
                target_weight=eff_pos_pct,
                rationale_summary=" | ".join(rationale_parts),
                indicators=indicators,
                feeds_used=cand["feeds_used"],
                confidence=cand["confidence"],
            )
            buy_intents.append(intent)

        return sell_intents + buy_intents
