"""ETF Dual Momentum strategy with dynamic lookback normalization and regime rotation."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.strategies.base import BaseStrategy, bars_up_to, calc_return_pct


class ETFDualMomentumStrategy(BaseStrategy):
    """Mid-term relative + absolute momentum across US ETFs with safe-asset rotation."""

    strategy_id = "etf_dual_momentum"
    display_name = "ETF Dual Momentum"
    description = (
        "Mid-term momentum allocation to top N US ETFs with safe-asset rotation "
        "in downtrends and high-volatility regimes."
    )
    default_params: dict[str, Any] = {
        "universe": ["SPY", "QQQ", "XLK", "SMH", "XLF", "XLI", "XLV", "XLE", "XLP", "XLU", "GLD"],
        "safe_asset": "SGOV",
        "top_n": 3,
        "eval_frequency": "monthly",
        "momentum_weights": {"63": 0.34, "126": 0.33, "252": 0.33},
        "abs_momentum_min_pct": 0.0,
        "use_etf_api_regime_filter": True,
        "use_etf_api_consensus": True,
        "use_etf_api_dynamic_universe": True,
        "etf_api_top_k": 15,
        "vix_risk_off_threshold": 28.0,
    }

    @staticmethod
    def _is_eval_due(
        as_of: str,
        eval_frequency: str,
        relevant_bars: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        strategy_symbols: set[str],
    ) -> tuple[bool, str]:
        # Bootstrap immediately when no strategy symbols are currently held.
        held_strategy_syms = [
            sym
            for sym, pos in portfolio.positions.items()
            if sym.strip().upper() in strategy_symbols and float(pos.qty) > 0
        ]
        if not held_strategy_syms:
            return True, "bootstrap"

        freq = str(eval_frequency or "weekly").strip().lower()
        all_dates = sorted(
            {b.date[:10] for bars in relevant_bars.values() for b in bars if b.date}
        )
        if not all_dates:
            return False, "no_bars"

        as_of_date = as_of[:10]
        prev_dates = [d for d in all_dates if d < as_of_date]
        if not prev_dates:
            return True, "initial_bar"

        prev_date_str = prev_dates[-1]
        try:
            d_cur = dt.date.fromisoformat(as_of_date)
            d_prev = dt.date.fromisoformat(prev_date_str)
        except ValueError:
            return True, "date_parse_fallback"

        if freq == "monthly":
            if (d_cur.year, d_cur.month) != (d_prev.year, d_prev.month):
                return True, "first_trading_bar_of_month"
            return False, "mid_month_hold"

        # Default: weekly (first trading bar of ISO week)
        if d_cur.isocalendar()[:2] != d_prev.isocalendar()[:2]:
            return True, "first_trading_bar_of_week"
        return False, "mid_week_hold"

    @staticmethod
    def _compute_dynamic_momentum(
        bars: list[OHLCVBar],
        raw_weights: dict[str, Any],
    ) -> tuple[float | None, dict[str, float], dict[str, float]]:
        """Filter lookbacks strictly < len(bars) and re-normalize active weights to 1.0."""
        if len(bars) < 2:
            return None, {}, {}

        parsed: list[tuple[int, float]] = []
        for k, w in raw_weights.items():
            try:
                lb = int(k)
                wt = float(w)
            except (TypeError, ValueError):
                continue
            if 1 <= lb < len(bars) and wt > 0:
                parsed.append((lb, wt))

        if not parsed:
            # Fallback to max available window when series is shorter than all configured windows.
            lb = len(bars) - 1
            ret = calc_return_pct(bars, lb)
            if ret is None:
                return None, {}, {}
            return ret, {str(lb): 1.0}, {f"ret_{lb}d_pct": round(ret, 4)}

        weight_sum = sum(wt for _, wt in parsed)
        if weight_sum <= 0:
            return None, {}, {}

        norm_weights: dict[str, float] = {}
        lookback_returns: dict[str, float] = {}
        score = 0.0
        for lb, wt in sorted(parsed, key=lambda item: item[0]):
            ret = calc_return_pct(bars, lb)
            if ret is None:
                continue
            nw = wt / weight_sum
            norm_weights[str(lb)] = round(nw, 4)
            lookback_returns[f"ret_{lb}d_pct"] = round(ret, 4)
            score += nw * ret

        if not norm_weights:
            return None, {}, {}
        return score, norm_weights, lookback_returns

    @staticmethod
    def _build_consensus_lookup(context: MarketContext | None) -> dict[str, dict[str, Any]]:
        if not context or not context.etf_rankings:
            return {}
        lookup: dict[str, dict[str, Any]] = {}
        for item in context.etf_rankings:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "").strip().upper()
            if not sym:
                raw_id = str(item.get("id") or "").strip().upper()
                if ":" in raw_id:
                    sym = raw_id.split(":", 1)[1]
                else:
                    sym = raw_id
            if sym:
                lookup[sym] = item
        return lookup

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        universe = [str(s).strip().upper() for s in (params.get("universe") or []) if str(s).strip()]
        if not universe:
            return []

        safe_asset = str(params.get("safe_asset") or "SGOV").strip().upper()
        top_n = max(1, int(params.get("top_n", 2)))
        eval_frequency = str(params.get("eval_frequency") or "weekly")
        raw_weights = dict(params.get("momentum_weights") or {"63": 0.34, "126": 0.33, "252": 0.33})
        abs_min_pct = float(params.get("abs_momentum_min_pct", 0.0))
        use_regime_filter = bool(params.get("use_etf_api_regime_filter", True))
        use_consensus = bool(params.get("use_etf_api_consensus", True))
        use_dynamic_universe = bool(params.get("use_etf_api_dynamic_universe", True))
        etf_api_top_k = max(1, int(params.get("etf_api_top_k", 15)))
        vix_threshold = float(params.get("vix_risk_off_threshold", 28.0))

        # Dynamically expand candidate universe with top-K etf-api consensus US ETFs
        effective_universe = list(universe)
        seen_u = set(effective_universe)
        dynamic_added: list[str] = []
        if use_dynamic_universe and context and context.etf_rankings:
            for item in context.etf_rankings[:etf_api_top_k]:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol") or item.get("ticker") or "").strip().upper()
                if not sym and item.get("id"):
                    raw_id = str(item["id"]).strip().upper()
                    sym = raw_id.split(":", 1)[1] if ":" in raw_id else raw_id
                if not sym or sym == safe_asset or sym in seen_u:
                    continue
                if market_data.get(sym):
                    effective_universe.append(sym)
                    seen_u.add(sym)
                    dynamic_added.append(sym)

        strategy_symbols = set(effective_universe) | {safe_asset, "TLT", "SGOV"}
        relevant_bars: dict[str, list[OHLCVBar]] = {
            sym: bars_up_to(market_data.get(sym), as_of)
            for sym in strategy_symbols
            if market_data.get(sym)
        }

        due, schedule_reason = self._is_eval_due(
            as_of=as_of,
            eval_frequency=eval_frequency,
            relevant_bars=relevant_bars,
            portfolio=portfolio,
            strategy_symbols=strategy_symbols,
        )
        if not due:
            return []

        total_equity = float(portfolio.total_equity_usd)
        if total_equity <= 0:
            return []

        # Resolve safe asset (primary SGOV -> fallback TLT if SGOV bars absent)
        resolved_safe: str | None = None
        for cand in (safe_asset, "TLT"):
            c_bars = relevant_bars.get(cand)
            if c_bars and c_bars[-1].close > 0:
                resolved_safe = cand
                break
            pos = portfolio.positions.get(cand)
            if pos and float(pos.current_price) > 0:
                resolved_safe = cand
                break

        feeds_used: list[str] = ["market_data"]
        consensus_lookup = self._build_consensus_lookup(context) if use_consensus else {}
        if consensus_lookup:
            feeds_used.append("etf_api")

        # Score universe symbols (static + dynamic etf-api consensus universe)
        scored: list[dict[str, Any]] = []
        for sym in effective_universe:
            bars = relevant_bars.get(sym) or []
            mom_score, active_weights, ret_map = self._compute_dynamic_momentum(bars, raw_weights)
            if mom_score is None:
                continue

            consensus_item = consensus_lookup.get(sym)
            consensus_score: float | None = None
            consensus_rank: int | None = None
            consensus_adj = 0.0
            if consensus_item:
                raw_cs = consensus_item.get("score")
                if raw_cs is not None:
                    try:
                        consensus_score = float(raw_cs)
                        # Bounded ranking tie-breaker in [-3, +3] without altering abs_momentum check.
                        norm_cs = consensus_score / 100.0 if consensus_score > 1.5 else consensus_score
                        consensus_adj = max(-3.0, min(3.0, (norm_cs - 0.5) * 6.0))
                    except (TypeError, ValueError):
                        consensus_score = None
                raw_rank = consensus_item.get("filteredRank") or consensus_item.get("globalRank")
                if raw_rank is not None:
                    try:
                        consensus_rank = int(raw_rank)
                    except (TypeError, ValueError):
                        consensus_rank = None

            scored.append(
                {
                    "symbol": sym,
                    "price": bars[-1].close,
                    "raw_momentum_pct": mom_score,
                    "ranking_score": mom_score + consensus_adj,
                    "active_weights": active_weights,
                    "returns": ret_map,
                    "consensus_score": consensus_score,
                    "consensus_rank": consensus_rank,
                }
            )

        if not scored:
            return []

        scored.sort(key=lambda x: x["ranking_score"], reverse=True)

        # Evaluate regime filter
        etf_regime = (context.etf_regime if context else {}) or {}
        market_regime = str(etf_regime.get("marketRegime") or "").strip().lower()
        high_vol = bool(etf_regime.get("highVolatility", False))
        vix_val = context.vix if context else None

        defensive_fraction = 0.0
        regime_reasons: list[str] = []
        if use_regime_filter:
            if etf_regime:
                feeds_used.append("etf_api")
            if vix_val is not None:
                feeds_used.append("indices_summary")

            is_bear = market_regime == "bear"
            is_vix_high = vix_val is not None and float(vix_val) >= vix_threshold
            if is_bear or is_vix_high:
                defensive_fraction = 1.0
                if is_bear:
                    regime_reasons.append("etf_regime=bear")
                if is_vix_high:
                    regime_reasons.append(f"vix={float(vix_val):.1f}>={vix_threshold:.1f}")
            elif high_vol:
                defensive_fraction = 0.5
                regime_reasons.append(f"regime={market_regime or 'unknown'}+highVolatility")

        risky_budget = max(0.0, 1.0 - defensive_fraction)
        target_weights: dict[str, float] = {}
        selected_info: dict[str, dict[str, Any]] = {}

        if risky_budget > 0.0:
            selected = scored[:top_n]
            slot_weight = risky_budget / float(len(selected))
            for item in selected:
                sym = item["symbol"]
                selected_info[sym] = item
                if item["raw_momentum_pct"] > abs_min_pct:
                    target_weights[sym] = target_weights.get(sym, 0.0) + slot_weight
                else:
                    if resolved_safe is not None:
                        target_weights[resolved_safe] = target_weights.get(resolved_safe, 0.0) + slot_weight
                    regime_reasons.append(
                        f"{sym}_abs_mom={item['raw_momentum_pct']:.2f}%<={abs_min_pct:.2f}%"
                    )

        if defensive_fraction > 0.0 and resolved_safe is not None:
            target_weights[resolved_safe] = target_weights.get(resolved_safe, 0.0) + defensive_fraction

        # Build current prices for all involved symbols
        price_map: dict[str, float] = {}
        for item in scored:
            price_map[item["symbol"]] = item["price"]
        if resolved_safe and resolved_safe not in price_map:
            s_bars = relevant_bars.get(resolved_safe)
            if s_bars:
                price_map[resolved_safe] = s_bars[-1].close
            elif resolved_safe in portfolio.positions:
                price_map[resolved_safe] = float(portfolio.positions[resolved_safe].current_price)

        for sym, pos in portfolio.positions.items():
            su = sym.strip().upper()
            if su in strategy_symbols and su not in price_map:
                if su in relevant_bars and relevant_bars[su]:
                    price_map[su] = relevant_bars[su][-1].close
                elif float(pos.current_price) > 0:
                    price_map[su] = float(pos.current_price)

        buffer_rate = 0.0020  # 20 bps fee + slippage sizing buffer
        min_order_usd = 25.0
        sell_intents: list[OrderIntent] = []
        buy_intents: list[OrderIntent] = []
        projected_bp = float(portfolio.buying_power_usd)

        eval_symbols = sorted(
            set(target_weights.keys())
            | {s.strip().upper() for s in portfolio.positions if s.strip().upper() in strategy_symbols}
        )

        score_by_sym = {item["symbol"]: item for item in scored}

        # 1) Sells first
        for sym in eval_symbols:
            pos = portfolio.positions.get(sym)
            if pos is None or float(pos.sellable_qty) <= 0:
                continue
            price = price_map.get(sym, 0.0)
            if price <= 0:
                continue

            cur_qty = float(pos.qty)
            sellable_qty = float(pos.sellable_qty)
            tw = float(target_weights.get(sym, 0.0))
            target_qty = math.floor((tw * total_equity) / price) if tw > 0 else 0
            sell_qty = min(sellable_qty, max(0.0, cur_qty - target_qty))
            if tw == 0.0 and sellable_qty >= 1.0:
                sell_qty = math.floor(sellable_qty)

            if sell_qty < 1.0:
                continue
            notional = sell_qty * price
            if notional < min_order_usd and tw > 0:
                continue

            info = score_by_sym.get(sym)
            cur_weight = (cur_qty * price) / total_equity
            indicators = {
                "schedule": schedule_reason,
                "current_weight": round(cur_weight, 4),
                "target_weight": round(tw, 4),
                "defensive_fraction": defensive_fraction,
                "market_regime": market_regime or "unknown",
                "high_volatility": high_vol,
                "vix": vix_val,
            }
            if info:
                indicators.update(
                    {
                        "momentum_score_pct": round(info["raw_momentum_pct"], 4),
                        "active_weights": info["active_weights"],
                        **info["returns"],
                    }
                )
            reason_parts = [f"DualMom {schedule_reason}: reduce/exit {sym} ({cur_weight:.1%} -> {tw:.1%})"]
            if regime_reasons:
                reason_parts.append("; ".join(dict.fromkeys(regime_reasons)))

            intent = self.build_intent(
                symbol=sym,
                side="sell",
                qty=sell_qty,
                price=price,
                context=context,
                target_weight=tw,
                drift_pct=(cur_weight - tw) * 100.0,
                rationale_summary=" | ".join(reason_parts),
                indicators=indicators,
                feeds_used=feeds_used,
                confidence=0.8 if tw == 0.0 else 0.7,
            )
            sell_intents.append(intent)
            projected_bp += notional * (1.0 - buffer_rate)

        # 2) Buys second (highest target weight first)
        buy_candidates = sorted(
            target_weights.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        for sym, tw in buy_candidates:
            if tw <= 0:
                continue
            price = price_map.get(sym, 0.0)
            if price <= 0:
                continue

            pos = portfolio.positions.get(sym)
            cur_qty = float(pos.qty) if pos else 0.0
            cur_val = cur_qty * price
            target_val = tw * total_equity
            deficit = target_val - cur_val
            if deficit < min_order_usd:
                continue

            affordable_usd = min(deficit, projected_bp)
            buy_qty = math.floor(affordable_usd / (price * (1.0 + buffer_rate)))
            if buy_qty < 1:
                continue
            notional = buy_qty * price
            if notional < min_order_usd:
                continue

            projected_bp = max(0.0, projected_bp - notional * (1.0 + buffer_rate))
            cur_weight = cur_val / total_equity
            info = score_by_sym.get(sym)
            indicators: dict[str, Any] = {
                "schedule": schedule_reason,
                "current_weight": round(cur_weight, 4),
                "target_weight": round(tw, 4),
                "defensive_fraction": defensive_fraction,
                "safe_asset_resolved": resolved_safe,
                "market_regime": market_regime or "unknown",
                "high_volatility": high_vol,
                "vix": vix_val,
            }
            if info:
                indicators.update(
                    {
                        "momentum_score_pct": round(info["raw_momentum_pct"], 4),
                        "ranking_score": round(info["ranking_score"], 4),
                        "active_weights": info["active_weights"],
                        "consensus_score": info["consensus_score"],
                        "consensus_rank": info["consensus_rank"],
                        **info["returns"],
                    }
                )

            if sym == resolved_safe and defensive_fraction > 0:
                summary = (
                    f"DualMom {schedule_reason}: rotate to safe asset {sym} "
                    f"({cur_weight:.1%} -> {tw:.1%}) | "
                    + (", ".join(dict.fromkeys(regime_reasons)) or "defensive rotation")
                )
            elif info:
                summary = (
                    f"DualMom {schedule_reason}: allocate {sym} ({cur_weight:.1%} -> {tw:.1%}, "
                    f"mom={info['raw_momentum_pct']:.2f}%)"
                )
            else:
                summary = f"DualMom {schedule_reason}: allocate safe asset {sym} ({cur_weight:.1%} -> {tw:.1%})"

            intent = self.build_intent(
                symbol=sym,
                side="buy",
                qty=buy_qty,
                price=price,
                context=context,
                target_weight=tw,
                drift_pct=(cur_weight - tw) * 100.0,
                rationale_summary=summary,
                indicators=indicators,
                feeds_used=feeds_used,
                confidence=0.85 if sym != resolved_safe else 0.75,
            )
            buy_intents.append(intent)

        return sell_intents + buy_intents
