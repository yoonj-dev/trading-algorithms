"""ETF Dual Momentum strategy (v3.1 — Annualized Comparability, Underlying Dedup, Emergency Risk-Off & Ownership Safety)."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

from trading_algorithms.data_quality import is_feed_fresh
from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import evaluate_market_regime
from trading_algorithms.strategies.base import BaseStrategy, bars_up_to, calc_return_pct
from trading_algorithms.universe import get_underlying_group


class ETFDualMomentumStrategy(BaseStrategy):
    """Mid-term relative + absolute momentum across US ETFs with safe-asset rotation."""

    strategy_id = "etf_dual_momentum"
    display_name = "ETF Dual Momentum (v3.1)"
    holding_horizon = "monthly_rotation"
    overnight_hold_policy = "hold_overnight_with_emergency_risk_off"
    description = (
        "Mid-term annualized total-return momentum allocation to top N US ETFs with "
        "underlying-group deduplication, feed freshness validation, and separate emergency risk reduction."
    )
    default_params: dict[str, Any] = {
        "universe": ["SPY", "QQQ", "XLK", "SMH", "XLF", "XLI", "XLV", "XLE", "XLP", "XLU", "GLD"],
        "safe_asset": "SGOV",
        "park_in_safe_asset": False,
        "top_n": 3,
        "eval_frequency": "monthly",
        "momentum_weights": {"63": 0.34, "126": 0.33, "252": 0.33},
        "min_history_bars": 63,
        "annualize_momentum": True,
        "max_per_underlying_group": 1,
        "abs_momentum_min_pct": 0.0,
        "score_hysteresis_pct": 0.0,
        "rebalance_drift_threshold_pct": 0.0,
        "trend_sma_period": 0,
        "use_etf_api_regime_filter": True,
        "use_etf_api_consensus": True,
        "use_etf_api_dynamic_universe": True,
        "etf_api_top_k": 15,
        "vix_risk_off_threshold": 28.0,
        "enable_emergency_risk_reduction": True,
        "emergency_on_crisis_only_in_bear": True,
        "enforce_feed_freshness": True,
        "max_feed_age_hours": 48.0,
        "capital_allocation_pct": 1.0,
        "enforce_position_ownership": True,
        "use_unsettled_sell_proceeds": False,
    }

    @staticmethod
    def _valid_price(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        return num if (math.isfinite(num) and num > 0.0) else None

    @staticmethod
    def _annualize_return_pct(ret_pct: float, lookback_days: int) -> float:
        """Convert a period return (%) over `lookback_days` trading days to an annualized rate (%)."""
        if not math.isfinite(ret_pct):
            return 0.0
        if lookback_days <= 0:
            return max(-100.0, min(500.0, ret_pct))
        gross = 1.0 + (ret_pct / 100.0)
        if gross <= 0.0:
            return -100.0
        try:
            ann = (gross ** (252.0 / float(lookback_days))) - 1.0
        except OverflowError:
            return 500.0
        if not math.isfinite(ann):
            return 500.0 if ann > 0 else -100.0
        return max(-100.0, min(500.0, ann * 100.0))

    @staticmethod
    def _is_eval_due(
        as_of: str,
        eval_frequency: str,
        relevant_bars: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        strategy_symbols: set[str],
        owned_symbols: set[str] | None = None,
    ) -> tuple[bool, str]:
        # Bootstrap immediately when no owned strategy symbols are currently held.
        held_strategy_syms = [
            sym
            for sym, pos in portfolio.positions.items()
            if sym.strip().upper() in strategy_symbols
            and float(pos.qty) > 0
            and (owned_symbols is None or sym.strip().upper() in owned_symbols)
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

        if freq == "biweekly":
            cur_iso = d_cur.isocalendar()
            prev_iso = d_prev.isocalendar()
            if cur_iso[:2] != prev_iso[:2] and (cur_iso[1] % 2 == 1):
                return True, "first_trading_bar_of_biweek"
            return False, "mid_biweek_hold"

        # Default: weekly (first trading bar of ISO week)
        if d_cur.isocalendar()[:2] != d_prev.isocalendar()[:2]:
            return True, "first_trading_bar_of_week"
        return False, "mid_week_hold"

    @classmethod
    def _compute_dynamic_momentum(
        cls,
        bars: list[OHLCVBar],
        raw_weights: dict[str, Any],
        *,
        min_history_bars: int = 63,
        annualize: bool = True,
        dividend_yield_pct: float = 0.0,
    ) -> tuple[float | None, dict[str, float], dict[str, float]]:
        """Compute comparable annualized total-return momentum across lookbacks.

        Rejects newly listed ETFs shorter than `min_history_bars` so short-history ETFs are not
        unfairly compared against long-history ETFs.
        """
        bars = [b for b in bars if math.isfinite(b.close) and b.close > 0]
        if len(bars) < max(2, min_history_bars):
            return None, {}, {}

        div_y = float(dividend_yield_pct)
        if not math.isfinite(div_y):
            div_y = 0.0

        parsed: list[tuple[int, float]] = []
        for k, w in raw_weights.items():
            try:
                lb = int(k)
                wt = float(w)
            except (TypeError, ValueError):
                continue
            if 1 <= lb < len(bars) and math.isfinite(wt) and wt > 0:
                parsed.append((lb, wt))

        if not parsed:
            lb = len(bars) - 1
            ret = calc_return_pct(bars, lb)
            if ret is None or not math.isfinite(ret):
                return None, {}, {}
            eff_ret = cls._annualize_return_pct(ret, lb) if annualize else ret
            if not math.isfinite(eff_ret):
                return None, {}, {}
            eff_ret += max(0.0, div_y)
            if not math.isfinite(eff_ret):
                return None, {}, {}
            return eff_ret, {str(lb): 1.0}, {f"ret_{lb}d_pct": round(ret, 4)}

        weight_sum = sum(wt for _, wt in parsed)
        if not math.isfinite(weight_sum) or weight_sum <= 0:
            return None, {}, {}

        norm_weights: dict[str, float] = {}
        lookback_returns: dict[str, float] = {}
        score = 0.0
        for lb, wt in sorted(parsed, key=lambda item: item[0]):
            ret = calc_return_pct(bars, lb)
            if ret is None or not math.isfinite(ret):
                continue
            nw = wt / weight_sum
            comp_ret = cls._annualize_return_pct(ret, lb) if annualize else ret
            if not (math.isfinite(nw) and math.isfinite(comp_ret)):
                continue
            norm_weights[str(lb)] = round(nw, 4)
            lookback_returns[f"ret_{lb}d_pct"] = round(ret, 4)
            score += nw * comp_ret

        if not norm_weights or not math.isfinite(score):
            return None, {}, {}
        score += max(0.0, div_y)
        if not math.isfinite(score):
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
        raw_top_n = params.get("top_n", 3)
        top_n = 0 if (raw_top_n is None or int(raw_top_n) <= 0) else max(1, int(raw_top_n))
        eval_frequency = str(params.get("eval_frequency") or "monthly")
        raw_weights = dict(params.get("momentum_weights") or {"63": 0.34, "126": 0.33, "252": 0.33})
        min_history_bars = max(2, int(params.get("min_history_bars", 63)))
        annualize_momentum = bool(params.get("annualize_momentum", True))
        max_per_group = max(1, int(params.get("max_per_underlying_group", 1)))
        abs_min_pct = float(params.get("abs_momentum_min_pct", 0.0))
        score_hyst_pct = max(0.0, float(params.get("score_hysteresis_pct", 0.0)))
        drift_tol = max(0.0, float(params.get("rebalance_drift_threshold_pct", 0.0)) / 100.0)
        trend_sma_period = max(0, int(params.get("trend_sma_period", 0)))
        use_regime_filter = bool(params.get("use_etf_api_regime_filter", True))
        use_consensus = bool(params.get("use_etf_api_consensus", True))
        use_dynamic_universe = bool(params.get("use_etf_api_dynamic_universe", True))
        etf_api_top_k = max(1, int(params.get("etf_api_top_k", 15)))
        vix_threshold = float(params.get("vix_risk_off_threshold", 28.0))
        enable_emergency = bool(params.get("enable_emergency_risk_reduction", True))
        enforce_freshness = bool(params.get("enforce_feed_freshness", True))
        max_feed_age_hours = float(params.get("max_feed_age_hours", 48.0))
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        # Check ETF on Tap feed freshness before consuming rankings/regime
        etf_api_fresh = True
        if enforce_freshness and context and context.statuses:
            etf_api_fresh = is_feed_fresh(context, "etf_api", max_age_hours=max_feed_age_hours)[0]

        # Dynamically expand candidate universe with top-K fresh etf-api consensus US ETFs
        effective_universe = list(universe)
        seen_u = set(effective_universe)
        if use_dynamic_universe and etf_api_fresh and context and context.etf_rankings:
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

        strategy_symbols = set(effective_universe) | {safe_asset, "TLT", "SGOV"}
        relevant_bars: dict[str, list[OHLCVBar]] = {}
        for sym in strategy_symbols:
            if market_data.get(sym):
                clean_bars = [
                    b
                    for b in bars_up_to(market_data.get(sym), as_of)
                    if math.isfinite(b.close) and b.close > 0
                ]
                if clean_bars:
                    relevant_bars[sym] = clean_bars

        owned_symbols = {
            s.strip().upper()
            for s, pos in portfolio.positions.items()
            if math.isfinite(float(pos.qty))
            and float(pos.qty) > 0
            and self.is_owned_by_strategy(pos.owner_strategy_id, context=context)
        }

        # Evaluate regime / emergency risk-reduction condition
        etf_regime = ((context.etf_regime if (context and etf_api_fresh) else {}) or {})
        market_regime_str = str(etf_regime.get("marketRegime") or "").strip().lower()
        high_vol = bool(etf_regime.get("highVolatility", False))
        raw_vix = context.vix if context else None
        vix_val = float(raw_vix) if (raw_vix is not None and math.isfinite(float(raw_vix))) else None
        live_regime = evaluate_market_regime(as_of, market_data, context)

        is_bear = market_regime_str == "bear"
        is_vix_high = vix_val is not None and vix_val >= vix_threshold
        crisis_bear_only = bool(params.get("emergency_on_crisis_only_in_bear", True))
        is_crisis = (
            live_regime.regime == "CRISIS_HALT"
            and (not crisis_bear_only or live_regime.structural_trend == "BEAR" or is_vix_high)
        )
        emergency_triggered = bool(enable_emergency and (is_bear or is_vix_high or is_crisis))

        due, schedule_reason = self._is_eval_due(
            as_of=as_of,
            eval_frequency=eval_frequency,
            relevant_bars=relevant_bars,
            portfolio=portfolio,
            strategy_symbols=strategy_symbols,
            owned_symbols=owned_symbols,
        )

        # Separate scheduled rebalancing vs mid-period emergency risk reduction
        emergency_only = False
        if not due:
            if emergency_triggered:
                emergency_only = True
                schedule_reason = "emergency_risk_reduction"
            else:
                return []

        allocated_equity = self.strategy_allocated_equity(portfolio)
        if not math.isfinite(allocated_equity) or allocated_equity <= 0:
            return []

        # Resolve safe asset (OPTIONAL, OFF by default: Meritz foreign-currency RP is broker-domain)
        park_safe = bool(params.get("park_in_safe_asset", False))
        resolved_safe: str | None = None
        if park_safe:
            for cand in (safe_asset, "TLT"):
                c_bars = relevant_bars.get(cand)
                if c_bars and self._valid_price(c_bars[-1].close) is not None:
                    resolved_safe = cand
                    break
                pos = portfolio.positions.get(cand)
                if pos and self._valid_price(pos.current_price) is not None:
                    resolved_safe = cand
                    break

        feeds_used: list[str] = ["market_data"]
        consensus_lookup = self._build_consensus_lookup(context) if (use_consensus and etf_api_fresh) else {}
        if consensus_lookup:
            feeds_used.append("etf_api")

        # Enforce min_history_bars whenever established ETFs exist in the universe;
        # gracefully fall back to available length only if ALL universe ETFs are shorter (short-window backtests).
        has_established = any(len(relevant_bars.get(s) or []) >= min_history_bars for s in effective_universe)
        eff_min_history = min_history_bars if has_established else 2

        # Score universe symbols with annualized total-return comparability
        scored: list[dict[str, Any]] = []
        for sym in effective_universe:
            bars = relevant_bars.get(sym) or []
            consensus_item = consensus_lookup.get(sym)
            div_yield_pct = 0.0
            if consensus_item and consensus_item.get("dividendYield") is not None:
                try:
                    raw_dy = float(consensus_item["dividendYield"])
                    if math.isfinite(raw_dy):
                        # Support either decimal (0.035) or percent (3.5)
                        div_yield_pct = raw_dy * 100.0 if 0.0 < raw_dy < 0.25 else max(0.0, min(15.0, raw_dy))
                except (TypeError, ValueError):
                    div_yield_pct = 0.0

            mom_score, active_weights, ret_map = self._compute_dynamic_momentum(
                bars,
                raw_weights,
                min_history_bars=eff_min_history,
                annualize=annualize_momentum,
                dividend_yield_pct=div_yield_pct,
            )
            if mom_score is None or not math.isfinite(mom_score):
                continue

            consensus_score: float | None = None
            consensus_rank: int | None = None
            consensus_adj = 0.0
            if consensus_item:
                raw_cs = consensus_item.get("score")
                if raw_cs is not None:
                    try:
                        cs_num = float(raw_cs)
                        if math.isfinite(cs_num):
                            consensus_score = cs_num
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

            live_px = (context.live_quotes or {}).get(sym) if context else None
            px = self._valid_price(live_px)
            if px is None and bars:
                px = self._valid_price(bars[-1].close)
            if px is None:
                continue
            trend_ok = True
            if trend_sma_period > 0 and len(bars) >= trend_sma_period:
                sma_closes = [b.close for b in bars[-trend_sma_period:] if math.isfinite(b.close) and b.close > 0]
                if len(sma_closes) == trend_sma_period:
                    sma_val = sum(sma_closes) / float(trend_sma_period)
                    if math.isfinite(sma_val):
                        trend_ok = px >= sma_val
            hyst_bonus = score_hyst_pct if sym in owned_symbols else 0.0
            ranking_score = mom_score + consensus_adj + hyst_bonus
            if not math.isfinite(ranking_score):
                continue
            scored.append(
                {
                    "symbol": sym,
                    "underlying_group": get_underlying_group(sym),
                    "price": px,
                    "raw_momentum_pct": mom_score,
                    "dividend_yield_pct": round(div_yield_pct, 3),
                    "ranking_score": ranking_score,
                    "trend_ok": trend_ok,
                    "active_weights": active_weights,
                    "returns": ret_map,
                    "consensus_score": consensus_score,
                    "consensus_rank": consensus_rank,
                }
            )

        if not scored and not emergency_only:
            return []

        scored.sort(key=lambda x: x["ranking_score"], reverse=True)

        defensive_fraction = 0.0
        regime_reasons: list[str] = []
        if use_regime_filter or emergency_only:
            if etf_regime:
                feeds_used.append("etf_api")
            if vix_val is not None:
                feeds_used.append("indices_summary")

            if is_bear or is_vix_high or is_crisis:
                defensive_fraction = 1.0
                if is_bear:
                    regime_reasons.append("etf_regime=bear")
                if is_vix_high:
                    regime_reasons.append(f"vix={float(vix_val):.1f}>={vix_threshold:.1f}")
                if is_crisis:
                    regime_reasons.append("regime=CRISIS_HALT")
            elif high_vol:
                defensive_fraction = 0.5
                regime_reasons.append(f"regime={market_regime_str or 'unknown'}+highVolatility")

        risky_budget = 0.0 if emergency_only else max(0.0, 1.0 - defensive_fraction)
        target_weights: dict[str, float] = {}
        selected_info: dict[str, dict[str, Any]] = {}

        if risky_budget > 0.0:
            # Select top_n while enforcing max_per_underlying_group to prevent duplicate underlying exposure
            selected: list[dict[str, Any]] = []
            group_counts: dict[str, int] = {}
            for item in scored:
                grp = item["underlying_group"]
                if group_counts.get(grp, 0) >= max_per_group:
                    continue
                selected.append(item)
                group_counts[grp] = group_counts.get(grp, 0) + 1
                if top_n > 0 and len(selected) >= top_n:
                    break

            if selected:
                slot_weight = risky_budget / float(len(selected))
                for item in selected:
                    sym = item["symbol"]
                    selected_info[sym] = item
                    if item["raw_momentum_pct"] > abs_min_pct and item.get("trend_ok", True):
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
        price_map: dict[str, float] = {item["symbol"]: item["price"] for item in scored}
        if resolved_safe and resolved_safe not in price_map:
            live_s = self._valid_price((context.live_quotes or {}).get(resolved_safe) if context else None)
            if live_s is not None:
                price_map[resolved_safe] = live_s
            else:
                s_bars = relevant_bars.get(resolved_safe)
                s_bar_px = self._valid_price(s_bars[-1].close) if s_bars else None
                if s_bar_px is not None:
                    price_map[resolved_safe] = s_bar_px
                elif resolved_safe in portfolio.positions:
                    pos_px = self._valid_price(portfolio.positions[resolved_safe].current_price)
                    if pos_px is not None:
                        price_map[resolved_safe] = pos_px

        for sym, pos in portfolio.positions.items():
            su = sym.strip().upper()
            if su in strategy_symbols and su not in price_map:
                live_p = self._valid_price((context.live_quotes or {}).get(su) if context else None)
                if live_p is not None:
                    price_map[su] = live_p
                elif su in relevant_bars and relevant_bars[su]:
                    b_px = self._valid_price(relevant_bars[su][-1].close)
                    if b_px is not None:
                        price_map[su] = b_px
                else:
                    pos_px = self._valid_price(pos.current_price)
                    if pos_px is not None:
                        price_map[su] = pos_px

        buffer_rate = 0.0020
        min_order_usd = 25.0
        sell_intents: list[OrderIntent] = []
        buy_intents: list[OrderIntent] = []
        # Never pre-credit unsettled sell proceeds
        raw_bp = self.effective_buying_power(portfolio)
        projected_bp = raw_bp if math.isfinite(raw_bp) else 0.0

        eval_symbols = sorted(
            set(target_weights.keys())
            | {s for s in owned_symbols if s in strategy_symbols}
        )
        score_by_sym = {item["symbol"]: item for item in scored}

        # 1) Sells first (strictly owned positions only)
        for sym in eval_symbols:
            pos = portfolio.positions.get(sym)
            if pos is None:
                continue
            cur_qty = float(pos.qty)
            sellable_qty = float(pos.sellable_qty)
            if not (math.isfinite(cur_qty) and math.isfinite(sellable_qty) and sellable_qty > 0):
                continue
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            if self.has_pending_order_for(portfolio, sym, side="sell"):
                continue
            price = price_map.get(sym, 0.0)
            if not math.isfinite(price) or price <= 0:
                continue

            tw = float(target_weights.get(sym, 0.0))
            if not math.isfinite(tw) or tw < 0.0:
                continue
            cur_val = cur_qty * price
            if not math.isfinite(cur_val):
                continue
            cur_weight = cur_val / allocated_equity
            if not math.isfinite(cur_weight):
                continue
            if tw > 0.0 and drift_tol > 0.0 and abs(cur_weight - tw) < drift_tol:
                continue
            if tw > 0:
                target_ratio = (tw * allocated_equity) / price
                if not math.isfinite(target_ratio):
                    continue
                target_qty = math.floor(target_ratio)
            else:
                target_qty = 0
            sell_qty = min(sellable_qty, max(0.0, cur_qty - target_qty))
            if tw == 0.0 and sellable_qty >= 1.0:
                sell_qty = math.floor(sellable_qty)

            if not math.isfinite(sell_qty) or sell_qty < 1.0:
                continue
            notional = sell_qty * price
            if not math.isfinite(notional):
                continue
            if notional < min_order_usd and tw > 0:
                continue

            info = score_by_sym.get(sym)
            cur_weight = (cur_qty * price) / allocated_equity
            indicators: dict[str, Any] = {
                "schedule": schedule_reason,
                "emergency_risk_reduction": emergency_only,
                "current_weight": round(cur_weight, 4),
                "target_weight": round(tw, 4),
                "defensive_fraction": defensive_fraction,
                "market_regime": market_regime_str or "unknown",
                "high_volatility": high_vol,
                "vix": vix_val,
                "etf_api_fresh": etf_api_fresh,
                "underlying_group": get_underlying_group(sym),
            }
            if info:
                indicators.update(
                    {
                        "momentum_score_pct": round(info["raw_momentum_pct"], 4),
                        "dividend_yield_pct": info["dividend_yield_pct"],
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
                confidence=0.85 if (emergency_only or tw == 0.0) else 0.7,
            )
            intent.is_risk_reducing = True
            sell_intents.append(intent)

        # 2) Buys second (blocked if disabled, emergency-only, risk-halted, or session closed)
        if emergency_only or not bool(params.get("enabled", True)):
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context) or not self.session_allows_entry(context):
            return sell_intents
        if not self.market_data_allows_entry(context):
            return sell_intents

        buy_candidates = sorted(
            target_weights.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        for sym, tw in buy_candidates:
            if not math.isfinite(tw) or tw <= 0 or self.has_pending_order_for(portfolio, sym):
                continue
            price = price_map.get(sym, 0.0)
            if not math.isfinite(price) or price <= 0:
                continue

            pos = portfolio.positions.get(sym)
            raw_cur_qty = float(pos.qty) if (pos and self.is_owned_by_strategy(pos.owner_strategy_id, context=context)) else 0.0
            if not math.isfinite(raw_cur_qty) or raw_cur_qty < 0.0:
                continue
            cur_qty = raw_cur_qty
            cur_val = cur_qty * price
            if not math.isfinite(cur_val):
                continue
            cur_weight = cur_val / allocated_equity
            if not math.isfinite(cur_weight):
                continue
            if cur_qty > 0 and drift_tol > 0.0 and abs(tw - cur_weight) < drift_tol:
                continue
            target_val = tw * allocated_equity
            deficit = target_val - cur_val
            if not math.isfinite(deficit) or deficit < min_order_usd:
                continue

            affordable_usd = min(deficit, projected_bp)
            denom = price * (1.0 + buffer_rate)
            if not (math.isfinite(affordable_usd) and math.isfinite(denom) and denom > 0):
                continue
            buy_ratio = affordable_usd / denom
            if not math.isfinite(buy_ratio) or buy_ratio <= 0:
                continue
            buy_qty = math.floor(buy_ratio)
            if buy_qty < 1:
                continue
            notional = buy_qty * price
            if not math.isfinite(notional) or notional < min_order_usd:
                continue

            projected_bp = max(0.0, projected_bp - notional * (1.0 + buffer_rate))
            cur_weight = cur_val / allocated_equity
            info = score_by_sym.get(sym)
            indicators = {
                "schedule": schedule_reason,
                "current_weight": round(cur_weight, 4),
                "target_weight": round(tw, 4),
                "defensive_fraction": defensive_fraction,
                "safe_asset_resolved": resolved_safe,
                "market_regime": market_regime_str or "unknown",
                "high_volatility": high_vol,
                "vix": vix_val,
                "etf_api_fresh": etf_api_fresh,
                "underlying_group": get_underlying_group(sym),
                "is_cash_parking": bool(sym == resolved_safe and sym not in effective_universe),
                "is_investment_selection": bool(sym in effective_universe),
            }
            if info:
                indicators.update(
                    {
                        "momentum_score_pct": round(info["raw_momentum_pct"], 4),
                        "dividend_yield_pct": info["dividend_yield_pct"],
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
                    f"ann_mom={info['raw_momentum_pct']:.2f}%)"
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
