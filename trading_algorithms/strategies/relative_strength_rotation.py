"""Relative Strength Rotation strategy (`relative_strength_rotation`).

Concentrates into the top 3~5 market leaders using multi-horizon (5/10/20/60d) relative strength
vs SPY, sector momentum, proximity to highs, volume surge, and auxiliary quant/earnings revisions.
Applies entry-rank vs exit-rank hysteresis plus volatility/cost hurdle to avoid churn (3~20d hold).
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.data_quality import effective_quant_pick_score, evaluate_why_catalyst
from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_atr,
    calc_highest_high,
    calc_return_pct,
    calc_sma,
    count_trading_days_since,
    record_diagnostic,
)
from trading_algorithms.universe import (
    CROSS_SECTOR_LIQUID_SEED,
    get_gics_sector,
    get_sub_industry,
    is_secondary_dual_class,
)


class RelativeStrengthRotationStrategy(BaseStrategy):
    """Concentrated top-leader relative strength rotation with rank hysteresis (3~20d)."""

    strategy_id = "relative_strength_rotation"
    display_name = "주도주 집중 로테이션"
    holding_horizon = "leader_rotation_3_20d"
    overnight_hold_policy = "hold_overnight_with_trend_stop"
    description = (
        "Concentrates into top 3~5 market leaders across 5/10/20/60d RS vs SPY, sector momentum, "
        "high proximity, volume expansion, and rank hysteresis to prevent churn."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "capital_allocation_pct": 0.15,
        "universe": list(CROSS_SECTOR_LIQUID_SEED),
        "entry_top_n": 4,
        "exit_rank_threshold": 8,  # Hysteresis: enter top 4, only rotate out if rank > 8
        "min_rotation_score_delta": 6.0,  # Cost/vol-aware hurdle before swapping leaders
        "min_holding_days": 3,
        "max_holding_days": 20,
        "min_rs_score": 45.0,
        "hard_stop_pct": 6.5,
        "atr_stop_mult": 2.0,
        "enable_trailing_stop": False,
        "trailing_activate_pct": 5.0,
        "trailing_stop_pct": 3.5,
        "market_trend_sma_period": 0,
        "vix_max_entry": 99.0,
        "require_above_sma50": False,
        "min_slot_usd": 800.0,
        "use_quant_bonus": True,
        "use_why_catalyst_bonus": True,
        "avoid_why_negative_catalyst": True,
        "expand_universe_from_feeds": True,
        "max_feed_universe_additions": 12,
        "enforce_position_ownership": True,
        "use_unsettled_sell_proceeds": False,
        "allow_deposit_topup": True,
        "topup_min_deficit_ratio": 0.40,
        "max_positions_per_sub_industry": 2,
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
    def _finite_float(val: Any, default: float = 0.0) -> float:
        if val is None or isinstance(val, bool):
            return default
        try:
            num = float(val)
        except (TypeError, ValueError):
            return default
        return num if math.isfinite(num) else default

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        universe = [
            str(s).strip().upper()
            for s in (params.get("universe") or CROSS_SECTOR_LIQUID_SEED)
            if str(s).strip() and not is_secondary_dual_class(str(s).strip().upper())
        ]
        raw_entry_top_n = params.get("entry_top_n", 4)
        unbounded_top_n = raw_entry_top_n is None or int(raw_entry_top_n) <= 0
        entry_top_n = 0 if unbounded_top_n else max(1, min(50, int(raw_entry_top_n)))
        exit_rank_th = (
            max(6, int(params.get("exit_rank_threshold", 12)))
            if unbounded_top_n
            else max(entry_top_n + 1, int(params.get("exit_rank_threshold", 8)))
        )
        min_delta = max(0.0, float(params.get("min_rotation_score_delta", 6.0)))
        min_hold = max(0, int(params.get("min_holding_days", 3)))
        max_hold = max(min_hold + 1, int(params.get("max_holding_days", 20)))
        min_rs_score = float(params.get("min_rs_score", 45.0))
        hard_stop_pct = max(1.0, float(params.get("hard_stop_pct", 6.5)))
        atr_stop_mult = float(params.get("atr_stop_mult", 2.0))
        enable_trail = bool(params.get("enable_trailing_stop", False))
        trail_act_pct = max(0.0, float(params.get("trailing_activate_pct", 5.0))) if enable_trail else 0.0
        trail_stop_pct = max(0.0, float(params.get("trailing_stop_pct", 3.5))) if enable_trail else 0.0
        mkt_sma_period = max(0, int(params.get("market_trend_sma_period", 0)))
        vix_max_entry = float(params.get("vix_max_entry", 99.0))
        req_above_sma50 = bool(params.get("require_above_sma50", False))
        min_slot_usd = max(0.0, float(params.get("min_slot_usd", 800.0)))
        use_quant = bool(params.get("use_quant_bonus", True))
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        regime = evaluate_market_regime(as_of, market_data, context)
        spy_bars = [
            b
            for b in bars_up_to(market_data.get("SPY"), as_of)
            if math.isfinite(b.close) and b.close > 0
        ]
        spy_rets = {lb: self._finite_float(calc_return_pct(spy_bars, lb), 0.0) for lb in (5, 10, 20, 60)}
        market_trend_ok = True
        if mkt_sma_period > 0 and len(spy_bars) >= mkt_sma_period:
            spy_sma = calc_sma(spy_bars, mkt_sma_period)
            if spy_sma is not None and math.isfinite(spy_sma) and spy_bars[-1].close < spy_sma:
                market_trend_ok = False
        if context and context.vix is not None:
            vix_val = float(context.vix)
            if math.isfinite(vix_val) and vix_val >= vix_max_entry:
                market_trend_ok = False

        # Quant bonus lookup + optional dynamic universe expansion from top_picks & why-stock
        use_why_bonus = bool(params.get("use_why_catalyst_bonus", True))
        avoid_why_neg = bool(params.get("avoid_why_negative_catalyst", True))
        expand_from_feeds = bool(params.get("expand_universe_from_feeds", True))
        max_feed_add = max(0, int(params.get("max_feed_universe_additions", 12)))

        quant_scores: dict[str, float] = {}
        if use_quant and context and context.top_picks:
            for hz in ("short_term", "mid_term", "overall"):
                for item in context.top_picks.get(hz, []) or []:
                    if not isinstance(item, dict):
                        continue
                    ok, eff_sc = effective_quant_pick_score(item, 78.0)
                    if ok:
                        t = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
                        if t and eff_sc > quant_scores.get(t, 0.0):
                            quant_scores[t] = eff_sc

        if expand_from_feeds and use_quant and context and max_feed_add > 0:
            seen_u = set(universe)
            feed_extras: list[tuple[float, str]] = []
            for t, sc in quant_scores.items():
                if t not in seen_u and not is_secondary_dual_class(t) and sc >= 85.0 and len(market_data.get(t) or []) >= 22:
                    feed_extras.append((sc, t))
            for t, w_item in (context.why_stock_by_ticker or {}).items():
                tu = str(t).strip().upper()
                if tu not in seen_u and not is_secondary_dual_class(tu) and isinstance(w_item, dict) and len(market_data.get(tu) or []) >= 22:
                    wi = evaluate_why_catalyst(context, tu)
                    if wi["is_positive_catalyst"]:
                        feed_extras.append((80.0 + min(20.0, wi["trigger_score"] / 20.0), tu))
            for _sc, tu in sorted(feed_extras, reverse=True)[:max_feed_add]:
                if tu not in seen_u:
                    universe.append(tu)
                    seen_u.add(tu)

        # Rank all universe candidates
        ranked: list[dict[str, Any]] = []
        for sym in universe:
            bars = [
                b
                for b in bars_up_to(market_data.get(sym), as_of)
                if math.isfinite(b.close) and b.close > 0
            ]
            if len(bars) < 22:
                continue
            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = self._valid_price(metrics.get("price"))
            if px is None:
                px = self._valid_price(bars[-1].close)
            if px is None:
                continue

            rs5 = self._finite_float(calc_return_pct(bars, 5), 0.0) - spy_rets[5]
            rs10 = self._finite_float(calc_return_pct(bars, 10), 0.0) - spy_rets[10]
            rs20 = self._finite_float(calc_return_pct(bars, 20), 0.0) - spy_rets[20]
            r60_raw = calc_return_pct(bars, 60) if len(bars) > 60 else None
            rs60 = (self._finite_float(r60_raw, rs20) - spy_rets[60]) if (r60_raw is not None and math.isfinite(r60_raw)) else rs20

            sec_etf = get_gics_sector(sym)
            sec_bars = (
                [b for b in bars_up_to(market_data.get(sec_etf), as_of) if math.isfinite(b.close) and b.close > 0]
                if sec_etf
                else []
            )
            sec_mom20 = self._finite_float(calc_return_pct(sec_bars, 20), 0.0)

            hh60_raw = calc_highest_high(bars, min(60, len(bars)))
            hh60 = hh60_raw if (hh60_raw is not None and math.isfinite(hh60_raw) and hh60_raw > 0) else px
            high_prox = (px / hh60) if (math.isfinite(px / hh60) and hh60 > 0) else 0.0  # 1.0 = at 60d high

            vol5_vals = [b.volume for b in bars[-5:] if math.isfinite(b.volume) and b.volume >= 0]
            vol20_vals = [b.volume for b in bars[-20:] if math.isfinite(b.volume) and b.volume >= 0]
            vol5 = (sum(vol5_vals) / float(len(vol5_vals))) if len(vol5_vals) == 5 else 0.0
            vol20 = (sum(vol20_vals) / float(len(vol20_vals))) if len(vol20_vals) == 20 else 0.0
            vol_surge = (vol5 / vol20) if (vol20 > 0 and math.isfinite(vol5 / vol20)) else 1.0

            sma20_raw = calc_sma(bars, 20)
            sma20 = sma20_raw if (sma20_raw is not None and math.isfinite(sma20_raw)) else None
            sma50_raw = calc_sma(bars, 50)
            sma50 = sma50_raw if (sma50_raw is not None and math.isfinite(sma50_raw)) else None
            q_bonus = min(10.0, max(0.0, (quant_scores.get(sym, 0.0) - 80.0) * 0.5))
            why_info = evaluate_why_catalyst(context, sym)
            why_pos = bool(use_why_bonus and why_info["is_positive_catalyst"])
            why_bonus = 3.5 if why_pos else 0.0
            rs_composite = (
                (rs5 * 0.20 + rs10 * 0.25 + rs20 * 0.35 + rs60 * 0.20) * 2.5
                + sec_mom20 * 0.8
                + max(0.0, high_prox - 0.85) * 100.0
                + max(0.0, min(2.0, vol_surge) - 1.0) * 10.0
                + q_bonus
                + why_bonus
                + 40.0
            )
            if not math.isfinite(rs_composite):
                continue
            atr_raw = calc_atr(bars, 14)
            atr = atr_raw if (atr_raw is not None and math.isfinite(atr_raw)) else None
            ranked.append({
                "symbol": sym, "price": px, "score": round(rs_composite, 2),
                "rs20": round(rs20, 2), "high_prox": round(high_prox, 3),
                "vol_surge": round(vol_surge, 2), "sma20": sma20, "sma50": sma50, "atr": atr,
                "above_sma20": bool(sma20 is None or px >= sma20),
                "above_sma50": bool(sma50 is None or px >= sma50),
                "quant_hit": q_bonus > 0,
                "why_hit": why_pos,
                "why_neg": bool(why_info["has_structural_negative"]),
                "why_headline": why_info.get("headline") if why_pos else None,
            })

        ranked.sort(key=lambda x: (-x["score"], x["symbol"]))
        rank_by_sym = {item["symbol"]: idx + 1 for idx, item in enumerate(ranked)}
        info_by_sym = {item["symbol"]: item for item in ranked}
        top_cand_score = ranked[0]["score"] if ranked else 0.0

        buffer_rate = 0.0020
        min_order_usd = 25.0
        raw_bp = self.effective_buying_power(portfolio)
        projected_bp = raw_bp if (math.isfinite(raw_bp) and raw_bp > 0) else 0.0
        sell_intents: list[OrderIntent] = []
        exited: set[str] = set()

        # 1) Exits with rank hysteresis & trend/stop protection
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            sellable_qty = float(pos.sellable_qty)
            if (
                self.has_pending_order_for(portfolio, sym, side="sell")
                or not math.isfinite(sellable_qty)
                or sellable_qty < 1.0
            ):
                continue
            bars = [
                b
                for b in bars_up_to(market_data.get(sym), as_of)
                if math.isfinite(b.close) and b.close > 0
            ]
            info = info_by_sym.get(sym)
            px = self._valid_price(info["price"]) if info else self._valid_price(pos.current_price)
            if px is None:
                continue
            avg_px = self._valid_price(pos.avg_price) or px
            raw_peak = self._valid_price(pos.peak_price) or 0.0
            peak_px = max(raw_peak, avg_px, px)
            atr = info["atr"] if info else (calc_atr(bars, 14) if bars else None)
            if atr is not None and not math.isfinite(atr):
                atr = None
            hold_days = count_trading_days_since(bars, pos.entry_date, as_of) if pos.entry_date else min_hold
            stop_px = max(avg_px * (1.0 - hard_stop_pct / 100.0), avg_px - atr_stop_mult * atr) if atr else avg_px * (1.0 - hard_stop_pct / 100.0)
            init_sl = self._valid_price(pos.initial_stop_loss)
            if init_sl is not None:
                stop_px = max(stop_px, init_sl)
            if trail_act_pct > 0 and trail_stop_pct > 0 and peak_px >= avg_px * (1.0 + trail_act_pct / 100.0):
                stop_px = max(stop_px, peak_px * (1.0 - trail_stop_pct / 100.0))

            cur_rank = rank_by_sym.get(sym, 999)
            cur_score = float(info["score"]) if info else 0.0
            reasons: list[str] = []
            if px <= stop_px:
                reasons.append(f"stop_loss({px:.2f}<={stop_px:.2f})")
            elif not market_trend_ok and info and not info["above_sma20"]:
                reasons.append("market_trend_off_below_sma20")
            elif hold_days >= min_hold:
                if cur_rank > exit_rank_th and (not info or (top_cand_score - cur_score) >= min_delta):
                    reasons.append(f"rank_drop({cur_rank}>{exit_rank_th})")
                elif info and not info["above_sma20"] and info["rs20"] < 0:
                    reasons.append("trend_and_rs_breakdown")
                elif hold_days >= max_hold and cur_rank > (max(5, exit_rank_th // 2) if unbounded_top_n else entry_top_n):
                    reasons.append(f"max_hold_rotate({hold_days}d, rank={cur_rank})")

            if reasons:
                qty = float(math.floor(sellable_qty))
                if math.isfinite(qty) and qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym, side="sell", qty=qty, price=px, context=context,
                        target_weight=0.0,
                        rationale_summary=f"RS Rotation exit {sym}: {', '.join(reasons)}",
                        indicators={"price": round(px, 4), "rank": cur_rank, "holding_days": hold_days, "stop_loss": round(stop_px, 4)},
                        feeds_used=["market_data"],
                        confidence=0.85,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) Entries into top_n leaders
        if not bool(params.get("enabled", False)) or not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "entries_disabled", "top_ranked": ranked[:6], "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context) or not regime.allow_new_entries or not market_trend_ok:
            record_diagnostic(
                context,
                self.strategy_id,
                {
                    "status": "blocked_market_or_risk_gate",
                    "regime": regime.regime,
                    "market_trend_ok": market_trend_ok,
                    "top_ranked": ranked[:6],
                    "sells": len(sell_intents),
                    "buys": 0,
                },
            )
            return sell_intents
        if not self.market_data_allows_entry(context):
            record_diagnostic(
                context,
                self.strategy_id,
                {
                    "status": "blocked_missing_live_quotes",
                    "regime": regime.regime,
                    "market_trend_ok": market_trend_ok,
                    "top_ranked": ranked[:6],
                    "sells": len(sell_intents),
                    "buys": 0,
                },
            )
            return sell_intents

        allocated_equity = self.strategy_allocated_equity(portfolio)
        if not math.isfinite(allocated_equity) or allocated_equity <= 0 or projected_bp <= 0:
            return sell_intents

        owned_held = {
            s.strip().upper() for s, p in portfolio.positions.items()
            if math.isfinite(float(p.qty)) and float(p.qty) > 0 and self.is_owned_by_strategy(p.owner_strategy_id, context=context)
        }
        allow_topup = bool(params.get("allow_deposit_topup", True))
        topup_deficit_ratio = max(0.15, min(0.85, float(params.get("topup_min_deficit_ratio", 0.40))))
        if unbounded_top_n:
            pos_size_pct = max(0.05, min(0.50, float(params.get("position_size_pct", 0.18))))
            slot_weight = pos_size_pct * regime.size_multiplier
            if not math.isfinite(slot_weight) or slot_weight <= 0:
                return sell_intents
            target_slot_usd = max(min_slot_usd, allocated_equity * slot_weight)
            available_slots: int | None = None
            topup_rank_cap = max(6, exit_rank_th // 2)
            pool_limit = len(ranked)
        else:
            # Dynamic slot concentration for smaller accounts to avoid integer-share starvation (H2)
            eff_top_n = entry_top_n
            if min_slot_usd > 0 and (allocated_equity / float(entry_top_n)) < min_slot_usd:
                eff_top_n = max(1, min(entry_top_n, int(allocated_equity // min_slot_usd)))
            available_slots = max(0, eff_top_n - len(owned_held))
            if available_slots <= 0 and not allow_topup:
                return sell_intents
            slot_weight = (1.0 / float(eff_top_n)) * regime.size_multiplier
            if not math.isfinite(slot_weight) or slot_weight <= 0:
                return sell_intents
            target_slot_usd = allocated_equity * slot_weight
            topup_rank_cap = eff_top_n
            pool_limit = max(eff_top_n, entry_top_n * 2)

        max_per_sub = max(0, int(params.get("max_positions_per_sub_industry", 2)))
        sub_industry_counts: dict[str, int] = {}
        for h_sym in owned_held:
            if h_sym in exited:
                continue
            sub_code = get_sub_industry(h_sym)
            if sub_code:
                sub_industry_counts[sub_code] = sub_industry_counts.get(sub_code, 0) + 1

        buy_intents: list[OrderIntent] = []
        new_slots_used = 0
        for cand in ranked[:pool_limit]:
            sym = cand["symbol"]
            is_topup = sym in owned_held
            if not is_topup and available_slots is not None and new_slots_used >= available_slots:
                continue
            if not is_topup and max_per_sub > 0:
                sub_code = get_sub_industry(sym)
                if sub_code and sub_industry_counts.get(sub_code, 0) >= max_per_sub:
                    continue
            if is_topup and (not allow_topup or rank_by_sym.get(sym, 999) > topup_rank_cap):
                continue
            if sym in exited or self.has_pending_order_for(portfolio, sym):
                continue
            if cand["score"] < min_rs_score or not cand["above_sma20"]:
                continue
            if req_above_sma50 and not cand["above_sma50"]:
                continue
            if avoid_why_neg and cand.get("why_neg"):
                continue
            px = self._valid_price(cand.get("price"))
            if px is None:
                continue
            if is_topup:
                cur_pos = portfolio.positions.get(sym)
                cur_mv = max(0.0, float(cur_pos.market_value_usd)) if cur_pos is not None else 0.0
                if target_slot_usd <= 0 or cur_mv >= target_slot_usd * (1.0 - topup_deficit_ratio):
                    continue
                alloc_usd = min(max(0.0, target_slot_usd - cur_mv), projected_bp)
            else:
                alloc_usd = min(target_slot_usd, projected_bp)
            denom = px * (1.0 + buffer_rate)
            if not (math.isfinite(alloc_usd) and alloc_usd > 0 and math.isfinite(denom) and denom > 0):
                continue
            buy_ratio = alloc_usd / denom
            if not math.isfinite(buy_ratio) or buy_ratio <= 0:
                continue
            qty = float(math.floor(buy_ratio))
            if not math.isfinite(qty) or qty < 1.0:
                continue
            notional = qty * px
            eff_min_buy_usd = max(min_order_usd, min_slot_usd * 0.5) if (unbounded_top_n and not is_topup) else min_order_usd
            if not math.isfinite(notional) or notional < eff_min_buy_usd:
                continue
            projected_bp = max(0.0, projected_bp - qty * px * (1.0 + buffer_rate))
            if not is_topup:
                new_slots_used += 1
                sub_code = get_sub_industry(sym)
                if sub_code:
                    sub_industry_counts[sub_code] = sub_industry_counts.get(sub_code, 0) + 1
            atr = cand["atr"]
            stop_loss = max(px * (1.0 - hard_stop_pct / 100.0), px - atr_stop_mult * atr) if atr else px * (1.0 - hard_stop_pct / 100.0)
            entry_feeds = ["market_data"]
            if cand.get("quant_hit"):
                entry_feeds.append("stock_api")
            if cand.get("why_hit"):
                entry_feeds.append("why_stock")
            why_tag = " +why" if cand.get("why_hit") else ""
            act_verb = "top-up" if is_topup else "buy"
            buy_intents.append(
                self.build_intent(
                    symbol=sym, side="buy", qty=qty, price=px, context=context,
                    target_weight=slot_weight,
                    rationale_summary=f"RS Rotation {act_verb} {sym} (rank #{rank_by_sym[sym]}): score={cand['score']:.1f}, RS20={cand['rs20']:+.1f}%, highProx={cand['high_prox']:.2f}{why_tag}",
                    indicators={"rs_score": cand["score"], "rank": rank_by_sym[sym], "rs20_pct": cand["rs20"], "high_prox": cand["high_prox"], "vol_surge": cand["vol_surge"], "stop_loss": round(stop_loss, 4), "why_catalyst": cand.get("why_headline"), "is_topup": is_topup},
                    feeds_used=entry_feeds,
                    confidence=min(0.94, max(0.60, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(context, self.strategy_id, {"status": "ok", "regime": regime.regime, "top_ranked": ranked[:6], "sells": len(sell_intents), "buys": len(buy_intents)})
        return sell_intents + buy_intents
