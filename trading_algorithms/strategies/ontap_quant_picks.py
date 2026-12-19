"""On Tap Quant Top Picks strategy (v3 — Freshness, Live RRR & Ownership Safety)."""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.data_quality import (
    effective_quant_pick_score,
    evaluate_why_catalyst,
    is_feed_fresh,
    validate_live_quote,
)
from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_sma,
    count_trading_days_since,
    resolve_available_slots,
)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


class OnTapQuantPicksStrategy(BaseStrategy):
    """Multi-horizon Stock on Tap quant top picks gated by live intraday tape confirmation (v3)."""

    strategy_id = "ontap_quant_picks"
    display_name = "On Tap Quant Top Picks (v3)"
    holding_horizon = "short_swing"
    overnight_hold_policy = "hold_overnight_with_stop"
    description = (
        "Trades fresh, qualifying Stock on Tap multi-horizon quant top picks with live intraday "
        "confirmation, live-price Risk/Reward verification, market regime scaling, and capped "
        "Alpha on Tap smart-money auxiliary bonus."
    )
    default_params: dict[str, Any] = {
        "horizons": ["short_term", "mid_term", "overall"],
        "min_quant_score": 85.0,
        "min_risk_reward": 1.2,
        "exclude_high_chasing_risk": True,
        "multi_horizon_bonus": 4.0,
        "use_smart_money_bonus": True,
        "smart_money_bonus_pts": 5.0,
        "max_external_bonus_pts": 10.0,
        "min_data_quality_score": 65.0,
        "require_rrr_gate": True,
        "use_challenger_confirmation": True,
        "challenger_bonus_pts": 3.5,
        "use_why_catalyst_bonus": True,
        "why_catalyst_bonus_pts": 4.0,
        "avoid_why_negative_catalyst": True,
        "max_why_age_hours": 36.0,
        "max_positions": 5,
        "position_size_pct": 0.14,
        "min_holding_days": 1,
        "cooldown_days": 1,
        "fallback_stop_loss_pct": 4.0,
        "fallback_take_profit_pct": 10.0,
        "use_vix_filter": True,
        "vix_max": 28.0,
        "use_earnings_blackout": True,
        "earnings_blackout_days": 2,
        "require_intraday_confirmation": True,
        "min_intraday_change_pct": 0.0,
        "enforce_feed_freshness": True,
        "max_feed_age_hours": 24.0,
        "max_quote_age_seconds": 180.0,
        "max_spread_bps": 40.0,
        "max_extended_spread_bps": 80.0,
        "cost_bps": 18.0,
        "capital_allocation_pct": 1.0,
        "use_unsettled_sell_proceeds": False,
        "enforce_position_ownership": True,
        "exit_on_source_drop": False,
    }

    def _is_owned_by_strategy(
        self,
        owner_strategy_id: str | None,
        context: MarketContext | None = None,
    ) -> bool:
        return self.is_owned_by_strategy(owner_strategy_id, context=context)

    @staticmethod
    def _collect_qualifying_picks(
        context: MarketContext | None,
        horizons: list[str],
        min_quant_score: float,
        *,
        enforce_freshness: bool = True,
        max_feed_age_hours: float = 24.0,
        min_data_quality_score: float = 65.0,
        require_rrr_gate: bool = True,
    ) -> dict[str, dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        if context is None or not context.top_picks:
            return merged
        if enforce_freshness and context.statuses:
            if not is_feed_fresh(context, "stock_api_top_picks", max_age_hours=max_feed_age_hours)[0]:
                return merged

        for horizon in horizons:
            items = context.top_picks.get(horizon) or []
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                ok, eff_score = effective_quant_pick_score(
                    item,
                    min_quant_score,
                    min_data_quality_score=min_data_quality_score,
                    require_rrr_gate=require_rrr_gate,
                )
                if not ok:
                    continue
                sym = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                raw_score = _safe_float(item.get("score"))
                score = eff_score

                ref = item.get("reference_levels") if isinstance(item.get("reference_levels"), dict) else {}
                entry_ref = _safe_float(ref.get("entry_reference")) or _safe_float(item.get("entry_reference"))
                stop_loss = _safe_float(ref.get("stop_loss")) or _safe_float(item.get("stop_loss"))
                target = _safe_float(ref.get("target")) or _safe_float(item.get("target"))
                rrr = _safe_float(ref.get("risk_reward_ratio")) or _safe_float(item.get("risk_reward_ratio"))
                price = _safe_float(item.get("price"))
                entry_range = ref.get("entry_range") if isinstance(ref.get("entry_range"), list) else None
                chasing_risk = str(item.get("chasing_risk") or "").strip().upper()
                strategy_tag = str(item.get("strategy_tag") or "").strip()
                dq_score = _safe_float(item.get("data_quality_score"))
                quality_status = str(item.get("quality_status") or "").strip().upper()
                catalyst_type = str(item.get("catalyst_type") or "").strip()
                catalyst_summary = str(item.get("catalyst_summary") or "").strip()
                entry_type = str(ref.get("entry_type") or item.get("entry_type") or "").strip()
                model_version = str(item.get("model_version") or "champion-v1").strip()
                action_signal = str(item.get("action_signal") or "").strip().upper()
                challenger_v2 = item.get("challenger_v2") if isinstance(item.get("challenger_v2"), dict) else None

                existing = merged.get(sym)
                if existing is None:
                    merged[sym] = {
                        "symbol": sym,
                        "best_score": score,
                        "raw_score": raw_score if raw_score is not None else score,
                        "horizons_matched": [horizon],
                        "entry_reference": entry_ref,
                        "entry_range": entry_range,
                        "stop_loss": stop_loss,
                        "target": target,
                        "risk_reward_ratio": rrr,
                        "price": price,
                        "chasing_risk": chasing_risk,
                        "strategy_tag": strategy_tag,
                        "data_quality_score": dq_score,
                        "quality_status": quality_status,
                        "catalyst_type": catalyst_type,
                        "catalyst_summary": catalyst_summary,
                        "entry_type": entry_type,
                        "model_version": model_version,
                        "action_signal": action_signal,
                        "challenger_v2": challenger_v2,
                    }
                else:
                    if horizon not in existing["horizons_matched"]:
                        existing["horizons_matched"].append(horizon)
                    if challenger_v2 and not existing.get("challenger_v2"):
                        existing["challenger_v2"] = challenger_v2
                    if score > existing["best_score"]:
                        existing["best_score"] = score
                        existing["raw_score"] = raw_score if raw_score is not None else score
                        for k, v in (
                            ("entry_reference", entry_ref),
                            ("entry_range", entry_range),
                            ("stop_loss", stop_loss),
                            ("target", target),
                            ("risk_reward_ratio", rrr),
                            ("price", price),
                            ("chasing_risk", chasing_risk),
                            ("strategy_tag", strategy_tag),
                            ("data_quality_score", dq_score),
                            ("quality_status", quality_status),
                            ("catalyst_type", catalyst_type),
                            ("catalyst_summary", catalyst_summary),
                            ("entry_type", entry_type),
                            ("model_version", model_version),
                            ("action_signal", action_signal),
                        ):
                            if v is not None and v != "":
                                existing[k] = v
        return merged

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        raw_horizons = params.get("horizons") or ["short_term", "mid_term", "overall"]
        horizons = [str(h).strip() for h in raw_horizons if str(h).strip()]
        min_quant_score = float(params.get("min_quant_score", 85.0))
        min_risk_reward = float(params.get("min_risk_reward", 1.2))
        exclude_high_chasing = bool(params.get("exclude_high_chasing_risk", True))
        multi_horizon_bonus = float(params.get("multi_horizon_bonus", 4.0))
        use_smart_money_bonus = bool(params.get("use_smart_money_bonus", True))
        smart_money_bonus_pts = float(params.get("smart_money_bonus_pts", 5.0))
        max_external_bonus = float(params.get("max_external_bonus_pts", 10.0))
        min_data_quality_score = float(params.get("min_data_quality_score", 65.0))
        require_rrr_gate = bool(params.get("require_rrr_gate", True))
        use_challenger_conf = bool(params.get("use_challenger_confirmation", True))
        challenger_bonus_pts = float(params.get("challenger_bonus_pts", 3.5))
        use_why_bonus = bool(params.get("use_why_catalyst_bonus", True))
        why_bonus_pts = float(params.get("why_catalyst_bonus_pts", 4.0))
        avoid_why_neg = bool(params.get("avoid_why_negative_catalyst", True))
        max_why_age_hours = float(params.get("max_why_age_hours", 36.0))
        raw_max_positions = params.get("max_positions", 5)
        position_size_pct = max(0.01, float(params.get("position_size_pct", 0.14)))
        min_holding_days = max(0, int(params.get("min_holding_days", 1)))
        fallback_stop_pct = max(0.5, float(params.get("fallback_stop_loss_pct", 4.0)))
        fallback_tp_pct = max(1.0, float(params.get("fallback_take_profit_pct", 10.0)))
        use_vix_filter = bool(params.get("use_vix_filter", True))
        vix_max = float(params.get("vix_max", 28.0))
        use_earnings_blackout = bool(params.get("use_earnings_blackout", True))
        earnings_blackout_days = max(0, int(params.get("earnings_blackout_days", 2)))
        require_intraday_conf = bool(params.get("require_intraday_confirmation", True))
        min_intraday_chg = float(params.get("min_intraday_change_pct", 0.0))
        enforce_freshness = bool(params.get("enforce_feed_freshness", True))
        max_feed_age_hours = float(params.get("max_feed_age_hours", 24.0))
        max_quote_age = float(params.get("max_quote_age_seconds", 180.0))
        max_spread_bps = float(params.get("max_spread_bps", 40.0))
        sess_name = str((context.market_session or {}).get("session") or "").strip().lower() if context else ""
        if sess_name in ("pre_market", "after_market"):
            max_spread_bps = max(max_spread_bps, float(params.get("max_extended_spread_bps", 80.0)))
        cost_bps = max(0.0, float(params.get("cost_bps", 18.0)))
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        regime = evaluate_market_regime(as_of, market_data, context)
        buffer_rate = 0.0020
        min_order_usd = float(params.get("min_order_usd", 25.0))
        min_slot_ratio = max(0.0, float(params.get("min_slot_ratio", 0.0)))

        qualifying = self._collect_qualifying_picks(
            context,
            horizons,
            min_quant_score,
            enforce_freshness=enforce_freshness,
            max_feed_age_hours=max_feed_age_hours,
            min_data_quality_score=min_data_quality_score,
            require_rrr_gate=require_rrr_gate,
        )
        exit_on_drop = bool(params.get("exit_on_source_drop", False))
        held_qualifying = (
            self._collect_qualifying_picks(
                context,
                horizons,
                min_quant_score,
                enforce_freshness=enforce_freshness,
                max_feed_age_hours=max_feed_age_hours,
                min_data_quality_score=min_data_quality_score,
                require_rrr_gate=False,
            )
            if exit_on_drop
            else qualifying
        )
        top_picks_feed_ready = bool(context is not None and context.top_picks)
        if top_picks_feed_ready and enforce_freshness and context and context.statuses and "stock_api_top_picks" in context.statuses:
            top_picks_feed_ready = is_feed_fresh(context, "stock_api_top_picks", max_age_hours=max_feed_age_hours)[0]

        sell_intents: list[OrderIntent] = []
        exited_symbols: set[str] = set()
        # Never pre-credit unsettled sell proceeds; account for reserved BP + pending buy orders
        projected_bp = self.effective_buying_power(portfolio)
        pending_sells = {s.strip().upper() for s in (portfolio.pending_sell_symbols or set())}
        pending_buys = {s.strip().upper() for s in (portfolio.pending_buy_symbols or set())}

        # 1) Exits
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self._is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            if sym in pending_sells or self.has_pending_order_for(portfolio, sym, side="sell"):
                continue
            sellable_qty = float(pos.sellable_qty)
            if sellable_qty < 1.0:
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            live_px = _safe_float((context.live_quotes if context else {}).get(sym))
            close = float(live_px) if (live_px is not None and live_px > 0) else (float(bars[-1].close) if bars else 0.0)
            if close <= 0:
                continue

            avg_price = float(pos.avg_price or 0.0)
            pick = qualifying.get(sym)
            ref_stop = pick.get("stop_loss") if pick else None
            ref_target = pick.get("target") if pick else None

            # Never widen stop-loss when Stock on Tap refreshes recommendation downward:
            # anchor floor to max(initial_stop_loss, fallback_sl), only allow ref_stop to tighten upward.
            stop_level: float | None = None
            if avg_price > 0:
                fallback_sl = avg_price * (1.0 - fallback_stop_pct / 100.0)
                stop_level = fallback_sl
                if ref_stop is not None and ref_stop < avg_price:
                    stop_level = max(stop_level, float(ref_stop))
            elif ref_stop is not None:
                stop_level = float(ref_stop)

            if pos.initial_stop_loss is not None and pos.initial_stop_loss > 0:
                stop_level = max(stop_level or float(pos.initial_stop_loss), float(pos.initial_stop_loss))

            target_level: float | None = None
            if ref_target is not None and (avg_price <= 0 or ref_target > avg_price):
                target_level = float(ref_target)
            elif avg_price > 0:
                target_level = avg_price * (1.0 + fallback_tp_pct / 100.0)

            holding_days = (
                count_trading_days_since(bars, pos.entry_date, as_of)
                if pos.entry_date
                else min_holding_days
            )
            sma20 = calc_sma(bars, 20)

            exit_reasons: list[str] = []
            if stop_level is not None and close <= stop_level:
                exit_reasons.append(f"stop_loss(close={close:.2f}<={stop_level:.2f})")
            elif target_level is not None and close >= target_level:
                exit_reasons.append(f"take_profit(close={close:.2f}>={target_level:.2f})")
            elif exit_on_drop and top_picks_feed_ready and sym not in held_qualifying:
                exit_reasons.append("dropped_from_top_picks")
            elif (
                holding_days >= min_holding_days
                and pick is None
                and sma20 is not None
                and close < sma20
            ):
                exit_reasons.append(f"dropped_from_top_picks_below_sma20({close:.2f}<{sma20:.2f})")

            if exit_reasons:
                sell_qty = float(math.floor(sellable_qty))
                if sell_qty < 1.0:
                    continue
                exch = pos.exchange or self.resolve_exchange(sym, context)
                feeds = ["market_data"]
                if context and context.top_picks:
                    feeds.append("stock_api")
                sell_intents.append(
                    OrderIntent(
                        strategy_id=self.strategy_id,
                        symbol=sym,
                        exchange=exch,
                        side="sell",
                        qty=sell_qty,
                        order_type="01",
                        limit_price=round(close, 4),
                        rationale_summary=f"On Tap quant exit {sym}: {', '.join(exit_reasons)}",
                        indicators={
                            "close": round(close, 4),
                            "avg_price": round(avg_price, 4),
                            "stop_level": round(stop_level, 4) if stop_level is not None else None,
                            "target_level": round(target_level, 4) if target_level is not None else None,
                            "sma20": round(sma20, 4) if sma20 is not None else None,
                            "holding_days": holding_days,
                            "holding_horizon": self.holding_horizon,
                        },
                        feeds_used=feeds,
                        confidence=0.85,
                        is_risk_reducing=True,
                    )
                )
                exited_symbols.add(sym)

        # 2) Entries
        if not bool(params.get("enabled", True)):
            return sell_intents
        if not self.session_allows_entry(context):
            return sell_intents
        allocated_equity = self.strategy_allocated_equity(portfolio)
        if allocated_equity <= 0 or not qualifying or not regime.allow_new_entries:
            return sell_intents

        if not self.account_risk_allows_entry(portfolio, context):
            return sell_intents

        if not self.market_data_allows_entry(context):
            return sell_intents

        if use_vix_filter and context and context.vix is not None and float(context.vix) >= vix_max:
            return sell_intents

        active_held = {
            s.strip().upper()
            for s, pos in portfolio.positions.items()
            if float(pos.qty) > 0 and self._is_owned_by_strategy(pos.owner_strategy_id, context=context)
        }
        occupied_slots = active_held | pending_buys
        _eff_max_pos, available_slots = resolve_available_slots(
            raw_max_positions,
            len(occupied_slots),
            regime_scale=regime.max_positions_scale,
        )
        if available_slots is not None and available_slots <= 0:
            return sell_intents

        acct = portfolio.account_risk
        stopped_out_today = {s.strip().upper() for s in (acct.stopped_out_today if acct else set())}
        sm_fresh = True
        if enforce_freshness and context and context.statuses:
            sm_fresh = is_feed_fresh(context, "alpha_on_tap", max_age_hours=max_feed_age_hours)[0]

        candidates: list[dict[str, Any]] = []
        for sym, pick in qualifying.items():
            if sym in occupied_slots or sym in exited_symbols or sym in stopped_out_today:
                continue
            if self.has_pending_order_for(portfolio, sym):
                continue
            if exclude_high_chasing and pick.get("chasing_risk") == "HIGH":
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

            detail = context.live_quote_details.get(sym) if context else None
            if detail is not None:
                q_res = validate_live_quote(
                    detail,
                    now_utc=(context.fetched_at or None) if context else None,
                    max_age_seconds=max_quote_age,
                    max_spread_bps=max_spread_bps,
                    require_timestamp=False,
                )
                if not q_res.valid:
                    continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            day_chg = metrics["change_pct"]

            has_live = bool(context and (sym in context.live_quotes or sym in context.live_quote_details))
            if require_intraday_conf and has_live and day_chg is not None and day_chg < min_intraday_chg:
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            live_px = _safe_float((context.live_quotes if context else {}).get(sym))
            if live_px is not None and live_px > 0:
                close = float(live_px)
            elif bars and bars[-1].close > 0:
                close = float(bars[-1].close)
            else:
                fallback_px = pick.get("price") or pick.get("entry_reference")
                close = float(fallback_px) if fallback_px and float(fallback_px) > 0 else 0.0
            if close <= 0:
                continue

            # Recompute Risk/Reward at LIVE entry price net of round-trip transaction costs
            ref_stop = pick.get("stop_loss")
            ref_target = pick.get("target")
            eff_stop = (
                max(float(ref_stop), close * (1.0 - fallback_stop_pct / 100.0))
                if (ref_stop is not None and float(ref_stop) < close)
                else close * (1.0 - fallback_stop_pct / 100.0)
            )
            eff_target = (
                float(ref_target)
                if (ref_target is not None and float(ref_target) > close)
                else (close * (1.0 + fallback_tp_pct / 100.0) if ref_target is None else float(ref_target))
            )
            rt_cost_ps = close * (cost_bps / 10000.0)
            if ref_stop is not None or ref_target is not None:
                risk_ps = (close - eff_stop) + rt_cost_ps
                reward_ps = max(0.0, (eff_target - close) - rt_cost_ps)
                live_rrr = (reward_ps / risk_ps) if risk_ps > 0 else 0.0
                if live_rrr < min_risk_reward:
                    continue
            else:
                live_rrr = pick.get("risk_reward_ratio")
                if live_rrr is not None and float(live_rrr) < min_risk_reward:
                    continue

            entry_range = pick.get("entry_range")
            if isinstance(entry_range, list) and len(entry_range) >= 2:
                hi = _safe_float(entry_range[1])
                if hi is not None and hi > 0 and close > hi * 1.01:
                    continue

            # Challenger v2 pullback discipline: avoid chasing above entry_reference
            chal_meta = pick.get("challenger_v2") if isinstance(pick.get("challenger_v2"), dict) else None
            eff_action = str(
                pick.get("action_signal")
                or (chal_meta.get("action_signal") if chal_meta else "")
                or ""
            ).strip().upper()
            entry_ref_val = _safe_float(pick.get("entry_reference"))
            if (
                eff_action in ("WAIT_FOR_PULLBACK", "BUY_ON_PULLBACK")
                and entry_ref_val is not None
                and entry_ref_val > 0
                and close > entry_ref_val * 1.005
            ):
                continue

            # Why-Stock catalyst evaluation (graceful when absent/stale)
            why_info = evaluate_why_catalyst(context, sym, max_age_hours=max_why_age_hours)
            if avoid_why_neg and why_info["is_negative_catalyst"] and (day_chg is None or day_chg < 1.0):
                continue

            horizons_matched = list(pick["horizons_matched"])
            mh_bonus = multi_horizon_bonus if len(horizons_matched) >= 2 else 0.0
            sm_hit = bool(use_smart_money_bonus and sm_fresh and context and context.smart_money.get(sym))
            sm_bonus = smart_money_bonus_pts if sm_hit else 0.0
            chal_hit = bool(
                use_challenger_conf
                and chal_meta is not None
                and bool(chal_meta.get("confirmed", False))
                and str(chal_meta.get("action_signal") or "").strip().upper() == "ACCUMULATE"
            )
            chal_bonus = challenger_bonus_pts if chal_hit else 0.0
            why_hit = bool(use_why_bonus and why_info["is_positive_catalyst"])
            why_bonus = (
                why_bonus_pts if (why_hit and why_info["confidence"] == "high")
                else (round(why_bonus_pts * 0.625, 2) if why_hit else 0.0)
            )
            total_ext_bonus = min(max_external_bonus, mh_bonus + sm_bonus + chal_bonus + why_bonus)
            intraday_bonus = max(0.0, min(6.0, day_chg * 1.5)) if day_chg is not None else 0.0
            composite_score = float(pick["best_score"]) + total_ext_bonus + intraday_bonus

            feeds = ["stock_api"]
            if bars:
                feeds.append("market_data")
            if sm_hit:
                feeds.append("alpha_on_tap")
            if why_hit:
                feeds.append("why_stock")
            if has_live:
                feeds.append("live_quotes")

            candidates.append(
                {
                    "symbol": sym,
                    "close": close,
                    "day_chg": day_chg,
                    "composite_score": composite_score,
                    "best_score": float(pick["best_score"]),
                    "raw_score": float(pick.get("raw_score", pick["best_score"])),
                    "horizons_matched": horizons_matched,
                    "entry_reference": pick.get("entry_reference"),
                    "entry_range": entry_range,
                    "stop_loss": round(eff_stop, 4),
                    "target": round(eff_target, 4),
                    "risk_reward_ratio": round(float(live_rrr), 2) if live_rrr is not None else None,
                    "chasing_risk": pick.get("chasing_risk") or "UNKNOWN",
                    "strategy_tag": pick.get("strategy_tag") or "",
                    "data_quality_score": pick.get("data_quality_score"),
                    "model_version": pick.get("model_version") or "champion-v1",
                    "challenger_confirmed": chal_hit,
                    "why_catalyst": why_info.get("headline") if why_hit else None,
                    "smart_money_hit": sm_hit,
                    "feeds": feeds,
                }
            )

        candidates.sort(key=lambda x: (-x["composite_score"], x["symbol"]))

        eff_pos_pct = position_size_pct * regime.size_multiplier
        is_satellite_sleeve = allocated_equity <= float(portfolio.total_equity_usd) * 0.10 + 1e-6
        eff_min_usd = (
            max(min_order_usd, allocated_equity * min_slot_ratio)
            if (min_slot_ratio > 0.0 and min_order_usd <= 25.0 + 1e-6 and is_satellite_sleeve)
            else min_order_usd
        )
        own_used_usd = sum(
            max(0.0, float(pos.market_value_usd))
            for s, pos in portfolio.positions.items()
            if float(pos.qty) > 0
            and s.strip().upper() not in exited_symbols
            and self._is_owned_by_strategy(pos.owner_strategy_id, context=context)
        ) + sum(
            max(0.0, float(po.remaining_notional_usd))
            for po in (portfolio.pending_orders or ())
            if po.side.strip().lower() == "buy"
            and po.status in ("open", "partial")
            and self._is_owned_by_strategy(po.owner_strategy_id, context=context)
        )
        rem_sleeve_usd = (
            max(0.0, allocated_equity - own_used_usd)
            if available_slots is None
            else float("inf")
        )
        cand_iter = candidates if available_slots is None else candidates[:available_slots]
        buy_intents: list[OrderIntent] = []
        for cand in cand_iter:
            sym = cand["symbol"]
            close = cand["close"]
            alloc_usd = min(allocated_equity * eff_pos_pct, projected_bp, rem_sleeve_usd)
            qty = float(math.floor(alloc_usd / (close * (1.0 + buffer_rate))))
            if qty < 1.0 or qty * close < eff_min_usd:
                continue

            exch = self.resolve_exchange(sym, context)
            hz_txt = "+".join(cand["horizons_matched"])
            sm_txt = " +smart_money" if cand["smart_money_hit"] else ""
            chal_txt = " +challenger" if cand.get("challenger_confirmed") else ""
            why_txt = " +why" if cand.get("why_catalyst") else ""
            day_txt = f" day={cand['day_chg']:+.2f}%" if cand["day_chg"] is not None else ""
            buy_intents.append(
                OrderIntent(
                    strategy_id=self.strategy_id,
                    symbol=sym,
                    exchange=exch,
                    side="buy",
                    qty=qty,
                    order_type="01",
                    limit_price=round(close, 4),
                    rationale_summary=(
                        f"On Tap quant pick {sym} ({hz_txt}, score={cand['raw_score']:.1f}"
                        f"{sm_txt}{chal_txt}{why_txt}{day_txt}, regime={regime.regime})"
                    ),
                    indicators={
                        "quant_score": round(cand["raw_score"], 2),
                        "composite_score": round(cand["composite_score"], 2),
                        "horizons": cand["horizons_matched"],
                        "intraday_change_pct": cand["day_chg"],
                        "regime": regime.regime,
                        "size_multiplier": round(float(regime.size_multiplier), 4),
                        "entry_reference": cand["entry_reference"],
                        "entry_range": cand["entry_range"],
                        "target": cand["target"],
                        "stop_loss": cand["stop_loss"],
                        "risk_reward_ratio": cand["risk_reward_ratio"],
                        "chasing_risk": cand["chasing_risk"],
                        "strategy_tag": cand["strategy_tag"],
                        "data_quality_score": cand.get("data_quality_score"),
                        "model_version": cand.get("model_version"),
                        "challenger_confirmed": cand.get("challenger_confirmed", False),
                        "why_catalyst": cand.get("why_catalyst"),
                        "smart_money_hit": cand["smart_money_hit"],
                        "close": round(close, 4),
                        "holding_horizon": self.holding_horizon,
                        "overnight_hold_policy": self.overnight_hold_policy,
                    },
                    feeds_used=cand["feeds"],
                    confidence=min(0.95, max(0.55, cand["composite_score"] / 100.0)),
                )
            )
            spent_usd = qty * close * (1.0 + buffer_rate)
            projected_bp = max(0.0, projected_bp - spent_usd)
            if math.isfinite(rem_sleeve_usd):
                rem_sleeve_usd = max(0.0, rem_sleeve_usd - (qty * close))

        return sell_intents + buy_intents
