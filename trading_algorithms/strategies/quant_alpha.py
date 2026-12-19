"""Quant Alpha standalone strategy (alpha-on-tap smart_money / 13F only)."""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.data_quality import is_feed_fresh, validate_live_quote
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


class QuantAlphaStrategy(BaseStrategy):
    """Standalone alpha-on-tap smart_money strategy (no Top Picks or why-stock dependency)."""

    strategy_id = "quant_alpha"
    display_name = "Quant Alpha (Smart Money)"
    holding_horizon = "short_swing"
    overnight_hold_policy = "hold_overnight_with_stop"
    description = (
        "Trades fresh alpha-on-tap smart_money / 13F tickers with live intraday confirmation, "
        "quote/spread checks, and earnings/VIX guards. Does NOT use Top Picks or why-stock."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "enforce_feed_freshness": True,
        "max_feed_age_hours": 168.0,
        "min_holder_count": 1,
        "avoid_net_selling": True,
        "max_positions": 0,
        "position_size_pct": 0.50,
        "min_slot_ratio": 0.30,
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
        "max_quote_age_seconds": 180.0,
        "max_spread_bps": 40.0,
        "max_extended_spread_bps": 80.0,
        "cost_bps": 18.0,
        "capital_allocation_pct": 1.0,
        "use_unsettled_sell_proceeds": False,
        "enforce_position_ownership": True,
        "exit_on_source_drop": True,
    }

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        enforce_freshness = bool(params.get("enforce_feed_freshness", True))
        max_feed_age_hours = float(params.get("max_feed_age_hours", 168.0))
        min_holder_count = max(1, int(params.get("min_holder_count", 1)))
        avoid_net_selling = bool(params.get("avoid_net_selling", True))
        exit_on_drop = bool(params.get("exit_on_source_drop", True))
        raw_max_positions = params.get("max_positions", 0)
        position_size_pct = max(0.01, float(params.get("position_size_pct", 0.50)))
        min_slot_ratio = max(0.0, float(params.get("min_slot_ratio", 0.30)))
        min_holding_days = max(0, int(params.get("min_holding_days", 1)))
        fallback_stop_pct = max(0.5, float(params.get("fallback_stop_loss_pct", 4.0)))
        fallback_tp_pct = max(1.0, float(params.get("fallback_take_profit_pct", 10.0)))
        use_vix_filter = bool(params.get("use_vix_filter", True))
        vix_max = float(params.get("vix_max", 28.0))
        use_earnings_blackout = bool(params.get("use_earnings_blackout", True))
        earnings_blackout_days = max(0, int(params.get("earnings_blackout_days", 2)))
        require_intraday_conf = bool(params.get("require_intraday_confirmation", True))
        min_intraday_chg = float(params.get("min_intraday_change_pct", 0.0))
        max_quote_age = float(params.get("max_quote_age_seconds", 180.0))
        max_spread_bps = float(params.get("max_spread_bps", 40.0))
        sess_name = str((context.market_session or {}).get("session") or "").strip().lower() if context else ""
        if sess_name in ("pre_market", "after_market"):
            max_spread_bps = max(max_spread_bps, float(params.get("max_extended_spread_bps", 80.0)))
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        regime = evaluate_market_regime(as_of, market_data, context)
        buffer_rate = 0.0020
        min_order_usd = float(params.get("min_order_usd", 25.0))

        sm_fresh = True
        if enforce_freshness and context and context.statuses and "alpha_on_tap" in context.statuses:
            sm_fresh = is_feed_fresh(context, "alpha_on_tap", max_age_hours=max_feed_age_hours)[0]
        smart_money_map = context.smart_money if (context and sm_fresh and isinstance(context.smart_money, dict)) else {}
        sm_feed_ready = bool(context is not None and sm_fresh and smart_money_map)

        sell_intents: list[OrderIntent] = []
        exited_symbols: set[str] = set()
        projected_bp = self.effective_buying_power(portfolio)
        pending_sells = {s.strip().upper() for s in (portfolio.pending_sell_symbols or set())}
        pending_buys = {s.strip().upper() for s in (portfolio.pending_buy_symbols or set())}

        # 1) Exits
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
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
            stop_level = avg_price * (1.0 - fallback_stop_pct / 100.0) if avg_price > 0 else None
            if pos.initial_stop_loss is not None and pos.initial_stop_loss > 0:
                stop_level = max(stop_level or float(pos.initial_stop_loss), float(pos.initial_stop_loss))
            target_level = avg_price * (1.0 + fallback_tp_pct / 100.0) if avg_price > 0 else None

            holding_days = count_trading_days_since(bars, pos.entry_date, as_of) if pos.entry_date else min_holding_days
            sma20 = calc_sma(bars, 20)
            sm_rec = smart_money_map.get(sym) if isinstance(smart_money_map, dict) else None
            sm_still_eligible = False
            if isinstance(sm_rec, dict):
                hc = int(sm_rec.get("holder_count") or 0)
                gl = sm_rec.get("guru_held_by") if isinstance(sm_rec.get("guru_held_by"), list) else []
                el_ = sm_rec.get("etf_held_by") if isinstance(sm_rec.get("etf_held_by"), list) else []
                if hc <= 0:
                    hc = len(gl) + len(el_)
                bc = int(sm_rec.get("buyCount") or 0)
                sc = int(sm_rec.get("sellCount") or 0)
                sm_still_eligible = (hc >= min_holder_count) and not (avoid_net_selling and sc > 0 and sc > bc)

            exit_reasons: list[str] = []
            if stop_level is not None and close <= stop_level:
                exit_reasons.append(f"stop_loss(close={close:.2f}<={stop_level:.2f})")
            elif target_level is not None and close >= target_level:
                exit_reasons.append(f"take_profit(close={close:.2f}>={target_level:.2f})")
            elif exit_on_drop and sm_feed_ready and not sm_still_eligible:
                exit_reasons.append("dropped_from_smart_money")
            elif (
                holding_days >= min_holding_days
                and sm_fresh
                and not sm_still_eligible
                and sma20 is not None
                and close < sma20
            ):
                exit_reasons.append(f"dropped_from_smart_money_below_sma20({close:.2f}<{sma20:.2f})")

            if exit_reasons:
                sell_qty = float(math.floor(sellable_qty))
                if sell_qty < 1.0:
                    continue
                exch = pos.exchange or self.resolve_exchange(sym, context)
                feeds = ["alpha_on_tap"]
                if bars:
                    feeds.append("market_data")
                sell_intents.append(
                    OrderIntent(
                        strategy_id=self.strategy_id,
                        symbol=sym,
                        exchange=exch,
                        side="sell",
                        qty=sell_qty,
                        order_type="01",
                        limit_price=round(close, 4),
                        rationale_summary=f"Alpha smart-money exit {sym}: {", ".join(exit_reasons)}",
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
                        confidence=0.80,
                        is_risk_reducing=True,
                    )
                )
                exited_symbols.add(sym)

        # 2) Entries
        if not bool(params.get("enabled", False)):
            return sell_intents
        if not self.session_allows_entry(context):
            return sell_intents
        allocated_equity = self.strategy_allocated_equity(portfolio)
        if allocated_equity <= 0 or not smart_money_map or not regime.allow_new_entries:
            return sell_intents
        if not self.account_risk_allows_entry(portfolio):
            return sell_intents
        if is_live_or_paper and (context is None or not (context.live_quotes or context.live_quote_details)):
            return sell_intents
        if use_vix_filter and context and context.vix is not None and float(context.vix) >= vix_max:
            return sell_intents

        active_held = {
            s.strip().upper()
            for s, pos in portfolio.positions.items()
            if float(pos.qty) > 0 and self.is_owned_by_strategy(pos.owner_strategy_id, context=context)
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

        candidates: list[dict[str, Any]] = []
        for raw_sym, rec in sorted(smart_money_map.items()):
            sym = str(raw_sym).strip().upper()
            if not sym or not isinstance(rec, dict):
                continue
            if sym in occupied_slots or sym in exited_symbols or sym in stopped_out_today:
                continue
            if self.has_pending_order_for(portfolio, sym):
                continue

            holder_count = int(rec.get("holder_count") or 0)
            guru_list = rec.get("guru_held_by") if isinstance(rec.get("guru_held_by"), list) else []
            etf_list = rec.get("etf_held_by") if isinstance(rec.get("etf_held_by"), list) else []
            if holder_count <= 0:
                holder_count = len(guru_list) + len(etf_list)
            if holder_count < min_holder_count:
                continue

            buy_count = int(rec.get("buyCount") or 0)
            sell_count = int(rec.get("sellCount") or 0)
            if avoid_net_selling and sell_count > 0 and sell_count > buy_count:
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
                continue

            eff_stop = close * (1.0 - fallback_stop_pct / 100.0)
            eff_target = close * (1.0 + fallback_tp_pct / 100.0)
            intraday_bonus = max(0.0, min(6.0, day_chg * 1.5)) if day_chg is not None else 0.0
            base_score = 70.0 + min(20.0, holder_count * 4.0) + max(0.0, (buy_count - sell_count) * 2.0) + len(guru_list) * 1.5
            composite_score = base_score + intraday_bonus

            feeds = ["alpha_on_tap"]
            if bars:
                feeds.append("market_data")
            if has_live:
                feeds.append("live_quotes")

            candidates.append(
                {
                    "symbol": sym,
                    "close": close,
                    "day_chg": day_chg,
                    "composite_score": composite_score,
                    "holder_count": holder_count,
                    "buy_count": buy_count,
                    "sell_count": sell_count,
                    "guru_count": len(guru_list),
                    "stop_loss": round(eff_stop, 4),
                    "target": round(eff_target, 4),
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
            and self.is_owned_by_strategy(pos.owner_strategy_id, context=context)
        ) + sum(
            max(0.0, float(po.remaining_notional_usd))
            for po in (portfolio.pending_orders or ())
            if po.side.strip().lower() == "buy"
            and po.status in ("open", "partial")
            and self.is_owned_by_strategy(po.owner_strategy_id, context=context)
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
            day_txt = f" day={cand["day_chg"]:+.2f}%" if cand["day_chg"] is not None else ""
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
                        f"Alpha smart-money {sym} (holders={cand["holder_count"]}, "
                        f"buy={cand["buy_count"]}, sell={cand["sell_count"]}{day_txt}, regime={regime.regime})"
                    ),
                    indicators={
                        "composite_score": round(cand["composite_score"], 2),
                        "holder_count": cand["holder_count"],
                        "buy_count": cand["buy_count"],
                        "sell_count": cand["sell_count"],
                        "guru_count": cand["guru_count"],
                        "intraday_change_pct": cand["day_chg"],
                        "regime": regime.regime,
                        "size_multiplier": round(float(regime.size_multiplier), 4),
                        "stop_loss": cand["stop_loss"],
                        "target": cand["target"],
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
