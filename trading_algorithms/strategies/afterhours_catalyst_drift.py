"""After-Hours Catalyst Drift & Whipsaw Bounce strategy (`afterhours_catalyst_drift`).

Dedicated tactical sleeve for US after-market (`16:00~20:00 ET` / `~08:40 KST`, default active window `16:05~18:30 ET`).
- Mode A (Primary — Catalyst Drift): Captures post-close earnings/news moves (+2.5% .. +9.0%)
  backed by `why-stock` positive catalysts or fresh `stock-api` Top Picks with verified 10-level orderbook.
- Mode B (Optional — Oversold Whipsaw Bounce): Buys thin-market after-hours dips (-3.0% .. -6.5%)
  in liquid large-caps ONLY when NO negative `why-stock` catalyst exists and price remains above 50-day SMA.
- Strictly enforces two-sided Meritz 10-level orderbook, spread <= 60bps, and limit-only (`01`) orders.
- Exits remain active across all trading sessions (pre/regular/after).
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

from trading_algorithms.data_quality import (
    effective_quant_pick_score,
    evaluate_why_catalyst,
    validate_live_quote,
)
from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_atr,
    calc_sma,
    count_trading_days_since,
    record_diagnostic,
    resolve_available_slots,
)
from trading_algorithms.universe import CROSS_SECTOR_LIQUID_SEED


def _parse_hhmm(val: str, default: tuple[int, int]) -> dt.time:
    try:
        parts = str(val).strip().split(":")
        return dt.time(int(parts[0]), int(parts[1]))
    except Exception:
        return dt.time(default[0], default[1])


def _et_time_from_session(ms: dict[str, Any] | None) -> dt.time | None:
    if not isinstance(ms, dict):
        return None
    raw = ms.get("et_time")
    if not raw:
        return None
    try:
        return dt.datetime.fromisoformat(str(raw)).time()
    except Exception:
        return None


class AfterHoursCatalystDriftStrategy(BaseStrategy):
    """After-hours earnings/catalyst drift + optional oversold whipsaw bounce sleeve."""

    strategy_id = "afterhours_catalyst_drift"
    display_name = "애프터장 촉매·반등"
    holding_horizon = "afterhours_to_3d"
    overnight_hold_policy = "hold_up_to_3d_with_stop"
    description = (
        "US after-market (16:05~18:30 ET) tactical sleeve capturing post-close catalyst drift "
        "(+2.5~9%) and catalyst-free oversold dips (-3~6.5%) with strict 10-level orderbook spread guards."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "allow_extended_entries": True,
        "capital_allocation_pct": 0.05,
        "priority": 17,
        "risk_budget_pct": 1.2,
        "max_positions": 0,
        "position_size_pct": 0.50,
        "entry_start_et": "16:05",
        "entry_end_et": "18:30",
        "min_drift_pct": 2.5,
        "max_drift_pct": 9.0,
        "enable_oversold_bounce": True,
        "min_dip_pct": -6.5,
        "max_dip_pct": -3.0,
        "min_quant_score": 80.0,
        "max_extended_spread_bps": 60.0,
        "max_bounce_spread_bps": 55.0,
        "min_orderbook_imbalance": 1.10,
        "max_quote_age_seconds": 180.0,
        "vix_max_entry": 28.0,
        "hard_stop_pct": 4.0,
        "bounce_stop_pct": 3.5,
        "atr_stop_mult": 1.6,
        "take_profit_pct": 9.0,
        "bounce_take_profit_pct": 4.5,
        "trailing_stop_pct": 3.5,
        "trailing_activation_pct": 3.5,
        "max_holding_days": 3,
        "use_why_catalyst_bonus": True,
        "avoid_why_negative_catalyst": True,
        "use_top_picks": True,
        "enforce_position_ownership": True,
        "use_unsettled_sell_proceeds": False,
    }

    def _in_aftermarket_entry_window(self, context: MarketContext | None) -> tuple[bool, str]:
        if context is None:
            return False, "NO_CONTEXT"
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        if exec_mode not in ("live", "paper"):
            return True, "BACKTEST_MODE"
        ms = context.market_session if isinstance(context.market_session, dict) else {}
        sess = str(ms.get("session") or "").strip().lower()
        if sess not in ("after_market", "after_hours"):
            return False, f"NOT_AFTER_MARKET:{sess or 'unknown'}"
        et_t = _et_time_from_session(ms)
        if et_t is not None:
            start_t = _parse_hhmm(str(self.params.get("entry_start_et", "16:05")), (16, 5))
            end_t = _parse_hhmm(str(self.params.get("entry_end_et", "18:30")), (18, 30))
            if not (start_t <= et_t <= end_t):
                return False, f"OUTSIDE_AFTERMARKET_WINDOW:{et_t.strftime('%H:%M')}"
        return True, "OK"

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        hard_stop_pct = max(1.0, float(params.get("hard_stop_pct", 4.0)))
        bounce_stop_pct = max(1.0, float(params.get("bounce_stop_pct", 3.5)))
        atr_stop_mult = float(params.get("atr_stop_mult", 1.6))
        take_profit_pct = max(2.0, float(params.get("take_profit_pct", 9.0)))
        bounce_tp_pct = max(2.0, float(params.get("bounce_take_profit_pct", 4.5)))
        trail_pct = max(1.0, float(params.get("trailing_stop_pct", 3.5)))
        trail_act_pct = max(1.0, float(params.get("trailing_activation_pct", 3.5)))
        max_hold = max(1, int(params.get("max_holding_days", 3)))
        raw_max_positions = params.get("max_positions", 0)
        pos_size_pct = max(0.10, min(1.0, float(params.get("position_size_pct", 0.50))))
        min_drift = float(params.get("min_drift_pct", 2.5))
        max_drift = float(params.get("max_drift_pct", 9.0))
        enable_bounce = bool(params.get("enable_oversold_bounce", True))
        min_dip = float(params.get("min_dip_pct", -6.5))
        max_dip = float(params.get("max_dip_pct", -3.0))
        min_q_score = float(params.get("min_quant_score", 80.0))
        max_spread = float(params.get("max_extended_spread_bps", 60.0))
        max_bounce_spread = float(params.get("max_bounce_spread_bps", 55.0))
        min_imb = float(params.get("min_orderbook_imbalance", 1.10))
        max_q_age = float(params.get("max_quote_age_seconds", 180.0))
        vix_max = float(params.get("vix_max_entry", 28.0))
        avoid_neg = bool(params.get("avoid_why_negative_catalyst", True))

        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")
        regime = evaluate_market_regime(as_of, market_data, context)

        buffer_rate = 0.0020
        min_order_usd = 25.0
        projected_bp = self.effective_buying_power(portfolio)
        sell_intents: list[OrderIntent] = []
        exited: set[str] = set()
        exclusions: list[dict[str, Any]] = []

        # 1) Exits on owned positions (active across all sessions)
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            if self.has_pending_order_for(portfolio, sym, side="sell") or float(pos.sellable_qty) < 1.0:
                continue
            bars = bars_up_to(market_data.get(sym), as_of)
            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or (bars[-1].close if bars else pos.current_price))
            if px <= 0:
                continue
            avg_px = float(pos.avg_price or px)
            peak_px = max(float(pos.peak_price or 0.0), avg_px, px)
            hold_days = count_trading_days_since(bars, pos.entry_date, as_of) if pos.entry_date else 0
            stop_px = max(avg_px * (1.0 - hard_stop_pct / 100.0), float(pos.initial_stop_loss or 0.0))
            tp_px = avg_px * (1.0 + take_profit_pct / 100.0)
            trail_px = peak_px * (1.0 - trail_pct / 100.0)

            reasons: list[str] = []
            if px <= stop_px:
                reasons.append(f"stop_loss({px:.2f}<={stop_px:.2f})")
            elif px >= tp_px:
                reasons.append(f"take_profit({px:.2f}>={tp_px:.2f})")
            elif peak_px >= avg_px * (1.0 + trail_act_pct / 100.0) and px <= trail_px:
                reasons.append(f"trailing_stop({px:.2f}<={trail_px:.2f})")
            elif avoid_neg and context is not None and evaluate_why_catalyst(context, sym)["is_negative_catalyst"]:
                reasons.append("why_negative_catalyst_exit")
            elif hold_days >= max_hold:
                reasons.append(f"max_holding_days({hold_days}>={max_hold})")

            if reasons:
                qty = float(math.floor(float(pos.sellable_qty)))
                if qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym,
                        side="sell",
                        qty=qty,
                        price=px,
                        context=context,
                        target_weight=0.0,
                        rationale_summary=f"AfterHrs exit {sym}: {', '.join(reasons)}",
                        indicators={
                            "price": round(px, 4),
                            "stop_loss": round(stop_px, 4),
                            "target": round(tp_px, 4),
                            "holding_days": hold_days,
                        },
                        feeds_used=["meritz_orderbook", "market_data", "why_stock"],
                        confidence=0.88,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) After-market entry gates
        if not bool(params.get("enabled", False)) or not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "entries_disabled", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        win_ok, win_reason = self._in_aftermarket_entry_window(context)
        if not win_ok:
            record_diagnostic(context, self.strategy_id, {"status": win_reason, "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio) or not regime.allow_new_entries:
            record_diagnostic(context, self.strategy_id, {"status": "regime_or_account_blocked", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if context is not None and context.vix is not None and float(context.vix) > vix_max:
            record_diagnostic(context, self.strategy_id, {"status": f"vix_blocked:{context.vix:.1f}", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if is_live_or_paper and (context is None or not context.live_quote_details):
            record_diagnostic(context, self.strategy_id, {"status": "no_live_orderbook", "sells": len(sell_intents), "buys": 0})
            return sell_intents

        allocated_equity = self.strategy_allocated_equity(portfolio)
        if allocated_equity <= 0:
            return sell_intents

        owned_count = sum(
            1
            for s, p in portfolio.positions.items()
            if float(p.qty) > 0 and s not in exited and self.is_owned_by_strategy(p.owner_strategy_id, context=context)
        )
        _eff_max_pos, available_slots = resolve_available_slots(raw_max_positions, owned_count)
        if available_slots is not None and available_slots <= 0:
            return sell_intents

        # 3) Candidate universe
        top_pick_scores: dict[str, float] = {}
        if bool(params.get("use_top_picks", True)) and context is not None:
            for hz in ("short_term", "mid_term", "overall"):
                for item in context.top_picks.get(hz, []) or []:
                    if not isinstance(item, dict):
                        continue
                    ok, sc = effective_quant_pick_score(item, min_q_score)
                    if ok:
                        tkr = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
                        if tkr:
                            top_pick_scores[tkr] = max(top_pick_scores.get(tkr, 0.0), float(sc))

        liquid_seed = set(CROSS_SECTOR_LIQUID_SEED)
        candidates_pool: set[str] = set(liquid_seed) | set(top_pick_scores.keys())
        if context is not None and isinstance(context.why_stock_by_ticker, dict):
            for tkr in context.why_stock_by_ticker:
                s = str(tkr).strip().upper()
                if s:
                    candidates_pool.add(s)

        acct = portfolio.account_risk
        stopped_today = {s.strip().upper() for s in (acct.stopped_out_today if acct else set())}
        scored: list[dict[str, Any]] = []

        for sym in sorted(candidates_pool):
            if sym in exited or sym in stopped_today:
                continue
            if sym in portfolio.positions and float(portfolio.positions[sym].qty) > 0:
                continue
            if self.has_pending_order_for(portfolio, sym):
                continue

            why_info = evaluate_why_catalyst(context, sym) if context is not None else {
                "is_positive_catalyst": False,
                "is_negative_catalyst": False,
                "trigger_score": 0.0,
            }
            if avoid_neg and why_info["is_negative_catalyst"]:
                exclusions.append({"symbol": sym, "reason": "WHY_NEGATIVE_CATALYST"})
                continue

            detail = context.live_quote_details.get(sym) if context else None
            bars = bars_up_to(market_data.get(sym), as_of)
            if is_live_or_paper:
                if detail is None:
                    continue
                qv = validate_live_quote(
                    detail,
                    now_utc=(context.fetched_at or None) if context else None,
                    max_age_seconds=max_q_age,
                    max_spread_bps=max_spread,
                    require_timestamp=True,
                )
                if not qv.valid:
                    exclusions.append({"symbol": sym, "reason": f"INVALID_QUOTE:{','.join(qv.reasons)}"})
                    continue
                if not (detail.bid and detail.ask and detail.bid > 0 and detail.ask >= detail.bid):
                    exclusions.append({"symbol": sym, "reason": "NO_TWO_SIDED_ORDERBOOK"})
                    continue
                mid = (detail.bid + detail.ask) / 2.0
                spread_bps = ((detail.ask - detail.bid) / mid) * 10000.0 if mid > 0 else 9999.0
                if spread_bps > max_spread:
                    exclusions.append({"symbol": sym, "reason": f"WIDE_SPREAD:{spread_bps:.1f}bps"})
                    continue
                imb: float | None = None
                if detail.bid_qty and detail.ask_qty and detail.bid_qty > 0 and detail.ask_qty > 0:
                    imb = float(detail.bid_qty) / float(detail.ask_qty)
                px = float(detail.price)
                ref_close = float(detail.prev_close or (bars[-1].close if bars else 0.0))
            else:
                if not bars or len(bars) < 2:
                    continue
                px = float(bars[-1].close)
                ref_close = float(bars[-2].close)
                spread_bps = 20.0
                imb = 1.25

            if px <= 0 or ref_close <= 0:
                continue
            chg_pct = ((px / ref_close) - 1.0) * 100.0
            has_pos_cat = bool(why_info["is_positive_catalyst"])
            q_score = top_pick_scores.get(sym, 0.0)

            entry_mode: str | None = None
            score = 0.0
            eff_stop_pct = hard_stop_pct
            eff_tp_pct = take_profit_pct

            # Mode A: Catalyst / Earnings Drift (+2.5% .. +9.0%)
            if min_drift <= chg_pct <= max_drift:
                if not has_pos_cat and q_score <= 0:
                    exclusions.append({"symbol": sym, "reason": "AFTERHOURS_DRIFT_NO_CATALYST"})
                    continue
                if imb is not None and imb < min_imb:
                    exclusions.append({"symbol": sym, "reason": f"WEAK_BOOK_IMBALANCE:{imb:.2f}"})
                    continue
                entry_mode = "catalyst_drift"
                score = 55.0 + min(18.0, chg_pct * 2.4)
                if has_pos_cat and bool(params.get("use_why_catalyst_bonus", True)):
                    score += 18.0 + min(7.0, float(why_info.get("trigger_score") or 0.0) / 50.0)
                if q_score > 0:
                    score += min(10.0, max(0.0, (q_score - 75.0) * 0.5))
                if imb is not None and imb >= 1.15:
                    score += min(6.0, (imb - 1.0) * 4.0)
                score -= min(10.0, spread_bps * 0.14)

            # Mode B: Catalyst-free Oversold Whipsaw Bounce (-6.5% .. -3.0%) on liquid large-caps
            elif enable_bounce and (min_dip <= chg_pct <= max_dip) and sym in liquid_seed:
                if spread_bps > max_bounce_spread:
                    exclusions.append({"symbol": sym, "reason": f"BOUNCE_WIDE_SPREAD:{spread_bps:.1f}bps"})
                    continue
                sma50 = calc_sma(bars, 50) if bars else None
                if sma50 is not None and ref_close < sma50:
                    exclusions.append({"symbol": sym, "reason": "BOUNCE_BELOW_SMA50"})
                    continue
                entry_mode = "oversold_bounce"
                eff_stop_pct = bounce_stop_pct
                eff_tp_pct = bounce_tp_pct
                score = 52.0 + min(18.0, abs(chg_pct) * 3.0)
                if q_score > 0:
                    score += 8.0
                if imb is not None and imb >= 1.0:
                    score += min(6.0, imb * 2.5)
                score -= min(10.0, spread_bps * 0.16)
            else:
                continue

            atr = calc_atr(bars, 14) if bars else None
            stop_loss = (
                max(px * (1.0 - eff_stop_pct / 100.0), px - atr_stop_mult * atr)
                if atr
                else px * (1.0 - eff_stop_pct / 100.0)
            )
            target_px = px * (1.0 + eff_tp_pct / 100.0)
            scored.append(
                {
                    "symbol": sym,
                    "mode": entry_mode,
                    "price": px,
                    "chg_pct": round(chg_pct, 2),
                    "spread_bps": round(spread_bps, 1),
                    "imbalance": round(imb, 2) if imb is not None else None,
                    "catalyst": has_pos_cat,
                    "quant_score": round(q_score, 1),
                    "score": round(score, 2),
                    "stop_loss": round(stop_loss, 4),
                    "target": round(target_px, 4),
                }
            )

        scored.sort(key=lambda x: (-x["score"], x["symbol"]))
        buy_intents: list[OrderIntent] = []

        for cand in (scored if available_slots is None else scored[:available_slots]):
            px = cand["price"]
            alloc_usd = min(allocated_equity * pos_size_pct * regime.size_multiplier, projected_bp)
            qty = float(math.floor(alloc_usd / (px * (1.0 + buffer_rate))))
            if qty < 1.0 or qty * px < min_order_usd:
                continue
            projected_bp = max(0.0, projected_bp - qty * px * (1.0 + buffer_rate))
            feeds = ["meritz_orderbook", "market_data"]
            if cand["catalyst"]:
                feeds.append("why_stock")
            if cand["quant_score"] > 0:
                feeds.append("stock_api")
            buy_intents.append(
                self.build_intent(
                    symbol=cand["symbol"],
                    side="buy",
                    qty=qty,
                    price=px,
                    context=context,
                    order_type="01",
                    target_weight=pos_size_pct * regime.size_multiplier,
                    rationale_summary=(
                        f"AfterHrs {cand['mode']} buy {cand['symbol']}: chg={cand['chg_pct']:+.2f}%, "
                        f"spread={cand['spread_bps']:.1f}bps, score={cand['score']:.1f}"
                    ),
                    indicators={
                        "afterhours_mode": cand["mode"],
                        "afterhours_change_pct": cand["chg_pct"],
                        "spread_bps": cand["spread_bps"],
                        "orderbook_imbalance": cand["imbalance"],
                        "why_catalyst": cand["catalyst"],
                        "quant_score": cand["quant_score"],
                        "stop_loss": cand["stop_loss"],
                        "target": cand["target"],
                        "entry_reference": round(px, 4),
                    },
                    feeds_used=feeds,
                    confidence=min(0.92, max(0.58, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(
            context,
            self.strategy_id,
            {
                "status": "ok",
                "regime": regime.regime,
                "candidates": scored[:8],
                "exclusions": exclusions[:12],
                "sells": len(sell_intents),
                "buys": len(buy_intents),
            },
        )
        return sell_intents + buy_intents
