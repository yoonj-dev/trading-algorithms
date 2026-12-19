"""Opening Range Breakout (ORB) intraday aggressive strategy (`opening_range_breakout`).

Uses 5m/15m/30m regular-session opening price ranges (`context.opening_ranges`) combined with
time-of-day RVOL, VWAP, market/sector RS, spread/gap filters, and range-based RRR.
Default policy: same-day intraday flatten (no overnight holding).
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.data_quality import validate_live_quote
from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_atr,
    record_diagnostic,
    resolve_available_slots,
)
from trading_algorithms.universe import compute_rvol, get_gics_sector


class OpeningRangeBreakoutStrategy(BaseStrategy):
    """Intraday Opening Range Breakout (5m/15m/30m) with same-day flatten."""

    strategy_id = "opening_range_breakout"
    display_name = "장 초반 돌파 (ORB)"
    holding_horizon = "intraday_only"
    overnight_hold_policy = "flatten_before_close"
    description = (
        "Intraday opening range (5/15/30m) breakout strategy with premarket gap/liquidity/spread "
        "filters, VWAP & RVOL confirmation, range-based RRR, and EOD flatten."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "capital_allocation_pct": 0.12,
        "orb_window_minutes": 15,  # 5 | 15 | 30
        "max_positions": 3,
        "position_size_pct": 0.30,
        "min_rvol": 1.25,
        "max_premarket_gap_pct": 8.0,
        "min_premarket_gap_pct": -2.0,
        "max_chase_above_orb_pct": 2.0,
        "min_range_pct": 0.35,
        "max_range_pct": 4.5,
        "min_risk_reward": 1.5,
        "target_range_mult": 2.0,
        "max_spread_bps": 35.0,
        "allow_extended_entries": False,
        "max_quote_age_seconds": 120.0,
        "atr_stop_mult": 1.2,
        "trailing_stop_pct": 1.5,
        "flatten_minutes_before_close": 15,
        "enforce_position_ownership": True,
        "use_unsettled_sell_proceeds": False,
    }

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        orb_win = int(params.get("orb_window_minutes", 15))
        min_rvol = float(params.get("min_rvol", 1.25))
        max_gap = float(params.get("max_premarket_gap_pct", 8.0))
        min_gap = float(params.get("min_premarket_gap_pct", -2.0))
        max_chase = float(params.get("max_chase_above_orb_pct", 2.0))
        min_rng_pct = float(params.get("min_range_pct", 0.35))
        max_rng_pct = float(params.get("max_range_pct", 4.5))
        min_rrr = float(params.get("min_risk_reward", 1.5))
        tp_mult = float(params.get("target_range_mult", 2.0))
        max_spread = float(params.get("max_spread_bps", 35.0))
        max_q_age = float(params.get("max_quote_age_seconds", 120.0))
        trail_pct = float(params.get("trailing_stop_pct", 1.5))
        flatten_mins = int(params.get("flatten_minutes_before_close", 15))
        raw_max_positions = params.get("max_positions", 3)
        pos_size_pct = max(0.05, float(params.get("position_size_pct", 0.30)))
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        regime = evaluate_market_regime(as_of, market_data, context)
        ms = (context.market_session if context else {}) or {}
        mins_to_close = ms.get("minutes_to_regular_close")
        near_eod = mins_to_close is not None and float(mins_to_close) <= float(flatten_mins)

        opening_ranges = (context.opening_ranges if context else {}) or {}
        buffer_rate = 0.0020
        min_order_usd = 25.0
        projected_bp = self.effective_buying_power(portfolio)
        sell_intents: list[OrderIntent] = []
        exited: set[str] = set()
        exclusions: list[dict[str, Any]] = []
        candidates_diag: list[dict[str, Any]] = []

        # 1) Exits on owned positions (failed breakout, stop, trailing, EOD flatten)
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            if self.has_pending_order_for(portfolio, sym, side="sell") or float(pos.sellable_qty) < 1.0:
                continue
            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or pos.current_price)
            vwap = metrics["vwap"]
            if px <= 0:
                continue
            avg_px = float(pos.avg_price or px)
            peak_px = max(float(pos.peak_price or 0.0), avg_px, px)
            orb_meta = opening_ranges.get(sym) if isinstance(opening_ranges.get(sym), dict) else {}
            orb_high = float(orb_meta.get("high") or 0.0)
            stop_px = float(pos.initial_stop_loss or (avg_px * 0.985))
            trail_stop = peak_px * (1.0 - trail_pct / 100.0)

            reasons: list[str] = []
            if near_eod:
                reasons.append("eod_intraday_flatten")
            elif px <= stop_px:
                reasons.append(f"orb_stop_loss({px:.2f}<={stop_px:.2f})")
            elif orb_high > 0 and px < orb_high * 0.997 and (vwap is None or px < vwap):
                reasons.append(f"failed_orb_breakout({px:.2f}<{orb_high:.2f})")
            elif peak_px >= avg_px * 1.015 and px <= trail_stop:
                reasons.append(f"trailing_stop({px:.2f}<={trail_stop:.2f})")

            if reasons:
                qty = float(math.floor(float(pos.sellable_qty)))
                if qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym, side="sell", qty=qty, price=px, context=context,
                        target_weight=0.0,
                        rationale_summary=f"ORB exit {sym}: {', '.join(reasons)}",
                        indicators={"price": round(px, 4), "stop_loss": round(stop_px, 4), "orb_high": orb_high, "exit_stage": "signal_emitted"},
                        feeds_used=["live_quotes", "opening_ranges"],
                        confidence=0.92,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) Entry gates
        if near_eod or not bool(params.get("enabled", False)) or not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "entries_blocked_disabled_or_eod", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context) or not regime.allow_new_entries:
            return sell_intents
        if not self.market_data_allows_entry(context):
            return sell_intents
        if not opening_ranges:
            record_diagnostic(context, self.strategy_id, {"status": "no_opening_range_data", "sells": len(sell_intents), "buys": 0})
            return sell_intents

        allocated_equity = self.strategy_allocated_equity(portfolio)
        if allocated_equity <= 0:
            return sell_intents

        owned_count = sum(
            1 for s, p in portfolio.positions.items()
            if float(p.qty) > 0 and self.is_owned_by_strategy(p.owner_strategy_id, context=context)
        )
        _eff_max_pos, available_slots = resolve_available_slots(raw_max_positions, owned_count)
        if available_slots is not None and available_slots <= 0:
            return sell_intents

        spy_chg = float(compute_intraday_metrics("SPY", as_of, market_data, context)["change_pct"] or 0.0)
        acct = portfolio.account_risk
        stopped_today = {s.strip().upper() for s in (acct.stopped_out_today if acct else set())}

        scored: list[dict[str, Any]] = []
        for raw_sym, orb in sorted(opening_ranges.items()):
            sym = raw_sym.strip().upper()
            if not isinstance(orb, dict) or sym in exited or sym in stopped_today:
                continue
            if sym in portfolio.positions and float(portfolio.positions[sym].qty) > 0:
                continue
            if self.has_pending_order_for(portfolio, sym):
                continue

            orb_high = float(orb.get("high") or 0.0)
            orb_low = float(orb.get("low") or 0.0)
            if orb_high <= 0 or orb_low <= 0 or orb_high <= orb_low:
                continue
            gap_pct = float(orb.get("premarket_gap_pct") or 0.0)
            if gap_pct > max_gap or gap_pct < min_gap:
                exclusions.append({"symbol": sym, "reason": f"EXCESSIVE_GAP:{gap_pct:.2f}%"})
                continue

            detail = context.live_quote_details.get(sym) if context else None
            if detail is not None:
                qv = validate_live_quote(detail, now_utc=(context.fetched_at or None) if context else None, max_age_seconds=max_q_age, max_spread_bps=max_spread, require_timestamp=is_live_or_paper)
                if not qv.valid:
                    exclusions.append({"symbol": sym, "reason": f"INVALID_QUOTE:{','.join(qv.reasons)}"})
                    continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or 0.0)
            vwap = metrics["vwap"]
            day_chg = float(metrics["change_pct"] or 0.0)
            if px <= 0:
                continue

            # Must break above ORB high without over-chasing
            if px <= orb_high:
                continue
            chase_pct = ((px / orb_high) - 1.0) * 100.0
            if chase_pct > max_chase:
                exclusions.append({"symbol": sym, "reason": f"OVER_CHASED_ABOVE_ORB:{chase_pct:.2f}%"})
                continue
            if vwap is not None and px < vwap:
                exclusions.append({"symbol": sym, "reason": "BELOW_VWAP"})
                continue

            rng_w = orb_high - orb_low
            rng_pct = (rng_w / orb_high) * 100.0
            if rng_pct < min_rng_pct or rng_pct > max_rng_pct:
                exclusions.append({"symbol": sym, "reason": f"ORB_RANGE_OUT_OF_BOUNDS:{rng_pct:.2f}%"})
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            rvol = compute_rvol(detail, bars) if detail is not None else orb.get("rvol")
            if rvol is not None and float(rvol) < min_rvol:
                exclusions.append({"symbol": sym, "reason": f"LOW_RVOL:{float(rvol):.2f}"})
                continue

            atr = calc_atr(bars, 14) if bars else None
            stop_loss = max(orb_low, px - float(params.get("atr_stop_mult", 1.2)) * atr) if atr else orb_low
            target_px = orb_high + tp_mult * rng_w
            rt_cost = px * 0.0018
            risk_ps = (px - stop_loss) + rt_cost
            reward_ps = max(0.0, (target_px - px) - rt_cost)
            rrr = (reward_ps / risk_ps) if risk_ps > 0 else 0.0
            if rrr < min_rrr:
                exclusions.append({"symbol": sym, "reason": f"LOW_RRR:{rrr:.2f}"})
                continue

            rs_vs_spy = day_chg - spy_chg
            sec_etf = get_gics_sector(sym)
            sec_chg = float(compute_intraday_metrics(sec_etf, as_of, market_data, context)["change_pct"] or 0.0) if sec_etf else 0.0
            orb_score = min(100.0, 50.0 + rs_vs_spy * 4.0 + sec_chg * 3.0 + (float(rvol or 1.5)) * 10.0 + rrr * 5.0)
            candidates_diag.append({"symbol": sym, "score": round(orb_score, 2), "orb_high": orb_high, "orb_low": orb_low, "rrr": round(rrr, 2), "rvol": rvol})
            scored.append({"symbol": sym, "price": px, "score": orb_score, "stop_loss": round(stop_loss, 4), "target": round(target_px, 4), "rrr": round(rrr, 2), "orb_high": orb_high, "orb_low": orb_low, "rvol": rvol})

        scored.sort(key=lambda x: (-x["score"], x["symbol"]))
        buy_intents: list[OrderIntent] = []
        for cand in (scored if available_slots is None else scored[:available_slots]):
            px = cand["price"]
            alloc_usd = min(allocated_equity * pos_size_pct * regime.size_multiplier, projected_bp)
            qty = float(math.floor(alloc_usd / (px * (1.0 + buffer_rate))))
            if qty < 1.0 or qty * px < min_order_usd:
                continue
            projected_bp = max(0.0, projected_bp - qty * px * (1.0 + buffer_rate))
            buy_intents.append(
                self.build_intent(
                    symbol=cand["symbol"], side="buy", qty=qty, price=px, context=context,
                    target_weight=pos_size_pct * regime.size_multiplier,
                    rationale_summary=f"ORB({orb_win}m) buy {cand['symbol']}: px={px:.2f}>orbH={cand['orb_high']:.2f}, rrr={cand['rrr']:.2f}, score={cand['score']:.1f}",
                    indicators={"orb_score": round(cand["score"], 2), "orb_window_minutes": orb_win, "orb_high": cand["orb_high"], "orb_low": cand["orb_low"], "stop_loss": cand["stop_loss"], "target": cand["target"], "rrr": cand["rrr"], "rvol": cand["rvol"]},
                    feeds_used=["live_quotes", "opening_ranges", "market_data"],
                    confidence=min(0.95, max(0.60, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(context, self.strategy_id, {"status": "ok", "regime": regime.regime, "candidates": candidates_diag, "exclusions": exclusions, "sells": len(sell_intents), "buys": len(buy_intents)})
        return sell_intents + buy_intents
