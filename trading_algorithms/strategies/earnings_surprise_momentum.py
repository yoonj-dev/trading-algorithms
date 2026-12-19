"""Post-Earnings Announcement Drift (PEAD) momentum strategy (`earnings_surprise_momentum`).

Captures sustained 1~20 trading-day drift after positive EPS/revenue surprises and guidance upgrades,
strictly using point-in-time announced data (no look-ahead) and confirming post-announcement
price stabilization, RVOL, relative strength vs SPY, and VWAP hold before entry.
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.data_quality import is_point_in_time_available, validate_live_quote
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
from trading_algorithms.universe import compute_rvol


class EarningsSurpriseMomentumStrategy(BaseStrategy):
    """Event-driven PEAD short/swing strategy capturing sustained post-earnings drift."""

    strategy_id = "earnings_surprise_momentum"
    display_name = "실적 서프라이즈 추종 (PEAD)"
    holding_horizon = "event_swing_1_20d"
    overnight_hold_policy = "hold_overnight_with_atr_stop"
    description = (
        "Point-in-time post-earnings announcement drift strategy evaluating EPS/revenue beat, "
        "guidance upgrade, post-earnings gap stabilization, RVOL, RS vs SPY, and VWAP hold."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "capital_allocation_pct": 0.15,
        "max_positions": 4,
        "position_size_pct": 0.25,
        "min_eps_surprise_pct": 5.0,
        "min_rev_surprise_pct": 1.5,
        "min_revenue_growth_pct": 5.0,
        "min_gap_pct": 2.0,
        "max_gap_pct": 18.0,
        "min_rvol": 1.3,
        "require_above_vwap": True,
        "min_rs_vs_spy_pct": 1.0,
        "max_from_open_chase_pct": 6.0,
        "min_stabilization_close_loc": 0.50,
        "atr_period": 14,
        "atr_stop_mult": 1.8,
        "atr_trail_mult": 2.2,
        "max_stop_loss_pct": 7.5,
        "max_holding_days": 20,
        "max_announcement_age_days": 5,
        "cooldown_days": 2,
        "max_spread_bps": 40.0,
        "max_quote_age_seconds": 180.0,
        "enforce_position_ownership": True,
        "use_unsettled_sell_proceeds": False,
    }

    @staticmethod
    def _is_point_in_time_available(
        announced_date: str | None,
        as_of: str,
        max_age_days: int,
        *,
        available_at: str | None = None,
        announcement_session: str | None = None,
        context: MarketContext | None = None,
    ) -> bool:
        ok, _reason = is_point_in_time_available(
            as_of=as_of,
            available_at=available_at,
            event_date=announced_date,
            now_utc=(context.fetched_at if context else None),
            announcement_session=announcement_session,
            market_session=(context.market_session if context else None),
            max_age_days=max_age_days * 2,
            require_timestamp=False,
        )
        return ok

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        atr_period = max(2, int(params.get("atr_period", 14)))
        atr_stop_mult = float(params.get("atr_stop_mult", 1.8))
        atr_trail_mult = float(params.get("atr_trail_mult", 2.2))
        max_stop_pct = max(1.0, float(params.get("max_stop_loss_pct", 7.5)))
        max_hold_days = max(1, int(params.get("max_holding_days", 20)))
        max_ann_age = max(1, int(params.get("max_announcement_age_days", 5)))
        min_eps = float(params.get("min_eps_surprise_pct", 5.0))
        min_rev = float(params.get("min_rev_surprise_pct", 1.5))
        min_growth = float(params.get("min_revenue_growth_pct", 5.0))
        min_gap = float(params.get("min_gap_pct", 2.0))
        max_gap = float(params.get("max_gap_pct", 18.0))
        min_rvol = float(params.get("min_rvol", 1.3))
        req_vwap = bool(params.get("require_above_vwap", True))
        min_rs = float(params.get("min_rs_vs_spy_pct", 1.0))
        max_chase = float(params.get("max_from_open_chase_pct", 6.0))
        min_close_loc = float(params.get("min_stabilization_close_loc", 0.50))
        raw_max_positions = params.get("max_positions", 4)
        pos_size_pct = max(0.05, float(params.get("position_size_pct", 0.25)))
        max_spread = float(params.get("max_spread_bps", 40.0))
        max_q_age = float(params.get("max_quote_age_seconds", 180.0))
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        regime = evaluate_market_regime(as_of, market_data, context)
        buffer_rate = 0.0020
        min_order_usd = 25.0
        projected_bp = self.effective_buying_power(portfolio)
        sell_intents: list[OrderIntent] = []
        exited: set[str] = set()
        exclusions: list[dict[str, Any]] = []
        candidates_diag: list[dict[str, Any]] = []

        # 1) Exits on owned positions (always runs even when enabled=False)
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
            atr = calc_atr(bars, atr_period) if bars else None
            sma10 = calc_sma(bars, 10) if bars else None
            avg_px = float(pos.avg_price or px)
            peak_px = max(float(pos.peak_price or 0.0), avg_px, px)
            hold_days = count_trading_days_since(bars, pos.entry_date, as_of) if pos.entry_date else 0

            floor_stop = avg_px * (1.0 - max_stop_pct / 100.0)
            hard_stop = max(floor_stop, avg_px - atr_stop_mult * atr) if atr else floor_stop
            if pos.initial_stop_loss and pos.initial_stop_loss > 0:
                hard_stop = max(hard_stop, float(pos.initial_stop_loss))
            trail_stop = max(hard_stop, peak_px - atr_trail_mult * atr) if atr else hard_stop

            reasons: list[str] = []
            if px <= hard_stop:
                reasons.append(f"atr_hard_stop({px:.2f}<={hard_stop:.2f})")
            elif hold_days >= 1 and px <= trail_stop and peak_px > avg_px * 1.02:
                reasons.append(f"trailing_stop({px:.2f}<={trail_stop:.2f})")
            elif hold_days >= 3 and sma10 is not None and px < sma10 and px < avg_px * 1.01:
                reasons.append(f"momentum_fade_below_sma10({px:.2f}<{sma10:.2f})")
            elif hold_days >= max_hold_days:
                reasons.append(f"max_holding_days({hold_days}>={max_hold_days})")

            if reasons:
                qty = float(math.floor(float(pos.sellable_qty)))
                if qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym, side="sell", qty=qty, price=px, context=context,
                        target_weight=0.0,
                        rationale_summary=f"PEAD exit {sym}: {', '.join(reasons)}",
                        indicators={"price": round(px, 4), "hard_stop": round(hard_stop, 4), "trail_stop": round(trail_stop, 4), "holding_days": hold_days},
                        feeds_used=["market_data", "earnings_results"],
                        confidence=0.88,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) Entry gates
        if not bool(params.get("enabled", False)) or not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "entries_disabled_or_session_closed", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context) or not regime.allow_new_entries:
            record_diagnostic(context, self.strategy_id, {"status": "blocked_by_risk_or_regime", "regime": regime.regime, "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.market_data_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "blocked_missing_live_quotes", "sells": len(sell_intents), "buys": 0})
            return sell_intents

        earnings_results = (context.earnings_results if context else {}) or {}
        if not earnings_results:
            record_diagnostic(context, self.strategy_id, {"status": "no_point_in_time_earnings_data", "sells": len(sell_intents), "buys": 0})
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

        spy_metrics = compute_intraday_metrics("SPY", as_of, market_data, context)
        spy_chg = float(spy_metrics["change_pct"] or 0.0)
        acct = portfolio.account_risk
        stopped_today = {s.strip().upper() for s in (acct.stopped_out_today if acct else set())}

        scored: list[dict[str, Any]] = []
        for raw_sym, er in sorted(earnings_results.items()):
            sym = raw_sym.strip().upper()
            if not isinstance(er, dict) or sym in exited or sym in stopped_today:
                continue
            if sym in portfolio.positions and float(portfolio.positions[sym].qty) > 0:
                continue
            if self.has_pending_order_for(portfolio, sym):
                continue

            avail_ts = er.get("available_at") or er.get("announced_at") or er.get("published_at")
            ann_sess = er.get("announcement_session") or er.get("timing")
            if not self._is_point_in_time_available(
                er.get("announced_date"),
                as_of,
                max_ann_age,
                available_at=avail_ts,
                announcement_session=ann_sess,
                context=context,
            ):
                exclusions.append({"symbol": sym, "reason": "EARNINGS_NOT_POINT_IN_TIME_OR_STALE"})
                continue

            eps_surp = float(er.get("eps_surprise_pct") or 0.0)
            rev_surp = float(er.get("revenue_surprise_pct") or 0.0)
            rev_growth = float(er.get("revenue_growth_yoy_pct") or 0.0)
            guidance = str(er.get("guidance") or "maintained").strip().lower()
            if guidance == "lowered":
                exclusions.append({"symbol": sym, "reason": "GUIDANCE_LOWERED"})
                continue
            if eps_surp < min_eps or rev_surp < min_rev:
                exclusions.append({"symbol": sym, "reason": "SURPRISE_BELOW_THRESHOLD"})
                continue
            if rev_growth < min_growth and guidance != "raised":
                exclusions.append({"symbol": sym, "reason": "LOW_GROWTH_WITHOUT_RAISED_GUIDANCE"})
                continue

            detail = context.live_quote_details.get(sym) if context else None
            if detail is not None:
                qv = validate_live_quote(detail, now_utc=(context.fetched_at or None) if context else None, max_age_seconds=max_q_age, max_spread_bps=max_spread, require_timestamp=is_live_or_paper)
                if not qv.valid:
                    exclusions.append({"symbol": sym, "reason": f"INVALID_QUOTE:{','.join(qv.reasons)}"})
                    continue

            bars = bars_up_to(market_data.get(sym), as_of)
            if len(bars) < max(5, atr_period + 1):
                exclusions.append({"symbol": sym, "reason": "INSUFFICIENT_BARS"})
                continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or bars[-1].close)
            day_chg = metrics["change_pct"]
            from_open = metrics["from_open_pct"]
            vwap = metrics["vwap"]
            if px <= 0:
                continue

            # Post-earnings gap & stabilization (prevent blind chase right after announcement)
            prev_close = bars[-2].close if len(bars) >= 2 else bars[-1].open
            open_px = (detail.open_price if (detail and detail.open_price) else bars[-1].open) or prev_close
            gap_pct = ((open_px / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
            if gap_pct < min_gap or gap_pct > max_gap:
                exclusions.append({"symbol": sym, "reason": f"GAP_OUT_OF_RANGE:{gap_pct:.2f}%"})
                continue
            if from_open is not None and (from_open < -1.5 or from_open > max_chase):
                exclusions.append({"symbol": sym, "reason": f"UNSTABLE_OR_CHASED_FROM_OPEN:{from_open:.2f}%"})
                continue
            if req_vwap and vwap is not None and px < vwap:
                exclusions.append({"symbol": sym, "reason": "BELOW_VWAP"})
                continue

            # Stabilization check on bar close location when intraday open/high/low available
            last_b = bars[-1]
            rng = max(0.0, last_b.high - last_b.low)
            if rng > 1e-9 and ((last_b.close - last_b.low) / rng) + 1e-9 < min_close_loc:
                exclusions.append({"symbol": sym, "reason": "FAILED_STABILIZATION_CLOSE_LOC"})
                continue

            rvol = compute_rvol(detail if detail is not None else last_b.volume, bars[:-1])
            if rvol is not None and rvol < min_rvol:
                exclusions.append({"symbol": sym, "reason": f"LOW_RVOL:{rvol:.2f}"})
                continue

            rs_vs_spy = (float(day_chg) - spy_chg) if day_chg is not None else gap_pct
            if rs_vs_spy < min_rs:
                exclusions.append({"symbol": sym, "reason": f"WEAK_RS:{rs_vs_spy:.2f}%"})
                continue

            atr = calc_atr(bars, atr_period)
            if atr is None or atr <= 0:
                continue
            stop_loss = max(px * (1.0 - max_stop_pct / 100.0), px - atr_stop_mult * atr)
            guidance_bonus = 15.0 if guidance == "raised" else 0.0
            pead_score = min(100.0, eps_surp * 1.5 + rev_surp * 2.5 + guidance_bonus + max(0.0, rs_vs_spy) * 2.0 + (rvol or 1.5) * 5.0)
            candidates_diag.append({"symbol": sym, "score": round(pead_score, 2), "eps_surprise_pct": eps_surp, "rev_surprise_pct": rev_surp, "guidance": guidance, "gap_pct": round(gap_pct, 2), "rvol": rvol})
            scored.append({"symbol": sym, "price": px, "score": pead_score, "stop_loss": round(stop_loss, 4), "eps_surp": eps_surp, "rev_surp": rev_surp, "guidance": guidance, "gap_pct": round(gap_pct, 2), "rvol": rvol, "rs": round(rs_vs_spy, 2)})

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
                    rationale_summary=f"PEAD buy {cand['symbol']}: EPS+{cand['eps_surp']:.1f}%, Rev+{cand['rev_surp']:.1f}%, guidance={cand['guidance']}, gap={cand['gap_pct']:+.1f}%, score={cand['score']:.1f}",
                    indicators={"pead_score": round(cand["score"], 2), "stop_loss": cand["stop_loss"], "eps_surprise_pct": cand["eps_surp"], "revenue_surprise_pct": cand["rev_surp"], "guidance": cand["guidance"], "gap_pct": cand["gap_pct"], "rvol": cand["rvol"], "rs_vs_spy": cand["rs"]},
                    feeds_used=["market_data", "earnings_results", "live_quotes"],
                    confidence=min(0.95, max(0.60, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(context, self.strategy_id, {"status": "ok", "regime": regime.regime, "candidates": candidates_diag, "exclusions": exclusions, "sells": len(sell_intents), "buys": len(buy_intents)})
        return sell_intents + buy_intents
