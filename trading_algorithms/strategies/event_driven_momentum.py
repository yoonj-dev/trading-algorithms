"""News & Event-Driven Momentum strategy (`event_driven_momentum`).

Captures intraday~5 trading-day price reactions to major fresh corporate/industry catalysts
(large_contract, guidance_raise, new_product, fda_approval, buyback, analyst_upgrade).
- Accepts structured / AI-analyzed news events via `context.news_events`.
- Filters duplicates, stale reposts, unverified rumors, and already priced-in events.
- NEVER buys on news score alone — requires actual positive price & volume reaction (VWAP/RVOL).
- Blocks new entries cleanly whenever fresh news data is absent (exits remain active).
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.data_quality import is_point_in_time_available, parse_iso_utc, validate_live_quote
from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_atr,
    count_trading_days_since,
    record_diagnostic,
    resolve_available_slots,
)
from trading_algorithms.universe import compute_rvol

ALLOWED_EVENT_TYPES: frozenset[str] = frozenset({
    "large_contract",
    "guidance_raise",
    "new_product",
    "fda_approval",
    "buyback",
    "analyst_upgrade",
    "m_and_a",
})


class EventDrivenMomentumStrategy(BaseStrategy):
    """News & corporate catalyst momentum strategy (intraday~5d, AI-news ready)."""

    strategy_id = "event_driven_momentum"
    display_name = "뉴스·이벤트 모멘텀"
    holding_horizon = "event_intraday_to_5d"
    overnight_hold_policy = "hold_up_to_5d_with_stop"
    description = (
        "Trades verified, fresh high-impact corporate catalysts (contracts, guidance, FDA, "
        "buybacks, upgrades) confirmed by live price & volume reaction; halts entries without news."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "capital_allocation_pct": 0.12,
        "max_positions": 0,
        "position_size_pct": 0.30,
        "min_event_score": 70.0,
        "min_credibility": 0.70,
        "min_novelty": 0.60,
        "min_relevance": 0.70,
        "min_sentiment": 0.40,
        "max_news_age_hours": 24.0,
        "min_price_reaction_pct": 1.5,
        "max_price_reaction_pct": 10.0,
        "min_rvol": 1.3,
        "require_above_vwap": True,
        "hard_stop_pct": 4.5,
        "take_profit_pct": 10.0,
        "atr_stop_mult": 1.6,
        "trailing_stop_pct": 2.5,
        "max_holding_days": 5,
        "max_spread_bps": 40.0,
        "max_quote_age_seconds": 180.0,
        "allow_extended_entries": False,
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
        min_ev_score = float(params.get("min_event_score", 70.0))
        min_cred = float(params.get("min_credibility", 0.70))
        min_nov = float(params.get("min_novelty", 0.60))
        min_rel = float(params.get("min_relevance", 0.70))
        min_sent = float(params.get("min_sentiment", 0.40))
        max_age_h = float(params.get("max_news_age_hours", 24.0))
        min_rxn = float(params.get("min_price_reaction_pct", 1.5))
        max_rxn = float(params.get("max_price_reaction_pct", 10.0))
        min_rvol = float(params.get("min_rvol", 1.3))
        req_vwap = bool(params.get("require_above_vwap", True))
        hard_stop_pct = max(1.0, float(params.get("hard_stop_pct", 4.5)))
        tp_pct = max(0.0, float(params.get("take_profit_pct", 10.0)))
        atr_stop_mult = float(params.get("atr_stop_mult", 1.6))
        trail_pct = float(params.get("trailing_stop_pct", 2.5))
        max_hold = max(1, int(params.get("max_holding_days", 5)))
        raw_max_positions = params.get("max_positions", 0)
        pos_size_pct = max(0.05, float(params.get("position_size_pct", 0.30)))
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

        # 1) Exits on owned positions
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            if self.has_pending_order_for(portfolio, sym, side="sell") or float(pos.sellable_qty) < 1.0:
                continue
            bars = bars_up_to(market_data.get(sym), as_of)
            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or (bars[-1].close if bars else pos.current_price))
            vwap = metrics["vwap"]
            if px <= 0:
                continue
            avg_px = float(pos.avg_price or px)
            peak_px = max(float(pos.peak_price or 0.0), avg_px, px)
            hold_days = count_trading_days_since(bars, pos.entry_date, as_of) if pos.entry_date else 0
            stop_px = max(avg_px * (1.0 - hard_stop_pct / 100.0), float(pos.initial_stop_loss or 0.0))
            target_px = avg_px * (1.0 + tp_pct / 100.0) if (avg_px > 0 and tp_pct > 0) else None
            trail_px = peak_px * (1.0 - trail_pct / 100.0)

            reasons: list[str] = []
            if px <= stop_px:
                reasons.append(f"event_stop_loss({px:.2f}<={stop_px:.2f})")
            elif target_px is not None and px >= target_px:
                reasons.append(f"event_take_profit({px:.2f}>={target_px:.2f})")
            elif peak_px >= avg_px * 1.025 and px <= trail_px:
                reasons.append(f"event_trailing_stop({px:.2f}<={trail_px:.2f})")
            elif hold_days >= 1 and vwap is not None and px < vwap and px < avg_px * 0.99:
                reasons.append("event_price_reversal_below_vwap")
            elif hold_days >= max_hold:
                reasons.append(f"max_holding_days({hold_days}>={max_hold})")

            if reasons:
                qty = float(math.floor(float(pos.sellable_qty)))
                if qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym, side="sell", qty=qty, price=px, context=context,
                        target_weight=0.0,
                        rationale_summary=f"EventMom exit {sym}: {', '.join(reasons)}",
                        indicators={"price": round(px, 4), "stop_loss": round(stop_px, 4), "holding_days": hold_days},
                        feeds_used=["market_data", "news_events"],
                        confidence=0.88,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) Entry gates — strictly block new entries if news data is absent!
        if not bool(params.get("enabled", False)) or not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "entries_disabled", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context) or not regime.allow_new_entries:
            return sell_intents
        if not self.market_data_allows_entry(context):
            return sell_intents

        news_events = (context.news_events if context else []) or []
        if not news_events:
            record_diagnostic(context, self.strategy_id, {"status": "blocked_no_news_data", "sells": len(sell_intents), "buys": 0})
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

        now_dt = parse_iso_utc(context.fetched_at) if (context and context.fetched_at) else None
        acct = portfolio.account_risk
        stopped_today = {s.strip().upper() for s in (acct.stopped_out_today if acct else set())}

        best_by_sym: dict[str, dict[str, Any]] = {}
        for ev in news_events:
            if not isinstance(ev, dict):
                continue
            sym = str(ev.get("symbol") or ev.get("ticker") or "").strip().upper()
            if not sym or sym in exited or sym in stopped_today:
                continue
            if sym in portfolio.positions and float(portfolio.positions[sym].qty) > 0:
                continue
            if self.has_pending_order_for(portfolio, sym):
                continue

            ev_type = str(ev.get("event_type") or "").strip().lower()
            if ev_type not in ALLOWED_EVENT_TYPES:
                exclusions.append({"symbol": sym, "reason": f"UNSUPPORTED_EVENT_TYPE:{ev_type}"})
                continue
            if bool(ev.get("is_duplicate", False)):
                exclusions.append({"symbol": sym, "reason": "DUPLICATE_ARTICLE"})
                continue
            if bool(ev.get("is_rumor", False)):
                exclusions.append({"symbol": sym, "reason": "UNVERIFIED_RUMOR"})
                continue
            if bool(ev.get("priced_in", False)):
                exclusions.append({"symbol": sym, "reason": "ALREADY_PRICED_IN"})
                continue

            # Strict point-in-time availability gating (blocks future or un-timestamped news in live/paper)
            avail_raw = ev.get("available_at") or ev.get("published_at")
            pub_raw = ev.get("published_at")
            pit_ok, pit_reason = is_point_in_time_available(
                as_of=as_of,
                available_at=avail_raw,
                event_date=ev.get("date") or (str(pub_raw)[:10] if pub_raw else None),
                now_utc=now_dt,
                max_age_hours=max_age_h,
                require_timestamp=is_live_or_paper,
            )
            if not pit_ok:
                exclusions.append({"symbol": sym, "reason": f"STALE_OR_FUTURE_NEWS:{pit_reason}"})
                continue
            # Also check published_at separately if available_at was later
            if pub_raw and avail_raw and pub_raw != avail_raw:
                pub_dt = parse_iso_utc(pub_raw)
                if pub_dt is not None and now_dt is not None and (now_dt - pub_dt).total_seconds() < -60.0:
                    exclusions.append({"symbol": sym, "reason": "FUTURE_PUBLISHED_AT_LOOKAHEAD"})
                    continue

            importance = float(ev.get("importance") or 0.0)
            credibility = float(ev.get("credibility") or 0.0)
            novelty = float(ev.get("novelty") or 0.0)
            relevance = float(ev.get("relevance") or 0.0)
            sentiment = float(ev.get("sentiment") or 0.0)
            impact = float(ev.get("expected_impact") or importance)
            if credibility < min_cred or novelty < min_nov or relevance < min_rel or sentiment < min_sent:
                exclusions.append({"symbol": sym, "reason": "LOW_NEWS_QUALITY_OR_SENTIMENT"})
                continue

            ev_score = (importance * 0.30 + credibility * 0.20 + novelty * 0.20 + relevance * 0.15 + max(0.0, sentiment) * 0.15) * 100.0
            if ev_score < min_ev_score:
                exclusions.append({"symbol": sym, "reason": f"LOW_EVENT_SCORE:{ev_score:.1f}"})
                continue

            # Require actual price & volume confirmation (NEVER buy on news score alone!)
            detail = context.live_quote_details.get(sym) if context else None
            if detail is not None:
                qv = validate_live_quote(detail, now_utc=(context.fetched_at or None) if context else None, max_age_seconds=max_q_age, max_spread_bps=max_spread, require_timestamp=is_live_or_paper)
                if not qv.valid:
                    exclusions.append({"symbol": sym, "reason": f"INVALID_QUOTE:{','.join(qv.reasons)}"})
                    continue

            bars = bars_up_to(market_data.get(sym), as_of)
            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or (bars[-1].close if bars else 0.0))
            day_chg = metrics["change_pct"]
            vwap = metrics["vwap"]
            if px <= 0 or day_chg is None:
                exclusions.append({"symbol": sym, "reason": "NO_PRICE_REACTION_DATA"})
                continue
            if day_chg < min_rxn or day_chg > max_rxn:
                exclusions.append({"symbol": sym, "reason": f"PRICE_REACTION_OUT_OF_RANGE:{day_chg:.2f}%"})
                continue
            if req_vwap and vwap is not None and px < vwap:
                exclusions.append({"symbol": sym, "reason": "BELOW_VWAP"})
                continue

            rvol = compute_rvol(detail, bars) if (detail is not None and bars) else None
            if rvol is not None and rvol < min_rvol:
                exclusions.append({"symbol": sym, "reason": f"LOW_RVOL:{rvol:.2f}"})
                continue

            atr = calc_atr(bars, 14) if bars else None
            stop_loss = max(px * (1.0 - hard_stop_pct / 100.0), px - atr_stop_mult * atr) if atr else px * (1.0 - hard_stop_pct / 100.0)
            target_level = round(px * (1.0 + tp_pct / 100.0), 4) if tp_pct > 0 else None
            cand = {
                "symbol": sym, "price": px, "score": round(ev_score, 2),
                "event_type": ev_type, "day_chg": round(day_chg, 2), "rvol": rvol,
                "stop_loss": round(stop_loss, 4), "target": target_level, "impact": round(impact, 2),
            }
            if sym not in best_by_sym or cand["score"] > best_by_sym[sym]["score"]:
                best_by_sym[sym] = cand

        scored = sorted(best_by_sym.values(), key=lambda x: (-x["score"], x["symbol"]))
        candidates_diag = [{"symbol": c["symbol"], "score": c["score"], "event_type": c["event_type"], "day_chg": c["day_chg"]} for c in scored]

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
                    rationale_summary=f"EventMom buy {cand['symbol']} [{cand['event_type']}]: evScore={cand['score']:.1f}, rxn={cand['day_chg']:+.1f}%",
                    indicators={
                        "event_score": cand["score"],
                        "event_type": cand["event_type"],
                        "price_reaction_pct": cand["day_chg"],
                        "rvol": cand["rvol"],
                        "stop_loss": cand["stop_loss"],
                        "target": cand["target"],
                        "trailing_stop_pct": trail_pct,
                        "size_multiplier": round(float(regime.size_multiplier), 4),
                    },
                    feeds_used=["news_events", "live_quotes", "market_data"],
                    confidence=min(0.94, max(0.60, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(context, self.strategy_id, {"status": "ok", "regime": regime.regime, "candidates": candidates_diag, "exclusions": exclusions, "sells": len(sell_intents), "buys": len(buy_intents)})
        return sell_intents + buy_intents
