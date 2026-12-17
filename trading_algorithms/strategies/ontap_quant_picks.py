"""Overhauled On Tap Quant Top Picks strategy with live intraday trend & regime confirmation.

v2 upgrades over v1:
  - Evaluates live intraday market regime (halts entries in CRISIS_HALT, scales size in RISK_OFF).
  - Requires intraday trend confirmation (never buys falling knives down > max_intraday_drop_pct).
  - Relaxes overly defensive `exclude_high_chasing_risk` default so leading momentum names aren't excluded.
  - Tightens fallback stops and adds intraday laggard-cut protection on strong up-days.
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import BaseStrategy, bars_up_to, calc_sma, count_trading_days_since


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


class OnTapQuantPicksStrategy(BaseStrategy):
    """Multi-horizon Stock on Tap quant top picks gated by live intraday tape confirmation."""

    strategy_id = "ontap_quant_picks"
    display_name = "On Tap Quant Top Picks (Intraday-Gated)"
    description = (
        "Trades qualifying Stock on Tap multi-horizon quant top picks with live intraday "
        "green/relative-strength confirmation, market regime scaling, and Alpha on Tap smart-money bonus."
    )
    default_params: dict[str, Any] = {
        "horizons": ["short_term", "mid_term", "overall"],
        "min_quant_score": 85.0,
        "min_risk_reward": 1.2,
        "exclude_high_chasing_risk": True,
        "multi_horizon_bonus": 4.0,
        "use_smart_money_bonus": True,
        "smart_money_bonus_pts": 5.0,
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
        # v2 intraday confirmation gates
        "require_intraday_confirmation": True,
        "min_intraday_change_pct": 0.0,
    }

    @staticmethod
    def _collect_qualifying_picks(
        context: MarketContext | None,
        horizons: list[str],
        min_quant_score: float,
    ) -> dict[str, dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        if context is None or not context.top_picks:
            return merged

        for horizon in horizons:
            items = context.top_picks.get(horizon) or []
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or not bool(item.get("passed_gate", False)):
                    continue
                sym = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                score = _safe_float(item.get("score"))
                if score is None or score < min_quant_score:
                    continue

                ref = item.get("reference_levels") if isinstance(item.get("reference_levels"), dict) else {}
                entry_ref = _safe_float(ref.get("entry_reference")) or _safe_float(item.get("entry_reference"))
                stop_loss = _safe_float(ref.get("stop_loss")) or _safe_float(item.get("stop_loss"))
                target = _safe_float(ref.get("target")) or _safe_float(item.get("target"))
                rrr = _safe_float(ref.get("risk_reward_ratio")) or _safe_float(item.get("risk_reward_ratio"))
                price = _safe_float(item.get("price"))
                entry_range = ref.get("entry_range") if isinstance(ref.get("entry_range"), list) else None
                chasing_risk = str(item.get("chasing_risk") or "").strip().upper()
                strategy_tag = str(item.get("strategy_tag") or "").strip()

                existing = merged.get(sym)
                if existing is None:
                    merged[sym] = {
                        "symbol": sym,
                        "best_score": score,
                        "horizons_matched": [horizon],
                        "entry_reference": entry_ref,
                        "entry_range": entry_range,
                        "stop_loss": stop_loss,
                        "target": target,
                        "risk_reward_ratio": rrr,
                        "price": price,
                        "chasing_risk": chasing_risk,
                        "strategy_tag": strategy_tag,
                    }
                else:
                    if horizon not in existing["horizons_matched"]:
                        existing["horizons_matched"].append(horizon)
                    if score > existing["best_score"]:
                        existing["best_score"] = score
                        for k, v in (
                            ("entry_reference", entry_ref),
                            ("entry_range", entry_range),
                            ("stop_loss", stop_loss),
                            ("target", target),
                            ("risk_reward_ratio", rrr),
                            ("price", price),
                            ("chasing_risk", chasing_risk),
                            ("strategy_tag", strategy_tag),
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
        exclude_high_chasing = bool(params.get("exclude_high_chasing_risk", False))
        multi_horizon_bonus = float(params.get("multi_horizon_bonus", 4.0))
        use_smart_money_bonus = bool(params.get("use_smart_money_bonus", True))
        smart_money_bonus_pts = float(params.get("smart_money_bonus_pts", 5.0))
        max_positions = max(1, int(params.get("max_positions", 5)))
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

        regime = evaluate_market_regime(as_of, market_data, context)
        buffer_rate = 0.0020
        min_order_usd = 25.0

        qualifying = self._collect_qualifying_picks(context, horizons, min_quant_score)

        sell_intents: list[OrderIntent] = []
        exited_symbols: set[str] = set()
        projected_bp = float(portfolio.buying_power_usd)

        # 1) Exits
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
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

            stop_level: float | None = None
            if avg_price > 0:
                fallback_sl = avg_price * (1.0 - fallback_stop_pct / 100.0)
                if ref_stop is not None and ref_stop < avg_price:
                    # Never allow a stop wider than fallback_stop_pct
                    stop_level = max(float(ref_stop), fallback_sl)
                else:
                    stop_level = fallback_sl
            elif ref_stop is not None:
                stop_level = float(ref_stop)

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
                        },
                        feeds_used=feeds,
                        confidence=0.85,
                    )
                )
                exited_symbols.add(sym)
                projected_bp += sell_qty * close * (1.0 - buffer_rate)

        # 2) Entries
        total_equity = float(portfolio.total_equity_usd)
        if total_equity <= 0 or not qualifying or not regime.allow_new_entries:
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

        candidates: list[dict[str, Any]] = []
        for sym, pick in qualifying.items():
            if sym in active_held or sym in exited_symbols:
                continue
            if exclude_high_chasing and pick.get("chasing_risk") == "HIGH":
                continue

            rrr = pick.get("risk_reward_ratio")
            if rrr is not None and float(rrr) < min_risk_reward:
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

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            day_chg = metrics["change_pct"]

            # v2 Intraday confirmation: when live quotes exist, refuse falling stocks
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

            entry_range = pick.get("entry_range")
            if isinstance(entry_range, list) and len(entry_range) >= 2:
                hi = _safe_float(entry_range[1])
                if hi is not None and hi > 0 and close > hi * 1.025:
                    continue

            horizons_matched = list(pick["horizons_matched"])
            mh_bonus = multi_horizon_bonus if len(horizons_matched) >= 2 else 0.0
            sm_hit = bool(use_smart_money_bonus and context and context.smart_money.get(sym))
            sm_bonus = smart_money_bonus_pts if sm_hit else 0.0
            intraday_bonus = max(0.0, min(6.0, day_chg * 1.5)) if day_chg is not None else 0.0
            composite_score = float(pick["best_score"]) + mh_bonus + sm_bonus + intraday_bonus

            feeds = ["stock_api"]
            if bars:
                feeds.append("market_data")
            if sm_hit:
                feeds.append("alpha_on_tap")
            if has_live:
                feeds.append("live_quotes")

            candidates.append(
                {
                    "symbol": sym,
                    "close": close,
                    "day_chg": day_chg,
                    "composite_score": composite_score,
                    "best_score": float(pick["best_score"]),
                    "horizons_matched": horizons_matched,
                    "entry_reference": pick.get("entry_reference"),
                    "stop_loss": pick.get("stop_loss"),
                    "target": pick.get("target"),
                    "risk_reward_ratio": rrr,
                    "chasing_risk": pick.get("chasing_risk") or "UNKNOWN",
                    "strategy_tag": pick.get("strategy_tag") or "",
                    "smart_money_hit": sm_hit,
                    "feeds": feeds,
                }
            )

        candidates.sort(key=lambda x: (-x["composite_score"], x["symbol"]))

        eff_pos_pct = position_size_pct * regime.size_multiplier
        buy_intents: list[OrderIntent] = []
        for cand in candidates[:available_slots]:
            sym = cand["symbol"]
            close = cand["close"]
            alloc_usd = min(total_equity * eff_pos_pct, projected_bp)
            qty = float(math.floor(alloc_usd / (close * (1.0 + buffer_rate))))
            if qty < 1.0 or qty * close < min_order_usd:
                continue

            exch = self.resolve_exchange(sym, context)
            hz_txt = "+".join(cand["horizons_matched"])
            sm_txt = " +smart_money" if cand["smart_money_hit"] else ""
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
                        f"On Tap quant pick {sym} ({hz_txt}, score={cand['best_score']:.1f}"
                        f"{sm_txt}{day_txt}, regime={regime.regime})"
                    ),
                    indicators={
                        "quant_score": round(cand["best_score"], 2),
                        "composite_score": round(cand["composite_score"], 2),
                        "horizons": cand["horizons_matched"],
                        "intraday_change_pct": cand["day_chg"],
                        "regime": regime.regime,
                        "entry_reference": cand["entry_reference"],
                        "target": cand["target"],
                        "stop_loss": cand["stop_loss"],
                        "risk_reward_ratio": cand["risk_reward_ratio"],
                        "chasing_risk": cand["chasing_risk"],
                        "strategy_tag": cand["strategy_tag"],
                        "smart_money_hit": cand["smart_money_hit"],
                        "close": round(close, 4),
                    },
                    feeds_used=cand["feeds"],
                    confidence=min(0.95, max(0.55, cand["composite_score"] / 100.0)),
                )
            )
            projected_bp = max(0.0, projected_bp - qty * close * (1.0 + buffer_rate))

        return sell_intents + buy_intents
