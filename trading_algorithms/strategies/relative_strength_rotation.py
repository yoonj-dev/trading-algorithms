"""Relative Strength Rotation strategy (`relative_strength_rotation`).

Concentrates into the top 3~5 market leaders using multi-horizon (5/10/20/60d) relative strength
vs SPY, sector momentum, proximity to highs, volume surge, and auxiliary quant/earnings revisions.
Applies entry-rank vs exit-rank hysteresis plus volatility/cost hurdle to avoid churn (3~20d hold).
"""

from __future__ import annotations

import math
from typing import Any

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
from trading_algorithms.universe import CROSS_SECTOR_LIQUID_SEED, get_gics_sector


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
        "use_quant_bonus": True,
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
        universe = [str(s).strip().upper() for s in (params.get("universe") or CROSS_SECTOR_LIQUID_SEED) if str(s).strip()]
        entry_top_n = max(1, min(6, int(params.get("entry_top_n", 4))))
        exit_rank_th = max(entry_top_n + 1, int(params.get("exit_rank_threshold", 8)))
        min_hold = max(0, int(params.get("min_holding_days", 3)))
        max_hold = max(min_hold + 1, int(params.get("max_holding_days", 20)))
        min_rs_score = float(params.get("min_rs_score", 45.0))
        hard_stop_pct = max(1.0, float(params.get("hard_stop_pct", 6.5)))
        atr_stop_mult = float(params.get("atr_stop_mult", 2.0))
        use_quant = bool(params.get("use_quant_bonus", True))
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        regime = evaluate_market_regime(as_of, market_data, context)
        spy_bars = bars_up_to(market_data.get("SPY"), as_of)
        spy_rets = {lb: (calc_return_pct(spy_bars, lb) or 0.0) for lb in (5, 10, 20, 60)}

        # Quant bonus lookup
        quant_scores: dict[str, float] = {}
        if use_quant and context and context.top_picks:
            for hz in ("short_term", "mid_term", "overall"):
                for item in context.top_picks.get(hz, []) or []:
                    if isinstance(item, dict) and item.get("passed_gate"):
                        t = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
                        sc = float(item.get("score") or 0.0)
                        if t and sc > quant_scores.get(t, 0.0):
                            quant_scores[t] = sc

        # Rank all universe candidates
        ranked: list[dict[str, Any]] = []
        for sym in universe:
            bars = bars_up_to(market_data.get(sym), as_of)
            if len(bars) < 22:
                continue
            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or bars[-1].close)
            if px <= 0:
                continue

            rs5 = (calc_return_pct(bars, 5) or 0.0) - spy_rets[5]
            rs10 = (calc_return_pct(bars, 10) or 0.0) - spy_rets[10]
            rs20 = (calc_return_pct(bars, 20) or 0.0) - spy_rets[20]
            rs60 = ((calc_return_pct(bars, 60) or rs20) - spy_rets[60]) if len(bars) > 60 else rs20

            sec_etf = get_gics_sector(sym)
            sec_bars = bars_up_to(market_data.get(sec_etf), as_of) if sec_etf else []
            sec_mom20 = calc_return_pct(sec_bars, 20) or 0.0

            hh60 = calc_highest_high(bars, min(60, len(bars))) or px
            high_prox = (px / hh60) if hh60 > 0 else 0.0  # 1.0 = at 60d high

            vol5 = sum(b.volume for b in bars[-5:]) / 5.0 if len(bars) >= 5 else 0.0
            vol20 = sum(b.volume for b in bars[-20:]) / 20.0 if len(bars) >= 20 else 0.0
            vol_surge = (vol5 / vol20) if vol20 > 0 else 1.0

            sma20 = calc_sma(bars, 20)
            q_bonus = min(10.0, max(0.0, (quant_scores.get(sym, 0.0) - 80.0) * 0.5))
            rs_composite = (
                (rs5 * 0.20 + rs10 * 0.25 + rs20 * 0.35 + rs60 * 0.20) * 2.5
                + sec_mom20 * 0.8
                + max(0.0, high_prox - 0.85) * 100.0
                + max(0.0, min(2.0, vol_surge) - 1.0) * 10.0
                + q_bonus
                + 40.0
            )
            atr = calc_atr(bars, 14)
            ranked.append({
                "symbol": sym, "price": px, "score": round(rs_composite, 2),
                "rs20": round(rs20, 2), "high_prox": round(high_prox, 3),
                "vol_surge": round(vol_surge, 2), "sma20": sma20, "atr": atr,
                "above_sma20": bool(sma20 is None or px >= sma20),
            })

        ranked.sort(key=lambda x: (-x["score"], x["symbol"]))
        rank_by_sym = {item["symbol"]: idx + 1 for idx, item in enumerate(ranked)}
        info_by_sym = {item["symbol"]: item for item in ranked}

        buffer_rate = 0.0020
        min_order_usd = 25.0
        projected_bp = self.effective_buying_power(portfolio)
        sell_intents: list[OrderIntent] = []
        exited: set[str] = set()

        # 1) Exits with rank hysteresis & trend/stop protection
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            if self.has_pending_order_for(portfolio, sym, side="sell") or float(pos.sellable_qty) < 1.0:
                continue
            bars = bars_up_to(market_data.get(sym), as_of)
            info = info_by_sym.get(sym)
            px = float(info["price"]) if info else float(pos.current_price)
            if px <= 0:
                continue
            avg_px = float(pos.avg_price or px)
            atr = info["atr"] if info else (calc_atr(bars, 14) if bars else None)
            hold_days = count_trading_days_since(bars, pos.entry_date, as_of) if pos.entry_date else min_hold
            stop_px = max(avg_px * (1.0 - hard_stop_pct / 100.0), avg_px - atr_stop_mult * atr) if atr else avg_px * (1.0 - hard_stop_pct / 100.0)
            if pos.initial_stop_loss and pos.initial_stop_loss > 0:
                stop_px = max(stop_px, float(pos.initial_stop_loss))

            cur_rank = rank_by_sym.get(sym, 999)
            reasons: list[str] = []
            if px <= stop_px:
                reasons.append(f"stop_loss({px:.2f}<={stop_px:.2f})")
            elif hold_days >= min_hold:
                if cur_rank > exit_rank_th:
                    reasons.append(f"rank_drop({cur_rank}>{exit_rank_th})")
                elif info and not info["above_sma20"] and info["rs20"] < 0:
                    reasons.append("trend_and_rs_breakdown")
                elif hold_days >= max_hold and cur_rank > entry_top_n:
                    reasons.append(f"max_hold_rotate({hold_days}d, rank={cur_rank})")

            if reasons:
                qty = float(math.floor(float(pos.sellable_qty)))
                if qty >= 1.0:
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
        if not self.account_risk_allows_entry(portfolio) or not regime.allow_new_entries:
            return sell_intents
        if is_live_or_paper and (context is None or not (context.live_quotes or context.live_quote_details)):
            return sell_intents

        allocated_equity = self.strategy_allocated_equity(portfolio)
        if allocated_equity <= 0:
            return sell_intents

        owned_held = {
            s.strip().upper() for s, p in portfolio.positions.items()
            if float(p.qty) > 0 and self.is_owned_by_strategy(p.owner_strategy_id, context=context)
        }
        available_slots = max(0, entry_top_n - len(owned_held))
        if available_slots <= 0:
            return sell_intents

        slot_weight = (1.0 / float(entry_top_n)) * regime.size_multiplier
        buy_intents: list[OrderIntent] = []
        for cand in ranked[:entry_top_n]:
            if len(buy_intents) >= available_slots:
                break
            sym = cand["symbol"]
            if sym in owned_held or sym in exited or self.has_pending_order_for(portfolio, sym):
                continue
            if cand["score"] < min_rs_score or not cand["above_sma20"]:
                continue
            px = cand["price"]
            alloc_usd = min(allocated_equity * slot_weight, projected_bp)
            qty = float(math.floor(alloc_usd / (px * (1.0 + buffer_rate))))
            if qty < 1.0 or qty * px < min_order_usd:
                continue
            projected_bp = max(0.0, projected_bp - qty * px * (1.0 + buffer_rate))
            atr = cand["atr"]
            stop_loss = max(px * (1.0 - hard_stop_pct / 100.0), px - atr_stop_mult * atr) if atr else px * (1.0 - hard_stop_pct / 100.0)
            buy_intents.append(
                self.build_intent(
                    symbol=sym, side="buy", qty=qty, price=px, context=context,
                    target_weight=slot_weight,
                    rationale_summary=f"RS Rotation buy {sym} (rank #{rank_by_sym[sym]}): score={cand['score']:.1f}, RS20={cand['rs20']:+.1f}%, highProx={cand['high_prox']:.2f}",
                    indicators={"rs_score": cand["score"], "rank": rank_by_sym[sym], "rs20_pct": cand["rs20"], "high_prox": cand["high_prox"], "vol_surge": cand["vol_surge"], "stop_loss": round(stop_loss, 4)},
                    feeds_used=["market_data"],
                    confidence=min(0.94, max(0.60, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(context, self.strategy_id, {"status": "ok", "regime": regime.regime, "top_ranked": ranked[:6], "sells": len(sell_intents), "buys": len(buy_intents)})
        return sell_intents + buy_intents
