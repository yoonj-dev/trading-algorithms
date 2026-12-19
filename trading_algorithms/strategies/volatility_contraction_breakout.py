"""Volatility Contraction Pattern (VCP) Breakout strategy (`volatility_contraction_breakout`).

Distinct from generic Swing Trend Following: requires a Stage-2 uptrend (price > SMA50 > SMA150),
progressive volatility contraction (ATR contraction ratio + tight Bollinger Band width + shallow
base pullback + volume dry-up during consolidation), and a high-volume pivot breakout (3~30d hold).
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
    calc_bollinger_bands,
    calc_highest_high,
    calc_return_pct,
    calc_sma,
    count_trading_days_since,
    record_diagnostic,
    resolve_available_slots,
)
from trading_algorithms.universe import CROSS_SECTOR_LIQUID_SEED


class VolatilityContractionBreakoutStrategy(BaseStrategy):
    """VCP volatility-squeeze pivot breakout strategy (3~30 trading days)."""

    strategy_id = "volatility_contraction_breakout"
    display_name = "변동성 수축 후 돌파 (VCP)"
    holding_horizon = "vcp_swing_3_30d"
    overnight_hold_policy = "hold_overnight_with_base_stop"
    description = (
        "Detects Stage-2 uptrend volatility contraction (ATR squeeze, tight BB width, shallow base, "
        "volume dry-up) followed by high-volume pivot resistance breakout."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "capital_allocation_pct": 0.15,
        "universe": list(CROSS_SECTOR_LIQUID_SEED),
        "max_positions": 4,
        "position_size_pct": 0.25,
        "max_atr_contraction_ratio": 0.85,  # recent ATR(10) / prior ATR(20) <= 0.85
        "max_bb_width_pct": 14.0,
        "max_base_depth_pct": 18.0,
        "min_breakout_vol_ratio": 1.30,
        "base_lookback_days": 15,
        "min_rs_vs_spy_20d": 0.0,
        "max_stop_loss_pct": 7.0,
        "max_holding_days": 30,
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
        raw_max_positions = params.get("max_positions", 4)
        pos_size_pct = max(0.05, float(params.get("position_size_pct", 0.25)))
        max_atr_ratio = float(params.get("max_atr_contraction_ratio", 0.85))
        max_bb_w = float(params.get("max_bb_width_pct", 14.0))
        max_base_depth = float(params.get("max_base_depth_pct", 18.0))
        min_bo_vol = float(params.get("min_breakout_vol_ratio", 1.30))
        base_lb = max(5, int(params.get("base_lookback_days", 15)))
        min_rs20 = float(params.get("min_rs_vs_spy_20d", 0.0))
        max_stop_pct = max(1.0, float(params.get("max_stop_loss_pct", 7.0)))
        max_hold = max(5, int(params.get("max_holding_days", 30)))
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

        # 1) Exits: base-low breakdown, failed breakout, trend loss, max hold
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
            sma50 = calc_sma(bars, 50) if bars else None
            hold_days = count_trading_days_since(bars, pos.entry_date, as_of) if pos.entry_date else 0
            stop_px = max(avg_px * (1.0 - max_stop_pct / 100.0), float(pos.initial_stop_loss or 0.0))

            reasons: list[str] = []
            if px <= stop_px:
                reasons.append(f"vcp_base_stop({px:.2f}<={stop_px:.2f})")
            elif hold_days >= 3 and sma50 is not None and px < sma50:
                reasons.append(f"stage2_trend_lost({px:.2f}<sma50={sma50:.2f})")
            elif hold_days >= max_hold:
                reasons.append(f"max_holding_days({hold_days}>={max_hold})")

            if reasons:
                qty = float(math.floor(float(pos.sellable_qty)))
                if qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym, side="sell", qty=qty, price=px, context=context,
                        target_weight=0.0,
                        rationale_summary=f"VCP exit {sym}: {', '.join(reasons)}",
                        indicators={"price": round(px, 4), "stop_loss": round(stop_px, 4), "holding_days": hold_days},
                        feeds_used=["market_data"],
                        confidence=0.88,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) Entry gates
        if not bool(params.get("enabled", False)) or not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "entries_disabled", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context) or not regime.allow_new_entries:
            return sell_intents
        if not self.market_data_allows_entry(context):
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

        spy_bars = bars_up_to(market_data.get("SPY"), as_of)
        spy_ret20 = calc_return_pct(spy_bars, 20) or 0.0

        scored: list[dict[str, Any]] = []
        for sym in universe:
            if sym in portfolio.positions and float(portfolio.positions[sym].qty) > 0:
                continue
            if sym in exited or self.has_pending_order_for(portfolio, sym):
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            if len(bars) < 55:
                continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or bars[-1].close)
            if px <= 0:
                continue

            # Stage-2 uptrend requirement (distinct from generic fast/slow MA)
            sma50 = calc_sma(bars, 50)
            sma150 = calc_sma(bars, min(150, len(bars)))
            if sma50 is None or sma150 is None or not (px > sma50 and sma50 >= sma150 * 0.99):
                continue

            # Progressive volatility contraction on prior consolidation bars (bars[:-1])
            prior = bars[:-1]
            if len(prior) < max(35, base_lb + 15):
                continue
            atr_recent = calc_atr(prior, 10)
            atr_earlier = calc_atr(prior[:-10], 15) if len(prior) >= 26 else None
            if atr_recent is None or atr_earlier is None or atr_earlier <= 0:
                continue
            atr_ratio = atr_recent / atr_earlier
            if atr_ratio > max_atr_ratio:
                exclusions.append({"symbol": sym, "reason": f"NO_ATR_CONTRACTION:{atr_ratio:.2f}"})
                continue

            bb = calc_bollinger_bands(prior, 20, 2.0)
            if bb is None or bb[3] > max_bb_w:
                exclusions.append({"symbol": sym, "reason": f"WIDE_BB_WIDTH:{bb[3] if bb else 0:.1f}%"})
                continue

            base_bars = prior[-base_lb:]
            pivot_high = max(b.high for b in base_bars)
            base_low = min(b.low for b in base_bars)
            hh60 = calc_highest_high(prior, min(60, len(prior))) or pivot_high
            base_depth_pct = ((hh60 - base_low) / hh60) * 100.0 if hh60 > 0 else 0.0
            if base_depth_pct > max_base_depth:
                exclusions.append({"symbol": sym, "reason": f"DEEP_BASE:{base_depth_pct:.1f}%"})
                continue

            # Pivot resistance breakout on current bar/live price
            if px <= pivot_high:
                continue

            # Volume dry-up in base + breakout volume surge (P0: no fabricated 1.5x fallback when volume missing)
            base_vols = [b.volume for b in base_bars if math.isfinite(b.volume) and b.volume > 0]
            last_vol = bars[-1].volume if (math.isfinite(bars[-1].volume) and bars[-1].volume > 0) else 0.0
            if last_vol <= 0 and context is not None and sym in context.live_quote_details:
                q_det = context.live_quote_details[sym]
                if (
                    q_det.volume is not None
                    and math.isfinite(q_det.volume)
                    and q_det.volume > 0
                    and str(q_det.volume_scope or "consolidated").strip().lower() != "partial_exchange"
                ):
                    last_vol = float(q_det.volume)
            if not base_vols or last_vol <= 0:
                exclusions.append({"symbol": sym, "reason": "MISSING_VOLUME_DATA"})
                continue
            avg_base_vol = sum(base_vols) / float(len(base_vols))
            if avg_base_vol <= 0:
                exclusions.append({"symbol": sym, "reason": "MISSING_VOLUME_DATA"})
                continue
            vol_ratio = last_vol / avg_base_vol
            if vol_ratio < min_bo_vol:
                exclusions.append({"symbol": sym, "reason": f"WEAK_BREAKOUT_VOL:{vol_ratio:.2f}x"})
                continue

            rs20 = (calc_return_pct(bars, 20) or 0.0) - spy_ret20
            if rs20 < min_rs20:
                exclusions.append({"symbol": sym, "reason": f"NEGATIVE_RS20:{rs20:.2f}%"})
                continue

            stop_loss = max(base_low, px * (1.0 - max_stop_pct / 100.0))
            vcp_score = min(100.0, (1.0 - atr_ratio) * 60.0 + max(0.0, max_bb_w - bb[3]) * 2.0 + vol_ratio * 15.0 + rs20 * 1.5 + 30.0)
            candidates_diag.append({"symbol": sym, "score": round(vcp_score, 2), "atr_ratio": round(atr_ratio, 2), "bb_width_pct": round(bb[3], 2), "vol_ratio": round(vol_ratio, 2), "pivot": round(pivot_high, 2)})
            scored.append({"symbol": sym, "price": px, "score": vcp_score, "stop_loss": round(stop_loss, 4), "pivot": round(pivot_high, 4), "atr_ratio": round(atr_ratio, 2), "bb_w": round(bb[3], 2), "vol_ratio": round(vol_ratio, 2)})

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
                    rationale_summary=f"VCP breakout {cand['symbol']}: px={px:.2f}>pivot={cand['pivot']:.2f}, ATR_ratio={cand['atr_ratio']}, BBw={cand['bb_w']}%, vol={cand['vol_ratio']}x",
                    indicators={"vcp_score": round(cand["score"], 2), "stop_loss": cand["stop_loss"], "pivot_high": cand["pivot"], "atr_contraction_ratio": cand["atr_ratio"], "bb_width_pct": cand["bb_w"], "breakout_vol_ratio": cand["vol_ratio"]},
                    feeds_used=["market_data"],
                    confidence=min(0.95, max(0.62, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(context, self.strategy_id, {"status": "ok", "regime": regime.regime, "candidates": candidates_diag, "exclusions": exclusions, "sells": len(sell_intents), "buys": len(buy_intents)})
        return sell_intents + buy_intents
