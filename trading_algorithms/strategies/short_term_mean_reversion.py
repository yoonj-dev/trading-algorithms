"""Short-Term Mean Reversion strategy (`short_term_mean_reversion`).

Captures 1~5 trading-day rebounds after abnormal oversold selloffs using RSI(2)/RSI(5),
Bollinger Bands, and ATR-normalized drop, strictly requiring stabilization/bounce confirmation
(never buying blind oversold knives) and strictly forbidding averaging down / martingale.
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
    calc_bollinger_bands,
    calc_return_pct,
    calc_rsi,
    calc_sma,
    count_trading_days_since,
    record_diagnostic,
    resolve_available_slots,
)
from trading_algorithms.universe import CROSS_SECTOR_LIQUID_SEED, compute_avg_dollar_volume, get_gics_sector


class ShortTermMeanReversionStrategy(BaseStrategy):
    """Short-term oversold rebound strategy (1~5 trading days, strictly no martingale)."""

    strategy_id = "short_term_mean_reversion"
    display_name = "급락 후 반등 (Mean Reversion)"
    holding_horizon = "short_reversion_1_5d"
    overnight_hold_policy = "hold_overnight_with_strict_stop"
    description = (
        "Captures short-term mean reversion using RSI(2)/RSI(5), Bollinger Band lower breach, "
        "ATR drop multiple, fundamental/structural-risk screening, and bounce confirmation."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "capital_allocation_pct": 0.12,
        "universe": list(CROSS_SECTOR_LIQUID_SEED),
        "max_positions": 3,
        "position_size_pct": 0.30,
        "rsi2_max": 15.0,
        "rsi5_max": 28.0,
        "bb_period": 20,
        "bb_std": 2.0,
        "min_atr_drop_mult": 1.8,
        "min_avg_dollar_volume_usd": 20_000_000.0,
        "require_bounce_confirmation": True,
        "min_bounce_from_low_pct": 0.5,
        "hard_stop_pct": 4.0,
        "atr_stop_mult": 1.5,
        "max_holding_days": 5,
        "cooldown_days": 2,
        "max_spread_bps": 40.0,
        "max_quote_age_seconds": 180.0,
        "allow_averaging_down": False,  # Immutable policy: no martingale / averaging down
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
        rsi2_max = float(params.get("rsi2_max", 15.0))
        rsi5_max = float(params.get("rsi5_max", 28.0))
        bb_period = max(10, int(params.get("bb_period", 20)))
        bb_std = float(params.get("bb_std", 2.0))
        min_atr_drop = float(params.get("min_atr_drop_mult", 1.8))
        min_adv = float(params.get("min_avg_dollar_volume_usd", 20_000_000.0))
        req_bounce = bool(params.get("require_bounce_confirmation", True))
        min_bounce = float(params.get("min_bounce_from_low_pct", 0.5))
        hard_stop_pct = max(1.0, float(params.get("hard_stop_pct", 4.0)))
        atr_stop_mult = float(params.get("atr_stop_mult", 1.5))
        max_hold_days = max(1, int(params.get("max_holding_days", 5)))
        raw_max_positions = params.get("max_positions", 3)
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
            if px <= 0:
                continue
            avg_px = float(pos.avg_price or px)
            atr = calc_atr(bars, 14) if bars else None
            sma5 = calc_sma(bars, 5) if bars else None
            bb = calc_bollinger_bands(bars, bb_period, bb_std) if bars else None
            hold_days = count_trading_days_since(bars, pos.entry_date, as_of) if pos.entry_date else 0

            stop_px = avg_px * (1.0 - hard_stop_pct / 100.0)
            if atr is not None and atr > 0:
                stop_px = max(stop_px, avg_px - atr_stop_mult * atr)
            if pos.initial_stop_loss and pos.initial_stop_loss > 0:
                stop_px = max(stop_px, float(pos.initial_stop_loss))

            reasons: list[str] = []
            if px <= stop_px:
                reasons.append(f"stop_loss({px:.2f}<={stop_px:.2f})")
            elif sma5 is not None and px >= sma5 and px > avg_px:
                reasons.append(f"mean_reversion_sma5({px:.2f}>={sma5:.2f})")
            elif bb is not None and px >= bb[0] and px > avg_px:
                reasons.append(f"mean_reversion_bb_mid({px:.2f}>={bb[0]:.2f})")
            elif hold_days >= max_hold_days:
                reasons.append(f"max_holding_days({hold_days}>={max_hold_days})")

            if reasons:
                qty = float(math.floor(float(pos.sellable_qty)))
                if qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym, side="sell", qty=qty, price=px, context=context,
                        target_weight=0.0,
                        rationale_summary=f"MeanRev exit {sym}: {', '.join(reasons)}",
                        indicators={"price": round(px, 4), "stop_loss": round(stop_px, 4), "sma5": round(sma5, 4) if sma5 else None, "holding_days": hold_days},
                        feeds_used=["market_data"],
                        confidence=0.90,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) Entry gates
        if not bool(params.get("enabled", False)) or not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "entries_disabled_or_session_closed", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context) or regime.regime == "CRISIS_HALT":
            record_diagnostic(context, self.strategy_id, {"status": "blocked_by_risk_or_crisis", "regime": regime.regime, "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.market_data_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "blocked_missing_live_quotes", "sells": len(sell_intents), "buys": 0})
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
        spy_ret5 = calc_return_pct(spy_bars, 5) or 0.0
        fundamentals = (context.fundamentals_by_ticker if context else {}) or {}
        acct = portfolio.account_risk
        stopped_today = {s.strip().upper() for s in (acct.stopped_out_today if acct else set())}

        scored: list[dict[str, Any]] = []
        for sym in universe:
            # Strictly forbid averaging down / martingale: NEVER buy an already held symbol!
            if sym in portfolio.positions and float(portfolio.positions[sym].qty) > 0:
                exclusions.append({"symbol": sym, "reason": "NO_AVERAGING_DOWN_ALREADY_HELD"})
                continue
            if sym in exited or sym in stopped_today or self.has_pending_order_for(portfolio, sym):
                continue

            # Fundamental & structural-bad-news screen
            f_meta = fundamentals.get(sym) if isinstance(fundamentals.get(sym), dict) else {}
            if bool(f_meta.get("structural_bad_news", False)) or bool(f_meta.get("bankruptcy_risk", False)):
                exclusions.append({"symbol": sym, "reason": "STRUCTURAL_BAD_NEWS"})
                continue
            if f_meta.get("earnings_blackout") or (
                context and context.earnings_by_ticker and isinstance(context.earnings_by_ticker.get(sym), dict)
                and context.earnings_by_ticker[sym].get("daysAway") is not None
                and 0 <= int(context.earnings_by_ticker[sym]["daysAway"]) <= 2
            ):
                exclusions.append({"symbol": sym, "reason": "EARNINGS_BLACKOUT"})
                continue

            detail = context.live_quote_details.get(sym) if context else None
            if detail is not None:
                qv = validate_live_quote(detail, now_utc=(context.fetched_at or None) if context else None, max_age_seconds=max_q_age, max_spread_bps=max_spread, require_timestamp=is_live_or_paper)
                if not qv.valid:
                    exclusions.append({"symbol": sym, "reason": f"INVALID_QUOTE:{','.join(qv.reasons)}"})
                    continue

            bars = bars_up_to(market_data.get(sym), as_of)
            if len(bars) < max(bb_period, 16):
                continue

            adv = compute_avg_dollar_volume(bars, lookback=20)
            if adv is not None and adv < min_adv:
                exclusions.append({"symbol": sym, "reason": "LOW_LIQUIDITY"})
                continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or bars[-1].close)
            if px <= 0:
                continue

            rsi2 = calc_rsi(bars, 2)
            rsi5 = calc_rsi(bars, 5)
            bb = calc_bollinger_bands(bars, bb_period, bb_std)
            atr = calc_atr(bars, 14)
            if rsi2 is None or rsi5 is None or bb is None or atr is None or atr <= 0:
                continue

            bb_mid, _bb_up, bb_lo, _bw = bb
            recent_high5 = max(b.high for b in bars[-6:-1]) if len(bars) >= 6 else bars[-1].high
            atr_drop = (recent_high5 - px) / atr

            # Oversold condition: RSI(2)/RSI(5) + BB lower or severe ATR drop
            oversold = (rsi2 <= rsi2_max or rsi5 <= rsi5_max) and (px <= bb_lo * 1.015 or atr_drop >= min_atr_drop)
            if not oversold:
                continue

            # Distinguish abnormal idiosyncratic plunge vs broad market/sector drop
            sym_ret5 = calc_return_pct(bars, 5) or 0.0
            sec_etf = get_gics_sector(sym)
            sec_bars = bars_up_to(market_data.get(sec_etf), as_of) if sec_etf else []
            sec_ret5 = calc_return_pct(sec_bars, 5) if sec_bars else spy_ret5
            idiosyncratic_drop = sym_ret5 - min(spy_ret5, sec_ret5 or spy_ret5)

            # Stabilization & bounce confirmation (never buy oversold alone!)
            if req_bounce:
                day_low = (detail.low_price if (detail and detail.low_price) else bars[-1].low) or px
                bounce_from_low_pct = ((px / day_low) - 1.0) * 100.0 if day_low > 0 else 0.0
                reversing_up = px >= bars[-1].open or (detail is not None and detail.open_price is not None and px >= detail.open_price)
                if bounce_from_low_pct < min_bounce or not reversing_up:
                    exclusions.append({"symbol": sym, "reason": f"NO_BOUNCE_CONFIRMATION(bounce={bounce_from_low_pct:.2f}%)"})
                    continue

            stop_loss = max(px * (1.0 - hard_stop_pct / 100.0), px - atr_stop_mult * atr)
            mr_score = min(100.0, (rsi2_max - min(rsi2, rsi2_max)) * 2.5 + atr_drop * 15.0 + max(0.0, -idiosyncratic_drop) * 2.0)
            candidates_diag.append({"symbol": sym, "score": round(mr_score, 2), "rsi2": round(rsi2, 1), "rsi5": round(rsi5, 1), "atr_drop": round(atr_drop, 2), "idiosyncratic_drop_5d": round(idiosyncratic_drop, 2)})
            scored.append({"symbol": sym, "price": px, "score": mr_score, "stop_loss": round(stop_loss, 4), "target": round(bb_mid, 4), "rsi2": round(rsi2, 1), "rsi5": round(rsi5, 1), "atr_drop": round(atr_drop, 2)})

        scored.sort(key=lambda x: (-x["score"], x["symbol"]))
        buy_intents: list[OrderIntent] = []
        for cand in (scored if available_slots is None else scored[:available_slots]):
            px = cand["price"]
            alloc_usd = min(allocated_equity * pos_size_pct * max(0.5, regime.size_multiplier), projected_bp)
            qty = float(math.floor(alloc_usd / (px * (1.0 + buffer_rate))))
            if qty < 1.0 or qty * px < min_order_usd:
                continue
            projected_bp = max(0.0, projected_bp - qty * px * (1.0 + buffer_rate))
            buy_intents.append(
                self.build_intent(
                    symbol=cand["symbol"], side="buy", qty=qty, price=px, context=context,
                    target_weight=pos_size_pct,
                    rationale_summary=f"MeanRev buy {cand['symbol']}: RSI2={cand['rsi2']}, RSI5={cand['rsi5']}, ATR_drop={cand['atr_drop']}x, bounce confirmed",
                    indicators={"mr_score": round(cand["score"], 2), "stop_loss": cand["stop_loss"], "target": cand["target"], "rsi2": cand["rsi2"], "rsi5": cand["rsi5"], "atr_drop": cand["atr_drop"]},
                    feeds_used=["market_data", "live_quotes"],
                    confidence=min(0.92, max(0.58, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(context, self.strategy_id, {"status": "ok", "regime": regime.regime, "candidates": candidates_diag, "exclusions": exclusions, "sells": len(sell_intents), "buys": len(buy_intents)})
        return sell_intents + buy_intents
