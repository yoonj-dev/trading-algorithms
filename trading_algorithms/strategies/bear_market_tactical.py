"""Bear Market Tactical Inverse ETF strategy (`bear_market_tactical`).

Actively profits during confirmed bear/downtrend regimes using liquid 1x inverse ETFs
(SH, PSQ, RWM) and 3x leveraged inverse ETFs (SPXS, SQQQ, SOXS, TZA).
- Requires MULTIPLE bearish confirmations (downtrend + weak breadth + below VWAP + elevated vol),
  never entering on a VIX spike or index dip alone.
- Separates 1x inverse (tactical multi-day with tight squeeze stop) from 3x leveraged inverse
  (intraday-only EOD flatten, sharing the unified 10~15% total leveraged ETF cap).
- Sensitive exits on sharp bounces, short squeezes, or downtrend termination.
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.portfolio_risk import compute_portfolio_risk_snapshot
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_sma,
    record_diagnostic,
    resolve_available_slots,
)
from trading_algorithms.universe import (
    INVERSE_ETFS,
    LEVERAGED_INVERSE_ETFS,
    is_bear_leveraged_etf,
    is_bull_leveraged_etf,
)


class BearMarketTacticalStrategy(BaseStrategy):
    """Tactical bear-market strategy trading 1x and 3x inverse ETFs under unified leverage cap."""

    strategy_id = "bear_market_tactical"
    display_name = "하락장 인버스 ETF"
    holding_horizon = "bear_tactical_intraday_or_short"
    overnight_hold_policy = "leveraged_intraday_only_1x_short_swing"
    description = (
        "Multi-signal bear-market inverse ETF strategy (SH/PSQ/RWM 1x and SPXS/SQQQ/SOXS/TZA 3x) "
        "with short-squeeze protection, EOD flatten for 3x inverse, and unified 10-15% leverage cap."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "capital_allocation_pct": 0.15,
        "inverse_1x_universe": ["SH", "PSQ", "RWM"],
        "inverse_3x_universe": ["SQQQ", "SPXS", "SOXS", "TZA"],
        "enable_leveraged_inverse": True,
        "leveraged_sleeve_target_pct": 0.125,  # Shared 10-15% user policy (target 12.5%, max 15%)
        "max_leveraged_exposure_pct": 0.15,
        "min_bear_signals": 3,  # Requires >= 3 distinct bearish confirmations
        "vix_min_for_bear": 22.0,
        "squeeze_stop_pct_1x": 2.5,
        "squeeze_stop_pct_3x": 4.0,
        "trailing_stop_pct_1x": 2.0,
        "trailing_stop_pct_3x": 3.0,
        "sharp_bounce_pct": 0.8,
        "require_structural_bear": False,
        "exit_above_spy_sma20": False,
        "flatten_minutes_before_close": 15,
        "max_positions": 2,
        "enforce_position_ownership": True,
        "use_unsettled_sell_proceeds": False,
    }

    @staticmethod
    def _valid_price(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        return num if (math.isfinite(num) and num > 0.0) else None

    @staticmethod
    def _finite_float(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        inv_1x = [str(s).strip().upper() for s in (params.get("inverse_1x_universe") or list(INVERSE_ETFS)) if str(s).strip()]
        inv_3x = [str(s).strip().upper() for s in (params.get("inverse_3x_universe") or list(LEVERAGED_INVERSE_ETFS)) if str(s).strip()]
        enable_3x = bool(params.get("enable_leveraged_inverse", True))
        lev_target = min(0.15, max(0.05, float(params.get("leveraged_sleeve_target_pct", 0.125))))
        lev_cap = min(0.15, max(0.05, float(params.get("max_leveraged_exposure_pct", 0.15))))
        min_bear_sigs = max(2, int(params.get("min_bear_signals", 3)))
        vix_min = float(params.get("vix_min_for_bear", 22.0))
        stop_1x = float(params.get("squeeze_stop_pct_1x", 2.5))
        stop_3x = float(params.get("squeeze_stop_pct_3x", 4.0))
        trail_1x = float(params.get("trailing_stop_pct_1x", 2.0))
        trail_3x = float(params.get("trailing_stop_pct_3x", 3.0))
        sharp_bounce_pct = float(params.get("sharp_bounce_pct", 0.8))
        req_structural_bear = bool(params.get("require_structural_bear", False))
        exit_above_sma20 = bool(params.get("exit_above_spy_sma20", False))
        flatten_mins = int(params.get("flatten_minutes_before_close", 15))
        raw_max_positions = params.get("max_positions", 2)
        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        regime = evaluate_market_regime(as_of, market_data, context)
        ms = (context.market_session if context else {}) or {}
        mins_to_close = self._finite_float(ms.get("minutes_to_regular_close"))
        near_eod = mins_to_close is not None and mins_to_close <= float(flatten_mins)

        # Evaluate multi-factor bearish confirmation signals (never single-factor VIX or dip alone)
        spy_bars = [
            b
            for b in bars_up_to(market_data.get("SPY"), as_of)
            if math.isfinite(b.close) and b.close > 0
        ]
        qqq_bars = [
            b
            for b in bars_up_to(market_data.get("QQQ"), as_of)
            if math.isfinite(b.close) and b.close > 0
        ]
        spy_m = compute_intraday_metrics("SPY", as_of, market_data, context)
        qqq_m = compute_intraday_metrics("QQQ", as_of, market_data, context)
        spy_px = self._valid_price(spy_m.get("price")) or (
            self._valid_price(spy_bars[-1].close) if spy_bars else None
        ) or 0.0
        qqq_px = self._valid_price(qqq_m.get("price")) or (
            self._valid_price(qqq_bars[-1].close) if qqq_bars else None
        ) or 0.0
        spy_sma20 = self._finite_float(calc_sma(spy_bars, 20)) if spy_bars else None
        spy_sma50 = self._finite_float(calc_sma(spy_bars, 50)) if spy_bars else None
        spy_sma200 = self._finite_float(calc_sma(spy_bars, 200)) if spy_bars else None
        qqq_sma50 = self._finite_float(calc_sma(qqq_bars, 50)) if qqq_bars else None

        spy_vwap = self._valid_price(spy_m.get("vwap"))
        qqq_chg = self._finite_float(qqq_m.get("change_pct"))
        spy_chg = self._finite_float(spy_m.get("change_pct"))
        spy_from_open = self._finite_float(spy_m.get("from_open_pct"))
        pos_sec_ratio = self._finite_float(
            getattr(regime, "sector_breadth", getattr(regime, "positive_sector_ratio", None))
        )
        vix_val = self._finite_float(context.vix) if context else None

        bear_signals: list[str] = []
        if spy_sma20 is not None and spy_px > 0 and spy_px < spy_sma20:
            bear_signals.append("spy_below_sma20")
        if spy_sma50 is not None and spy_px > 0 and spy_px < spy_sma50:
            bear_signals.append("spy_below_sma50")
        if spy_sma200 is not None and spy_px > 0 and spy_px < spy_sma200:
            bear_signals.append("spy_below_sma200")
        if spy_vwap is not None and spy_px > 0 and spy_px < spy_vwap:
            bear_signals.append("spy_below_vwap")
        if qqq_chg is not None and qqq_chg <= -0.8:
            bear_signals.append("qqq_intraday_weak")
        if pos_sec_ratio is not None and pos_sec_ratio <= 0.35:
            bear_signals.append("weak_sector_breadth")
        if vix_val is not None and vix_val >= vix_min:
            bear_signals.append("vix_elevated")
        if regime.regime in ("RISK_OFF_DEFENSIVE", "CRISIS_HALT"):
            bear_signals.append(f"regime_{regime.regime}")

        sharp_bounce = bool(
            (spy_chg is not None and spy_chg >= sharp_bounce_pct)
            or (spy_from_open is not None and spy_from_open >= max(0.7, sharp_bounce_pct - 0.1))
            or regime.regime == "RISK_ON_TREND"
        )
        structural_bear_ok = True
        if req_structural_bear:
            structural_bear_ok = bool(
                spy_sma50 is not None
                and spy_px > 0
                and spy_px < spy_sma50
                and (spy_sma200 is None or spy_px < spy_sma200)
            )

        buffer_rate = 0.0020
        min_order_usd = 25.0
        raw_bp = self.effective_buying_power(portfolio)
        projected_bp = raw_bp if (math.isfinite(raw_bp) and raw_bp > 0) else 0.0
        sell_intents: list[OrderIntent] = []
        exited: set[str] = set()

        # 1) Sensitive exits on owned inverse ETFs (EOD flatten for 3x, squeeze stop, bounce exit)
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            sellable_qty = float(pos.sellable_qty)
            if (
                self.has_pending_order_for(portfolio, sym, side="sell")
                or not math.isfinite(sellable_qty)
                or sellable_qty < 1.0
            ):
                continue
            is_3x = is_bear_leveraged_etf(sym)
            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            bars = [
                b
                for b in bars_up_to(market_data.get(sym), as_of)
                if math.isfinite(b.close) and b.close > 0
            ]
            px = self._valid_price(metrics.get("price"))
            if px is None and bars:
                px = self._valid_price(bars[-1].close)
            if px is None:
                px = self._valid_price(pos.current_price)
            if px is None:
                continue
            avg_px = self._valid_price(pos.avg_price) or px
            raw_peak = self._valid_price(pos.peak_price) or 0.0
            peak_px = max(raw_peak, avg_px, px)
            init_sl = self._valid_price(pos.initial_stop_loss) or 0.0
            stop_pct = stop_3x if is_3x else stop_1x
            trail_pct = trail_3x if is_3x else trail_1x
            stop_px = max(avg_px * (1.0 - stop_pct / 100.0), init_sl)
            trail_px = peak_px * (1.0 - trail_pct / 100.0)

            reasons: list[str] = []
            if is_3x and near_eod:
                reasons.append("leveraged_inverse_eod_flatten")
            elif px <= stop_px:
                reasons.append(f"short_squeeze_stop({px:.2f}<={stop_px:.2f})")
            elif sharp_bounce:
                reasons.append("sharp_bounce_or_downtrend_ended")
            elif exit_above_sma20 and spy_sma20 is not None and spy_px > spy_sma20:
                reasons.append(f"spy_reclaimed_sma20({spy_px:.2f}>{spy_sma20:.2f})")
            elif peak_px >= avg_px * 1.02 and px <= trail_px:
                reasons.append(f"trailing_stop({px:.2f}<={trail_px:.2f})")

            if reasons:
                qty = float(math.floor(sellable_qty))
                if math.isfinite(qty) and qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym, side="sell", qty=qty, price=px, context=context,
                        target_weight=0.0,
                        rationale_summary=f"BearTactical exit {sym}: {', '.join(reasons)}",
                        indicators={"price": round(px, 4), "is_3x_inverse": is_3x, "stop_loss": round(stop_px, 4), "exit_stage": "signal_emitted"},
                        feeds_used=["market_data", "live_quotes", "market_regime"],
                        confidence=0.93,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) Entry gates: require multiple bearish confirmations & NO opposing bull leveraged holdings
        if not bool(params.get("enabled", False)) or not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "entries_disabled", "bear_signals": bear_signals, "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context):
            return sell_intents
        if not self.market_data_allows_entry(context):
            return sell_intents
        if len(bear_signals) < min_bear_sigs or sharp_bounce or not structural_bear_ok:
            record_diagnostic(context, self.strategy_id, {"status": "insufficient_bear_confirmation_or_bounce", "bear_signals": bear_signals, "sells": len(sell_intents), "buys": 0})
            return sell_intents

        # Block if opposing bull leveraged ETF is currently held OR has an open/partial pending buy order
        has_bull_held_or_pending = any(
            math.isfinite(float(p.qty)) and float(p.qty) > 0 and is_bull_leveraged_etf(s)
            for s, p in portfolio.positions.items()
        ) or any(
            is_bull_leveraged_etf(s) for s in (portfolio.pending_buy_symbols or set())
        ) or any(
            po.side.strip().lower() == "buy"
            and po.status in ("open", "partial")
            and po.remaining_qty > 0
            and is_bull_leveraged_etf(po.symbol)
            for po in (portfolio.pending_orders or ())
        )
        if has_bull_held_or_pending:
            record_diagnostic(context, self.strategy_id, {"status": "blocked_opposing_bull_leveraged_held", "bear_signals": bear_signals, "sells": len(sell_intents), "buys": 0})
            return sell_intents

        total_equity = float(portfolio.total_equity_usd)
        allocated_equity = self.strategy_allocated_equity(portfolio)
        if (
            not math.isfinite(total_equity)
            or total_equity <= 0
            or not math.isfinite(allocated_equity)
            or allocated_equity <= 0
            or projected_bp <= 0
        ):
            return sell_intents

        owned_count = sum(
            1 for s, p in portfolio.positions.items()
            if math.isfinite(float(p.qty)) and float(p.qty) > 0 and self.is_owned_by_strategy(p.owner_strategy_id, context=context)
        )
        own_used_usd = sum(
            max(0.0, float(p.market_value_usd))
            for s, p in portfolio.positions.items()
            if math.isfinite(float(p.qty)) and float(p.qty) > 0 and s.strip().upper() not in exited and self.is_owned_by_strategy(p.owner_strategy_id, context=context)
        )
        eff_max_pos, available_slots = resolve_available_slots(raw_max_positions, owned_count)
        if available_slots is not None and available_slots <= 0:
            return sell_intents

        # Unified leveraged ETF headroom (bull + bear combined <= 15% of total equity!)
        risk_snap = compute_portfolio_risk_snapshot(portfolio)
        lev_exp = float(risk_snap.leveraged_exposure_usd)
        rem_lev_usd = max(0.0, total_equity * lev_cap - lev_exp) if math.isfinite(lev_exp) else 0.0

        # Pick best candidate: 3x inverse (intraday only, if not near EOD & leverage headroom > 0) + 1x inverse
        candidates: list[tuple[str, bool]] = []
        if enable_3x and not near_eod and rem_lev_usd >= min_order_usd:
            for sym in inv_3x:
                candidates.append((sym, True))
        # Prioritize PSQ if QQQ is weaker than SPY, else SH/RWM
        ordered_1x = list(inv_1x)
        if "PSQ" in ordered_1x and qqq_sma50 is not None and qqq_px > 0 and qqq_px < qqq_sma50:
            ordered_1x = ["PSQ"] + [s for s in ordered_1x if s != "PSQ"]
        for sym in ordered_1x:
            candidates.append((sym, False))

        buy_intents: list[OrderIntent] = []
        slot_frac = (
            max(0.10, min(1.0, float(params.get("position_size_pct", 0.50 if enable_3x else 1.0))))
            if eff_max_pos is None
            else (1.0 / float(max(1, eff_max_pos)))
        )
        rem_alloc_usd = max(0.0, allocated_equity - own_used_usd)
        for sym, is_3x in candidates:
            if available_slots is not None and len(buy_intents) >= available_slots:
                break
            if eff_max_pos is None and rem_alloc_usd < min_order_usd:
                break
            if sym in exited or self.has_pending_order_for(portfolio, sym):
                continue
            if sym in portfolio.positions and math.isfinite(float(portfolio.positions[sym].qty)) and float(portfolio.positions[sym].qty) > 0:
                continue
            bars = [
                b
                for b in bars_up_to(market_data.get(sym), as_of)
                if math.isfinite(b.close) and b.close > 0
            ]
            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = self._valid_price(metrics.get("price"))
            if px is None and bars:
                px = self._valid_price(bars[-1].close)
            if px is None:
                continue

            if is_3x:
                target_usd = min(total_equity * lev_target, rem_lev_usd, rem_alloc_usd, projected_bp)
            else:
                target_usd = min(allocated_equity * slot_frac, rem_alloc_usd, projected_bp)

            denom = px * (1.0 + buffer_rate)
            if not (math.isfinite(target_usd) and target_usd > 0 and math.isfinite(denom) and denom > 0):
                continue
            buy_ratio = target_usd / denom
            if not math.isfinite(buy_ratio) or buy_ratio <= 0:
                continue
            qty = float(math.floor(buy_ratio))
            if not math.isfinite(qty) or qty < 1.0:
                continue
            notional = qty * px
            if not math.isfinite(notional) or notional < min_order_usd:
                continue
            projected_bp = max(0.0, projected_bp - notional * (1.0 + buffer_rate))
            rem_alloc_usd = max(0.0, rem_alloc_usd - notional)
            if is_3x:
                rem_lev_usd = max(0.0, rem_lev_usd - notional)

            stop_pct = stop_3x if is_3x else stop_1x
            stop_loss = round(px * (1.0 - stop_pct / 100.0), 4)
            buy_intents.append(
                self.build_intent(
                    symbol=sym, side="buy", qty=qty, price=px, context=context,
                    target_weight=round(notional / total_equity, 4),
                    rationale_summary=f"BearTactical buy {sym} ({'3x intraday' if is_3x else '1x'}): {len(bear_signals)} bear signals ({', '.join(bear_signals[:3])})",
                    indicators={"bear_signals": bear_signals, "is_3x_inverse": is_3x, "stop_loss": stop_loss, "regime": regime.regime},
                    feeds_used=["market_data", "live_quotes", "market_regime"],
                    confidence=min(0.92, 0.65 + 0.05 * len(bear_signals)),
                )
            )

        record_diagnostic(context, self.strategy_id, {"status": "ok", "regime": regime.regime, "bear_signals": bear_signals, "sells": len(sell_intents), "buys": len(buy_intents)})
        return sell_intents + buy_intents
