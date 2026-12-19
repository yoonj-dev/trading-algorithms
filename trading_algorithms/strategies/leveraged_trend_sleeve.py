"""Trend-Gated Leveraged ETF Sleeve strategy (`leveraged_trend_sleeve`).

Dedicated low-turnover, multi-day trend-following sleeve for 2x/3x bull leveraged ETFs
(TQQQ, TECL, QLD, SOXL) strictly bounded by the R3 10~15% target / <=15% hard max cap:
  - Enters only when the underlying benchmark/sector passes multi-horizon trend & momentum
    confirmation (close > SMA20, close > SMA50, SMA10 >= SMA20, 21d & 63d momentum > 0, VIX < 25).
  - Protects capital with monotonic trailing & hard stops and exits immediately on trend break
    or VIX spikes, parking idle sleeve capital in T-bill safe asset (SGOV) when risk-off.
  - Enforces unified bull+bear leveraged exposure <= 15% and blocks entry if any inverse ETF is held.
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.data_quality import validate_live_quote, validate_vix_and_underlying
from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.portfolio_risk import compute_portfolio_risk_snapshot
from trading_algorithms.regime import compute_intraday_metrics, evaluate_market_regime
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_return_pct,
    calc_sma,
    completed_daily_bars_up_to,
    record_diagnostic,
    round_us_tick,
)
from trading_algorithms.universe import get_leverage_factor, is_inverse_etf, is_leveraged_etf


class LeveragedTrendSleeveStrategy(BaseStrategy):
    """Low-turnover trend-gated bull leveraged ETF sleeve (10-15% target / <=15% hard max)."""

    strategy_id = "leveraged_trend_sleeve"
    display_name = "레버리지 추세 추종 슬리브"
    holding_horizon = "trend_gated_multiday"
    overnight_hold_policy = "trend_gated_multiday_with_trailing_stop"
    description = (
        "Dedicated trend-gated multi-day 2x/3x bull leveraged ETF sleeve (TQQQ/TECL/QLD/SOXL) "
        "within the unified 10-15% leveraged cap, rotating to SGOV when underlying trend breaks."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "capital_allocation_pct": 0.15,
        "leveraged_sleeve_target_pct": 0.12,
        "max_leveraged_exposure_pct": 0.15,
        "candidates": [["TQQQ", "QQQ"], ["TECL", "XLK"]],
        "safe_asset": "SGOV",
        "park_in_safe_asset": False,
        "fast_sma": 10,
        "med_sma": 20,
        "slow_sma": 50,
        "mom_short_days": 21,
        "mom_mid_days": 63,
        "vix_max_entry": 25.0,
        "vix_emergency_exit": 30.0,
        "require_vix_in_live": True,
        "max_vix_age_hours": 24.0,
        "max_underlying_bar_gap_days": 5,
        "use_completed_bars_for_trend": True,
        "hard_stop_pct": 10.0,
        "trailing_stop_pct": 10.0,
        "overnight_gap_stop_pct": 6.0,
        "switch_hysteresis_pct": 3.0,
        "est_roundtrip_cost_bps": 30.0,
        "vol_decay_lookback_days": 20,
        "rebalance_deadband_pct": 0.02,
        "enable_cap_auto_trim": True,
        "enable_target_restoration": True,
        "restoration_min_trend_score": 5.0,
        "restoration_vix_max": 22.0,
        "strict_live_quotes": True,
        "require_quote_timestamp": False,
        "max_quote_age_seconds": 180.0,
        "max_spread_bps": 45.0,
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
    def _parse_candidates(raw: Any) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        if isinstance(raw, dict):
            items = list(raw.items())
        elif isinstance(raw, (list, tuple)):
            items = list(raw)
        else:
            items = [("TQQQ", "QQQ"), ("TECL", "XLK")]
        for entry in items:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                ls = str(entry[0]).strip().upper()
                us = str(entry[1]).strip().upper()
                if ls and us:
                    pairs.append((ls, us))
        return pairs or [("TQQQ", "QQQ"), ("TECL", "XLK")]

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        candidates = self._parse_candidates(params.get("candidates"))
        cand_map = {ls: us for ls, us in candidates}
        safe_asset = str(params.get("safe_asset") or "SGOV").strip().upper()
        park_safe = bool(params.get("park_in_safe_asset", False))

        fast_sma = max(3, int(params.get("fast_sma", 10)))
        med_sma = max(fast_sma + 1, int(params.get("med_sma", 20)))
        slow_sma = max(med_sma + 1, int(params.get("slow_sma", 50)))
        mom_s = max(5, int(params.get("mom_short_days", 21)))
        mom_m = max(mom_s + 1, int(params.get("mom_mid_days", 63)))

        vix_max = float(params.get("vix_max_entry", 25.0))
        vix_emerg = float(params.get("vix_emergency_exit", 30.0))
        req_vix_live = bool(params.get("require_vix_in_live", True))
        max_vix_age_h = float(params.get("max_vix_age_hours", 24.0))
        max_u_gap_d = max(1, int(params.get("max_underlying_bar_gap_days", 5)))
        use_completed_bars = bool(params.get("use_completed_bars_for_trend", True))
        hard_stop_pct = max(2.0, float(params.get("hard_stop_pct", 10.0)))
        trail_pct = max(2.0, float(params.get("trailing_stop_pct", 10.0)))
        overnight_gap_stop_pct = max(2.0, float(params.get("overnight_gap_stop_pct", 6.0)))
        switch_hyst = max(0.0, float(params.get("switch_hysteresis_pct", 3.0)))
        rt_cost_pct = max(0.0, float(params.get("est_roundtrip_cost_bps", 30.0))) / 100.0
        vol_lb = max(10, int(params.get("vol_decay_lookback_days", 20)))
        deadband_pct = max(0.0, float(params.get("rebalance_deadband_pct", 0.02)))
        enable_cap_auto_trim = bool(params.get("enable_cap_auto_trim", True))
        enable_restoration = bool(params.get("enable_target_restoration", True))
        restoration_min_score = float(params.get("restoration_min_trend_score", 5.0))
        restoration_vix_max = float(params.get("restoration_vix_max", 22.0))

        lev_cap = min(0.15, max(0.05, float(params.get("max_leveraged_exposure_pct", 0.15))))
        lev_target = min(lev_cap, max(0.05, float(params.get("leveraged_sleeve_target_pct", lev_cap))))

        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")
        strict_live = bool(params.get("strict_live_quotes", True))
        req_ts = bool(params.get("require_quote_timestamp", False)) and is_live_or_paper
        max_q_age = float(params.get("max_quote_age_seconds", 180.0))
        max_spread = float(params.get("max_spread_bps", 45.0))
        eff_strict_live = True if is_live_or_paper else (
            strict_live and bool(context is not None and (context.live_quotes or context.live_quote_details))
        )

        regime = evaluate_market_regime(as_of, market_data, context)
        raw_vix = float(context.vix) if (context and context.vix is not None) else None
        vix_val = raw_vix if (raw_vix is not None and math.isfinite(raw_vix)) else None
        # P0: Include both held positions AND open/partial pending buy orders in directional conflict check
        has_inv_held = any(
            math.isfinite(float(p.qty)) and float(p.qty) > 0 and is_inverse_etf(s)
            for s, p in portfolio.positions.items()
        ) or any(
            is_inverse_etf(s) for s in (portfolio.pending_buy_symbols or set())
        ) or any(
            po.side.strip().lower() == "buy"
            and po.status in ("open", "partial")
            and po.remaining_qty > 0
            and is_inverse_etf(po.symbol)
            for po in (portfolio.pending_orders or ())
        )

        owned_lev = {
            s.strip().upper(): p
            for s, p in portfolio.positions.items()
            if math.isfinite(float(p.qty))
            and float(p.qty) > 0
            and is_leveraged_etf(s)
            and self.is_owned_by_strategy(p.owner_strategy_id, context=context)
        }

        # Exclude incomplete intraday bar for trend judgment when running in live/paper intraday session
        ms_sess = str((context.market_session or {}).get("session") or "").strip().lower() if context else ""
        exclude_today_for_trend = bool(
            use_completed_bars and is_live_or_paper and ms_sess in ("pre_market", "regular", "after_market")
        )

        # Evaluate underlying trend + momentum scores using completed daily bars
        vix_ok = (vix_val is not None and vix_val < vix_max) if (is_live_or_paper and req_vix_live) else (vix_val is None or vix_val < vix_max)
        vix_panic = vix_val is not None and vix_val >= vix_emerg
        crisis_halt = regime.regime == "CRISIS_HALT"

        trend_ok_by_lev: dict[str, bool] = {}
        scored: list[dict[str, Any]] = []
        cand_validation_issues: dict[str, list[str]] = {}
        for lsym, usym in candidates:
            u_bars = completed_daily_bars_up_to(
                market_data.get(usym), as_of, exclude_today=exclude_today_for_trend
            )
            if not u_bars and exclude_today_for_trend:
                # Fallback only if all bars are prior anyway
                u_bars = bars_up_to(market_data.get(usym), as_of)
            val_ok, val_reasons = validate_vix_and_underlying(
                context,
                u_bars,
                as_of,
                require_vix=bool(is_live_or_paper and req_vix_live),
                max_vix_age_hours=max_vix_age_h,
                max_underlying_bar_gap_days=max_u_gap_d,
            )
            if not val_ok:
                cand_validation_issues[lsym] = val_reasons
                trend_ok_by_lev[lsym] = False
                continue
            if len(u_bars) < max(slow_sma, mom_m + 1):
                trend_ok_by_lev[lsym] = False
                continue
            u_px = self._valid_price(u_bars[-1].close)
            sf = calc_sma(u_bars, fast_sma)
            sm = calc_sma(u_bars, med_sma)
            ss = calc_sma(u_bars, slow_sma)
            m1 = calc_return_pct(u_bars, mom_s)
            m2 = calc_return_pct(u_bars, mom_m)
            if u_px is None or any(
                v is None or not math.isfinite(float(v)) for v in (sf, sm, ss, m1, m2)
            ):
                trend_ok_by_lev[lsym] = False
                continue

            # Realized volatility decay estimate: 0.5 * L * (L - 1) * sigma_u^2 (monthly equivalent %)
            lev_mult = get_leverage_factor(lsym)
            vol_drag_pct = 0.0
            if len(u_bars) >= vol_lb + 1 and lev_mult > 1.0:
                rets = [
                    (u_bars[i].close / u_bars[i - 1].close) - 1.0
                    for i in range(len(u_bars) - vol_lb, len(u_bars))
                    if u_bars[i - 1].close > 0
                ]
                if len(rets) >= 5:
                    mean_r = sum(rets) / float(len(rets))
                    var_d = sum((r - mean_r) ** 2 for r in rets) / float(len(rets))
                    # 21-trading-day compounding drag in percentage points
                    vol_drag_pct = 0.5 * lev_mult * (lev_mult - 1.0) * var_d * 21.0 * 100.0

            is_up = (
                not has_inv_held
                and not vix_panic
                and not crisis_halt
                and vix_ok
                and u_px > float(sm)
                and u_px > float(ss)
                and float(sf) >= float(sm) * 0.995
                and float(m1) > 0.0
                and float(m2) > 0.0
            )
            trend_ok_by_lev[lsym] = is_up
            if is_up:
                base_sc = float(m1) * 0.5 + float(m2) * 0.5
                # Subtract monthly vol decay drag; incumbent gets hysteresis + round-trip cost hurdle
                net_sc = base_sc - vol_drag_pct
                hyst_bonus = (switch_hyst + rt_cost_pct) if lsym in owned_lev else 0.0
                total_sc = net_sc + hyst_bonus
                if not math.isfinite(total_sc):
                    trend_ok_by_lev[lsym] = False
                    continue
                scored.append({
                    "symbol": lsym,
                    "underlying": usym,
                    "raw_score": base_sc,
                    "vol_drag_pct": round(vol_drag_pct, 3),
                    "score": total_sc,
                    "mom_short": float(m1),
                    "mom_mid": float(m2),
                })

        scored.sort(key=lambda x: (-x["score"], x["symbol"]))
        best_lev: dict[str, Any] | None = scored[0] if scored else None

        # Resolve safe asset (SGOV -> BIL)
        resolved_safe: str | None = None
        if park_safe:
            for cand in (safe_asset, "BIL"):
                sb = [
                    b
                    for b in bars_up_to(market_data.get(cand), as_of)
                    if math.isfinite(b.close) and b.close > 0
                ]
                if sb and self._valid_price(sb[-1].close) is not None:
                    resolved_safe = cand
                    break
                pos_s = portfolio.positions.get(cand)
                if pos_s and self._valid_price(pos_s.current_price) is not None:
                    resolved_safe = cand
                    break

        desired_target: str | None = best_lev["symbol"] if best_lev is not None else resolved_safe
        entries_enabled = (
            bool(params.get("enabled", False))
            and self.session_allows_entry(context)
            and self.account_risk_allows_entry(portfolio, context)
            and self.market_data_allows_entry(context)
        )

        buffer_rate = 0.0020
        min_order_usd = 25.0
        raw_total_eq = float(portfolio.total_equity_usd)
        total_equity = raw_total_eq if (math.isfinite(raw_total_eq) and raw_total_eq > 0) else 0.0
        raw_bp = self.effective_buying_power(portfolio)
        projected_bp = raw_bp if (math.isfinite(raw_bp) and raw_bp > 0) else 0.0
        sell_intents: list[OrderIntent] = []
        exited: set[str] = set()
        risk_snap = compute_portfolio_risk_snapshot(portfolio)
        lev_trim_trigger_usd = total_equity * min(lev_cap * 0.92, 0.138)
        lev_trim_target_usd = total_equity * min(lev_target, lev_cap * 0.80)

        # 1) Exits first (risk-reducing exits ALWAYS run even if entries disabled)
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            sellable_qty = float(pos.sellable_qty)
            pos_qty = float(pos.qty)
            if (
                self.has_pending_order_for(portfolio, sym, side="sell")
                or not math.isfinite(sellable_qty)
                or sellable_qty < 1.0
                or not math.isfinite(pos_qty)
                or pos_qty <= 0
            ):
                continue

            metrics = compute_intraday_metrics(
                sym, as_of, market_data, context,
                strict_live_quotes=eff_strict_live, max_quote_age_seconds=max_q_age,
            )
            bars = [
                b
                for b in bars_up_to(market_data.get(sym), as_of)
                if math.isfinite(b.close) and b.close > 0
            ]
            px = self._valid_price(metrics.get("price"))
            if px is None and not eff_strict_live and bars:
                px = self._valid_price(bars[-1].close)
            if px is None:
                px = self._valid_price(pos.current_price)
            if px is None:
                if context is not None and is_leveraged_etf(sym):
                    context.risk_alerts.append({
                        "type": "QUOTE_FAILURE_HOLDING_EXPOSED",
                        "symbol": sym,
                        "strategy_id": self.strategy_id,
                        "as_of": as_of,
                        "is_leveraged": True,
                        "reasons": list(metrics.get("quote_reasons") or ["MISSING_LIVE_QUOTE"]),
                    })
                continue

            reasons: list[str] = []
            partial_trim_qty: float | None = None
            avg_px = self._valid_price(pos.avg_price) or px
            raw_peak = self._valid_price(pos.peak_price) or 0.0
            peak_px = max(raw_peak, avg_px, px)
            init_sl = self._valid_price(pos.initial_stop_loss) or 0.0

            if sym in cand_map or is_leveraged_etf(sym):
                hard_sl = max(avg_px * (1.0 - hard_stop_pct / 100.0), init_sl)
                trail_sl = peak_px * (1.0 - trail_pct / 100.0)
                cur_mv = pos_qty * px
                lev_exp = float(risk_snap.leveraged_exposure_usd)
                lev_exp_finite = math.isfinite(lev_exp)
                # Real-time overnight gap-down protection
                prev_c = self._valid_price(metrics.get("prev_close"))
                open_p = self._valid_price(metrics.get("open_price"))
                gap_ref = min(open_p, px) if (open_p is not None and px is not None) else (open_p if open_p is not None else px)
                overnight_gap_pct = (((gap_ref / prev_c) - 1.0) * 100.0) if (prev_c and prev_c > 0 and gap_ref is not None) else None
                if has_inv_held:
                    reasons.append("opposing_inverse_etf_held")
                elif vix_panic:
                    reasons.append(f"vix_emergency({vix_val:.1f}>={vix_emerg:.1f})")
                elif crisis_halt:
                    reasons.append("regime_CRISIS_HALT")
                elif overnight_gap_pct is not None and overnight_gap_pct <= -overnight_gap_stop_pct:
                    reasons.append(f"overnight_gap_down({overnight_gap_pct:.1f}%<=-{overnight_gap_stop_pct:.1f}%)")
                elif px <= hard_sl:
                    reasons.append(f"hard_stop({px:.2f}<={hard_sl:.2f})")
                elif px <= trail_sl:
                    reasons.append(f"trailing_stop({px:.2f}<={trail_sl:.2f}, peak={peak_px:.2f})")
                elif not trend_ok_by_lev.get(sym, False):
                    reasons.append(f"underlying_trend_off({cand_map.get(sym, sym)})")
                elif best_lev is not None and best_lev["symbol"] != sym and entries_enabled:
                    reasons.append(f"rotate_to_stronger_leader({best_lev['symbol']})")
                elif (
                    enable_cap_auto_trim
                    and total_equity > 0
                    and math.isfinite(cur_mv)
                    and (
                        (lev_exp_finite and lev_exp > lev_trim_trigger_usd)
                        or cur_mv > lev_trim_trigger_usd
                    )
                ):
                    excess_candidates = [cur_mv - lev_trim_target_usd]
                    if lev_exp_finite:
                        excess_candidates.append(lev_exp - lev_trim_target_usd)
                    excess_usd = max(excess_candidates)
                    trim_ratio = excess_usd / px
                    if math.isfinite(trim_ratio) and trim_ratio > 0:
                        trim_q = float(math.ceil(trim_ratio))
                        sellable = float(math.floor(sellable_qty))
                        if trim_q >= 1.0 and trim_q < sellable and (trim_q * px) >= min_order_usd:
                            partial_trim_qty = trim_q
                            reasons.append(f"r3_leverage_cap_trim(mv=${cur_mv:.0f}>${lev_trim_trigger_usd:.0f})")
                        elif trim_q >= sellable:
                            reasons.append(f"r3_leverage_cap_exit(mv=${cur_mv:.0f}>${lev_trim_trigger_usd:.0f})")
            else:
                # Safe asset (SGOV/BIL): exit only when rotating into an active leveraged leader
                if entries_enabled and best_lev is not None and desired_target != sym:
                    reasons.append(f"rotate_safe_to_leveraged({best_lev['symbol']})")

            if reasons:
                qty = partial_trim_qty if partial_trim_qty is not None else float(math.floor(sellable_qty))
                if math.isfinite(qty) and qty >= 1.0:
                    intent = self.build_intent(
                        symbol=sym, side="sell", qty=qty, price=px, context=context,
                        target_weight=round(lev_trim_target_usd / total_equity, 4) if (partial_trim_qty is not None and total_equity > 0) else 0.0,
                        rationale_summary=f"LevTrend {'trim' if partial_trim_qty is not None else 'exit'} {sym}: {', '.join(reasons)}",
                        indicators={
                            "price": round(px, 4),
                            "peak_price": round(peak_px, 4),
                            "regime": regime.regime,
                            "holding_horizon": self.holding_horizon,
                            "exit_stage": "signal_emitted",
                        },
                        feeds_used=["market_data", "market_regime"],
                        confidence=0.90,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    if partial_trim_qty is None:
                        exited.add(sym)

        if not entries_enabled or desired_target is None:
            record_diagnostic(context, self.strategy_id, {"status": "entries_blocked_or_no_target", "sells": len(sell_intents), "buys": 0})
            return sell_intents

        allocated_equity = self.strategy_allocated_equity(portfolio)
        if total_equity <= 0 or not math.isfinite(allocated_equity) or allocated_equity <= 0 or projected_bp <= 0:
            return sell_intents

        # Already holding desired target -> apply deadband & target restoration after de-risking
        cur_pos = portfolio.positions.get(desired_target)
        is_target_lev = is_leveraged_etf(desired_target)
        is_topup = False
        existing_target_mv = 0.0
        if cur_pos is not None and math.isfinite(float(cur_pos.qty)) and float(cur_pos.qty) > 0:
            if not is_target_lev or not enable_restoration or best_lev is None:
                return sell_intents
            cur_mv_est = max(0.0, float(cur_pos.market_value_usd))
            cur_w = cur_mv_est / total_equity if total_equity > 0 else 1.0
            vix_restore_ok = vix_val is None or vix_val < restoration_vix_max
            # Only restore if below (target - deadband) AND trend/VIX qualify
            if cur_w >= max(0.0, lev_target - deadband_pct) or not vix_restore_ok or float(best_lev["raw_score"]) < restoration_min_score:
                return sell_intents
            is_topup = True
            existing_target_mv = cur_mv_est
        if desired_target in exited or self.has_pending_order_for(portfolio, desired_target):
            return sell_intents

        # Rotation fill-status awareness: do not buy a new leveraged ETF while another leveraged ETF
        # is still held OR has an open/partial pending sell/buy order awaiting fill confirmation.
        has_pending_lev_sell = any(
            is_leveraged_etf(s) and self.has_pending_order_for(portfolio, s, side="sell")
            for s in owned_lev
        )
        if is_target_lev and (
            any(s != desired_target and s not in exited for s in owned_lev)
            or has_pending_lev_sell
        ):
            record_diagnostic(
                context,
                self.strategy_id,
                {
                    "status": "rotation_pending_fill",
                    "desired_target": desired_target,
                    "sells": len(sell_intents),
                    "buys": 0,
                },
            )
            return sell_intents

        detail = context.live_quote_details.get(desired_target) if context else None
        if detail is not None:
            qv = validate_live_quote(
                detail,
                now_utc=(context.fetched_at or None) if context else None,
                max_age_seconds=max_q_age,
                max_spread_bps=max_spread,
                require_timestamp=req_ts,
            )
            if not qv.valid:
                return sell_intents

        t_metrics = compute_intraday_metrics(
            desired_target, as_of, market_data, context,
            strict_live_quotes=eff_strict_live, max_quote_age_seconds=max_q_age,
        )
        t_bars = [
            b
            for b in bars_up_to(market_data.get(desired_target), as_of)
            if math.isfinite(b.close) and b.close > 0
        ]
        px = self._valid_price(t_metrics.get("price"))
        if px is None and not eff_strict_live and t_bars:
            px = self._valid_price(t_bars[-1].close)
        if px is None:
            return sell_intents

        if is_target_lev:
            if has_inv_held:
                return sell_intents
            risk_snap = compute_portfolio_risk_snapshot(portfolio)
            lev_exp = float(risk_snap.leveraged_exposure_usd)
            if not math.isfinite(lev_exp):
                return sell_intents
            rem_lev_usd = max(0.0, total_equity * lev_cap - lev_exp)
            target_deficit_usd = max(0.0, total_equity * lev_target - existing_target_mv) if is_topup else total_equity * lev_target
            budget_usd = min(allocated_equity, target_deficit_usd, rem_lev_usd, projected_bp)
            stop_loss = round_us_tick(px * (1.0 - hard_stop_pct / 100.0))
        else:
            budget_usd = min(allocated_equity, projected_bp)
            stop_loss = None

        denom = px * (1.0 + buffer_rate)
        if not (math.isfinite(budget_usd) and budget_usd > 0 and math.isfinite(denom) and denom > 0):
            return sell_intents
        buy_ratio = budget_usd / denom
        if not math.isfinite(buy_ratio) or buy_ratio <= 0:
            return sell_intents
        qty = float(math.floor(buy_ratio))
        if not math.isfinite(qty) or qty < 1.0:
            return sell_intents
        notional = qty * px
        if not math.isfinite(notional) or notional < min_order_usd:
            return sell_intents
        indicators: dict[str, Any] = {
            "regime": regime.regime,
            "is_leveraged_etf": is_target_lev,
            "is_cash_parking": not is_target_lev,
            "is_target_restoration": is_topup,
            "max_leveraged_exposure_pct": lev_cap,
            "leveraged_sleeve_target_pct": lev_target,
            "holding_horizon": self.holding_horizon,
            "overnight_hold_policy": self.overnight_hold_policy,
        }
        if stop_loss is not None:
            indicators["stop_loss"] = stop_loss
        if best_lev is not None and desired_target == best_lev["symbol"]:
            indicators.update({
                "underlying": best_lev["underlying"],
                "mom_short_pct": round(best_lev["mom_short"], 2),
                "mom_mid_pct": round(best_lev["mom_mid"], 2),
                "est_vol_decay_pct": best_lev.get("vol_drag_pct", 0.0),
            })
            rationale = (
                f"LevTrend buy {desired_target} (underlying={best_lev['underlying']}, "
                f"cap<={lev_cap*100:.0f}%): mom21={best_lev['mom_short']:+.1f}%, mom63={best_lev['mom_mid']:+.1f}%"
            )
        else:
            rationale = f"LevTrend park safe asset {desired_target} (trend off / risk-off)"

        buy_intent = self.build_intent(
            symbol=desired_target,
            side="buy",
            qty=qty,
            price=px,
            context=context,
            target_weight=round(notional / total_equity, 4),
            rationale_summary=rationale,
            indicators=indicators,
            feeds_used=["market_data", "market_regime"],
            confidence=0.84 if is_target_lev else 0.75,
        )
        record_diagnostic(context, self.strategy_id, {"status": "ok", "target": desired_target, "sells": len(sell_intents), "buys": 1})
        return sell_intents + [buy_intent]
