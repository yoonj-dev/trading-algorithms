"""Intraday 3x Leveraged Bull ETF Day-Trading Strategy (`leveraged_etf_daytrade`).

Trades liquid 3x bull index/sector ETFs (`TQQQ`, `UPRO`, `SOXL`) strictly intraday
within a dedicated 5% equity sleeve (inside the account-wide <= 15% unified leveraged/inverse cap).
Enforces regular-session-only entries, underlying benchmark + VWAP + spread confirmation,
tight intraday hard/trailing stops, and mandatory end-of-day flatten (zero overnight hold).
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
from trading_algorithms.universe import compute_rvol, is_inverse_etf, is_leveraged_etf

LEVERAGED_DAYTRADE_MAX_CAP: float = 0.05

DEFAULT_UNDERLYING_MAP: dict[str, str] = {
    "TQQQ": "QQQ",
    "UPRO": "SPY",
    "SOXL": "SMH",
    "TECL": "XLK",
    "SPXL": "SPY",
    "QLD": "QQQ",
    "SSO": "SPY",
    "TNA": "IWM",
}


class LeveragedEtfDaytradeStrategy(BaseStrategy):
    """5% Intraday 3x Leveraged ETF Day-Trading strategy (`TQQQ`, `UPRO`, `SOXL`) with mandatory EOD flatten."""

    strategy_id = "leveraged_etf_daytrade"
    display_name = "레버리지 ETF 데이트레이딩 (5%)"
    holding_horizon = "intraday_only"
    overnight_hold_policy = "flatten_before_close"
    description = (
        "Intraday-only 5% tactical day-trading sleeve across TQQQ, UPRO, and SOXL with underlying "
        "index + VWAP confirmation, tight intraday stops, and mandatory EOD flatten before close."
    )
    default_params: dict[str, Any] = {
        "enabled": False,
        "priority": 13,
        "capital_allocation_pct": 0.05,
        "risk_budget_pct": 0.75,
        "leveraged_sleeve_target_pct": 0.05,
        "max_leveraged_exposure_pct": 0.15,
        "universe": ["TQQQ", "UPRO", "SOXL"],
        "max_positions": 0,
        "position_size_pct": 1.0,
        "cooldown_days": 0,
        "allow_extended_entries": False,
        "entry_cutoff_minutes_before_close": 45,
        "flatten_minutes_before_close": 15,
        "min_underlying_change_pct": 0.35,
        "min_etf_change_pct": 1.0,
        "max_etf_chase_pct": 9.5,
        "require_above_open": True,
        "require_above_vwap": True,
        "max_spread_bps": 30.0,
        "max_quote_age_seconds": 180.0,
        "vix_max_entry": 26.0,
        "vix_emergency_exit": 29.0,
        "hard_stop_pct": 2.5,
        "take_profit_pct": 5.5,
        "trailing_activate_pct": 2.2,
        "trailing_stop_pct": 1.6,
        "min_order_usd": 25.0,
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
        universe = [str(s).strip().upper() for s in (params.get("universe") or ["TQQQ", "UPRO", "SOXL"]) if str(s).strip()]
        raw_max_positions = params.get("max_positions", 0)
        pos_size_pct = max(0.10, min(1.0, float(params.get("position_size_pct", 1.0))))
        entry_cutoff_mins = int(params.get("entry_cutoff_minutes_before_close", 45))
        flatten_mins = int(params.get("flatten_minutes_before_close", 15))
        min_und_chg = float(params.get("min_underlying_change_pct", 0.35))
        min_etf_chg = float(params.get("min_etf_change_pct", 1.0))
        max_etf_chase = float(params.get("max_etf_chase_pct", 9.5))
        req_above_open = bool(params.get("require_above_open", True))
        req_above_vwap = bool(params.get("require_above_vwap", True))
        max_spread = float(params.get("max_spread_bps", 30.0))
        max_q_age = float(params.get("max_quote_age_seconds", 180.0))
        vix_max_entry = float(params.get("vix_max_entry", 26.0))
        vix_emerg = float(params.get("vix_emergency_exit", 29.0))
        hard_stop_pct = max(0.5, float(params.get("hard_stop_pct", 2.5)))
        tp_pct = max(1.0, float(params.get("take_profit_pct", 5.5)))
        trail_act_pct = max(0.5, float(params.get("trailing_activate_pct", 2.2)))
        trail_stop_pct = max(0.4, float(params.get("trailing_stop_pct", 1.6)))
        min_order_usd = max(10.0, float(params.get("min_order_usd", 25.0)))

        exec_mode = str(getattr(context, "execution_mode", "backtest") or "backtest").strip().lower()
        is_live_or_paper = exec_mode in ("live", "paper")

        regime = evaluate_market_regime(as_of, market_data, context)
        vix_val = float(context.vix) if (context is not None and context.vix is not None) else float(regime.vix or 18.0)

        ms = (context.market_session if context else {}) or {}
        sess_name = str(ms.get("session") or "").strip().lower()
        mins_to_close = ms.get("minutes_to_regular_close")
        near_eod = (
            (mins_to_close is not None and float(mins_to_close) <= float(flatten_mins))
            or sess_name in ("after_market", "after_hours")
        )
        past_entry_cutoff = near_eod or (
            mins_to_close is not None and float(mins_to_close) <= float(entry_cutoff_mins)
        )

        sell_intents: list[OrderIntent] = []
        exited: set[str] = set()
        exclusions: list[dict[str, Any]] = []
        candidates_diag: list[dict[str, Any]] = []
        as_of_date = str(as_of)[:10]

        # 1) Risk-reducing exits on owned positions (always active even when strategy is disabled)
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if float(pos.qty) <= 0 or not self.is_owned_by_strategy(pos.owner_strategy_id, context=context):
                continue
            if self.has_pending_order_for(portfolio, sym, side="sell") or float(pos.sellable_qty) < 1.0:
                continue

            metrics = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(metrics["price"] or pos.current_price or pos.avg_price or 0.0)
            vwap = metrics["vwap"]
            if px <= 0:
                continue

            avg_px = float(pos.avg_price or px)
            peak_px = max(float(pos.peak_price or 0.0), avg_px, px)
            hard_stop_px = float(pos.initial_stop_loss or (avg_px * (1.0 - hard_stop_pct / 100.0)))
            tp_px = avg_px * (1.0 + tp_pct / 100.0)
            trail_armed = avg_px > 0 and ((peak_px / avg_px) - 1.0) * 100.0 >= trail_act_pct
            trail_px = peak_px * (1.0 - trail_stop_pct / 100.0)

            und_sym = DEFAULT_UNDERLYING_MAP.get(sym, "QQQ")
            und_chg = float(compute_intraday_metrics(und_sym, as_of, market_data, context)["change_pct"] or 0.0)

            reasons: list[str] = []
            if pos.entry_date and str(pos.entry_date)[:10] < as_of_date:
                reasons.append(f"overnight_carry_flatten({str(pos.entry_date)[:10]}<{as_of_date})")
            elif near_eod:
                reasons.append("eod_intraday_flatten")
            elif vix_val >= vix_emerg:
                reasons.append(f"vix_emergency_exit({vix_val:.1f}>={vix_emerg:.1f})")
            elif px <= hard_stop_px:
                reasons.append(f"hard_stop({px:.2f}<={hard_stop_px:.2f})")
            elif trail_armed and px <= trail_px:
                reasons.append(f"trailing_stop({px:.2f}<={trail_px:.2f},peak={peak_px:.2f})")
            elif px >= tp_px:
                reasons.append(f"take_profit({px:.2f}>={tp_px:.2f})")
            elif vwap is not None and vwap > 0 and px < vwap * 0.994 and und_chg <= -0.25:
                reasons.append(f"vwap_reversal_exit({px:.2f}<vwap={vwap:.2f},{und_sym}={und_chg:+.2f}%)")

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
                        rationale_summary=f"LevDayTrade exit {sym}: {', '.join(reasons)}",
                        indicators={
                            "price": round(px, 4),
                            "stop_loss": round(hard_stop_px, 4),
                            "take_profit": round(tp_px, 4),
                            "peak_price": round(peak_px, 4),
                            "underlying": und_sym,
                            "underlying_change_pct": round(und_chg, 3),
                        },
                        feeds_used=["live_quotes", "market_data"],
                        confidence=0.95,
                    )
                    intent.is_risk_reducing = True
                    sell_intents.append(intent)
                    exited.add(sym)

        # 2) Entry gates (strictly regular session, <= 5% sleeve cap, <= 15% unified account leveraged cap)
        if past_entry_cutoff or not bool(params.get("enabled", False)):
            record_diagnostic(
                context,
                self.strategy_id,
                {"status": "entries_blocked_disabled_or_cutoff", "sells": len(sell_intents), "buys": 0},
            )
            return sell_intents

        if not self.session_allows_entry(context):
            record_diagnostic(context, self.strategy_id, {"status": "blocked_session", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if is_live_or_paper and sess_name and sess_name != "regular":
            record_diagnostic(context, self.strategy_id, {"status": f"regular_only:{sess_name}", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if not self.account_risk_allows_entry(portfolio, context) or not self.market_data_allows_entry(context):
            return sell_intents
        if not regime.allow_new_entries or regime.regime in ("RISK_OFF_DEFENSIVE", "CRISIS_HALT"):
            record_diagnostic(context, self.strategy_id, {"status": f"regime_blocked:{regime.regime}", "sells": len(sell_intents), "buys": 0})
            return sell_intents
        if vix_val > vix_max_entry:
            record_diagnostic(context, self.strategy_id, {"status": f"vix_blocked:{vix_val:.2f}", "sells": len(sell_intents), "buys": 0})
            return sell_intents

        # Never enter bull 3x ETF if any inverse ETF is currently held or pending buy
        has_inverse = any(
            float(p.qty) > 0 and is_inverse_etf(s) and s.strip().upper() not in exited
            for s, p in portfolio.positions.items()
        ) or any(is_inverse_etf(s) for s in (portfolio.pending_buy_symbols or set()))
        if has_inverse:
            record_diagnostic(context, self.strategy_id, {"status": "opposing_inverse_held", "sells": len(sell_intents), "buys": 0})
            return sell_intents

        total_equity = max(0.0, float(portfolio.total_equity_usd))
        if total_equity <= 0:
            return sell_intents

        # Enforce BOTH <= 5.0% dedicated day-trading cap AND <= 15.0% unified leveraged+inverse account cap
        cfg_alloc = min(LEVERAGED_DAYTRADE_MAX_CAP, max(0.0, float(params.get("capital_allocation_pct", 0.05))))
        sleeve_cap_usd = total_equity * cfg_alloc
        unified_lev_cap_pct = min(0.15, max(0.0, float(params.get("max_leveraged_exposure_pct", 0.15))))
        unified_lev_cap_usd = total_equity * unified_lev_cap_pct

        own_used_usd = 0.0
        total_lev_used_usd = 0.0
        owned_count = 0
        for s, p in portfolio.positions.items():
            su = s.strip().upper()
            if float(p.qty) <= 0 or su in exited:
                continue
            mv = max(0.0, float(p.market_value_usd))
            if self.is_owned_by_strategy(p.owner_strategy_id, context=context):
                own_used_usd += mv
                owned_count += 1
            if is_leveraged_etf(su) or is_inverse_etf(su):
                total_lev_used_usd += mv
        for po in portfolio.pending_orders or ():
            if po.side.strip().lower() == "buy" and po.status in ("open", "partial") and po.remaining_notional_usd > 0:
                psu = po.symbol.strip().upper()
                if str(po.owner_strategy_id or "").strip() == self.strategy_id:
                    own_used_usd += float(po.remaining_notional_usd)
                if is_leveraged_etf(psu) or is_inverse_etf(psu):
                    total_lev_used_usd += float(po.remaining_notional_usd)

        _eff_max_pos, available_slots = resolve_available_slots(raw_max_positions, owned_count)
        rem_sleeve_usd = max(0.0, sleeve_cap_usd - own_used_usd)
        rem_unified_lev_usd = max(0.0, unified_lev_cap_usd - total_lev_used_usd)
        projected_bp = self.effective_buying_power(portfolio)
        deployable_usd = min(rem_sleeve_usd, rem_unified_lev_usd, projected_bp)

        if (available_slots is not None and available_slots <= 0) or deployable_usd < min_order_usd:
            record_diagnostic(
                context,
                self.strategy_id,
                {"status": "no_slot_or_cap_room", "deployable_usd": round(deployable_usd, 2), "sells": len(sell_intents), "buys": 0},
            )
            return sell_intents

        acct = portfolio.account_risk
        stopped_today = {s.strip().upper() for s in (acct.stopped_out_today if acct else set())}
        spy_chg = float(compute_intraday_metrics("SPY", as_of, market_data, context)["change_pct"] or 0.0)

        scored: list[dict[str, Any]] = []
        for sym in universe:
            if sym in exited or sym in stopped_today:
                exclusions.append({"symbol": sym, "reason": "EXITED_OR_STOPPED_TODAY"})
                continue
            if sym in portfolio.positions and float(portfolio.positions[sym].qty) > 0:
                continue
            if self.has_pending_order_for(portfolio, sym):
                continue

            detail = context.live_quote_details.get(sym) if context else None
            if is_live_or_paper and detail is None:
                exclusions.append({"symbol": sym, "reason": "MISSING_LIVE_QUOTE"})
                continue
            if detail is not None:
                qv = validate_live_quote(
                    detail,
                    now_utc=(context.fetched_at or None) if context else None,
                    max_age_seconds=max_q_age,
                    max_spread_bps=max_spread,
                    require_timestamp=is_live_or_paper,
                )
                if not qv.valid:
                    exclusions.append({"symbol": sym, "reason": f"INVALID_QUOTE:{','.join(qv.reasons)}"})
                    continue

            etf_m = compute_intraday_metrics(sym, as_of, market_data, context)
            px = float(etf_m.get("price") or 0.0)
            if px <= 0:
                continue
            etf_chg = float(etf_m.get("change_pct") or 0.0)
            open_px = float(etf_m.get("open_price") or etf_m.get("open") or 0.0)
            vwap_px = etf_m.get("vwap")

            und_sym = DEFAULT_UNDERLYING_MAP.get(sym, "QQQ")
            und_m = compute_intraday_metrics(und_sym, as_of, market_data, context)
            und_chg = float(und_m.get("change_pct") or 0.0)
            und_px = float(und_m.get("price") or 0.0)
            und_open = float(und_m.get("open_price") or und_m.get("open") or 0.0)
            und_vwap = und_m.get("vwap")

            if und_chg < min_und_chg:
                exclusions.append({"symbol": sym, "reason": f"WEAK_UNDERLYING:{und_sym}={und_chg:+.2f}%<{min_und_chg:+.2f}%"})
                continue
            if req_above_open and und_open > 0 and und_px > 0 and und_px < und_open * 0.999:
                exclusions.append({"symbol": sym, "reason": f"UNDERLYING_BELOW_OPEN:{und_sym}"})
                continue
            if req_above_vwap and und_vwap is not None and und_vwap > 0 and und_px > 0 and und_px < und_vwap * 0.999:
                exclusions.append({"symbol": sym, "reason": f"UNDERLYING_BELOW_VWAP:{und_sym}"})
                continue

            if etf_chg < min_etf_chg:
                exclusions.append({"symbol": sym, "reason": f"LOW_INTRADAY_MOMENTUM:{etf_chg:+.2f}%<{min_etf_chg:+.2f}%"})
                continue
            if etf_chg > max_etf_chase:
                exclusions.append({"symbol": sym, "reason": f"OVER_CHASED:{etf_chg:+.2f}%>{max_etf_chase:+.2f}%"})
                continue
            if req_above_open and open_px > 0 and px < open_px:
                exclusions.append({"symbol": sym, "reason": "BELOW_OPEN"})
                continue
            if req_above_vwap and vwap_px is not None and vwap_px > 0 and px < vwap_px:
                exclusions.append({"symbol": sym, "reason": "BELOW_VWAP"})
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            atr = calc_atr(bars, 14) if bars else None
            rvol = compute_rvol(detail, bars) if detail is not None else None
            atr_stop_dist = min(px * (hard_stop_pct / 100.0), 0.75 * atr) if (atr is not None and atr > 0) else px * (hard_stop_pct / 100.0)
            stop_loss = max(0.01, px - max(px * 0.012, atr_stop_dist))
            target_px = px * (1.0 + tp_pct / 100.0)
            rrr = (target_px - px) / max(1e-6, px - stop_loss)

            rs_vs_spy = und_chg - spy_chg
            rvol_bonus = min(15.0, max(0.0, (float(rvol or 1.1) - 0.8) * 12.0))
            score = min(98.0, 58.0 + und_chg * 9.0 + rs_vs_spy * 6.0 + etf_chg * 2.2 + rvol_bonus)
            candidates_diag.append(
                {
                    "symbol": sym,
                    "underlying": und_sym,
                    "score": round(score, 2),
                    "etf_change_pct": round(etf_chg, 2),
                    "underlying_change_pct": round(und_chg, 2),
                    "rrr": round(rrr, 2),
                }
            )
            scored.append(
                {
                    "symbol": sym,
                    "underlying": und_sym,
                    "price": px,
                    "score": score,
                    "etf_chg": etf_chg,
                    "und_chg": und_chg,
                    "stop_loss": round(stop_loss, 4),
                    "target": round(target_px, 4),
                    "rrr": round(rrr, 2),
                    "rvol": rvol,
                }
            )

        scored.sort(key=lambda x: (-x["score"], x["symbol"]))
        buffer_rate = 0.0020
        buy_intents: list[OrderIntent] = []
        per_slot_cap = (
            deployable_usd * pos_size_pct
            if available_slots is None
            else (deployable_usd * pos_size_pct / max(1, available_slots))
        )
        cand_iter = scored if available_slots is None else scored[:available_slots]

        for cand in cand_iter:
            px = cand["price"]
            alloc_usd = min(deployable_usd, per_slot_cap * min(1.0, max(0.75, float(regime.size_multiplier or 1.0))))
            qty = float(math.floor(alloc_usd / (px * (1.0 + buffer_rate))))
            if qty < 1.0 or qty * px < min_order_usd:
                continue
            notional = qty * px
            deployable_usd = max(0.0, deployable_usd - notional * (1.0 + buffer_rate))
            eff_weight = round(notional / total_equity, 6)
            buy_intents.append(
                self.build_intent(
                    symbol=cand["symbol"],
                    side="buy",
                    qty=qty,
                    price=px,
                    context=context,
                    target_weight=eff_weight,
                    rationale_summary=(
                        f"LevDayTrade(5%) buy {cand['symbol']} ({cand['underlying']} {cand['und_chg']:+.2f}%, "
                        f"ETF {cand['etf_chg']:+.2f}%, VIX {vix_val:.1f}, EOD flatten)"
                    ),
                    indicators={
                        "score": round(cand["score"], 2),
                        "underlying": cand["underlying"],
                        "underlying_change_pct": round(cand["und_chg"], 3),
                        "etf_change_pct": round(cand["etf_chg"], 3),
                        "stop_loss": cand["stop_loss"],
                        "target": cand["target"],
                        "rrr": cand["rrr"],
                        "rvol": cand["rvol"],
                        "vix": round(vix_val, 2),
                    },
                    feeds_used=["live_quotes", "market_data"],
                    confidence=min(0.94, max(0.62, cand["score"] / 100.0)),
                )
            )

        record_diagnostic(
            context,
            self.strategy_id,
            {
                "status": "ok",
                "regime": regime.regime,
                "vix": vix_val,
                "candidates": candidates_diag,
                "exclusions": exclusions,
                "sells": len(sell_intents),
                "buys": len(buy_intents),
            },
        )
        return sell_intents + buy_intents
