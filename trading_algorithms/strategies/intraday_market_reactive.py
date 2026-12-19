"""Intraday Market-Reactive Strategy (v3 — Risk-Aware Market Reactive).

Preserves v2's transparent 40/20/25/15 scoring baseline while upgrading real-trading
safety (P0) and market-reactive execution quality (P1):

P0 (Live-Trading Safety):
  - Strict LiveQuote validation via `as_of`, freshness, spread, halt, and coverage checks.
  - Never substitutes daily bar closes for real-time quotes when `strict_live_quotes=True`.
  - No optimistic cash/slot recycling from unexecuted sell orders before fill confirmation.
  - Strategy-level position ownership isolation (`owner_strategy_id`): never liquidates
    manual holdings or positions owned by another strategy.
  - Account-level risk state gating (daily loss limit, failure breaker, kill switch,
    same-day stop-out re-entry lock, daily trade cap, pending-order deduplication),
    always allowing risk-reducing exits.

P1 (Strategy & Risk Craft):
  - Two-layer market regime (structural trend + intraday flow) with asymmetric hysteresis.
  - Dynamic cross-sector liquidity universe (GICS 11 sectors separated from sub-industries).
  - Anti-chasing entry gates: post-open confirmation, VWAP alignment, RVOL, ATR overextension
    guard, and live-price Risk/Reward ratio check.
  - Risk-budget position sizing (`risk_per_trade / stop_distance`) capped by single-name,
    GICS sector, and gross exposure limits.
  - Non-widening initial stop loss + stepped trailing stop + volatility- & sector-adjusted
    intraday laggard cut.
  - Explicit intraday holding horizon & EOD policy (`holding_horizon="intraday_reactive"`).
"""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.data_quality import (
    effective_quant_pick_score,
    has_sufficient_live_coverage,
    is_feed_fresh,
    validate_live_quote,
)
from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.portfolio_risk import compute_portfolio_risk_snapshot
from trading_algorithms.regime import (
    BENCHMARK_ETFS,
    SECTOR_ETFS,
    compute_intraday_metrics,
    evaluate_market_regime,
    get_ticker_sector,
)
from trading_algorithms.sizing import calculate_risk_based_size
from trading_algorithms.strategies.base import (
    BaseStrategy,
    bars_up_to,
    calc_atr,
    calc_return_pct,
    calc_sma,
    resolve_available_slots,
    round_us_tick,
)
from trading_algorithms.universe import (
    CROSS_SECTOR_LIQUID_SEED,
    GICS_SECTOR_ETFS,
    LEVERAGED_INTRADAY_ETFS,
    build_dynamic_universe,
    compute_rvol,
    get_smart_group,
    get_sub_industry,
    get_ticker_gics_sector,
    is_leveraged_etf,
    is_secondary_dual_class,
)

# Preserved for backward compatibility with runner/tests; v3 expands via CROSS_SECTOR_LIQUID_SEED
DEFAULT_LIQUID_LEADERS: list[str] = list(CROSS_SECTOR_LIQUID_SEED)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class IntradayMarketReactiveStrategy(BaseStrategy):
    """Market-reactive intraday momentum & sector-rotation strategy (v3)."""

    strategy_id = "intraday_market_reactive"
    display_name = "Intraday Market Reactive (v3)"
    holding_horizon = "intraday_reactive"
    overnight_hold_policy = "flatten_losers_eod"
    description = (
        "Risk-aware intraday momentum & GICS sector-rotation strategy. Validates live quote "
        "freshness/spreads, evaluates two-layer regime with hysteresis, selects dynamic liquid "
        "leaders with anti-chasing VWAP/ATR/RRR gates, sizes by risk budget, and protects "
        "capital with non-widening ATR stops and volatility/sector-adjusted laggard cuts."
    )
    default_params: dict[str, Any] = {
        # Baseline scoring weights preserved verbatim (40/20/25/15) until walk-forward validated
        "scoring_profile": "v2_40_20_25_15",
        "universe": list(CROSS_SECTOR_LIQUID_SEED),
        "use_dynamic_universe": True,
        "min_avg_dollar_volume_usd": 20_000_000.0,
        "max_spread_bps": 35.0,
        "max_extended_spread_bps": 80.0,
        "include_top_picks": True,
        "top_picks_horizons": ["short_term", "mid_term", "overall"],
        "min_quant_score": 82.0,
        "allow_sector_etf_fallback": True,
        "max_positions": 5,
        "position_size_pct": 0.18,
        "cooldown_days": 0,
        "min_order_usd": 25.0,
        # P0 Live-trading safety switches
        "strict_live_quotes": True,
        "require_quote_timestamp": True,
        "max_quote_age_seconds": 180.0,
        "min_live_coverage_ratio": 0.50,
        "use_unsettled_sell_proceeds": False,
        "enforce_position_ownership": True,
        "strict_position_ownership": False,
        "enforce_feed_freshness": True,
        "max_external_feed_age_hours": 24.0,
        # P1 Anti-chasing entry confirmation thresholds
        "min_intraday_change_pct": 0.30,
        "max_intraday_extension_pct": 10.0,
        "max_from_open_pct": 6.0,
        "min_rs_vs_spy_pct": 0.25,
        "defensive_min_rs_vs_spy_pct": 0.75,
        "require_above_open": True,
        "open_tolerance_pct": 0.20,
        "require_above_vwap": True,
        "vwap_tolerance_pct": 0.15,
        "max_above_vwap_pct": 3.5,
        "min_rvol": 0.70,
        "max_atr_extension": 2.5,
        "min_risk_reward": 1.5,
        "min_sma20_ratio": 0.97,
        # P1 Risk-budget sizing & exposure caps (risk_per_trade_pct is in percentage points: 0.75 = 0.75%)
        "use_risk_based_sizing": True,
        "risk_per_trade_pct": 0.75,
        "max_single_position_pct": 0.18,
        "max_sector_exposure_pct": 0.35,
        "max_sub_industry_exposure_pct": 0.25,
        "max_positions_per_sub_industry": 2,
        "max_gross_exposure_pct": 0.95,
        "max_portfolio_open_risk_pct": 4.0,
        "est_roundtrip_cost_bps": 22.0,
        "leveraged_roundtrip_cost_bps": 30.0,
        "enabled": True,
        # Dedicated Leveraged Intraday Sleeve (opt-in; 10-15% total equity cap, RISK_ON_TREND only, same-day only)
        "enable_leveraged_intraday_sleeve": False,
        "leveraged_etfs": list(LEVERAGED_INTRADAY_ETFS.keys()),
        "leveraged_sleeve_target_pct": 0.125,
        "max_leveraged_exposure_pct": 0.15,
        "leveraged_hard_stop_pct": 2.5,
        "leveraged_trailing_stop_pct": 1.2,
        "leveraged_take_profit_pct": 6.0,
        "leveraged_eod_flatten_minutes": 15,
        # P1 Exit / risk protection thresholds
        "hard_stop_pct": 3.5,
        "atr_stop_mult": 1.5,
        "take_profit_pct": 9.0,
        "trailing_activate_pct": 2.0,
        "trailing_stop_pct": 2.0,
        "tight_trailing_activate_pct": 5.0,
        "tight_trailing_stop_pct": 1.2,
        # Volatility- & sector-adjusted intraday laggard cut
        "enable_laggard_cut": True,
        "laggard_market_up_pct": 0.50,
        "laggard_stock_down_pct": -1.50,
        "laggard_min_underperf_pct": 2.00,
        "laggard_min_sector_underperf_pct": 0.75,
        "laggard_atr_mult": 0.65,
        # Regime hysteresis & macro guards
        "upgrade_persistence": 2,
        "vix_defensive_threshold": 26.0,
        "vix_crisis_threshold": 32.0,
        "use_earnings_blackout": True,
        "earnings_blackout_days": 2,
    }

    @staticmethod
    def _collect_top_picks(
        context: MarketContext | None,
        horizons: list[str],
        min_score: float,
        *,
        enforce_freshness: bool = True,
        max_age_hours: float = 24.0,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        if context is None or not context.top_picks:
            return scores
        if enforce_freshness and context.statuses:
            if not is_feed_fresh(context, "stock_api_top_picks", max_age_hours=max_age_hours)[0]:
                return scores
        for hz in horizons:
            for item in context.top_picks.get(hz, []) or []:
                if not isinstance(item, dict):
                    continue
                ok, eff_sc = effective_quant_pick_score(item, min_score)
                if not ok:
                    continue
                sym = str(item.get("ticker") or item.get("symbol") or "").strip().upper()
                if sym:
                    scores[sym] = max(scores.get(sym, 0.0), eff_sc)
        return scores

    def _is_owned_by_strategy(
        self,
        owner_strategy_id: str | None,
        *,
        is_live_or_paper: bool = False,
    ) -> bool:
        if not bool(self.params.get("enforce_position_ownership", True)) and not is_live_or_paper:
            return True
        owner = str(owner_strategy_id or "").strip()
        if not owner:
            if is_live_or_paper:
                return False
            return not bool(self.params.get("strict_position_ownership", False))
        return owner == self.strategy_id

    def _compute_dynamic_stop(
        self,
        entry_price: float,
        peak_price: float,
        atr14: float | None,
        params: dict[str, Any],
        *,
        initial_stop_floor: float | None = None,
    ) -> tuple[float, bool]:
        hard_stop_pct = float(params.get("hard_stop_pct", 3.5))
        atr_mult = float(params.get("atr_stop_mult", 1.5))
        trail_act = float(params.get("trailing_activate_pct", 2.0))
        trail_pct = float(params.get("trailing_stop_pct", 2.0))
        tight_act = float(params.get("tight_trailing_activate_pct", 5.0))
        tight_pct = float(params.get("tight_trailing_stop_pct", 1.2))

        pct_stop = entry_price * (1.0 - hard_stop_pct / 100.0)
        if atr14 is not None and atr14 > 0:
            atr_stop = entry_price - atr_mult * atr14
            base_stop = max(pct_stop, min(atr_stop, entry_price * 0.985))
        else:
            base_stop = pct_stop

        effective_stop = base_stop
        if initial_stop_floor is not None and initial_stop_floor > 0:
            effective_stop = max(effective_stop, initial_stop_floor)

        trailing_active = False
        gain_from_entry_pct = ((peak_price / entry_price) - 1.0) * 100.0 if entry_price > 0 else 0.0
        if gain_from_entry_pct >= tight_act:
            t_stop = peak_price * (1.0 - tight_pct / 100.0)
            if t_stop > effective_stop:
                effective_stop = t_stop
                trailing_active = True
        elif gain_from_entry_pct >= trail_act:
            t_stop = peak_price * (1.0 - trail_pct / 100.0)
            if t_stop > effective_stop:
                effective_stop = t_stop
                trailing_active = True

        return round_us_tick(effective_stop), trailing_active

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        strict_live = bool(params.get("strict_live_quotes", True))
        max_quote_age = float(params.get("max_quote_age_seconds", 180.0))
        max_spread_bps = float(params.get("max_spread_bps", 35.0))
        sess_name = str((context.market_session or {}).get("session") or "").strip().lower() if context else ""
        if sess_name in ("pre_market", "after_market"):
            max_spread_bps = max(max_spread_bps, float(params.get("max_extended_spread_bps", 80.0)))
        is_live_or_paper = bool(
            context is not None and str(context.execution_mode or "backtest").strip().lower() in ("live", "paper")
        )
        # P0: Never recycle unexecuted sell proceeds in live/paper mode; never bypass strict_live_quotes
        use_unsettled_sell = False if is_live_or_paper else bool(params.get("use_unsettled_sell_proceeds", False))
        effective_strict_live = True if is_live_or_paper else (
            strict_live and bool(context is not None and (context.live_quotes or context.live_quote_details))
        )

        regime = evaluate_market_regime(
            as_of,
            market_data,
            context,
            vix_defensive_threshold=float(params.get("vix_defensive_threshold", 26.0)),
            vix_crisis_threshold=float(params.get("vix_crisis_threshold", 32.0)),
            strict_live_quotes=effective_strict_live,
            upgrade_persistence=int(params.get("upgrade_persistence", 2)),
        )
        if context is not None:
            context.market_regime = regime.to_dict()
            context.regime_history.append(
                {
                    "regime": regime.regime,
                    "raw_regime": regime.raw_regime,
                    "as_of": context.fetched_at,
                }
            )

        buffer_rate = 0.0020
        min_order_usd = float(params.get("min_order_usd", 25.0))

        sell_intents: list[OrderIntent] = []
        exited_symbols: set[str] = set()
        projected_bp = portfolio.effective_available_buying_power_usd()

        take_profit_pct = float(params.get("take_profit_pct", 9.0))
        enable_laggard_cut = bool(params.get("enable_laggard_cut", True))
        laggard_mkt_up = float(params.get("laggard_market_up_pct", 0.50))
        laggard_stk_dn = float(params.get("laggard_stock_down_pct", -1.50))
        laggard_underperf = float(params.get("laggard_min_underperf_pct", 2.00))
        laggard_sec_underperf = float(params.get("laggard_min_sector_underperf_pct", 0.75))
        laggard_atr_mult = float(params.get("laggard_atr_mult", 0.65))

        pending_sells = {s.strip().upper() for s in (portfolio.pending_sell_symbols or set())}
        pending_buys = {s.strip().upper() for s in (portfolio.pending_buy_symbols or set())}
        for po in portfolio.pending_orders:
            if po.status in ("open", "partial") and po.remaining_qty > 0:
                if po.side.strip().lower() == "sell":
                    pending_sells.add(po.symbol.strip().upper())
                elif po.side.strip().lower() == "buy":
                    pending_buys.add(po.symbol.strip().upper())

        # 1) RISK-REDUCING EXITS (always run even when strategy enabled=False)
        for raw_sym, pos in sorted(portfolio.positions.items()):
            sym = raw_sym.strip().upper()
            if not self._is_owned_by_strategy(pos.owner_strategy_id, is_live_or_paper=is_live_or_paper):
                continue
            if sym in pending_sells:
                continue
            sellable_qty = float(pos.sellable_qty)
            if sellable_qty < 1.0:
                continue

            metrics = compute_intraday_metrics(
                sym,
                as_of,
                market_data,
                context,
                strict_live_quotes=effective_strict_live,
                max_quote_age_seconds=max_quote_age,
            )
            price = metrics["price"]
            if price is None or price <= 0:
                # P1: Never silently ignore quote failure on an exposed held position
                if context is not None:
                    context.risk_alerts.append(
                        {
                            "type": "QUOTE_FAILURE_HOLDING_EXPOSED",
                            "symbol": sym,
                            "strategy_id": self.strategy_id,
                            "as_of": as_of,
                            "is_leveraged": is_leveraged_etf(sym),
                            "reasons": list(metrics.get("quote_reasons") or ["MISSING_LIVE_QUOTE"]),
                        }
                    )
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            atr14 = calc_atr(bars, 14) if len(bars) >= 15 else None

            avg_price = float(pos.avg_price or 0.0)
            ref_entry = avg_price if avg_price > 0 else price
            peak_price = max(float(pos.peak_price or 0.0), ref_entry, price)
            unrealized_pct = ((price / ref_entry) - 1.0) * 100.0 if ref_entry > 0 else 0.0
            day_chg = metrics["change_pct"]

            eff_exit_params = (
                {
                    **params,
                    "hard_stop_pct": float(params.get("leveraged_hard_stop_pct", 2.5)),
                    "trailing_stop_pct": float(params.get("leveraged_trailing_stop_pct", 1.2)),
                }
                if is_leveraged_etf(sym)
                else params
            )
            eff_tp_pct = float(params.get("leveraged_take_profit_pct", 6.0)) if is_leveraged_etf(sym) else take_profit_pct
            stop_level, trailing_active = self._compute_dynamic_stop(
                ref_entry,
                peak_price,
                atr14,
                eff_exit_params,
                initial_stop_floor=pos.initial_stop_loss,
            )
            tp_level = round_us_tick(ref_entry * (1.0 + eff_tp_pct / 100.0))

            exit_reasons: list[str] = []
            sess = context.market_session if (context and isinstance(context.market_session, dict)) else {}
            mins_to_close = sess.get("minutes_to_regular_close")
            lev_flatten_mins = max(1, int(params.get("leveraged_eod_flatten_minutes", 15)))
            is_lev_eod_flatten = is_leveraged_etf(sym) and (
                sess.get("session") == "after_market"
                or (mins_to_close is not None and int(mins_to_close) <= lev_flatten_mins)
            )
            if is_lev_eod_flatten:
                exit_reasons.append(
                    f"leveraged_eod_flatten(session={sess.get('session')}, mins_to_close={mins_to_close})"
                )
            elif price <= stop_level:
                tag = "trailing_stop" if trailing_active else "stop_loss"
                exit_reasons.append(f"{tag}(px={price:.2f}<={stop_level:.2f}, peak={peak_price:.2f})")
            elif price >= tp_level:
                exit_reasons.append(f"take_profit(px={price:.2f}>={tp_level:.2f})")
            elif regime.regime == "CRISIS_HALT" and unrealized_pct <= -1.0:
                exit_reasons.append(f"crisis_regime_cut(regime={regime.regime}, pnl={unrealized_pct:+.2f}%)")
            elif (
                enable_laggard_cut
                and day_chg is not None
                and regime.benchmark_change_pct is not None
                and (
                    (regime.spy_change_pct is not None and regime.spy_change_pct >= laggard_mkt_up)
                    or (regime.qqq_change_pct is not None and regime.qqq_change_pct >= laggard_mkt_up + 0.30)
                )
            ):
                rs_vs_bench = day_chg - regime.benchmark_change_pct
                vol_floor = laggard_stk_dn
                if atr14 is not None and price > 0:
                    atr_pct = (atr14 / price) * 100.0
                    vol_floor = min(laggard_stk_dn, -laggard_atr_mult * atr_pct)
                sec_etf = get_ticker_gics_sector(sym)
                sec_chg = regime.sector_changes.get(sec_etf) if sec_etf else None
                rs_vs_sector = (day_chg - sec_chg) if sec_chg is not None else rs_vs_bench

                if (
                    day_chg <= vol_floor
                    and rs_vs_bench <= -laggard_underperf
                    and rs_vs_sector <= -laggard_sec_underperf
                ):
                    exit_reasons.append(
                        f"intraday_laggard_cut(day={day_chg:+.2f}%, bench={regime.benchmark_change_pct:+.2f}%, "
                        f"rs={rs_vs_bench:+.2f}%, sec_rs={rs_vs_sector:+.2f}%)"
                    )

            if not exit_reasons:
                continue

            sell_qty = float(math.floor(sellable_qty))
            if sell_qty < 1.0:
                continue

            intent = self.build_intent(
                symbol=sym,
                side="sell",
                qty=sell_qty,
                price=price,
                context=context,
                target_weight=0.0,
                rationale_summary=f"Market-reactive exit {sym}: {', '.join(exit_reasons)}",
                indicators={
                    "price": round(price, 4),
                    "avg_price": round(avg_price, 4),
                    "peak_price": round(peak_price, 4),
                    "stop_level": stop_level,
                    "take_profit": tp_level,
                    "unrealized_pnl_pct": round(unrealized_pct, 2),
                    "intraday_change_pct": day_chg,
                    "benchmark_change_pct": regime.benchmark_change_pct,
                    "regime": regime.regime,
                    "holding_horizon": self.holding_horizon,
                    "exit_stage": "signal_emitted",
                },
                feeds_used=["live_quotes", "market_regime"],
                confidence=0.92,
            )
            intent.is_risk_reducing = True
            sell_intents.append(intent)
            exited_symbols.add(sym)
            if use_unsettled_sell:
                projected_bp += sell_qty * price * (1.0 - buffer_rate)

        # 2) ENTRY GATES
        if not bool(params.get("enabled", True)):
            return sell_intents
        if not self.session_allows_entry(context):
            return sell_intents
        total_equity = float(portfolio.total_equity_usd)
        allocated_equity = self.strategy_allocated_equity(portfolio)
        alloc_scale = (allocated_equity / total_equity) if total_equity > 0 else 0.0
        if total_equity <= 0 or allocated_equity <= 0 or not regime.allow_new_entries:
            return sell_intents

        acct = portfolio.account_risk
        if acct is None:
            if is_live_or_paper:
                return sell_intents
        else:
            max_dl = float(params.get("max_daily_loss_pct", 2.5))
            max_fail = int(params.get("max_consecutive_failures", 3))
            max_trades = int(params.get("max_daily_trades", 40))
            eff_daily_pnl = acct.compute_daily_pnl_pct(current_equity_usd=total_equity)
            if (
                acct.kill_switch_active
                or eff_daily_pnl <= -abs(max_dl)
                or acct.consecutive_order_failures >= max_fail
                or acct.daily_trade_count >= max_trades
            ):
                return sell_intents

        # P0: In live/paper mode, missing/offline live quotes MUST block all new buys
        if not self.market_data_allows_entry(context):
            return sell_intents

        req_ts = bool(params.get("require_quote_timestamp", True)) and effective_strict_live
        if effective_strict_live and context is not None and context.live_quote_details:
            ok_cov, _cov_meta = has_sufficient_live_coverage(
                list(BENCHMARK_ETFS),
                context,
                now_utc=context.fetched_at or None,
                min_valid_ratio=float(params.get("min_live_coverage_ratio", 0.50)),
                max_age_seconds=max_quote_age,
                require_timestamp=req_ts,
            )
            if not ok_cov:
                return sell_intents

        active_held = {
            s.strip().upper()
            for s, pos in portfolio.positions.items()
            if float(pos.qty) > 0
            and (not use_unsettled_sell or s.strip().upper() not in exited_symbols)
        }
        occupied_slots = active_held | pending_buys
        _eff_max_pos, available_slots = resolve_available_slots(
            params.get("max_positions", 5),
            len(occupied_slots),
            regime_scale=regime.max_positions_scale,
        )
        if available_slots is not None and available_slots <= 0:
            return sell_intents

        raw_pool: list[str] = []
        seen: set[str] = set()
        for sym in params.get("universe") or CROSS_SECTOR_LIQUID_SEED:
            s = str(sym).strip().upper()
            if s and not is_secondary_dual_class(s) and s not in seen:
                seen.add(s)
                raw_pool.append(s)

        top_pick_scores: dict[str, float] = {}
        if bool(params.get("include_top_picks", True)):
            horizons = [str(h) for h in (params.get("top_picks_horizons") or ["short_term", "mid_term", "overall"])]
            top_pick_scores = self._collect_top_picks(
                context,
                horizons,
                float(params.get("min_quant_score", 82.0)),
                enforce_freshness=bool(params.get("enforce_feed_freshness", True)),
                max_age_hours=float(params.get("max_external_feed_age_hours", 24.0)),
            )
            for sym in sorted(top_pick_scores):
                if not is_secondary_dual_class(sym) and sym not in seen:
                    seen.add(sym)
                    raw_pool.append(sym)

        if bool(params.get("allow_sector_etf_fallback", True)):
            for etf in regime.leading_sectors:
                if etf not in seen:
                    seen.add(etf)
                    raw_pool.append(etf)

        if bool(params.get("use_dynamic_universe", True)):
            candidates_pool = build_dynamic_universe(
                raw_pool,
                market_data,
                as_of=as_of,
                live_quote_details=context.live_quote_details if context else None,
                min_avg_dollar_volume_usd=float(params.get("min_avg_dollar_volume_usd", 20_000_000.0)),
                max_spread_bps=max_spread_bps,
            )
        else:
            candidates_pool = raw_pool

        min_day_chg = float(params.get("min_intraday_change_pct", 0.30))
        max_day_ext = float(params.get("max_intraday_extension_pct", 10.0))
        max_from_open = float(params.get("max_from_open_pct", 6.0))
        min_rs = (
            float(params.get("defensive_min_rs_vs_spy_pct", 0.75))
            if regime.regime == "RISK_OFF_DEFENSIVE"
            else float(params.get("min_rs_vs_spy_pct", 0.25))
        )
        require_above_open = bool(params.get("require_above_open", True))
        open_tol = float(params.get("open_tolerance_pct", 0.20))
        require_above_vwap = bool(params.get("require_above_vwap", True))
        vwap_tol = float(params.get("vwap_tolerance_pct", 0.15))
        max_above_vwap = float(params.get("max_above_vwap_pct", 3.5))
        min_rvol = float(params.get("min_rvol", 0.70))
        max_atr_ext = float(params.get("max_atr_extension", 2.5))
        min_rrr = float(params.get("min_risk_reward", 1.5))
        min_sma20_ratio = float(params.get("min_sma20_ratio", 0.97))
        use_earnings_blackout = bool(params.get("use_earnings_blackout", True))
        blackout_days = max(0, int(params.get("earnings_blackout_days", 2)))
        stopped_out_today = {s.strip().upper() for s in (acct.stopped_out_today if acct else set())}

        bench_chg = regime.benchmark_change_pct if regime.benchmark_change_pct is not None else 0.0
        spy_chg = regime.spy_change_pct if regime.spy_change_pct is not None else bench_chg

        scored_candidates: list[dict[str, Any]] = []
        for sym in candidates_pool:
            if sym in occupied_slots or sym in exited_symbols or sym in stopped_out_today:
                continue
            if is_leveraged_etf(sym):
                continue

            if use_earnings_blackout and context and context.earnings_by_ticker:
                ev = context.earnings_by_ticker.get(sym)
                if isinstance(ev, dict) and ev.get("daysAway") is not None:
                    try:
                        days_away = int(ev["daysAway"])
                        if 0 <= days_away <= blackout_days:
                            continue
                    except (TypeError, ValueError):
                        pass

            detail = context.live_quote_details.get(sym) if context else None
            if detail is not None:
                q_res = validate_live_quote(
                    detail,
                    now_utc=(context.fetched_at or None) if context else None,
                    max_age_seconds=max_quote_age,
                    max_spread_bps=max_spread_bps,
                    require_timestamp=req_ts,
                )
                if not q_res.valid:
                    continue

            metrics = compute_intraday_metrics(
                sym,
                as_of,
                market_data,
                context,
                strict_live_quotes=effective_strict_live,
                max_quote_age_seconds=max_quote_age,
            )
            price = metrics["price"]
            day_chg = metrics["change_pct"]
            from_open = metrics["from_open_pct"]

            if price is None or price <= 0 or day_chg is None:
                continue
            if day_chg < min_day_chg or day_chg > max_day_ext:
                continue
            if require_above_open and from_open is not None:
                if from_open < -open_tol or from_open > max_from_open:
                    continue

            if detail is not None and detail.vwap is not None and detail.vwap > 0:
                vwap_diff_pct = ((price / detail.vwap) - 1.0) * 100.0
                if require_above_vwap and vwap_diff_pct < -vwap_tol:
                    continue
                if vwap_diff_pct > max_above_vwap:
                    continue

            rs_vs_spy = day_chg - spy_chg
            if rs_vs_spy < min_rs:
                continue

            bars = bars_up_to(market_data.get(sym), as_of)
            sma20 = calc_sma(bars, 20)
            if sma20 is not None and price < sma20 * min_sma20_ratio:
                continue

            sess_info = context.market_session if (context and isinstance(context.market_session, dict)) else {}
            sess_frac = 1.0
            if sess_info.get("session") == "regular" and sess_info.get("minutes_to_regular_close") is not None:
                try:
                    mins_left = float(sess_info["minutes_to_regular_close"])
                    sess_frac = max(0.10, min(1.0, (390.0 - mins_left) / 390.0))
                except (TypeError, ValueError):
                    sess_frac = 1.0
            # Single-exchange IEX feeds (~2.5% US share) cannot be compared against consolidated ADV
            is_iex_partial_vol = bool(
                detail is not None
                and str(detail.source or "").lower() in ("alpaca_iex", "alpaca_iex_mid", "tiingo_iex")
                and detail.avg_daily_volume is None
            )
            rvol = (
                None
                if is_iex_partial_vol
                else compute_rvol(
                    detail.volume if detail is not None else None,
                    bars,
                    avg_daily_volume=detail.avg_daily_volume if detail is not None else None,
                    session_fraction_elapsed=sess_frac,
                )
            )
            if rvol is not None and rvol < min_rvol:
                continue

            atr14 = calc_atr(bars, 14) if len(bars) >= 15 else None
            prev_close = metrics.get("prev_close")
            if atr14 is not None and atr14 > 0 and prev_close is not None and prev_close > 0:
                intraday_move_atr = (price - prev_close) / atr14
                if intraday_move_atr > max_atr_ext:
                    continue

            init_stop, _ = self._compute_dynamic_stop(price, price, atr14, params)
            init_tp = round_us_tick(price * (1.0 + take_profit_pct / 100.0))
            rt_cost_bps = float(params.get("est_roundtrip_cost_bps", 22.0))
            cost_per_share = price * (rt_cost_bps / 10000.0)
            risk_per_share = (price - init_stop) + cost_per_share
            reward_per_share = (init_tp - price) - cost_per_share
            if risk_per_share <= 0 or reward_per_share <= 0 or (reward_per_share / risk_per_share) < min_rrr:
                continue
            live_rrr = round(reward_per_share / risk_per_share, 2)

            # Preserved v2 40/20/25/15 scoring baseline
            rs_score = _clamp(20.0 + rs_vs_spy * 6.0, 0.0, 40.0)

            sector_etf = get_ticker_gics_sector(sym) or get_ticker_sector(sym)
            sector_chg = regime.sector_changes.get(sector_etf) if sector_etf else None
            if sector_etf in regime.leading_sectors:
                sector_rank = regime.leading_sectors.index(sector_etf)
                sector_score = 20.0 - (sector_rank * 2.5)
            elif sector_etf in regime.lagging_sectors:
                sector_score = 2.0
            elif sector_chg is not None:
                sector_score = _clamp(10.0 + sector_chg * 3.0, 4.0, 16.0)
            else:
                sector_score = 10.0

            ret5 = calc_return_pct(bars, 5)
            ret20 = calc_return_pct(bars, 20)
            trend_pts = 12.5
            if sma20 is not None and price > sma20:
                trend_pts += 4.5
            if ret5 is not None:
                trend_pts += _clamp(ret5 * 0.6, -4.0, 4.0)
            if ret20 is not None:
                trend_pts += _clamp(ret20 * 0.25, -4.0, 4.0)
            trend_score = _clamp(trend_pts, 0.0, 25.0)

            q_score = top_pick_scores.get(sym)
            sm_fresh = True
            if bool(params.get("enforce_feed_freshness", True)) and context and context.statuses:
                sm_fresh = is_feed_fresh(
                    context,
                    "alpha_on_tap",
                    max_age_hours=float(params.get("max_external_feed_age_hours", 24.0)),
                )[0]
            sm_hit = bool(sm_fresh and context and context.smart_money.get(sym))
            quant_pts = 0.0
            if q_score is not None:
                quant_pts += _clamp((q_score - 70.0) * 0.35, 2.0, 10.0)
            else:
                quant_pts += 5.0
            if sm_hit:
                quant_pts += 5.0
            quant_score = _clamp(quant_pts, 0.0, 15.0)

            composite = round(rs_score + sector_score + trend_score + quant_score, 2)

            feeds = ["live_quotes", "market_regime"]
            if bars:
                feeds.append("market_data")
            if q_score is not None:
                feeds.append("stock_api")
            if sm_hit:
                feeds.append("alpha_on_tap")

            scored_candidates.append(
                {
                    "symbol": sym,
                    "price": price,
                    "day_chg": day_chg,
                    "from_open": from_open,
                    "rs_vs_spy": round(rs_vs_spy, 2),
                    "sector_etf": sector_etf,
                    "sector_chg": sector_chg,
                    "composite": composite,
                    "rs_score": round(rs_score, 2),
                    "sector_score": round(sector_score, 2),
                    "trend_score": round(trend_score, 2),
                    "quant_score": round(quant_score, 2),
                    "stop_loss": init_stop,
                    "target": init_tp,
                    "live_rrr": live_rrr,
                    "rvol": rvol,
                    "feeds": feeds,
                    "is_etf": sym in GICS_SECTOR_ETFS or sym in SECTOR_ETFS,
                }
            )

        scored_candidates.sort(key=lambda c: (c["is_etf"], -c["composite"], -c["rs_vs_spy"], c["symbol"]))

        use_risk_sizing = bool(params.get("use_risk_based_sizing", True))
        base_pos_pct = max(0.01, float(params.get("position_size_pct", 0.18)))
        eff_pos_pct = base_pos_pct * regime.size_multiplier

        risk_snap = compute_portfolio_risk_snapshot(portfolio)
        pending_sector_usd: dict[str, float] = {}
        pending_sub_usd: dict[str, float] = {}
        pending_gross_usd = 0.0
        current_open_risk_usd = risk_snap.open_stop_risk_usd
        for po in portfolio.pending_orders:
            if po.side.strip().lower() == "buy" and po.status in ("open", "partial") and po.remaining_notional_usd > 0:
                pending_gross_usd += po.remaining_notional_usd

        raw_max_per_sub = params.get("max_positions_per_sub_industry", 2)
        max_per_sub = int(raw_max_per_sub) if (raw_max_per_sub is not None and int(raw_max_per_sub) > 0) else 0
        sub_ind_counts: dict[str, int] = {}
        if max_per_sub > 0:
            for held_s in occupied_slots:
                if held_s in exited_symbols:
                    continue
                sg_h = get_smart_group(held_s) or get_sub_industry(held_s)
                if sg_h:
                    sub_ind_counts[sg_h] = sub_ind_counts.get(sg_h, 0) + 1

        buy_intents: list[OrderIntent] = []
        for cand in scored_candidates:
            if available_slots is not None and len(buy_intents) >= available_slots:
                break
            sym = cand["symbol"]
            if is_secondary_dual_class(sym):
                continue
            cand_sg = get_smart_group(sym) or get_sub_industry(sym)
            if max_per_sub > 0 and not cand["is_etf"] and cand_sg and sub_ind_counts.get(cand_sg, 0) >= max_per_sub:
                continue
            price = float(cand["price"])
            sec_etf = cand["sector_etf"]

            if use_risk_sizing:
                rpt_pct = max(0.05, min(5.0, float(params.get("risk_per_trade_pct", 0.75))))
                sized = calculate_risk_based_size(
                    symbol=sym,
                    entry_price=price,
                    stop_price=float(cand["stop_loss"]),
                    portfolio=portfolio,
                    available_buying_power=min(projected_bp, allocated_equity),
                    regime_size_multiplier=regime.size_multiplier * alloc_scale,
                    risk_per_trade_pct=rpt_pct,
                    max_single_position_pct=float(params.get("max_single_position_pct", 0.18)),
                    max_sector_exposure_pct=float(params.get("max_sector_exposure_pct", 0.35)),
                    max_sub_industry_exposure_pct=float(params.get("max_sub_industry_exposure_pct", 0.25)),
                    max_gross_exposure_pct=float(params.get("max_gross_exposure_pct", 0.95)),
                    max_portfolio_open_risk_pct=float(params.get("max_portfolio_open_risk_pct", 4.0)),
                    current_open_risk_usd=current_open_risk_usd,
                    min_order_usd=min_order_usd,
                    buffer_rate=buffer_rate,
                    pending_sector_notional=pending_sector_usd,
                    pending_sub_industry_notional=pending_sub_usd,
                    pending_gross_notional=pending_gross_usd,
                )
                qty = float(sized.qty)
                target_weight = round(sized.target_weight, 4)
                sizing_meta = {
                    "sizing_mode": "risk_budget",
                    "risk_budget_usd": sized.risk_usd,
                    "capped_by": sized.capped_by,
                }
            else:
                alloc_usd = min(allocated_equity * eff_pos_pct, projected_bp)
                qty = float(math.floor(alloc_usd / (price * (1.0 + buffer_rate))))
                target_weight = eff_pos_pct * alloc_scale
                sizing_meta = {"sizing_mode": "fixed_weight"}

            if qty < 1.0 or (qty * price) < min_order_usd:
                continue

            sec_txt = f" sector={sec_etf}" if sec_etf else ""
            buy_intents.append(
                self.build_intent(
                    symbol=sym,
                    side="buy",
                    qty=qty,
                    price=price,
                    context=context,
                    target_weight=target_weight,
                    rationale_summary=(
                        f"Market-reactive buy {sym} [{regime.regime}]: day={cand['day_chg']:+.2f}%, "
                        f"RS={cand['rs_vs_spy']:+.2f}%{sec_txt}, score={cand['composite']:.1f}, "
                        f"rrr={cand['live_rrr']:.2f}, sl=${cand['stop_loss']:.2f}, tp=${cand['target']:.2f}"
                    ),
                    indicators={
                        "regime": regime.regime,
                        "structural_trend": regime.structural_trend,
                        "size_multiplier": regime.size_multiplier,
                        "price": round(price, 4),
                        "intraday_change_pct": cand["day_chg"],
                        "from_open_pct": cand["from_open"],
                        "rs_vs_spy_pct": cand["rs_vs_spy"],
                        "sector_etf": sec_etf,
                        "sector_change_pct": cand["sector_chg"],
                        "composite_score": cand["composite"],
                        "scoring_profile": params.get("scoring_profile", "v2_40_20_25_15"),
                        "score_breakdown": {
                            "rs": cand["rs_score"],
                            "sector": cand["sector_score"],
                            "trend": cand["trend_score"],
                            "quant": cand["quant_score"],
                        },
                        "stop_loss": cand["stop_loss"],
                        "target": cand["target"],
                        "live_rrr": cand["live_rrr"],
                        "rvol": cand["rvol"],
                        "holding_horizon": self.holding_horizon,
                        "overnight_hold_policy": self.overnight_hold_policy,
                        **sizing_meta,
                    },
                    feeds_used=cand["feeds"],
                    confidence=_clamp(cand["composite"] / 100.0, 0.55, 0.96),
                )
            )
            spent = qty * price * (1.0 + buffer_rate)
            projected_bp = max(0.0, projected_bp - spent)
            pending_gross_usd += qty * price
            current_open_risk_usd += qty * max(0.0, price - float(cand["stop_loss"]))
            if sec_etf:
                pending_sector_usd[sec_etf] = pending_sector_usd.get(sec_etf, 0.0) + (qty * price)
            if max_per_sub > 0 and not cand["is_etf"] and cand_sg:
                sub_ind_counts[cand_sg] = sub_ind_counts.get(cand_sg, 0) + 1

        # 3) DEDICATED LEVERAGED INTRADAY SLEEVE (opt-in; SOXL/TQQQ etc., 10-15% equity hard cap, RISK_ON_TREND only)
        sess_for_lev = context.market_session if (context and isinstance(context.market_session, dict)) else {}
        lev_mins_left = sess_for_lev.get("minutes_to_regular_close")
        lev_eod_cutoff = max(1, int(params.get("leveraged_eod_flatten_minutes", 15)))
        lev_near_close = (
            sess_for_lev.get("session") == "after_market"
            or (lev_mins_left is not None and int(lev_mins_left) <= lev_eod_cutoff)
        )
        # P0/P1: Block bull leveraged intraday sleeve if any inverse ETF is held OR pending buy,
        # or if VIX is missing/stale in live/paper mode.
        from trading_algorithms.universe import is_inverse_etf as _is_inv_etf

        has_inv_exposure = any(
            float(p.qty) > 0 and _is_inv_etf(s) for s, p in portfolio.positions.items()
        ) or any(_is_inv_etf(s) for s in pending_buys)
        vix_for_lev_ok = True
        if is_live_or_paper and bool(params.get("require_vix_for_leveraged", True)):
            if context is None or context.vix is None or not math.isfinite(float(context.vix)):
                vix_for_lev_ok = False
            elif context.statuses:
                for fk in ("vix", "indices_summary"):
                    if fk in context.statuses and not is_feed_fresh(context, fk, max_age_hours=24.0)[0]:
                        vix_for_lev_ok = False
                        break

        if (
            bool(params.get("enable_leveraged_intraday_sleeve", False))
            and regime.regime == "RISK_ON_TREND"
            and not lev_near_close
            and not has_inv_exposure
            and vix_for_lev_ok
            and projected_bp >= min_order_usd
        ):
            max_lev_pct = min(0.15, max(0.0, float(params.get("max_leveraged_exposure_pct", 0.15))))
            target_lev_pct = min(max_lev_pct, max(0.05, float(params.get("leveraged_sleeve_target_pct", 0.125))))
            max_gross_pct = max(0.0, float(params.get("max_gross_exposure_pct", 0.95)))
            max_sec_pct = max(0.05, float(params.get("max_sector_exposure_pct", 0.35)))
            cur_holdings_usd = sum(max(0.0, float(pos.market_value_usd)) for pos in portfolio.positions.values())
            gross_headroom_usd = max(0.0, total_equity * max_gross_pct - cur_holdings_usd - pending_gross_usd)
            cur_lev_usd = risk_snap.leveraged_exposure_usd
            lev_headroom_usd = max(0.0, total_equity * max_lev_pct - cur_lev_usd)
            lev_budget_usd = min(lev_headroom_usd, total_equity * target_lev_pct, gross_headroom_usd, projected_bp)

            if lev_budget_usd >= min_order_usd:
                lev_candidates: list[dict[str, Any]] = []
                for lev_sym in params.get("leveraged_etfs") or list(LEVERAGED_INTRADAY_ETFS.keys()):
                    ls = str(lev_sym).strip().upper()
                    if ls in occupied_slots or ls in exited_symbols or ls in stopped_out_today:
                        continue
                    l_detail = context.live_quote_details.get(ls) if context else None
                    if l_detail is not None:
                        q_res = validate_live_quote(
                            l_detail,
                            now_utc=(context.fetched_at or None) if context else None,
                            max_age_seconds=max_quote_age,
                            max_spread_bps=max_spread_bps,
                            require_timestamp=req_ts,
                        )
                        if not q_res.valid:
                            continue
                    l_metrics = compute_intraday_metrics(
                        ls,
                        as_of,
                        market_data,
                        context,
                        strict_live_quotes=effective_strict_live,
                        max_quote_age_seconds=max_quote_age,
                    )
                    l_px = l_metrics["price"]
                    l_chg = l_metrics["change_pct"]
                    l_from_open = l_metrics["from_open_pct"]
                    if l_px is None or l_px <= 0 or l_chg is None:
                        continue
                    if l_chg < 0.80 or l_chg > 12.0:
                        continue
                    if require_above_open and l_from_open is not None and (l_from_open < 0.0 or l_from_open > 6.5):
                        continue
                    if l_detail is not None and l_detail.vwap is not None and l_detail.vwap > 0:
                        if l_px < l_detail.vwap * 0.9985:
                            continue
                    # Require underlying sector/sub-industry ETF (e.g., SMH/XLK) to be green
                    underlying = LEVERAGED_INTRADAY_ETFS.get(ls, "XLK")
                    u_chg = regime.sector_changes.get(underlying)
                    if is_live_or_paper and u_chg is None:
                        continue
                    if u_chg is not None and u_chg < 0.30:
                        continue
                    lev_candidates.append(
                        {
                            "symbol": ls,
                            "price": l_px,
                            "day_chg": l_chg,
                            "from_open": l_from_open,
                            "underlying": underlying,
                            "underlying_chg": u_chg,
                        }
                    )

                lev_candidates.sort(key=lambda c: (-c["day_chg"], c["symbol"]))
                if lev_candidates:
                    top_lev = lev_candidates[0]
                    l_sym = top_lev["symbol"]
                    l_sec = get_ticker_gics_sector(l_sym)
                    sec_headroom_usd = total_equity * max_sec_pct
                    if l_sec is not None:
                        cur_l_sec = sum(
                            max(0.0, float(p.market_value_usd))
                            for p_s, p in portfolio.positions.items()
                            if get_ticker_gics_sector(p_s) == l_sec
                        ) + float(pending_sector_usd.get(l_sec, 0.0))
                        sec_headroom_usd = max(0.0, sec_headroom_usd - cur_l_sec)
                    eff_lev_budget = min(lev_budget_usd, sec_headroom_usd)
                    l_px = float(top_lev["price"])
                    l_sl_pct = float(params.get("leveraged_hard_stop_pct", 2.5))
                    l_tp_pct = float(params.get("leveraged_take_profit_pct", 6.0))
                    l_sl = round_us_tick(l_px * (1.0 - l_sl_pct / 100.0))
                    l_tp = round_us_tick(l_px * (1.0 + l_tp_pct / 100.0))
                    l_qty = float(math.floor(eff_lev_budget / (l_px * (1.0 + buffer_rate))))
                    if l_qty >= 1.0 and (l_qty * l_px) >= min_order_usd:
                        buy_intents.append(
                            self.build_intent(
                                symbol=top_lev["symbol"],
                                side="buy",
                                qty=l_qty,
                                price=l_px,
                                context=context,
                                target_weight=round((l_qty * l_px) / total_equity, 4),
                                rationale_summary=(
                                    f"Leveraged intraday scalp {top_lev['symbol']} [RISK_ON_TREND, "
                                    f"cap<={max_lev_pct*100:.0f}%]: day={top_lev['day_chg']:+.2f}%, "
                                    f"sl=${l_sl:.2f}, tp=${l_tp:.2f} (intraday-only)"
                                ),
                                indicators={
                                    "regime": regime.regime,
                                    "sleeve": "leveraged_intraday",
                                    "max_leveraged_exposure_pct": max_lev_pct,
                                    "underlying": top_lev["underlying"],
                                    "underlying_change_pct": top_lev["underlying_chg"],
                                    "intraday_change_pct": top_lev["day_chg"],
                                    "from_open_pct": top_lev["from_open"],
                                    "stop_loss": l_sl,
                                    "target": l_tp,
                                    "holding_horizon": "intraday_scalp_only",
                                    "overnight_hold_policy": "flatten_eod_mandatory",
                                },
                                feeds_used=["live_quotes", "market_regime"],
                                confidence=0.80,
                            )
                        )

        return sell_intents + buy_intents


class IntradayMarketReactiveV2Baseline(IntradayMarketReactiveStrategy):
    """Frozen v2 baseline configuration preserved strictly for A/B benchmarking against v3."""

    strategy_id = "intraday_market_reactive_v2_baseline"
    display_name = "Intraday Market Reactive (v2 Baseline)"
    default_params: dict[str, Any] = {
        **IntradayMarketReactiveStrategy.default_params,
        "use_dynamic_universe": False,
        "strict_live_quotes": False,
        "use_unsettled_sell_proceeds": True,
        "enforce_position_ownership": False,
        "enforce_feed_freshness": False,
        "use_risk_based_sizing": False,
        "require_above_vwap": False,
        "max_from_open_pct": 25.0,
        "max_intraday_extension_pct": 12.0,
        "min_rvol": 0.0,
        "max_atr_extension": 99.0,
        "min_risk_reward": 0.0,
        "upgrade_persistence": 1,
        "laggard_min_sector_underperf_pct": -99.0,
        "laggard_atr_mult": 0.0,
        "max_positions_per_sub_industry": 0,
        "enable_leveraged_intraday_sleeve": False,
    }
