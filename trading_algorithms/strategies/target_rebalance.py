"""Target Rebalance strategy with drift threshold and optional VIX defensive tilt."""

from __future__ import annotations

import math
from typing import Any

from trading_algorithms.models import MarketContext, OHLCVBar, OrderIntent, PortfolioState
from trading_algorithms.strategies.base import BaseStrategy, bars_up_to


class TargetRebalanceStrategy(BaseStrategy):
    """Portfolio target-weight rebalancing triggered only when drift exceeds threshold."""

    strategy_id = "target_rebalance"
    display_name = "Target Rebalance"
    description = (
        "Portfolio target-weight rebalancing triggered only when position drift "
        "exceeds the configured threshold."
    )
    default_params: dict[str, Any] = {
        "targets": {"SPY": 0.40, "QQQ": 0.25, "SCHD": 0.20, "TLT": 0.15},
        "drift_threshold_pct": 5.0,
        "min_order_usd": 25.0,
        "use_vix_defensive_tilt": False,
        "vix_tilt_threshold": 28.0,
        "defensive_symbol": "TLT",
        "defensive_shift_pct": 0.15,
    }

    def generate_signals(
        self,
        as_of: str,
        market_data: dict[str, list[OHLCVBar]],
        portfolio: PortfolioState,
        context: MarketContext | None = None,
    ) -> list[OrderIntent]:
        params = self.params
        raw_targets = params.get("targets") or {}
        if not isinstance(raw_targets, dict) or not raw_targets:
            return []

        eff_targets: dict[str, float] = {
            str(sym).strip().upper(): float(wt)
            for sym, wt in raw_targets.items()
            if str(sym).strip() and float(wt) >= 0.0
        }
        if not eff_targets:
            return []

        drift_threshold_pct = float(params.get("drift_threshold_pct", 5.0))
        min_order_usd = float(params.get("min_order_usd", 25.0))
        use_vix_tilt = bool(params.get("use_vix_defensive_tilt", False))
        vix_tilt_threshold = float(params.get("vix_tilt_threshold", 28.0))
        defensive_symbol = str(params.get("defensive_symbol") or "TLT").strip().upper()
        defensive_shift_pct = max(0.0, float(params.get("defensive_shift_pct", 0.15)))

        total_equity = float(portfolio.total_equity_usd)
        if total_equity <= 0:
            return []

        feeds_used = ["market_data"]
        vix_val = context.vix if context else None
        tilt_applied = False
        if use_vix_tilt and vix_val is not None:
            feeds_used.append("indices_summary")
            if float(vix_val) >= vix_tilt_threshold and defensive_shift_pct > 0:
                non_def_sum = sum(w for s, w in eff_targets.items() if s != defensive_symbol and w > 0)
                if non_def_sum > 0:
                    actual_shift = min(defensive_shift_pct, non_def_sum)
                    scale = (non_def_sum - actual_shift) / non_def_sum
                    for s in list(eff_targets.keys()):
                        if s != defensive_symbol:
                            eff_targets[s] = eff_targets[s] * scale
                    eff_targets[defensive_symbol] = eff_targets.get(defensive_symbol, 0.0) + actual_shift
                    tilt_applied = True

        all_symbols = sorted(
            set(eff_targets.keys())
            | {
                sym.strip().upper()
                for sym, pos in portfolio.positions.items()
                if float(pos.qty) > 0
            }
        )

        buffer_rate = 0.0020
        sell_candidates: list[dict[str, Any]] = []
        buy_candidates: list[dict[str, Any]] = []

        for sym in all_symbols:
            bars = bars_up_to(market_data.get(sym), as_of)
            pos = portfolio.positions.get(sym)
            price = 0.0
            if bars:
                price = float(bars[-1].close)
            elif pos is not None and float(pos.current_price) > 0:
                price = float(pos.current_price)

            if price <= 0:
                continue

            cur_qty = float(pos.qty) if pos else 0.0
            cur_val = cur_qty * price
            cur_weight = cur_val / total_equity
            target_weight = float(eff_targets.get(sym, 0.0))
            drift_pct = (cur_weight - target_weight) * 100.0

            if abs(drift_pct) < drift_threshold_pct:
                continue

            entry = {
                "symbol": sym,
                "price": price,
                "pos": pos,
                "cur_qty": cur_qty,
                "cur_val": cur_val,
                "cur_weight": cur_weight,
                "target_weight": target_weight,
                "drift_pct": drift_pct,
            }
            if drift_pct > 0:
                sell_candidates.append(entry)
            else:
                buy_candidates.append(entry)

        sell_intents: list[OrderIntent] = []
        buy_intents: list[OrderIntent] = []
        projected_bp = float(portfolio.buying_power_usd)

        # 1) Sells first
        for item in sorted(sell_candidates, key=lambda x: x["drift_pct"], reverse=True):
            pos = item["pos"]
            if pos is None or float(pos.sellable_qty) < 1.0:
                continue
            price = item["price"]
            target_val = item["target_weight"] * total_equity
            excess_usd = item["cur_val"] - target_val
            if item["target_weight"] == 0.0:
                qty = math.floor(float(pos.sellable_qty))
            else:
                qty = min(math.floor(float(pos.sellable_qty)), math.floor(excess_usd / price))
            if qty < 1:
                continue
            notional = qty * price
            if notional < min_order_usd:
                continue

            projected_bp += notional * (1.0 - buffer_rate)
            indicators = {
                "current_weight": round(item["cur_weight"], 4),
                "target_weight": round(item["target_weight"], 4),
                "drift_pct": round(item["drift_pct"], 2),
                "drift_threshold_pct": drift_threshold_pct,
                "vix": vix_val,
                "vix_defensive_tilt": tilt_applied,
            }
            intent = self.build_intent(
                symbol=item["symbol"],
                side="sell",
                qty=qty,
                price=price,
                context=context,
                target_weight=item["target_weight"],
                drift_pct=item["drift_pct"],
                rationale_summary=(
                    f"Rebalance sell {item['symbol']}: weight {item['cur_weight']:.1%} -> "
                    f"{item['target_weight']:.1%} (drift {item['drift_pct']:+.2f}%p)"
                ),
                indicators=indicators,
                feeds_used=feeds_used,
                confidence=min(0.95, 0.65 + abs(item["drift_pct"]) / 50.0),
            )
            sell_intents.append(intent)

        # 2) Buys second (largest underweight first)
        for item in sorted(buy_candidates, key=lambda x: x["drift_pct"]):
            price = item["price"]
            target_val = item["target_weight"] * total_equity
            deficit_usd = target_val - item["cur_val"]
            if deficit_usd < min_order_usd:
                continue
            alloc_usd = min(deficit_usd, projected_bp)
            qty = math.floor(alloc_usd / (price * (1.0 + buffer_rate)))
            if qty < 1:
                continue
            notional = qty * price
            if notional < min_order_usd:
                continue

            projected_bp = max(0.0, projected_bp - notional * (1.0 + buffer_rate))
            indicators = {
                "current_weight": round(item["cur_weight"], 4),
                "target_weight": round(item["target_weight"], 4),
                "drift_pct": round(item["drift_pct"], 2),
                "drift_threshold_pct": drift_threshold_pct,
                "vix": vix_val,
                "vix_defensive_tilt": tilt_applied,
            }
            rationale = (
                f"Rebalance buy {item['symbol']}: weight {item['cur_weight']:.1%} -> "
                f"{item['target_weight']:.1%} (drift {item['drift_pct']:+.2f}%p)"
            )
            if tilt_applied and item["symbol"] == defensive_symbol:
                rationale += f" | VIX={float(vix_val):.1f} defensive tilt"

            intent = self.build_intent(
                symbol=item["symbol"],
                side="buy",
                qty=qty,
                price=price,
                context=context,
                target_weight=item["target_weight"],
                drift_pct=item["drift_pct"],
                rationale_summary=rationale,
                indicators=indicators,
                feeds_used=feeds_used,
                confidence=min(0.95, 0.65 + abs(item["drift_pct"]) / 50.0),
            )
            buy_intents.append(intent)

        return sell_intents + buy_intents
