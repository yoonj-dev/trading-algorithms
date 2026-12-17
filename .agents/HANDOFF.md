# Handoff: Trading Algorithms v3.1 (Multi-Strategy)

## Completed (2026-12-17)
- **Common Multi-Strategy**: Unified `BaseStrategy` guards (`is_owned_by_strategy`, `strategy_allocated_equity`, `effective_buying_power`, `account_risk_allows_entry`, `session_allows_entry`, `has_pending_order_for`); upgraded `PortfolioCoordinator` with per-strategy capital allocation & risk budget, same-symbol BUY/SELL conflict resolution, cross-strategy duplicate-buy & foreign-ownership guards, pairwise correlation concentration cap (`compute_return_correlation`), and `coordinate_with_report()`. Expanded `config_schema.py` (`STRATEGY_FIELD_SPECS` for all 5 strategies + `validate_multi_strategy_config`).
- **Intraday Market Reactive**: Retained v3.1 P0/P1 safety + leveraged ETF 12.5% target / 15% cap, added allocated-equity scaling & session entry gate.
- **On Tap Quant Picks**: Strict ownership in live/paper, non-widening stop-loss anchored to `initial_stop_loss`/`fallback_sl`, net cost-adjusted live RRR (`cost_bps`), allocated-equity sizing, no unsettled sell proceeds.
- **Swing Trend Following**: Bounded ATR stop-loss & monotonic trailing stop (never lowered by ATR spikes), volume + close-location false-breakout filter, strict ownership, allocated-equity sizing.
- **ETF Dual Momentum**: Annualized total-return momentum with `min_history_bars=63` comparability, `etf_api` freshness check, `get_underlying_group` dedup (`max_per_underlying_group=1`), separate mid-period `emergency_risk_reduction`, strict ownership, no unsettled sell proceeds.
- **Target Rebalance**: Strict ownership (never sells foreign/manual holdings), target weight sum validation, allocated-capital basis, cost-aware drift threshold, pending-order dedup, no unsettled sell proceeds, wholesale `targets` override in `merge_params`.
- **Verification**: Added `run_multi_strategy_evaluation()` (all 5 strategies individually + combined coordinated portfolio, inter-strategy correlation matrix, portfolio attribution, Alpha on Tap bonus ablation, synthetic vs historical labeling). `pytest -v` -> **40 passed (0.75s)**.

## Next
- Run real historical 1m/5m OOS backtest via `event_backtest.py` and `run_multi_strategy_evaluation(dataset=...)` before claiming live performance gains.
