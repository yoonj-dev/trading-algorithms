# Handoff: Trading Algorithms v3.1

## Completed (2026-12-17)
- **P0 Safety**: Removed `effective_strict_live` bypass in `live`/`paper` (`execution_mode` explicit); enforced strict position ownership in `live`/`paper`; removed `raw_pool` liquidity fallback; prevented partial-exchange vs consolidated ADV mixing (`LiveQuote.volume_scope`); added `PendingOrder` partial/open buy accounting; added cash-flow-adjusted `AccountRiskState.compute_daily_pnl_pct()`.
- **P1 Portfolio Risk & Leveraged ETF**: Added `portfolio_risk.py` (`PortfolioRiskSnapshot`, `PortfolioCoordinator` with shared open stop-loss risk cap, sub-industry & leverage-adjusted exposure caps, and `enabled=False` exits-only preservation); extended `sizing.py`; added `LEVERAGED_ETF_META` (2x/3x), pending leveraged buy inclusion, `exit_stage: "signal_emitted"`, and `QUOTE_FAILURE_HOLDING_EXPOSED` risk alert; upgraded `apply_regime_hysteresis` with distinct timestamps + elapsed time; added net cost-adjusted RRR while preserving `40/20/25/15` weights.
- **P1 Config Schema**: Added `config_schema.py` (`SCHEMA_VERSION="3.1.0"`, 11 policy categories + immutable safety guards + SHA-256 `config_hash` + `export_config_schema()`).
- **P2 Verification**: Labeled `evaluation.py` as `synthetic_stress_test` with `cash_baseline` & `v3_1_full`; added `event_backtest.py` (1m/5m intraday bar next-bar execution, bidirectional spread/slippage/fees, partial fills, exit-failure retries).
- **Tests**: `pytest -v` -> **32 passed (0.63s)**.

## Executor Integration Notes (Next)
- Wire broker executor to populate `MarketContext.execution_mode="live"`, `PortfolioState.pending_orders`, `AccountRiskState.prev_day_equity_usd`/`net_cash_flow_usd`, and handle `context.risk_alerts` (`QUOTE_FAILURE_HOLDING_EXPOSED`).
- Run real 1m/5m historical OOS evaluation via `event_backtest.py` before claiming live performance improvement.
