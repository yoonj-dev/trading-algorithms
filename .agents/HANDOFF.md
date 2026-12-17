# Handoff: Trading Algorithms v3.1 (12-Strategy Aggressive Expansion)

## Completed (2026-12-17)
- **7 New Aggressive Strategies (Total 12, default `enabled=False` until user activates)**:
  - Phase 1: `earnings_surprise_momentum` (PEAD, point-in-time earnings), `opening_range_breakout` (ORB 5/15/30m, EOD flatten), `short_term_mean_reversion` (RSI2/5+BB+ATR, bounce-confirmed, no martingale).
  - Phase 2: `relative_strength_rotation` (5/10/20/60d RS, rank hysteresis), `volatility_contraction_breakout` (Stage-2 VCP ATR/BB squeeze + volume pivot), `bear_market_tactical` (1x `SH/PSQ/RWM` & 3x `SPXS/SQQQ/SOXS/TZA`, multi-signal bear confirmation, EOD flatten on 3x).
  - Phase 3: `event_driven_momentum` (AI/structured `news_events` catalyst, rumor/duplicate/priced-in filter, price+volume confirmation, halts entries when news absent).
- **Unified Leveraged Policy & Multi-Strategy Coordination**: Combined bull (`SOXL/TQQQ/TECL/QLD`) + bear (`SPXS/SQQQ/SOXS/TZA`) under ONE shared 10-15% cap (`is_leveraged_etf`), added `OPPOSING_BULL_BEAR_ETF_CONFLICT` guard and `REGIME_STRATEGY_SUITABILITY` (12 strategies x 4 regimes) in `portfolio_risk.py`.
- **12-Strategy Config Schema & Diagnostics**: Added Korean `label_ko`/`description_ko` to `ConfigFieldSpec`, all 12 strategies in `STRATEGY_FIELD_SPECS`, and `context.strategy_diagnostics` via `record_diagnostic()`.
- **12-Strategy Evaluation & Tests**: Added `sortino`/`calmar` and `run_twelve_strategy_evaluation()` (individual 12 + 5-vs-12 combined + 12x12 correlation matrix + synthetic vs historical labeling). `pytest -v` -> **48 passed (0.74s)**.

## Next
- Wire external data feeds (`earnings_results`, `opening_ranges`, `news_events`, `fundamentals_by_ticker`) and run real historical OOS validation before activating new strategies in live mode.
