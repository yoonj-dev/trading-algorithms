# Trading Algorithms (US Equities — Risk-Aware Market Reactive v3)

This repository contains the **exact live trading algorithm package** (`trading_algorithms`) imported and executed in production by our private brokerage runner (zero brokerage credentials, account details, or private endpoints).

It is published publicly so **multiple AI models and human reviewers can independently audit, stress-test, and critique the strategy logic, regime filters, sizing, and risk rules.**

## v3 Architecture Overview

```text
trading_algorithms/
├── models.py                      # Broker-agnostic dataclasses (LiveQuote, FeedStatus, AccountRiskState, Position ownership)
├── data_quality.py                # P0: LiveQuote freshness/spread/halt/anomaly validation & live coverage gates
├── universe.py                    # P1: GICS 11 sectors + sub-industries + dynamic liquidity universe + leveraged intraday ETFs
├── sizing.py                      # P1: Risk-budget sizing (risk_per_trade / stop_distance) + single/sector/gross caps
├── regime.py                      # P1: Two-layer regime (structural trend + intraday flow) with asymmetric hysteresis
├── risk_rules.py                  # P0: Real US exchange calendar (holidays + 13:00 ET early closes + DST) & account risk guard
├── evaluation.py                  # Multi-regime backtest (fees/spread/slippage/partial fills), walk-forward & ablation harness
└── strategies/
    ├── base.py                    # BaseStrategy + pure indicators (SMA, ATR, HH, returns, US tick rounding)
    ├── intraday_market_reactive.py # Flagship v3 + 10-15% leveraged intraday sleeve + frozen IntradayMarketReactiveV2Baseline
    ├── ontap_quant_picks.py       # P2: Aligned defaults (exclude_high_chasing_risk=True), feed freshness & live-price RRR
    ├── swing_trend_following.py   # P2: Regime-scaled max_positions & strict completed daily bar filtering
    ├── etf_dual_momentum.py       # Reference multi-horizon ETF dual momentum
    └── target_rebalance.py        # Reference drift-threshold target rebalance
```

## What Changed in v3

### P0 — Live-Trading Safety
- **Strict Live Quote Validation (`data_quality.py`)**: Enforces `LiveQuote.as_of` freshness, future-timestamp rejection, bid-ask spread cap (`<= 35 bps`), halt checks, and benchmark live coverage (`>= 50%`). When `strict_live_quotes=True`, daily bar closes are never substituted for missing live quotes.
- **No Optimistic Cash/Slot Recycling**: Unexecuted sell orders no longer inflate buying power or free position slots before fill confirmation (`use_unsettled_sell_proceeds=False`). Pending buy/sell deduplication prevents duplicate orders.
- **Strategy Ownership Isolation (`Position.owner_strategy_id`)**: Each strategy only manages its own positions and never liquidates manual holdings or positions owned by another strategy.
- **Account Risk Guard (`risk_rules.py`)**: Daily loss limit, consecutive order failure breaker, kill switch, same-day stop-out re-entry lock (`stopped_out_today`), and daily trade cap — blocking new entries while always permitting risk-reducing exits.
- **Exchange Calendar & Sessions**: Full NYSE/NASDAQ holiday and 13:00 ET early-close calendar (with DST via `America/New_York`), regular-after-open buy window (`09:45 ET` to 15 min before close), and sell-exempt minimum notional rules.

### P1 — Strategy & Risk Craft
- **Two-Layer Regime + Asymmetric Hysteresis (`regime.py`)**: Combines long-term structural trend (`SPY`/`QQQ` vs `SMA50`/`SMA200`) with intraday flow (`SPY`/`QQQ`/`IWM`, GICS 11 sector breadth, `VIX`). Downgrades to `RISK_OFF_DEFENSIVE` / `CRISIS_HALT` fire immediately; upgrades require `upgrade_persistence=2` consecutive readings.
- **Dynamic Cross-Sector Universe (`universe.py`)**: Expands beyond static tech leaders to a cross-sector liquid seed screened by 20-day average dollar volume (`>= $20M`), bid-ask spread, and `RVOL`. Separates GICS 11 sectors (`XLK..XLU`) from sub-industries (`SMH`, `IGV`, `XBI`, `KRE`) and corrects misclassifications (`COST -> XLP`, `CEG/VST -> XLU`, `BR -> XLI`).
- **Anti-Chasing Entry Gates**: Filters candidates by post-open gain (`max_from_open_pct=6.0%`), VWAP alignment (`>= VWAP - 0.15%`, `<= VWAP + 3.5%`), `RVOL >= 0.70`, ATR overextension (`<= 2.5 * ATR14`), and live-price Risk/Reward ratio (`>= 1.5`).
- **Risk-Budget Sizing (`sizing.py`)**: Calculates quantity from `risk_per_trade / stop_distance` subject to single-name (`18%`), GICS sector (`35%`), and gross exposure (`95%`) caps.
- **Non-Widening Stops & Adjusted Laggard Cut**: Preserves `initial_stop_loss` as a floor so stops never widen after entry; normalizes intraday laggard cuts by stock ATR and relative weakness vs. its own GICS sector.
- **Dedicated Leveraged Intraday Sleeve (10–15% Equity Cap)**: Allows intraday scalping of `SOXL`, `TQQQ`, `TECL`, or `QLD` strictly during `RISK_ON_TREND` regimes, hard-capped at `<= 15%` of total equity (`leveraged_sleeve_target_pct=12.5%`), with tighter stops (`-2.5%` hard stop, `-1.2%` trailing stop, `+6.0%` target) and mandatory same-day close (`overnight_hold_policy="flatten_eod_mandatory"`).

### P2 — Existing Strategy Alignment
- **`ontap_quant_picks.py`**: Aligned `exclude_high_chasing_risk=True` default with documentation, added `FeedStatus` freshness gating, and recomputed Risk/Reward ratio against live market price.
- **`swing_trend_following.py`**: Applies regime `max_positions_scale` and excludes incomplete today daily bars during intraday sessions.
- **Baseline Score Preservation**: Retains v2's `40/20/25/15` (RS / Sector / Trend / Quant) scoring weights as the auditable baseline (`scoring_profile="v2_40_20_25_15"`) alongside frozen `IntradayMarketReactiveV2Baseline`.

## Multi-Regime Evaluation & Ablation (v2 vs v3)

Evaluated with `trading_algorithms/evaluation.py` (`80` trading days after `60`-day warmup, `10 bps` commission, `6 bps` spread, `5 bps` slippage, `95%` partial fill rate, strict zero-look-ahead, including distressed/fade survivorship traps):

| Regime | Strategy | Return | MDD | Sharpe | Payoff | Turnover | Avg Exposure | Costs (USD) | Trades |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Uptrend** | v2 Baseline | -0.79% | -6.11% | -0.10 | 1.29 | 1381.8% | 59.5% | $252.30 | 107 |
| **Uptrend** | **v3 Full** | **+2.64%** | **-3.55%** | **1.18** | **1.68** | **719.3%** | 44.7% | **$131.58** | **67** |
| **Uptrend** | Simple Momentum | +1.20% | -7.10% | 0.31 | 1.73 | 1715.6% | 71.1% | $321.13 | 81 |
| **Uptrend** | SPY / QQQ B&H | +7.67% / +15.04% | -3.48% / -4.66% | 1.69 / 2.47 | — | — | 100% | — | — |
| **Downtrend** | v2 Baseline | -5.87% | -6.59% | -2.53 | 2.65 | 596.3% | 9.2% | $103.70 | 89 |
| **Downtrend** | **v3 Full** | **-3.11%** | **-3.20%** | -5.71 | 1.96 | **155.0%** | **2.0%** | **$27.43** | **32** |
| **Downtrend** | Simple Momentum | -41.55% | -42.46% | -8.25 | 0.44 | 2505.8% | 71.0% | $350.98 | 109 |
| **Downtrend** | SPY / QQQ B&H | -29.54% / -32.65% | -31.80% / -35.68% | -3.99 / -3.69 | — | — | 100% | — | — |
| **Sideways Chop** | v2 Baseline | -40.69% | -40.91% | -7.64 | 0.37 | 1830.9% | 20.3% | $275.99 | 177 |
| **Sideways Chop** | **v3 Full** | **-8.74%** | **-9.15%** | **-3.76** | **0.40** | **506.9%** | **7.2%** | **$89.16** | **52** |
| **Sharp Reversal** | v2 Baseline | -21.45% | -22.37% | -4.71 | 0.85 | 1333.7% | 19.5% | $213.19 | 108 |
| **Sharp Reversal** | **v3 Full** | **-4.37%** | **-4.85%** | **-2.68** | 0.82 | **325.8%** | **4.2%** | **$57.30** | **36** |

### Walk-Forward Stability (v3, 60% IS / 40% OOS)
- **Uptrend**: IS `+2.67%` (Sharpe `1.77`) / OOS `+0.84%` (Sharpe `0.67`)
- **Downtrend**: IS `-1.61%` / OOS `-1.51%`
- **Sharp Reversal**: IS `-2.54%` / OOS `-1.84%`

### Ablation Study (Sharp Reversal Stress Regime)

| Variant | Return | MDD | Sharpe | Turnover | Costs (USD) | Trades |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_baseline` | -21.45% | -22.37% | -4.71 | 1333.7% | $213.19 | 108 |
| `v2 + risk_budget_sizing` | -21.83% | -22.75% | -5.01 | 1209.9% | $192.29 | 102 |
| `v2 + anti_chasing_vwap_atr` | -21.65% | -22.57% | -4.85 | 1321.2% | $210.58 | 106 |
| `v2 + hysteresis_and_no_unsettled_bp` | -13.15% | -13.67% | -3.44 | 723.6% | $121.25 | 69 |
| **`v3_full`** | **-4.37%** | **-4.85%** | **-2.68** | **325.8%** | **$57.30** | **36** |

## Running Tests & Evaluation

```bash
pytest -v
python3 -c "import json; from trading_algorithms.evaluation import run_full_v2_vs_v3_evaluation; print(json.dumps(run_full_v2_vs_v3_evaluation(), indent=2))"
```
