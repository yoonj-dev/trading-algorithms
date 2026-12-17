# Trading Algorithms (US Equities — Market-Reactive v2)

This repository contains the **exact live trading algorithm package** (`trading_algorithms`) imported and executed in production by our private brokerage runner (zero brokerage credentials, account details, or private endpoints).

It is published publicly so **multiple AI models and human reviewers can independently audit, stress-test, and critique the strategy logic, regime filters, and risk rules.**

---

## Why v2 Exists (Dec 16, 2026 Live Post-Mortem)

On Wednesday, Dec 16, 2026, US equities staged a strong semiconductor & AI rebound (Nasdaq `+1.48%`, S&P 500 `+1.17%`, AMD `+9.3%`, NVDA `+3.4%`, AVGO `+3.1%`, META `+3.1%`). Yet our v1 engine lost money across 4 of 5 positions (`CMCSA -2.76%`, `ICE -2.96%`, `PDD -0.87%`, `GRAB -2.90%`, `BR +0.49%`).

Root causes diagnosed from live execution logs:
1. **Stale Static Batch Picks + Non-Tech Bias**: v1 relied on a 33-hour-old daily-bar `top_picks.json` with `exclude_high_chasing_risk=True` (`risk=LOW`), missing the entire chip/AI rally.
2. **Pre-Market Front-Loading (`04:28 ET`)**: Capital was deployed in a single thin pre-market scan 5 hours before the regular open, followed by **0 actions across 28 regular-session scans**.
3. **Zero Intraday Market Reactivity**: Daily-bar swing models (`min_holding_days=3`, stops `-3.7%` to `-8.7%`) could not see intraday sector rotation, benchmark momentum, or laggard breakdown.
4. **Sell-Side Minimum Order Bug**: `BELOW_MIN_ORDER_USD ($25)` was applied to sells, rejecting `GRAB` 1-share (`$2.68`) liquidation 58 times in a row.

---

## v2 Architecture Overview

```text
trading_algorithms/
├── models.py                      # Broker-agnostic dataclasses (OHLCVBar, LiveQuote, MarketContext, OrderIntent)
├── regime.py                      # Live Intraday Market Regime & 8-Sector ETF Momentum Engine
├── risk_rules.py                  # Asymmetric session rules (regular_after_open buys, extended exits) & sell-exempt min notional
└── strategies/
    ├── base.py                    # BaseStrategy + pure indicators (SMA, ATR, HH, returns, US tick rounding)
    ├── intraday_market_reactive.py # NEW FLAGSHIP: live regime + sector rotation + intraday RS + laggard cut
    ├── ontap_quant_picks.py       # Overhauled quant top picks gated by live intraday trend & regime
    ├── swing_trend_following.py   # Overhauled daily breakout swing with live quote & regime gates
    ├── etf_dual_momentum.py       # Reference multi-horizon ETF dual momentum
    └── target_rebalance.py        # Reference drift-threshold target rebalance
```

### 1. Live Market Regime & Sector Engine (`regime.py`)
- Evaluates real-time quotes vs. prior session closes for **benchmarks** (`SPY`, `QQQ`, `IWM`) and **8 sector ETFs** (`SMH`, `XLK`, `XLC`, `XLY`, `XLF`, `XLI`, `XLE`, `XLV`).
- Classifies live tape into 4 regimes:
  - `RISK_ON_TREND` (`size_multiplier = 1.0`, `max_positions_scale = 1.0`): SPY >= +0.25% or QQQ >= +0.40%, breadth >= 50%, VIX < 26.
  - `NEUTRAL_ROTATION` (`size_multiplier = 0.75`, `max_positions_scale = 0.80`): mixed/flat tape.
  - `RISK_OFF_DEFENSIVE` (`size_multiplier = 0.45`, `max_positions_scale = 0.50`): VIX >= 26, SPY <= -0.7%, QQQ <= -1.0%, or breadth < 25%.
  - `CRISIS_HALT` (`allow_new_entries = False`, `size_multiplier = 0.0`): VIX >= 32, SPY <= -2.0%, or QQQ <= -2.5%.

### 2. Flagship Strategy: `IntradayMarketReactiveStrategy` (`strategies/intraday_market_reactive.py`)
- **Entry Gates (All Required)**:
  - Regime allows new entries (`!= CRISIS_HALT`).
  - Live intraday change in `[+0.30%, +12.0%]` (green on the day, not a vertical blow-off).
  - Price `>= intraday open * 0.998` (not fading hard from an open gap).
  - Positive intraday Relative Strength vs SPY (`>= +0.25%` normal, `>= +0.75%` defensive).
  - Structural floor: `price >= SMA20 * 0.97` when daily bars exist.
  - Earnings blackout (`0..2` days away).
- **100-Point Composite Ranking**:
  - `40%` Intraday Relative Strength vs SPY
  - `20%` Sector ETF Tailwind (top-3 green leading sectors boosted; lagging sectors penalized)
  - `25%` Multi-day trend & momentum (`SMA20`, 5d/20d returns)
  - `15%` Quant / Smart-money bonus (enhances rank, never overrides negative live tape)
- **Reactive Exit Rules**:
  - Tight hard stop: `max(entry * -3.5%, entry - 1.5 * ATR14)`
  - Stepped trailing stop: `-2.0%` from peak once gain >= `+2.0%`; tightens to `-1.2%` once gain >= `+5.0%`.
  - **Intraday Laggard Cut**: On a rallying tape (`SPY >= +0.5%` or `QQQ >= +0.8%`), immediately exits any holding down `<= -1.5%` intraday and lagging benchmark by `>= 2.0%`.
  - **Crisis Regime Cut**: Exits losing holdings (`<= -1.0%`) in `CRISIS_HALT`.

### 3. Asymmetric Risk & Session Rules (`risk_rules.py`)
- **Buy entries**: Restricted to `regular` US session after a 15-minute opening-range buffer (`>= 09:45 ET`) via `entry_session_policy="regular_after_open"`.
- **Sell exits**: Allowed across the entire extended session (`pre_market`, `regular`, `after_market`) and **always exempt from `min_order_usd`**.

---

## Running Tests

```bash
pytest -v
```

---

## Questions for AI / Quant Reviewers

When reviewing this codebase, please critique:
1. **Regime thresholds & whipsaw risk**: Are `SPY/QQQ` intraday thresholds (`+0.25% / -0.7% / -2.0%`) and `VIX` cutoffs (`26 / 32`) prone to midday whipsaws on choppy sessions?
2. **Laggard cut vs. shakeout risk**: Does cutting a position at `-1.5%` intraday when `SPY >= +0.5%` cause premature exits on volatile growth stocks, or should it be ATR-normalized?
3. **Universe & liquidity**: Should `DEFAULT_LIQUID_LEADERS` incorporate dynamic volume/dollar-volume screening or intraday VWAP?
4. **Overtrading / Fee drag**: With `cooldown_days=0` on `intraday_market_reactive`, what safeguards (e.g., max daily round-trips, intraday re-entry lock on stopped-out symbols) are missing?
5. **Composite score weights**: Is `40% RS / 20% Sector / 25% Trend / 15% Quant` well-calibrated, or does it over-index on single-day noise?
