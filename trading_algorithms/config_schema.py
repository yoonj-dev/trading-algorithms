"""v3.1 Centralized Algorithm Configuration Schema, Validation & Versioning.

Separates user-tunable investment policy parameters (for future web admin UI,
live/paper/backtest reuse) from immutable safety guardrails that cannot be
bypassed in live or paper execution modes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "3.1.0"


@dataclass(frozen=True, slots=True)
class ConfigFieldSpec:
    key: str
    default: Any
    value_type: str  # "bool" | "int" | "float" | "str" | "list" | "dict"
    unit: str
    description: str
    category: str
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: tuple[Any, ...] | None = None
    is_safety_guard: bool = False
    label_ko: str = ""
    description_ko: str = ""


# --- Immutable Safety Guards (cannot be weakened in live/paper modes) ---
SAFETY_GUARD_SPECS: tuple[ConfigFieldSpec, ...] = (
    ConfigFieldSpec(
        key="strict_live_quotes_in_live",
        default=True,
        value_type="bool",
        unit="flag",
        description="Require valid fresh live quotes in live/paper mode; block new buys on missing/stale data.",
        category="safety_guard",
        is_safety_guard=True,
    ),
    ConfigFieldSpec(
        key="strict_position_ownership_in_live",
        default=True,
        value_type="bool",
        unit="flag",
        description="Never liquidate positions with missing or different owner_strategy_id in live/paper mode.",
        category="safety_guard",
        is_safety_guard=True,
    ),
    ConfigFieldSpec(
        key="use_unsettled_sell_proceeds",
        default=False,
        value_type="bool",
        unit="flag",
        description="Never recycle unexecuted sell proceeds into buying power before fill confirmation.",
        category="safety_guard",
        is_safety_guard=True,
    ),
    ConfigFieldSpec(
        key="allow_raw_pool_liquidity_fallback",
        default=False,
        value_type="bool",
        unit="flag",
        description="Never revert to unscreened raw_pool when liquidity screening yields zero candidates.",
        category="safety_guard",
        is_safety_guard=True,
    ),
    ConfigFieldSpec(
        key="kill_switch_override",
        default=False,
        value_type="bool",
        unit="flag",
        description="Kill switch can never be bypassed by strategy config.",
        category="safety_guard",
        is_safety_guard=True,
    ),
)

# --- User-Tunable Investment Policy Schema (11 external control areas) ---
POLICY_FIELD_SPECS: tuple[ConfigFieldSpec, ...] = (
    # 1. Strategy activation
    ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for this strategy (False = risk-reducing exits only).", "activation"),
    # 2. Capital allocation & priority
    ConfigFieldSpec("capital_allocation_pct", 1.0, "float", "ratio", "Share of account equity allocated to this strategy.", "allocation", 0.05, 1.0),
    ConfigFieldSpec("priority", 10, "int", "rank", "Execution priority when sharing account risk budget (lower runs first).", "allocation", 1, 100),
    ConfigFieldSpec("risk_budget_pct", 2.0, "float", "pct", "Per-strategy open stop-loss risk budget (% of account equity).", "allocation", 0.25, 10.0),
    ConfigFieldSpec(
        "park_in_safe_asset",
        True,
        "bool",
        "flag",
        "Park idle/risk-off sleeve capital in T-bill safe asset (SGOV/BIL); False holds USD cash.",
        "allocation",
        label_ko="안전자산(단기채) 자동 파킹",
        description_ko="비활성 시 하락·비추세 구간에서 SGOV/BIL 매수 대신 현금(USD)으로 대기합니다.",
    ),
    # 3. Leveraged ETF target & max weight (10-15% user policy)
    ConfigFieldSpec("enable_leveraged_intraday_sleeve", False, "bool", "flag", "Enable dedicated intraday-only 2x/3x leveraged ETF sleeve.", "leveraged_etf"),
    ConfigFieldSpec("leveraged_sleeve_target_pct", 0.125, "float", "ratio", "Target leveraged ETF sleeve weight (10-15% of net equity; cash allowed when unfavorable).", "leveraged_etf", 0.05, 0.15),
    ConfigFieldSpec("max_leveraged_exposure_pct", 0.15, "float", "ratio", "Hard maximum leveraged ETF exposure including pending buy orders.", "leveraged_etf", 0.05, 0.20),
    # 4. Max positions
    ConfigFieldSpec("max_positions", 5, "int", "count", "Maximum concurrent open positions per strategy.", "positions", 1, 20),
    # 5. Single / sector / sub-industry / gross exposure caps
    ConfigFieldSpec("max_single_position_pct", 0.18, "float", "ratio", "Maximum single-symbol weight of account equity.", "concentration", 0.02, 0.40),
    ConfigFieldSpec("max_sector_exposure_pct", 0.35, "float", "ratio", "Maximum GICS sector exposure (leverage-adjusted).", "concentration", 0.10, 0.60),
    ConfigFieldSpec("max_sub_industry_exposure_pct", 0.25, "float", "ratio", "Maximum sub-industry exposure (e.g., SMH, IGV; leverage-adjusted).", "concentration", 0.05, 0.50),
    ConfigFieldSpec("max_gross_exposure_pct", 0.95, "float", "ratio", "Maximum account gross exposure.", "concentration", 0.10, 1.0),
    # 6. ATR & portfolio open risk budget
    ConfigFieldSpec("risk_per_trade_pct", 0.75, "float", "pct", "Per-trade stop-loss risk budget (% of account equity).", "risk_budget", 0.10, 2.50),
    ConfigFieldSpec("max_portfolio_open_risk_pct", 4.0, "float", "pct", "Total open stop-loss risk cap across all holdings + pending buys (% of equity).", "risk_budget", 0.50, 10.0),
    # 7. Stop-loss, take-profit, trailing stop
    ConfigFieldSpec("hard_stop_pct", 3.5, "float", "pct", "Maximum initial hard stop-loss distance (%).", "exits", 0.5, 15.0),
    ConfigFieldSpec("atr_stop_mult", 1.5, "float", "multiple", "ATR(14) multiplier for structural stop-loss.", "exits", 0.5, 4.0),
    ConfigFieldSpec("take_profit_pct", 9.0, "float", "pct", "Target take-profit distance (%).", "exits", 1.5, 40.0),
    ConfigFieldSpec("trailing_activate_pct", 2.0, "float", "pct", "Unrealized gain threshold to activate trailing stop (%).", "exits", 0.5, 15.0),
    ConfigFieldSpec("trailing_stop_pct", 2.0, "float", "pct", "Trailing stop distance from peak (%).", "exits", 0.5, 10.0),
    # 8. Re-entry restrictions
    ConfigFieldSpec("cooldown_days", 1, "int", "days", "Minimum trading days before re-entering same symbol.", "reentry", 0, 10),
    ConfigFieldSpec("reentry_lock_after_stop_out", True, "bool", "flag", "Block same-day re-entry after a stop-loss exit.", "reentry"),
    # 9. Regime sizing multipliers
    ConfigFieldSpec("vix_defensive_threshold", 26.0, "float", "index", "VIX threshold for RISK_OFF_DEFENSIVE regime.", "regime", 18.0, 40.0),
    ConfigFieldSpec("vix_crisis_threshold", 32.0, "float", "index", "VIX threshold for CRISIS_HALT regime.", "regime", 24.0, 60.0),
    ConfigFieldSpec("min_upgrade_elapsed_seconds", 300.0, "float", "seconds", "Minimum elapsed time between distinct confirming quotes for regime upgrade.", "regime", 0.0, 3600.0),
    # 10. Daily loss & trade count limits
    ConfigFieldSpec("max_daily_loss_pct", 2.5, "float", "pct", "Account daily loss circuit breaker (% of prev-day equity).", "daily_limits", 0.5, 10.0),
    ConfigFieldSpec("max_daily_trades", 12, "int", "count", "Maximum daily trades per account.", "daily_limits", 1, 50),
    # 11. Stock selection indicators & preserved 40/20/25/15 weights
    ConfigFieldSpec("scoring_profile", "v2_40_20_25_15", "str", "profile", "Scoring weight profile (40/20/25/15 preserved as baseline).", "selection", allowed_values=("v2_40_20_25_15",)),
    ConfigFieldSpec("min_rvol", 0.70, "float", "multiple", "Minimum relative volume (consolidated volume only).", "selection", 0.2, 5.0),
    ConfigFieldSpec("max_atr_extension", 2.5, "float", "multiple", "Maximum intraday move in ATR units (anti-chasing).", "selection", 0.5, 5.0),
    ConfigFieldSpec("min_risk_reward", 1.5, "float", "ratio", "Minimum net cost-adjusted Risk/Reward ratio.", "selection", 0.8, 5.0),
    ConfigFieldSpec("min_data_quality_score", 65.0, "float", "score", "Minimum stock-api data integrity score (0..100).", "selection", 0.0, 100.0, label_ko="최소 데이터 품질 점수", description_ko="stock-api 데이터 무결성 점수가 기준 미만인 종목을 제외합니다."),
    ConfigFieldSpec("require_rrr_gate", True, "bool", "flag", "Require stock-api reference_levels.rrr_meets_minimum gate.", "selection", label_ko="최소 손익비(R:R) 게이트", description_ko="stock-api 손익비 게이트 미달 종목의 신규 진입을 차단합니다."),
    ConfigFieldSpec("use_challenger_confirmation", True, "bool", "flag", "Apply bonus when Challenger v2 shadow engine confirms ACCUMULATE.", "selection", label_ko="Challenger v2 교차검증", description_ko="Challenger v2 섀도우 엔진의 ACCUMULATE 교차 확인 시 가점을 부여합니다."),
    ConfigFieldSpec("use_why_catalyst_bonus", True, "bool", "flag", "Apply catalyst confirmation bonus from why.on-tap.xyz (why-stock).", "selection", label_ko="why-stock 촉매 가점", description_ko="why-stock 긍정 촉매가 확인된 종목에 가점을 부여합니다."),
    ConfigFieldSpec("avoid_why_negative_catalyst", True, "bool", "flag", "Block new entries when why-stock reports fresh negative structural catalyst.", "selection", label_ko="why-stock 악재 회피", description_ko="why-stock 부정 촉매(실적 부진·규제·하향 등)가 감지된 종목의 신규 매수를 차단합니다."),
    ConfigFieldSpec("allow_extended_entries", True, "bool", "flag", "Allow limit-order entries during US pre-market and after-market sessions.", "execution", label_ko="정규장 외(프리·애프터) 매수 허용", description_ko="프리마켓·애프터마켓에서도 실시간 호가 스프레드 검증 후 지정가 매수를 허용합니다."),
    ConfigFieldSpec("max_extended_spread_bps", 80.0, "float", "bps", "Maximum allowed bid/ask spread (bps) for extended-hours entries.", "execution", 10.0, 300.0, label_ko="정규장 외 최대 호가 스프레드(bps)", description_ko="프리마켓·애프터마켓에서 호가 스프레드가 이 기준을 초과하면 신규 매수를 차단합니다."),
)

ALL_FIELD_SPECS: dict[str, ConfigFieldSpec] = {
    spec.key: spec for spec in (*SAFETY_GUARD_SPECS, *POLICY_FIELD_SPECS)
}


@dataclass(slots=True)
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    resolved_params: dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""


def validate_strategy_config(
    raw_params: dict[str, Any] | None,
    *,
    execution_mode: str = "live",
) -> ValidationResult:
    """Validate and normalize strategy config, rejecting any safety-guard bypass in live/paper mode."""
    params = dict(raw_params or {})
    mode = str(execution_mode or "live").strip().lower()
    errors: list[str] = []
    resolved: dict[str, Any] = {spec.key: spec.default for spec in ALL_FIELD_SPECS.values()}

    for key, val in params.items():
        spec = ALL_FIELD_SPECS.get(key)
        if spec is None:
            resolved[key] = val
            continue

        if spec.is_safety_guard and mode in ("live", "paper") and val != spec.default:
            errors.append(f"SAFETY_GUARD_IMMUTABLE:{key} must remain {spec.default!r} in {mode} mode")
            continue

        if spec.value_type == "bool":
            if not isinstance(val, bool):
                errors.append(f"INVALID_TYPE:{key} expected bool")
                continue
        elif spec.value_type == "int":
            if isinstance(val, bool) or not isinstance(val, int):
                errors.append(f"INVALID_TYPE:{key} expected int")
                continue
        elif spec.value_type == "float":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                errors.append(f"INVALID_TYPE:{key} expected float")
                continue
            val = float(val)
        elif spec.value_type == "str":
            if not isinstance(val, str):
                errors.append(f"INVALID_TYPE:{key} expected str")
                continue

        if spec.min_value is not None and isinstance(val, (int, float)) and val < spec.min_value:
            errors.append(f"OUT_OF_RANGE:{key}={val} < min {spec.min_value}")
            continue
        if spec.max_value is not None and isinstance(val, (int, float)) and val > spec.max_value:
            errors.append(f"OUT_OF_RANGE:{key}={val} > max {spec.max_value}")
            continue
        if spec.allowed_values is not None and val not in spec.allowed_values:
            errors.append(f"INVALID_VALUE:{key}={val!r} not in {spec.allowed_values!r}")
            continue

        resolved[key] = val

    # Cross-field consistency checks
    if resolved["leveraged_sleeve_target_pct"] > resolved["max_leveraged_exposure_pct"]:
        errors.append("CROSS_FIELD:leveraged_sleeve_target_pct cannot exceed max_leveraged_exposure_pct")
    if resolved["vix_defensive_threshold"] >= resolved["vix_crisis_threshold"]:
        errors.append("CROSS_FIELD:vix_defensive_threshold must be < vix_crisis_threshold")

    canonical = json.dumps(resolved, sort_keys=True, default=str).encode("utf-8")
    cfg_hash = hashlib.sha256(canonical).hexdigest()[:16]
    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        resolved_params=resolved,
        config_hash=cfg_hash,
    )


STRATEGY_FIELD_SPECS: dict[str, tuple[ConfigFieldSpec, ...]] = {
    "intraday_market_reactive": (
        ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for Intraday Market Reactive.", "activation"),
        ConfigFieldSpec("priority", 10, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100),
        ConfigFieldSpec("capital_allocation_pct", 0.35, "float", "ratio", "Share of account equity allocated to Intraday Market Reactive.", "allocation", 0.05, 1.0),
        ConfigFieldSpec("risk_budget_pct", 1.5, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0),
        ConfigFieldSpec("enable_leveraged_intraday_sleeve", True, "bool", "flag", "Enable 2x/3x leveraged ETF intraday sleeve.", "leveraged_etf"),
        ConfigFieldSpec("leveraged_sleeve_target_pct", 0.125, "float", "ratio", "Leveraged ETF target weight (10-15% policy).", "leveraged_etf", 0.05, 0.15),
        ConfigFieldSpec("max_leveraged_exposure_pct", 0.15, "float", "ratio", "Hard maximum leveraged ETF exposure including pending buys.", "leveraged_etf", 0.05, 0.20),
    ),
    "ontap_quant_picks": (
        ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for On Tap Quant Picks.", "activation"),
        ConfigFieldSpec("priority", 20, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100),
        ConfigFieldSpec("capital_allocation_pct", 0.25, "float", "ratio", "Share of account equity allocated to On Tap Quant Picks.", "allocation", 0.05, 1.0),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0),
        ConfigFieldSpec("min_quant_score", 85.0, "float", "score", "Minimum Stock on Tap quant score.", "selection", 50.0, 100.0),
        ConfigFieldSpec("min_risk_reward", 1.2, "float", "ratio", "Minimum net cost-adjusted Risk/Reward ratio.", "selection", 0.8, 5.0),
        ConfigFieldSpec("use_smart_money_bonus", True, "bool", "flag", "Apply capped Alpha on Tap smart-money auxiliary bonus.", "selection"),
        ConfigFieldSpec("use_challenger_confirmation", True, "bool", "flag", "Apply Challenger v2 shadow confirmation bonus.", "selection", label_ko="Challenger v2 교차검증"),
        ConfigFieldSpec("use_why_catalyst_bonus", True, "bool", "flag", "Apply why-stock positive catalyst confirmation bonus.", "selection", label_ko="why-stock 촉매 가점"),
        ConfigFieldSpec("avoid_why_negative_catalyst", True, "bool", "flag", "Avoid entries with fresh negative why-stock catalysts.", "selection", label_ko="why-stock 악재 회피"),
        ConfigFieldSpec("cost_bps", 18.0, "float", "bps", "Estimated round-trip transaction cost for net RRR check.", "costs", 0.0, 100.0),
    ),
    "swing_trend_following": (
        ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for Swing Trend Following.", "activation"),
        ConfigFieldSpec("priority", 30, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100),
        ConfigFieldSpec("capital_allocation_pct", 0.20, "float", "ratio", "Share of account equity allocated to Swing Trend Following.", "allocation", 0.05, 1.0),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0),
        ConfigFieldSpec("atr_stop_mult", 1.8, "float", "multiple", "ATR(14) multiplier for initial hard stop.", "exits", 0.5, 4.0),
        ConfigFieldSpec("atr_trail_mult", 2.0, "float", "multiple", "ATR(14) multiplier for monotonic trailing stop.", "exits", 0.5, 4.0),
        ConfigFieldSpec("min_breakout_volume_ratio", 1.15, "float", "multiple", "Minimum breakout bar volume / 20d avg volume.", "selection", 0.5, 5.0),
        ConfigFieldSpec("min_breakout_close_loc", 0.60, "float", "ratio", "Minimum close location inside bar range [0..1] for breakout persistence.", "selection", 0.0, 1.0),
    ),
    "etf_dual_momentum": (
        ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for ETF Dual Momentum.", "activation"),
        ConfigFieldSpec("priority", 40, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Share of account equity allocated to ETF Dual Momentum.", "allocation", 0.05, 1.0),
        ConfigFieldSpec("risk_budget_pct", 0.8, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0),
        ConfigFieldSpec("top_n", 3, "int", "count", "Number of top-ranked ETFs to hold.", "positions", 1, 10),
        ConfigFieldSpec("min_history_bars", 63, "int", "days", "Minimum trading bars required for ETF momentum comparability.", "selection", 20, 252),
        ConfigFieldSpec("max_per_underlying_group", 1, "int", "count", "Maximum ETFs allowed from the same underlying index group.", "concentration", 1, 3),
        ConfigFieldSpec("enable_emergency_risk_reduction", True, "bool", "flag", "Allow mid-period defensive exits during VIX/bear emergencies.", "exits"),
    ),
    "target_rebalance": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Target Rebalance.", "activation", label_ko="전략 활성화", description_ko="신규 매수 진입 허용 여부(비활성 시 보유 위험 관리만 유지)."),
        ConfigFieldSpec("priority", 50, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="계좌 위험 예산 공유 시 실행 순서(낮을수록 우선)."),
        ConfigFieldSpec("capital_allocation_pct", 0.05, "float", "ratio", "Share of account equity allocated to Target Rebalance.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 전략 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 0.5, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략별 미실현 손절 위험 상한(%)."),
        ConfigFieldSpec("drift_threshold_pct", 5.0, "float", "pct", "Minimum weight drift (%p) to trigger rebalancing.", "rebalance", 0.5, 25.0, label_ko="리밸런싱 괴리율", description_ko="목표 비중 대비 괴리율 임계치(%p)."),
        ConfigFieldSpec("round_trip_cost_bps", 18.0, "float", "bps", "Estimated round-trip transaction cost for cost-aware drift threshold.", "costs", 0.0, 100.0, label_ko="왕복 거래비용", description_ko="수수료·슬리피지 반영 임계치 산출용 비용(bps)."),
    ),
    "earnings_surprise_momentum": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for PEAD.", "activation", label_ko="전략 활성화", description_ko="실적 서프라이즈 추종(PEAD) 신규 진입 허용."),
        ConfigFieldSpec("priority", 15, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("min_eps_surprise_pct", 5.0, "float", "pct", "Minimum EPS surprise %.", "selection", 1.0, 50.0, label_ko="최소 EPS 서프라이즈", description_ko="컨센서스 대비 최소 EPS 상회율(%)."),
        ConfigFieldSpec("min_rvol", 1.3, "float", "multiple", "Minimum relative volume.", "selection", 0.5, 5.0, label_ko="최소 상대거래량", description_ko="평균 대비 최소 상대거래량 배수."),
        ConfigFieldSpec("atr_stop_mult", 1.8, "float", "multiple", "ATR stop multiplier.", "exits", 0.5, 4.0, label_ko="ATR 손절 배수", description_ko="ATR 기반 초기 손절 배수."),
        ConfigFieldSpec("max_holding_days", 20, "int", "days", "Maximum holding period (1-20d).", "exits", 1, 30, label_ko="최대 보유 기간", description_ko="실적 드리프트 최대 보유 거래일."),
    ),
    "opening_range_breakout": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for ORB.", "activation", label_ko="전략 활성화", description_ko="장 초반 돌파(ORB) 신규 진입 허용."),
        ConfigFieldSpec("priority", 12, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.12, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("orb_window_minutes", 15, "int", "minutes", "Opening range window (5/15/30m).", "selection", 5, 30, allowed_values=(5, 15, 30), label_ko="초반 범위 시간", description_ko="정규장 개장 후 가격 범위 설정 시간(분)."),
        ConfigFieldSpec("min_risk_reward", 1.5, "float", "ratio", "Minimum range-based RRR.", "selection", 1.0, 5.0, label_ko="최소 손익비", description_ko="돌파 범위 대비 최소 순손익비."),
        ConfigFieldSpec("flatten_minutes_before_close", 15, "int", "minutes", "EOD flatten cutoff.", "exits", 5, 60, label_ko="장마감 청산 시각", description_ko="정규장 종료 전 당일 청산 시작(분)."),
    ),
    "short_term_mean_reversion": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Mean Reversion.", "activation", label_ko="전략 활성화", description_ko="급락 후 반등(Mean Reversion) 신규 진입 허용."),
        ConfigFieldSpec("priority", 25, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.12, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("rsi2_max", 15.0, "float", "index", "Maximum RSI(2) for oversold.", "selection", 2.0, 35.0, label_ko="RSI(2) 상한", description_ko="단기 과매도 판단 RSI(2) 기준."),
        ConfigFieldSpec("min_atr_drop_mult", 1.8, "float", "multiple", "Minimum ATR drop multiple.", "selection", 1.0, 5.0, label_ko="ATR 하락 배수", description_ko="최근 고점 대비 최소 ATR 하락 폭."),
        ConfigFieldSpec("max_holding_days", 5, "int", "days", "Maximum holding period (1-5d).", "exits", 1, 10, label_ko="최대 보유 기간", description_ko="단기 반등 최대 보유 거래일."),
    ),
    "relative_strength_rotation": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for RS Rotation.", "activation", label_ko="전략 활성화", description_ko="주도주 집중 로테이션 신규 진입 허용."),
        ConfigFieldSpec("priority", 22, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("entry_top_n", 4, "int", "count", "Top-N entry leaders (3-5).", "positions", 2, 6, label_ko="진입 상위 종목 수", description_ko="집중 투자할 최상위 주도주 수."),
        ConfigFieldSpec("exit_rank_threshold", 8, "int", "rank", "Exit rank hysteresis threshold.", "exits", 4, 20, label_ko="퇴출 순위 임계치", description_ko="반복 매매 방지용 퇴출 순위 기준."),
        ConfigFieldSpec("max_holding_days", 20, "int", "days", "Maximum holding period.", "exits", 3, 40, label_ko="최대 보유 기간", description_ko="주도주 최대 보유 거래일."),
    ),
    "volatility_contraction_breakout": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for VCP.", "activation", label_ko="전략 활성화", description_ko="변동성 수축 후 돌파(VCP) 신규 진입 허용."),
        ConfigFieldSpec("priority", 28, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("max_atr_contraction_ratio", 0.85, "float", "ratio", "Max recent/prior ATR ratio.", "selection", 0.3, 1.0, label_ko="ATR 수축 비율 상한", description_ko="최근 ATR / 직전 ATR 최대 비율."),
        ConfigFieldSpec("min_breakout_vol_ratio", 1.30, "float", "multiple", "Min breakout volume surge.", "selection", 1.0, 4.0, label_ko="돌파 거래량 배수", description_ko="수축 구간 평균 대비 돌파 거래량 배수."),
        ConfigFieldSpec("max_holding_days", 30, "int", "days", "Maximum holding period (3-30d).", "exits", 3, 60, label_ko="최대 보유 기간", description_ko="VCP 돌파 최대 보유 거래일."),
    ),
    "event_driven_momentum": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for News/Event Momentum.", "activation", label_ko="전략 활성화", description_ko="뉴스·이벤트 모멘텀 신규 진입 허용."),
        ConfigFieldSpec("priority", 18, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.12, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("min_event_score", 70.0, "float", "score", "Minimum AI/event quality score.", "selection", 40.0, 100.0, label_ko="최소 이벤트 점수", description_ko="중요도·신뢰도·신규성·감성 종합 점수 하한."),
        ConfigFieldSpec("max_news_age_hours", 24.0, "float", "hours", "Maximum news freshness window.", "selection", 1.0, 72.0, label_ko="뉴스 최신성 한도", description_ko="뉴스 발행 후 유효 시간(시간)."),
        ConfigFieldSpec("max_holding_days", 5, "int", "days", "Maximum holding period (0-5d).", "exits", 1, 15, label_ko="최대 보유 기간", description_ko="이벤트 모멘텀 최대 보유 거래일."),
    ),
    "bear_market_tactical": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Bear Market Tactical.", "activation", label_ko="전략 활성화", description_ko="하락장 인버스 ETF 신규 진입 허용."),
        ConfigFieldSpec("priority", 14, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("enable_leveraged_inverse", True, "bool", "flag", "Allow 3x inverse ETFs within unified 15% cap.", "leveraged_etf", label_ko="레버리지 인버스 허용", description_ko="통합 10~15% 레버리지 한도 내 3배 인버스(당일 청산) 허용."),
        ConfigFieldSpec("leveraged_sleeve_target_pct", 0.125, "float", "ratio", "Shared leveraged ETF target weight (10-15%).", "leveraged_etf", 0.05, 0.15, label_ko="레버리지 목표 비중", description_ko="상승·하락 레버리지 통합 목표 비중(12.5%)."),
        ConfigFieldSpec("max_leveraged_exposure_pct", 0.15, "float", "ratio", "Shared leveraged ETF max weight (15%).", "leveraged_etf", 0.05, 0.15, label_ko="레버리지 최대 비중", description_ko="상승·하락 레버리지 통합 최대 한도(15%)."),
        ConfigFieldSpec("min_bear_signals", 3, "int", "count", "Minimum bearish confirmations required.", "selection", 2, 6, label_ko="최소 하락 확인 신호 수", description_ko="복수 하락 추세·폭·VWAP 확인 신호 개수."),
    ),
    "leveraged_trend_sleeve": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Leveraged Trend Sleeve.", "activation", label_ko="전략 활성화", description_ko="추세 확인 기반 2x/3x 상승 레버리지 ETF 슬리브 신규 진입 허용."),
        ConfigFieldSpec("priority", 24, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share (10-15% policy).", "allocation", 0.05, 0.15, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율(레버리지 한도 10~15%)."),
        ConfigFieldSpec("risk_budget_pct", 2.0, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("leveraged_sleeve_target_pct", 0.15, "float", "ratio", "Leveraged ETF target weight (10-15%).", "leveraged_etf", 0.05, 0.15, label_ko="레버리지 목표 비중", description_ko="상승·하락 레버리지 통합 목표 비중(10~15%)."),
        ConfigFieldSpec("max_leveraged_exposure_pct", 0.15, "float", "ratio", "Hard max leveraged ETF exposure (15%).", "leveraged_etf", 0.05, 0.15, label_ko="레버리지 최대 비중", description_ko="상승·하락 레버리지 통합 최대 한도(15%)."),
        ConfigFieldSpec("trailing_stop_pct", 10.0, "float", "pct", "Trailing stop distance from peak (%).", "exits", 2.0, 25.0, label_ko="트레일링 스탑(%)", description_ko="고점 대비 레버리지 ETF 추적 손절 비율(%)."),
        ConfigFieldSpec("vix_max_entry", 25.0, "float", "index", "Maximum VIX for new leveraged entries.", "regime", 15.0, 40.0, label_ko="진입 최대 VIX", description_ko="레버리지 신규 진입 허용 최대 VIX 임계치."),
    ),
}


def validate_multi_strategy_config(
    config_by_strategy: dict[str, dict[str, Any]],
    *,
    execution_mode: str = "live",
) -> ValidationResult:
    """Validate a 5-strategy portfolio configuration including cross-strategy allocation caps."""
    errors: list[str] = []
    resolved_all: dict[str, dict[str, Any]] = {}
    enabled_alloc_sum = 0.0

    for sid, raw_cfg in config_by_strategy.items():
        res = validate_strategy_config(raw_cfg, execution_mode=execution_mode)
        if not res.valid:
            errors.extend(f"{sid}:{e}" for e in res.errors)
        resolved_all[sid] = res.resolved_params
        if res.resolved_params.get("enabled", True):
            enabled_alloc_sum += float(res.resolved_params.get("capital_allocation_pct", 0.0))

    if enabled_alloc_sum > 1.0 + 1e-6:
        errors.append(
            f"CROSS_STRATEGY:sum of enabled capital_allocation_pct ({enabled_alloc_sum:.4f}) exceeds 1.0"
        )

    canonical = json.dumps(resolved_all, sort_keys=True, default=str).encode("utf-8")
    cfg_hash = hashlib.sha256(canonical).hexdigest()[:16]
    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        resolved_params=resolved_all,
        config_hash=cfg_hash,
    )


def export_config_schema() -> dict[str, Any]:
    """Export centralized JSON-serializable schema for external management web UIs."""
    return {
        "schema_version": SCHEMA_VERSION,
        "safety_guards": [asdict(s) for s in SAFETY_GUARD_SPECS],
        "policy_fields": [asdict(s) for s in POLICY_FIELD_SPECS],
        "strategies": {
            sid: [asdict(s) for s in specs]
            for sid, specs in STRATEGY_FIELD_SPECS.items()
        },
    }
