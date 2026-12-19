"""v3.2 Centralized Algorithm Configuration Schema, Validation & Versioning.

Separates user-tunable investment policy parameters (for external management web UI,
live/paper/backtest reuse) from immutable safety guardrails that cannot be bypassed
in live or paper execution modes. Every field exposes type, unit, default value,
allowed range, Korean display label (`label_ko`), and Korean description (`description_ko`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from trading_algorithms.allocation import ALLOCATION_PRESETS

SCHEMA_VERSION = "3.1.0"

DEFAULT_REGIME_SUITABILITY_FALLBACK: dict[str, dict[str, float]] = {
    "RISK_ON_TREND": {
        "intraday_market_reactive": 1.0,
        "ontap_quant_picks": 1.0,
        "quant_on_tap": 1.0,
        "quant_on_tap_why": 1.0,
        "quant_alpha": 1.0,
        "swing_trend_following": 1.0,
        "etf_dual_momentum": 1.0,
        "target_rebalance": 1.0,
        "earnings_surprise_momentum": 1.0,
        "opening_range_breakout": 1.0,
        "short_term_mean_reversion": 0.8,
        "relative_strength_rotation": 1.0,
        "volatility_contraction_breakout": 1.0,
        "event_driven_momentum": 1.0,
        "bear_market_tactical": 0.0,
        "leveraged_trend_sleeve": 1.0,
        "leveraged_etf_daytrade": 1.0,
    },
    "NEUTRAL_ROTATION": {
        "intraday_market_reactive": 0.8,
        "ontap_quant_picks": 0.8,
        "quant_on_tap": 0.8,
        "quant_on_tap_why": 0.8,
        "quant_alpha": 0.8,
        "swing_trend_following": 0.6,
        "etf_dual_momentum": 1.0,
        "target_rebalance": 1.0,
        "earnings_surprise_momentum": 0.9,
        "opening_range_breakout": 0.5,
        "short_term_mean_reversion": 1.0,
        "relative_strength_rotation": 0.6,
        "volatility_contraction_breakout": 0.7,
        "event_driven_momentum": 0.8,
        "bear_market_tactical": 0.0,
        "leveraged_trend_sleeve": 0.5,
        "leveraged_etf_daytrade": 0.8,
    },
    "RISK_OFF_DEFENSIVE": {
        "intraday_market_reactive": 0.3,
        "ontap_quant_picks": 0.4,
        "quant_on_tap": 0.4,
        "quant_on_tap_why": 0.4,
        "quant_alpha": 0.4,
        "swing_trend_following": 0.0,
        "etf_dual_momentum": 0.5,
        "target_rebalance": 0.5,
        "earnings_surprise_momentum": 0.4,
        "opening_range_breakout": 0.0,
        "short_term_mean_reversion": 0.3,
        "relative_strength_rotation": 0.0,
        "volatility_contraction_breakout": 0.0,
        "event_driven_momentum": 0.3,
        "bear_market_tactical": 1.0,
        "leveraged_trend_sleeve": 0.0,
        "leveraged_etf_daytrade": 0.0,
    },
    "CRISIS_HALT": {
        "intraday_market_reactive": 0.0,
        "ontap_quant_picks": 0.0,
        "quant_on_tap": 0.0,
        "quant_on_tap_why": 0.0,
        "quant_alpha": 0.0,
        "swing_trend_following": 0.0,
        "etf_dual_momentum": 0.0,
        "target_rebalance": 0.0,
        "earnings_surprise_momentum": 0.0,
        "opening_range_breakout": 0.0,
        "short_term_mean_reversion": 0.0,
        "relative_strength_rotation": 0.0,
        "volatility_contraction_breakout": 0.0,
        "event_driven_momentum": 0.0,
        "bear_market_tactical": 0.8,
        "leveraged_trend_sleeve": 0.0,
        "leveraged_etf_daytrade": 0.0,
    },
}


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
        label_ko="실시간 시세 필수 검증",
        description_ko="실전·모의 모드에서 실시간 시세가 누락·지연·거래정지 상태면 신규 매수를 차단합니다.",
    ),
    ConfigFieldSpec(
        key="strict_position_ownership_in_live",
        default=True,
        value_type="bool",
        unit="flag",
        description="Never liquidate positions with missing or different owner_strategy_id in live/paper mode.",
        category="safety_guard",
        is_safety_guard=True,
        label_ko="포지션 소유권 엄격 검증",
        description_ko="실전·모의 모드에서 다른 전략 소유이거나 소유권이 불명확한 보유 종목은 청산하지 않습니다.",
    ),
    ConfigFieldSpec(
        key="use_unsettled_sell_proceeds",
        default=False,
        value_type="bool",
        unit="flag",
        description="Never recycle unexecuted sell proceeds into buying power before fill confirmation.",
        category="safety_guard",
        is_safety_guard=True,
        label_ko="미체결 매도대금 선사용 금지",
        description_ko="체결이 확정되지 않은 매도 예상 대금을 신규 매수 가능 금액으로 선반영하지 않습니다.",
    ),
    ConfigFieldSpec(
        key="allow_raw_pool_liquidity_fallback",
        default=False,
        value_type="bool",
        unit="flag",
        description="Never revert to unscreened raw_pool when liquidity screening yields zero candidates.",
        category="safety_guard",
        is_safety_guard=True,
        label_ko="유동성 미검증 풀 폴백 금지",
        description_ko="유동성 스크리닝 통과 종목이 0개일 때 미검증 원본 풀로 되돌아가지 않습니다.",
    ),
    ConfigFieldSpec(
        key="kill_switch_override",
        default=False,
        value_type="bool",
        unit="flag",
        description="Kill switch can never be bypassed by strategy config.",
        category="safety_guard",
        is_safety_guard=True,
        label_ko="킬스위치 우회 금지",
        description_ko="계좌 비상 정지(Kill Switch)는 개별 전략 설정으로 절대 우회할 수 없습니다.",
    ),
)

# --- Preference-Driven Auto-Allocation Policy Schema ---
ALLOCATION_PREFERENCE_SPECS: tuple[ConfigFieldSpec, ...] = (
    ConfigFieldSpec(
        key="allocation_mode",
        default="manual",
        value_type="str",
        unit="mode",
        description="Capital allocation mode: 'manual' preserves saved user weights; 'auto' computes normalized weights across enabled strategies.",
        category="auto_allocation",
        allowed_values=("manual", "auto"),
        label_ko="자본 배분 모드",
        description_ko="manual은 사용자가 저장한 전략별 비중을 그대로 유지하고, auto는 활성 전략과 투자 성향에 따라 자동 배분합니다.",
    ),
    ConfigFieldSpec(
        key="profile_preset",
        default="custom",
        value_type="str",
        unit="preset",
        description="Optional preference preset (conservative/balanced/aggressive/ultra_aggressive/custom).",
        category="auto_allocation",
        allowed_values=("custom", "conservative", "balanced", "aggressive", "ultra_aggressive"),
        label_ko="투자 성향 프리셋",
        description_ko="안정형·균형형·공격형·초공격형 프리셋 또는 사용자 직접 설정(custom)을 선택합니다.",
    ),
    ConfigFieldSpec(
        key="aggressiveness",
        default=75.0,
        value_type="float",
        unit="score",
        description="Investment aggressiveness score (0-100). Higher values shift allocation toward higher-beta, trend, and catalyst strategies.",
        category="auto_allocation",
        min_value=0.0,
        max_value=100.0,
        label_ko="공격성 지수",
        description_ko="0~100 범위의 공격성 설정으로, 높을수록 주도주·돌파·촉매·추세 전략 비중이 증가합니다.",
    ),
    ConfigFieldSpec(
        key="leverage_preference_pct",
        default=0.125,
        value_type="float",
        unit="ratio",
        description="Desired total leveraged ETF target allocation across intraday and multi-day leveraged sleeves (clamped by max_leveraged_exposure_pct).",
        category="auto_allocation",
        min_value=0.0,
        max_value=0.20,
        label_ko="레버리지 선호 비중",
        description_ko="장중·중기 레버리지 ETF 통합 목표 비중(기본 12.5%, 통합 최대 한도 이내에서 적용).",
    ),
    ConfigFieldSpec(
        key="max_leveraged_exposure_pct",
        default=0.15,
        value_type="float",
        unit="ratio",
        description="Unified hard cap for all leveraged ETFs (bull + bear, intraday + multi-day).",
        category="auto_allocation",
        min_value=0.0,
        max_value=0.20,
        label_ko="레버리지 통합 최대 한도",
        description_ko="상승·인버스 및 장중·중기 레버리지 ETF를 모두 합산한 계좌 최대 비중 상한(기본 15%).",
    ),
    ConfigFieldSpec(
        key="intraday_vs_multiday_leverage_ratio",
        default=0.45,
        value_type="float",
        unit="ratio",
        description="Share of leveraged ETF budget assigned to intraday leveraged sleeves vs. multi-day leveraged trend sleeve when both are enabled.",
        category="auto_allocation",
        min_value=0.0,
        max_value=1.0,
        label_ko="장중 vs 중기 레버리지 배분 비율",
        description_ko="장중 레버리지와 중기 추세 레버리지가 모두 활성화된 경우 장중 슬리브에 배정할 비율(0~1).",
    ),
    ConfigFieldSpec(
        key="max_single_strategy_allocation_pct",
        default=0.45,
        value_type="float",
        unit="ratio",
        description="Maximum capital weight any single strategy may receive under auto-allocation (excess remains USD cash).",
        category="auto_allocation",
        min_value=0.05,
        max_value=1.0,
        label_ko="단일 전략 최대 배분 상한",
        description_ko="자동 배분 시 한 전략이 차지할 수 있는 최대 비중이며, 상한 초과분은 강제 투자하지 않고 USD 현금으로 대기합니다.",
    ),
    ConfigFieldSpec(
        key="min_cash_reserve_pct",
        default=0.0,
        value_type="float",
        unit="ratio",
        description="Explicit minimum USD cash reserve held unallocated.",
        category="auto_allocation",
        min_value=0.0,
        max_value=0.90,
        label_ko="최소 USD 현금 유보 비중",
        description_ko="자동 배분 시 항상 미배분 USD 현금으로 남겨둘 최소 비율입니다.",
    ),
    ConfigFieldSpec(
        key="use_regime_fitness",
        default=True,
        value_type="bool",
        unit="flag",
        description="Weight auto-allocations by current market regime fitness (marks regime_pre_applied=True to avoid double-counting).",
        category="auto_allocation",
        label_ko="시장 국면 적합도 자동 반영",
        description_ko="현재 시장 국면별 전략 적합도를 자동 배분에 반영하며, 코디네이터 이중 차감을 방지합니다.",
    ),
    ConfigFieldSpec(
        key="use_risk_adjusted_weights",
        default=True,
        value_type="bool",
        unit="flag",
        description="Tilt auto-allocations using risk-adjusted score (expected Sharpe, performance, and signal quality).",
        category="auto_allocation",
        label_ko="위험조정 성과 가중 반영",
        description_ko="전략별 기대 샤프·성과 점수·신호 품질을 자동 배분 가중치에 반영합니다.",
    ),
)

# --- User-Tunable Investment Policy Schema ---
POLICY_FIELD_SPECS: tuple[ConfigFieldSpec, ...] = (
    # 1. Strategy activation
    ConfigFieldSpec(
        "enabled", True, "bool", "flag",
        "Enable new entries for this strategy (False = risk-reducing exits only).", "activation",
        label_ko="전략 활성화", description_ko="신규 매수 진입 허용 여부(비활성 시 기존 보유 포지션 위험 관리·청산만 유지).",
    ),
    # 2. Capital allocation & priority
    ConfigFieldSpec(
        "capital_allocation_pct", 1.0, "float", "ratio",
        "Share of account equity allocated to this strategy.", "allocation", 0.0, 1.0,
        label_ko="자본 배분 비중", description_ko="계좌 총자산 대비 해당 전략에 배정하는 자본 비율(0.0~1.0).",
    ),
    ConfigFieldSpec(
        "priority", 10, "int", "rank",
        "Execution priority when sharing account risk budget (lower runs first).", "allocation", 1, 100,
        label_ko="실행 우선순위", description_ko="복수 전략이 계좌 위험 예산을 공유할 때의 실행 순서(낮을수록 우선).",
    ),
    ConfigFieldSpec(
        "risk_budget_pct", 2.0, "float", "pct",
        "Per-strategy open stop-loss risk budget (% of account equity).", "allocation", 0.25, 10.0,
        label_ko="전략별 위험 예산", description_ko="전략당 허용되는 미실현 손절 위험 합계 상한(계좌 자산 대비 %).",
    ),
    ConfigFieldSpec(
        "park_in_safe_asset", False, "bool", "flag",
        "Optional: park idle/risk-off capital in short-term T-bill ETF (SGOV/BIL). OFF by default (holds USD cash; foreign-currency RP is broker-managed).", "allocation",
        label_ko="단기채 ETF(SGOV/BIL) 자동 파킹", description_ko="기본값 꺼짐(False). 꺼짐 시 유휴 자금은 USD 현금으로 대기하며 외화 RP는 증권사 영역에서 별도 운용합니다.",
    ),
    # 3. Leveraged ETF target & max weight (10-15% user policy; intraday vs multi-day separated)
    ConfigFieldSpec(
        "enable_leveraged_intraday_sleeve", False, "bool", "flag",
        "Enable dedicated intraday-only 2x/3x leveraged ETF sleeve.", "leveraged_etf",
        label_ko="장중 레버리지 ETF 슬리브 활성", description_ko="당일 청산 원칙의 장중 2x/3x 레버리지 ETF 슬리브 활성화 여부.",
    ),
    ConfigFieldSpec(
        "leveraged_sleeve_target_pct", 0.125, "float", "ratio",
        "Target leveraged ETF sleeve weight (10-15% of net equity; cash allowed when unfavorable).", "leveraged_etf", 0.0, 0.20,
        label_ko="레버리지 목표 비중", description_ko="계좌 순자산 대비 레버리지 ETF 목표 비중(기본 10~15% 정책, 비우호 시 현금 대기).",
    ),
    ConfigFieldSpec(
        "max_leveraged_exposure_pct", 0.15, "float", "ratio",
        "Hard maximum leveraged ETF exposure including pending buy orders.", "leveraged_etf", 0.0, 0.20,
        label_ko="레버리지 통합 최대 한도", description_ko="미체결 매수 주문 포함 계좌 전체 레버리지 ETF(상승+인버스, 장중+중기) 최대 비중 상한.",
    ),
    ConfigFieldSpec(
        "leveraged_intraday_target_pct", 0.06, "float", "ratio",
        "Separate target allocation for intraday-only leveraged ETF sleeve within unified cap.", "leveraged_etf", 0.0, 0.15,
        label_ko="장중 레버리지 목표 비중", description_ko="통합 레버리지 한도 내에서 장중 레버리지 슬리브에 배정하는 목표 비중.",
    ),
    ConfigFieldSpec(
        "leveraged_multiday_target_pct", 0.09, "float", "ratio",
        "Separate target allocation for multi-day leveraged trend-following sleeve within unified cap.", "leveraged_etf", 0.0, 0.15,
        label_ko="중기 추세 레버리지 목표 비중", description_ko="통합 레버리지 한도 내에서 중기 추세 추종 레버리지 슬리브에 배정하는 목표 비중.",
    ),
    # 4. Max positions & holding period
    ConfigFieldSpec(
        "max_positions", 0, "int", "count",
        "Maximum concurrent open positions per strategy (0 = unlimited, governed by capital/risk caps).", "positions", 0, 100,
        label_ko="최대 동시 보유 종목 수 (0=무제한)", description_ko="전략당 최대 보유 종목 수(0 설정 시 개수 상한 없이 예산·비중·최소 주문금액 한도로만 제어).",
    ),
    ConfigFieldSpec(
        "max_holding_days", 20, "int", "days",
        "Maximum holding period in trading days before time-stop exit.", "positions", 1, 120,
        label_ko="최대 보유 거래일", description_ko="신규 진입 후 시간 청산(Time-Stop)이 발동되는 최대 보유 거래일 수.",
    ),
    # 5. Single / sector / sub-industry / gross exposure caps
    ConfigFieldSpec(
        "max_single_position_pct", 0.18, "float", "ratio",
        "Maximum single-symbol weight of account equity.", "concentration", 0.02, 0.40,
        label_ko="단일 종목 최대 비중", description_ko="계좌 총자산 대비 한 종목에 투자할 수 있는 최대 비중.",
    ),
    ConfigFieldSpec(
        "max_sector_exposure_pct", 0.35, "float", "ratio",
        "Maximum GICS sector exposure (leverage-adjusted).", "concentration", 0.10, 0.60,
        label_ko="단일 섹터 최대 노출", description_ko="레버리지 배수를 반영한 GICS 섹터별 최대 노출 한도.",
    ),
    ConfigFieldSpec(
        "max_sub_industry_exposure_pct", 0.25, "float", "ratio",
        "Maximum sub-industry exposure (e.g., SMH, IGV; leverage-adjusted).", "concentration", 0.05, 0.50,
        label_ko="세부 업종 최대 노출", description_ko="반도체(SMH)·소프트웨어(IGV) 등 세부 업종별 최대 노출 한도.",
    ),
    ConfigFieldSpec(
        "max_tech_overlap_effective_pct", 0.60, "float", "ratio",
        "Maximum combined effective tech/QQQ exposure across ordinary tech stocks and leveraged ETFs.", "concentration", 0.15, 1.0,
        label_ko="기술주·레버리지 중복 실질 노출 상한", description_ko="일반 기술주와 레버리지 ETF(TQQQ·SOXL 등)의 기초자산 중복 실질 노출 합계 상한.",
    ),
    ConfigFieldSpec(
        "max_gross_exposure_pct", 0.95, "float", "ratio",
        "Maximum account gross exposure.", "concentration", 0.10, 1.0,
        label_ko="계좌 총 투자 비중 상한", description_ko="계좌 순자산 대비 전체 포지션 합계 최대 비율.",
    ),
    # 6. ATR & portfolio open risk budget
    ConfigFieldSpec(
        "risk_per_trade_pct", 0.75, "float", "pct",
        "Per-trade stop-loss risk budget (% of account equity).", "risk_budget", 0.10, 2.50,
        label_ko="거래당 손절 위험 비율", description_ko="신규 1건 진입 시 손절가 도달 기준 허용 손실 비율(계좌 자산 대비 %).",
    ),
    ConfigFieldSpec(
        "max_portfolio_open_risk_pct", 4.0, "float", "pct",
        "Total open stop-loss risk cap across all holdings + pending buys (% of equity).", "risk_budget", 0.50, 10.0,
        label_ko="계좌 총 미실현 손절 위험 상한", description_ko="보유 종목과 미체결 매수 주문의 손절 위험 총합 상한(%).",
    ),
    # 7. Stop-loss, take-profit, trailing stop
    ConfigFieldSpec(
        "hard_stop_pct", 3.5, "float", "pct",
        "Maximum initial hard stop-loss distance (%).", "exits", 0.5, 15.0,
        label_ko="초기 고정 손절폭(%)", description_ko="진입가 대비 최대 허용 초기 손절 비율(%).",
    ),
    ConfigFieldSpec(
        "atr_stop_mult", 1.5, "float", "multiple",
        "ATR(14) multiplier for structural stop-loss.", "exits", 0.5, 4.0,
        label_ko="ATR 손절 배수", description_ko="14일 변동성(ATR) 대비 구조적 손절 거리 배수.",
    ),
    ConfigFieldSpec(
        "take_profit_pct", 9.0, "float", "pct",
        "Target take-profit distance (%).", "exits", 1.5, 40.0,
        label_ko="목표 익절폭(%)", description_ko="진입가 대비 목표 익절 수익률(%).",
    ),
    ConfigFieldSpec(
        "trailing_activate_pct", 2.0, "float", "pct",
        "Unrealized gain threshold to activate trailing stop (%).", "exits", 0.5, 15.0,
        label_ko="트레일링 스탑 발동 수익률(%)", description_ko="이 수익률에 도달하면 고점 추적 손절(트레일링 스탑)이 활성화됩니다.",
    ),
    ConfigFieldSpec(
        "trailing_stop_pct", 2.0, "float", "pct",
        "Trailing stop distance from peak (%).", "exits", 0.5, 25.0,
        label_ko="트레일링 스탑 하락폭(%)", description_ko="보유 중 최고가 대비 하락 시 이익 실현/청산하는 기준 비율(%).",
    ),
    # 8. Re-entry restrictions
    ConfigFieldSpec(
        "cooldown_days", 1, "int", "days",
        "Minimum trading days before re-entering same symbol.", "reentry", 0, 10,
        label_ko="재진입 쿨다운(거래일)", description_ko="동일 종목 청산 후 재매수까지 대기해야 하는 최소 거래일.",
    ),
    ConfigFieldSpec(
        "reentry_lock_after_stop_out", True, "bool", "flag",
        "Block same-day re-entry after a stop-loss exit.", "reentry",
        label_ko="손절 후 당일 재진입 차단", description_ko="손절 청산된 종목에 대해 당일 재진입을 금지합니다.",
    ),
    # 9. Regime sizing multipliers & thresholds
    ConfigFieldSpec(
        "vix_defensive_threshold", 26.0, "float", "index",
        "VIX threshold for RISK_OFF_DEFENSIVE regime.", "regime", 18.0, 40.0,
        label_ko="방어 국면 VIX 임계치", description_ko="RISK_OFF_DEFENSIVE 방어 국면으로 전환되는 VIX 지수 기준.",
    ),
    ConfigFieldSpec(
        "vix_crisis_threshold", 32.0, "float", "index",
        "VIX threshold for CRISIS_HALT regime.", "regime", 24.0, 60.0,
        label_ko="위기 중단 VIX 임계치", description_ko="CRISIS_HALT 신규 진입 중단 국면으로 전환되는 VIX 지수 기준.",
    ),
    ConfigFieldSpec(
        "min_upgrade_elapsed_seconds", 300.0, "float", "seconds",
        "Minimum elapsed time between distinct confirming quotes for regime upgrade.", "regime", 0.0, 3600.0,
        label_ko="국면 상향 확인 최소 대기(초)", description_ko="시장 국면 상향 전환 시 일시적 휩소를 걸러내기 위한 최소 경과 시간(초).",
    ),
    ConfigFieldSpec(
        "regime_suitability", {}, "dict", "map",
        "Optional per-regime sizing multiplier override map (e.g., RISK_ON_TREND/NEUTRAL_ROTATION/RISK_OFF_DEFENSIVE/CRISIS_HALT).", "regime",
        label_ko="시장 국면별 적합도 배수", description_ko="시장 국면(상승/횡보/방어/위기)별 전략 자본 배분·주문 규모 배수(0.0~1.5).",
    ),
    # 10. Daily loss & trade count limits
    ConfigFieldSpec(
        "max_daily_loss_pct", 2.5, "float", "pct",
        "Account daily loss circuit breaker (% of prev-day equity).", "daily_limits", 0.5, 10.0,
        label_ko="일일 최대 손실 제한(%)", description_ko="전일 마감 자산 대비 당일 손실이 이 한도에 도달하면 신규 진입을 중단합니다.",
    ),
    ConfigFieldSpec(
        "max_daily_trades", 40, "int", "count",
        "Maximum daily BUY entries per account.", "daily_limits", 1, 100,
        label_ko="일일 최대 신규 매수 횟수", description_ko="계좌 전체에서 하루에 실행할 수 있는 최대 신규 매수 건수(방어·청산 매도 제외).",
    ),
    # 11. Stock selection indicators & preserved 40/20/25/15 weights
    ConfigFieldSpec(
        "scoring_profile", "v2_40_20_25_15", "str", "profile",
        "Scoring weight profile (40/20/25/15 preserved as baseline).", "selection", allowed_values=("v2_40_20_25_15",),
        label_ko="종목 스코어링 가중치 프로필", description_ko="모멘텀·거래량·추세·리스크 40/20/25/15 기본 가중치 프로필.",
    ),
    ConfigFieldSpec(
        "min_rvol", 0.70, "float", "multiple",
        "Minimum relative volume (consolidated volume only).", "selection", 0.2, 5.0,
        label_ko="최소 상대거래량(RVOL)", description_ko="20일 평균 대비 최소 상대거래량 배수(통합 거래량 기준).",
    ),
    ConfigFieldSpec(
        "max_atr_extension", 2.5, "float", "multiple",
        "Maximum intraday move in ATR units (anti-chasing).", "selection", 0.5, 5.0,
        label_ko="최대 추격매수 허용(ATR 배수)", description_ko="당일 급등 폭이 ATR 대비 이 배수를 넘으면 추격 매수를 차단합니다.",
    ),
    ConfigFieldSpec(
        "min_risk_reward", 1.5, "float", "ratio",
        "Minimum net cost-adjusted Risk/Reward ratio.", "selection", 0.8, 5.0,
        label_ko="최소 순손익비(R:R)", description_ko="거래비용 차감 후 최소 요구 손익비(목표수익/손절폭).",
    ),
    ConfigFieldSpec(
        "min_data_quality_score", 65.0, "float", "score",
        "Minimum stock-api data integrity score (0..100).", "selection", 0.0, 100.0,
        label_ko="최소 데이터 품질 점수", description_ko="stock-api 데이터 무결성 점수가 기준 미만인 종목을 제외합니다.",
    ),
    ConfigFieldSpec(
        "require_rrr_gate", True, "bool", "flag",
        "Require stock-api reference_levels.rrr_meets_minimum gate.", "selection",
        label_ko="최소 손익비(R:R) 게이트", description_ko="stock-api 손익비 게이트 미달 종목의 신규 진입을 차단합니다.",
    ),
    ConfigFieldSpec(
        "use_challenger_confirmation", True, "bool", "flag",
        "Apply bonus when Challenger v2 shadow engine confirms ACCUMULATE.", "selection",
        label_ko="Challenger v2 교차검증", description_ko="Challenger v2 섀도우 엔진의 ACCUMULATE 교차 확인 시 가점을 부여합니다.",
    ),
    ConfigFieldSpec(
        "use_why_catalyst_bonus", True, "bool", "flag",
        "Apply catalyst confirmation bonus from why.on-tap.xyz (why-stock).", "selection",
        label_ko="why-stock 촉매 가점", description_ko="why-stock 긍정 촉매가 확인된 종목에 가점을 부여합니다.",
    ),
    ConfigFieldSpec(
        "avoid_why_negative_catalyst", True, "bool", "flag",
        "Block new entries when why-stock reports fresh negative structural catalyst.", "selection",
        label_ko="why-stock 악재 회피", description_ko="why-stock 부정 촉매(실적 부진·규제·하향 등)가 감지된 종목의 신규 매수를 차단합니다.",
    ),
    ConfigFieldSpec(
        "allow_extended_entries", True, "bool", "flag",
        "Allow limit-order entries during US pre-market and after-market sessions.", "execution",
        label_ko="정규장 외(프리·애프터) 매수 허용", description_ko="프리마켓·애프터마켓에서도 실시간 호가 스프레드 검증 후 지정가 매수를 허용합니다.",
    ),
    ConfigFieldSpec(
        "max_extended_spread_bps", 80.0, "float", "bps",
        "Maximum allowed bid/ask spread (bps) for extended-hours entries.", "execution", 10.0, 300.0,
        label_ko="정규장 외 최대 호가 스프레드(bps)", description_ko="프리마켓·애프터마켓에서 호가 스프레드가 이 기준을 초과하면 신규 매수를 차단합니다.",
    ),
)

ALL_FIELD_SPECS: dict[str, ConfigFieldSpec] = {
    spec.key: spec for spec in (*SAFETY_GUARD_SPECS, *POLICY_FIELD_SPECS)
}

ALLOCATION_PREF_MAP: dict[str, ConfigFieldSpec] = {
    spec.key: spec for spec in ALLOCATION_PREFERENCE_SPECS
}


@dataclass(slots=True)
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    resolved_params: dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""


def _validate_spec_value(spec: ConfigFieldSpec, val: Any) -> tuple[bool, Any, str | None]:
    if spec.value_type == "bool":
        if not isinstance(val, bool):
            return False, val, f"INVALID_TYPE:{spec.key} expected bool"
    elif spec.value_type == "int":
        if isinstance(val, bool) or not isinstance(val, int):
            return False, val, f"INVALID_TYPE:{spec.key} expected int"
    elif spec.value_type == "float":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False, val, f"INVALID_TYPE:{spec.key} expected float"
        val = float(val)
    elif spec.value_type == "str":
        if not isinstance(val, str):
            return False, val, f"INVALID_TYPE:{spec.key} expected str"
    elif spec.value_type == "dict":
        if not isinstance(val, dict):
            return False, val, f"INVALID_TYPE:{spec.key} expected dict"
    elif spec.value_type == "list":
        if not isinstance(val, list):
            return False, val, f"INVALID_TYPE:{spec.key} expected list"

    if spec.min_value is not None and isinstance(val, (int, float)) and val < spec.min_value:
        return False, val, f"OUT_OF_RANGE:{spec.key}={val} < min {spec.min_value}"
    if spec.max_value is not None and isinstance(val, (int, float)) and val > spec.max_value:
        return False, val, f"OUT_OF_RANGE:{spec.key}={val} > max {spec.max_value}"
    if spec.allowed_values is not None and val not in spec.allowed_values:
        return False, val, f"INVALID_VALUE:{spec.key}={val!r} not in {spec.allowed_values!r}"
    return True, val, None


QUANT_SPLIT_CAP_BY_STRATEGY: dict[str, float] = {
    "quant_on_tap": 0.05,
    "quant_on_tap_why": 0.05,
    "quant_alpha": 0.05,
}
QUANT_SPLIT_TOTAL_CAP: float = 0.15
LEVERAGED_DAYTRADE_CAP_BY_STRATEGY: dict[str, float] = {
    "leveraged_etf_daytrade": 0.05,
}


def validate_strategy_config(
    raw_params: dict[str, Any] | None,
    *,
    execution_mode: str = "live",
    strategy_id: str | None = None,
) -> ValidationResult:
    """Validate and normalize strategy config, rejecting any safety-guard bypass in live/paper mode."""
    params = dict(raw_params or {})
    mode = str(execution_mode or "live").strip().lower()
    errors: list[str] = []
    resolved: dict[str, Any] = {spec.key: spec.default for spec in ALL_FIELD_SPECS.values()}
    sid_norm = str(strategy_id or "").strip()
    if sid_norm in QUANT_SPLIT_CAP_BY_STRATEGY and "capital_allocation_pct" not in params:
        resolved["capital_allocation_pct"] = QUANT_SPLIT_CAP_BY_STRATEGY[sid_norm]
    elif sid_norm in LEVERAGED_DAYTRADE_CAP_BY_STRATEGY and "capital_allocation_pct" not in params:
        resolved["capital_allocation_pct"] = LEVERAGED_DAYTRADE_CAP_BY_STRATEGY[sid_norm]

    for key, val in params.items():
        spec = ALL_FIELD_SPECS.get(key)
        if spec is None:
            resolved[key] = val
            continue

        if spec.is_safety_guard and mode in ("live", "paper") and val != spec.default:
            errors.append(f"SAFETY_GUARD_IMMUTABLE:{key} must remain {spec.default!r} in {mode} mode")
            continue

        ok, coerced, err = _validate_spec_value(spec, val)
        if not ok and err:
            errors.append(err)
            continue
        resolved[key] = coerced

    if sid_norm in QUANT_SPLIT_CAP_BY_STRATEGY:
        cap_lim = QUANT_SPLIT_CAP_BY_STRATEGY[sid_norm]
        if float(resolved.get("capital_allocation_pct", 0.0)) > cap_lim + 1e-9:
            errors.append(
                f"OUT_OF_RANGE:capital_allocation_pct={resolved['capital_allocation_pct']} > max {cap_lim} for {sid_norm}"
            )
    elif sid_norm in LEVERAGED_DAYTRADE_CAP_BY_STRATEGY:
        cap_lim = LEVERAGED_DAYTRADE_CAP_BY_STRATEGY[sid_norm]
        if float(resolved.get("capital_allocation_pct", 0.0)) > cap_lim + 1e-9:
            errors.append(
                f"OUT_OF_RANGE:capital_allocation_pct={resolved['capital_allocation_pct']} > max {cap_lim} for {sid_norm}"
            )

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


def validate_allocation_preferences(raw_prefs: dict[str, Any] | None) -> ValidationResult:
    """Validate user preference payload for the automatic capital allocation engine."""
    params = dict(raw_prefs or {})
    errors: list[str] = []
    resolved: dict[str, Any] = {spec.key: spec.default for spec in ALLOCATION_PREFERENCE_SPECS}

    for key, val in params.items():
        spec = ALLOCATION_PREF_MAP.get(key)
        if spec is None:
            resolved[key] = val
            continue
        ok, coerced, err = _validate_spec_value(spec, val)
        if not ok and err:
            errors.append(err)
            continue
        resolved[key] = coerced

    if resolved["leverage_preference_pct"] > resolved["max_leveraged_exposure_pct"] + 1e-9:
        errors.append("CROSS_FIELD:leverage_preference_pct cannot exceed max_leveraged_exposure_pct")

    canonical = json.dumps(resolved, sort_keys=True, default=str).encode("utf-8")
    cfg_hash = hashlib.sha256(canonical).hexdigest()[:16]
    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        resolved_params=resolved,
        config_hash=cfg_hash,
    )


def _default_regime_map(sid: str) -> dict[str, float]:
    return {
        reg: float(mapping.get(sid, 1.0))
        for reg, mapping in DEFAULT_REGIME_SUITABILITY_FALLBACK.items()
    }


STRATEGY_FIELD_SPECS: dict[str, tuple[ConfigFieldSpec, ...]] = {
    "intraday_market_reactive": (
        ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for Intraday Market Reactive.", "activation", label_ko="전략 활성화", description_ko="장중 시장 반응형 전략 신규 진입 허용 여부."),
        ConfigFieldSpec("priority", 10, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="계좌 위험 예산 공유 시 실행 순서(낮을수록 우선)."),
        ConfigFieldSpec("capital_allocation_pct", 0.35, "float", "ratio", "Share of account equity allocated to Intraday Market Reactive.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.5, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략별 미실현 손절 위험 상한(%)."),
        ConfigFieldSpec("max_positions", 0, "int", "count", "Maximum concurrent open positions (0 = unlimited).", "positions", 0, 100, label_ko="최대 보유 종목 수 (0=무제한)", description_ko="동시 보유 최대 종목 수(0 = 개수 제한 없음)."),
        ConfigFieldSpec("hard_stop_pct", 3.5, "float", "pct", "Initial hard stop-loss (%).", "exits", 0.5, 15.0, label_ko="초기 손절폭(%)", description_ko="진입가 대비 최대 초기 손절 비율(%)."),
        ConfigFieldSpec("take_profit_pct", 9.0, "float", "pct", "Take-profit target (%).", "exits", 1.5, 40.0, label_ko="목표 익절폭(%)", description_ko="진입가 대비 목표 익절 수익률(%)."),
        ConfigFieldSpec("trailing_stop_pct", 2.0, "float", "pct", "Trailing stop distance from peak (%).", "exits", 0.5, 10.0, label_ko="트레일링 스탑(%)", description_ko="고점 대비 추적 손절 비율(%)."),
        ConfigFieldSpec("enable_leveraged_intraday_sleeve", True, "bool", "flag", "Enable 2x/3x leveraged ETF intraday sleeve.", "leveraged_etf", label_ko="장중 레버리지 슬리브 활성", description_ko="장중 전용 2x/3x 레버리지 ETF 슬리브 활성화 여부."),
        ConfigFieldSpec("leveraged_sleeve_target_pct", 0.125, "float", "ratio", "Intraday leveraged ETF target weight (within unified 10-15% policy).", "leveraged_etf", 0.0, 0.15, label_ko="장중 레버리지 목표 비중", description_ko="통합 레버리지 한도 내 장중 레버리지 ETF 목표 비중."),
        ConfigFieldSpec("max_leveraged_exposure_pct", 0.15, "float", "ratio", "Hard maximum leveraged ETF exposure including pending buys.", "leveraged_etf", 0.0, 0.20, label_ko="레버리지 통합 최대 한도", description_ko="미체결 주문 포함 계좌 통합 레버리지 ETF 최대 한도."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("intraday_market_reactive"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "ontap_quant_picks": (
        ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for On Tap Quant Picks.", "activation", label_ko="전략 활성화", description_ko="On Tap 퀀트 추천주 전략 신규 진입 허용 여부."),
        ConfigFieldSpec("priority", 20, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.25, "float", "ratio", "Share of account equity allocated to On Tap Quant Picks.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("max_positions", 5, "int", "count", "Maximum concurrent open positions (0 = unlimited).", "positions", 0, 100, label_ko="최대 보유 종목 수 (0=무제한)", description_ko="동시 보유 최대 종목 수(0 = 개수 제한 없음)."),
        ConfigFieldSpec("min_quant_score", 85.0, "float", "score", "Minimum Stock on Tap quant score.", "selection", 50.0, 100.0, label_ko="최소 퀀트 점수", description_ko="Stock on Tap 퀀트 종합 점수 하한."),
        ConfigFieldSpec("min_risk_reward", 1.2, "float", "ratio", "Minimum net cost-adjusted Risk/Reward ratio.", "selection", 0.8, 5.0, label_ko="최소 순손익비", description_ko="거래비용 차감 후 최소 손익비."),
        ConfigFieldSpec("use_smart_money_bonus", True, "bool", "flag", "Apply capped Alpha on Tap smart-money auxiliary bonus.", "selection", label_ko="스마트머니 보조 가점", description_ko="Alpha on Tap 스마트머니 확인 시 상한 내 가점을 부여합니다."),
        ConfigFieldSpec("use_challenger_confirmation", True, "bool", "flag", "Apply Challenger v2 shadow confirmation bonus.", "selection", label_ko="Challenger v2 교차검증", description_ko="Challenger v2 섀도우 엔진 확인 시 가점을 부여합니다."),
        ConfigFieldSpec("use_why_catalyst_bonus", True, "bool", "flag", "Apply why-stock positive catalyst confirmation bonus.", "selection", label_ko="why-stock 촉매 가점", description_ko="why-stock 긍정 촉매 확인 시 가점을 부여합니다."),
        ConfigFieldSpec("avoid_why_negative_catalyst", True, "bool", "flag", "Avoid entries with fresh negative why-stock catalysts.", "selection", label_ko="why-stock 악재 회피", description_ko="최근 부정 촉매가 감지된 종목의 신규 매수를 차단합니다."),
        ConfigFieldSpec("cost_bps", 18.0, "float", "bps", "Estimated round-trip transaction cost for net RRR check.", "costs", 0.0, 100.0, label_ko="왕복 거래비용(bps)", description_ko="순손익비 계산에 반영되는 왕복 수수료·슬리피지(bps)."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("ontap_quant_picks"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "quant_on_tap": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Quant on Tap (Top Picks standalone).", "activation", label_ko="전략 활성화", description_ko="stock-api Top Picks 단독 전략 신규 진입 허용 여부."),
        ConfigFieldSpec("priority", 21, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.05, "float", "ratio", "Share of account equity allocated to Quant on Tap (max 5%).", "allocation", 0.0, 0.05, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율(상한 5%)."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("max_positions", 0, "int", "count", "Maximum concurrent open positions (0 = unlimited, governed by 5% cap & dust floor).", "positions", 0, 100, label_ko="최대 보유 종목 수 (0=무제한)", description_ko="동시 보유 최대 종목 수(0 = 개수 상한 해제, 5% 슬리브 및 최소 슬롯 금액 한도로 제어)."),
        ConfigFieldSpec("position_size_pct", 0.50, "float", "ratio", "Per-position share of strategy sleeve.", "positions", 0.05, 1.0, label_ko="슬리브 내 종목당 비중", description_ko="전략 배정 자본(5%) 내 종목당 투자 비중(기본 0.50 = 계좌 2.5%)."),
        ConfigFieldSpec("min_quant_score", 85.0, "float", "score", "Minimum Stock on Tap quant score.", "selection", 50.0, 100.0, label_ko="최소 퀀트 점수", description_ko="Stock on Tap 퀀트 종합 점수 하한."),
        ConfigFieldSpec("min_risk_reward", 1.2, "float", "ratio", "Minimum net cost-adjusted Risk/Reward ratio.", "selection", 0.8, 5.0, label_ko="최소 순손익비", description_ko="거래비용 차감 후 최소 손익비."),
        ConfigFieldSpec("use_challenger_confirmation", True, "bool", "flag", "Apply Challenger v2 shadow confirmation bonus.", "selection", label_ko="Challenger v2 교차검증", description_ko="Challenger v2 섀도우 엔진 확인 시 가점을 부여합니다."),
        ConfigFieldSpec("exit_on_source_drop", True, "bool", "flag", "Exit immediately when ticker drops out of qualifying Top Picks.", "exits", label_ko="탑픽 이탈 시 즉시 매도", description_ko="Top Picks 목록에서 제외되면 즉시 매도합니다."),
        ConfigFieldSpec("cost_bps", 18.0, "float", "bps", "Estimated round-trip transaction cost for net RRR check.", "costs", 0.0, 100.0, label_ko="왕복 거래비용(bps)", description_ko="순손익비 계산에 반영되는 왕복 수수료·슬리피지(bps)."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("quant_on_tap"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "quant_on_tap_why": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Quant on Tap Why (why-stock catalyst standalone).", "activation", label_ko="전략 활성화", description_ko="why-stock 촉매 단독 전략 신규 진입 허용 여부."),
        ConfigFieldSpec("priority", 23, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.05, "float", "ratio", "Share of account equity allocated to Quant on Tap Why (max 5%).", "allocation", 0.0, 0.05, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율(상한 5%)."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("max_positions", 0, "int", "count", "Maximum concurrent open positions (0 = unlimited, governed by 5% cap & dust floor).", "positions", 0, 100, label_ko="최대 보유 종목 수 (0=무제한)", description_ko="동시 보유 최대 종목 수(0 = 개수 상한 해제, 5% 슬리브 및 최소 슬롯 금액 한도로 제어)."),
        ConfigFieldSpec("position_size_pct", 0.50, "float", "ratio", "Per-position share of strategy sleeve.", "positions", 0.05, 1.0, label_ko="슬리브 내 종목당 비중", description_ko="전략 배정 자본(5%) 내 종목당 투자 비중(기본 0.50 = 계좌 2.5%)."),
        ConfigFieldSpec("max_why_age_hours", 36.0, "float", "hours", "Maximum freshness age for why-stock catalysts.", "selection", 1.0, 168.0, label_ko="촉매 최신성 한도(시간)", description_ko="why-stock 촉매 유효 시간."),
        ConfigFieldSpec("min_trigger_score", 0.0, "float", "score", "Minimum why-stock trigger_score.", "selection", 0.0, 500.0, label_ko="최소 트리거 점수", description_ko="why-stock trigger_score 하한."),
        ConfigFieldSpec("require_high_confidence", False, "bool", "flag", "Require high-confidence why-stock catalysts only.", "selection", label_ko="높은 신뢰도만 허용", description_ko="confidence=high 촉매만 매수 후보로 허용합니다."),
        ConfigFieldSpec("avoid_why_negative_catalyst", True, "bool", "flag", "Exit/avoid fresh negative why-stock catalysts.", "selection", label_ko="악재 촉매 회피", description_ko="최근 부정 촉매 감지 시 신규 진입 차단 및 청산."),
        ConfigFieldSpec("exit_on_source_drop", True, "bool", "flag", "Exit immediately when positive why-stock catalyst disappears.", "exits", label_ko="촉매 소멸 시 즉시 매도", description_ko="why-stock 긍정 촉매에서 제외되면 즉시 매도합니다."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("quant_on_tap_why"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "quant_alpha": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Quant Alpha (alpha-on-tap smart money standalone).", "activation", label_ko="전략 활성화", description_ko="alpha-on-tap 스마트머니 단독 전략 신규 진입 허용 여부."),
        ConfigFieldSpec("priority", 26, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.05, "float", "ratio", "Share of account equity allocated to Quant Alpha (max 5%).", "allocation", 0.0, 0.05, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율(상한 5%)."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("max_positions", 0, "int", "count", "Maximum concurrent open positions (0 = unlimited, governed by 5% cap & dust floor).", "positions", 0, 100, label_ko="최대 보유 종목 수 (0=무제한)", description_ko="동시 보유 최대 종목 수(0 = 개수 상한 해제, 5% 슬리브 및 최소 슬롯 금액 한도로 제어)."),
        ConfigFieldSpec("position_size_pct", 0.50, "float", "ratio", "Per-position share of strategy sleeve.", "positions", 0.05, 1.0, label_ko="슬리브 내 종목당 비중", description_ko="전략 배정 자본(5%) 내 종목당 투자 비중(기본 0.50 = 계좌 2.5%)."),
        ConfigFieldSpec("min_holder_count", 1, "int", "count", "Minimum ETF/13F smart-money holders.", "selection", 1, 20, label_ko="최소 보유 기관 수", description_ko="ETF·13F 구루 최소 보유 수."),
        ConfigFieldSpec("avoid_net_selling", True, "bool", "flag", "Skip tickers where 13F sellCount exceeds buyCount.", "selection", label_ko="순매도 종목 제외", description_ko="13F 매도 건수가 매수 건수보다 많은 종목을 제외합니다."),
        ConfigFieldSpec("max_feed_age_hours", 168.0, "float", "hours", "Maximum freshness age for alpha-on-tap feed.", "selection", 1.0, 720.0, label_ko="피드 최신성 한도(시간)", description_ko="alpha-on-tap 스마트머니 피드 유효 시간."),
        ConfigFieldSpec("exit_on_source_drop", True, "bool", "flag", "Exit immediately when ticker drops out of eligible smart-money holdings.", "exits", label_ko="스마트머니 이탈 시 즉시 매도", description_ko="스마트머니 보유 목록에서 제외되거나 순매도로 전환되면 즉시 매도합니다."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("quant_alpha"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "swing_trend_following": (
        ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for Swing Trend Following.", "activation", label_ko="전략 활성화", description_ko="스윙 추세 추종 전략 신규 진입 허용 여부."),
        ConfigFieldSpec("priority", 30, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.20, "float", "ratio", "Share of account equity allocated to Swing Trend Following.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("max_positions", 0, "int", "count", "Maximum concurrent open positions (0 = unlimited).", "positions", 0, 100, label_ko="최대 보유 종목 수 (0=무제한)", description_ko="동시 보유 최대 종목 수(0 = 개수 제한 없음)."),
        ConfigFieldSpec("atr_stop_mult", 1.8, "float", "multiple", "ATR(14) multiplier for initial hard stop.", "exits", 0.5, 4.0, label_ko="ATR 초기 손절 배수", description_ko="초기 손절 산출용 ATR(14) 배수."),
        ConfigFieldSpec("atr_trail_mult", 2.0, "float", "multiple", "ATR(14) multiplier for monotonic trailing stop.", "exits", 0.5, 4.0, label_ko="ATR 트레일링 배수", description_ko="고점 추적 손절 산출용 ATR(14) 배수."),
        ConfigFieldSpec("min_breakout_volume_ratio", 1.15, "float", "multiple", "Minimum breakout bar volume / 20d avg volume.", "selection", 0.5, 5.0, label_ko="돌파 최소 거래량 배수", description_ko="20일 평균 거래량 대비 돌파 봉 최소 거래량 배수."),
        ConfigFieldSpec("min_breakout_close_loc", 0.60, "float", "ratio", "Minimum close location inside bar range [0..1] for breakout persistence.", "selection", 0.0, 1.0, label_ko="돌파 종가 위치 하한", description_ko="일봉 고저 범위 내 종가 위치 비율 하한(0~1)."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("swing_trend_following"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "etf_dual_momentum": (
        ConfigFieldSpec("enabled", True, "bool", "flag", "Enable new entries for ETF Dual Momentum.", "activation", label_ko="전략 활성화", description_ko="ETF 듀얼 모멘텀 전략 신규 진입 허용 여부."),
        ConfigFieldSpec("priority", 40, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Share of account equity allocated to ETF Dual Momentum.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 0.8, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("top_n", 3, "int", "count", "Number of top-ranked ETFs to hold (0 = all qualifying).", "positions", 0, 30, label_ko="상위 보유 ETF 수 (0=무제한)", description_ko="모멘텀 상위 보유 ETF 개수(0 = 조건 통과 ETF 전체)."),
        ConfigFieldSpec("park_in_safe_asset", False, "bool", "flag", "Optional safe-asset parking (SGOV/BIL) when momentum is negative; OFF by default (holds USD cash).", "allocation", label_ko="단기채 ETF 자동 파킹", description_ko="기본값 꺼짐(False). 꺼짐 시 모멘텀 부재 구간에서 USD 현금으로 대기합니다."),
        ConfigFieldSpec("min_history_bars", 63, "int", "days", "Minimum trading bars required for ETF momentum comparability.", "selection", 20, 252, label_ko="최소 과거 봉 수", description_ko="모멘텀 비교를 위해 필요한 최소 거래일 수."),
        ConfigFieldSpec("max_per_underlying_group", 1, "int", "count", "Maximum ETFs allowed from the same underlying index group.", "concentration", 1, 3, label_ko="동일 기초지수 최대 ETF 수", description_ko="동일 기초지수 그룹 내 중복 보유 가능한 최대 ETF 개수."),
        ConfigFieldSpec("enable_emergency_risk_reduction", True, "bool", "flag", "Allow mid-period defensive exits during VIX/bear emergencies.", "exits", label_ko="긴급 위험 축소 허용", description_ko="VIX 급등·하락 위기 시 리밸런싱 주기 전이라도 긴급 방어 청산을 허용합니다."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("etf_dual_momentum"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "target_rebalance": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Target Rebalance.", "activation", label_ko="전략 활성화", description_ko="신규 매수 진입 허용 여부(비활성 시 보유 위험 관리만 유지)."),
        ConfigFieldSpec("priority", 50, "int", "rank", "Execution priority (lower runs first).", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="계좌 위험 예산 공유 시 실행 순서(낮을수록 우선)."),
        ConfigFieldSpec("capital_allocation_pct", 0.05, "float", "ratio", "Share of account equity allocated to Target Rebalance.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 전략 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 0.5, "float", "pct", "Per-strategy open stop-loss risk budget (% of equity).", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략별 미실현 손절 위험 상한(%)."),
        ConfigFieldSpec("drift_threshold_pct", 5.0, "float", "pct", "Minimum weight drift (%p) to trigger rebalancing.", "rebalance", 0.5, 25.0, label_ko="리밸런싱 괴리율", description_ko="목표 비중 대비 괴리율 임계치(%p)."),
        ConfigFieldSpec("round_trip_cost_bps", 18.0, "float", "bps", "Estimated round-trip transaction cost for cost-aware drift threshold.", "costs", 0.0, 100.0, label_ko="왕복 거래비용", description_ko="수수료·슬리피지 반영 임계치 산출용 비용(bps)."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("target_rebalance"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "earnings_surprise_momentum": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for PEAD.", "activation", label_ko="전략 활성화", description_ko="실적 서프라이즈 추종(PEAD) 신규 진입 허용."),
        ConfigFieldSpec("priority", 15, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("min_eps_surprise_pct", 5.0, "float", "pct", "Minimum EPS surprise %.", "selection", 1.0, 50.0, label_ko="최소 EPS 서프라이즈", description_ko="컨센서스 대비 최소 EPS 상회율(%)."),
        ConfigFieldSpec("min_rvol", 1.3, "float", "multiple", "Minimum relative volume.", "selection", 0.5, 5.0, label_ko="최소 상대거래량", description_ko="평균 대비 최소 상대거래량 배수."),
        ConfigFieldSpec("atr_stop_mult", 1.8, "float", "multiple", "ATR stop multiplier.", "exits", 0.5, 4.0, label_ko="ATR 손절 배수", description_ko="ATR 기반 초기 손절 배수."),
        ConfigFieldSpec("max_holding_days", 20, "int", "days", "Maximum holding period (1-20d).", "exits", 1, 30, label_ko="최대 보유 기간", description_ko="실적 드리프트 최대 보유 거래일."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("earnings_surprise_momentum"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "opening_range_breakout": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for ORB.", "activation", label_ko="전략 활성화", description_ko="장 초반 돌파(ORB) 신규 진입 허용."),
        ConfigFieldSpec("priority", 12, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.12, "float", "ratio", "Allocated equity share.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("orb_window_minutes", 15, "int", "minutes", "Opening range window (5/15/30m).", "selection", 5, 30, allowed_values=(5, 15, 30), label_ko="초반 범위 시간", description_ko="정규장 개장 후 가격 범위 설정 시간(분)."),
        ConfigFieldSpec("min_risk_reward", 1.5, "float", "ratio", "Minimum range-based RRR.", "selection", 1.0, 5.0, label_ko="최소 손익비", description_ko="돌파 범위 대비 최소 순손익비."),
        ConfigFieldSpec("flatten_minutes_before_close", 15, "int", "minutes", "EOD flatten cutoff.", "exits", 5, 60, label_ko="장마감 청산 시각", description_ko="정규장 종료 전 당일 청산 시작(분)."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("opening_range_breakout"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "short_term_mean_reversion": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Mean Reversion.", "activation", label_ko="전략 활성화", description_ko="급락 후 반등(Mean Reversion) 신규 진입 허용."),
        ConfigFieldSpec("priority", 25, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.12, "float", "ratio", "Allocated equity share.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("rsi2_max", 15.0, "float", "index", "Maximum RSI(2) for oversold.", "selection", 2.0, 35.0, label_ko="RSI(2) 상한", description_ko="단기 과매도 판단 RSI(2) 기준."),
        ConfigFieldSpec("min_atr_drop_mult", 1.8, "float", "multiple", "Minimum ATR drop multiple.", "selection", 1.0, 5.0, label_ko="ATR 하락 배수", description_ko="최근 고점 대비 최소 ATR 하락 폭."),
        ConfigFieldSpec("max_holding_days", 5, "int", "days", "Maximum holding period (1-5d).", "exits", 1, 10, label_ko="최대 보유 기간", description_ko="단기 반등 최대 보유 거래일."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("short_term_mean_reversion"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "relative_strength_rotation": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for RS Rotation.", "activation", label_ko="전략 활성화", description_ko="주도주 집중 로테이션 신규 진입 허용."),
        ConfigFieldSpec("priority", 22, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("entry_top_n", 0, "int", "count", "Top-N entry leaders (0 = unlimited, governed by capital/risk/min_slot_usd).", "positions", 0, 50, label_ko="진입 상위 종목 수 (0=무제한)", description_ko="진입할 상위 주도주 수(0 = 개수 상한 없이 예산·비중·최소 슬롯 금액 한도로만 제어)."),
        ConfigFieldSpec("exit_rank_threshold", 12, "int", "rank", "Exit rank hysteresis threshold.", "exits", 3, 50, label_ko="퇴출 순위 임계치", description_ko="반복 매매 방지용 퇴출 순위 기준."),
        ConfigFieldSpec("max_holding_days", 20, "int", "days", "Maximum holding period.", "exits", 3, 40, label_ko="최대 보유 기간", description_ko="주도주 최대 보유 거래일."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("relative_strength_rotation"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "volatility_contraction_breakout": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for VCP.", "activation", label_ko="전략 활성화", description_ko="변동성 수축 후 돌파(VCP) 신규 진입 허용."),
        ConfigFieldSpec("priority", 28, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("max_atr_contraction_ratio", 0.85, "float", "ratio", "Max recent/prior ATR ratio.", "selection", 0.3, 1.0, label_ko="ATR 수축 비율 상한", description_ko="최근 ATR / 직전 ATR 최대 비율."),
        ConfigFieldSpec("min_breakout_vol_ratio", 1.30, "float", "multiple", "Min breakout volume surge.", "selection", 1.0, 4.0, label_ko="돌파 거래량 배수", description_ko="수축 구간 평균 대비 돌파 거래량 배수."),
        ConfigFieldSpec("max_holding_days", 30, "int", "days", "Maximum holding period (3-30d).", "exits", 3, 60, label_ko="최대 보유 기간", description_ko="VCP 돌파 최대 보유 거래일."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("volatility_contraction_breakout"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "event_driven_momentum": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for News/Event Momentum.", "activation", label_ko="전략 활성화", description_ko="뉴스·이벤트 모멘텀 신규 진입 허용."),
        ConfigFieldSpec("priority", 18, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.12, "float", "ratio", "Allocated equity share.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.0, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("min_event_score", 70.0, "float", "score", "Minimum AI/event quality score.", "selection", 40.0, 100.0, label_ko="최소 이벤트 점수", description_ko="중요도·신뢰도·신규성·감성 종합 점수 하한."),
        ConfigFieldSpec("max_news_age_hours", 24.0, "float", "hours", "Maximum news freshness window.", "selection", 1.0, 72.0, label_ko="뉴스 최신성 한도", description_ko="뉴스 발행 후 유효 시간(시간)."),
        ConfigFieldSpec("max_price_reaction_pct", 10.0, "float", "pct", "Maximum intraday surge allowed before blocking exhausted chase.", "selection", 3.0, 25.0, label_ko="최대 급등 추격 제한(%)", description_ko="이미 과열 급등한 종목의 고점 추격을 차단하는 당일 등락률 상한(%)."),
        ConfigFieldSpec("take_profit_pct", 10.0, "float", "pct", "Event momentum take-profit target (%).", "exits", 3.0, 35.0, label_ko="목표 익절폭(%)", description_ko="진입가 대비 목표 익절 수익률(%)."),
        ConfigFieldSpec("allow_extended_entries", False, "bool", "flag", "Restrict event momentum entries to regular hours where RVOL & VWAP are confirmed.", "execution", label_ko="정규장 외(프리·애프터) 매수 허용", description_ko="기본 꺼짐(False): 거래량(RVOL)·VWAP이 검증되는 정규장에서만 진입합니다."),
        ConfigFieldSpec("max_holding_days", 5, "int", "days", "Maximum holding period (0-5d).", "exits", 1, 15, label_ko="최대 보유 기간", description_ko="이벤트 모멘텀 최대 보유 거래일."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("event_driven_momentum"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "bear_market_tactical": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Bear Market Tactical.", "activation", label_ko="전략 활성화", description_ko="하락장 인버스 ETF 신규 진입 허용."),
        ConfigFieldSpec("priority", 14, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share.", "allocation", 0.0, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("enable_leveraged_inverse", True, "bool", "flag", "Allow 3x inverse ETFs within unified 15% cap.", "leveraged_etf", label_ko="레버리지 인버스 허용", description_ko="통합 10~15% 레버리지 한도 내 3배 인버스(당일 청산) 허용."),
        ConfigFieldSpec("leveraged_sleeve_target_pct", 0.125, "float", "ratio", "Shared leveraged ETF target weight (10-15%).", "leveraged_etf", 0.0, 0.15, label_ko="레버리지 목표 비중", description_ko="상승·하락 레버리지 통합 목표 비중(12.5%)."),
        ConfigFieldSpec("max_leveraged_exposure_pct", 0.15, "float", "ratio", "Shared leveraged ETF max weight (15%).", "leveraged_etf", 0.0, 0.20, label_ko="레버리지 최대 비중", description_ko="상승·하락 레버리지 통합 최대 한도(15%)."),
        ConfigFieldSpec("min_bear_signals", 3, "int", "count", "Minimum bearish confirmations required.", "selection", 2, 6, label_ko="최소 하락 확인 신호 수", description_ko="복수 하락 추세·폭·VWAP 확인 신호 개수."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("bear_market_tactical"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "leveraged_trend_sleeve": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Leveraged Trend Sleeve.", "activation", label_ko="전략 활성화", description_ko="중기 추세 확인 기반 2x/3x 상승 레버리지 ETF 슬리브 신규 진입 허용."),
        ConfigFieldSpec("priority", 24, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.15, "float", "ratio", "Allocated equity share (10-15% policy).", "allocation", 0.0, 0.20, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율(레버리지 한도 10~15%)."),
        ConfigFieldSpec("risk_budget_pct", 2.0, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("park_in_safe_asset", False, "bool", "flag", "Optional safe-asset parking (SGOV/BIL); OFF by default (holds USD cash).", "allocation", label_ko="단기채 ETF 자동 파킹", description_ko="기본값 꺼짐(False). 꺼짐 시 비추세·방어 구간에서 USD 현금으로 대기합니다."),
        ConfigFieldSpec("leveraged_sleeve_target_pct", 0.15, "float", "ratio", "Multi-day leveraged ETF target weight (10-15%).", "leveraged_etf", 0.0, 0.15, label_ko="중기 레버리지 목표 비중", description_ko="상승·하락 레버리지 통합 한도 내 중기 추세 레버리지 목표 비중(10~15%)."),
        ConfigFieldSpec("max_leveraged_exposure_pct", 0.15, "float", "ratio", "Hard max leveraged ETF exposure (15%).", "leveraged_etf", 0.0, 0.20, label_ko="레버리지 통합 최대 한도", description_ko="상승·하락·장중·중기 레버리지 통합 최대 한도(기본 15%)."),
        ConfigFieldSpec("trailing_stop_pct", 10.0, "float", "pct", "Trailing stop distance from peak (%).", "exits", 2.0, 25.0, label_ko="트레일링 스탑(%)", description_ko="고점 대비 레버리지 ETF 추적 손절 비율(%)."),
        ConfigFieldSpec("overnight_gap_stop_pct", 6.0, "float", "pct", "Overnight gap-down emergency exit threshold (%).", "exits", 2.0, 20.0, label_ko="오버나이트 갭하락 손절(%)", description_ko="전일 종가 대비 장초반/실시간 급락 갭 발생 시 즉시 청산 임계치(%)."),
        ConfigFieldSpec("rebalance_deadband_pct", 0.02, "float", "ratio", "Rebalancing deadband/buffer around target weight to prevent micro-churn.", "rebalance", 0.005, 0.08, label_ko="리밸런싱 데드밴드", description_ko="목표 비중 복원·축소 시 불필요한 소액 매매를 줄이는 허용 완충 폭."),
        ConfigFieldSpec("enable_target_restoration", True, "bool", "flag", "Allow restoring target allocation after de-risking when trend & VIX recover.", "rebalance", label_ko="디리스킹 후 목표 비중 복원", description_ko="위험 축소 이후 추세·VIX가 회복되면 목표 레버리지 비중으로 단계적 복원을 허용합니다."),
        ConfigFieldSpec("est_roundtrip_cost_bps", 30.0, "float", "bps", "Estimated round-trip cost (bps) factored into trend/volatility-decay hurdle.", "costs", 0.0, 150.0, label_ko="예상 왕복 거래비용(bps)", description_ko="변동성 끌림과 함께 순추세 진입 장벽에 반영하는 왕복 거래비용(bps)."),
        ConfigFieldSpec("vix_max_entry", 25.0, "float", "index", "Maximum VIX for new leveraged entries.", "regime", 15.0, 40.0, label_ko="진입 최대 VIX", description_ko="레버리지 신규 진입 허용 최대 VIX 임계치."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("leveraged_trend_sleeve"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "leveraged_etf_daytrade": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for 5% Leveraged ETF Day-Trading.", "activation", label_ko="전략 활성화", description_ko="TQQQ·UPRO·SOXL 장중 5% 데이트레이딩 슬리브 신규 진입 허용(당일 전량 청산)."),
        ConfigFieldSpec("priority", 13, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.05, "float", "ratio", "Allocated equity share (max 5%).", "allocation", 0.0, 0.05, label_ko="자본 배분 비중(최대 5%)", description_ko="계좌 순자산 대비 배정 비율(단일 전략 상한 5%, 통합 레버리지 상한 15% 내)."),
        ConfigFieldSpec("risk_budget_pct", 0.75, "float", "pct", "Open risk budget.", "allocation", 0.25, 5.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("universe", ["TQQQ", "UPRO", "SOXL"], "list", "tickers", "Target 3x bull leveraged ETFs.", "selection", label_ko="대상 레버리지 ETF", description_ko="장중 단타 대상 3x 상승 레버리지 ETF 목록(기본 TQQQ, UPRO, SOXL)."),
        ConfigFieldSpec("max_positions", 0, "int", "count", "Maximum concurrent intraday positions (0 = unlimited within 5% cap).", "positions", 0, 20, label_ko="최대 동시 보유 수 (0=무제한)", description_ko="동시 보유 가능한 레버리지 ETF 종목 수(0 = 개수 상한 없이 5% 예산 내 자동 배정)."),
        ConfigFieldSpec("min_underlying_change_pct", 0.35, "float", "pct", "Minimum intraday gain on underlying index ETF (QQQ/SPY/SMH).", "selection", 0.05, 5.0, label_ko="기초지수 최소 상승률(%)", description_ko="기초지수 ETF(QQQ·SPY·SMH) 당일 최소 상승률(%)."),
        ConfigFieldSpec("min_etf_change_pct", 1.0, "float", "pct", "Minimum intraday gain on 3x ETF.", "selection", 0.2, 10.0, label_ko="ETF 최소 모멘텀(%)", description_ko="3배 레버리지 ETF 당일 최소 상승률(%)."),
        ConfigFieldSpec("max_etf_chase_pct", 9.5, "float", "pct", "Maximum intraday gain on 3x ETF to prevent over-chasing.", "selection", 2.0, 25.0, label_ko="최대 추격매수 제한(%)", description_ko="과열 추격 진입 차단을 위한 당일 상승률 상한(%)."),
        ConfigFieldSpec("hard_stop_pct", 2.5, "float", "pct", "Intraday hard stop-loss (%).", "exits", 0.5, 10.0, label_ko="장중 고정 손절폭(%)", description_ko="진입가 대비 장중 즉시 손절 비율(%)."),
        ConfigFieldSpec("take_profit_pct", 5.5, "float", "pct", "Intraday take-profit target (%).", "exits", 1.0, 20.0, label_ko="장중 목표 익절폭(%)", description_ko="진입가 대비 장중 목표 익절 수익률(%)."),
        ConfigFieldSpec("trailing_activate_pct", 2.2, "float", "pct", "Gain threshold to arm trailing stop (%).", "exits", 0.5, 12.0, label_ko="트레일링 발동 수익률(%)", description_ko="장중 고점 추적 익절 활성화 수익률(%)."),
        ConfigFieldSpec("trailing_stop_pct", 1.6, "float", "pct", "Trailing stop distance from intraday peak (%).", "exits", 0.4, 10.0, label_ko="트레일링 하락폭(%)", description_ko="보유 중 장중 최고가 대비 하락 시 청산 비율(%)."),
        ConfigFieldSpec("entry_cutoff_minutes_before_close", 45, "int", "minutes", "Block new buys N minutes before regular close.", "execution", 15, 180, label_ko="신규 진입 마감(종료 N분 전)", description_ko="정규장 종료 N분 전부터 신규 진입을 차단합니다."),
        ConfigFieldSpec("flatten_minutes_before_close", 15, "int", "minutes", "Mandatory EOD flatten N minutes before regular close.", "exits", 5, 60, label_ko="당일 전량 청산(종료 N분 전)", description_ko="정규장 종료 N분 전 보유 포지션을 오버나이트 없이 전량 청산합니다."),
        ConfigFieldSpec("vix_max_entry", 26.0, "float", "index", "Maximum VIX for new intraday leveraged entries.", "regime", 15.0, 40.0, label_ko="진입 허용 최대 VIX", description_ko="신규 진입 허용 최대 VIX 지수."),
        ConfigFieldSpec("max_leveraged_exposure_pct", 0.15, "float", "ratio", "Account-wide unified leveraged/inverse cap (15%).", "leveraged_etf", 0.0, 0.20, label_ko="계좌 레버리지 통합 한도", description_ko="계좌 전체 레버리지·인버스 합산 최대 한도(15%)."),
        ConfigFieldSpec("regime_suitability", _default_regime_map("leveraged_etf_daytrade"), "dict", "map", "Market regime sizing multipliers.", "regime", label_ko="국면별 적합도 배수", description_ko="시장 국면별 자본·주문 배수 설정."),
    ),
    "premarket_gap_catalyst": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for Pre-Market Gap Catalyst.", "activation", label_ko="전략 활성화", description_ko="프리장 갭·촉매 선점 신규 진입 허용."),
        ConfigFieldSpec("priority", 16, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.05, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("min_gap_pct", 2.0, "float", "pct", "Minimum pre-market gap %.", "selection", 0.5, 10.0, label_ko="최소 갭 상승률", description_ko="전일 종가 대비 최소 프리장 상승 갭(%)."),
        ConfigFieldSpec("max_gap_pct", 8.0, "float", "pct", "Maximum pre-market gap %.", "selection", 2.0, 20.0, label_ko="최대 갭 상승률", description_ko="과도한 추격 매수 방지용 최대 상승 갭(%)."),
        ConfigFieldSpec("max_extended_spread_bps", 45.0, "float", "bps", "Maximum pre-market bid/ask spread (bps).", "execution", 10.0, 150.0, label_ko="최대 호가 스프레드(bps)", description_ko="프리장 10호가 스프레드 상한(bps)."),
        ConfigFieldSpec("max_holding_days", 3, "int", "days", "Maximum holding period.", "exits", 1, 10, label_ko="최대 보유 기간", description_ko="프리장 갭 선점 최대 보유 거래일."),
    ),
    "afterhours_catalyst_drift": (
        ConfigFieldSpec("enabled", False, "bool", "flag", "Enable new entries for After-Hours Catalyst Drift.", "activation", label_ko="전략 활성화", description_ko="애프터장 촉매·반등 신규 진입 허용."),
        ConfigFieldSpec("priority", 17, "int", "rank", "Execution priority.", "allocation", 1, 100, label_ko="실행 우선순위", description_ko="전략 실행 우선순위."),
        ConfigFieldSpec("capital_allocation_pct", 0.05, "float", "ratio", "Allocated equity share.", "allocation", 0.05, 1.0, label_ko="자본 배분 비중", description_ko="계좌 순자산 대비 배정 비율."),
        ConfigFieldSpec("risk_budget_pct", 1.2, "float", "pct", "Open risk budget.", "allocation", 0.25, 10.0, label_ko="전략 위험 예산", description_ko="전략 손절 위험 예산(%)."),
        ConfigFieldSpec("min_drift_pct", 2.5, "float", "pct", "Minimum after-hours catalyst drift %.", "selection", 0.5, 10.0, label_ko="최소 촉매 상승률", description_ko="실적·호재 기반 최소 애프터장 상승률(%)."),
        ConfigFieldSpec("enable_oversold_bounce", True, "bool", "flag", "Allow catalyst-free oversold dip bounce entries.", "selection", label_ko="과매도 반등 모드", description_ko="악재 없는 우량주 급락(-3~-6.5%) 반등 진입 허용."),
        ConfigFieldSpec("max_extended_spread_bps", 60.0, "float", "bps", "Maximum after-hours bid/ask spread (bps).", "execution", 10.0, 200.0, label_ko="최대 호가 스프레드(bps)", description_ko="애프터장 10호가 스프레드 상한(bps)."),
        ConfigFieldSpec("max_holding_days", 3, "int", "days", "Maximum holding period.", "exits", 1, 10, label_ko="최대 보유 기간", description_ko="애프터장 촉매·반등 최대 보유 거래일."),
    ),
}


def validate_multi_strategy_config(
    config_by_strategy: dict[str, dict[str, Any]],
    *,
    execution_mode: str = "live",
    capital_pool_mode: str = "fixed_sleeve",
) -> ValidationResult:
    """Validate a multi-strategy portfolio configuration including cross-strategy allocation caps."""
    errors: list[str] = []
    resolved_all: dict[str, dict[str, Any]] = {}
    enabled_alloc_sum = 0.0
    quant_split_sum = 0.0
    is_shared_pool = str(capital_pool_mode or "").strip().lower() == "shared_pool"

    for sid, raw_cfg in config_by_strategy.items():
        res = validate_strategy_config(raw_cfg, execution_mode=execution_mode, strategy_id=sid)
        if not res.valid:
            errors.extend(f"{sid}:{e}" for e in res.errors)
        resolved_all[sid] = res.resolved_params
        if res.resolved_params.get("enabled", True):
            alloc_val = float(res.resolved_params.get("capital_allocation_pct", 0.0))
            enabled_alloc_sum += alloc_val
            if sid in QUANT_SPLIT_CAP_BY_STRATEGY:
                quant_split_sum += alloc_val

    if quant_split_sum > QUANT_SPLIT_TOTAL_CAP + 1e-6:
        errors.append(
            f"CROSS_STRATEGY:sum of enabled quant split strategies ({quant_split_sum:.4f}) exceeds {QUANT_SPLIT_TOTAL_CAP}"
        )
    if not is_shared_pool and enabled_alloc_sum > 1.0 + 1e-6:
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
    from trading_algorithms.portfolio_risk import REGIME_STRATEGY_SUITABILITY

    return {
        "schema_version": SCHEMA_VERSION,
        "safety_guards": [asdict(s) for s in SAFETY_GUARD_SPECS],
        "policy_fields": [asdict(s) for s in POLICY_FIELD_SPECS],
        "allocation_preferences": [asdict(s) for s in ALLOCATION_PREFERENCE_SPECS],
        "allocation_presets": ALLOCATION_PRESETS,
        "regime_suitability_defaults": REGIME_STRATEGY_SUITABILITY,
        "strategies": {
            sid: [asdict(s) for s in specs]
            for sid, specs in STRATEGY_FIELD_SPECS.items()
        },
    }
