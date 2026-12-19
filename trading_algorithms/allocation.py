"""Preference-Driven Automatic Capital Allocation Engine.

Computes deterministic, normalized capital allocations across ONLY enabled
strategies based on user investment preferences (aggressiveness, leverage
preference/cap, profile presets), market regime fitness (without double-counting),
and optional risk-adjusted strategy scores.

Key invariants:
- Manual mode (`allocation_mode == "manual"`) NEVER overwrites saved manual
  per-strategy allocations.
- Disabled strategies always receive 0.0 allocation; toggling a strategy OFF
  redistributes only to eligible enabled strategies or leaves unallocated USD cash.
- Unified leveraged ETF cap (default 10-15% target, configurable max) is strictly
  enforced across intraday leveraged (`intraday_market_reactive`, `bear_market_tactical`)
  and multi-day leveraged (`leveraged_trend_sleeve`) sleeves.
- Cash-hold default: never forces 100% invested when caps or regime suitability
  leave unallocated capital; remainder stays as `unallocated_cash_pct` (USD cash).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Profile presets for external management web UI (안정형 / 균형형 / 공격형 / 초공격형)
ALLOCATION_PRESETS: dict[str, dict[str, Any]] = {
    "conservative": {
        "preset_id": "conservative",
        "label_ko": "안정형",
        "description_ko": "변동성과 낙폭을 억제하며 저베타·모멘텀 분산 전략 위주로 배분하고 현금 완충 비중을 유지합니다.",
        "aggressiveness": 25.0,
        "leverage_preference_pct": 0.0,
        "max_leveraged_exposure_pct": 0.05,
        "intraday_vs_multiday_leverage_ratio": 0.30,
        "max_single_strategy_allocation_pct": 0.35,
        "min_cash_reserve_pct": 0.15,
    },
    "balanced": {
        "preset_id": "balanced",
        "label_ko": "균형형",
        "description_ko": "추세·퀀트·ETF 분산 전략을 균형 있게 배분하고 레버리지 비중을 보수적 한도 내로 운용합니다.",
        "aggressiveness": 50.0,
        "leverage_preference_pct": 0.08,
        "max_leveraged_exposure_pct": 0.12,
        "intraday_vs_multiday_leverage_ratio": 0.40,
        "max_single_strategy_allocation_pct": 0.40,
        "min_cash_reserve_pct": 0.05,
    },
    "aggressive": {
        "preset_id": "aggressive",
        "label_ko": "공격형",
        "description_ko": "주도주·돌파·촉매·추세 전략에 높은 비중을 부여하고 10~15% 레버리지 목표 정책을 기본 적용합니다.",
        "aggressiveness": 75.0,
        "leverage_preference_pct": 0.125,
        "max_leveraged_exposure_pct": 0.15,
        "intraday_vs_multiday_leverage_ratio": 0.45,
        "max_single_strategy_allocation_pct": 0.45,
        "min_cash_reserve_pct": 0.0,
    },
    "ultra_aggressive": {
        "preset_id": "ultra_aggressive",
        "label_ko": "초공격형",
        "description_ko": "고베타 주도주·단기 모멘텀·돌파·레버리지 슬리브를 통합 상한(기본 15%)까지 적극 활용합니다.",
        "aggressiveness": 95.0,
        "leverage_preference_pct": 0.15,
        "max_leveraged_exposure_pct": 0.15,
        "intraday_vs_multiday_leverage_ratio": 0.50,
        "max_single_strategy_allocation_pct": 0.50,
        "min_cash_reserve_pct": 0.0,
    },
}


# Strategy behavioral profiles across the 13 strategies:
# - beta_tier: 0.0 (defensive/low-beta) .. 1.0 (high-beta/trend/catalyst/leveraged)
# - base_weight: neutral relative weight before aggressiveness / regime / risk-adj tilts
# - leverage_bucket: "none" | "intraday" | "multiday"
# - is_pure_leveraged: True if the strategy's entire capital is deployed in leveraged ETFs
STRATEGY_ALLOCATION_PROFILES: dict[str, dict[str, Any]] = {
    "target_rebalance": {
        "beta_tier": 0.15,
        "base_weight": 0.80,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "목표 비중 리밸런싱",
    },
    "etf_dual_momentum": {
        "beta_tier": 0.30,
        "base_weight": 1.05,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "ETF 듀얼 모멘텀",
    },
    "ontap_quant_picks": {
        "beta_tier": 0.55,
        "base_weight": 1.25,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "On Tap 퀀트 추천주 (구형 통합)",
    },
    "quant_on_tap": {
        "beta_tier": 0.55,
        "base_weight": 0.50,
        "max_allocation_pct": 0.05,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "Quant on Tap (Top Picks)",
    },
    "quant_on_tap_why": {
        "beta_tier": 0.65,
        "base_weight": 0.50,
        "max_allocation_pct": 0.05,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "Quant on Tap Why (Catalyst)",
    },
    "quant_alpha": {
        "beta_tier": 0.50,
        "base_weight": 0.50,
        "max_allocation_pct": 0.05,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "Quant Alpha (Smart Money)",
    },
    "swing_trend_following": {
        "beta_tier": 0.65,
        "base_weight": 1.15,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "스윙 추세 추종",
    },
    "short_term_mean_reversion": {
        "beta_tier": 0.50,
        "base_weight": 0.90,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "단기 과매도 반등",
    },
    "intraday_market_reactive": {
        "beta_tier": 0.78,
        "base_weight": 1.30,
        "leverage_bucket": "intraday",
        "is_pure_leveraged": False,
        "label_ko": "장중 시장 반응형",
    },
    "relative_strength_rotation": {
        "beta_tier": 0.82,
        "base_weight": 1.10,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "주도주 상대강도 로테이션",
    },
    "volatility_contraction_breakout": {
        "beta_tier": 0.85,
        "base_weight": 1.05,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "변동성 수축 돌파(VCP)",
    },
    "earnings_surprise_momentum": {
        "beta_tier": 0.88,
        "base_weight": 1.05,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "실적 서프라이즈 추종(PEAD)",
    },
    "opening_range_breakout": {
        "beta_tier": 0.90,
        "base_weight": 0.95,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "장 초반 돌파(ORB)",
    },
    "event_driven_momentum": {
        "beta_tier": 0.92,
        "base_weight": 0.95,
        "leverage_bucket": "none",
        "is_pure_leveraged": False,
        "label_ko": "뉴스·이벤트 모멘텀",
    },
    "bear_market_tactical": {
        "beta_tier": 0.60,
        "base_weight": 0.85,
        "leverage_bucket": "intraday",
        "is_pure_leveraged": False,
        "label_ko": "하락장 전술 인버스",
    },
    "leveraged_trend_sleeve": {
        "beta_tier": 1.00,
        "base_weight": 1.00,
        "leverage_bucket": "multiday",
        "is_pure_leveraged": True,
        "label_ko": "중기 추세 레버리지 ETF 슬리브",
    },
    "leveraged_etf_daytrade": {
        "beta_tier": 1.00,
        "base_weight": 0.90,
        "max_allocation_pct": 0.05,
        "leverage_bucket": "intraday",
        "is_pure_leveraged": True,
        "label_ko": "레버리지 ETF 데이트레이딩 (5%)",
    },
}


@dataclass(slots=True)
class AllocationPreferences:
    """User-configurable preference contract for automatic capital allocation."""

    allocation_mode: str = "manual"  # "manual" | "auto"
    profile_preset: str = "custom"  # "custom" | "conservative" | "balanced" | "aggressive" | "ultra_aggressive"
    aggressiveness: float = 75.0  # 0..100 (higher shifts weight toward higher-beta/trend/catalyst strategies)
    leverage_preference_pct: float = 0.125  # 0.0..0.20 (desired total leveraged ETF target weight)
    max_leveraged_exposure_pct: float = 0.15  # 0.0..0.20 (hard unified cap across bull+bear, intraday+multiday)
    intraday_vs_multiday_leverage_ratio: float = 0.45  # 0.0..1.0 share of leveraged budget for intraday vs multiday
    max_single_strategy_allocation_pct: float = 0.45  # 0.05..1.0 cap per individual strategy
    min_cash_reserve_pct: float = 0.0  # 0.0..0.90 explicit minimum USD cash buffer
    use_regime_fitness: bool = True
    use_risk_adjusted_weights: bool = True

    @classmethod
    def from_preset(
        cls,
        preset_id: str,
        *,
        allocation_mode: str = "auto",
        overrides: dict[str, Any] | None = None,
    ) -> "AllocationPreferences":
        key = str(preset_id or "aggressive").strip().lower()
        base = dict(ALLOCATION_PRESETS.get(key, ALLOCATION_PRESETS["aggressive"]))
        params: dict[str, Any] = {
            "allocation_mode": allocation_mode,
            "profile_preset": key if key in ALLOCATION_PRESETS else "custom",
            "aggressiveness": float(base["aggressiveness"]),
            "leverage_preference_pct": float(base["leverage_preference_pct"]),
            "max_leveraged_exposure_pct": float(base["max_leveraged_exposure_pct"]),
            "intraday_vs_multiday_leverage_ratio": float(base["intraday_vs_multiday_leverage_ratio"]),
            "max_single_strategy_allocation_pct": float(base["max_single_strategy_allocation_pct"]),
            "min_cash_reserve_pct": float(base["min_cash_reserve_pct"]),
        }
        if overrides:
            for k, v in overrides.items():
                if k in cls.__slots__:
                    params[k] = v
        return cls(**params)


@dataclass(slots=True)
class AllocationResult:
    """Deterministic output of automatic or manual capital allocation."""

    allocation_mode: str
    allocations: dict[str, float]  # strategy_id -> capital_allocation_pct (0.0 for disabled)
    leveraged_sleeve_targets: dict[str, float]  # strategy_id -> leveraged_sleeve_target_pct
    total_allocated_pct: float
    total_leveraged_target_pct: float
    max_leveraged_exposure_pct: float
    unallocated_cash_pct: float
    regime_used: str | None = None
    regime_fitness_applied: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _strategy_uses_intraday_leverage(sid: str, cfg: dict[str, Any]) -> bool:
    if sid == "intraday_market_reactive":
        return bool(cfg.get("enable_leveraged_intraday_sleeve", True))
    if sid == "bear_market_tactical":
        return bool(cfg.get("enable_leveraged_inverse", True))
    return False


def _regime_multiplier(sid: str, cfg: dict[str, Any], regime: str | None) -> float:
    if not regime:
        return 1.0
    custom_map = cfg.get("regime_suitability")
    if isinstance(custom_map, dict) and regime in custom_map:
        try:
            return _clamp(float(custom_map[regime]), 0.0, 1.5)
        except (TypeError, ValueError):
            pass
    from trading_algorithms.portfolio_risk import REGIME_STRATEGY_SUITABILITY

    default_map = REGIME_STRATEGY_SUITABILITY.get(regime, {})
    return _clamp(float(default_map.get(sid, 1.0)), 0.0, 1.5)


def _risk_adjusted_multiplier(metrics: dict[str, Any] | None) -> float:
    if not isinstance(metrics, dict) or not metrics:
        return 1.0
    sharpe = float(metrics.get("expected_sharpe", 0.0) or 0.0)
    perf = float(metrics.get("performance_score", 0.5) or 0.5)
    sig_q = float(metrics.get("signal_quality", 0.5) or 0.5)
    # Normalize sharpe [-1, 3] -> [0, 1]
    sharpe_norm = _clamp((sharpe + 1.0) / 4.0, 0.0, 1.0)
    perf_norm = _clamp(perf, 0.0, 1.0)
    sig_norm = _clamp(sig_q, 0.0, 1.0)
    composite = 0.45 * sharpe_norm + 0.30 * perf_norm + 0.25 * sig_norm
    # Map [0.0 .. 1.0] -> [0.55 .. 1.45]
    return round(0.55 + 0.90 * composite, 4)


def _distribute_with_caps(
    raw_weights: dict[str, float],
    total_budget: float,
    caps: dict[str, float],
) -> dict[str, float]:
    """Water-filling capped proportional distribution; never forces over caps."""
    if total_budget <= 1e-9 or not raw_weights:
        return {sid: 0.0 for sid in raw_weights}

    alloc: dict[str, float] = {sid: 0.0 for sid in raw_weights}
    remaining = float(total_budget)
    active = {sid: max(0.0, w) for sid, w in raw_weights.items() if w > 0 and caps.get(sid, 0.0) > 0}

    for _ in range(len(raw_weights) + 2):
        if remaining <= 1e-9 or not active:
            break
        w_sum = sum(active.values())
        if w_sum <= 1e-12:
            break
        saturated: list[str] = []
        spent = 0.0
        for sid, w in active.items():
            share = remaining * (w / w_sum)
            headroom = max(0.0, caps[sid] - alloc[sid])
            if share >= headroom - 1e-12:
                alloc[sid] += headroom
                spent += headroom
                saturated.append(sid)
            else:
                alloc[sid] += share
                spent += share
        remaining = max(0.0, remaining - spent)
        if not saturated:
            break
        for sid in saturated:
            active.pop(sid, None)

    return alloc


def compute_auto_allocations(
    strategy_configs: dict[str, dict[str, Any]],
    preferences: AllocationPreferences | dict[str, Any],
    *,
    regime: str | None = None,
    strategy_metrics: dict[str, dict[str, Any]] | None = None,
) -> AllocationResult:
    """Compute normalized capital allocations across enabled strategies.

    When `preferences.allocation_mode == "manual"`, returns the exact saved
    manual allocations without modification.
    """
    if isinstance(preferences, dict):
        preset = str(preferences.get("profile_preset", "custom")).strip().lower()
        if preset in ALLOCATION_PRESETS and "aggressiveness" not in preferences:
            prefs = AllocationPreferences.from_preset(
                preset,
                allocation_mode=str(preferences.get("allocation_mode", "manual")),
                overrides=preferences,
            )
        else:
            valid_kwargs = {k: v for k, v in preferences.items() if k in AllocationPreferences.__slots__}
            prefs = AllocationPreferences(**valid_kwargs)
    else:
        prefs = preferences

    mode = str(prefs.allocation_mode or "manual").strip().lower()
    hard_lev_cap = _clamp(prefs.max_leveraged_exposure_pct, 0.0, 0.20)

    # Manual mode: preserve user's saved per-strategy allocations untouched
    if mode != "auto":
        manual_allocs: dict[str, float] = {}
        manual_lev: dict[str, float] = {}
        total_alloc = 0.0
        total_lev = 0.0
        for sid, cfg in strategy_configs.items():
            enabled = bool(cfg.get("enabled", True))
            alloc_val = float(cfg.get("capital_allocation_pct", 0.0)) if enabled else 0.0
            manual_allocs[sid] = round(max(0.0, alloc_val), 4)
            if enabled:
                total_alloc += manual_allocs[sid]
                prof = STRATEGY_ALLOCATION_PROFILES.get(sid, {})
                if prof.get("is_pure_leveraged"):
                    lev_t = min(manual_allocs[sid], float(cfg.get("leveraged_sleeve_target_pct", manual_allocs[sid])))
                    manual_lev[sid] = round(max(0.0, lev_t), 4)
                    total_lev += manual_lev[sid]
                elif _strategy_uses_intraday_leverage(sid, cfg):
                    lev_t = min(manual_allocs[sid], float(cfg.get("leveraged_sleeve_target_pct", 0.0)))
                    manual_lev[sid] = round(max(0.0, lev_t), 4)
                    total_lev += manual_lev[sid]
        return AllocationResult(
            allocation_mode="manual",
            allocations=manual_allocs,
            leveraged_sleeve_targets=manual_lev,
            total_allocated_pct=round(total_alloc, 4),
            total_leveraged_target_pct=round(total_lev, 4),
            max_leveraged_exposure_pct=round(hard_lev_cap, 4),
            unallocated_cash_pct=round(max(0.0, 1.0 - total_alloc), 4),
            regime_used=regime,
            regime_fitness_applied=False,
            diagnostics={"preserved_manual": True},
        )

    # Auto mode
    agg_norm = _clamp(prefs.aggressiveness, 0.0, 100.0) / 100.0  # 0.0 .. 1.0
    max_single_cap = _clamp(prefs.max_single_strategy_allocation_pct, 0.05, 1.0)
    min_cash = _clamp(prefs.min_cash_reserve_pct, 0.0, 0.90)
    deployable_budget = max(0.0, 1.0 - min_cash)
    effective_lev_budget = min(
        deployable_budget,
        _clamp(prefs.leverage_preference_pct, 0.0, hard_lev_cap),
        hard_lev_cap,
    )
    intraday_ratio = _clamp(prefs.intraday_vs_multiday_leverage_ratio, 0.0, 1.0)

    enabled_sids = [sid for sid, cfg in strategy_configs.items() if bool(cfg.get("enabled", False))]
    allocations: dict[str, float] = {sid: 0.0 for sid in strategy_configs}
    leveraged_targets: dict[str, float] = {}
    regime_applied = bool(prefs.use_regime_fitness and regime)

    if not enabled_sids or deployable_budget <= 1e-9:
        return AllocationResult(
            allocation_mode="auto",
            allocations=allocations,
            leveraged_sleeve_targets={},
            total_allocated_pct=0.0,
            total_leveraged_target_pct=0.0,
            max_leveraged_exposure_pct=round(hard_lev_cap, 4),
            unallocated_cash_pct=1.0,
            regime_used=regime,
            regime_fitness_applied=regime_applied,
            diagnostics={"reason": "NO_ENABLED_STRATEGIES" if not enabled_sids else "ZERO_DEPLOYABLE_BUDGET"},
        )

    # 1) Compute raw preference + regime + risk-adjusted scores per enabled strategy
    scores: dict[str, float] = {}
    score_breakdown: dict[str, dict[str, float]] = {}
    for sid in enabled_sids:
        cfg = strategy_configs[sid]
        prof = STRATEGY_ALLOCATION_PROFILES.get(
            sid,
            {"beta_tier": 0.50, "base_weight": 1.0, "leverage_bucket": "none", "is_pure_leveraged": False},
        )
        beta = float(prof["beta_tier"])
        base_w = float(prof["base_weight"])
        # Aggressiveness tilt:
        # agg_norm=0.5 -> 1.0; agg_norm=1.0 boosts high-beta & trims low-beta;
        # agg_norm=0.0 boosts low-beta & trims high-beta.
        agg_tilt = _clamp(1.0 + (agg_norm - 0.5) * 2.0 * (beta - 0.5) * 1.6, 0.25, 2.25)
        reg_mult = _regime_multiplier(sid, cfg, regime) if regime_applied else 1.0
        ra_mult = (
            _risk_adjusted_multiplier((strategy_metrics or {}).get(sid))
            if prefs.use_risk_adjusted_weights
            else 1.0
        )
        total_score = base_w * agg_tilt * reg_mult * ra_mult
        scores[sid] = total_score
        score_breakdown[sid] = {
            "beta_tier": beta,
            "base_weight": base_w,
            "aggressiveness_tilt": round(agg_tilt, 4),
            "regime_multiplier": round(reg_mult, 4),
            "risk_adjusted_multiplier": round(ra_mult, 4),
            "final_score": round(total_score, 4),
        }

    # 2) Partition enabled strategies into pure-leveraged (multiday) vs non-pure-leveraged
    pure_lev_sids = [
        sid for sid in enabled_sids
        if STRATEGY_ALLOCATION_PROFILES.get(sid, {}).get("is_pure_leveraged", False)
    ]
    intraday_lev_sids = [
        sid for sid in enabled_sids
        if (not STRATEGY_ALLOCATION_PROFILES.get(sid, {}).get("is_pure_leveraged", False))
        and _strategy_uses_intraday_leverage(sid, strategy_configs[sid])
        and scores.get(sid, 0.0) > 0.0
    ]
    non_pure_sids = [sid for sid in enabled_sids if sid not in pure_lev_sids]

    # 3) Allocate unified leveraged ETF budget between intraday & multiday leveraged sleeves
    active_pure_lev = [sid for sid in pure_lev_sids if scores.get(sid, 0.0) > 0.0]
    multiday_lev_budget = 0.0
    intraday_lev_budget = 0.0
    if effective_lev_budget > 0.0:
        if active_pure_lev and intraday_lev_sids:
            intraday_lev_budget = effective_lev_budget * intraday_ratio
            multiday_lev_budget = effective_lev_budget * (1.0 - intraday_ratio)
        elif active_pure_lev:
            multiday_lev_budget = effective_lev_budget
        elif intraday_lev_sids:
            intraday_lev_budget = effective_lev_budget

    # Assign pure-leveraged strategies (e.g., leveraged_trend_sleeve, leveraged_etf_daytrade) strictly within budget & per-strategy cap
    pure_lev_caps = {
        sid: min(
            max_single_cap,
            hard_lev_cap,
            float(STRATEGY_ALLOCATION_PROFILES.get(sid, {}).get("max_allocation_pct", max_single_cap)),
            float(strategy_configs[sid].get("max_leveraged_exposure_pct", hard_lev_cap)),
        )
        for sid in active_pure_lev
    }
    pure_lev_allocs = _distribute_with_caps(
        {sid: scores[sid] for sid in active_pure_lev},
        multiday_lev_budget,
        pure_lev_caps,
    )
    for sid, val in pure_lev_allocs.items():
        allocations[sid] = val
        leveraged_targets[sid] = val

    # 4) Allocate remaining deployable capital to non-pure-leveraged enabled strategies
    used_by_pure_lev = sum(pure_lev_allocs.values())
    rem_budget = max(0.0, deployable_budget - used_by_pure_lev)
    non_pure_caps = {
        sid: min(
            max_single_cap,
            float(STRATEGY_ALLOCATION_PROFILES.get(sid, {}).get("max_allocation_pct", max_single_cap)),
            float(strategy_configs[sid].get("max_allocation_pct", max_single_cap)),
        )
        for sid in non_pure_sids
    }
    non_pure_allocs = _distribute_with_caps(
        {sid: scores[sid] for sid in non_pure_sids if scores.get(sid, 0.0) > 0.0},
        rem_budget,
        non_pure_caps,
    )
    for sid, val in non_pure_allocs.items():
        allocations[sid] = val

    # 5) Assign intraday leveraged sleeve targets (bounded by each strategy's own allocation and intraday_lev_budget)
    if intraday_lev_sids and intraday_lev_budget > 0.0:
        intra_caps = {
            sid: min(
                allocations.get(sid, 0.0),
                hard_lev_cap,
                float(strategy_configs[sid].get("max_leveraged_exposure_pct", hard_lev_cap)),
            )
            for sid in intraday_lev_sids
        }
        intra_targets = _distribute_with_caps(
            {sid: scores[sid] for sid in intraday_lev_sids},
            intraday_lev_budget,
            intra_caps,
        )
        for sid, val in intra_targets.items():
            leveraged_targets[sid] = val

    # Round cleanly while preserving hard caps (<= 1.0 total, <= hard_lev_cap leveraged)
    allocations = {sid: round(max(0.0, val), 4) for sid, val in allocations.items()}
    leveraged_targets = {sid: round(max(0.0, val), 4) for sid, val in leveraged_targets.items()}

    total_alloc = sum(allocations.values())
    if total_alloc > 1.0:
        scale = 1.0 / total_alloc
        allocations = {sid: round(val * scale, 4) for sid, val in allocations.items()}
        total_alloc = sum(allocations.values())

    total_lev = sum(leveraged_targets.values())
    if total_lev > hard_lev_cap + 1e-9 and total_lev > 0:
        lev_scale = hard_lev_cap / total_lev
        leveraged_targets = {sid: round(val * lev_scale, 4) for sid, val in leveraged_targets.items()}
        for sid in active_pure_lev:
            if sid in leveraged_targets:
                allocations[sid] = min(allocations[sid], leveraged_targets[sid])
        total_alloc = sum(allocations.values())
        total_lev = sum(leveraged_targets.values())

    unallocated_cash = max(0.0, round(1.0 - total_alloc, 4))

    return AllocationResult(
        allocation_mode="auto",
        allocations=allocations,
        leveraged_sleeve_targets=leveraged_targets,
        total_allocated_pct=round(total_alloc, 4),
        total_leveraged_target_pct=round(total_lev, 4),
        max_leveraged_exposure_pct=round(hard_lev_cap, 4),
        unallocated_cash_pct=unallocated_cash,
        regime_used=regime,
        regime_fitness_applied=regime_applied,
        diagnostics={
            "aggressiveness": prefs.aggressiveness,
            "leverage_preference_pct": prefs.leverage_preference_pct,
            "effective_leveraged_budget_pct": round(effective_lev_budget, 4),
            "intraday_leveraged_budget_pct": round(intraday_lev_budget, 4),
            "multiday_leveraged_budget_pct": round(multiday_lev_budget, 4),
            "score_breakdown": score_breakdown,
        },
    )


def apply_auto_allocations_to_configs(
    strategy_configs: dict[str, dict[str, Any]],
    preferences: AllocationPreferences | dict[str, Any],
    *,
    regime: str | None = None,
    strategy_metrics: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], AllocationResult]:
    """Return a new config dict with auto-computed allocations applied.

    In `manual` mode, returns deep-copied original configs without modifying any
    user-saved `capital_allocation_pct` or leveraged sleeve values.
    """
    result = compute_auto_allocations(
        strategy_configs,
        preferences,
        regime=regime,
        strategy_metrics=strategy_metrics,
    )
    updated: dict[str, dict[str, Any]] = {sid: dict(cfg) for sid, cfg in strategy_configs.items()}
    if result.allocation_mode != "auto":
        return updated, result

    for sid, cfg in updated.items():
        cfg["capital_allocation_pct"] = result.allocations.get(sid, 0.0)
        if result.regime_fitness_applied:
            cfg["regime_pre_applied"] = True
        if sid in result.leveraged_sleeve_targets:
            cfg["leveraged_sleeve_target_pct"] = result.leveraged_sleeve_targets[sid]
            cfg["max_leveraged_exposure_pct"] = result.max_leveraged_exposure_pct
    return updated, result
