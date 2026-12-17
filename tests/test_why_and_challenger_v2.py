"""Unit tests for Challenger v2 top picks compatibility and why-stock catalyst signals."""

from __future__ import annotations

import datetime as dt

import pytest

from trading_algorithms.data_quality import effective_quant_pick_score, evaluate_why_catalyst
from trading_algorithms.models import FeedStatus, MarketContext, OHLCVBar, PortfolioState
from trading_algorithms.strategies.event_driven_momentum import EventDrivenMomentumStrategy
from trading_algorithms.strategies.ontap_quant_picks import OnTapQuantPicksStrategy
from trading_algorithms.strategies.relative_strength_rotation import RelativeStrengthRotationStrategy


def _make_bars(start_price: float = 100.0, n: int = 80, drift: float = 0.003) -> list[OHLCVBar]:
    bars: list[OHLCVBar] = []
    px = start_price
    base_d = dt.date(2026, 8, 1)
    for i in range(n):
        d = base_d + dt.timedelta(days=i)
        px = px * (1.0 + drift)
        bars.append(
            OHLCVBar(
                date=d.isoformat(),
                open=round(px * 0.995, 4),
                high=round(px * 1.01, 4),
                low=round(px * 0.99, 4),
                close=round(px, 4),
                volume=1_500_000.0,
            )
        )
    return bars


def _portfolio(cash: float = 10_000.0) -> PortfolioState:
    return PortfolioState(
        as_of="2026-10-19",
        cash_usd=cash,
        buying_power_usd=cash,
        holdings_value_usd=0.0,
        total_equity_usd=cash,
        positions={},
        source="simulated",
    )


def test_effective_quant_pick_score_handles_challenger_v2_and_quality_rrr_gates() -> None:
    # Challenger v2 shrunk score 73.5 with threshold 70.0 -> passes and scales to 88.5
    ok, sc = effective_quant_pick_score(
        {
            "ticker": "BR",
            "score": 73.5,
            "passed_gate": True,
            "model_version": "challenger-v2",
            "horizon_threshold": 70.0,
            "action_signal": "ACCUMULATE",
            "data_quality_score": 92.0,
            "reference_levels": {"rrr_meets_minimum": True},
        },
        min_quant_score=82.0,
    )
    assert ok is True
    assert sc == pytest.approx(88.5)

    # Reject quality_status FAIL
    ok_fail, _ = effective_quant_pick_score(
        {"ticker": "BAD", "score": 95.0, "passed_gate": True, "quality_status": "FAIL"},
        min_quant_score=80.0,
    )
    assert ok_fail is False

    # Reject rrr_meets_minimum=False
    ok_rrr, _ = effective_quant_pick_score(
        {
            "ticker": "LOWRRR",
            "score": 92.0,
            "passed_gate": True,
            "reference_levels": {"rrr_meets_minimum": False},
        },
        min_quant_score=80.0,
    )
    assert ok_rrr is False


def test_ontap_quant_picks_applies_challenger_and_why_catalyst_and_blocks_negative() -> None:
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    spy_bars = _make_bars(500.0, n=80, drift=0.002)
    jbl_bars = _make_bars(100.0, n=80, drift=0.003)
    bad_bars = _make_bars(100.0, n=80, drift=0.003)
    chase_bars = _make_bars(100.0, n=80, drift=0.003)
    as_of = spy_bars[-1].date

    ctx = MarketContext(
        fetched_at=now_iso,
        execution_mode="backtest",
        statuses={
            "stock_api_top_picks": FeedStatus("stock_api_top_picks", "healthy", "local", as_of=now_iso, age_hours=0.1),
            "why_stock": FeedStatus("why_stock", "healthy", "local", as_of=now_iso, age_hours=0.2),
        },
        top_picks={
            "short_term": [
                {
                    "ticker": "JBL",
                    "score": 88.0,
                    "passed_gate": True,
                    "data_quality_score": 95.0,
                    "reference_levels": {
                        "entry_reference": jbl_bars[-1].close,
                        "stop_loss": jbl_bars[-1].close * 0.94,
                        "target": jbl_bars[-1].close * 1.15,
                        "risk_reward_ratio": 2.4,
                        "rrr_meets_minimum": True,
                    },
                    "challenger_v2": {"confirmed": True, "action_signal": "ACCUMULATE", "score": 73.0},
                },
                {
                    "ticker": "BAD",
                    "score": 94.0,
                    "passed_gate": True,
                    "data_quality_score": 95.0,
                    "reference_levels": {
                        "entry_reference": bad_bars[-1].close,
                        "stop_loss": bad_bars[-1].close * 0.94,
                        "target": bad_bars[-1].close * 1.15,
                        "risk_reward_ratio": 2.4,
                        "rrr_meets_minimum": True,
                    },
                },
                {
                    "ticker": "CHASE",
                    "score": 93.0,
                    "passed_gate": True,
                    "data_quality_score": 95.0,
                    "reference_levels": {
                        "entry_reference": chase_bars[-1].close * 0.95,
                        "stop_loss": chase_bars[-1].close * 0.90,
                        "target": chase_bars[-1].close * 1.15,
                        "risk_reward_ratio": 2.0,
                        "rrr_meets_minimum": True,
                    },
                    "challenger_v2": {"confirmed": True, "action_signal": "WAIT_FOR_PULLBACK", "score": 71.0},
                },
            ]
        },
        why_stock_by_ticker={
            "JBL": {
                "ticker": "JBL",
                "status": "catalyst_found",
                "confidence": "high",
                "catalyst_direction": "positive",
                "is_fresh": True,
                "age_hours": 1.0,
                "trigger_score": 320.0,
                "headline_ko": "JBL AI 매출 서프라이즈 및 가이던스 상향",
                "categories": ["earnings", "product"],
            },
            "BAD": {
                "ticker": "BAD",
                "status": "catalyst_found",
                "confidence": "high",
                "catalyst_direction": "negative",
                "has_structural_negative": True,
                "is_fresh": True,
                "age_hours": 1.0,
                "trigger_score": 290.0,
                "headline_ko": "BAD 연간 가이던스 대폭 하향 및 SEC 조사",
                "categories": ["earnings", "regulatory"],
            },
        },
    )

    strat = OnTapQuantPicksStrategy(params={"min_quant_score": 85.0, "require_intraday_confirmation": False})
    intents = strat.generate_signals(
        as_of,
        {"SPY": spy_bars, "JBL": jbl_bars, "BAD": bad_bars, "CHASE": chase_bars},
        _portfolio(),
        ctx,
    )
    bought = [i for i in intents if i.side == "buy"]
    assert [i.symbol for i in bought] == ["JBL"]
    assert "why_stock" in bought[0].feeds_used
    assert bought[0].indicators["challenger_confirmed"] is True
    assert "+challenger" in bought[0].rationale_summary
    assert "+why" in bought[0].rationale_summary


def test_relative_strength_rotation_expands_from_feeds_and_blocks_why_negative() -> None:
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    spy_bars = _make_bars(500.0, n=80, drift=0.001)
    jbl_bars = _make_bars(100.0, n=80, drift=0.008)
    bad_bars = _make_bars(100.0, n=80, drift=0.009)
    as_of = spy_bars[-1].date

    ctx = MarketContext(
        fetched_at=now_iso,
        execution_mode="backtest",
        why_stock_by_ticker={
            "JBL": {
                "ticker": "JBL",
                "status": "catalyst_found",
                "confidence": "high",
                "catalyst_direction": "positive",
                "is_fresh": True,
                "age_hours": 1.0,
                "trigger_score": 350.0,
                "headline_ko": "JBL 가이던스 상향",
                "categories": ["earnings"],
            },
            "BAD": {
                "ticker": "BAD",
                "status": "catalyst_found",
                "confidence": "high",
                "catalyst_direction": "negative",
                "has_structural_negative": True,
                "is_fresh": True,
                "age_hours": 1.0,
                "trigger_score": 310.0,
                "headline_ko": "BAD 규제 악재",
                "categories": ["regulatory"],
            },
        },
    )
    strat = RelativeStrengthRotationStrategy(
        params={"enabled": True, "universe": ["BAD"], "entry_top_n": 2, "min_rs_score": 40.0}
    )
    intents = strat.generate_signals(
        as_of,
        {"SPY": spy_bars, "JBL": jbl_bars, "BAD": bad_bars},
        _portfolio(),
        ctx,
    )
    bought = [i for i in intents if i.side == "buy"]
    assert [i.symbol for i in bought] == ["JBL"]
    assert "why_stock" in bought[0].feeds_used


def test_evaluate_why_catalyst_graceful_when_missing_or_stale() -> None:
    assert evaluate_why_catalyst(None, "NVDA")["available"] is False
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    stale_ctx = MarketContext(
        fetched_at=now_iso,
        why_stock_by_ticker={"NVDA": {"status": "catalyst_found", "is_fresh": False, "age_hours": 80.0}},
    )
    assert evaluate_why_catalyst(stale_ctx, "NVDA")["available"] is False


def test_extended_hours_entries_enabled_by_default_except_orb_and_closed() -> None:
    from trading_algorithms.strategies.opening_range_breakout import OpeningRangeBreakoutStrategy

    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    pre_ctx = MarketContext(
        fetched_at=now_iso,
        execution_mode="live",
        market_session={"session": "pre_market", "is_open_extended": True, "is_open_regular": False},
    )
    after_ctx = MarketContext(
        fetched_at=now_iso,
        execution_mode="live",
        market_session={"session": "after_market", "is_open_extended": True, "is_open_regular": False},
    )
    closed_ctx = MarketContext(
        fetched_at=now_iso,
        execution_mode="live",
        market_session={"session": "closed", "is_open_extended": False, "is_open_regular": False},
    )

    quant = OnTapQuantPicksStrategy()
    rs = RelativeStrengthRotationStrategy()
    orb = OpeningRangeBreakoutStrategy()

    assert quant.session_allows_entry(pre_ctx) is True
    assert quant.session_allows_entry(after_ctx) is True
    assert quant.session_allows_entry(closed_ctx) is False
    assert rs.session_allows_entry(pre_ctx) is True
    assert rs.session_allows_entry(after_ctx) is True
    assert orb.session_allows_entry(pre_ctx) is False
    assert orb.session_allows_entry(after_ctx) is False
