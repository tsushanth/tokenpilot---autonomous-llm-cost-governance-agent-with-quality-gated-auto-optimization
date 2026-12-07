import pytest

from tokenpilot.gate import decide, project_monthly
from tokenpilot.models import RunResult


def _run(avg_quality, total_cost):
    return RunResult(model="m", prompt_template="p", avg_quality=avg_quality, total_cost=total_cost, case_results=[])


def test_ships_when_quality_drop_within_tolerance():
    baseline = _run(0.90, 1.00)
    candidate = _run(0.85, 0.20)

    decision = decide(baseline, candidate, tolerance=0.1)

    assert decision.ship is True
    assert "ships" in decision.reason
    assert decision.savings == 0.80
    assert decision.savings_pct == 80.0


def test_rejects_when_quality_drop_exceeds_tolerance():
    baseline = _run(0.90, 1.00)
    candidate = _run(0.40, 0.20)

    decision = decide(baseline, candidate, tolerance=0.1)

    assert decision.ship is False
    assert "rejected" in decision.reason
    # forfeited savings are still reported even though we don't ship
    assert decision.savings == 0.80
    assert decision.savings_pct == 80.0


def test_quality_drop_exactly_at_tolerance_ships():
    baseline = _run(0.90, 1.00)
    candidate = _run(0.80, 0.50)

    decision = decide(baseline, candidate, tolerance=0.1)

    assert decision.ship is True
    assert decision.quality_drop == pytest.approx(0.1)


def test_rejects_when_candidate_costs_same_as_baseline():
    baseline = _run(0.90, 1.00)
    candidate = _run(0.90, 1.00)

    decision = decide(baseline, candidate, tolerance=0.1)

    assert decision.ship is False
    assert "not cheaper" in decision.reason
    assert decision.savings == 0.0


def test_rejects_when_candidate_costs_more_than_baseline():
    baseline = _run(0.90, 0.20)
    candidate = _run(0.90, 0.50)

    decision = decide(baseline, candidate, tolerance=0.1)

    assert decision.ship is False
    assert "not cheaper" in decision.reason
    assert "0.500000" in decision.reason and "0.200000" in decision.reason
    assert decision.savings < 0


def test_quality_failure_reason_kept_when_also_more_expensive():
    baseline = _run(0.90, 0.20)
    candidate = _run(0.40, 0.50)

    decision = decide(baseline, candidate, tolerance=0.1)

    assert decision.ship is False
    assert "exceeds tolerance" in decision.reason


def test_project_monthly_scales_eval_average_to_volume():
    decision = decide(_run(0.90, 0.04), _run(0.85, 0.01), tolerance=0.1)

    proj = project_monthly(decision, n_cases=4, monthly_calls=100_000)

    assert proj["baseline_monthly_cost"] == pytest.approx(1000.0)
    assert proj["candidate_monthly_cost"] == pytest.approx(250.0)
    assert proj["monthly_savings"] == pytest.approx(750.0)
    assert proj["monthly_calls"] == 100_000
    assert proj["n_eval_cases"] == 4
