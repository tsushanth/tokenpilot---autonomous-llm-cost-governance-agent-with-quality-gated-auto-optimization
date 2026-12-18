import pytest

from tokenpilot.gate import decide, project_monthly, regressions
from tokenpilot.models import CaseResult, RunResult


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


def _cases_run(scores, total_cost):
    results = [
        CaseResult(case_id=cid, output="", score=s, cost=0.0, input_tokens=0, output_tokens=0)
        for cid, s in scores
    ]
    avg = sum(s for _, s in scores) / len(scores)
    return RunResult(model="m", prompt_template="p", avg_quality=avg, total_cost=total_cost, case_results=results)


_BASE = [("refund-edge", 1.0)] + [(f"c{i}", 0.5) for i in range(9)]
_CAND = [("refund-edge", 0.0)] + [(f"c{i}", 0.6) for i in range(9)]


def test_rejects_when_one_case_regresses_beyond_max_case_drop():
    baseline, candidate = _cases_run(_BASE, 1.0), _cases_run(_CAND, 0.2)

    decision = decide(baseline, candidate, tolerance=0.1, max_case_drop=0.5)

    assert decision.quality_drop <= 0.1
    assert decision.ship is False
    assert "refund-edge" in decision.reason


def test_without_max_case_drop_only_average_is_checked():
    baseline, candidate = _cases_run(_BASE, 1.0), _cases_run(_CAND, 0.2)

    assert decide(baseline, candidate, tolerance=0.1).ship is True


def test_duplicate_case_ids_pair_in_order_of_appearance():
    baseline = _cases_run([("a", 1.0), ("a", 0.0)], 1.0)
    candidate = _cases_run([("a", 1.0), ("a", 0.0)], 0.2)

    assert decide(baseline, candidate, tolerance=0.1, max_case_drop=0.5).ship is True


def test_regressions_lists_dropped_cases_largest_first():
    baseline = _cases_run([("a", 1.0), ("b", 0.5), ("c", 0.8)], 1.0)
    candidate = _cases_run([("a", 0.9), ("b", 0.6), ("c", 0.2)], 0.2)

    result = regressions(baseline, candidate)

    assert [r["case_id"] for r in result] == ["c", "a"]
    assert result[0]["baseline_score"] == 0.8
    assert result[0]["candidate_score"] == 0.2
    assert result[0]["drop"] == pytest.approx(0.6)


def test_regressions_empty_when_nothing_dropped():
    baseline = _cases_run([("a", 0.5)], 1.0)
    candidate = _cases_run([("a", 0.5)], 0.2)

    assert regressions(baseline, candidate) == []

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
