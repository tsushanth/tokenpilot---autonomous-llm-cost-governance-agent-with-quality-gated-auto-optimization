"""The quality-regression gate: the one thing that makes an optimization
trustworthy instead of just cheap. A candidate is only worth shipping if its
quality drop from baseline stays within the task's declared tolerance."""

from tokenpilot.models import GateDecision


def decide(baseline, candidate, tolerance: float) -> GateDecision:
    quality_drop = baseline.avg_quality - candidate.avg_quality
    savings = baseline.total_cost - candidate.total_cost
    savings_pct = (savings / baseline.total_cost * 100) if baseline.total_cost else 0.0

    if quality_drop <= tolerance:
        ship = True
        reason = (
            f"Quality drop {quality_drop:.3f} is within tolerance {tolerance:.3f} "
            "-- candidate ships."
        )
    else:
        ship = False
        reason = (
            f"Quality drop {quality_drop:.3f} exceeds tolerance {tolerance:.3f} "
            "-- candidate rejected, keeping baseline."
        )

    if ship and savings <= 0:
        ship = False
        reason = (
            f"Candidate is not cheaper than baseline (candidate ${candidate.total_cost:.6f} "
            f"vs baseline ${baseline.total_cost:.6f}) -- candidate rejected, keeping baseline."
        )

    return GateDecision(
        ship=ship,
        reason=reason,
        quality_drop=quality_drop,
        tolerance=tolerance,
        baseline_cost=baseline.total_cost,
        candidate_cost=candidate.total_cost,
        savings=savings,
        savings_pct=savings_pct,
    )


def project_monthly(decision: GateDecision, n_cases: int, monthly_calls: int) -> dict:
    """Estimate monthly cost by scaling the eval-set per-call average to an
    expected call volume. Only as representative as the eval set itself."""
    if n_cases <= 0:
        raise ValueError("n_cases must be positive")
    baseline_monthly = decision.baseline_cost / n_cases * monthly_calls
    candidate_monthly = decision.candidate_cost / n_cases * monthly_calls
    return {
        "monthly_calls": monthly_calls,
        "n_eval_cases": n_cases,
        "baseline_monthly_cost": baseline_monthly,
        "candidate_monthly_cost": candidate_monthly,
        "monthly_savings": baseline_monthly - candidate_monthly,
    }
