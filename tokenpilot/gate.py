"""The quality-regression gate: the one thing that makes an optimization
trustworthy instead of just cheap. A candidate is only worth shipping if its
quality drop from baseline stays within the task's declared tolerance."""

from typing import Optional

from tokenpilot.models import GateDecision


def _paired_cases(baseline, candidate):
    """Yield (case_id, baseline_score, candidate_score), pairing cases by
    case_id. Duplicate ids are paired in order of appearance (1st with 1st,
    2nd with 2nd); unpaired cases are ignored."""
    cand_by_id = {}
    for cr in candidate.case_results:
        cand_by_id.setdefault(cr.case_id, []).append(cr)
    seen = {}
    for br in baseline.case_results:
        idx = seen.get(br.case_id, 0)
        seen[br.case_id] = idx + 1
        matches = cand_by_id.get(br.case_id, [])
        if idx < len(matches):
            yield br.case_id, br.score, matches[idx].score


def regressions(baseline, candidate) -> list:
    """Return the cases whose score dropped, largest drop first, as dicts with
    case_id, baseline_score, candidate_score and drop."""
    found = [
        {"case_id": cid, "baseline_score": b, "candidate_score": c, "drop": b - c}
        for cid, b, c in _paired_cases(baseline, candidate)
        if b - c > 0
    ]
    return sorted(found, key=lambda r: r["drop"], reverse=True)


def _worst_case_drop(baseline, candidate):
    """Return (case_id, drop) for the case whose score fell the most (the drop
    may be zero or negative if nothing regressed), or None if no cases pair."""
    worst = None
    for cid, b, c in _paired_cases(baseline, candidate):
        if worst is None or b - c > worst[1]:
            worst = (cid, b - c)
    return worst


def decide(
    baseline, candidate, tolerance: float, max_case_drop: Optional[float] = None
) -> GateDecision:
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

    if ship and max_case_drop is not None:
        worst = _worst_case_drop(baseline, candidate)
        if worst is not None and worst[1] > max_case_drop:
            ship = False
            reason = (
                f"Case '{worst[0]}' dropped {worst[1]:.3f}, exceeding max_case_drop "
                f"{max_case_drop:.3f} -- candidate rejected, keeping baseline."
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
