"""Deterministic quality scorers, plus an optional LLM-judge scorer.

Every scorer returns a float in [0.0, 1.0] where 1.0 is a perfect match.
"""

import json
import re


def exact_match(output: str, case) -> float:
    return 1.0 if output.strip().lower() == str(case.expected).strip().lower() else 0.0


def keyword_overlap(output: str, case) -> float:
    keywords = case.expected or []
    if not keywords:
        return 0.0
    text = output.lower()
    found = sum(1 for kw in keywords if str(kw).lower() in text)
    return found / len(keywords)


def numeric_tolerance(output: str, case) -> float:
    tolerance = case.scorer_args.get("tolerance", 0)
    # Try a comma-grouped number ("1,200.50") first, then a plain one.
    match = re.search(r"-?(\d{1,3}(,\d{3})+(?!\d)|\d+)(\.\d+)?", output)
    if not match:
        return 0.0
    value = float(match.group().replace(",", ""))
    return 1.0 if abs(value - float(case.expected)) <= tolerance else 0.0


def regex(output: str, case) -> float:
    return 1.0 if re.search(case.expected, output) else 0.0


def valid_json(output: str, case) -> float:
    """1.0 if the whole output is JSON. If `expected` is a list of keys, the
    output must be an object and the score is the fraction of keys present."""
    try:
        data = json.loads(output.strip())
    except (ValueError, RecursionError):
        return 0.0
    keys = case.expected
    if not isinstance(keys, list):
        return 1.0
    if not isinstance(data, dict):
        return 0.0
    if not keys:
        return 1.0
    return sum(1 for key in keys if str(key) in data) / len(keys)


def llm_judge(output: str, case, provider=None) -> float:
    """Scores an output 0.0-1.0 by asking a real model to judge it against the
    expected answer. Only usable with a real (non-mock) provider — raises
    otherwise, since there is nothing deterministic to fall back on."""
    from tokenpilot.providers import MockProvider

    if provider is None or isinstance(getattr(provider, "inner", provider), MockProvider):
        raise RuntimeError(
            "llm_judge requires a real API key (AnthropicProvider); "
            "it has no meaning under --mock."
        )

    judge_prompt = (
        "You are grading a candidate answer against a reference answer.\n"
        f"Reference answer: {case.expected}\n"
        f"Candidate answer: {output}\n"
        "Rate how well the candidate matches the reference on a 0.0-1.0 scale. "
        "Reply with only the number."
    )
    from tokenpilot.models import DEFAULT_JUDGE_MODEL

    judge_model = case.scorer_args.get("judge_model", DEFAULT_JUDGE_MODEL)
    completion = provider.complete(judge_model, judge_prompt)
    match = re.search(r"\d+(\.\d+)?", completion.text)
    if not match:
        return 0.0
    return max(0.0, min(1.0, float(match.group())))


SCORERS = {
    "exact_match": exact_match,
    "keyword_overlap": keyword_overlap,
    "numeric_tolerance": numeric_tolerance,
    "regex": regex,
    "valid_json": valid_json,
    "llm_judge": llm_judge,
}


def score(output: str, case, provider=None) -> float:
    fn = SCORERS.get(case.scorer)
    if fn is None:
        raise ValueError(f"Unknown scorer: {case.scorer!r}")
    if case.scorer == "llm_judge":
        return fn(output, case, provider=provider)
    return fn(output, case)
