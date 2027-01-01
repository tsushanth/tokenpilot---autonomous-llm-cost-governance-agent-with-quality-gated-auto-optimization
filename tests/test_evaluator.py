import json

import pytest

from tokenpilot import cli
from tokenpilot.models import EvalCase
from tokenpilot.providers import MockProvider
from tokenpilot.evaluator import run_eval_set
from tokenpilot.scoring import exact_match, keyword_overlap, numeric_tolerance, llm_judge, score


def test_exact_match():
    case = EvalCase(id="c1", input="x", scorer="exact_match", expected="Paris")
    assert exact_match("Paris", case) == 1.0
    assert exact_match("paris ", case) == 1.0  # case/whitespace insensitive
    assert exact_match("London", case) == 0.0


def test_keyword_overlap():
    case = EvalCase(id="c1", input="x", scorer="keyword_overlap", expected=["reset", "email", "link"])
    assert keyword_overlap("Reset your password via the emailed link.", case) == 1.0
    assert keyword_overlap("Reset your password.", case) == pytest.approx(1 / 3)
    assert keyword_overlap("No idea.", case) == 0.0


def test_numeric_tolerance():
    case = EvalCase(id="c1", input="x", scorer="numeric_tolerance", expected=42, scorer_args={"tolerance": 1})
    assert numeric_tolerance("The answer is 42.5", case) == 1.0
    assert numeric_tolerance("The answer is 50", case) == 0.0
    assert numeric_tolerance("no number here", case) == 0.0


@pytest.mark.parametrize("output, expected", [
    ("The total is $1,200", 1200),
    ("The total is $1,200.50", 1200.5),
    ("1,234,567.50", 1234567.5),
    ("Change: -1,200", -1200),
    ("1200 units", 1200),
    ("-3.5", -3.5),
    ("1,200, then 5", 1200),
    ("1, 2, 3", 1),
    ("1,2,3", 1),
    ("1,2000", 1),  # not a valid group of three digits
])
def test_numeric_tolerance_thousands_separators(output, expected):
    case = EvalCase(id="c1", input="x", scorer="numeric_tolerance", expected=expected)
    assert numeric_tolerance(output, case) == 1.0


def test_regex():
    case = EvalCase(id="c1", input="x", scorer="regex", expected=r"ORD-\d{4}")
    assert score("Your order is ORD-1234.", case) == 1.0
    assert score("Your order is ORD-12.", case) == 0.0


def test_valid_json_without_keys():
    case = EvalCase(id="c1", input="x", scorer="valid_json", expected=None)
    assert score(' {"a": 1}\n', case) == 1.0
    assert score("[1, 2]", case) == 1.0
    assert score('{"a": 1', case) == 0.0
    assert score('Here you go: {"a": 1}', case) == 0.0
    assert score('```json\n{"a": 1}\n```', case) == 0.0
    assert score("", case) == 0.0


def test_valid_json_with_expected_keys():
    case = EvalCase(id="c1", input="x", scorer="valid_json", expected=["id", "total"])
    assert score('{"id": 1, "total": null}', case) == 1.0
    assert score('{"id": 1}', case) == 0.5
    assert score('["id", "total"]', case) == 0.0  # not an object


@pytest.mark.parametrize("pattern", ["(unclosed", None, ["a"]])
def test_bad_regex_pattern_exits_2_before_provider(pattern, capsys, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("provider should not be constructed for an invalid task")

    monkeypatch.setattr(cli, "MockProvider", fail)
    monkeypatch.setattr(cli, "AnthropicProvider", fail)
    path = tmp_path / "task.json"
    path.write_text(json.dumps({
        "name": "t",
        "baseline_model": "claude-opus-5",
        "prompt_template": "{input}",
        "quality_tolerance": 0.1,
        "eval_cases": [{"id": "bad_case", "input": "x", "scorer": "regex", "expected": pattern}],
    }))

    assert cli.main(["run", str(path), "--mock", "--runs-dir", str(tmp_path / "runs")]) == 2
    err = capsys.readouterr().err
    assert "'bad_case'" in err
    assert "regex" in err
    assert "Traceback" not in err


def test_llm_judge_rejects_mock_provider():
    case = EvalCase(id="c1", input="x", scorer="llm_judge", expected="Paris")
    with pytest.raises(RuntimeError):
        llm_judge("Paris", case, provider=MockProvider([]))


def test_run_eval_set_aggregates_score_and_cost():
    cases = [
        EvalCase(
            id="c1",
            input="What city is the capital of France?",
            scorer="keyword_overlap",
            expected=["paris"],
            mock_baseline="Paris is the capital.",
            mock_candidate="Paris.",
        ),
        EvalCase(
            id="c2",
            input="What city is the capital of Japan?",
            scorer="keyword_overlap",
            expected=["tokyo"],
            mock_baseline="Tokyo is the capital.",
            mock_candidate="I'm not sure.",
        ),
    ]
    provider = MockProvider(cases)

    baseline = run_eval_set(provider, "claude-opus-5", "{input}", cases)
    candidate = run_eval_set(provider, "claude-haiku-4-5-20251001", "{input}", cases)

    assert baseline.avg_quality == 1.0
    assert candidate.avg_quality == 0.5
    assert baseline.total_cost > 0
    assert candidate.total_cost > 0
    # cheap tier must actually be cheaper for the same workload
    assert candidate.total_cost < baseline.total_cost


def test_run_eval_set_concurrency_preserves_results_and_order():
    cases = [
        EvalCase(
            id=f"c{i}",
            input=f"Question number {i}?",
            scorer="keyword_overlap",
            expected=[f"answer{i}"],
            mock_baseline=f"answer{i} " + "word " * i,
            mock_candidate="unsure" if i % 3 else f"answer{i}",
        )
        for i in range(10)
    ]
    provider = MockProvider(cases)

    for model in ("claude-opus-5", "claude-haiku-4-5-20251001"):
        serial = run_eval_set(provider, model, "{input}", cases)
        parallel = run_eval_set(provider, model, "{input}", cases, concurrency=4)
        assert parallel == serial
        assert [r.case_id for r in parallel.case_results] == [c.id for c in cases]
