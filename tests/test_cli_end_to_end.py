import json
import shutil

import pytest

from tokenpilot import cli, store
from tokenpilot.cli import main
from tokenpilot.models import EvalCase, Task
from tokenpilot.providers import PRICES_AS_OF, AnthropicProvider, ProviderError, compute_cost, model_tier


def _write_task(tmp_path, **overrides):
    with open("examples/support_bot_task.json") as f:
        task = json.load(f)
    task.update(overrides)
    for key in [k for k, v in overrides.items() if v is None]:
        del task[key]
    path = tmp_path / "task.json"
    path.write_text(json.dumps(task))
    return str(path)


SMALL_SET_WARNING = "Warning: only "


def _errors(err):
    # The example tasks are below MIN_RECOMMENDED_CASES; drop that warning.
    return "".join(line for line in err.splitlines(keepends=True) if not line.startswith(SMALL_SET_WARNING))


def _cases(n):
    with open("examples/support_bot_task.json") as f:
        cases = json.load(f)["eval_cases"]
    return [dict(cases[i % len(cases)], id=f"case-{i}") for i in range(n)]


def test_small_eval_set_warns_once_and_flags_json(capsys, tmp_path):
    path = _write_task(tmp_path, eval_cases=_cases(cli.MIN_RECOMMENDED_CASES - 1))

    exit_code = main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs"), "--json"])
    captured = capsys.readouterr()

    assert captured.err.count(SMALL_SET_WARNING) == 1
    assert "noisy" in captured.err
    assert len(captured.out.strip().splitlines()) == 1
    summary = json.loads(captured.out)
    assert summary["small_eval_set"] is True
    assert exit_code == (0 if summary["ship"] else 1)


def test_large_eval_set_does_not_warn(capsys, tmp_path):
    path = _write_task(tmp_path, eval_cases=_cases(cli.MIN_RECOMMENDED_CASES))

    exit_code = main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs"), "--json"])
    captured = capsys.readouterr()

    assert SMALL_SET_WARNING not in captured.err
    summary = json.loads(captured.out)
    assert summary["small_eval_set"] is False
    assert exit_code == (0 if summary["ship"] else 1)


@pytest.fixture
def no_providers(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("provider should not be constructed for an invalid task")

    monkeypatch.setattr(cli, "MockProvider", fail)
    monkeypatch.setattr(cli, "AnthropicProvider", fail)


def test_unknown_baseline_model_exits_2(capsys, tmp_path, no_providers):
    path = _write_task(tmp_path, baseline_model="gpt-nope")

    exit_code = main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs")])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert "gpt-nope" in err
    assert "claude-opus-5" in err


def test_unknown_scorer_exits_2(capsys, tmp_path, no_providers):
    with open("examples/support_bot_task.json") as f:
        cases = json.load(f)["eval_cases"]
    cases[0]["scorer"] = "vibes"
    path = _write_task(tmp_path, eval_cases=cases)

    exit_code = main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs")])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert "'vibes'" in err
    assert "exact_match" in err


def test_unknown_judge_model_exits_2(capsys, tmp_path, no_providers):
    path = _write_task(tmp_path, judge_model="gpt-judge")

    exit_code = main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs")])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert "unknown judge_model 'gpt-judge'" in err
    assert "claude-sonnet-5" in err


def test_unknown_case_judge_model_exits_2(capsys, tmp_path, no_providers):
    with open("examples/support_bot_task.json") as f:
        cases = json.load(f)["eval_cases"]
    cases[0]["scorer"] = "llm_judge"
    cases[0]["scorer_args"] = {"judge_model": "claude-opsu-5"}
    path = _write_task(tmp_path, eval_cases=cases)

    exit_code = main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs")])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert f"eval case {cases[0]['id']!r} uses unknown judge_model 'claude-opsu-5'" in err
    assert "claude-sonnet-5" in err
    assert "Traceback" not in err


def _judge_task(**extra):
    from tokenpilot.models import Task

    case = {"id": "c1", "input": "x", "scorer": "llm_judge", "expected": "Paris"}
    return Task.from_dict({"name": "t", "baseline_model": "claude-opus-5", "prompt_template": "{input}",
                           "quality_tolerance": 0.1, "eval_cases": [case], **extra})


@pytest.mark.parametrize("extra, expected_model", [
    ({"judge_model": "claude-sonnet-5"}, "claude-sonnet-5"),
    ({}, "claude-opus-5"),
])
def test_llm_judge_uses_task_judge_model(extra, expected_model):
    from tokenpilot.providers import Completion, MeteredProvider, compute_cost
    from tokenpilot.scoring import score
    from tokenpilot.store import validate_task

    calls = []

    class FakeReal:
        def complete(self, model, prompt):
            calls.append(model)
            return Completion(text="0.8", input_tokens=100, output_tokens=2)

    task = _judge_task(**extra)
    assert validate_task(task) == []
    metered = MeteredProvider(FakeReal())
    assert score("Paris", task.eval_cases[0], provider=metered) == 0.8
    assert calls == [expected_model]
    assert metered.spent_usd == pytest.approx(compute_cost(expected_model, 100, 2))


def test_missing_field_names_the_field(capsys, tmp_path, no_providers):
    path = _write_task(tmp_path, prompt_template=None)

    exit_code = main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs")])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert "'prompt_template'" in err
    assert "Traceback" not in err


def _run_invalid(capsys, tmp_path, **overrides):
    path = _write_task(tmp_path, **overrides)
    exit_code = main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs")])
    err = capsys.readouterr().err
    assert exit_code == 2
    assert "Traceback" not in err
    assert not (tmp_path / "runs").exists()
    return err


def test_template_without_input_exits_2(capsys, tmp_path, no_providers):
    err = _run_invalid(capsys, tmp_path, prompt_template="Answer the customer politely.")
    assert "no {input} placeholder" in err


def test_template_with_unescaped_braces_suggests_doubling(capsys, tmp_path, no_providers):
    err = _run_invalid(capsys, tmp_path, prompt_template='Reply as JSON like {"a": 1}: {input}')
    assert 'unexpected placeholder {"a"}' in err
    assert "{{ and }}" in err


def test_template_with_positional_field_is_rejected(capsys, tmp_path, no_providers):
    err = _run_invalid(capsys, tmp_path, prompt_template="{} then {input}")
    assert "positional {}" in err


def test_template_with_malformed_brace_is_rejected(capsys, tmp_path, no_providers):
    err = _run_invalid(capsys, tmp_path, prompt_template="Answer {input} }")
    assert "malformed braces" in err
    assert "{{ and }}" in err


def test_escaped_braces_in_template_are_accepted():
    from tokenpilot import store

    task = store.load_task("examples/support_bot_task.json")
    task.prompt_template = 'Reply as JSON like {{"a": 1}}: {input}'
    assert store.validate_task(task) == []


@pytest.mark.parametrize("bad", [-1, -0.1, "x", "0.5", 1.5, True])
def test_bad_max_case_drop_exits_2(capsys, tmp_path, no_providers, bad):
    err = _run_invalid(capsys, tmp_path, max_case_drop=bad)
    assert "max_case_drop must be a number between 0 and 1" in err


@pytest.mark.parametrize("example", ["support_bot_task.json", "refund_bot_task.json"])
def test_example_tasks_validate(example):
    from tokenpilot import store

    assert store.validate_task(store.load_task(f"examples/{example}")) == []


@pytest.mark.parametrize("settings, message", [
    ({"scorer": "numeric_tolerance", "expected": "forty"}, "numeric expected value"),
    ({"scorer": "numeric_tolerance", "expected": None}, "numeric expected value"),
    ({"scorer": "numeric_tolerance", "expected": 4, "scorer_args": {"tolerance": "1"}}, "tolerance must be"),
    ({"scorer": "numeric_tolerance", "expected": 4, "scorer_args": {"tolerance": -1}}, "tolerance must be"),
    ({"scorer": "numeric_tolerance", "expected": 4, "scorer_args": None}, "scorer_args must be"),
    ({"scorer": "keyword_overlap", "expected": "refund"}, "non-empty list"),
    ({"scorer": "keyword_overlap", "expected": []}, "non-empty list"),
    ({"scorer": "llm_judge", "expected": "Paris"}, "not supported under --mock"),
])
def test_invalid_scorer_settings_exit_2(capsys, tmp_path, no_providers, settings, message):
    cases = _cases(2)
    cases[1].update(settings)
    path = _write_task(tmp_path, eval_cases=cases)

    assert main(["run", path, "--mock", "--runs-dir", str(tmp_path / "runs")]) == 2
    err = capsys.readouterr().err
    assert "'case-1'" in err
    assert "'case-0'" not in err
    assert message in err


def test_valid_scorer_settings_pass_validation():
    cases = [
        EvalCase(id="n", input="x", scorer="numeric_tolerance", expected="42", scorer_args={"tolerance": 0.5}),
        EvalCase(id="j", input="x", scorer="llm_judge", expected="Paris"),
    ]
    for drop in (None, 0, 1):
        assert store.validate_task(Task("t", "claude-opus-5", "{input}", 0.1, cases, max_case_drop=drop)) == []


@pytest.fixture
def runs_dir(tmp_path):
    d = tmp_path / "runs"
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_support_bot_ships(capsys, runs_dir):
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "SHIP" in out
    assert "REJECT" not in out


def test_refund_bot_escalates_past_rejected_cheap_tier(capsys, runs_dir):
    exit_code = main(["run", "examples/refund_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "-> REJECT" in out
    assert "Gate: SHIP" in out
    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert record["candidate"]["model"] == "claude-sonnet-5"


@pytest.mark.parametrize("model, input_price, output_price", [
    ("claude-opus-5", 5.00, 25.00),
    ("claude-sonnet-5", 2.00, 10.00),
    ("claude-haiku-4-5-20251001", 1.00, 5.00),
])
def test_compute_cost_uses_published_prices(model, input_price, output_price):
    assert compute_cost(model, 1_000_000, 0) == pytest.approx(input_price)
    assert compute_cost(model, 0, 1_000_000) == pytest.approx(output_price)
    assert compute_cost(model, 1_000_000, 1_000_000) == pytest.approx(input_price + output_price)


@pytest.mark.parametrize("json_mode", [False, True])
def test_price_date_reported_and_saved(capsys, runs_dir, json_mode):
    args = ["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)]
    main(args + (["--json"] if json_mode else []))
    out = capsys.readouterr().out

    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert record["prices_as_of"] == PRICES_AS_OF
    if json_mode:
        assert json.loads(out)["prices_as_of"] == record["prices_as_of"]
    else:
        assert f"Prices as of {record['prices_as_of']}\n" in out


def test_run_is_persisted_and_listable(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    capsys.readouterr()

    exit_code = main(["list-runs", "support_bot", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "support_bot" in out
    assert "SHIP" in out


def test_list_runs_skips_corrupt_file(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    capsys.readouterr()
    (valid_file,) = (runs_dir / "support_bot").glob("*.json")
    run_id = valid_file.stem
    corrupt = runs_dir / "support_bot" / "support_bot-corrupt.json"
    corrupt.write_text('{"run_id": "trunc')

    exit_code = main(["list-runs", "--runs-dir", str(runs_dir)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert run_id in captured.out
    assert f"Warning: skipped unreadable run file {corrupt}" in captured.err
    assert "Traceback" not in captured.err

    assert main(["show-run", run_id, "--runs-dir", str(runs_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == run_id


def test_list_runs_shows_candidate_model(capsys, runs_dir):
    from tokenpilot import store

    decision = {"ship": True, "savings_pct": 50.0}
    store.save_run("bot", {"candidate": {"model": "claude-haiku-4-5"}, "decision": decision}, runs_dir=runs_dir)
    store.save_run("bot", {"candidate": {"model": "claude-sonnet-4-5"}, "decision": decision}, runs_dir=runs_dir)
    legacy_id, _ = store.save_run("bot", {"decision": {"ship": False, "savings_pct": 0.0}}, runs_dir=runs_dir)

    exit_code = main(["list-runs", "--runs-dir", str(runs_dir)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "candidate" in captured.out.splitlines()[0]
    assert "claude-haiku-4-5" in captured.out
    assert "claude-sonnet-4-5" in captured.out
    (legacy_line,) = [line for line in captured.out.splitlines() if legacy_id in line]
    assert legacy_line.split()[2] == "-"
    assert "Traceback" not in captured.err


def test_provider_error_exits_2_without_saving(capsys, runs_dir, monkeypatch):
    class FailingProvider:
        def __init__(self, eval_cases):
            pass

        def complete(self, model, prompt):
            raise ProviderError(f"{model}: RateLimitError: slow down")

    monkeypatch.setattr(cli, "MockProvider", FailingProvider)
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert _errors(err).startswith("Error: provider call failed:")
    assert _errors(err).count("\n") == 1
    assert not runs_dir.exists() or not any(runs_dir.iterdir())


def test_monthly_projection_printed_and_saved(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
          "--monthly-calls", "100000"])
    out = capsys.readouterr().out

    assert "Projected monthly (estimate from eval-set average, 100,000 calls):" in out
    assert "monthly savings" in out
    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert record["projection"]["monthly_calls"] == 100000


def test_no_projection_without_flag(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out

    assert "Projected" not in out
    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert "projection" not in record


def test_json_summary_ship(capsys, runs_dir):
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--json", "--monthly-calls", "1000"])
    out = capsys.readouterr().out

    summary = json.loads(out)
    assert exit_code == 0
    assert summary["ship"] is True
    assert summary["task_name"] == "support_bot"
    assert summary["projection"]["monthly_calls"] == 1000
    saved = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert summary["run_id"] == saved["run_id"]
    assert summary["savings"] == saved["decision"]["savings"]
    assert summary["attempts"] == saved["attempts"]


def _saved_input_tokens(runs_dir):
    saved = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    return tuple(sum(r["input_tokens"] for r in saved[k]["case_results"]) for k in ("baseline", "candidate"))


def test_input_token_reduction_in_text_report(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out

    b, c = _saved_input_tokens(runs_dir)
    assert c < b  # mock counts words, so prompt compression shows up
    pct = (b - c) / b * 100
    assert (f"Input tokens (as reported by provider): baseline {b:,}, "
            f"candidate {c:,} ({pct:.1f}% reduction)") in out


def test_input_token_totals_in_json_summary(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir), "--json"])
    summary = json.loads(capsys.readouterr().out)

    b, c = _saved_input_tokens(runs_dir)
    assert summary["input_tokens"] == {"baseline": b, "candidate": c, "reduction_pct": pytest.approx((b - c) / b * 100)}


def test_json_summary_exit_code_matches_text_mode(capsys, runs_dir):
    for path in ["examples/support_bot_task.json", "examples/refund_bot_task.json"]:
        text_code = main(["run", path, "--mock", "--runs-dir", str(runs_dir)])
        text_out = capsys.readouterr().out
        assert "Saved run" in text_out
        json_code = main(["run", path, "--mock", "--runs-dir", str(runs_dir), "--json"])
        summary = json.loads(capsys.readouterr().out)
        assert json_code == text_code
        assert summary["ship"] == (text_code == 0)
        assert "projection" not in summary


def test_json_stdout_is_only_the_summary_with_all_options(capsys, runs_dir):
    # Every human-readable line must stay off stdout so CI can json.loads it.
    exit_code = main(["run", "examples/refund_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--json", "--monthly-calls", "1000", "--max-spend", "100", "--concurrency", "2"])
    captured = capsys.readouterr()

    assert len(captured.out.strip().splitlines()) == 1
    summary = json.loads(captured.out)
    assert exit_code == (0 if summary["ship"] else 1)
    assert summary["spent_usd"] > 0


def test_write_config_on_ship(capsys, runs_dir, tmp_path):
    out_path = tmp_path / "out.json"
    out_path.write_text("stale")  # existing file is overwritten
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--write-config", str(out_path)])

    assert exit_code == 0
    assert f"Wrote deploy config -> {out_path}" in capsys.readouterr().out
    config = json.loads(out_path.read_text())
    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert config == {
        "task_name": "support_bot",
        "model": record["candidate"]["model"],
        "prompt_template": record["candidate"]["prompt_template"],
        "run_id": record["run_id"],
        "savings_pct": record["decision"]["savings_pct"],
        "quality_drop": record["decision"]["quality_drop"],
    }


def test_write_config_json_mode_prints_one_object(capsys, runs_dir, tmp_path):
    out_path = tmp_path / "out.json"
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--json", "--write-config", str(out_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert len(captured.out.strip().splitlines()) == 1
    summary = json.loads(captured.out)
    assert summary["config_written"] == str(out_path)
    assert json.loads(out_path.read_text())["run_id"] == summary["run_id"]


def _rejecting_task(tmp_path):
    # Mid-tier baseline leaves only the cheap tier as a candidate; make it fail.
    with open("examples/support_bot_task.json") as f:
        cases = json.load(f)["eval_cases"]
    for case in cases:
        case["mock_candidate"] = "Sorry, I can't help."
    return _write_task(tmp_path, eval_cases=cases, baseline_model="claude-sonnet-5", quality_tolerance=0.0)


@pytest.mark.parametrize("json_mode", [False, True])
def test_write_config_not_created_on_reject(capsys, runs_dir, tmp_path, json_mode):
    out_path = tmp_path / "out.json"
    args = ["run", _rejecting_task(tmp_path), "--mock", "--runs-dir", str(runs_dir),
            "--write-config", str(out_path)]
    exit_code = main(args + (["--json"] if json_mode else []))
    out = capsys.readouterr().out

    assert exit_code == 1
    assert not out_path.exists()
    if json_mode:
        assert len(out.strip().splitlines()) == 1
        assert json.loads(out)["config_written"] is None
    else:
        assert "no deploy config written" in out


def test_no_config_key_without_write_config(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir), "--json"])
    assert "config_written" not in json.loads(capsys.readouterr().out)


def test_json_budget_exceeded_keeps_stdout_empty(capsys, runs_dir):
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--json", "--max-spend", "0.0000001"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert _errors(captured.err).startswith("Error: budget exceeded:")


def test_json_provider_failure_keeps_stdout_empty(capsys, runs_dir, monkeypatch):
    class FailingProvider:
        def __init__(self, *args, **kwargs):
            pass

        def complete(self, model, prompt):
            raise ProviderError(f"{model}: RateLimitError: slow down")

    monkeypatch.setattr(cli, "MockProvider", FailingProvider)
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir), "--json"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert _errors(captured.err).startswith("Error: provider call failed:")


def test_json_summary_lists_regressions(capsys, tmp_path):
    with open("examples/support_bot_task.json") as f:
        cases = json.load(f)["eval_cases"]
    cases[0]["mock_candidate"] = "Sorry, I can't help."
    path = _write_task(tmp_path, eval_cases=cases, quality_tolerance=1.0, max_case_drop=None)
    runs = tmp_path / "runs"

    main(["run", path, "--mock", "--runs-dir", str(runs), "--json"])
    summary = json.loads(capsys.readouterr().out)

    record = json.loads(next(runs.glob("*/*.json")).read_text())
    assert summary["regressions"] == record["regressions"]
    assert summary["regressions"][0]["case_id"] == cases[0]["id"]


def test_regressed_case_printed_and_saved(capsys, tmp_path):
    with open("examples/support_bot_task.json") as f:
        cases = json.load(f)["eval_cases"]
    cases[0]["mock_candidate"] = "Sorry, I can't help."
    # Relax the average tolerance and drop any per-case limit so the cheap
    # tier ships; escalating to the mid tier would leave no regressions.
    path = _write_task(tmp_path, eval_cases=cases, quality_tolerance=1.0, max_case_drop=None)
    runs = tmp_path / "runs"

    main(["run", path, "--mock", "--runs-dir", str(runs)])
    out = capsys.readouterr().out

    record = json.loads(next(runs.glob("*/*.json")).read_text())
    assert record["attempts"][0]["ship"] is True
    assert record["regressions"], "expected the cheap-tier candidate to regress a case"
    top = record["regressions"][0]
    assert top["case_id"] == cases[0]["id"]
    assert "Regressed cases" in out
    assert f"{top['baseline_score']:.3f}" in out
    assert f"{top['candidate_score']:.3f}" in out


def test_no_regression_message(capsys, runs_dir):
    # refund_bot escalates to the mid tier, whose mock answers match baseline
    main(["run", "examples/refund_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out

    assert "No case regressed" in out
    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert record["regressions"] == []


def test_total_spend_printed_and_saved(capsys, runs_dir):
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "Total API spend this run: $" in out
    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert record["spent_usd"] > 0
    scored = record["baseline"]["total_cost"] + record["candidate"]["total_cost"]
    assert record["spent_usd"] >= scored - 1e-12


def test_max_spend_exceeded_exits_2_without_saving(capsys, runs_dir):
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--max-spend", "0.0000001"])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert _errors(err).startswith("Error: budget exceeded:")
    assert "Traceback" not in err
    assert not runs_dir.exists() or not any(runs_dir.iterdir())


@pytest.mark.parametrize("concurrency", ["1", "2", "4"])
def test_max_spend_exceeded_with_concurrency_exits_2_without_saving(capsys, runs_dir, concurrency):
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--max-spend", "0.0000001", "--concurrency", concurrency])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert _errors(err).startswith("Error: budget exceeded:")
    assert "Traceback" not in err
    assert not runs_dir.exists() or not any(runs_dir.iterdir())


@pytest.mark.parametrize("concurrency", [1, 4])
def test_budget_exceeded_on_judge_call_propagates_from_run_eval_set(concurrency):
    from tokenpilot.evaluator import run_eval_set
    from tokenpilot.models import EvalCase
    from tokenpilot.providers import CHEAP_MODEL, BudgetExceeded, Completion, MeteredProvider, compute_cost

    class FakeReal:
        def complete(self, model, prompt):
            return Completion(text="0.9", input_tokens=100, output_tokens=2)

    # Cap is below a single (opus) judge call, so the budget trips inside
    # llm_judge; it must not be swallowed as a per-case score or failure.
    cases = [EvalCase(id=f"c{i}", input="x", scorer="llm_judge", expected="y") for i in range(8)]
    metered = MeteredProvider(FakeReal(), max_spend=compute_cost("claude-opus-5", 100, 2) / 2)

    with pytest.raises(BudgetExceeded):
        run_eval_set(metered, CHEAP_MODEL, "{input}", cases, concurrency=concurrency)


def test_generous_max_spend_does_not_change_outcome(capsys, runs_dir):
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--max-spend", "100"])

    assert exit_code == 0
    assert "Gate: SHIP" in capsys.readouterr().out


def test_metered_provider_counts_judge_calls():
    from tokenpilot.models import EvalCase
    from tokenpilot.providers import Completion, MeteredProvider, compute_cost
    from tokenpilot.scoring import llm_judge

    class FakeReal:
        def complete(self, model, prompt):
            return Completion(text="0.9", input_tokens=100, output_tokens=2)

    metered = MeteredProvider(FakeReal())
    case = EvalCase(id="c1", input="x", scorer="llm_judge", expected="Paris")
    assert llm_judge("Paris", case, provider=metered) == 0.9
    assert metered.spent_usd == pytest.approx(compute_cost("claude-opus-5", 100, 2))


def _run_and_load(capsys, runs_dir, *extra):
    exit_code = main(["run", "examples/refund_bot_task.json", "--mock", "--runs-dir", str(runs_dir), *extra])
    out = capsys.readouterr().out
    (path,) = runs_dir.glob("*/*.json")
    record = json.loads(path.read_text())
    record.pop("run_id")
    report = out.split("\nSaved run")[0]
    return exit_code, report, record


def test_concurrency_matches_default_run(capsys, tmp_path):
    default = _run_and_load(capsys, tmp_path / "serial")
    parallel = _run_and_load(capsys, tmp_path / "parallel", "--concurrency", "4")

    assert parallel == default


def test_provider_error_with_concurrency_exits_2(capsys, runs_dir, monkeypatch):
    class FailingProvider:
        def __init__(self, eval_cases):
            pass

        def complete(self, model, prompt):
            raise ProviderError(f"{model}: RateLimitError: slow down")

    monkeypatch.setattr(cli, "MockProvider", FailingProvider)
    exit_code = main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
                      "--concurrency", "4"])

    err = capsys.readouterr().err
    assert exit_code == 2
    assert _errors(err).startswith("Error: provider call failed:")
    assert _errors(err).count("\n") == 1


def test_concurrency_zero_rejected(capsys, runs_dir, no_providers):
    with pytest.raises(SystemExit) as exc:
        main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir),
              "--concurrency", "0"])

    assert exc.value.code == 2
    assert "--concurrency" in capsys.readouterr().err


def _truncating_mock(monkeypatch):
    """MockProvider whose cheap-tier (candidate) completions are all cut off."""
    real_mock = cli.MockProvider

    class TruncatingProvider(real_mock):
        def complete(self, model, prompt):
            completion = super().complete(model, prompt)
            completion.truncated = model_tier(model) == "cheap"
            return completion

    monkeypatch.setattr(cli, "MockProvider", TruncatingProvider)


def test_truncated_outputs_warn_in_text_report(capsys, runs_dir, monkeypatch):
    _truncating_mock(monkeypatch)
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out

    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    n = len(record["candidate"]["case_results"])
    assert f"Warning: outputs cut off at max_tokens -- baseline 0/{n} cases, candidate {n}/{n} cases" in out
    assert record["truncated_cases"] == {"baseline": 0, "candidate": n}
    assert all(r["truncated"] for r in record["candidate"]["case_results"])


def test_truncated_cases_in_json_summary(capsys, runs_dir, monkeypatch):
    _truncating_mock(monkeypatch)
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir), "--json"])
    out = capsys.readouterr().out

    assert len(out.strip().splitlines()) == 1
    summary = json.loads(out)
    assert summary["truncated_cases"]["baseline"] == 0
    assert summary["truncated_cases"]["candidate"] > 0


def test_mock_run_has_no_truncation_warning(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out

    assert "cut off" not in out
    record = json.loads(next(runs_dir.glob("*/*.json")).read_text())
    assert record["truncated_cases"] == {"baseline": 0, "candidate": 0}


def test_list_and_show_run_load_old_records_without_truncated_field(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    path = next(runs_dir.glob("*/*.json"))
    record = json.loads(path.read_text())
    del record["truncated_cases"]
    for side in ("baseline", "candidate"):
        for r in record[side]["case_results"]:
            del r["truncated"]
    path.write_text(json.dumps(record))
    capsys.readouterr()

    assert main(["list-runs", "--runs-dir", str(runs_dir)]) == 0
    assert record["run_id"] in capsys.readouterr().out
    assert main(["show-run", record["run_id"], "--runs-dir", str(runs_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == record["run_id"]


class _FakeResponse:
    def __init__(self, stop_reason):
        self.stop_reason = stop_reason
        self.content = [type("Block", (), {"text": "partial"})()]
        self.usage = type("Usage", (), {"input_tokens": 3, "output_tokens": 1024})()


@pytest.mark.parametrize("stop_reason, expected", [("max_tokens", True), ("end_turn", False)])
def test_anthropic_provider_flags_max_tokens_stop(stop_reason, expected):
    provider = AnthropicProvider.__new__(AnthropicProvider)  # skip SDK construction
    provider._api_error = ProviderError
    provider.client = type("C", (), {})()
    provider.client.messages = type("M", (), {"create": lambda self, **kw: _FakeResponse(stop_reason)})()

    assert provider.complete("claude-opus-5", "hi").truncated is expected


def test_llm_judge_with_non_object_scorer_args_does_not_crash_loading():
    from tokenpilot.models import Task
    case = {"id": "c1", "input": "x", "scorer": "llm_judge", "expected": "Paris", "scorer_args": ["x"]}
    t = Task.from_dict({"name": "t", "baseline_model": "claude-opus-5", "prompt_template": "{input}",
                        "quality_tolerance": 0.1, "eval_cases": [case]})
    from tokenpilot.store import validate_task
    validate_task(t)  # must not raise
