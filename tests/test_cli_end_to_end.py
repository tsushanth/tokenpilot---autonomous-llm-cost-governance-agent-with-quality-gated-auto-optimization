import json
import shutil

import pytest

from tokenpilot import cli
from tokenpilot.cli import main
from tokenpilot.providers import ProviderError


def _write_task(tmp_path, **overrides):
    with open("examples/support_bot_task.json") as f:
        task = json.load(f)
    task.update(overrides)
    for key in [k for k, v in overrides.items() if v is None]:
        del task[key]
    path = tmp_path / "task.json"
    path.write_text(json.dumps(task))
    return str(path)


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


@pytest.mark.parametrize("bad", [-1, "x", 1.5, True])
def test_bad_max_case_drop_exits_2(capsys, tmp_path, no_providers, bad):
    err = _run_invalid(capsys, tmp_path, max_case_drop=bad)
    assert "max_case_drop must be a number between 0 and 1" in err


@pytest.mark.parametrize("example", ["support_bot_task.json", "refund_bot_task.json"])
def test_example_tasks_validate(example):
    from tokenpilot import store

    assert store.validate_task(store.load_task(f"examples/{example}")) == []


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


def test_run_is_persisted_and_listable(capsys, runs_dir):
    main(["run", "examples/support_bot_task.json", "--mock", "--runs-dir", str(runs_dir)])
    capsys.readouterr()

    exit_code = main(["list-runs", "support_bot", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "support_bot" in out
    assert "SHIP" in out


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
    assert err.startswith("Error: provider call failed:")
    assert err.count("\n") == 1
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
