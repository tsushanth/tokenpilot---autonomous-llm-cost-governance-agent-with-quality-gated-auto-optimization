import json

from tokenpilot import store
from tokenpilot.cli import main
from tokenpilot.models import Task
from tokenpilot.optimizer import compress_prompt, generate_candidate, generate_candidates
from tokenpilot.providers import CHEAP_MODEL, PRICE_TABLE


def _task(baseline_model):
    return Task(name="t", baseline_model=baseline_model, prompt_template="Please help: {input}",
                quality_tolerance=0.1, eval_cases=[])


def test_generate_candidates_opus_baseline_tries_haiku_then_sonnet():
    models = [c["model"] for c in generate_candidates(_task("claude-opus-5"))]
    assert models == [CHEAP_MODEL, "claude-sonnet-5"]


def test_generate_candidates_sonnet_baseline_tries_only_haiku():
    models = [c["model"] for c in generate_candidates(_task("claude-sonnet-5"))]
    assert models == [CHEAP_MODEL]


def test_escalates_to_mid_tier_when_cheap_tier_fails(capsys, tmp_path):
    # refund_bot's mock Haiku outputs fail the gate; MockProvider returns the
    # baseline outputs for the mid tier, so Sonnet passes on quality.
    exit_code = main(["run", "examples/refund_bot_task.json", "--mock", "--runs-dir", str(tmp_path)])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert f"Attempt: {CHEAP_MODEL}" in out and "-> REJECT" in out
    assert "Attempt: claude-sonnet-5" in out and "Gate: SHIP" in out
    (record,) = store.list_runs(runs_dir=tmp_path)
    assert record["candidate"]["model"] == "claude-sonnet-5"
    assert [(a["model"], a["ship"]) for a in record["attempts"]] == [
        (CHEAP_MODEL, False),
        ("claude-sonnet-5", True),
    ]


def test_rejects_when_no_cheaper_candidate_passes(capsys, tmp_path):
    with open("examples/refund_bot_task.json") as f:
        data = json.load(f)
    data["baseline_model"] = "claude-sonnet-5"
    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps(data))

    exit_code = main(["run", str(task_file), "--mock", "--runs-dir", str(tmp_path / "runs")])
    out = capsys.readouterr().out

    assert exit_code == 1
    assert "claude-sonnet-5 quality" not in out
    (record,) = store.list_runs(runs_dir=tmp_path / "runs")
    assert [a["model"] for a in record["attempts"]] == [CHEAP_MODEL]


def test_compress_prompt_shrinks_word_count():
    original = (
        "Please carefully and politely answer the customer's question "
        "in order to resolve their issue. Kindly be concise."
    )
    compressed = compress_prompt(original)
    assert len(compressed.split()) < len(original.split())


def test_compress_prompt_preserves_placeholder():
    original = "Please kindly answer the question: {input}"
    compressed = compress_prompt(original)
    assert "{input}" in compressed


def test_compress_prompt_keeps_fenced_block_identical():
    block = "```python\ndef f(x):\n    # just a very  simple case\n\n\n\n    return x\n```"
    assert compress_prompt(f"Please fix this:\n{block}\nKindly be  brief.") == (
        f"fix this:\n{block}\nbe brief."
    )


def test_compress_prompt_protects_rest_after_unclosed_fence():
    rest = "```\nif x:\n    just  do it"
    assert compress_prompt(f"Please fix:\n{rest}") == f"fix:\n{rest}"


def test_compress_prompt_fence_mentioned_in_prose_does_not_expose_code():
    block = "```python\nif x:\n    y  = 1  # just\n```"
    assert block in compress_prompt(f"Do not use ``` in the answer.\n{block}\nPlease go.")
    bare = block.replace("python", "")
    assert compress_prompt(f"Do not use ``` in the answer.\n{bare}\nPlease go  now.") == (
        f"Do not use ``` in the answer.\n{bare}\ngo now."
    )


def test_compress_prompt_keeps_block_opened_after_indent_list_or_quote_marker():
    for marker in ("  ", "- ", "1. ", "> "):
        block = f"{marker}```\n   y  = 1  # just\n   ```"
        assert compress_prompt(f"Please fix:\n{block}\nPlease go.") == f"fix:\n{block}\ngo."


def test_compress_prompt_keeps_inline_triple_backticks():
    assert compress_prompt("Just run ```a  `just` b``` and  please stop") == (
        "run ```a  `just` b``` and stop"
    )


def test_compress_prompt_preserves_unfenced_yaml_indentation():
    yaml = "  service:\n    ports:\n      - 80\n\tname: x"
    assert compress_prompt(yaml) == yaml
    assert compress_prompt("a:\n    please  use   b") == "a:\n    use b"


def test_compress_prompt_ordinary_prose():
    original = "\nPlease help the  user.  \n \n\n\nPlease be very\tbrief. \n"
    assert compress_prompt(original) == "help the user.\n\nbe brief."


def test_compress_prompt_bundled_examples_unchanged():
    expected = {
        "refund_bot": (
            "You are a refund policy assistant. determine the customer's exact refund "
            "eligibility, amount, and timeline to fully resolve their request. cite the "
            "specific policy.\n\nRequest: {input}"
        ),
        "support_bot": (
            "You are a helpful customer support assistant. answer the customer's question "
            "to resolve their issue. be concise.\n\nQuestion: {input}"
        ),
    }
    for name, prompt in expected.items():
        with open(f"examples/{name}_task.json") as f:
            assert compress_prompt(json.load(f)["prompt_template"]) == prompt


def test_generate_candidate_routes_to_cheap_tier():
    task = Task(
        name="t",
        baseline_model="claude-opus-5",
        prompt_template="Please kindly simply help the user in order to solve their problem.",
        quality_tolerance=0.1,
        eval_cases=[],
    )
    candidate = generate_candidate(task)

    assert candidate["model"] == CHEAP_MODEL
    assert candidate["model"] != task.baseline_model
    assert PRICE_TABLE[candidate["model"]]["tier"] == "cheap"
    assert len(candidate["prompt_template"].split()) < len(task.prompt_template.split())
