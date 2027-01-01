"""Flat-JSON persistence: task definitions on disk, and run history under
./runs/. No database -- this is a single-user local CLI."""

import json
import re
import string
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from tokenpilot.models import Task
from tokenpilot.optimizer import compress_prompt
from tokenpilot.providers import PRICE_TABLE
from tokenpilot.scoring import SCORERS

DEFAULT_RUNS_DIR = Path("runs")


def load_task(path) -> Task:
    with open(path) as f:
        return Task.from_dict(json.load(f))


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scorer_problems(case, mock: bool) -> list:
    """Problems with one case's scorer settings, each naming the case id."""
    problems = []
    if case.scorer == "numeric_tolerance":
        try:
            float(case.expected)
        except (TypeError, ValueError, OverflowError):
            problems.append(
                f"eval case {case.id!r}: numeric_tolerance needs a numeric expected value, "
                f"got {case.expected!r}"
            )
        if not isinstance(case.scorer_args, dict):
            problems.append(
                f"eval case {case.id!r}: scorer_args must be an object, got {case.scorer_args!r}"
            )
        else:
            tolerance = case.scorer_args.get("tolerance", 0)
            if not _is_number(tolerance) or not tolerance >= 0:
                problems.append(
                    f"eval case {case.id!r}: scorer_args tolerance must be a non-negative "
                    f"number, got {tolerance!r}"
                )
    elif case.scorer == "keyword_overlap":
        if not isinstance(case.expected, list) or not case.expected:
            problems.append(
                f"eval case {case.id!r}: keyword_overlap needs expected to be a non-empty "
                f'list of keywords, e.g. ["refund", "policy"], got {case.expected!r}'
            )
    elif case.scorer == "regex":
        if not isinstance(case.expected, str):
            problems.append(
                f"eval case {case.id!r}: regex 'expected' must be a string pattern, got {case.expected!r}"
            )
        else:
            try:
                re.compile(case.expected)
            except (re.error, OverflowError, RecursionError) as e:
                problems.append(f"eval case {case.id!r}: invalid regex {case.expected!r}: {e}")
    elif case.scorer == "llm_judge" and mock:
        problems.append(
            f"eval case {case.id!r}: llm_judge is not supported under --mock; "
            "run without --mock or use another scorer"
        )
    return problems


def validate_task(task: Task, mock: bool = False) -> list:
    """Return problems that would otherwise fail a run after provider calls began."""
    errors = []
    if task.baseline_model not in PRICE_TABLE:
        errors.append(
            f"unknown baseline_model {task.baseline_model!r}; "
            f"known models: {', '.join(sorted(PRICE_TABLE))}"
        )
    if task.judge_model not in PRICE_TABLE:
        errors.append(
            f"unknown judge_model {task.judge_model!r}; "
            f"known models: {', '.join(sorted(PRICE_TABLE))}"
        )
    if not task.eval_cases:
        errors.append("eval_cases is empty; add at least one eval case")
    for case in task.eval_cases:
        if case.scorer not in SCORERS:
            errors.append(
                f"eval case {case.id!r} uses unknown scorer {case.scorer!r}; "
                f"known scorers: {', '.join(sorted(SCORERS))}"
            )
        errors.extend(_scorer_problems(case, mock))
        if case.scorer == "llm_judge" and isinstance(case.scorer_args, dict):
            case_judge = case.scorer_args.get("judge_model", task.judge_model)
            # A case inheriting an unknown task.judge_model is already reported above.
            if case_judge not in PRICE_TABLE and case_judge != task.judge_model:
                errors.append(
                    f"eval case {case.id!r} uses unknown judge_model {case_judge!r}; "
                    f"known models: {', '.join(sorted(PRICE_TABLE))}"
                )
    tol = task.quality_tolerance
    if not _is_number(tol) or not 0 <= tol <= 1:
        errors.append(f"quality_tolerance must be a number between 0 and 1, got {tol!r}")
    drop = task.max_case_drop
    if drop is not None and (not _is_number(drop) or not 0 <= drop <= 1):
        errors.append(f"max_case_drop must be a number between 0 and 1, got {drop!r}")
    errors.extend(_validate_prompt_template(task.prompt_template))
    return errors


_BRACE_HINT = "escape literal braces as {{ and }}"


def _validate_prompt_template(template) -> list:
    if not isinstance(template, str):
        return [f"prompt_template must be a string, got {type(template).__name__}"]
    try:
        fields = [f for _, f, _, _ in string.Formatter().parse(template) if f is not None]
    except ValueError as e:
        return [f"prompt_template has malformed braces ({e}); {_BRACE_HINT}"]
    errors = []
    if "input" not in fields:
        errors.append(
            "prompt_template has no {input} placeholder, so every eval case would get "
            "the same prompt; add {input} where the case input should go"
        )
    for field in dict.fromkeys(f for f in fields if f != "input"):
        label = f"{{{field}}}" if field else "positional {}"
        errors.append(
            f"prompt_template has unexpected placeholder {label}; only {{input}} is "
            f"supported -- {_BRACE_HINT}"
        )
    if errors:
        return errors
    compressed = compress_prompt(template)
    for name, text in (("prompt_template", template), ("compressed prompt_template", compressed)):
        try:
            text.format(input="")
        except (KeyError, IndexError, ValueError, AttributeError) as e:
            errors.append(f"{name} fails to format ({type(e).__name__}: {e}); {_BRACE_HINT}")
    return errors


def save_run(task_name: str, record: dict, runs_dir: Path = DEFAULT_RUNS_DIR) -> tuple[str, Path]:
    task_dir = runs_dir / task_name
    task_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_id = f"{task_name}-{stamp}-{uuid.uuid4().hex[:8]}"
    path = task_dir / f"{run_id}.json"

    payload = {"run_id": run_id, "task_name": task_name, **record}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)

    return run_id, path


REQUIRED_RUN_FIELDS = ("run_id", "task_name", "decision")


def list_runs(task_name: str = None, runs_dir: Path = DEFAULT_RUNS_DIR, skipped: list = None) -> list:
    """Return run records. Unreadable or incomplete run files are left out;
    pass a list as `skipped` to collect their paths so callers can warn."""
    if not runs_dir.exists():
        return []

    task_dirs = [runs_dir / task_name] if task_name else sorted(runs_dir.iterdir())
    records = []
    for task_dir in task_dirs:
        if not task_dir.is_dir():
            continue
        for run_file in sorted(task_dir.glob("*.json")):
            try:
                with open(run_file) as f:
                    record = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                record = None
            if not isinstance(record, dict) or any(k not in record for k in REQUIRED_RUN_FIELDS):
                if skipped is not None:
                    skipped.append(run_file)
                continue
            records.append(record)
    return records


def load_run(run_id: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> dict:
    for run_file in runs_dir.glob(f"*/{run_id}.json"):
        with open(run_file) as f:
            return json.load(f)
    raise FileNotFoundError(f"No run found with id {run_id!r}")


def _json_default(obj):
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
