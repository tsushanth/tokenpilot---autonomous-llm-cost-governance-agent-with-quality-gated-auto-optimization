"""Flat-JSON persistence: task definitions on disk, and run history under
./runs/. No database -- this is a single-user local CLI."""

import json
import re
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from tokenpilot.models import Task
from tokenpilot.providers import PRICE_TABLE
from tokenpilot.scoring import SCORERS

DEFAULT_RUNS_DIR = Path("runs")


def load_task(path) -> Task:
    with open(path) as f:
        return Task.from_dict(json.load(f))


def validate_task(task: Task) -> list:
    """Return problems that would otherwise fail a run after provider calls began."""
    errors = []
    if task.baseline_model not in PRICE_TABLE:
        errors.append(
            f"unknown baseline_model {task.baseline_model!r}; "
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
        elif case.scorer == "regex":
            if not isinstance(case.expected, str):
                errors.append(
                    f"eval case {case.id!r}: regex 'expected' must be a string pattern, got {case.expected!r}"
                )
                continue
            try:
                re.compile(case.expected)
            except (re.error, OverflowError, RecursionError) as e:
                errors.append(f"eval case {case.id!r}: invalid regex {case.expected!r}: {e}")
    tol = task.quality_tolerance
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0 <= tol <= 1:
        errors.append(f"quality_tolerance must be a number between 0 and 1, got {tol!r}")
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
