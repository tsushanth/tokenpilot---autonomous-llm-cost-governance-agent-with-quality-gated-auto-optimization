"""argparse entrypoint: run, list-runs, show-run."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from tokenpilot import gate, optimizer, store
from tokenpilot.evaluator import run_eval_set
from tokenpilot.providers import (
    PRICES_AS_OF,
    AnthropicProvider,
    BudgetExceeded,
    MeteredProvider,
    MockProvider,
    ProviderError,
)

# Below this many eval cases, a single noisy output can swing the gate.
MIN_RECOMMENDED_CASES = 10


def cmd_run(args) -> int:
    try:
        task = store.load_task(args.task_file)
    except FileNotFoundError as e:
        print(f"Error: task file not found: {e.filename}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as e:
        print(f"Error: {args.task_file} is not valid JSON: {e}", file=sys.stderr)
        return 2
    except KeyError as e:
        print(f"Error: {args.task_file} is missing required field {e.args[0]!r}", file=sys.stderr)
        return 2

    problems = store.validate_task(task, mock=args.mock)
    if problems:
        print(f"Error: invalid task file {args.task_file}:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    small_eval_set = len(task.eval_cases) < MIN_RECOMMENDED_CASES
    if small_eval_set:
        print(
            f"Warning: only {len(task.eval_cases)} eval cases (recommended at least "
            f"{MIN_RECOMMENDED_CASES}); gate decisions on few cases are noisy.",
            file=sys.stderr,
        )

    if args.mock:
        provider = MockProvider(task.eval_cases)
    else:
        if not (args.api_key or os.environ.get("ANTHROPIC_API_KEY")):
            print(
                "Error: no Anthropic API key found. Set ANTHROPIC_API_KEY, pass "
                "--api-key, or use --mock.",
                file=sys.stderr,
            )
            return 1
        provider = AnthropicProvider(api_key=args.api_key)
    provider = MeteredProvider(provider, max_spend=args.max_spend)

    try:
        baseline = run_eval_set(provider, task.baseline_model, task.prompt_template, task.eval_cases,
                                concurrency=args.concurrency)
        # Cheap-first escalation: try each cheaper model in order, stop at the
        # first one the gate ships. If none ships, the last attempt is reported.
        specs = optimizer.generate_candidates(task) or [optimizer.generate_candidate(task)]
        attempts = []
        for spec in specs:
            candidate = run_eval_set(provider, spec["model"], spec["prompt_template"], task.eval_cases,
                                     concurrency=args.concurrency)
            decision = gate.decide(baseline, candidate, task.quality_tolerance, task.max_case_drop)
            if not args.json:
                print(f"Attempt: {candidate.model} quality={candidate.avg_quality:.3f} -> {'SHIP' if decision.ship else 'REJECT'}")
            attempts.append({"model": candidate.model, "avg_quality": candidate.avg_quality, "ship": decision.ship})
            if decision.ship:
                break
    except BudgetExceeded as e:
        print(f"Error: budget exceeded: {e}", file=sys.stderr)
        return 2
    except ProviderError as e:
        msg = " ".join(str(e).split())  # keep it to a single line
        print(f"Error: provider call failed: {msg}", file=sys.stderr)
        return 2

    regressed = gate.regressions(baseline, candidate)
    input_tokens = _input_token_totals(baseline, candidate)
    if not args.json:
        print()
        _print_report(task, baseline, candidate, decision, input_tokens)
        _print_regressions(regressed)

    truncated = {
        "baseline": sum(1 for r in baseline.case_results if r.truncated),
        "candidate": sum(1 for r in candidate.case_results if r.truncated),
    }
    if not args.json and (truncated["baseline"] or truncated["candidate"]):
        print(
            f"\nWarning: outputs cut off at max_tokens -- baseline "
            f"{truncated['baseline']}/{len(baseline.case_results)} cases, candidate "
            f"{truncated['candidate']}/{len(candidate.case_results)} cases; "
            "quality scores may be understated"
        )

    record = {
        "baseline": asdict(baseline),
        "candidate": asdict(candidate),
        "decision": asdict(decision),
        "attempts": attempts,
        "regressions": regressed,
        "truncated_cases": truncated,
        "spent_usd": provider.spent_usd,
        "prices_as_of": PRICES_AS_OF,
    }
    if args.monthly_calls is not None and task.eval_cases:
        projection = gate.project_monthly(decision, len(task.eval_cases), args.monthly_calls)
        if not args.json:
            _print_projection(projection)
        record["projection"] = projection

    if not args.json:
        print(f"\nTotal API spend this run: ${provider.spent_usd:.6f}")

    run_id, path = store.save_run(task.name, record, runs_dir=args.runs_dir)
    config_written = False
    if args.write_config is not None and decision.ship:
        deploy = {
            "task_name": task.name,
            "model": candidate.model,
            "prompt_template": candidate.prompt_template,
            "run_id": run_id,
            "savings_pct": decision.savings_pct,
            "quality_drop": decision.quality_drop,
        }
        try:
            args.write_config.write_text(json.dumps(deploy, indent=2) + "\n")
        except OSError as e:
            print(f"Error: could not write config to {args.write_config}: {e.strerror or e}", file=sys.stderr)
            return 2
        config_written = True
    if args.json:
        summary = {
            "run_id": run_id,
            "task_name": task.name,
            "ship": decision.ship,
            "reason": decision.reason,
            "baseline": {"model": baseline.model, "quality": baseline.avg_quality, "cost": baseline.total_cost},
            "candidate": {"model": candidate.model, "quality": candidate.avg_quality, "cost": candidate.total_cost},
            "savings": decision.savings,
            "savings_pct": decision.savings_pct,
            "attempts": attempts,
            "regressions": regressed,
            "truncated_cases": truncated,
            "input_tokens": input_tokens,
            "spent_usd": provider.spent_usd,
            "prices_as_of": PRICES_AS_OF,
            "small_eval_set": small_eval_set,
        }
        if args.write_config is not None:
            summary["config_written"] = str(args.write_config) if config_written else None
        if "projection" in record:
            summary["projection"] = record["projection"]
        print(json.dumps(summary, default=store._json_default))
    else:
        print(f"\nSaved run {run_id} -> {path}")
        if config_written:
            print(f"Wrote deploy config -> {args.write_config}")
        elif args.write_config is not None:
            print(f"Gate rejected: no deploy config written to {args.write_config}")

    return 0 if decision.ship else 1


def _input_token_totals(baseline, candidate) -> dict:
    b = sum(r.input_tokens for r in baseline.case_results)
    c = sum(r.input_tokens for r in candidate.case_results)
    pct = (b - c) / b * 100 if b else 0.0
    return {"baseline": b, "candidate": c, "reduction_pct": pct}


def _print_report(task, baseline, candidate, decision, input_tokens=None) -> None:
    print(f"Task: {task.name}")
    print(f"{'':12}{'model':<28}{'quality':>10}{'cost ($)':>12}")
    print(f"{'baseline':12}{baseline.model:<28}{baseline.avg_quality:>10.3f}{baseline.total_cost:>12.6f}")
    print(f"{'candidate':12}{candidate.model:<28}{candidate.avg_quality:>10.3f}{candidate.total_cost:>12.6f}")
    print(f"Prices as of {PRICES_AS_OF}")
    if input_tokens is not None:
        print(
            f"Input tokens (as reported by provider): baseline {input_tokens['baseline']:,}, "
            f"candidate {input_tokens['candidate']:,} ({input_tokens['reduction_pct']:.1f}% reduction)"
        )
    print()
    verdict = "SHIP" if decision.ship else "REJECT"
    print(f"Gate: {verdict}")
    print(f"Reason: {decision.reason}")
    if decision.ship:
        print(f"Cost saved: ${decision.savings:.6f} ({decision.savings_pct:.1f}%)")
    elif decision.savings <= 0:
        print("No savings available: candidate is not cheaper than baseline")
    else:
        print(f"Savings forfeited: ${decision.savings:.6f} ({decision.savings_pct:.1f}%) -- not worth the quality risk")


MAX_REGRESSIONS_SHOWN = 5


def _print_regressions(regressed) -> None:
    print()
    if not regressed:
        print("No case regressed")
        return
    print(f"Regressed cases ({len(regressed)}, largest drop first):")
    print(f"  {'case':<28}{'baseline':>10}{'candidate':>11}{'drop':>8}")
    for r in regressed[:MAX_REGRESSIONS_SHOWN]:
        print(f"  {r['case_id']:<28}{r['baseline_score']:>10.3f}{r['candidate_score']:>11.3f}{r['drop']:>8.3f}")
    if len(regressed) > MAX_REGRESSIONS_SHOWN:
        print(f"  ... {len(regressed) - MAX_REGRESSIONS_SHOWN} more (see show-run)")


def _print_projection(p) -> None:
    print()
    print(
        f"Projected monthly (estimate from eval-set average, {p['monthly_calls']:,} calls):"
    )
    print(f"  baseline cost:   ${p['baseline_monthly_cost']:,.2f}")
    print(f"  candidate cost:  ${p['candidate_monthly_cost']:,.2f}")
    print(f"  monthly savings: ${p['monthly_savings']:,.2f}")


def _positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}")
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def cmd_list_runs(args) -> int:
    skipped = []
    records = store.list_runs(task_name=args.task_name, runs_dir=args.runs_dir, skipped=skipped)
    for path in skipped:
        print(f"Warning: skipped unreadable run file {path}", file=sys.stderr)
    if not records:
        print("No runs found.")
        return 0

    print(f"{'run_id':<45}{'task':<16}{'candidate':<28}{'gate':<8}{'savings %':>10}")
    for record in records:
        decision = record["decision"]
        verdict = "SHIP" if decision["ship"] else "REJECT"
        candidate = record.get("candidate")
        model = (candidate.get("model") if isinstance(candidate, dict) else None) or "-"
        print(
            f"{record['run_id']:<45}{record['task_name']:<16}{str(model):<28}{verdict:<8}"
            f"{decision['savings_pct']:>9.1f}%"
        )
    return 0


def cmd_show_run(args) -> int:
    try:
        record = store.load_run(args.run_id, runs_dir=args.runs_dir)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tokenpilot")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run",
        help="Run a task through optimize -> evaluate -> gate",
        description="Run a task through optimize -> evaluate -> gate. "
        "Exit codes: 0 = SHIP, 1 = REJECT (or bad input), 2 = provider error or --max-spend exceeded.",
    )
    run_p.add_argument("task_file", help="Path to a task JSON file")
    run_p.add_argument("--mock", action="store_true", help="Use the deterministic mock provider (no API key)")
    run_p.add_argument("--api-key", default=None, help="Anthropic API key (else ANTHROPIC_API_KEY env var)")
    run_p.add_argument("--runs-dir", type=Path, default=store.DEFAULT_RUNS_DIR)
    run_p.add_argument(
        "--monthly-calls", type=int, default=None, metavar="N",
        help="Project monthly cost/savings for N calls (estimate from eval-set average)",
    )
    run_p.add_argument(
        "--json", action="store_true",
        help="Print a single machine-readable JSON summary to stdout instead of the text report",
    )
    run_p.add_argument(
        "--max-spend", type=float, default=None, metavar="USD",
        help="Stop the run (exit 2) once total API spend, including judge calls, exceeds USD",
    )
    run_p.add_argument(
        "--concurrency", type=_positive_int, default=1, metavar="N",
        help="Evaluate up to N cases in parallel (default 1; higher values may hit rate limits sooner)",
    )
    run_p.add_argument(
        "--write-config", type=Path, default=None, metavar="PATH",
        help="On SHIP, write the shipped model and prompt_template as JSON to PATH "
        "(overwrites an existing file); nothing is written on REJECT",
    )
    run_p.set_defaults(func=cmd_run)

    list_p = sub.add_parser("list-runs", help="List saved run history")
    list_p.add_argument("task_name", nargs="?", default=None)
    list_p.add_argument("--runs-dir", type=Path, default=store.DEFAULT_RUNS_DIR)
    list_p.set_defaults(func=cmd_list_runs)

    show_p = sub.add_parser("show-run", help="Show full JSON detail for one run")
    show_p.add_argument("run_id")
    show_p.add_argument("--runs-dir", type=Path, default=store.DEFAULT_RUNS_DIR)
    show_p.set_defaults(func=cmd_show_run)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
