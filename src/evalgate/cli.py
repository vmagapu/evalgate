"""The command line. Exit codes: 0 pass, 1 fail, 2 could not measure, 3 cannot tell."""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Any

from . import __version__, gate
from .calibration import calibrate, load_calibration, load_labeled
from .cases import load_cases
from .judges import ExactMatch, Judge, MustContain, NumericTolerance
from .runner import DEFAULT_RUNS, Report, load_report, replay, run_suite

BUILT_IN = {"exact": ExactMatch, "contains": MustContain, "numeric": NumericTolerance}


def _load(spec: str) -> Any:
    module, sep, name = spec.partition(":")
    if not (module and sep and name):
        raise ValueError(f"expected module:name, got '{spec}'")
    if "" not in sys.path:
        sys.path.insert(0, "")  # find modules in the folder the command runs from
    return getattr(importlib.import_module(module), name)


def _load_judge(spec: str) -> Judge:
    if spec in BUILT_IN:
        return BUILT_IN[spec]()
    found = _load(spec)
    return found if hasattr(found, "judge") and not isinstance(found, type) else found()


def _finish_run(report: Report, path: str) -> int:
    report.save(path)
    print(f"{report.summary()}\nSaved to {path}")
    if report.judge_errors:
        print(f"NOT MEASURED: {report.judge_errors[0]}\nFix the judge, then use `evalgate replay`.", file=sys.stderr)
        return 2
    return 0


def _run(args: argparse.Namespace) -> int:
    agent, judge = _load(args.agent), _load_judge(args.judge)
    return _finish_run(run_suite(agent, load_cases(args.cases), judge, args.runs), args.out)


def _replay(args: argparse.Namespace) -> int:
    judge = _load_judge(args.judge)
    return _finish_run(replay(load_report(args.run), load_cases(args.cases), judge), args.out)


def _record(args: argparse.Namespace) -> int:
    gate.record(load_report(args.run), args.baseline)
    print(f"Baseline recorded in {args.baseline}. Review its diff like code.")
    return 0


def _check(args: argparse.Namespace) -> int:
    config = gate.GateConfig(args.tolerance, args.tag_tolerance, args.min_pass_rate)
    calibration = load_calibration(args.calibration) if args.calibration else None
    result = gate.check(load_report(args.run), gate.load_baseline(args.baseline), config, calibration)
    print(result.summary())
    if result.outcome == gate.CANNOT_TELL and args.allow_cannot_tell:
        print("  allowed by --allow-cannot-tell")
        return 0
    return result.exit_code


def _calibrate(args: argparse.Namespace) -> int:
    result = calibrate(_load_judge(args.judge), load_labeled(args.labels))
    result.save(args.out)
    print(f"{result.summary()}\nSaved to {args.out}")
    problems = result.problems(result.judge)
    print("This judge can gate." if not problems else f"This judge cannot gate: {problems[0]}.")
    if result.disagreements:
        print(f"Review by hand: {', '.join(result.disagreements)}")
    return 1 if problems else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalgate", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    judge_help = "exact, contains, numeric, or module:name for your own"

    p = sub.add_parser("run", help="run the agent on every case, several times")
    p.add_argument("--agent", required=True, help="module:function that takes a case and returns text")
    p.add_argument("--cases", required=True)
    p.add_argument("--judge", required=True, help=judge_help)
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    p.add_argument("--out", default="run.json")
    p.set_defaults(func=_run)

    p = sub.add_parser("replay", help="judge saved outputs again, without calling the agent")
    p.add_argument("run")
    p.add_argument("--cases", required=True)
    p.add_argument("--judge", required=True, help=judge_help)
    p.add_argument("--out", default="replay.json")
    p.set_defaults(func=_replay)

    p = sub.add_parser("record", help="accept a run as the baseline")
    p.add_argument("run")
    p.add_argument("--baseline", default="baseline.json")
    p.set_defaults(func=_record)

    p = sub.add_parser("check", help="compare a run with the baseline")
    p.add_argument("run")
    p.add_argument("--baseline", default="baseline.json")
    p.add_argument("--calibration", help="needed when the judge is a model")
    defaults = gate.GateConfig()
    p.add_argument("--tolerance", type=float, default=defaults.tolerance)
    p.add_argument("--tag-tolerance", type=float, default=defaults.tag_tolerance)
    p.add_argument("--min-pass-rate", type=float, default=defaults.min_pass_rate)
    p.add_argument("--allow-cannot-tell", action="store_true", help="exit 0 when the results are too noisy to say")
    p.set_defaults(func=_check)

    p = sub.add_parser("calibrate", help="measure a judge against human labels")
    p.add_argument("--judge", required=True, help=judge_help)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", default="calibration.json")
    p.set_defaults(func=_calibrate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:  # noqa: BLE001 — whatever went wrong, exit 1 must only ever mean a measured failure
        print(f"NOT MEASURED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
