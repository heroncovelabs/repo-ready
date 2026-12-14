"""Command-line interface for repo-ready.

Argument parsing and the default static check never import or execute code
from the repository being checked.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .models import SKIP, Finding, Report
from .report import EXIT_ERROR, FORMATS, exit_code, render


def _repeat_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer >= 2, got {value!r}") from None
    if count < 2:
        raise argparse.ArgumentTypeError(f"must be an integer >= 2, got {value!r}")
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repo-ready",
        description="Local-first check of test reproducibility and task readiness.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    check = commands.add_parser("check", help="check the repository in the current directory")
    check.add_argument(
        "--repeat",
        type=_repeat_count,
        metavar="N",
        help="repeat the test command N times (N >= 2) to detect flakiness",
    )
    check.add_argument(
        "--format",
        choices=FORMATS,
        default="text",
        help="output format (default: text)",
    )
    check.add_argument(
        "--emit-contract",
        action="store_true",
        help="include a bounded verification contract in the report",
    )
    return parser


def run_check(repeat: int | None, emit_contract: bool) -> Report:
    """Run the static check. Detectors, the repeat runner and the contract
    emitter are not implemented yet, so requesting them yields SKIP findings."""
    findings = []
    if repeat is not None:
        findings.append(
            Finding("repeat.unavailable", SKIP, f"repeat runner not available; {repeat} runs skipped")
        )
    if emit_contract:
        findings.append(Finding("contract.unavailable", SKIP, "contract emitter not available"))
    return Report(findings=tuple(findings))


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_ERROR
    try:
        report = run_check(args.repeat, args.emit_contract)
        sys.stdout.write(render(report, args.format))
    except Exception as exc:  # noqa: BLE001 - any utility failure maps to exit 2
        print(f"repo-ready: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return exit_code(report)
