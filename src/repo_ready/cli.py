"""Command-line interface for repo-ready.

Argument parsing and the default static check never import or execute code
from the repository being checked. Only ``--repeat`` runs the single
discovered test command, via ``repeat.run_repeat`` (never through a shell).
"""

from __future__ import annotations

import argparse
import difflib
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .config import RepoReadyConfig, filter_findings, load_config
from .contract import emit_contract as build_contract
from .detect import detect
from .discover import Discovery, discover
from .locks import check_locks
from .models import WARN, Finding, RepeatResult, Report
from .repeat import run_repeat
from .report import EXIT_ERROR, EXIT_FINDINGS, EXIT_OK, FORMATS, exit_code, render
from .scan import scan_repository
from .skill import render_skill_manifest

_PYTHON_NAMES = ("python", "python3")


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
    check = commands.add_parser("check", help="check a repository (default: current directory)")
    check.add_argument(
        "path",
        nargs="?",
        default=".",
        metavar="PATH",
        help="repository root to check (default: current directory)",
    )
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
    check.add_argument(
        "--no-config",
        action="store_true",
        help="ignore the repository's .repo-ready.json configuration file",
    )
    check.add_argument(
        "--fail-on",
        choices=("warn", "fail"),
        default=None,
        help=(
            "exit 1 on findings at this severity or above, overriding "
            "fail_on from .repo-ready.json (default: config fail_on or warn)"
        ),
    )
    emit_skill = commands.add_parser(
        "emit-skill", help="print the agent skill manifest (JSON-Schema tools)"
    )
    emit_skill.add_argument(
        "--check",
        metavar="PATH",
        help="compare the manifest file at PATH with the generated one instead of printing",
    )
    return parser


def _config(root: Path, use_config: bool) -> tuple[RepoReadyConfig, tuple[Finding, ...]]:
    """Load ``.repo-ready.json`` from ``root``, or use the defaults without reading it."""
    return load_config(root) if use_config else (RepoReadyConfig(), ())


def run_check(
    root: Path, repeat: int | None, emit_contract: bool, *, use_config: bool = True
) -> Report:
    """Check ``root`` statically; run the test command only when ``repeat`` is set.

    With ``use_config``, findings are filtered by ``.repo-ready.json``; any
    ``config.invalid`` findings are always reported.
    """
    config, config_findings = _config(root, use_config)
    detection = detect(root)
    discovery = discover(root, detection)
    lock_findings = check_locks(root)
    scan_findings = scan_repository(root)
    findings = [*detection.findings, *discovery.findings, *lock_findings, *scan_findings]

    repeat_result = None
    if repeat is not None:
        repeat_result, repeat_findings = _repeat(root, discovery, repeat)
        findings += repeat_findings

    contract = None
    if emit_contract:
        contract, contract_findings = build_contract(
            detection, discovery, lock_findings, scan_findings, repeat
        )
        findings += contract_findings

    projects = (".",) if detection.python or detection.node else ()
    return Report(
        projects=projects,
        test_commands=tuple(c.command for c in discovery.commands),
        findings=(*filter_findings(findings, config), *config_findings),
        repeat=repeat_result,
        contract=contract,
    )


def _repeat(
    root: Path, discovery: Discovery, runs: int
) -> tuple[RepeatResult | None, tuple[Finding, ...]]:
    """Run the single discovered test command ``runs`` times; never guess one."""
    commands = discovery.commands
    if len(commands) != 1:
        reason = (
            "no test command was discovered"
            if not commands
            else "multiple competing test commands were discovered: "
            + "; ".join(c.command for c in commands)
        )
        evidence = tuple(path for c in commands for path in c.evidence)
        message = f"repeat not run: {reason}; no command is guessed"
        return None, (Finding("repeat.not_run", WARN, message, evidence),)

    command = commands[0].command
    argv = shlex.split(command)
    if argv[0] in _PYTHON_NAMES:
        argv[0] = sys.executable
    result = run_repeat(argv, root, runs)
    passed = sum(1 for code in result.exit_codes if code == 0)
    # Report the discovered command, not argv, which may hold a host interpreter path.
    summary = RepeatResult(command=command, runs=runs, passed=passed, failed=runs - passed)
    return summary, result.findings


def run_emit_skill(check: str | None) -> int:
    """Print the skill manifest, or compare it with the file at ``check``."""
    manifest = render_skill_manifest()
    if check is None:
        sys.stdout.write(manifest)
        return EXIT_OK
    try:
        current = Path(check).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"repo-ready: error: cannot read skill manifest {check!r}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if current == manifest:
        return EXIT_OK
    print(
        f"repo-ready: skill manifest {check!r} is out of date; "
        "regenerate it with 'repo-ready emit-skill'",
        file=sys.stderr,
    )
    diff = difflib.unified_diff(
        current.splitlines(keepends=True),
        manifest.splitlines(keepends=True),
        fromfile=check,
        tofile="generated",
    )
    sys.stderr.writelines(diff)
    return EXIT_FINDINGS


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_ERROR
    if args.command == "emit-skill":
        return run_emit_skill(args.check)
    root = Path(args.path)
    if not root.is_dir():
        reason = "does not exist" if not root.exists() else "is not a directory"
        print(f"repo-ready: error: path {args.path!r} {reason}", file=sys.stderr)
        return EXIT_ERROR
    try:
        report = run_check(
            root, args.repeat, args.emit_contract, use_config=not args.no_config
        )
        sys.stdout.write(render(report, args.format))
    except Exception as exc:  # noqa: BLE001 - any utility failure (e.g. RepeatStartError) maps to exit 2
        print(f"repo-ready: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    config, _ = _config(root, not args.no_config)
    fail_on = args.fail_on if args.fail_on is not None else config.fail_on
    return exit_code(report, fail_on=fail_on)
