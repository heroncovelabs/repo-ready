"""Command-line modernization assessment brief for a repository directory.

Pure standard library.  :func:`assess_repo_directory` scans a repository and
combines three signals into one JSON-serializable assessment:

- ``eol_runtimes``: end-of-life, unsupported and near-EOL runtime and
  framework pins found by
  :func:`repo_ready.eol_runtime_detector.detect_eol_runtimes`;
- ``characterization``: source modules under ``package_dir`` without
  characterization tests, from
  :func:`repo_ready.characterization_gap_mapper.map_characterization_gaps`
  (skipped when the source directory does not exist);
- ``lockfile_drift``: manifests without any lockfile, and dependencies
  declared in ``pyproject.toml`` or ``package.json`` that are missing from
  ``requirements.lock`` / ``poetry.lock`` / ``uv.lock`` or
  ``package-lock.json``.  ``yarn.lock`` and ``pnpm-lock.yaml`` count as
  lockfiles but are not compared entry by entry.

Every issue becomes a Graded contract candidate with a ``P1``-``P3``
priority, acceptance criteria and expected paths.  Candidates are ordered by
priority, then category (characterization tests first, since behaviour should
be pinned before upgrading), then title.

:func:`run_assessment_cli` prints the assessment as JSON or Markdown::

    python -m repo_ready.cli_modernization_assessment [ROOT] \\
        [--format json|markdown] [--today YYYY-MM-DD] [--limit N]

Pass ``--today`` (or ``today=``) for reproducible EOL classification; the same
files and date always produce byte-identical output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from .characterization_gap_mapper import map_characterization_gaps
from .eol_runtime_detector import detect_eol_runtimes

__all__ = [
    "CATEGORIES",
    "DEFAULT_LIMIT",
    "PRIORITIES",
    "assess_repo_directory",
    "render_assessment_json",
    "render_assessment_markdown",
    "run_assessment_cli",
]

DEFAULT_LIMIT = 10
PRIORITIES = ("P1", "P2", "P3")
#: Candidate categories in the order they are worked on within one priority.
CATEGORIES = ("characterization", "lockfile_drift", "eol_runtime")

_EOL_PRIORITY = {"eol": "P1", "unsupported": "P1", "near_eol": "P2"}
_GAP_PRIORITY = {"high": "P1", "medium": "P2", "low": "P3"}

_PYTHON_LOCKS = ("requirements.lock", "poetry.lock", "uv.lock")
_NODE_LOCKS = ("package-lock.json", "yarn.lock", "pnpm-lock.yaml")
_PAIRED_LOCKS = (("go", "go.mod", "go.sum"), ("rust", "Cargo.toml", "Cargo.lock"))

_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")


def _normalize(name: str) -> str:
    """Return the PEP 503 normalized form of a Python distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _read_text(path: Path) -> str | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _load_toml(path: Path) -> dict[str, Any] | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None


def _load_json_object(path: Path) -> dict[str, Any] | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _python_declared(pyproject: dict[str, Any]) -> list[str]:
    project = pyproject.get("project")
    names: set[str] = set()
    if isinstance(project, dict) and isinstance(project.get("dependencies"), list):
        for requirement in project["dependencies"]:
            match = _REQUIREMENT_NAME.match(requirement) if isinstance(requirement, str) else None
            if match:
                names.add(_normalize(match.group(1)))
    tool = pyproject.get("tool")
    poetry = tool.get("poetry") if isinstance(tool, dict) else None
    if isinstance(poetry, dict) and isinstance(poetry.get("dependencies"), dict):
        names.update(_normalize(name) for name in poetry["dependencies"] if name != "python")
    return sorted(names)


def _python_locked(root: Path, lockfile: str) -> set[str]:
    path = root / lockfile
    if lockfile == "requirements.lock":
        names: set[str] = set()
        for line in (_read_text(path) or "").splitlines():
            if line.lstrip().startswith(("#", "-")):
                continue
            match = _REQUIREMENT_NAME.match(line)
            if match:
                names.add(_normalize(match.group(1)))
        return names
    packages = (_load_toml(path) or {}).get("package", [])
    return {
        _normalize(entry["name"])
        for entry in packages
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }


def _node_declared(package_json: dict[str, Any]) -> list[str]:
    names: set[str] = set()
    for field in ("dependencies", "devDependencies"):
        if isinstance(package_json.get(field), dict):
            names.update(package_json[field])
    return sorted(names)


def _node_locked(root: Path) -> set[str]:
    lock = _load_json_object(root / "package-lock.json") or {}
    names: set[str] = set()
    packages = lock.get("packages")
    if isinstance(packages, dict):
        prefix = "node_modules/"
        names.update(key[len(prefix):] for key in packages if key.startswith(prefix) and key.count(prefix) == 1)
    legacy = lock.get("dependencies")
    if isinstance(legacy, dict):
        names.update(legacy)
    return names


def _drift_entry(
    ecosystem: str, manifest: str, lockfile: str | None, declared: Sequence[str], locked: set[str] | None
) -> dict[str, Any] | None:
    """Return the drift between ``declared`` and ``locked``, or ``None`` when in sync."""
    if lockfile is None:
        return {
            "ecosystem": ecosystem,
            "manifest": manifest,
            "lockfile": None,
            "kind": "missing_lockfile",
            "unlocked": [],
        }
    if locked is None:
        return None
    unlocked = [name for name in declared if name not in locked]
    if not unlocked:
        return None
    return {
        "ecosystem": ecosystem,
        "manifest": manifest,
        "lockfile": lockfile,
        "kind": "unlocked_dependencies",
        "unlocked": unlocked,
    }


def _lockfile_drift(root: Path) -> list[dict[str, Any]]:
    """Return lockfile drift findings for the manifests directly under ``root``."""
    findings: list[dict[str, Any] | None] = []

    pyproject = _load_toml(root / "pyproject.toml")
    declared = _python_declared(pyproject) if pyproject is not None else []
    if declared:
        lockfile = next((name for name in _PYTHON_LOCKS if (root / name).is_file()), None)
        locked = _python_locked(root, lockfile) if lockfile else None
        findings.append(_drift_entry("python", "pyproject.toml", lockfile, declared, locked))

    package_json = _load_json_object(root / "package.json")
    declared = _node_declared(package_json) if package_json is not None else []
    if declared:
        lockfile = next((name for name in _NODE_LOCKS if (root / name).is_file()), None)
        locked = _node_locked(root) if lockfile == "package-lock.json" else None
        findings.append(_drift_entry("node", "package.json", lockfile, declared, locked))

    for ecosystem, manifest, lockfile in _PAIRED_LOCKS:
        if (root / manifest).is_file() and not (root / lockfile).is_file():
            findings.append(_drift_entry(ecosystem, manifest, None, [], None))

    return [finding for finding in findings if finding is not None]


def _characterization(root: Path, package_dir: str, tests_dir: str) -> dict[str, Any]:
    try:
        gaps = map_characterization_gaps(root, package_dir=package_dir, tests_dir=tests_dir)
    except NotADirectoryError:
        return {
            "skipped": f"source directory {package_dir!r} not found",
            "total_modules": 0,
            "coverage_ratio": 1.0,
            "gaps": [],
            "priority_counts": {"high": 0, "medium": 0, "low": 0},
        }
    return {
        "skipped": None,
        "total_modules": gaps["total_modules"],
        "coverage_ratio": gaps["coverage_ratio"],
        "gaps": [
            {key: gap[key] for key in ("module", "path", "fan_in", "priority")} for gap in gaps["gaps"]
        ],
        "priority_counts": gaps["priority_counts"],
    }


def _eol_candidates(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for finding in findings:
        grouped.setdefault((str(finding["subject"]), str(finding["cycle"])), []).append(finding)
    candidates = []
    for (subject, cycle), group in sorted(grouped.items()):
        sources = sorted({str(finding["source"]) for finding in group})
        status = group[0]["status"]
        eol = f" (end of life {group[0]['eol']})" if group[0].get("eol") else ""
        candidates.append(
            {
                "category": "eol_runtime",
                "priority": _EOL_PRIORITY[status],
                "title": f"Upgrade {subject} {cycle} ({status}){eol}",
                "paths": sorted({source.split(":", 1)[0] for source in sources}),
                "criteria": [
                    f"Every {subject} {cycle} pin is raised to a supported release: {', '.join(sources)}",
                    "The existing test suite passes on the upgraded version",
                ],
            }
        )
    return candidates


def _gap_candidates(gaps: list[dict[str, Any]], tests_dir: str) -> list[dict[str, Any]]:
    return [
        {
            "category": "characterization",
            "priority": _GAP_PRIORITY[gap["priority"]],
            "title": f"Add characterization tests for {gap['module']} (fan-in {gap['fan_in']})",
            "paths": [f"{tests_dir}/test_{gap['module'].rsplit('.', 1)[-1]}.py"],
            "criteria": [
                f"Tests pin the current behaviour of {gap['module']} ({gap['path']})",
                f"{gap['path']} is left unchanged",
            ],
        }
        for gap in gaps
    ]


def _drift_candidates(drift: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    for finding in drift:
        manifest, lockfile = finding["manifest"], finding["lockfile"]
        if lockfile is None:
            candidates.append(
                {
                    "category": "lockfile_drift",
                    "priority": "P1",
                    "title": f"Commit a {finding['ecosystem']} lockfile for {manifest}",
                    "paths": [manifest],
                    "criteria": [
                        f"A lockfile pinning every dependency of {manifest} is committed",
                        "A clean install from the lockfile passes the test suite",
                    ],
                }
            )
            continue
        candidates.append(
            {
                "category": "lockfile_drift",
                "priority": "P2",
                "title": f"Resync {lockfile} with {manifest} ({len(finding['unlocked'])} unlocked)",
                "paths": [lockfile],
                "criteria": [
                    f"{lockfile} pins {', '.join(finding['unlocked'])}",
                    f"Every dependency declared in {manifest} appears in {lockfile}",
                ],
            }
        )
    return candidates


def _rank(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        candidates,
        key=lambda c: (PRIORITIES.index(c["priority"]), CATEGORIES.index(c["category"]), c["title"]),
    )
    return [{"id": f"GC{index}", **candidate} for index, candidate in enumerate(ordered, start=1)]


def assess_repo_directory(
    root_path: str | Path,
    *,
    today: date | None = None,
    package_dir: str = "src",
    tests_dir: str = "tests",
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Scan ``root_path`` and return its modernization assessment.

    The result holds ``repo``, ``today``, the ``eol_runtimes``,
    ``characterization`` and ``lockfile_drift`` sections, a ``summary`` of
    counts, and the first ``limit`` ranked ``candidates`` (``total_candidates``
    counts all of them).  ``today`` defaults to :func:`datetime.date.today`.
    Raises ``NotADirectoryError`` when ``root_path`` is not a directory and
    ``ValueError`` for a negative ``limit``.
    """
    root = Path(root_path)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")

    eol = detect_eol_runtimes(root, today=today or date.today())
    eol_findings = [
        {key: finding[key] for key in ("source", "subject", "cycle", "eol", "status")}
        for finding in eol["findings"]
        if finding["status"] in _EOL_PRIORITY
    ]
    characterization = _characterization(root, package_dir, tests_dir)
    drift = _lockfile_drift(root)

    candidates = _rank(
        [
            *_eol_candidates(eol_findings),
            *_gap_candidates(characterization["gaps"], tests_dir),
            *_drift_candidates(drift),
        ]
    )
    return {
        "repo": root.resolve().name,
        "today": eol["today"],
        "summary": {
            "eol_runtimes": len(eol_findings),
            "characterization_gaps": len(characterization["gaps"]),
            "lockfile_drift": len(drift),
            "candidates": {p: sum(c["priority"] == p for c in candidates) for p in PRIORITIES},
        },
        "eol_runtimes": {"findings": eol_findings, "warnings": eol["warnings"]},
        "characterization": characterization,
        "lockfile_drift": drift,
        "total_candidates": len(candidates),
        "candidates": candidates[:limit],
    }


def render_assessment_json(assessment: dict[str, Any]) -> str:
    """Render ``assessment`` as stable, indented JSON ending in a newline."""
    return json.dumps(assessment, indent=2, sort_keys=True) + "\n"


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_assessment_markdown(assessment: dict[str, Any]) -> str:
    """Render ``assessment`` as a Markdown modernization brief."""
    summary = assessment["summary"]
    characterization = assessment["characterization"]
    lines = [
        f"# Modernization assessment: {assessment['repo']}",
        "",
        f"Assessed on {assessment['today']}.",
        "",
        "## Summary",
        "",
        f"- EOL runtimes: {summary['eol_runtimes']}",
        f"- Missing characterization tests: {summary['characterization_gaps']}",
        f"- Lockfile drift: {summary['lockfile_drift']}",
        "",
        "## EOL runtimes",
        "",
    ]
    findings = assessment["eol_runtimes"]["findings"]
    lines += [
        f"- {f['subject']} {f['cycle']} is {f['status']} ({f['source']})" for f in findings
    ] or ["- None found."]

    lines += ["", "## Missing characterization tests", ""]
    if characterization["skipped"]:
        lines.append(f"- Skipped: {characterization['skipped']}.")
    else:
        lines.append(f"- Coverage ratio: {characterization['coverage_ratio']}")
        lines += [
            f"- {gap['module']} ({gap['path']}), fan-in {gap['fan_in']}, {gap['priority']} priority"
            for gap in characterization["gaps"]
        ] or ["- None found."]

    lines += ["", "## Lockfile drift", ""]
    lines += [
        f"- {d['manifest']} has no lockfile"
        if d["lockfile"] is None
        else f"- {d['lockfile']} is missing {', '.join(d['unlocked'])} from {d['manifest']}"
        for d in assessment["lockfile_drift"]
    ] or ["- None found."]

    lines += ["", "## Graded contract candidates", ""]
    candidates = assessment["candidates"]
    if candidates:
        lines += ["| ID | Priority | Candidate | Paths |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {c['id']} | {c['priority']} | {_cell(c['title'])} | {_cell(', '.join(c['paths']))} |"
            for c in candidates
        ]
        if assessment["total_candidates"] > len(candidates):
            lines += ["", f"Showing {len(candidates)} of {assessment['total_candidates']} candidates."]
    else:
        lines.append("No candidates: the repository is ready for modernization work.")
    return "\n".join(lines) + "\n"


def _iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid ISO date: {value!r}") from None


def _non_negative(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer: {value!r}")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repo-ready-modernization-assessment",
        description="Print a modernization assessment brief for a repository directory.",
    )
    parser.add_argument("root", nargs="?", default=".", help="repository directory (default: .)")
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--today", type=_iso_date, help="assessment date for EOL checks (YYYY-MM-DD)")
    parser.add_argument("--package-dir", default="src", help="source directory relative to root")
    parser.add_argument("--tests-dir", default="tests", help="test directory relative to root")
    parser.add_argument("--limit", type=_non_negative, default=DEFAULT_LIMIT, help="maximum candidates")
    return parser


def run_assessment_cli(argv: Sequence[str] | None = None) -> int:
    """Run the CLI with ``argv`` and return the exit code.

    Prints the brief to stdout and returns ``0``; usage errors and unreadable
    repositories print a message to stderr and return ``2``.
    """
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    try:
        assessment = assess_repo_directory(
            args.root,
            today=args.today,
            package_dir=args.package_dir,
            tests_dir=args.tests_dir,
            limit=args.limit,
        )
    except (NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    render = render_assessment_json if args.format == "json" else render_assessment_markdown
    sys.stdout.write(render(assessment))
    return 0


if __name__ == "__main__":
    sys.exit(run_assessment_cli(sys.argv[1:]))
