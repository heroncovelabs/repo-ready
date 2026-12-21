"""Turn modernization assessment findings into Graded task contract drafts.

:func:`emit_backlog` accepts a mapping with a ``findings`` sequence or the
sequence itself.  Each finding is a mapping::

    {
        "id": "py-upgrade",                  # required, unique
        "title": "Raise the Python floor",   # required
        "severity": "high",                  # critical|high|medium|low
        "effort": "low",                     # low|medium|high
        "category": "runtime",
        "description": "Why it matters.",
        "paths": ["pyproject.toml"],         # required, scoped
        "checks": ["python -m pytest -q"],   # or ``default_checks``
        "depends_on": ["other-id"],
        "acceptance_criteria": ["..."],      # added to the standard ones
    }

``severity`` and ``effort`` default to ``medium``; ``category`` to ``general``.

Contracts are listed so that every prerequisite precedes its dependents.  Among
contracts that are ready, the order is priority, then effort (low first), then
id.  A prerequisite inherits the priority of its most urgent dependent.

Nothing is guessed.  A finding that cannot be drafted safely is listed under
``blocked`` with its reasons, as is everything that depends on it.  Entries that
are not mappings with a valid ``id`` are counted in ``skipped``.

Checks are only screened by their shape (known runners, no shell operators, no
auto-fixing) and are never executed here; a reviewer must still confirm that
each one is deterministic.  Output does not depend on the order of findings.
"""

from __future__ import annotations

import heapq
import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

from .models import SCHEMA_VERSION, repo_path

__all__ = ["emit_backlog"]

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
EFFORT_ORDER = {"low": 0, "medium": 1, "high": 2}

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
_GLOB_CHARS = frozenset("*?[]{}")
_SHELL_CHARS = frozenset(";&|<>`$\n\r\0")
_PYTHONPATH_RE = re.compile(r"PYTHONPATH=[A-Za-z0-9_./-]+")
_MUTATING_ARGS = ("--fix", "--unsafe-fixes", "--snapshot-update", "--update-snapshots")
# Allowed leading words of a check command.
_RUNNERS = (
    ("pytest",),
    *(
        (python, "-m", module)
        for python in ("python", "python3")
        for module in ("pytest", "unittest", "compileall")
    ),
    ("ruff", "check"),
    ("ruff", "format", "--check"),
    ("mypy",),
    ("npm", "test"),
    ("pnpm", "test"),
    ("yarn", "test"),
    ("go", "test"),
    ("go", "vet"),
    ("cargo", "test"),
    ("cargo", "check"),
    ("make", "test"),
    ("make", "check"),
)


def emit_backlog(assessment: Any, *, default_checks: Sequence[str] = ()) -> dict[str, Any]:
    """Return the backlog of contract drafts for ``assessment``.

    ``default_checks`` applies to findings that declare no ``checks``.  The
    result holds ``schema_version``, ``contracts`` (in execution order),
    ``blocked`` (``id`` and ``reasons``, sorted by id) and ``skipped``.

    Raises ``TypeError`` when ``assessment`` holds no sequence of findings and
    ``ValueError`` when ``default_checks`` is not acceptable.
    """
    findings = assessment.get("findings") if isinstance(assessment, Mapping) else assessment
    if not _is_list(findings):
        raise TypeError("assessment must be a sequence of findings or a mapping with 'findings'")

    reasons: dict[str, set[str]] = {}
    defaults = _checks(default_checks, reasons.setdefault("", set()))
    if reasons.pop(""):
        raise ValueError(f"unacceptable default_checks: {default_checks!r}")

    drafts: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    skipped = 0
    for finding in findings:
        ident = finding.get("id") if isinstance(finding, Mapping) else None
        if not isinstance(ident, str) or not _ID_RE.fullmatch(ident):
            skipped += 1
        elif ident in seen:
            drafts.pop(ident, None)
            reasons[ident] = {"duplicate id"}
        else:
            seen.add(ident)
            problems: set[str] = set()
            draft = _draft(ident, finding, defaults, problems)
            if problems:
                reasons[ident] = problems
            else:
                drafts[ident] = draft

    _block_unsatisfiable(drafts, seen, reasons)
    return {
        "schema_version": SCHEMA_VERSION,
        "contracts": _order(drafts),
        "blocked": [{"id": i, "reasons": sorted(reasons[i])} for i in sorted(reasons)],
        "skipped": skipped,
    }


def _is_list(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _strings(finding: Mapping[str, Any], key: str, problems: set[str]) -> list[str]:
    """Return ``finding[key]`` as stripped strings; record a problem if malformed."""
    value = finding.get(key)
    if value is None:
        return []
    if not _is_list(value) or not all(isinstance(v, str) and v.strip() for v in value):
        problems.add(f"{key} must be a list of non-empty strings")
        return []
    return [v.strip() for v in value]


def _level(
    finding: Mapping[str, Any], key: str, allowed: Mapping[str, int], problems: set[str]
) -> str:
    value = finding.get(key)
    if value is None:
        return "medium"
    if isinstance(value, str) and value.strip().lower() in allowed:
        return value.strip().lower()
    problems.add(f"{key} must be one of: {', '.join(allowed)}")
    return "medium"


def _scoped_path(path: str) -> str | None:
    """Normalize ``path``, or ``None`` when it is not a narrow repository path."""
    if not path.isprintable() or re.match(r"[A-Za-z]:|~", path):
        return None
    try:
        normalized = repo_path(path)
    except ValueError:
        return None
    top = normalized.split("/", 1)[0]
    # A glob in the first segment (or "." itself) could span the whole tree.
    if top in (".", ".git") or _GLOB_CHARS & set(top):
        return None
    return normalized


def _is_check(command: str) -> bool:
    if _SHELL_CHARS & set(command):
        return False
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    if words and _PYTHONPATH_RE.fullmatch(words[0]):
        words = words[1:]
    if any(word.split("=", 1)[0] in _MUTATING_ARGS for word in words):
        return False
    return any(tuple(words[: len(runner)]) == runner for runner in _RUNNERS)


def _checks(value: Any, problems: set[str]) -> list[str]:
    commands = _strings({"checks": value}, "checks", problems)
    for command in commands:
        if not _is_check(command):
            problems.add(f"unsupported check: {command!r}")
    return list(dict.fromkeys(commands))


def _draft(
    ident: str, finding: Mapping[str, Any], defaults: list[str], problems: set[str]
) -> dict[str, Any]:
    text = {}
    for key in ("title", "category", "description"):
        value = finding.get(key)
        if value is not None and not isinstance(value, str):
            problems.add(f"{key} must be a string")
            value = None
        text[key] = (value or "").strip()
    if not text["title"]:
        problems.add("missing title")

    severity = _level(finding, "severity", SEVERITY_ORDER, problems)
    effort = _level(finding, "effort", EFFORT_ORDER, problems)

    paths = set()
    for path in _strings(finding, "paths", problems):
        normalized = _scoped_path(path)
        if normalized is None:
            problems.add(f"unscoped path: {path!r}")
        else:
            paths.add(normalized)
    if not finding.get("paths"):
        problems.add("no paths to scope the task")

    checks = _checks(finding.get("checks"), problems) or list(defaults)
    if not checks:
        problems.add("no deterministic checks")

    criteria = [
        f"Finding {ident} is resolved: {text['title']}",
        "Every listed check exits zero",
        "Changes stay within expected_paths",
        *_strings(finding, "acceptance_criteria", problems),
    ]
    return {
        "id": ident,
        "title": text["title"],
        "status": "draft",
        "acceptance_level": "graded",
        "severity": severity,
        "effort": effort,
        "category": text["category"] or "general",
        "objective": text["description"] or text["title"],
        "depends_on": sorted(set(_strings(finding, "depends_on", problems))),
        "expected_paths": sorted(paths),
        "checks": checks,
        "acceptance_criteria": list(dict.fromkeys(criteria)),
    }


def _block_unsatisfiable(
    drafts: dict[str, dict[str, Any]], seen: set[str], reasons: dict[str, set[str]]
) -> None:
    """Move drafts with unknown, blocked or cyclic prerequisites into ``reasons``."""
    satisfiable: set[str] = set()
    progressed = True
    while progressed:
        progressed = False
        for ident, draft in drafts.items():
            if ident not in satisfiable and satisfiable.issuperset(draft["depends_on"]):
                satisfiable.add(ident)
                progressed = True

    for ident in sorted(set(drafts) - satisfiable):
        problems = reasons[ident] = set()
        for dependency in drafts[ident]["depends_on"]:
            if dependency not in seen:
                problems.add(f"unknown dependency: {dependency}")
            elif dependency not in satisfiable:
                # Covers invalid prerequisites and members of a cycle alike.
                problems.add(f"blocked or cyclic dependency: {dependency}")
    for ident in set(drafts) - satisfiable:
        del drafts[ident]


def _order(drafts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Topologically sort acyclic ``drafts``, most urgent ready contract first."""
    dependents: dict[str, list[str]] = {ident: [] for ident in drafts}
    waiting = {ident: len(draft["depends_on"]) for ident, draft in drafts.items()}
    for ident, draft in drafts.items():
        for dependency in draft["depends_on"]:
            dependents[dependency].append(ident)

    # Peel from the leaves so each dependent's rank is final before it is used.
    rank = {ident: SEVERITY_ORDER[draft["severity"]] for ident, draft in drafts.items()}
    unranked = {ident: len(children) for ident, children in dependents.items()}
    stack = [ident for ident, count in unranked.items() if not count]
    while stack:
        ident = stack.pop()
        for dependency in drafts[ident]["depends_on"]:
            rank[dependency] = min(rank[dependency], rank[ident])
            unranked[dependency] -= 1
            if not unranked[dependency]:
                stack.append(dependency)

    def key(ident: str) -> tuple[int, int, str]:
        return (rank[ident], EFFORT_ORDER[drafts[ident]["effort"]], ident)

    ready = [key(ident) for ident, count in waiting.items() if not count]
    heapq.heapify(ready)
    ordered = []
    while ready:
        ident = heapq.heappop(ready)[2]
        ordered.append(
            {"order": len(ordered) + 1, "priority": f"P{rank[ident]}", **drafts[ident]}
        )
        for child in dependents[ident]:
            waiting[child] -= 1
            if not waiting[child]:
                heapq.heappush(ready, key(child))
    return ordered
