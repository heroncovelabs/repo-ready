"""Hygiene and minimal-diff checks for upstream community outreach PRs.

``verify_pr`` inspects the files touched by a pull request and its title and
reports deterministic :class:`HygieneIssue` records, sorted by code then path:

* ``too_many_files`` -- more than ``max_files`` files changed.
* ``too_many_lines`` -- more than ``max_changed_lines`` lines added + removed.
* ``generated_file_committed`` -- a file flagged as generated or whose path
  matches a common generated-artifact pattern (lockfiles, ``dist/``, minified
  assets).
* ``empty_title`` -- the title is blank.
* ``non_conventional_title`` -- the title is not ``type(scope): subject`` with
  an allowed Conventional Commits type.

PR-level issues use an empty ``path``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

ALLOWED_TYPES = (
    "build",
    "chore",
    "ci",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "revert",
    "style",
    "test",
)

GENERATED_PATTERNS = (
    "*.lock",
    "package-lock.json",
    "*.min.js",
    "*.min.css",
    "*.map",
    "dist/*",
    "*/dist/*",
)

_TITLE_RE = re.compile(
    r"^(?P<type>[a-z]+)\((?P<scope>[^()\s][^()]*)\)!?: (?P<subject>\S.*)$"
)


@dataclass(frozen=True)
class PrFile:
    """One file changed by a pull request."""

    path: str
    added: int
    removed: int
    generated: bool = False


@dataclass(frozen=True)
class HygieneIssue:
    """A hygiene problem; ``path`` is empty for PR-level issues."""

    code: str
    path: str = ""


def verify_pr(
    files: Iterable[PrFile],
    title: str,
    max_files: int = 10,
    max_changed_lines: int = 400,
) -> list[HygieneIssue]:
    """Return hygiene issues for a PR, sorted by code then path."""
    files = list(files)
    issues: list[HygieneIssue] = []

    if len(files) > max_files:
        issues.append(HygieneIssue("too_many_files"))
    if sum(f.added + f.removed for f in files) > max_changed_lines:
        issues.append(HygieneIssue("too_many_lines"))
    issues.extend(
        HygieneIssue("generated_file_committed", f.path)
        for f in files
        if f.generated or is_generated_path(f.path)
    )

    stripped = title.strip()
    if not stripped:
        issues.append(HygieneIssue("empty_title"))
    elif not is_conventional_title(stripped):
        issues.append(HygieneIssue("non_conventional_title"))

    return sorted(issues, key=lambda issue: (issue.code, issue.path))


def is_generated_path(path: str) -> bool:
    """Return True when ``path`` matches a common generated-artifact pattern."""
    return any(fnmatchcase(path, pattern) for pattern in GENERATED_PATTERNS)


def is_conventional_title(title: str) -> bool:
    """Return True for ``type(scope): subject`` titles with an allowed type."""
    match = _TITLE_RE.match(title)
    return match is not None and match.group("type") in ALLOWED_TYPES
