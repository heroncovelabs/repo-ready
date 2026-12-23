"""Audit unowned-file coverage of a GitHub ``CODEOWNERS`` file.

Parsing, pattern matching and *last match wins* resolution are shared with
:mod:`repo_ready.codeowners`, so both modules always agree on who owns a path.
This module adds per-file owner resolution and a coverage report with
per-owner file counts.

As on GitHub, a line with an invalid owner handle is skipped when resolving,
and a winning rule without owners leaves its paths unowned.  A rule is *dead*
(shadowed) when it matches at least one listed file but later rules override it
for every file it matches.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, audit_codeowners, parse_codeowners, resolve_owners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "InvalidOwner",
    "audit_coverage",
    "parse_codeowners",
    "path_matches",
    "resolve_file_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner handle found on a 1-based ``line``."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``file_owners`` pairs each de-duplicated path with its effective owners and
    is sorted by path, as is ``unowned``.  ``owner_counts`` is sorted by owner
    handle.  ``shadowed`` and ``invalid_owners`` follow file order.
    ``coverage_percent`` is the share of owned files rounded to two decimals,
    and ``100.0`` when there are no files.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    shadowed: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def path_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``CODEOWNERS`` ``pattern`` matches ``path``.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    return CodeownersRule(1, pattern, ()).matches(repo_path(path))


def resolve_file_owners(content: str, paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each repository file to its effective owners, ordered by path.

    Paths are normalized and de-duplicated; unowned files map to ``()``.
    Raises ``TypeError`` when ``paths`` is a single string and ``ValueError``
    for absolute paths or paths escaping the repository.
    """
    rules = parse_codeowners(content)
    return {path: resolve_owners(rules, path) for path in _normalize(paths)}


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Report ownership coverage of ``paths`` under ``CODEOWNERS`` ``content``.

    A file with several owners counts once for each of them.  Raises the same
    errors as :func:`resolve_file_owners`.
    """
    files = _normalize(paths)
    audit = audit_codeowners(content, files)
    file_owners = tuple((path, resolve_owners(audit.rules, path)) for path in files)
    counts = Counter(owner for _, owners in file_owners for owner in set(owners))
    shadowed_lines = {issue.line for issue in audit.issues if issue.kind == "shadowed"}
    return CoverageReport(
        file_owners=file_owners,
        unowned=audit.unowned,
        shadowed=tuple(rule for rule in audit.rules if rule.line in shadowed_lines),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in audit.rules
            for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=float(round(audit.coverage * 100, 2)),
    )


def _normalize(paths: Iterable[str]) -> list[str]:
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of paths, not a single string")
    return sorted(set(map(repo_path, paths)))
