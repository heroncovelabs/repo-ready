"""Audit how much of a repository file list GitHub ``CODEOWNERS`` covers.

Parsing, pattern matching and *last match wins* precedence are those of
:mod:`repo_ready.codeowners`.  This module adds the effective owners of every
file, the unowned paths, the dead rules, the invalid owner handles, per-owner
file counts and a coverage percentage.

A *dead* (shadowed) rule is a valid rule that matches at least one listed file
but wins for none of them.  A rule matching no listed file is not reported.
As on GitHub, a line with an invalid owner is ignored when resolving.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import CodeownersRule, audit_codeowners, parse_codeowners, resolve_owners
from .models import repo_path

__all__ = [
    "CoverageReport",
    "InvalidOwner",
    "audit_coverage",
    "parse_codeowners",
    "resolve_file_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the 1-based line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``file_owners`` holds ``(path, owners)`` pairs sorted by path, and
    ``owner_counts`` holds ``(owner, file count)`` pairs sorted by owner.
    ``unowned`` is sorted, while ``dead_rules`` and ``invalid_owners`` follow
    file order.  ``coverage_percent`` is the share of owned files from 0 to
    100, rounded to two decimals, and ``100.0`` for an empty file list.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def resolve_file_owners(
    content: str, files: Iterable[str]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return ``(path, effective owners)`` for each file, sorted by path.

    Paths are normalized and de-duplicated; unowned files have ``()``.  Raises
    ``TypeError`` when ``files`` is a single string and ``ValueError`` for a
    path that is absolute or escapes the repository.
    """
    rules = parse_codeowners(content)
    return tuple((path, resolve_owners(rules, path)) for path in _normalize(files))


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    An owner is counted once per file, even if repeated on the winning line.
    Raises the same errors as :func:`resolve_file_owners`.
    """
    paths = _normalize(files)
    audit = audit_codeowners(content, paths)
    file_owners = resolve_file_owners(content, paths)
    dead_lines = {issue.line for issue in audit.issues if issue.kind == "shadowed"}
    counts = Counter(owner for _, owners in file_owners for owner in set(owners))
    return CoverageReport(
        file_owners=file_owners,
        unowned=audit.unowned,
        dead_rules=tuple(rule for rule in audit.rules if rule.line in dead_lines),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in audit.rules
            for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=float(round(Fraction(audit.coverage * 100), 2)),
    )


def _normalize(files: Iterable[str]) -> list[str]:
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    return sorted(set(map(repo_path, files)))
