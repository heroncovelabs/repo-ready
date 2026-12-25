"""Audit how much of a repository file list ``CODEOWNERS`` covers.

Parsing, pattern matching and *last match wins* precedence are those of
:mod:`repo_ready.codeowners`.  This module adds the effective owners of every
file, the shadowed dead rules, the invalid owner handles, per-owner file counts
and a coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "InvalidOwner",
    "audit_coverage",
    "is_valid_owner",
    "match_path",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner handle and the 1-based line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``files`` pairs each de-duplicated path with its effective owners, sorted by
    path.  ``unowned`` is sorted by path, ``dead_rules`` and ``invalid_owners``
    are in file order, and ``owner_counts`` is sorted by owner.
    ``coverage_percent`` is rounded to two decimals and is ``100.0`` when there
    are no files.
    """

    files: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    return CodeownersRule(0, pattern, ()).matches(repo_path(path))


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    A line with an invalid owner is reported and takes no part in resolution.
    A dead rule is a valid rule that matches at least one file but is overridden
    by later rules for every file it matches.

    Raises ``TypeError`` when ``paths`` is a single string, and ``ValueError``
    for absolute paths or paths escaping the repository.
    """
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of paths, not a string")
    audit = audit_codeowners(content, paths)
    files = tuple(
        (path, resolve_owners(audit.rules, path))
        for path in sorted(audit.owned + audit.unowned)
    )
    # An owner repeated on one line still owns each file only once.
    counts = Counter(owner for _, owners in files for owner in set(owners))
    shadowed = {issue.line for issue in audit.issues if issue.kind == "shadowed"}
    return CoverageReport(
        files=files,
        unowned=audit.unowned,
        dead_rules=tuple(rule for rule in audit.rules if rule.line in shadowed),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in audit.rules
            for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=float(round(audit.coverage * Fraction(100), 2)),
    )
