"""Audit which repository files a GitHub ``CODEOWNERS`` file leaves unowned.

Parsing, pattern matching, last-match-wins precedence and shadowed-rule
detection are those of :mod:`repo_ready.codeowners`.  This module adds
resolution over a whole file list and a coverage report with per-owner file
counts.

As on GitHub, a line with an invalid owner is skipped entirely when resolving,
and a pattern with no owners makes matching paths unowned.  A *shadowed* (dead)
rule is a valid rule that matches listed files but wins for none of them; a
rule matching no listed file is not reported.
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
    "OwnerCoverage",
    "audit_coverage",
    "is_valid_owner",
    "match_path",
    "parse_codeowners",
    "resolve_file_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the 1-based line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnerCoverage:
    """The number and percentage of listed files that one owner owns."""

    owner: str
    files: int
    percentage: float


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``effective_owners`` holds one ``(path, owners)`` pair per distinct file,
    sorted by path; ``unowned`` is sorted by path, ``shadowed_rules`` and
    ``invalid_owners`` follow file order, and ``owner_coverage`` is sorted by
    owner.  Percentages range from 0 to 100, rounded to two decimal places.
    A file with several owners counts once for each of them.
    """

    effective_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    shadowed_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_coverage: tuple[OwnerCoverage, ...]
    coverage_percentage: float


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when ``CODEOWNERS`` ``pattern`` matches ``path``.

    Raises ``ValueError`` for a path that is absolute or leaves the repository.
    """
    return CodeownersRule(1, pattern, ()).matches(repo_path(path))


def resolve_file_owners(
    rules: Iterable[CodeownersRule], files: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each distinct file to its effective owners, in path order.

    Unowned files map to ``()``.  Raises ``TypeError`` when ``files`` is a
    single string and ``ValueError`` for a path outside the repository.
    """
    ordered = tuple(rules)
    return {path: resolve_owners(ordered, path) for path in _file_list(files)}


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    An empty file list is reported as 100 percent covered.  Raises
    ``TypeError`` when ``files`` is a single string and ``ValueError`` for a
    path outside the repository.
    """
    paths = _file_list(files)
    audit = audit_codeowners(content, paths)
    effective = resolve_file_owners(audit.rules, paths)
    shadowed_lines = {issue.line for issue in audit.issues if issue.kind == "shadowed"}
    counts = Counter(owner for owners in effective.values() for owner in set(owners))
    return CoverageReport(
        effective_owners=tuple(effective.items()),
        unowned=audit.unowned,
        shadowed_rules=tuple(rule for rule in audit.rules if rule.line in shadowed_lines),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in audit.rules
            for owner in rule.invalid_owners
        ),
        owner_coverage=tuple(
            OwnerCoverage(owner, count, _percentage(Fraction(count, audit.total)))
            for owner, count in sorted(counts.items())
        ),
        coverage_percentage=_percentage(audit.coverage),
    )


def _file_list(files: Iterable[str]) -> list[str]:
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    return sorted(set(map(repo_path, files)))


def _percentage(ratio: Fraction) -> float:
    return float(round(ratio * 100, 2))
