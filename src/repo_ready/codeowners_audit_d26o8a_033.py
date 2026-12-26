"""Audit how much of a repository file list GitHub ``CODEOWNERS`` covers.

Parsing, pattern matching, owner validation and dead-rule detection are those of
:mod:`repo_ready.codeowners`, so both modules always agree on who owns a path.
This module adds per-file owner resolution, per-owner file counts and a coverage
percentage.

As on GitHub, the last matching rule wins, a line with an invalid owner handle
is skipped entirely, and a matching rule without owners leaves a path unowned.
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
    "match_path",
    "parse_codeowners",
    "resolve_file_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token on the 1-based ``line`` of ``CODEOWNERS``."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``file_owners`` pairs every de-duplicated path with its effective owners,
    sorted by path.  ``dead_rules`` are the rules, in file order, that match
    listed files but are overridden by later rules for all of them.
    ``invalid_owners`` is in file order.  ``owner_file_counts`` is sorted by
    owner handle; a file with several owners counts once for each of them.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    dead_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]

    @property
    def unowned(self) -> tuple[str, ...]:
        """Return the sorted paths that have no effective owner."""
        return tuple(path for path, owners in self.file_owners if not owners)

    @property
    def total_files(self) -> int:
        return len(self.file_owners)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share as a percentage rounded to two decimals.

        An empty file list is fully covered (``100.0``).
        """
        if not self.total_files:
            return 100.0
        return round(100 * self.owned_files / self.total_files, 2)


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when the ``CODEOWNERS`` ``pattern`` matches ``path``.

    Raises ``ValueError`` if ``path`` is not repository-relative.
    """
    return CodeownersRule(1, pattern, ()).matches(repo_path(path))


def resolve_file_owners(content: str, paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each path to its effective owners, ``()`` when it is unowned.

    Paths are normalised, de-duplicated and returned in sorted order.  Raises
    ``ValueError`` for a path that is not repository-relative.
    """
    rules = parse_codeowners(content)
    return {path: resolve_owners(rules, path) for path in sorted(set(map(repo_path, paths)))}


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Raises ``ValueError`` for a path that is not repository-relative.
    """
    files = tuple(paths)
    audit = audit_codeowners(content, files)
    file_owners = resolve_file_owners(content, files)
    shadowed_lines = {issue.line for issue in audit.issues if issue.kind == "shadowed"}
    counts = Counter(owner for owners in file_owners.values() for owner in set(owners))
    return CoverageReport(
        file_owners=tuple(file_owners.items()),
        dead_rules=tuple(rule for rule in audit.rules if rule.line in shadowed_lines),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner) for rule in audit.rules for owner in rule.invalid_owners
        ),
        owner_file_counts=tuple(sorted(counts.items())),
    )
