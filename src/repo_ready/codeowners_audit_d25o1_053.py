"""Audit how well a GitHub ``CODEOWNERS`` file covers a list of repository files.

Parsing, pattern matching, *last match wins* precedence and shadowed-rule
detection are those of :mod:`repo_ready.codeowners`.  This module adds the
effective owners of every file, per-owner file counts, a coverage percentage and
a flat list of invalid owner handles.

A line with an invalid owner is skipped when resolving, as on GitHub.  A *dead*
rule is a valid rule that matches at least one listed file but is overridden by
later rules for every file it matches.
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
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the 1-based line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``file_owners`` pairs every de-duplicated file with its effective owners
    (``()`` when unowned), sorted by path.  ``owner_counts`` pairs each
    effective owner with its number of files, sorted by owner; a file with
    several owners counts once for each.  ``unowned`` is sorted by path,
    ``dead_rules`` and ``invalid_owners`` are in file order.
    ``coverage_percent`` is the share of files with an owner, from ``0.0`` to
    ``100.0`` rounded to two decimals, and ``100.0`` when there are no files.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    owner_counts: tuple[tuple[str, int], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    coverage_percent: float


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against repository-relative ``files``.

    Raises ``TypeError`` when ``files`` is a single string, and ``ValueError``
    for a path that is absolute, leaves the repository or names no file.
    """
    if isinstance(files, (str, bytes)):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths = list(files)
    for path in paths:
        if repo_path(path) == ".":
            raise ValueError(f"path does not name a file: {path!r}")

    audit = audit_codeowners(content, paths)
    file_owners = tuple(
        (path, resolve_owners(audit.rules, path))
        for path in sorted(audit.owned + audit.unowned)
    )
    counts = Counter(owner for _, owners in file_owners for owner in set(owners))
    dead_lines = {issue.line for issue in audit.issues if issue.kind == "shadowed"}

    return CoverageReport(
        file_owners=file_owners,
        owner_counts=tuple(sorted(counts.items())),
        unowned=audit.unowned,
        dead_rules=tuple(rule for rule in audit.rules if rule.line in dead_lines),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in audit.rules
            for owner in rule.invalid_owners
        ),
        coverage_percent=float(round(Fraction(audit.coverage) * 100, 2)),
    )
