"""Audit ``CODEOWNERS`` coverage for a repository file list.

Parsing and path matching reuse :mod:`repo_ready.codeowners`, which implements
GitHub's rules: comments and blank lines are ignored, a trailing ``/`` names a
directory prefix, ``*``/``?``/``**`` are glob wildcards, a pattern containing a
``/`` is anchored at the repository root, and the last matching rule wins.

:func:`audit_coverage` resolves the effective owners of every file and
reports unowned files, dead rules (rules that match files but are always
overridden by a later rule), invalid owner handles, per-owner file counts, and
the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, audit_codeowners, parse_codeowners, resolve_owners

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "InvalidOwner",
    "audit_coverage",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every sequence is deterministic.

    ``owners`` maps each de-duplicated file (sorted) to its effective owners,
    ``()`` when unowned.  ``owner_file_counts`` lists ``(owner, count)`` pairs
    sorted by descending count, then owner.  ``coverage_percent`` is the share
    of owned files rounded to two decimals, ``100.0`` for an empty file list.
    """

    rules: tuple[CodeownersRule, ...]
    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``."""
    audit = audit_codeowners(content, files)
    rules = audit.rules
    by_line = {rule.line: rule for rule in rules}

    owners = tuple(
        (path, resolve_owners(rules, path)) for path in sorted(audit.owned + audit.unowned)
    )
    counts = Counter(owner for _, path_owners in owners for owner in path_owners)
    dead_rules = tuple(by_line[issue.line] for issue in audit.issues if issue.kind == "shadowed")
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    return CoverageReport(
        rules=rules,
        owners=owners,
        unowned=audit.unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        coverage_percent=round(float(audit.coverage * 100), 2),
    )
