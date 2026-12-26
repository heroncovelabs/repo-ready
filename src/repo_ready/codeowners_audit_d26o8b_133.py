"""CODEOWNERS coverage auditing with deterministic per-owner counts.

Parsing, precedence and issue detection live in :mod:`repo_ready.codeowners`;
this module adds the repository-level summary: which owners own how many
tracked files, the unowned remainder, and the coverage percentage.  All output
is sorted so identical inputs always produce identical reports.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import (
    CodeownersAudit,
    CodeownersIssue,
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "CoverageReport",
    "audit_codeowners",
    "build_coverage_report",
    "coverage_percent",
    "is_valid_owner",
    "owner_file_counts",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class CoverageReport:
    """Deterministic summary of a :class:`CodeownersAudit`.

    ``owner_counts`` holds ``(owner, file_count)`` pairs sorted by owner handle;
    a file with several owners is counted once for each of them.
    ``percent`` is the exact owned share of tracked paths, in ``[0, 100]``.
    """

    owner_counts: tuple[tuple[str, int], ...]
    unowned: tuple[str, ...]
    issues: tuple[CodeownersIssue, ...]
    total: int
    percent: Fraction

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def owner_file_counts(audit: CodeownersAudit) -> tuple[tuple[str, int], ...]:
    """Return ``(owner, count)`` for every owner of an owned file, sorted by owner."""
    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(audit.rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return tuple(sorted(counts.items()))


def coverage_percent(audit: CodeownersAudit) -> Fraction:
    """Return the owned share of tracked paths as an exact percentage.

    Returns ``Fraction(100)`` when there are no tracked paths.
    """
    return audit.coverage * 100


def build_coverage_report(
    content: str, tracked_paths: Iterable[str]
) -> CoverageReport:
    """Audit ``content`` against ``tracked_paths`` and summarise the result."""
    audit = audit_codeowners(content, tracked_paths)
    return CoverageReport(
        owner_counts=owner_file_counts(audit),
        unowned=audit.unowned,
        issues=audit.issues,
        total=audit.total,
        percent=coverage_percent(audit),
    )
