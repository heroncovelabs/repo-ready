"""CODEOWNERS coverage auditor built on :mod:`repo_ready.codeowners`.

``audit_owner_coverage`` resolves effective owners for a repository file list
and reports, deterministically:

- per-owner file counts (``owner_file_counts``), sorted by owner handle;
- the coverage percentage of owned paths (``coverage_percent``);
- unowned paths, shadowed dead rules and invalid owner handles (via the
  underlying audit).

Parsing, last-match-wins precedence and path matching are delegated to
:mod:`repo_ready.codeowners` so both modules share one implementation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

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
    "OwnerCoverageReport",
    "audit_owner_coverage",
    "coverage_percent",
    "is_valid_owner",
    "owner_file_counts",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class OwnerCoverageReport:
    """Result of :func:`audit_owner_coverage`.

    ``owner_counts`` maps each owner handle to the number of owned files it
    effectively owns (sorted by handle).  ``coverage_percent`` is the share of
    tracked files with an effective owner, rounded to two decimals; ``100.0``
    when there are no tracked files.
    """

    audit: CodeownersAudit
    owner_counts: dict[str, int]
    coverage_percent: float

    @property
    def unowned(self) -> tuple[str, ...]:
        return self.audit.unowned

    @property
    def issues(self) -> tuple[CodeownersIssue, ...]:
        return self.audit.issues


def owner_file_counts(content: str, tracked_paths: Iterable[str]) -> dict[str, int]:
    """Return ``{owner: file count}`` for the effective owners of tracked paths.

    A file with several owners is counted once for each of them.  Keys are
    sorted so the result is deterministic.
    """
    rules = parse_codeowners(content)
    counts: dict[str, int] = {}
    for path in sorted(set(tracked_paths)):
        for owner in resolve_owners(rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return dict(sorted(counts.items()))


def coverage_percent(audit: CodeownersAudit) -> float:
    """Return the owned share of tracked paths as a percentage (2 decimals)."""
    return round(float(audit.coverage * 100), 2)


def audit_owner_coverage(content: str, tracked_paths: Iterable[str]) -> OwnerCoverageReport:
    """Audit ``CODEOWNERS`` text against ``tracked_paths``.

    Combines :func:`repo_ready.codeowners.audit_codeowners` with per-owner
    file counts and the coverage percentage.
    """
    paths = list(tracked_paths)
    audit = audit_codeowners(content, paths)
    return OwnerCoverageReport(
        audit=audit,
        owner_counts=owner_file_counts(content, audit.owned),
        coverage_percent=coverage_percent(audit),
    )
