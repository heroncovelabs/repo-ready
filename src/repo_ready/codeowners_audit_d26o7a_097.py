"""CODEOWNERS coverage report: per-owner file counts and coverage percentage.

Parsing, last-match-wins resolution and issue detection (invalid owner
handles, shadowed dead rules) are delegated to :mod:`repo_ready.codeowners`.
This module adds a deterministic per-owner breakdown of a repository file list.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import (
    CodeownersAudit,
    CodeownersIssue,
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)
from .models import repo_path

__all__ = ["OwnershipReport", "build_ownership_report"]


@dataclass(frozen=True)
class OwnershipReport:
    """Coverage of a repository file list by CODEOWNERS.

    ``owner_counts`` maps each owner handle to the number of files it owns,
    sorted by handle.  A file with several owners counts once for each.
    ``coverage_percent`` is the owned share of files, rounded to two decimals
    (``100.0`` when there are no files).
    """

    audit: CodeownersAudit
    owner_counts: dict[str, int]
    unowned_count: int
    coverage_percent: float

    @property
    def issues(self) -> tuple[CodeownersIssue, ...]:
        return self.audit.issues

    @property
    def unowned(self) -> tuple[str, ...]:
        return self.audit.unowned

    @property
    def ok(self) -> bool:
        return self.audit.ok


def build_ownership_report(content: str, tracked_paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against ``tracked_paths`` and count owners.

    Paths are de-duplicated and normalised by :func:`repo_path`, so the result
    does not depend on input order or duplicates.
    """
    audit = audit_codeowners(content, tracked_paths)
    rules = parse_codeowners(content)
    counts: Counter[str] = Counter()
    for path in audit.owned:
        counts.update(resolve_owners(rules, path))
    owner_counts = {owner: counts[owner] for owner in sorted(counts)}
    coverage = round(float(audit.coverage) * 100, 2)
    return OwnershipReport(audit, owner_counts, len(audit.unowned), coverage)
