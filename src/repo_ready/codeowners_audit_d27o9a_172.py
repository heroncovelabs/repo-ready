"""CODEOWNERS coverage report: per-owner file counts and coverage percentage.

Builds on :mod:`repo_ready.codeowners` for parsing, last-match-wins resolution,
and issue detection (invalid owners, shadowed rules, unowned paths).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersAudit, audit_codeowners, parse_codeowners, resolve_owners


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``owner_counts`` maps each owner to the number of owned files it owns,
    sorted by owner name.  A file with several owners counts once for each.
    ``coverage_percent`` is the owned share of tracked paths, rounded to two
    decimals, and ``100.0`` when there are no tracked paths.
    """

    audit: CodeownersAudit
    owner_counts: dict[str, int]
    coverage_percent: float


def audit_ownership(content: str, tracked_paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text and summarise ownership of ``tracked_paths``."""
    audit = audit_codeowners(content, tracked_paths)
    rules = parse_codeowners(content)

    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in sorted(set(resolve_owners(rules, path))):
            counts[owner] = counts.get(owner, 0) + 1

    percent = round(float(audit.coverage) * 100, 2)
    return OwnershipReport(
        audit=audit,
        owner_counts={owner: counts[owner] for owner in sorted(counts)},
        coverage_percent=percent,
    )
