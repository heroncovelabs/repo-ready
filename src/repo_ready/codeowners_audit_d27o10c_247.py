"""Per-owner file counts and coverage percentage for ``CODEOWNERS`` audits.

Builds on :mod:`repo_ready.codeowners`: every tracked path is resolved with
last-match-wins semantics, each owner of the winning rule is credited with the
file, and the owned share of tracked paths is reported as a percentage.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersAudit, audit_codeowners, parse_codeowners, resolve_owners


@dataclass(frozen=True)
class OwnerReport:
    """Result of :func:`audit_repository`.

    ``owner_counts`` maps each owner to the number of tracked files it owns,
    with keys in sorted order.  ``coverage_percent`` is the owned share of the
    tracked paths rounded to two decimals, and ``100.0`` when there are none.
    """

    audit: CodeownersAudit
    owner_counts: dict[str, int]
    coverage_percent: float


def owner_file_counts(content: str, tracked_paths: Iterable[str]) -> dict[str, int]:
    """Return how many de-duplicated tracked paths each owner owns.

    A file with several owners counts once for each of them.  Keys are sorted
    so the result is deterministic.
    """
    rules = parse_codeowners(content)
    audit = audit_codeowners(content, tracked_paths)
    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return dict(sorted(counts.items()))


def coverage_percent(audit: CodeownersAudit) -> float:
    """Return the owned share of tracked paths as a percentage (2 decimals)."""
    if not audit.total:
        return 100.0
    return round(100 * len(audit.owned) / audit.total, 2)


def audit_repository(content: str, tracked_paths: Iterable[str]) -> OwnerReport:
    """Audit ``CODEOWNERS`` text and summarise ownership of ``tracked_paths``."""
    paths = list(tracked_paths)
    audit = audit_codeowners(content, paths)
    return OwnerReport(
        audit=audit,
        owner_counts=owner_file_counts(content, paths),
        coverage_percent=coverage_percent(audit),
    )
