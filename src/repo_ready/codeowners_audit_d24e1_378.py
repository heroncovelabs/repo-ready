"""CODEOWNERS audit: per-owner file counts and coverage percentage.

Builds on :mod:`repo_ready.codeowners` (parsing, last-match-wins resolution,
invalid-owner and shadowed-rule detection) and adds deterministic per-owner
file counts and a coverage percentage over a repository file list.
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import CodeownersAudit, audit_codeowners, resolve_owners

__all__ = [
    "audit_repo_owners",
    "coverage_percent",
    "owner_file_counts",
]


def owner_file_counts(audit: CodeownersAudit) -> dict[str, int]:
    """Return ``{owner: file_count}`` for owned files, sorted by owner.

    A file owned by several owners counts once for each of them.
    """
    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(audit.rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return dict(sorted(counts.items()))


def coverage_percent(audit: CodeownersAudit) -> float:
    """Return the owned share of tracked files as a percentage rounded to 2 places.

    Returns ``100.0`` when there are no tracked files, matching
    :attr:`CodeownersAudit.coverage`.
    """
    return round(float(audit.coverage) * 100, 2)


def audit_repo_owners(content: str, files: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Thin wrapper over :func:`repo_ready.codeowners.audit_codeowners`.
    """
    return audit_codeowners(content, files)
