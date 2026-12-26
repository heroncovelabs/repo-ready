"""Per-owner file counts and coverage percentage for ``CODEOWNERS`` audits.

Parsing, matching, precedence and the shadowed/invalid-owner audit live in
:mod:`repo_ready.codeowners`; this module summarises them over a repository
file list.  Owner counts are attributed to every owner of the winning rule and
are returned sorted by owner, so the output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersAudit, audit_codeowners, parse_codeowners, resolve_owners
from .models import repo_path


@dataclass(frozen=True)
class OwnershipSummary:
    """Result of :func:`summarize_ownership`.

    ``owner_counts`` is a sorted tuple of ``(owner, file_count)`` pairs and
    ``coverage_percent`` is the owned share of tracked paths, rounded to two
    decimals (``100.0`` when there are no tracked paths).
    """

    audit: CodeownersAudit
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def unowned(self) -> tuple[str, ...]:
        return self.audit.unowned

    @property
    def issues(self) -> tuple:
        return self.audit.issues


def owner_file_counts(content: str, tracked_paths: Iterable[str]) -> dict[str, int]:
    """Return ``{owner: file_count}`` for the de-duplicated tracked paths.

    Keys are sorted; unowned paths contribute to no owner.
    """
    rules = parse_codeowners(content)
    counts: dict[str, int] = {}
    for path in sorted(set(map(repo_path, tracked_paths))):
        for owner in resolve_owners(rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return dict(sorted(counts.items()))


def coverage_percent(audit: CodeownersAudit) -> float:
    """Return the owned share of tracked paths as a percentage (2 decimals)."""
    return round(float(audit.coverage) * 100, 2)


def summarize_ownership(content: str, tracked_paths: Iterable[str]) -> OwnershipSummary:
    """Audit ``CODEOWNERS`` text and summarise owners and coverage.

    Raises ``ValueError`` for absolute or escaping paths, as
    :func:`repo_ready.models.repo_path` does.
    """
    paths = list(tracked_paths)
    audit = audit_codeowners(content, paths)
    counts = owner_file_counts(content, paths)
    return OwnershipSummary(audit, tuple(counts.items()), coverage_percent(audit))
