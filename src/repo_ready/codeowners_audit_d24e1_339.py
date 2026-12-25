"""CODEOWNERS coverage auditor with per-owner file counts.

Builds on :mod:`repo_ready.codeowners` (parsing, last-match-wins resolution,
invalid-owner and shadowed-rule detection) and adds deterministic per-owner
file counts and a coverage percentage.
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
    "OwnershipReport",
    "audit_ownership",
    "coverage_percent",
    "is_valid_owner",
    "owner_file_counts",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class OwnershipReport:
    """Audit plus per-owner file counts.

    ``owner_counts`` maps each owner to the number of owned paths it is
    responsible for (a path with several owners counts once for each), sorted
    by owner name.  ``percent`` is the exact coverage percentage.
    """

    audit: CodeownersAudit
    owner_counts: dict[str, int]
    percent: Fraction


def owner_file_counts(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, int]:
    """Return ``{owner: count}`` of owned files, sorted by owner name."""
    rules = tuple(rules)
    counts: dict[str, int] = {}
    for path in sorted(set(paths)):
        for owner in resolve_owners(rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return {owner: counts[owner] for owner in sorted(counts)}


def coverage_percent(audit: CodeownersAudit) -> Fraction:
    """Return the owned share of tracked paths as a percentage (100 if none)."""
    return audit.coverage * 100


def audit_ownership(content: str, tracked_paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text and count owned files per owner."""
    paths = list(tracked_paths)
    audit = audit_codeowners(content, paths)
    counts = owner_file_counts(audit.rules, audit.owned)
    return OwnershipReport(audit, counts, coverage_percent(audit))
