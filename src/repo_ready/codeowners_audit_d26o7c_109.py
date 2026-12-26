"""CODEOWNERS audit with deterministic per-owner counts and coverage percent.

Builds on :mod:`repo_ready.codeowners` (parsing, last-match-wins resolution,
invalid-owner and shadowed-rule detection) and adds:

- :func:`owner_file_counts` - number of owned files per owner, sorted by owner;
- :func:`coverage_percent` - share of tracked files with an effective owner,
  as a percentage rounded to two decimals (``100.0`` when there are no files).
"""

from __future__ import annotations

from collections.abc import Iterable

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
    "audit_codeowners",
    "coverage_percent",
    "is_valid_owner",
    "owner_file_counts",
    "parse_codeowners",
    "resolve_owners",
]


def owner_file_counts(
    rules: Iterable[CodeownersRule], owned_paths: Iterable[str]
) -> dict[str, int]:
    """Return ``{owner: file count}`` for ``owned_paths``, owners sorted.

    A file owned by several owners (``@a @b``) counts once for each of them.
    Paths without an effective owner are ignored.
    """
    rule_list = tuple(rules)
    counts: dict[str, int] = {}
    for path in owned_paths:
        for owner in resolve_owners(rule_list, path):
            counts[owner] = counts.get(owner, 0) + 1
    return {owner: counts[owner] for owner in sorted(counts)}


def coverage_percent(audit: CodeownersAudit) -> float:
    """Return the owned share of tracked files as a percentage (two decimals).

    Returns ``100.0`` when the audit has no tracked files.
    """
    if not audit.total:
        return 100.0
    return round(len(audit.owned) * 100 / audit.total, 2)
