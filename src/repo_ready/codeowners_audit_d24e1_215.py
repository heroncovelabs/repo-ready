"""CODEOWNERS parsing, path matching, and unowned-file coverage auditing.

Builds on :mod:`repo_ready.codeowners` (parser, last-match-wins resolution,
invalid-handle and shadowed-rule detection) and adds deterministic per-owner
file counts and a coverage percentage.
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
from .models import repo_path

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


def owner_file_counts(content: str, tracked_paths: Iterable[str]) -> dict[str, int]:
    """Return how many tracked files each owner effectively owns.

    Paths are de-duplicated and resolved with last-match-wins semantics; a file
    with several owners counts once for each of them.  Unowned files are not
    counted.  Keys are sorted, so the result is deterministic.
    """
    audit = audit_codeowners(content, tracked_paths)
    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(audit.rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return {owner: counts[owner] for owner in sorted(counts)}


def coverage_percent(audit: CodeownersAudit) -> float:
    """Return the owned share of tracked paths as a percentage rounded to 2 places.

    An audit with no tracked paths is 100.0, matching ``CodeownersAudit.coverage``.
    """
    return round(float(audit.coverage * 100), 2)
