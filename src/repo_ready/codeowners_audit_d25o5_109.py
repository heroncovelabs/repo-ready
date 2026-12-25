"""CODEOWNERS audit helpers: per-owner file counts and coverage percentage.

Parsing, precedence (last match wins), anchoring, invalid-owner detection and
shadowed-rule detection are provided by :mod:`repo_ready.codeowners`.  This
module adds deterministic per-owner file counts and a coverage percentage on
top of that engine.
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import (
    CodeownersAudit,
    CodeownersRule,
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)
from .models import repo_path

__all__ = [
    "CodeownersAudit",
    "CodeownersRule",
    "audit_codeowners",
    "coverage_percent",
    "owner_file_counts",
    "parse_codeowners",
    "resolve_owners",
]


def owner_file_counts(content: str, tracked_paths: Iterable[str]) -> dict[str, int]:
    """Return the number of de-duplicated tracked files owned by each owner.

    A file counts once for every owner of its winning rule.  Owners are listed
    in sorted order so the result is deterministic.  Unowned files are not
    counted.
    """
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, tracked_paths)))
    counts: dict[str, int] = {}
    for path in paths:
        for owner in sorted(set(resolve_owners(rules, path))):
            counts[owner] = counts.get(owner, 0) + 1
    return {owner: counts[owner] for owner in sorted(counts)}


def coverage_percent(audit: CodeownersAudit) -> float:
    """Return the owned share of tracked paths as a percentage rounded to 2 dp.

    Returns ``100.0`` when there are no tracked paths.
    """
    return round(float(audit.coverage) * 100, 2)
