"""CODEOWNERS coverage auditor: effective owners, per-owner counts, coverage.

Builds on :mod:`repo_ready.codeowners` (parsing, last-match-wins matching,
invalid-owner and shadowed-rule detection) and adds deterministic per-owner
file counts and a coverage percentage.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import (
    CodeownersIssue,
    CodeownersRule,
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)
from .models import repo_path

__all__ = [
    "CoverageReport",
    "audit_coverage",
    "effective_owners",
    "parse_codeowners",
]


@dataclass(frozen=True)
class CoverageReport:
    """Deterministic coverage summary for a file list."""

    rules: tuple[CodeownersRule, ...]
    owners_by_path: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[CodeownersIssue, ...]
    invalid_owners: tuple[CodeownersIssue, ...]
    owner_counts: tuple[tuple[str, int], ...]
    total: int
    owned: int

    @property
    def coverage_percent(self) -> float:
        """Percentage of files with an owner, rounded to 2 places; 100.0 if empty."""
        if not self.total:
            return 100.0
        return round(100.0 * self.owned / self.total, 2)


def effective_owners(content: str, paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each (normalised, de-duplicated, sorted) path to its effective owners."""
    rules = parse_codeowners(content)
    return {p: resolve_owners(rules, p) for p in sorted(set(map(repo_path, paths)))}


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit CODEOWNERS ``content`` against the repository file list ``paths``.

    A file counts toward every owner of its winning rule. Owner counts are
    sorted by count descending, then owner name.
    """
    paths = list(paths)
    audit = audit_codeowners(content, paths)
    resolved = effective_owners(content, paths)
    counts: dict[str, int] = {}
    for owners in resolved.values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1
    return CoverageReport(
        rules=audit.rules,
        owners_by_path=tuple(resolved.items()),
        unowned=audit.unowned,
        dead_rules=tuple(i for i in audit.issues if i.kind == "shadowed"),
        invalid_owners=tuple(i for i in audit.issues if i.kind == "invalid-owner"),
        owner_counts=tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        total=audit.total,
        owned=len(audit.owned),
    )
