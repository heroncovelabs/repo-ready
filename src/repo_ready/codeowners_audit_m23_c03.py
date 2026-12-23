"""CODEOWNERS coverage auditor with per-owner file counts.

Builds on :mod:`repo_ready.codeowners` for parsing, last-match-wins
resolution, and issue detection (invalid owner handles, shadowed dead rules,
unowned paths), and adds deterministic per-owner file counts plus a coverage
percentage.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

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
    "CodeownersCoverage",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "coverage_report",
    "is_valid_owner",
    "owner_file_counts",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class CodeownersCoverage:
    """Coverage summary for a repository file list.

    ``owner_counts`` holds ``(owner, file_count)`` pairs sorted by owner; a
    file with several owners is counted once for each of them.
    ``coverage_percent`` is the owned share of tracked paths, rounded to two
    decimals, and ``100.0`` when there are no tracked paths.
    """

    audit: CodeownersAudit
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def unowned(self) -> tuple[str, ...]:
        return self.audit.unowned

    @property
    def issues(self) -> tuple[CodeownersIssue, ...]:
        return self.audit.issues


def owner_file_counts(content: str, tracked_paths: Iterable[str]) -> tuple[tuple[str, int], ...]:
    """Return ``(owner, file_count)`` pairs for owned files, sorted by owner."""
    rules = parse_codeowners(content)
    counts: dict[str, int] = {}
    for path in sorted(set(map(repo_path, tracked_paths))):
        for owner in resolve_owners(rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return tuple(sorted(counts.items()))


def coverage_report(content: str, tracked_paths: Iterable[str]) -> CodeownersCoverage:
    """Audit ``content`` against ``tracked_paths`` and summarise ownership."""
    paths = list(tracked_paths)
    audit = audit_codeowners(content, paths)
    percent = round(float(audit.coverage) * 100, 2)
    return CodeownersCoverage(audit, owner_file_counts(content, paths), percent)
