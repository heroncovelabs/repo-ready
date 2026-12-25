"""CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Builds on :mod:`repo_ready.codeowners` (last match wins, anchored vs unanchored
patterns, shadowed-rule detection) and adds deterministic per-owner file counts
and a coverage percentage.
"""

from __future__ import annotations

from collections import Counter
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
    "CodeownersCoverage",
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "coverage_report",
    "is_valid_owner",
    "owner_file_counts",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class CodeownersCoverage:
    """Audit plus per-owner file counts.

    ``owner_counts`` is sorted by descending count then owner name; a file with
    several owners counts once for each of them.
    """

    audit: CodeownersAudit
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def dead_rules(self) -> tuple[CodeownersIssue, ...]:
        return tuple(i for i in self.audit.issues if i.kind == "shadowed")

    @property
    def invalid_owner_issues(self) -> tuple[CodeownersIssue, ...]:
        return tuple(i for i in self.audit.issues if i.kind == "invalid-owner")

    @property
    def unowned(self) -> tuple[str, ...]:
        return self.audit.unowned

    @property
    def coverage_percent(self) -> float:
        return round(float(self.audit.coverage) * 100, 2)


def owner_file_counts(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> tuple[tuple[str, int], ...]:
    """Return ``(owner, file_count)`` pairs, most files first, ties by name."""
    rules = tuple(rules)
    counts: Counter[str] = Counter()
    for path in sorted(set(map(repo_path, paths))):
        counts.update(set(resolve_owners(rules, path)))
    return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def coverage_report(content: str, tracked_paths: Iterable[str]) -> CodeownersCoverage:
    """Audit ``content`` against ``tracked_paths`` and count files per owner."""
    paths = tuple(tracked_paths)
    audit = audit_codeowners(content, paths)
    return CodeownersCoverage(audit, owner_file_counts(audit.rules, paths))
