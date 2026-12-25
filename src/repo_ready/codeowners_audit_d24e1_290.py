"""CODEOWNERS parsing, path resolution, and unowned-file coverage auditing.

Builds on :mod:`repo_ready.codeowners` and adds deterministic per-owner file
counts and a coverage percentage on top of :func:`audit_codeowners`.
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

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "CoverageReport",
    "audit_codeowners",
    "build_coverage_report",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class CoverageReport:
    """Per-owner file counts and coverage for a repository file list.

    ``owner_counts`` is sorted by owner handle and lists every file once per
    owner, so a file co-owned by two owners counts for both.  ``percent`` is
    the owned share of all distinct files, rounded to two decimals (``100.0``
    when there are no files).
    """

    owner_counts: tuple[tuple[str, int], ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    percent: float


def build_coverage_report(content: str, tracked_paths: Iterable[str]) -> CoverageReport:
    """Return deterministic owner counts and coverage for ``tracked_paths``."""
    rules = parse_codeowners(content)
    audit = audit_codeowners(content, tracked_paths)

    counts: Counter[str] = Counter()
    for path in audit.owned:
        for owner in resolve_owners(rules, path):
            counts[owner] += 1

    percent = round(float(audit.coverage * 100), 2)
    return CoverageReport(
        owner_counts=tuple(sorted(counts.items())),
        owned=audit.owned,
        unowned=audit.unowned,
        percent=percent,
    )
