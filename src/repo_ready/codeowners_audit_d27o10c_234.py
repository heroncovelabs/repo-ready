"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

Parsing, last-match-wins resolution, invalid-owner detection, and shadowed
(dead) rule detection come from :mod:`repo_ready.codeowners`; this module
exposes them under one name and adds the per-owner coverage report.

Comments: a ``#`` token starts an inline comment, so in
``*.js @js-owner #This is an inline comment.`` the owner is ``@js-owner`` and
the trailing words are neither owners nor errors.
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
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class CoverageReport:
    """Per-owner file counts and coverage for a set of tracked paths.

    ``owner_counts`` is a tuple of ``(owner, file_count)`` pairs sorted by
    owner handle; a file is counted once for each owner of its winning rule.
    ``coverage_percent`` is ``owned * 100 / total`` rounded to two decimals,
    and ``100.0`` when there are no tracked paths.
    """

    total: int
    owned: int
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float
    issues: tuple[CodeownersIssue, ...]


def audit_coverage(content: str, tracked_paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text and summarise ownership per owner.

    Output is deterministic: paths are de-duplicated and sorted, and owner
    counts are sorted by handle.
    """
    audit = audit_codeowners(content, tracked_paths)
    rules = audit.rules
    counts: Counter[str] = Counter()
    for path in audit.owned:
        counts.update(set(resolve_owners(rules, path)))
    percent = round(float(audit.coverage) * 100, 2)
    return CoverageReport(
        total=audit.total,
        owned=len(audit.owned),
        unowned=audit.unowned,
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=percent,
        issues=audit.issues,
    )
