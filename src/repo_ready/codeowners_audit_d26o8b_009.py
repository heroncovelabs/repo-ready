"""CODEOWNERS coverage auditor with per-owner counts and coverage percentage.

Builds on :mod:`repo_ready.codeowners` (parser, last-match-wins resolution,
invalid-owner and shadowed-rule detection) and adds deterministic per-owner
file counts and a coverage percentage for a repository file list.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import (
    CodeownersIssue,
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)
from .models import repo_path

__all__ = [
    "CoverageReport",
    "audit_coverage",
    "coverage_percent",
    "owner_file_counts",
    "parse_codeowners",
    "resolve_owners",
    "is_valid_owner",
]


@dataclass(frozen=True)
class CoverageReport:
    """Coverage of a repository file list by a CODEOWNERS file.

    ``owner_counts`` maps each owner to the number of de-duplicated files it
    owns, sorted by owner name. ``coverage`` is the owned percentage (0-100,
    two decimals); it is ``100.0`` when there are no files.
    """

    total_files: int
    owned_files: tuple[str, ...]
    unowned_files: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage: float
    dead_rules: tuple[CodeownersIssue, ...]
    invalid_owners: tuple[CodeownersIssue, ...]


def coverage_percent(owned: int, total: int) -> float:
    """Return ``owned / total`` as a percentage rounded to two decimals.

    Returns ``100.0`` when ``total`` is zero. Raises ``ValueError`` for
    negative counts or when ``owned`` exceeds ``total``.
    """
    if owned < 0 or total < 0:
        raise ValueError("file counts must not be negative")
    if owned > total:
        raise ValueError("owned files cannot exceed total files")
    if total == 0:
        return 100.0
    return round(owned * 100 / total, 2)


def owner_file_counts(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> tuple[tuple[str, int], ...]:
    """Return ``(owner, file_count)`` pairs sorted by owner name.

    Each unique path is counted once for every owner that the winning rule
    assigns to it.
    """
    rule_list = tuple(rules)
    counts: dict[str, int] = {}
    for path in sorted(set(map(repo_path, paths))):
        for owner in resolve_owners(rule_list, path):
            counts[owner] = counts.get(owner, 0) + 1
    return tuple(sorted(counts.items()))


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit a CODEOWNERS ``content`` against repository file ``paths``."""
    unique = sorted(set(map(repo_path, paths)))
    audit = audit_codeowners(content, unique)
    rules = audit.rules
    return CoverageReport(
        total_files=len(unique),
        owned_files=audit.owned,
        unowned_files=audit.unowned,
        owner_counts=owner_file_counts(rules, unique),
        coverage=coverage_percent(len(audit.owned), len(unique)),
        dead_rules=tuple(i for i in audit.issues if i.kind == "shadowed"),
        invalid_owners=tuple(i for i in audit.issues if i.kind == "invalid-owner"),
    )
