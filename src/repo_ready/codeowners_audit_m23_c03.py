"""Audit ``CODEOWNERS`` coverage over a list of repository files.

Parsing, pattern matching and owner validation are shared with
:mod:`repo_ready.codeowners`, so both modules follow the same GitHub semantics:
comments are ignored, the last matching rule wins, a line with an invalid owner
is skipped, and a rule without owners leaves matching files unowned.

:func:`audit_coverage` adds the effective owners of every file, the number of
files per owner and the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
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
    "CodeownersIssue",
    "CodeownersRule",
    "CoverageReport",
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``effective_owners`` holds ``(path, owners)`` pairs sorted by path, with
    ``()`` for unowned files.  ``unowned`` is sorted.  ``dead_rules`` holds one
    ``"shadowed"`` issue per rule that matches listed files but wins for none,
    in line order.  ``invalid_owners`` holds ``(line, token)`` pairs in file
    order.  ``owner_counts`` holds ``(owner, files)`` pairs sorted by owner; a
    file with several owners counts once for each of them.
    ``coverage_percent`` is the share of owned files, from 0 to 100, rounded to
    two decimals, and 100 when there are no files.
    """

    effective_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[CodeownersIssue, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against repository ``files``.

    Paths are normalized and de-duplicated.  Raises ``TypeError`` when ``files``
    is a single string, and ``ValueError`` for a path that is absolute, leaves
    the repository or names the repository root.
    """
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths = sorted(set(map(repo_path, files)))
    if "." in paths:
        raise ValueError("path must name a file, not the repository root")

    audit = audit_codeowners(content, paths)
    effective = tuple((path, resolve_owners(audit.rules, path)) for path in paths)
    counts = Counter(owner for _, owners in effective for owner in set(owners))
    percent = round(100 * len(audit.owned) / audit.total, 2) if audit.total else 100.0

    return CoverageReport(
        effective_owners=effective,
        unowned=audit.unowned,
        dead_rules=tuple(issue for issue in audit.issues if issue.kind == "shadowed"),
        invalid_owners=tuple(
            (rule.line, owner) for rule in audit.rules for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=percent,
    )
