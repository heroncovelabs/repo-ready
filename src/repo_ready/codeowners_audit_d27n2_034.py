"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

This module is the public entry point for the CODEOWNERS audit.  Parsing and
path matching are delegated to :mod:`repo_ready.codeowners`, which implements:

- comments (full-line ``#`` and inline ``# ...`` after a rule), blank lines,
  and ``\\#`` escapes for patterns starting with ``#``;
- directory prefixes, anchored (``/docs/``) and unanchored (``docs/``) patterns,
  ``*``, ``?`` and ``**`` glob wildcards;
- last-match-wins precedence, where a rule without owners clears ownership;
- invalid owner handles (lines with one are skipped when resolving).

On top of that this module adds :func:`audit_repository`, which reports, for a
list of tracked files, the effective owner of every file, the unowned files,
shadowed dead rules, invalid owner handles, deterministic per-owner file counts,
and the coverage percentage.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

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
    "CodeownersReport",
    "CodeownersRule",
    "audit_repository",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class CodeownersReport:
    """Coverage report for a set of tracked files.

    ``owners`` maps each path to its effective owners (empty when unowned).
    ``owner_counts`` maps every owner that owns at least one file to the number
    of files it owns; it is sorted by owner handle, so output is deterministic.
    ``coverage_percent`` is the owned share of tracked files, rounded to two
    decimals (``100.0`` when there are no tracked files).
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owners: dict[str, tuple[str, ...]] = field(default_factory=dict)
    owned: tuple[str, ...] = ()
    unowned: tuple[str, ...] = ()
    owner_counts: dict[str, int] = field(default_factory=dict)
    coverage_percent: float = 100.0

    @property
    def invalid_owners(self) -> tuple[CodeownersIssue, ...]:
        """Issues for rules that contain invalid owner handles."""
        return tuple(issue for issue in self.issues if issue.kind == "invalid-owner")

    @property
    def shadowed_rules(self) -> tuple[CodeownersIssue, ...]:
        """Issues for valid rules that never win for any tracked file."""
        return tuple(issue for issue in self.issues if issue.kind == "shadowed")

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every file is owned."""
        return not self.issues and not self.unowned


def audit_repository(content: str, tracked_paths: Iterable[str]) -> CodeownersReport:
    """Audit CODEOWNERS ``content`` against ``tracked_paths``.

    Paths are normalized with :func:`repo_path` and de-duplicated, so the
    result does not depend on input order.  Raises ``ValueError`` for paths
    that are absolute or escape the repository.
    """
    base: CodeownersAudit = audit_codeowners(content, tracked_paths)
    owners = {path: resolve_owners(base.rules, path) for path in base.owned + base.unowned}

    counts: dict[str, int] = {}
    for path in base.owned:
        for owner in owners[path]:
            counts[owner] = counts.get(owner, 0) + 1

    total = base.total
    percent = round(100 * len(base.owned) / total, 2) if total else 100.0
    return CodeownersReport(
        rules=base.rules,
        issues=base.issues,
        owners=owners,
        owned=base.owned,
        unowned=base.unowned,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=percent,
    )
