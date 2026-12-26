"""Resolve CODEOWNERS ownership for a repository file list and audit coverage.

This module builds on :mod:`repo_ready.codeowners` (parsing and GitHub's
last-match-wins matching) and adds a report suitable for CI gates:

* ``effective_owners``: for every tracked path, the owners of its winning rule
  (an empty tuple when the path is unowned).
* ``owned`` / ``unowned``: sorted partition of the de-duplicated paths.
* ``owner_counts``: how many owned files each owner is effective for, sorted by
  owner handle.  A file with several owners counts once for each of them.
* ``issues``: ``invalid-owner`` and ``shadowed`` (dead rule) findings.
* ``coverage_percent``: ``100 * owned / total`` rounded to two decimals; ``100.0``
  when there are no tracked paths.

Tracked paths are normalised with :func:`repo_path`, so ``./a.py`` and ``a.py``
are the same file.  Results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .codeowners import (
    CodeownersIssue,
    CodeownersRule,
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)
from .models import repo_path

__all__ = ["OwnershipReport", "audit_ownership", "parse_rules"]


def parse_rules(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS ``content`` into rules in file order.

    Comments and blank lines are skipped; ``\\#`` escapes a leading hash.
    Raises ``TypeError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError(f"CODEOWNERS content must be a string, got {type(content).__name__}")
    return parse_codeowners(content)


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; see the module docstring for fields."""

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    effective_owners: dict[str, tuple[str, ...]] = field(default_factory=dict)
    owned: tuple[str, ...] = ()
    unowned: tuple[str, ...] = ()
    owner_counts: dict[str, int] = field(default_factory=dict)
    coverage_percent: float = 100.0

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def invalid_owner_handles(self) -> tuple[str, ...]:
        """Return the sorted, de-duplicated invalid owner tokens in the rules."""
        return tuple(sorted({token for rule in self.rules for token in rule.invalid_owners}))

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def _normalise_paths(tracked_paths: Iterable[str]) -> list[str]:
    paths = set()
    for raw in tracked_paths:
        if not isinstance(raw, str):
            raise TypeError(f"tracked path must be a string, got {type(raw).__name__}")
        if not raw.strip():
            raise ValueError("tracked path must not be empty")
        normalised = repo_path(raw)
        if normalised == ".":
            raise ValueError(f"tracked path must name a file: {raw!r}")
        paths.add(normalised)
    return sorted(paths)


def audit_ownership(content: str, tracked_paths: Iterable[str]) -> OwnershipReport:
    """Resolve owners of ``tracked_paths`` under CODEOWNERS ``content`` and audit them.

    Raises ``TypeError`` when ``content`` or a path is not a string, and
    ``ValueError`` for empty paths, absolute paths, paths escaping the
    repository, or the repository root itself.
    """
    if not isinstance(content, str):
        raise TypeError(f"CODEOWNERS content must be a string, got {type(content).__name__}")
    paths = _normalise_paths(tracked_paths)

    audit = audit_codeowners(content, paths)
    effective = {path: resolve_owners(audit.rules, path) for path in paths}

    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in effective[path]:
            counts[owner] = counts.get(owner, 0) + 1

    coverage_percent = round(float(100 * audit.coverage), 2)
    return OwnershipReport(
        rules=audit.rules,
        issues=audit.issues,
        effective_owners=effective,
        owned=audit.owned,
        unowned=audit.unowned,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage_percent,
    )
