"""CODEOWNERS coverage auditor with per-owner file counts.

This module builds on :mod:`repo_ready.codeowners`, which implements the
GitHub ``CODEOWNERS`` grammar (comments, anchored and unanchored patterns,
globs, last-match-wins precedence and owner validation).  It adds an audit of
a repository file list that reports:

* ``owner_counts``: how many de-duplicated tracked files each valid owner
  owns, keyed by owner and sorted by owner name;
* ``unowned``: sorted tracked paths that resolve to no owner (no matching
  valid rule, or the winning rule lists no owners);
* ``invalid_owners``: ``(line, token)`` pairs for malformed owner handles;
* ``dead_rules``: ``(line, pattern)`` pairs for valid rules that match tracked
  files but never win for any of them;
* ``coverage_percent``: owned files as a percentage of tracked files, rounded
  to two decimals (``100.0`` when there are no tracked files).

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .codeowners import audit_codeowners, parse_codeowners, resolve_owners
from .models import repo_path

__all__ = ["CoverageReport", "audit_coverage", "resolve_file_owners"]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; all tuples and dicts are sorted."""

    total_files: int
    owned_files: int
    unowned: tuple[str, ...]
    owner_counts: dict[str, int] = field(default_factory=dict)
    invalid_owners: tuple[tuple[int, str], ...] = ()
    dead_rules: tuple[tuple[int, str], ...] = ()
    coverage_percent: float = 100.0

    @property
    def ok(self) -> bool:
        """Return ``True`` when every file is owned and no rule is invalid or dead."""
        return not (self.unowned or self.invalid_owners or self.dead_rules)


def _normalise_paths(tracked_paths: Iterable[str]) -> list[str]:
    """Return sorted, de-duplicated repository paths, validating each entry."""
    paths: set[str] = set()
    for raw in tracked_paths:
        if not isinstance(raw, str):
            raise TypeError("tracked paths must be strings")
        if not raw.strip():
            raise ValueError("tracked paths must not be empty")
        paths.add(repo_path(raw))
    return sorted(paths)


def resolve_file_owners(
    content: str, tracked_paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return the effective owners of each tracked path.

    The result maps every de-duplicated path, in sorted order, to its owner
    tuple from the last matching valid rule; unowned paths map to ``()``.
    Raises the same errors as :func:`audit_coverage`.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    rules = parse_codeowners(content)
    return {path: resolve_owners(rules, path) for path in _normalise_paths(tracked_paths)}


def audit_coverage(content: str, tracked_paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against ``tracked_paths``.

    ``tracked_paths`` is a list of repository file paths; duplicates and
    differently spelled forms of one path are counted once.  Raises
    ``TypeError`` when ``content`` is not a string or a path is not a string,
    and ``ValueError`` when a path is empty or whitespace-only.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")

    ordered = _normalise_paths(tracked_paths)

    rules = parse_codeowners(content)
    audit = audit_codeowners(content, ordered)

    owner_counts: dict[str, int] = {}
    unowned: list[str] = []
    owned_files = 0
    for path in ordered:
        owners = resolve_owners(rules, path)
        if not owners:
            unowned.append(path)
            continue
        owned_files += 1
        for owner in owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    by_line = {rule.line: rule for rule in rules}
    invalid_owners = tuple(
        (rule.line, token) for rule in rules for token in rule.invalid_owners
    )
    dead_rules = tuple(
        (issue.line, by_line[issue.line].pattern)
        for issue in audit.issues
        if issue.kind == "shadowed"
    )

    total = len(ordered)
    coverage = round(100 * owned_files / total, 2) if total else 100.0
    return CoverageReport(
        total_files=total,
        owned_files=owned_files,
        unowned=tuple(unowned),
        owner_counts={owner: owner_counts[owner] for owner in sorted(owner_counts)},
        invalid_owners=invalid_owners,
        dead_rules=dead_rules,
        coverage_percent=float(coverage),
    )
