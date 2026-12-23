"""Audit ``CODEOWNERS`` coverage with per-owner file counts.

Parsing, pattern matching (comments, directory prefixes, anchored and
unanchored globs), *last match wins* precedence, invalid owner handles and
shadowed rules all come from :mod:`repo_ready.codeowners`.  This module adds
the effective owners of every listed file, per-owner file counts and a coverage
percentage.
"""

from __future__ import annotations

from collections import Counter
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
    "CodeownersCoverage",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_coverage",
    "parse_codeowners",
    "resolve_file_owners",
    "resolve_owners",
]


@dataclass(frozen=True)
class CodeownersCoverage:
    """Result of :func:`audit_coverage`.

    ``file_owners`` pairs each de-duplicated path with its effective owners,
    sorted by path.  ``owner_counts`` pairs each effective owner with the number
    of files it owns, sorted by owner.  ``issues`` holds ``"invalid-owner"`` and
    ``"shadowed"`` problems sorted by line.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    owner_counts: tuple[tuple[str, int], ...]
    unowned: tuple[str, ...]
    issues: tuple[CodeownersIssue, ...]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files, ``0``-``100``, to two decimals.

        An empty file list counts as fully covered (``100.0``).
        """
        total = len(self.file_owners)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def resolve_file_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return ``(path, owners)`` for each distinct path, sorted by path.

    Unowned paths have ``()`` as owners.  Raises ``TypeError`` when ``paths`` is
    a single string and ``ValueError`` for a path outside the repository.
    """
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of paths, not a single string")
    ordered = tuple(rules)
    return tuple(
        (path, resolve_owners(ordered, path)) for path in sorted(set(map(repo_path, paths)))
    )


def audit_coverage(content: str, paths: Iterable[str]) -> CodeownersCoverage:
    """Audit ``CODEOWNERS`` text against a repository file list.

    A file with several owners counts once for each of them; an owner repeated
    on one line is counted once.  Raises like :func:`resolve_file_owners`.
    """
    file_owners = resolve_file_owners(parse_codeowners(content), paths)
    audit = audit_codeowners(content, (path for path, _ in file_owners))
    counts = Counter(owner for _, owners in file_owners for owner in set(owners))
    return CodeownersCoverage(
        file_owners, tuple(sorted(counts.items())), audit.unowned, audit.issues
    )
