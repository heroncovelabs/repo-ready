"""Audit ``CODEOWNERS`` coverage for a repository file list.

Parsing, pattern matching and *last match wins* precedence come from
:mod:`repo_ready.codeowners`.  This module adds the effective owners of every
file, per-owner file counts, a coverage percentage, and the rules that are dead
for the given files.

Rules with an invalid owner handle are ignored when resolving owners, as on
GitHub.  A dead rule is reported as *shadowed* when it matches files but later
rules override it for all of them, and as *unmatched* when it matches none.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)
from .models import repo_path

__all__ = [
    "CodeownersCoverage",
    "CodeownersRule",
    "InvalidOwner",
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_file_owners",
    "resolve_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token and the 1-based line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CodeownersCoverage:
    """Result of :func:`audit_coverage`.

    ``file_owners`` pairs every de-duplicated path with its effective owners,
    sorted by path.  ``owner_counts`` pairs every owner of at least one file
    with its file count, sorted by owner; a file with several owners counts
    once for each.  The rule and issue tuples are in file order.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    owner_counts: tuple[tuple[str, int], ...]
    shadowed_rules: tuple[CodeownersRule, ...]
    unmatched_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]

    @property
    def total_files(self) -> int:
        return len(self.file_owners)

    @property
    def unowned(self) -> tuple[str, ...]:
        """Return the paths without an effective owner, sorted."""
        return tuple(path for path, owners in self.file_owners if not owners)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share as a percentage rounded to two decimals.

        An empty file list counts as fully covered (``100.0``).
        """
        if not self.total_files:
            return 100.0
        return float(round(Fraction(self.owned_files * 100, self.total_files), 2))


def resolve_file_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return ``(path, owners)`` for each distinct path, sorted by path.

    Raises ``TypeError`` when ``paths`` is a single string, and ``ValueError``
    for paths that are empty, absolute, or escape the repository.
    """
    ordered = tuple(rules)
    return tuple((path, resolve_owners(ordered, path)) for path in _file_paths(paths))


def audit_coverage(content: str, paths: Iterable[str]) -> CodeownersCoverage:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Raises the same errors as :func:`resolve_file_owners`.
    """
    files = _file_paths(paths)
    audit = audit_codeowners(content, files)
    file_owners = resolve_file_owners(audit.rules, files)
    counts = Counter(owner for _, owners in file_owners for owner in set(owners))
    shadowed_lines = {issue.line for issue in audit.issues if issue.kind == "shadowed"}
    return CodeownersCoverage(
        file_owners=file_owners,
        owner_counts=tuple(sorted(counts.items())),
        shadowed_rules=tuple(r for r in audit.rules if r.line in shadowed_lines),
        unmatched_rules=tuple(
            rule
            for rule in audit.rules
            if not rule.invalid_owners and not any(map(rule.matches, files))
        ),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in audit.rules
            for owner in rule.invalid_owners
        ),
    )


def _file_paths(paths: Iterable[str]) -> tuple[str, ...]:
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of paths, not a single string")
    files = set()
    for path in paths:
        normalized = repo_path(path)
        if normalized == ".":
            raise ValueError(f"path must name a file: {path!r}")
        files.add(normalized)
    return tuple(sorted(files))
