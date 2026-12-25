"""Audit how well a GitHub ``CODEOWNERS`` file covers a repository file list.

Parsing, pattern matching and owner validation are those of
:mod:`repo_ready.codeowners`, so both modules always agree:

- ``#`` starts a comment and ``\\#`` escapes a pattern beginning with ``#``;
- patterns containing a ``/`` (other than a trailing one) are anchored at the
  repository root, others match at any depth;
- a trailing ``/`` is a directory prefix, ``*`` and ``?`` stay within one path
  segment and ``**`` spans directories;
- the last matching rule wins, a rule without owners leaves paths unowned, and
  a line with an invalid owner is skipped entirely, as on GitHub.

On top of that, this module reports the effective owners of every file, dead
(fully shadowed) rules, invalid owner handles, per-owner file counts and the
coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "is_valid_owner",
    "match_path",
    "parse_codeowners",
    "resolve_file_owners",
]


@dataclass(frozen=True)
class DeadRule:
    """A rule that matches files but never wins for any of them.

    ``shadowed_by`` holds the sorted line numbers of the overriding rules.
    """

    line: int
    pattern: str
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not a user, team, or email address."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``file_owners`` pairs each de-duplicated file with its effective owners,
    sorted by path.  ``owner_counts`` pairs each effective owner with the number
    of files it owns, sorted by owner; a co-owned file counts once for each of
    its owners.  ``dead_rules`` and ``invalid_owners`` are in line order.
    """

    file_owners: tuple[tuple[str, tuple[str, ...]], ...]
    owner_counts: tuple[tuple[str, int], ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]

    @property
    def unowned(self) -> tuple[str, ...]:
        """Return the sorted files that have no effective owner."""
        return tuple(path for path, owners in self.file_owners if not owners)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files, 0 to 100, rounded to two places.

        An empty file list counts as fully covered (``100.0``).
        """
        total = len(self.file_owners)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    Raises ``ValueError`` for a path that is not a repository-relative file.
    """
    return CodeownersRule(1, pattern, ()).matches(_file_path(path))


def resolve_file_owners(
    rules: Iterable[CodeownersRule], files: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each file to its effective owners, ``()`` when it is unowned.

    Keys are normalized, de-duplicated and in sorted order.  Raises
    ``TypeError`` when ``files`` is a single string and ``ValueError`` for a
    path that is not a repository-relative file.
    """
    ordered = tuple(rules)
    result = {}
    for path in _file_paths(files):
        winner = _winner(ordered, path)
        result[path] = winner.owners if winner else ()
    return result


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository's file list.

    A valid rule is dead when it matches at least one of ``files`` but later
    rules override it for all of them; a rule matching no file is not reported.
    Raises the same errors as :func:`resolve_file_owners`.
    """
    rules = parse_codeowners(content)
    paths = _file_paths(files)
    winners = {path: _winner(rules, path) for path in paths}

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        overriding = [winners[path] for path in paths if rule.matches(path)]
        if overriding and all(winner is not rule for winner in overriding):
            lines = tuple(sorted({winner.line for winner in overriding}))
            dead.append(DeadRule(rule.line, rule.pattern, lines))

    file_owners = tuple(
        (path, winner.owners if winner else ()) for path, winner in winners.items()
    )
    counts = Counter(owner for _, owners in file_owners for owner in set(owners))
    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )
    return CoverageReport(file_owners, tuple(sorted(counts.items())), tuple(dead), invalid)


def _winner(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _file_path(path: str) -> str:
    normalized = repo_path(path)
    if normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


def _file_paths(files: Iterable[str]) -> list[str]:
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    return sorted({_file_path(path) for path in files})
