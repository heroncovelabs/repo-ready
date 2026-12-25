"""Audit how well a GitHub ``CODEOWNERS`` file covers a list of repository files.

Parsing, owner validation and pattern matching are shared with
:mod:`repo_ready.codeowners`, so both modules agree on the syntax: ``#``
comments, ``dir/`` directory prefixes, ``*``, ``?`` and ``**`` globs, and
patterns anchored at the root when they contain a non-trailing ``/``.  The last
matching rule wins.  As on GitHub, a line with an invalid owner handle is skipped
when resolving, and a matching rule without owners leaves a path unowned.

:func:`audit_ownership` adds the effective owners of every file, dead rules,
invalid owner handles, per-owner file counts and a coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "DeadRule",
    "FileOwnership",
    "InvalidOwner",
    "OwnershipReport",
    "audit_ownership",
    "is_valid_owner",
    "match_path",
    "parse_codeowners",
]


@dataclass(frozen=True)
class FileOwnership:
    """Effective owners of one file.

    ``line`` is the line of the winning rule, or ``None`` when no rule matches.
    ``owners`` is empty for an unowned file.
    """

    path: str
    owners: tuple[str, ...]
    line: int | None


@dataclass(frozen=True)
class DeadRule:
    """A rule that can never take effect because later rules shadow it."""

    line: int
    pattern: str
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not a user, team, or email address."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``files`` is sorted by path, ``dead_rules`` by line, ``invalid_owners`` by
    line and then token order, and ``owner_counts`` by owner.
    ``coverage_percent`` is rounded to two decimals and is ``100.0`` when there
    are no files.
    """

    files: tuple[FileOwnership, ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches file ``path``.

    Raises ``ValueError`` when ``path`` is not repository-relative.
    """
    return CodeownersRule(1, pattern, ()).matches(repo_path(path))


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Paths are normalized and de-duplicated.  A rule is dead when it matches at
    least one file but wins none, or when a later rule repeats its exact
    pattern.  Rules with invalid owners are reported only as invalid.

    Raises ``TypeError`` when ``content`` is not a string or ``files`` is a
    single string, and ``ValueError`` for a path that is not repository-relative.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a string")

    rules = parse_codeowners(content)
    valid = tuple(rule for rule in rules if not rule.invalid_owners)
    paths = sorted(set(map(repo_path, files)))

    ownership = []
    matched_winners: dict[int, set[int]] = {}
    for path in paths:
        matching = [rule for rule in valid if rule.matches(path)]
        winner = matching[-1] if matching else None
        for rule in matching:
            matched_winners.setdefault(rule.line, set()).add(matching[-1].line)
        ownership.append(
            FileOwnership(
                path,
                winner.owners if winner else (),
                winner.line if winner else None,
            )
        )

    last_line = {rule.pattern: rule.line for rule in valid}
    dead_rules = []
    for rule in valid:
        winners = matched_winners.get(rule.line, set())
        if winners and rule.line not in winners:
            shadowed_by = tuple(sorted(winners))
        elif last_line[rule.pattern] != rule.line:
            shadowed_by = (last_line[rule.pattern],)
        else:
            continue
        dead_rules.append(DeadRule(rule.line, rule.pattern, shadowed_by))

    # An owner repeated on one line still owns each file only once.
    counts = Counter(owner for item in ownership for owner in set(item.owners))
    unowned = tuple(item.path for item in ownership if not item.owners)
    percent = Fraction(100)
    if paths:
        percent = Fraction(100 * (len(paths) - len(unowned)), len(paths))

    return OwnershipReport(
        files=tuple(ownership),
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=float(round(percent, 2)),
    )
