"""Audit ``CODEOWNERS`` coverage for a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
root-anchored vs. any-depth patterns, directory prefixes, ``*``/``?``/``**``
globs).  On top of that, :func:`audit_ownership` resolves each file's effective
owners with *last match wins* precedence and reports:

- unowned files (no rule matches, or the winning rule lists no owners);
- dead rules, which never win for any file: ``"shadowed"`` when later rules
  override every file they match, ``"unmatched"`` when they match no file;
- invalid owner handles (GitHub ignores such lines entirely);
- per-owner file counts and the coverage percentage.

All results are sorted so the same input always yields the same report.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path

__all__ = [
    "DeadRule",
    "InvalidOwner",
    "OwnershipReport",
    "audit_ownership",
    "effective_owners",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A rule that never determines ownership of any file.

    ``reason`` is ``"shadowed"`` or ``"unmatched"``; ``overridden_by`` lists
    the lines of the rules that win for the files this rule matches.
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not ``@user``, ``@org/team``, or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``owners`` maps every file (sorted) to its effective owners, ``()`` when
    unowned.  ``owner_counts`` pairs each owner with the number of files it
    owns, sorted by descending count then owner name.  ``coverage_percent`` is
    the share of owned files rounded to two decimals, ``100.0`` with no files.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def ok(self) -> bool:
        """Return ``True`` when every file is owned and no rule is faulty."""
        return not (self.unowned or self.dead_rules or self.invalid_owners)


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each normalized path (sorted) to the owners of its last matching rule."""
    winners = _winning_rules(tuple(rules), _normalize(paths))
    return {path: rule.owners if rule else () for path, rule in winners.items()}


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    files = _normalize(paths)
    winners = _winning_rules(rules, files)
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))

    unowned = tuple(path for path, found in owners.items() if not found)
    counts = Counter(owner for found in owners.values() for owner in found)
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0

    return OwnershipReport(
        owners=tuple(owners.items()),
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        coverage_percent=coverage,
    )


def _normalize(paths: Iterable[str]) -> list[str]:
    return sorted(set(map(repo_path, paths)))


def _winning_rules(
    rules: tuple[CodeownersRule, ...], paths: list[str]
) -> dict[str, CodeownersRule | None]:
    valid = [rule for rule in reversed(rules) if not rule.invalid_owners]
    return {path: next((rule for rule in valid if rule.matches(path)), None) for path in paths}
