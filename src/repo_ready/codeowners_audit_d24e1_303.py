"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs, and GitHub's *last match wins* precedence).  This module builds a
coverage report on top of it: the effective owners of every file, the files
nobody owns, rules that never take effect, malformed owner handles, per-owner
file counts, and the owned share as a percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners, resolve_owners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``overridden_by`` lists the lines of the later rules that win for every
    file the rule matches; it is empty when the rule matches no file at all.
    """

    line: int
    pattern: str
    overridden_by: tuple[int, ...]

    @property
    def shadowed(self) -> bool:
        return bool(self.overridden_by)


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    pattern: str
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every sequence is sorted.

    ``owners`` maps each de-duplicated file to its effective owners (``()``
    when unowned).  ``owner_counts`` pairs each owner with the number of files
    it owns, ordered by descending count and then by owner.
    """

    rules: tuple[CodeownersRule, ...]
    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files in percent, ``100.0`` if empty."""
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return each de-duplicated path, in sorted order, mapped to its owners."""
    rules = tuple(rules)
    return {path: resolve_owners(rules, path) for path in sorted(set(map(repo_path, paths)))}


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    owners = effective_owners(rules, paths)

    winners = {path: _winning_line(rules, path) for path in owners}
    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in owners if rule.matches(path)]
        if all(winners[path] != rule.line for path in matched):
            overriding = tuple(sorted({winners[path] for path in matched}))
            dead_rules.append(DeadRule(rule.line, rule.pattern, overriding))

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, handle)
        for rule in rules
        for handle in rule.invalid_owners
    )
    counts = Counter(owner for path_owners in owners.values() for owner in set(path_owners))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return CoverageReport(
        rules=rules,
        owners=tuple(owners.items()),
        unowned=tuple(path for path, path_owners in owners.items() if not path_owners),
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
    )


def _winning_line(rules: tuple[CodeownersRule, ...], path: str) -> int:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule.line
    return 0
