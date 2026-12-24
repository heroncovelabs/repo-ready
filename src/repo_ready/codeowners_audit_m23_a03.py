"""Audit ``CODEOWNERS`` ownership coverage for a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
``\\#`` escapes, anchored vs unanchored patterns, directory prefixes, and the
``*``/``?``/``**`` wildcards).  On top of that, :func:`audit_ownership`
resolves each file's effective owners with *last match wins* precedence and
reports:

- unowned files (no valid rule matches, or the winning rule lists no owners);
- dead rules that never decide ownership, either because they match no file
  (``"unmatched"``) or because later rules override every file they match
  (``"shadowed"``);
- owner handles that are not ``@user``, ``@org/team``, or an email address;
- per-owner file counts and the owned-file coverage percentage.

As on GitHub, a rule containing an invalid owner is ignored when resolving.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file; ``shadowed_by`` lists the overriding lines."""

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; every sequence is sorted.

    ``assignments`` pairs each de-duplicated file with its effective owners.
    ``owner_counts`` pairs each owner with the number of files it owns, ordered
    by descending count and then owner name.
    """

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.assignments)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files as a percentage rounded to 2 places.

        An empty file list is fully covered.
        """
        if not self.total:
            return 100.0
        owned = self.total - len(self.unowned)
        return round(100 * owned / self.total, 2)


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule with valid owners that matches ``path``."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each normalized path, in sorted order, to its effective owners."""
    rules = tuple(rules)
    resolved = {}
    for path in sorted(set(map(repo_path, paths))):
        rule = winning_rule(rules, path)
        resolved[path] = rule.owners if rule else ()
    return resolved


def find_invalid_owners(rules: Iterable[CodeownersRule]) -> tuple[InvalidOwner, ...]:
    """Return every malformed owner token in file order."""
    return tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    )


def find_dead_rules(rules: Iterable[CodeownersRule], paths: Iterable[str]) -> tuple[DeadRule, ...]:
    """Return valid rules that are the winning rule for none of ``paths``."""
    rules = tuple(rules)
    paths = sorted(set(map(repo_path, paths)))
    winners = {path: winning_rule(rules, path) for path in paths}

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))
    return tuple(dead)


def count_files_per_owner(
    assignments: Mapping[str, tuple[str, ...]],
) -> tuple[tuple[str, int], ...]:
    """Count owned files per owner, ordered by descending count then owner."""
    counts = Counter(owner for owners in assignments.values() for owner in set(owners))
    return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against the repository's file list."""
    rules = parse_codeowners(content)
    paths = tuple(paths)
    assignments = resolve_effective_owners(rules, paths)
    return OwnershipReport(
        assignments=tuple(assignments.items()),
        unowned=tuple(path for path, owners in assignments.items() if not owners),
        dead_rules=find_dead_rules(rules, paths),
        invalid_owners=find_invalid_owners(rules),
        owner_counts=count_files_per_owner(assignments),
    )
