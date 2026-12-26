"""Audit how a ``CODEOWNERS`` file covers a repository's file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs).  On top of that, :func:`audit_ownership` resolves the effective
owners of every file with *last match wins* precedence and reports:

- unowned files (no rule matches, or the winning rule lists no owners);
- dead rules, which never win for any file, either because they match
  nothing (``"unmatched"``) or because later rules override every match
  (``"shadowed"``);
- invalid owner handles.  As on GitHub, a line with an invalid handle is
  ignored when resolving owners, so it is not reported as dead as well;
- per-owner file counts and the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership; ``reason`` is ``"unmatched"`` or ``"shadowed"``."""

    line: int
    pattern: str
    reason: str


@dataclass(frozen=True)
class InvalidHandle:
    """An owner token on ``line`` that is not ``@user``, ``@org/team``, or an email."""

    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``owners`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_counts`` lists
    ``(owner, files)`` pairs by descending count, then owner name; a file
    with several owners counts once for each of them.
    """

    rules: tuple[CodeownersRule, ...]
    owners: dict[str, tuple[str, ...]]
    dead_rules: tuple[DeadRule, ...]
    invalid_handles: tuple[InvalidHandle, ...]

    @property
    def unowned(self) -> tuple[str, ...]:
        return tuple(path for path, owners in self.owners.items() if not owners)

    @property
    def owner_counts(self) -> tuple[tuple[str, int], ...]:
        counts = Counter(owner for owners in self.owners.values() for owner in owners)
        return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to two places.

        An empty file list is fully covered (``100.0``).
        """
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def resolve_effective_rule(
    rules: Iterable[CodeownersRule], path: str
) -> CodeownersRule | None:
    """Return the last rule with valid owners matching ``path``, if any."""
    normalized = repo_path(path)
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(normalized):
            winner = rule
    return winner


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipReport:
    """Resolve owners for ``files`` under ``CODEOWNERS`` ``content`` and audit the rules."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    owners: dict[str, tuple[str, ...]] = {}
    winning_lines: set[int] = set()
    for path in paths:
        rule = resolve_effective_rule(rules, path)
        owners[path] = rule.owners if rule else ()
        if rule:
            winning_lines.add(rule.line)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners or rule.line in winning_lines:
            continue
        matched = any(rule.matches(path) for path in paths)
        dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed" if matched else "unmatched"))

    invalid_handles = tuple(
        InvalidHandle(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    return OwnershipReport(rules, owners, tuple(dead_rules), invalid_handles)
