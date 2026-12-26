"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing, owner-handle validation and gitignore-style pattern matching (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
wildcards) are shared with :mod:`repo_ready.codeowners`.  This module resolves
the effective owners of every file with *last match wins* precedence and
reports:

- unowned files (no valid rule matches, or the winning rule lists no owners);
- dead rules, which never decide ownership of any file, either because they
  match nothing (``"unmatched"``) or because later rules override every file
  they match (``"shadowed"``);
- invalid owner handles, whose rule GitHub ignores entirely;
- per-owner file counts and the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "effective_owners",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that wins for no file.

    ``reason`` is ``"unmatched"`` or ``"shadowed"``; for shadowed rules
    ``overridden_by`` lists the lines of the rules that win instead.
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not ``@user``, ``@org/team`` or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps each de-duplicated file, in sorted order, to its effective
    owners (``()`` when unowned).  ``owner_counts`` holds ``(owner, files)``
    pairs sorted by descending count, then owner.
    """

    rules: tuple[CodeownersRule, ...]
    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each de-duplicated path, in sorted order, to its effective owners."""
    rules = tuple(rules)
    return {
        path: rule.owners if (rule := _winning_rule(rules, path)) else ()
        for path in sorted(set(map(repo_path, paths)))
    }


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: _winning_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    counts = Counter(owner for found in owners.values() for owner in set(found))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return CoverageReport(rules, owners, unowned, tuple(dead_rules), invalid, owner_counts)


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None
