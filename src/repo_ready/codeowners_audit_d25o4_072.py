"""Audit ``CODEOWNERS`` coverage across a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs, and *last match wins* precedence).  On top of that,
:func:`audit_coverage` resolves the effective owners of every file and reports:

- unowned files (no valid rule matches, or the winning rule lists no owners);
- dead rules, which never win for any file because every file they match is
  claimed by a later rule (or they match no file at all);
- invalid owner handles, whose lines GitHub ignores when resolving;
- per-owner file counts and the percentage of files that have an owner.

All results are sorted so the same input always yields the same report.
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
    "parse_codeowners",
    "winning_rule",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``shadowed_by`` lists the line numbers of the later rules that win for the
    files it matches; it is empty when the rule matches no file at all.
    """

    rule: CodeownersRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not ``@user``, ``@org/team``, or an email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``effective_owners`` maps every de-duplicated file, in sorted order, to the
    owners of its winning rule (``()`` when unowned).  ``owner_file_counts``
    maps each owner, in sorted order, to the number of files it owns.
    """

    effective_owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to 2 places.

        An empty file list is fully covered (``100.0``).
        """
        total = len(self.effective_owners)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule with valid owners that matches ``path``, if any."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: winning_rule(rules, path) for path in files}
    effective = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in effective.items() if not owners)
    counts = Counter(owner for owners in effective.values() for owner in owners)

    dead_rules = []
    winning = set(winners.values())
    for rule in rules:
        if rule.invalid_owners or rule in winning:
            continue
        matched = [path for path in files if rule.matches(path)]
        shadowed_by = sorted({winners[path].line for path in matched})
        dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    return CoverageReport(
        effective_owners=effective,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts={owner: counts[owner] for owner in sorted(counts)},
    )
