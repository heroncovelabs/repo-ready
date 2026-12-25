"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing and pattern matching come from :mod:`repo_ready.codeowners`, which
handles comments, anchored and unanchored patterns, directory prefixes, glob
wildcards, and GitHub's *last match wins* precedence.  This module resolves
the effective owners of every file and reports:

- unowned files (no valid rule matches, or the winning rule has no owners);
- dead rules, which never decide ownership of any file: ``"shadowed"`` when
  every file they match is claimed by a later rule, ``"unmatched"`` when they
  match no file at all;
- invalid owner handles, one entry per malformed token (as on GitHub, such a
  line is ignored when resolving owners);
- per-owner file counts and the percentage of files that have an owner.

All results are sorted so the same input always yields the same report.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file; ``overridden_by`` lists the winning lines."""

    rule: CodeownersRule
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner ``handle`` on 1-based ``line``."""

    line: int
    pattern: str
    handle: str


@dataclass(frozen=True)
class CoverageAudit:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_file_counts`` maps each
    owner, in sorted order, to the number of files it owns.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule with valid owners that matches ``path``, if any."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_coverage(content: str, files: Iterable[str]) -> CoverageAudit:
    """Audit ``CODEOWNERS`` text against a list of repository ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = effective_rule(rules, path)
        if rule:
            winners[path] = rule
    owners = {path: winners[path].owners if path in winners else () for path in paths}
    unowned = tuple(path for path, found in owners.items() if not found)
    counts = Counter(owner for found in owners.values() for owner in set(found))

    return CoverageAudit(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, paths, winners),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, handle)
            for rule in rules
            for handle in rule.invalid_owners
        ),
        owner_file_counts=dict(sorted(counts.items())),
    )


def _dead_rules(
    rules: tuple[CodeownersRule, ...],
    paths: list[str],
    winners: dict[str, CodeownersRule],
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead.append(DeadRule(rule, "shadowed", tuple(overriding)))
    return tuple(dead)
