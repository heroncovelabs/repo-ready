"""Report CODEOWNERS coverage for a repository file list.

Parsing and pattern matching come from :mod:`repo_ready.codeowners`, which
supports comments, root-anchored and unanchored patterns, directory prefixes,
``*``/``?``/``**`` wildcards, and GitHub's *last match wins* precedence.  On
top of that, :func:`audit_coverage` resolves the effective owners of every
file and reports:

- unowned files (no valid rule matches, or the winning rule lists no owners);
- dead rules, which never decide ownership of any file because they match
  nothing (``"unmatched"``) or every match is overridden by a later rule
  (``"shadowed"``);
- invalid owner handles, whose lines GitHub ignores entirely;
- per-owner file counts and the percentage of files that have an owner.

All collections are sorted so the report is deterministic for any input order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"unmatched"`` or ``"shadowed"``; for shadowed rules
    ``overridden_by`` lists the lines of the rules that win instead.
    """

    rule: CodeownersRule
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_counts`` maps each owner,
    in sorted order, to the number of files it owns.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to 2 places.

        An empty file list is fully covered.
        """
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule with only valid owners that matches ``path``."""
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)
    counts = Counter(owner for found in owners.values() for owner in set(found))

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", overriding))

    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=dict(sorted(counts.items())),
    )
