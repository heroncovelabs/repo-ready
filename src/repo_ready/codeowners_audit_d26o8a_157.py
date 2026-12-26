"""Audit how well a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching come from :mod:`repo_ready.codeowners`: comments,
directory prefixes, anchored and unanchored globs, and GitHub's *last match
wins* precedence.  :func:`audit_coverage` builds on them to report, for a list
of repository files:

- the effective owners of every file, and the files nobody owns;
- dead rules, which either match no file at all (``"unmatched"``) or only
  match files that later rules always override (``"shadowed"``);
- owner tokens that are not a valid ``@user``, ``@org/team``, or email;
- per-owner file counts and the percentage of files with an owner.

All collections are sorted so the report is deterministic.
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

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that GitHub would reject."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every file (sorted) to its effective owners, ``()`` when
    unowned.  ``owner_counts`` maps each owner to the number of files it owns,
    ordered by descending count then owner.  ``coverage_percent`` is rounded
    to two decimals and is ``100.0`` when there are no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float

    @property
    def total(self) -> int:
        return len(self.owners)


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule matching ``path``, ignoring rules with invalid owners."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and audit ``CODEOWNERS`` ``content``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, path_owners in owners.items() if not path_owners)

    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)
    owner_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )
    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, winners),
        invalid_owners=invalid,
        owner_counts=owner_counts,
        coverage_percent=coverage,
    )


def _dead_rules(
    rules: tuple[CodeownersRule, ...],
    winners: dict[str, CodeownersRule | None],
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in winners if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", tuple(overriding)))
    return tuple(dead)
