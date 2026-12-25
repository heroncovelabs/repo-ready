"""Coverage audit for GitHub ``CODEOWNERS`` files.

Builds on :mod:`repo_ready.codeowners`, which parses the file (comments,
directory prefixes, anchored and unanchored glob patterns) and matches single
paths.  This module resolves the effective owners of a whole repository file
list with *last match wins* precedence and reports:

- unowned paths, i.e. no valid rule matches or the winning rule has no owners;
- dead rules: valid rules that never win for any path, either because later
  rules shadow every path they match or because they match nothing at all;
- invalid owner handles, one entry per malformed token;
- per-owner file counts and the percentage of paths that have an owner.

As on GitHub, a rule containing an invalid owner is ignored when resolving.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path

__all__ = [
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "effective_owners",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never decides ownership of any path.

    ``reason`` is ``"shadowed"`` when the rule matches paths but later rules
    (listed by line in ``shadowed_by``) win for all of them, or
    ``"unmatched"`` when it matches no path.
    """

    rule: CodeownersRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token on a ``CODEOWNERS`` line."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated path, sorted, to its effective owners.
    ``owner_counts`` maps each owner to the number of paths it owns, ordered by
    descending count and then owner name.  ``coverage_percent`` is the share of
    owned paths rounded to two decimals, ``100.0`` when there are no paths.
    """

    rules: tuple[CodeownersRule, ...]
    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each path in ``paths`` (normalized, sorted) to its effective owners."""
    rules = tuple(rules)
    winners = _winners(rules, sorted(set(map(repo_path, paths))))
    return {path: rule.owners if rule else () for path, rule in winners.items()}


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_codeowners(content)
    winners = _winners(rules, sorted(set(map(repo_path, paths))))
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, names in owners.items() if not names)

    counts = Counter(owner for names in owners.values() for owner in set(names))
    owner_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    total = len(owners)
    owned = total - len(unowned)
    coverage_percent = round(100 * owned / total, 2) if total else 100.0

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    return CoverageReport(
        rules=rules,
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, winners),
        invalid_owners=invalid,
        owner_counts=owner_counts,
        coverage_percent=coverage_percent,
    )


def _winners(
    rules: tuple[CodeownersRule, ...], paths: list[str]
) -> dict[str, CodeownersRule | None]:
    valid = [rule for rule in reversed(rules) if not rule.invalid_owners]
    return {
        path: next((rule for rule in valid if rule.matches(path)), None)
        for path in paths
    }


def _dead_rules(
    rules: tuple[CodeownersRule, ...], winners: dict[str, CodeownersRule | None]
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in winners if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "unmatched"))
            continue
        overriders = {winners[path] for path in matched}
        if rule not in overriders:
            lines = tuple(sorted(other.line for other in overriders if other))
            dead.append(DeadRule(rule, "shadowed", lines))
    return tuple(dead)
