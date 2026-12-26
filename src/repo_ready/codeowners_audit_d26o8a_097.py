"""Audit how a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching follow :mod:`repo_ready.codeowners`: comments and
blank lines are skipped, patterns without an inner ``/`` match at any depth,
leading-``/`` or nested patterns are anchored at the root, directory patterns
own everything beneath them, ``*``/``?``/``**`` globs are supported, and the
last matching rule wins.  A rule with an invalid owner handle is ignored when
resolving, exactly as GitHub does.

:func:`audit_ownership` resolves the effective owners of every file and
reports unowned files, dead rules (rules that never win for any file),
invalid owner handles, per-owner file counts, and the coverage percentage.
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
    "effective_rule",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``shadowed_by`` lists the lines of the later rules that win for every file
    this rule matches; it is empty when the rule matches no file at all.
    """

    rule: CodeownersRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; every collection is sorted.

    ``owners`` maps each audited file to its effective owners (``()`` when
    unowned).  ``owner_counts`` maps each owner to the number of files it owns,
    ordered by descending count and then by owner.  ``coverage_percent`` is
    the share of owned files rounded to two decimals, ``100.0`` when there are
    no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against a list of repository file paths."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    counts = Counter(owner for found in owners.values() for owner in set(found))
    owner_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0

    return OwnershipReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
        coverage_percent=coverage,
    )
