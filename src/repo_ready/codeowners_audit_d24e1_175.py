"""Audit how completely a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching come from :mod:`repo_ready.codeowners`: comments
and blank lines are skipped, a trailing ``/`` names a directory prefix, ``*``,
``?`` and ``**`` are glob wildcards, a pattern containing an inner or leading
``/`` is anchored at the repository root, and the last matching rule wins.

:func:`audit_ownership` resolves the effective owners of every file and
reports unowned files, dead rules that never decide ownership of any file,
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
    "effective_owners",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the winning rule for no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by a later rule;
    ``overridden_by`` lists the line numbers of those later rules.
    """

    rule: CodeownersRule
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not ``@user``, ``@org/team``, or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``owners`` maps every de-duplicated file, in sorted order, to its effective
    owners (``()`` when unowned).  ``owner_file_counts`` is ordered by
    descending count, then owner name.  ``coverage_percent`` is the share of
    files with at least one owner, rounded to two decimals, and ``100.0`` when
    there are no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return the effective owners of each file, keyed by sorted path.

    The last matching rule wins; rules with invalid owner handles are ignored,
    as GitHub does.
    """
    return {path: rule.owners if rule else () for path, rule in _winners(rules, paths).items()}


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    winners = _winners(rules, paths)
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in winners if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule, "shadowed", overriding))

    unowned = tuple(path for path, names in owners.items() if not names)
    counts = Counter(owner for names in owners.values() for owner in set(names))
    owned = len(owners) - len(unowned)
    coverage = round(100 * owned / len(owners), 2) if owners else 100.0

    return OwnershipReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        coverage_percent=coverage,
    )


def _winners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, CodeownersRule | None]:
    valid = [rule for rule in rules if not rule.invalid_owners]
    return {
        path: next((rule for rule in reversed(valid) if rule.matches(path)), None)
        for path in sorted(set(map(repo_path, paths)))
    }
