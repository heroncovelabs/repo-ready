"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners`, which
implements GitHub's gitignore-style subset: comments, root-anchored versus
any-depth patterns, directory prefixes, ``*``/``?``/``**`` wildcards, and
*last match wins* precedence.  On top of that, :func:`audit_ownership`
resolves the effective owners of every file and reports:

- unowned files (no valid rule matches, or the winning rule lists no owners);
- dead rules: valid rules that match no file (``"unmatched"``) or whose
  every matching file is claimed by a later rule (``"shadowed"``);
- invalid owner handles, one entry per malformed token;
- per-owner file counts and the coverage percentage.

As on GitHub, a rule with an invalid owner is ignored when resolving owners,
so it is reported as an invalid handle rather than as a dead rule.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "DeadRule",
    "InvalidOwner",
    "OwnershipReport",
    "audit_ownership",
    "effective_owners",
    "parse_codeowners",
]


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
    """An owner token that is not ``@user``, ``@org/team``, or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; every collection is sorted.

    ``owners`` maps each de-duplicated file to its effective owners (``()``
    when unowned).  ``owner_file_counts`` is ordered by descending count, then
    owner name.  ``coverage_percent`` is the owned share of files rounded to
    two decimals, and ``100.0`` when there are no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def effective_owners(
    rules: Sequence[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return the owners of each path, sorted by path, using last match wins."""
    winners = _winning_rules(rules, paths)
    return {path: rule.owners if rule else () for path, rule in winners.items()}


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    winners = _winning_rules(rules, paths)
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)

    counts = Counter(owner for found in owners.values() for owner in found)
    owner_file_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    total = len(owners)
    owned = total - len(unowned)
    coverage_percent = round(100 * owned / total, 2) if total else 100.0

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )
    return OwnershipReport(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, winners),
        invalid_owners=invalid_owners,
        owner_file_counts=owner_file_counts,
        coverage_percent=coverage_percent,
    )


def _winning_rules(
    rules: Sequence[CodeownersRule], paths: Iterable[str]
) -> dict[str, CodeownersRule | None]:
    return {
        path: next(
            (rule for rule in reversed(rules) if not rule.invalid_owners and rule.matches(path)),
            None,
        )
        for path in sorted(set(map(repo_path, paths)))
    }


def _dead_rules(
    rules: Sequence[CodeownersRule], winners: dict[str, CodeownersRule | None]
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in winners if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))
    return tuple(dead)
