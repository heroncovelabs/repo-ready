"""Audit ``CODEOWNERS`` coverage for a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
directory prefixes, ``*``/``?``/``**`` globs, anchored vs unanchored patterns).
This module resolves the effective owners of every file with *last match wins*
precedence and reports:

- unowned files (no valid rule matches, or the winning rule lists no owners);
- dead rules: valid rules that never win, either because they match no file
  (``"unmatched"``) or because later rules override every match
  (``"shadowed"``);
- invalid owner handles, whose rules GitHub ignores entirely;
- per-owner file counts and the coverage percentage.

All results are sorted so the report is deterministic for a given input.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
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
    """A valid rule that is never the effective rule for any file.

    ``reason`` is ``"unmatched"`` or ``"shadowed"``; for shadowed rules
    ``shadowed_by`` lists the line numbers of the overriding rules.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not ``@user``, ``@org/team``, or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps each de-duplicated file (sorted) to its effective owners.
    ``owner_counts`` holds ``(owner, files)`` pairs sorted by descending count,
    then owner.  ``coverage_percent`` is the owned share of files rounded to two
    decimals, and ``100.0`` when there are no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def effective_owners(
    rules: Sequence[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return the effective owners of each path, sorted by path.

    A path with no matching valid rule, or whose winning rule has no owners,
    maps to ``()``.
    """
    result = {}
    for path in sorted(set(map(repo_path, paths))):
        rule = _winning_rule(rules, path)
        result[path] = rule.owners if rule else ()
    return result


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))
    winners = {path: _winning_rule(rules, path) for path in files}

    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, names in owners.items() if not names)
    counts = Counter(owner for names in owners.values() for owner in names)
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, files, winners),
        invalid_owners=invalid,
        owner_counts=owner_counts,
        coverage_percent=coverage,
    )


def _dead_rules(
    rules: Sequence[CodeownersRule],
    files: Sequence[str],
    winners: dict[str, CodeownersRule | None],
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))
    return tuple(dead)


def _winning_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None
