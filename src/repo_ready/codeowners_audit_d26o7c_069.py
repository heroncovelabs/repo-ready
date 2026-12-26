"""Coverage audit for GitHub ``CODEOWNERS`` files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
``\\#`` escapes, anchored vs. unanchored patterns, directory prefixes, ``*``,
``?`` and ``**`` globs).  This module resolves the effective owners of every
file in a repository listing with *last match wins* precedence and reports:

- unowned files (no valid rule matches, or the winning rule has no owners);
- dead rules: valid rules that never win for any file, either because they
  match nothing or because later rules shadow every file they match;
- invalid owner handles, which make GitHub ignore the whole line;
- per-owner file counts and the percentage of files that have an owner.

Every collection in the report is sorted so the output is deterministic.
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
    """A valid rule that is never the winning match for any file.

    ``reason`` is ``"no-match"`` or ``"shadowed"``; for shadowed rules
    ``shadowed_by`` lists the lines of the rules that win instead.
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
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``assignments`` maps each de-duplicated file, in path order, to its
    effective owners.  ``owner_counts`` is ordered by descending count, then
    owner.  ``coverage_percent`` is rounded to two decimals and is ``100.0``
    for an empty file list.
    """

    rules: tuple[CodeownersRule, ...]
    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def ok(self) -> bool:
        """Return ``True`` when every file is owned and no rule is broken."""
        return not (self.unowned or self.dead_rules or self.invalid_owners)


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each file in ``paths`` (sorted, de-duplicated) to its owners.

    Unowned files map to ``()``.
    """
    rules = tuple(rules)
    winners = _winning_rules(rules, _normalize(paths))
    return {path: rule.owners if rule else () for path, rule in winners.items()}


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    files = _normalize(paths)
    winners = _winning_rules(rules, files)

    assignments = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in assignments if not owners)
    counts = Counter(owner for _, owners in assignments for owner in owners)
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    return OwnershipReport(
        rules=rules,
        assignments=assignments,
        unowned=unowned,
        dead_rules=_dead_rules(rules, winners),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        coverage_percent=coverage,
    )


def _normalize(paths: Iterable[str]) -> list[str]:
    return sorted(set(map(repo_path, paths)))


def _winning_rules(
    rules: tuple[CodeownersRule, ...], files: list[str]
) -> dict[str, CodeownersRule | None]:
    # Lines with invalid owners are ignored by GitHub, so they never win.
    valid = [rule for rule in reversed(rules) if not rule.invalid_owners]
    return {path: next((rule for rule in valid if rule.matches(path)), None) for path in files}


def _dead_rules(
    rules: tuple[CodeownersRule, ...], winners: dict[str, CodeownersRule | None]
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in winners if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))
    return tuple(dead)
