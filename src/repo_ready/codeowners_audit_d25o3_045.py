"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs).  This module adds the coverage view: the effective owners of every
file under *last match wins* precedence, unowned files, dead rules, invalid
owner handles, per-owner file counts, and a coverage percentage.

As on GitHub, a rule with an invalid owner handle is ignored when resolving
owners, and a rule without owners makes the files it wins unowned.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "effective_owners",
    "is_valid_owner",
    "parse_codeowners",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never decides ownership of any file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is won by a later rule; the
    lines of those later rules are listed in ``shadowed_by``.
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

    ``owners`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_file_counts`` lists
    ``(owner, files)`` pairs sorted by descending count, then owner.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def owned_count(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Share of owned files rounded to two decimals; ``100.0`` if no files."""
        if not self.total:
            return 100.0
        return round(100 * self.owned_count / self.total, 2)


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each file in ``paths`` (sorted, de-duplicated) to its owners."""
    valid = _valid_rules(rules)
    winners = _winners(valid, _normalize(paths))
    return {path: rule.owners if rule else () for path, rule in winners.items()}


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    valid = _valid_rules(rules)
    files = _normalize(paths)
    winners = _winners(valid, files)
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )
    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)

    return CoverageReport(
        owners=owners,
        unowned=tuple(path for path, path_owners in owners.items() if not path_owners),
        dead_rules=_dead_rules(valid, files, winners),
        invalid_owners=invalid,
        owner_file_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )


def _normalize(paths: Iterable[str]) -> list[str]:
    return sorted(set(map(repo_path, paths)))


def _valid_rules(rules: Iterable[CodeownersRule]) -> tuple[CodeownersRule, ...]:
    return tuple(rule for rule in rules if not rule.invalid_owners)


def _winners(
    rules: tuple[CodeownersRule, ...], files: list[str]
) -> dict[str, CodeownersRule | None]:
    return {
        path: next((rule for rule in reversed(rules) if rule.matches(path)), None)
        for path in files
    }


def _dead_rules(
    rules: tuple[CodeownersRule, ...],
    files: list[str],
    winners: dict[str, CodeownersRule | None],
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", tuple(overriding)))
    return tuple(dead)
