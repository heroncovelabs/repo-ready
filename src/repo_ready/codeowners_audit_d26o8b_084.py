"""Audit how well a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
wildcards, and *last match wins* precedence).  :func:`audit_coverage` builds
on that to report, for an explicit file list:

- the effective owners of every file and the files nobody owns;
- dead rules, which never decide the owners of any file, either because they
  match nothing or because later rules shadow every file they match;
- owner tokens that are not a valid ``@user``, ``@org/team``, or email;
- per-owner file counts and the percentage of files that have an owner.

As on GitHub, a rule with an invalid owner is ignored when resolving owners,
and a rule without owners makes matching files unowned.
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
    "effective_rule",
]


@dataclass(frozen=True)
class DeadRule:
    """A rule that decides the owners of no file.

    ``reason`` is ``"no-match"`` when the rule matches none of the files, or
    ``"shadowed"`` when every file it matches is won by a later rule; the
    lines of those later rules are listed in ``shadowed_by``.
    """

    rule: CodeownersRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every sequence is deterministic.

    ``owners`` maps each de-duplicated file, sorted by path, to its effective
    owners (``()`` when unowned).  ``owner_counts`` lists ``(owner, files)``
    sorted by descending count, then owner.
    """

    rules: tuple[CodeownersRule, ...]
    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def owned(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, in percent rounded to two decimals.

        A repository without files counts as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * self.owned / self.total, 2)


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    normalized = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(normalized):
            return rule
    return None


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, path_owners in owners if not path_owners)

    counts = Counter(owner for _, path_owners in owners for owner in path_owners)
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    return CoverageReport(
        rules=rules,
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, winners),
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
    )


def _dead_rules(
    rules: tuple[CodeownersRule, ...], winners: dict[str, CodeownersRule | None]
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in winners if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule, "shadowed", shadowed_by))
    return tuple(dead)
