"""Audit how completely a ``CODEOWNERS`` file covers a repository's files.

Parsing and matching reuse :mod:`repo_ready.codeowners`, which supports
comments, directory prefixes (``docs/``), anchored (``/src``) and unanchored
(``*.py``) patterns, ``*``/``?``/``**`` wildcards, and GitHub's *last match
wins* precedence.  On top of that, :func:`audit_coverage` resolves the
effective owners of every file and reports:

- unowned files (no valid rule matches, or the winning rule lists no owners);
- dead rules, which never decide ownership of any file because they match
  nothing (``"unmatched"``) or every match is overridden by a later rule
  (``"shadowed"``);
- invalid owner handles (such rules are ignored when resolving, as on GitHub);
- per-owner file counts and the percentage of files that have an owner.

All results are sorted so that the same input always yields the same report.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that never wins; ``shadowed_by`` lists the overriding lines."""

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

    ``owners`` maps every de-duplicated file (sorted) to its effective owners.
    ``owner_counts`` pairs each owner with the number of files it owns, sorted
    by descending count and then by owner.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to 2 places.

        A repository without files is fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each normalized path (in sorted order) to its effective owners."""
    winners = _winners(tuple(rules), _normalize(paths))
    return {path: rule.owners if rule else () for path, rule in winners.items()}


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    files = _normalize(paths)
    winners = _winners(rules, files)
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)
    return CoverageReport(
        owners=tuple(owners.items()),
        unowned=tuple(path for path, path_owners in owners.items() if not path_owners),
        dead_rules=_dead_rules(rules, files, winners),
        invalid_owners=tuple(
            InvalidOwner(rule.line, rule.pattern, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )


def _normalize(paths: Iterable[str]) -> list[str]:
    return sorted(set(map(repo_path, paths)))


def _winners(
    rules: tuple[CodeownersRule, ...], files: list[str]
) -> dict[str, CodeownersRule | None]:
    valid = [rule for rule in rules if not rule.invalid_owners]
    return {
        path: next((rule for rule in reversed(valid) if rule.matches(path)), None)
        for path in files
    }


def _dead_rules(
    rules: tuple[CodeownersRule, ...],
    files: list[str],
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
            overriding = sorted({winners[path].line for path in matched})
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", tuple(overriding)))
    return tuple(dead)
