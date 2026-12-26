"""Audit how well a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs).  :func:`audit_coverage` resolves the effective owners of every file
with GitHub's *last match wins* precedence and reports:

- unowned files (no rule matches, or the winning rule lists no owners);
- dead rules: a ``shadowed`` rule matches files but later rules win for all
  of them, an ``unmatched`` rule matches no file at all;
- invalid owner handles (GitHub ignores the whole line, and so do we);
- per-owner file counts and the percentage of owned files.

Every collection in the report is sorted so the output is deterministic.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, _winning_rule, parse_codeowners, resolve_owners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``kind`` is ``"shadowed"`` (``shadowed_by`` lists the 1-based lines of the
    rules that win instead) or ``"unmatched"`` (``shadowed_by`` is empty).
    """

    line: int
    pattern: str
    kind: str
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

    ``owners`` maps each de-duplicated file, in sorted order, to its effective
    owners (``()`` when unowned).  ``owner_counts`` pairs each owner with the
    number of files it owns, sorted by descending count then owner name.
    """

    rules: tuple[CodeownersRule, ...]
    owners: dict[str, tuple[str, ...]]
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
        """Return the share of owned files as a percentage rounded to 2 places.

        A repository with no files is fully covered (``100.0``).
        """
        if not self.total:
            return 100.0
        return round(100 * self.owned / self.total, 2)


#: Owners of one path from the last matching valid rule (``()`` if unowned).
effective_owners = resolve_owners


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _winning_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)
    counts = Counter(owner for found in owners.values() for owner in found)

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
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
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
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            lines = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", lines))
    return tuple(dead)
