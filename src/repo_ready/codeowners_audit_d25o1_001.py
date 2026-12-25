"""Audit how well a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners`: comments and
blank lines are skipped, patterns without an inner ``/`` match at any depth
while the rest are anchored at the root, a trailing ``/`` owns a whole
directory, ``*``/``?``/``**`` are glob wildcards, and the last matching rule
wins.  As on GitHub, a rule with an invalid owner handle is ignored.

:func:`audit_coverage` resolves the effective owners of every file and reports
unowned files, dead rules (rules that never win for any file), invalid owner
handles, per-owner file counts, and the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is won by the later rules on
    ``overridden_by`` (sorted line numbers).
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every sequence is deterministic.

    ``owners`` maps each de-duplicated file (sorted) to its effective owners;
    ``owner_counts`` lists ``(owner, files)`` by descending count, then owner.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, in percent rounded to two decimals.

        ``100.0`` when there are no files.
        """
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in paths if not owners[path])

    counts = Counter(owner for path in paths for owner in dict.fromkeys(owners[path]))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, paths, winners),
        invalid_owners=invalid,
        owner_counts=owner_counts,
    )


def _dead_rules(
    rules: tuple[CodeownersRule, ...],
    paths: list[str],
    winners: dict[str, CodeownersRule | None],
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))
    return tuple(dead)
