"""Audit how completely a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners`, which
implements GitHub's rules: ``#`` comments, root-anchored vs. any-depth
patterns, directory prefixes, ``*``/``?``/``**`` globs, and *last match wins*
precedence, with lines holding an invalid owner ignored when resolving.

On top of that, :func:`audit_coverage` resolves the effective owners of every
file, lists unowned files, finds dead rules (rules that never decide the owner
of any file, either because they match nothing or because later rules always
override them), reports invalid owner handles, and summarises per-owner file
counts and the coverage percentage in a deterministic order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "effective_owners",
    "parse_codeowners",
    "winning_rule",
]


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never determines the owners of any file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is won by a later rule; for
    shadowed rules ``shadowed_by`` lists the winning lines in ascending order.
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
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``owners`` maps each file (sorted by path) to its effective owners, which
    are empty for unowned files.  ``owner_counts`` pairs each owner with the
    number of files it owns, sorted by owner.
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
    def owned(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files as a percentage rounded to 2 places.

        A repository with no files is fully covered (``100.0``).
        """
        if not self.total:
            return 100.0
        return round(100 * self.owned / self.total, 2)


def winning_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def effective_owners(
    rules: Sequence[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each de-duplicated path, in sorted order, to its effective owners."""
    resolved = {}
    for path in sorted(set(map(repo_path, paths))):
        rule = winning_rule(rules, path)
        resolved[path] = rule.owners if rule else ()
    return resolved


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository file list ``paths``."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))
    winners = {path: winning_rule(rules, path) for path in files}

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed", tuple(overriding)))

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    owners = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    counts = Counter(owner for _, file_owners in owners for owner in set(file_owners))
    return CoverageReport(
        owners=owners,
        unowned=tuple(path for path, file_owners in owners if not file_owners),
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=tuple(sorted(counts.items())),
    )
