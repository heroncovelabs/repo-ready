"""Audit ``CODEOWNERS`` coverage of a repository file list.

Parsing and pattern matching reuse :mod:`repo_ready.codeowners`, which handles
comments, ``\\#`` escapes, anchored (``/docs/``) and unanchored (``*.py``)
patterns, directory prefixes, and ``*``/``?``/``**`` wildcards.  This module
applies GitHub's *last match wins* precedence to every file and reports:

- the effective owners of each file and the files left unowned;
- dead rules: valid rules matching no file, or shadowed because a later rule
  wins for every file they match;
- invalid owner handles (such rules are ignored, as GitHub does);
- per-owner file counts and the coverage percentage.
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
    "effective_rule",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_effective_owners",
]


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"unmatched"`` (no file matches) or ``"shadowed"`` (later
    rules, listed in ``shadowed_by``, win for every matching file).
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not ``@user``, ``@org/team`` or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is deterministically ordered.

    ``owners`` maps each de-duplicated file (sorted) to its effective owners.
    ``owner_counts`` holds ``(owner, files)`` pairs sorted by descending count,
    then owner.  ``coverage_percent`` is rounded to two decimals and is
    ``100.0`` for an empty file list.
    """

    rules: tuple[CodeownersRule, ...]
    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def ok(self) -> bool:
        """Return ``True`` when every file is owned and no rule is dead or invalid."""
        return not (self.unowned or self.dead_rules or self.invalid_owners)


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_effective_owners(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each de-duplicated path, in sorted order, to its effective owners.

    A path is unowned (``()``) when no valid rule matches it or the winning
    rule lists no owners.
    """
    rules = tuple(rules)
    resolved = {}
    for path in sorted(set(map(repo_path, paths))):
        rule = effective_rule(rules, path)
        resolved[path] = rule.owners if rule else ()
    return resolved


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))
    winners = {path: effective_rule(rules, path) for path in files}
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
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            later = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", later))

    unowned = tuple(path for path in files if not owners[path])
    counts = Counter(owner for path in files for owner in set(owners[path]))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    owned = len(files) - len(unowned)
    percent = round(100 * owned / len(files), 2) if files else 100.0

    return CoverageReport(
        rules=rules,
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=owner_counts,
        coverage_percent=percent,
    )
