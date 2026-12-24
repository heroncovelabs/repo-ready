"""Audit how well a GitHub ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching come from :mod:`repo_ready.codeowners`: comments
and blank lines are skipped, a trailing ``/`` owns a whole directory, ``*``,
``?`` and ``**`` globs are supported, a pattern containing a ``/`` is anchored
at the repository root, and the *last* matching rule wins.

:func:`audit_coverage` resolves the effective owners of every file and reports
unowned files, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.  As on GitHub, a rule with an invalid owner handle is
ignored when resolving owners.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not ``@user``, ``@org/team``, or an email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by a later rule;
    ``shadowed_by`` lists the lines of those later rules.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``effective_owners`` maps every file, in sorted order, to its owners
    (``()`` when unowned).  ``owner_file_counts`` maps each owner to the
    number of files it owns, ordered by descending count then owner name.
    ``coverage_percent`` is the share of owned files rounded to two decimals,
    and ``100.0`` when there are no files.
    """

    effective_owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files`` list."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    )
    valid_rules = [rule for rule in rules if not rule.invalid_owners]

    winners: dict[str, CodeownersRule] = {}
    effective_owners: dict[str, tuple[str, ...]] = {}
    for path in paths:
        winner = next((rule for rule in reversed(valid_rules) if rule.matches(path)), None)
        if winner:
            winners[path] = winner
        effective_owners[path] = winner.owners if winner else ()

    unowned = tuple(path for path, owners in effective_owners.items() if not owners)
    counts = Counter(owner for owners in effective_owners.values() for owner in owners)
    owner_file_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    owned = len(paths) - len(unowned)
    coverage_percent = round(100 * owned / len(paths), 2) if paths else 100.0

    return CoverageReport(
        effective_owners=effective_owners,
        unowned=unowned,
        dead_rules=_dead_rules(valid_rules, paths, winners),
        invalid_owners=invalid_owners,
        owner_file_counts=owner_file_counts,
        coverage_percent=coverage_percent,
    )


def _dead_rules(
    rules: list[CodeownersRule], paths: list[str], winners: dict[str, CodeownersRule]
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))
    return tuple(dead)
