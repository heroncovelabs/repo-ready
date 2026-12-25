"""Coverage audit of a GitHub ``CODEOWNERS`` file against a repository file list.

Parsing and pattern matching come from :mod:`repo_ready.codeowners` (comments,
anchored and unanchored patterns, directory prefixes, ``*``/``?``/``**``
globs, and *last match wins* precedence).  This module resolves the effective
owners of every file and reports:

- unowned files (no valid rule matches, or the winning rule lists no owners);
- dead rules, either ``unmatched`` (the pattern matches no file) or
  ``shadowed`` (every matching file is won by a later rule);
- invalid owner handles, one entry per malformed token;
- per-owner file counts and the percentage of files that have an owner.

As on GitHub, a rule with an invalid owner is ignored when resolving, so it is
reported under invalid owners rather than as a dead rule.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"unmatched"`` or ``"shadowed"``; for shadowed rules
    ``overridden_by`` lists the sorted line numbers of the winning rules.
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner token on a ``CODEOWNERS`` line."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`.

    ``owners`` maps every de-duplicated file, sorted, to its effective owners
    (``()`` when unowned).  ``owner_file_counts`` is sorted by descending count,
    then owner name.  ``coverage_percent`` is rounded to two decimals and is
    ``100.0`` when there are no files.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipAudit:
    """Audit ``CODEOWNERS`` text ``content`` against repository ``files``."""
    rules = parse_codeowners(content)
    valid_rules = tuple(rule for rule in rules if not rule.invalid_owners)
    paths = sorted(set(map(repo_path, files)))

    winners: dict[str, CodeownersRule | None] = {
        path: _last_match(valid_rules, path) for path in paths
    }
    owners = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, path_owners in owners if not path_owners)

    counts = Counter(owner for _, path_owners in owners for owner in set(path_owners))
    owner_file_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    owned = len(paths) - len(unowned)
    coverage_percent = round(100 * owned / len(paths), 2) if paths else 100.0

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )
    return OwnershipAudit(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(valid_rules, winners),
        invalid_owners=invalid_owners,
        owner_file_counts=owner_file_counts,
        coverage_percent=coverage_percent,
    )


def _last_match(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def _dead_rules(
    rules: tuple[CodeownersRule, ...], winners: dict[str, CodeownersRule | None]
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        matched = [path for path in winners if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
            continue
        winning_lines = {winners[path].line for path in matched}
        if rule.line not in winning_lines:
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", tuple(sorted(winning_lines))))
    return tuple(dead)
