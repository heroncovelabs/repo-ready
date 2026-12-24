"""Audit ``CODEOWNERS`` coverage for a repository file list.

Builds on :mod:`repo_ready.codeowners`, which parses the file (comments,
escaped ``\\#`` patterns) and matches its gitignore-style patterns (anchored
vs. unanchored, directory prefixes, ``*``/``?``/``**`` wildcards).  This module
resolves the effective owners of every file with GitHub's *last match wins*
precedence and reports:

- unowned files (no rule matches, or the winning rule lists no owners);
- dead rules, which either match no file at all (``"no-match"``) or only match
  files that later rules always override (``"shadowed"``);
- invalid owner handles, one entry per malformed token;
- per-owner file counts and the owned-file coverage percentage.

As on GitHub, a rule with any invalid owner is ignored when resolving; such
rules are reported as invalid rather than dead.  Every collection in the
report is sorted so results are deterministic.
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
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps each file (sorted) to its effective owners; ``owner_counts``
    is sorted by descending file count, then owner.  ``coverage_percent`` is
    the share of owned files rounded to two decimals, ``100.0`` when there are
    no files.
    """

    rules: tuple[CodeownersRule, ...]
    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def total(self) -> int:
        return len(self.owners)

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


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``paths`` under ``CODEOWNERS`` text ``content``."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: effective_rule(rules, path) for path in files}
    owners = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, path_owners in owners if not path_owners)

    counts = Counter(owner for _, path_owners in owners for owner in path_owners)
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    owned = len(files) - len(unowned)
    coverage_percent = round(100 * owned / len(files), 2) if files else 100.0

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    return CoverageReport(
        rules=rules,
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, winners),
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
        coverage_percent=coverage_percent,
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
            dead.append(DeadRule(rule.line, rule.pattern, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))
    return tuple(dead)
